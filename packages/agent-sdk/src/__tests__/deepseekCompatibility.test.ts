import { describe, expect, spyOn, test } from "bun:test";
import { z } from "zod/v4";
import { isDeepSeekBaseURL, needsNonThinkingToolContinuation } from "../deepseekCompatibility.js";
import { createBareAgent, type ContentBlock, type ModelMessage } from "../index.js";

const call: ContentBlock = { type: "tool_use", id: "call_1", name: "submit_output", input: { answer: 42 } };
const result: ModelMessage = { role: "user", content: [{ type: "tool_result", tool_use_id: "call_1", content: "Structured output recorded" }] };
const thinking: ContentBlock = { type: "thinking", thinking: "fixture", signature: "signature" };
const responsesThinking: ContentBlock = { type: "openai_reasoning", item: { type: "reasoning", id: "rs_1", summary: [],
  content: [{ type: "reasoning_text", text: "fixture" }] } };
const conversation = (blocks: ContentBlock[]): ModelMessage[] => [{ role: "user", content: "Task" }, { role: "assistant", content: blocks }, result];

describe("DeepSeek Anthropic reasoning effort", () => {
  const options = { apiKey: "test", baseURL: "https://api.deepseek.com/anthropic", model: "deepseek-flash", maxTokens: 4096 };

  function captureRequests(replies: ContentBlock[][] = []) {
    const bodies: Record<string, unknown>[] = [];
    const beta: (string | null)[] = [];
    const http: { fetch(url: string, init?: RequestInit): Promise<Response> } = globalThis;
    const transport = spyOn(http, "fetch").mockImplementation(async (_url, init) => {
      const content = replies[bodies.length] ?? [{ type: "text", text: "Done" }];
      bodies.push(JSON.parse(String(init?.body)));
      beta.push(new Headers(init?.headers).get("anthropic-beta"));
      return Response.json({
        id: "msg_test", type: "message", role: "assistant", model: options.model, content,
        stop_reason: content.some(block => block.type === "tool_use") ? "tool_use" : "end_turn",
        usage: { input_tokens: 10, output_tokens: 5 },
      });
    });
    return { bodies, beta, transport };
  }

  test("agent and query efforts use output_config without opting into structured outputs", async () => {
    const { bodies, beta, transport } = captureRequests();
    try {
      const agent = createBareAgent({ ...options, reasoningEffort: "low" });
      await agent.prompt("Default", { stream: false });
      await agent.prompt("Override", { stream: false, reasoningEffort: "max", thinkingConfig: { type: "enabled", budgetTokens: 2048 } });
      await agent.prompt("Off", { stream: false, thinkingConfig: { type: "disabled" } });
      await agent.prompt("JSON", { stream: false, reasoningEffort: "high", outputFormat: "json" });
      await createBareAgent(options).prompt("Provider default", { stream: false });
      expect(bodies.map(body => body.output_config)).toEqual([
        { effort: "low" }, { effort: "max" }, undefined,
        { effort: "high", format: { type: "json_schema", schema: {} } }, undefined,
      ]);
      expect(bodies.every(body => !("reasoning_effort" in body))).toBe(true);
      expect(bodies[1].thinking).toEqual({ type: "enabled", budget_tokens: 2048 });
      expect(bodies[2].thinking).toEqual({ type: "disabled" });
      expect(beta).toEqual([null, null, null, "structured-outputs-2025-12-15", null]);
    } finally { transport.mockRestore(); }
  });

  test("non-thinking tool continuations omit effort until the next user prompt", async () => {
    const { bodies, transport } = captureRequests([[call], [{ type: "text", text: "Done" }], [thinking, call]]);
    try {
      const agent = createBareAgent({ ...options, reasoningEffort: "low", submitOutputEndTurn: false,
        outputSchema: z.object({ answer: z.number() }) });
      for (const prompt of ["First", "Next"]) {
        expect((await agent.prompt(prompt, { stream: false })).subtype).toBe("success");
      }
      expect(bodies[1].thinking).toEqual({ type: "disabled" });
      expect(bodies.map(body => body.output_config)).toEqual([{ effort: "low" }, undefined, { effort: "low" }, { effort: "low" }]);
      expect(bodies.every(body => !("reasoning_effort" in body))).toBe(true);
    } finally { transport.mockRestore(); }
  });
});

describe("DeepSeek same-turn thinking compatibility", () => {
  test("a non-thinking tool turn must consume its result without enabling thinking", () => {
    expect(needsNonThinkingToolContinuation(conversation([call]))).toBe(true);
  });
  test.each([thinking, responsesThinking])("a genuine reasoning-bearing tool turn may continue thinking (%s)", block => {
    expect(needsNonThinkingToolContinuation(conversation([block, call]))).toBe(false);
  });
  test("an empty thinking block returned in thinking mode still marks a thinking tool turn", () => {
    expect(needsNonThinkingToolContinuation(conversation([{ type: "thinking", thinking: "", signature: "signature" }, call]))).toBe(false);
  });
  test("an empty Responses reasoning item does not mark a thinking tool turn", () => {
    expect(needsNonThinkingToolContinuation(conversation([{ type: "openai_reasoning", item: { type: "reasoning", id: "rs_1", summary: [], content: [] } }, call]))).toBe(true);
  });
  test("reasoning on an earlier assistant does not authorize thinking on the latest non-thinking call", () => {
    const messages = conversation([call]);
    messages.splice(1, 0, { role: "assistant", content: [thinking] }, { role: "user", content: "Continue" });
    expect(needsNonThinkingToolContinuation(messages)).toBe(true);
  });
  test.each(["Next task", [{ type: "text", text: "Next task" }] as ContentBlock[]])("a new user prompt restores normal thinking selection", content => {
    expect(needsNonThinkingToolContinuation([...conversation([call]), { role: "user", content }])).toBe(false);
  });
  test("empty histories and assistant text endings do not need a tool continuation", () => {
    expect(needsNonThinkingToolContinuation([])).toBe(false);
    expect(needsNonThinkingToolContinuation(conversation([{ type: "text", text: "done" }]))).toBe(false);
  });
  test("DeepSeek matching uses the exact hostname", () => {
    expect(isDeepSeekBaseURL("https://api.deepseek.com/v1")).toBe(true);
    expect(isDeepSeekBaseURL("https://api.deepseek.com/anthropic")).toBe(true);
    expect(isDeepSeekBaseURL("https://api.deepseek.com.proxy.example")).toBe(false);
    expect(isDeepSeekBaseURL("https://api.openai.com")).toBe(false);
    expect(isDeepSeekBaseURL("invalid")).toBe(false);
  });
});
