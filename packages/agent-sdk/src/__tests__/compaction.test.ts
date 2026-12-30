import { expect, test } from "bun:test";
import { contextInputTokens, createBareAgent, defineHistoryStore, DEFAULT_COMPACTION_PROMPT,
  type ContextTraceEvent, type ModelMessage, type ModelRequest, type TokenUsage } from "../index.js";

const small = { input_tokens: 40, output_tokens: 5 };
const cached = { input_tokens: 3000, cache_read_input_tokens: 795000, cache_creation_input_tokens: 2000, output_tokens: 20 };
const response = (text: string, usage: TokenUsage = small) =>
  ({ role: "assistant" as const, content: [{ type: "text" as const, text }], usage });
const settings = { contextWindowTokens: 1000000, thresholdTokens: 800000, keepRecentMessages: 1 };

test.each([false, true])("cached threshold across text-only queries, reloaded=%s", async reload => {
  const history: ModelMessage[] = [], traces: ContextTraceEvent[] = [], requests: ModelRequest[] = [];
  const store = defineHistoryStore({ load: () => structuredClone(history),
    append(m) { history.push(structuredClone(m)); }, replace(m) { history.splice(0, history.length, ...structuredClone(m)); } });
  const make = () => createBareAgent({ model: "fake", historyStore: store, autoCompact: settings,
    tracer: { onEvent(event) { traces.push(event); } }, modelClient: { async createMessage(request) {
      requests.push(request);
      if (request.systemPrompt === DEFAULT_COMPACTION_PROMPT) return response("prior evidence");
      return response("answer", requests.length === 1 ? cached : small);
    } } });
  const first = make();
  await first.prompt("original question");
  const agent = reload ? make() : first;
  const result = await agent.prompt("follow up");
  await agent.prompt("again");
  expect(requests).toHaveLength(4);
  expect(requests[2]!.messages.at(-1)?.content).toBe("follow up");
  expect(history[0]?.content).toContain("prior evidence");
  expect(contextInputTokens(cached)).toBe(800000);
  expect(result.usage.input_tokens).toBe(80);
  expect(traces.filter(e => e.type === "compaction").map(e => e.data)).toEqual([expect.objectContaining({
    reason: "threshold", trigger_input_tokens: 800000, summary: "prior evidence", usage: small, duration_ms: expect.any(Number),
  })]);
  expect(traces.filter(e => e.type === "compaction_start")).toHaveLength(1);
});

test("replacement resets the decision and manual compaction works below threshold", async () => {
  let summaries = 0;
  const agent = createBareAgent({ model: "fake", autoCompact: settings, modelClient: { async createMessage(r) {
    if (r.systemPrompt === DEFAULT_COMPACTION_PROMPT) { summaries++; return response("merged"); }
    return response("answer", r.messages.length === 1 ? cached : small);
  } } });
  await agent.prompt("first");
  await agent.replaceHistory([{ role: "user", content: "new" }, response("new answer")]);
  await agent.prompt("second");
  expect(summaries).toBe(0);
  const seen = [];
  for await (const e of agent.query("third", { compact: true })) if (e.type === "system" && e.subtype === "compaction") seen.push(e.reason);
  expect(seen).toEqual(["manual"]);
  expect(summaries).toBe(1);
});

test.each(["max_tokens", "refusal", "model_context_window_exceeded"])("rejects a partial summary (%s) without replacing history", async stopReason => {
  const traces: ContextTraceEvent[] = [];
  const agent = createBareAgent({ model: "fake", autoCompact: settings,
    tracer: { onEvent(e) { traces.push(e); } }, modelClient: { async createMessage(r) {
      return r.systemPrompt === DEFAULT_COMPACTION_PROMPT ? { ...response("fragment"), stopReason } : response("answer", cached);
    } } });
  await agent.prompt("original");
  await agent.prompt("continue");
  expect((await agent.getHistory())[0]?.content).toBe("original");
  expect(traces.find(e => e.type === "compaction_failed")?.data.failure).toBe("incomplete_summary");
});

test("strict persistence failure preserves the original history", async () => {
  const agent = createBareAgent({ model: "fake", autoCompact: settings, historyStore: defineHistoryStore({
    failOnError: true, load: () => [{ role: "user", content: "original" }, response("before", cached)],
    append() {}, replace() { throw new Error("not saved"); },
  }), modelClient: { async createMessage() { return response("summary"); } } });
  await expect(agent.prompt("continue")).rejects.toThrow("not saved");
  expect((await agent.getHistory())[0]?.content).toBe("original");
});

test("turn preference keeps full recent exchanges, soft budget can shorten a large tail", async () => {
  for (const targetTokens of [undefined, 200000]) {
    const agent = createBareAgent({ model: "fake", autoCompact: { ...settings, keepRecentTurns: 2, targetTokens },
      modelClient: { async createMessage() { return response("answer"); } } });
    await agent.replaceHistory([{ role: "user", content: "old" }, response("old reply"),
      { role: "user", content: "large" }, response("large reply"), { role: "user", content: "new" }, response("new reply", cached)]);
    await agent.prompt("current");
    const saved = await agent.getHistory();
    expect(saved.length).toBe(targetTokens ? 4 : 7);
    expect(saved.at(-2)?.content).toBe("current");
  }
});
