import { expect, test } from "bun:test";
import { z } from "zod/v4";
import {
  createBareAgent, defineHistoryStore, tool,
  type ContextTraceEvent, type ModelMessage, type ModelRequest, type SteeringReceipt,
} from "../index.js";

const answer = (text: string) => ({ role: "assistant" as const, content: [{ type: "text" as const, text }] });
const call = (id: string) => ({ type: "tool_use" as const, id, name: "read", input: {} });

test("steer - live tool batch - appends FIFO after every result and restores once", async () => {
  const history: ModelMessage[] = [];
  const requests: ModelRequest[] = [];
  const events: ContextTraceEvent[] = [];
  const historyStore = defineHistoryStore({
    load: () => history,
    append(message) { history.push(structuredClone(message)); },
    replace(messages) { history.splice(0, history.length, ...messages); },
  });
  const receipts: SteeringReceipt[] = [];
  const agent = createBareAgent({
    model: "fake", historyStore, tracer: { onEvent(event) { events.push(event); } },
    tools: [tool("read", "Read a record", z.object({}), () => {
      if (!receipts.length) receipts.push(agent.steer("first")!, agent.steer("second")!);
      return { content: "record" };
    })],
    modelClient: { async createMessage(request) {
      requests.push(request);
      return requests.length === 1 ? { role: "assistant", content: [call("a"), call("b")] } : answer("done");
    } },
  });
  expect(agent.steer("idle")).toBeUndefined();
  expect(() => agent.steer("  ")).toThrow(TypeError);
  const result = await agent.prompt("initial");
  expect(result.num_turns).toBe(2);
  expect(await Promise.all(receipts.map(r => r.committed))).toEqual([true, true]);
  expect(requests[1]!.messages.slice(2)).toEqual([
    { role: "user", content: [expect.objectContaining({ tool_use_id: "a" }), expect.objectContaining({ tool_use_id: "b" })] },
    { role: "user", content: "first" }, { role: "user", content: "second" },
  ]);
  expect(events.filter(e => e.type === "user_message" && e.data.steering).map(e => e.data.message))
    .toEqual(requests[1]!.messages.slice(-2));
  expect(await createBareAgent({ model: "fake", historyStore, modelClient: agentClient }).getHistory()).toEqual(history);
  expect(history).toHaveLength(6);
});

const agentClient = { async createMessage() { return answer("done"); } };

test("steer - during model request - continues a text ending in the same query", async () => {
  let receipt: SteeringReceipt | undefined;
  let calls = 0;
  const agent = createBareAgent({ model: "fake", modelClient: { async createMessage(request) {
    if (++calls === 1) { receipt = agent.steer("revise"); return answer("draft"); }
    expect(request.messages.at(-1)).toEqual({ role: "user", content: "revise" });
    return answer("revised");
  } } });
  const stream = agent.query("write");
  for await (const message of stream) {
    if (message.type === "result") {
      expect(message.result).toBe("revised");
      expect(agent.steer("too late")).toBeUndefined();
    }
  }
  expect(calls).toBe(2);
  expect(await receipt!.committed).toBe(true);
});

test.each(["interrupt", "abort", "return", "limit", "endTurn"])("steer - %s - never leaks pending input to the next query", async mode => {
  const controller = new AbortController();
  const agent = createBareAgent({ model: "fake", maxTurns: mode === "limit" ? 1 : 4,
    tools: [tool("read", "Read", z.object({}), () => ({ content: "end", endTurn: true }))],
    modelClient: { async createMessage() {
      return mode === "endTurn" ? { role: "assistant", content: [call("a")] } : answer("done");
    } },
  });
  let receipt: SteeringReceipt | undefined;
  for await (const event of agent.query("one", { signal: controller.signal })) {
    if (event.type !== "assistant") continue;
    receipt = agent.steer("pending");
    if (mode === "interrupt") agent.interrupt();
    if (mode === "abort") controller.abort();
    if (mode === "return") break;
  }
  expect(await receipt!.committed).toBe(false);
  await agent.prompt("two");
  expect((await agent.getHistory()).some(m => m.content === "pending")).toBe(false);
});

test("steer - strict store rejects the write - closes the receipt and does not retain the text", async () => {
  const agent = createBareAgent({ model: "fake", modelClient: agentClient,
    historyStore: defineHistoryStore({ failOnError: true, load: () => [], replace() {},
      append(message) { if (message.content === "pending") throw new Error("disk"); },
    }),
  });
  const stream = agent.query("one");
  await stream.next();
  const receipt = agent.steer("pending")!;
  await expect(stream.next()).rejects.toThrow("disk");
  expect(await receipt.committed).toBe(false);
  expect(await agent.getHistory()).toEqual([{ role: "user", content: "one" }]);
});

test("model_request - request hooks and forced recovery - traces the effective schema and keeps legacy names", async () => {
  const traces: ContextTraceEvent[] = [];
  const requests: ModelRequest[] = [];
  const agent = createBareAgent({ model: "fake", outputSchema: z.object({ value: z.number() }),
    tools: [tool("read", "Read a page", z.object({ page: z.number() }), () => ({ content: "ok" }))],
    hooks: { onModelRequest: ({ turn }) => ({ systemPrompt: "turn " + turn }) },
    tracer: { onEvent(event) { if (event.type === "model_request") traces.push(event); } },
    modelClient: { async createMessage(request) {
      requests.push(request);
      return requests.length === 1 ? answer("incomplete") : { role: "assistant",
        content: [{ type: "tool_use", name: "submit_output", id: "submit", input: { value: 1 } }] };
    } },
  });
  expect((await agent.prompt("go", { requestTimeoutMs: 5000 })).subtype).toBe("success");
  expect(traces).toHaveLength(2);
  traces.forEach(({ data }, i) => {
    expect(data.toolDefinitions).toEqual(requests[i]!.tools);
    expect(data.toolDefinitions).not.toBe(requests[i]!.tools);
    expect(data.tools).toEqual(requests[i]!.tools.map(t => t.name));
    expect(data.timeoutMs).toBe(5000);
    expect(data.systemPrompt).toBe("turn " + (i + 1));
  });
  expect(traces[0]!.data.tools).toEqual(["read", "submit_output"]);
  expect(traces[1]!.data.tools).toEqual(["submit_output"]);
});
