import { afterEach, expect, test } from "bun:test";
import { mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createOutputPolicy, workspaceRunTrace } from "../workspaceOutput.js";
import { z } from "zod/v4";
import {
  createAgent, createAgentWorkspaceTools, tool,
  type ModelRequest, type ToolExecutionContext, type ToolOutputMetadata, type WorkspaceOutputOptions,
} from "../index.js";

const dirs: string[] = [];
async function workspace() {
  const cwd = await mkdtemp(join(tmpdir(), "workspace-output-"));
  dirs.push(cwd);
  return cwd;
}
afterEach(async () => { await Promise.all(dirs.splice(0).map(d => rm(d, { recursive: true, force: true }))); });

function tools(cwd: string, output?: WorkspaceOutputOptions) {
  const definitions = createAgentWorkspaceTools({ cwd, output });
  return async (name: string, input: Record<string, unknown>, context: ToolExecutionContext = { toolUseId: "../../bad" }) => {
    const t = definitions.find(t => t.name === name)!;
    return t.handler(t.parse(input), context);
  };
}
const script = (src: string) => "node -e '" + src + "'";
const large = script('process.stdout.write("FIRST" + "x".repeat(2500000) + "\\nMIDDLE\\n" + "y".repeat(2800000) + "LAST")');

test("Bash streams >5MiB, keeps both ends, and ordinary workspace searches skip the spill", async () => {
  const cwd = await workspace();
  const run = tools(cwd);
  const small = await run("Bash", { command: "printf abc" });
  expect(small.content).toBe("abc");
  expect(await readdir(cwd)).toEqual([]);
  const result = await run("Bash", { command: large });
  const info = result.outputMetadata!;
  expect(info).toMatchObject({ exitCode: 0, truncated: true, spill: { complete: true } });
  const path = info.spill!.path!;
  expect(path.startsWith(".outputs/")).toBe(true);
  expect(path).not.toContain("bad");
  expect(result.content).toContain(path);
  expect(result.content).toContain("FIRST");
  expect(result.content).toContain("LAST");
  expect(result.content).not.toContain("MIDDLE");
  expect(info.returnedBytes).toBe(Buffer.byteLength(String(result.content)));
  expect(info.returnedBytes).toBeLessThanOrEqual(32768);
  expect(await readFile(join(cwd, path), "utf8")).toBe("FIRST" + "x".repeat(2500000) + "\nMIDDLE\n" + "y".repeat(2800000) + "LAST");
  expect((await run("Read", { file_path: path, offset: 2, limit: 1 })).content).toBe("MIDDLE");
  expect((await run("Grep", { pattern: "MIDDLE" })).content).toBe("");
  expect((await run("Glob", { pattern: "**/*.txt" })).content).toBe("");
  expect((await run("Grep", { path, pattern: "MIDDLE" })).content).toContain("MIDDLE");
  expect((await run("Glob", { path: ".outputs", pattern: "**/*.txt" })).content).toContain(".txt");
});

test("failed commands preserve stderr and host-only metadata on all three channels", async () => {
  const cwd = await workspace();
  const requests: ModelRequest[] = [];
  const seen: ToolOutputMetadata[] = [];
  const trace: unknown[] = [];
  const command = 'head -c 5242880 /dev/zero | tr "\\000" x; printf FINAL_ERROR >&2; exit 1';
  const agent = createAgent({
    model: "mock", workspace: { cwd, output: { maxInlineBytes: 1024 } },
    hooks: { onToolResult(ctx) { if (ctx.outputMetadata) seen.push(ctx.outputMetadata); } },
    tracer: { onEvent(e) { if (e.type === "tool_result") trace.push(e.data.outputMetadata); } },
    modelClient: { async createMessage(r) {
      requests.push(r);
      return { role: "assistant", content: requests.length === 1
        ? [{ type: "tool_use", id: "call1", name: "Bash", input: { command } }]
        : [{ type: "text", text: "done" }] };
    } },
  });
  for await (const e of agent.query("run", { includeToolUseResult: false })) {
    if (e.type === "user") {
      expect(e.tool_output_metadata?.call1).toEqual(seen[0]);
      expect(e.tool_use_result).toBeUndefined();
      expect(e.error?.message).toContain("FINAL_ERROR");
    }
  }
  expect(seen).toHaveLength(1);
  expect(trace).toEqual(seen);
  expect(seen[0]).toMatchObject({ exitCode: 1, stdoutBytes: 5242880, stderrBytes: 11, spill: { complete: true } });
  expect(seen[0]!.returnedBytes).toBeLessThanOrEqual(1024);
  const result = requests[1]!.messages.at(-1)!.content;
  expect(result).toEqual([{ type: "tool_result", tool_use_id: "call1", is_error: true, content: expect.stringContaining("FINAL_ERROR") }]);
});

test("file size, aggregate bytes and file count stop writes without blocking the producer", async () => {
  const cwd = await workspace();
  const run = tools(cwd, { maxSpillFileBytes: 5000, maxTotalSpillBytes: 7000, maxSpillFiles: 2, maxInlineBytes: 512 });
  const input = { command: "head -c 500000 /dev/zero; echo FINISHED" };
  const results = [];
  for (let i = 0; i < 3; i++) results.push(await run("Bash", input));
  expect(results.map(r => r.outputMetadata?.spill?.storedBytes)).toEqual([5000, 2000, 0]);
  expect(results.map(r => r.outputMetadata?.spill?.incompleteReason)).toEqual(["file_size_limit", "total_size_limit", "file_count_limit"]);
  for (const r of results) {
    expect(r.content).toContain("FINISHED");
    expect(r.content).toContain("not saved");
    expect(r.outputMetadata!.spill!.complete).toBe(false);
    expect(r.outputMetadata!.exitCode).toBe(0);
    expect(r.outputMetadata!.returnedBytes).toBeLessThanOrEqual(512);
  }
  expect(results[2]!.outputMetadata!.spill!.path).toBeUndefined();
  expect(results[0]!.outputMetadata!.spill!.path).not.toBe(results[1]!.outputMetadata!.spill!.path);
});

test("single-line JSON supports lossless UTF-8 byte continuation and bounded literal search", async () => {
  const cwd = await workspace();
  const run = tools(cwd, { maxLineChars: 2000 });
  const text = JSON.stringify({ t: "文a😃".repeat(330000) + "NEEDLE" + "b汉字".repeat(380000) });
  await writeFile(join(cwd, "big.json"), text);
  let at = 0;
  const parts = [];
  do {
    const r = await run("Read", { file_path: "big.json", byteOffset: at, byteLimit: 32001 });
    const info = r.outputMetadata!;
    const piece = String(r.content).split("\n[Read bytes")[0]!;
    expect(Array.from(piece).length).toBeLessThanOrEqual(2000);
    expect(info.returnedBytes).toBeLessThanOrEqual(32768);
    parts.push(piece);
    if (!info.hasMore) break;
    expect(info.nextByteOffset).toBe(at + Buffer.byteLength(piece));
    expect(info.nextByteOffset!).toBeGreaterThan(at);
    at = info.nextByteOffset!;
  } while (true);
  expect(parts.join("") === text).toBe(true);
  const hit = await run("Grep", { pattern: "NEEDLE", path: "big.json" });
  expect(hit.content).toContain("NEEDLE");
  expect(hit.outputMetadata!.truncated).toBe(true);
  await expect(run("Read", { file_path: "big.json", offset: 2, byteOffset: 3 })).rejects.toThrow("either");
}, 20000);

test("directory tools bound entries and Grep limits matches", async () => {
  const cwd = await workspace();
  await Promise.all(Array.from({ length: 20 }, (_, n) => writeFile(join(cwd, n + ".txt"), "found\nfound")));
  const run = tools(cwd, { maxListEntries: 3, maxGrepMatches: 3 });
  for (const name of ["Glob", "LS", "Grep"]) {
    const r = await run(name, { pattern: name === "Grep" ? "found" : "*.txt" });
    expect(r.outputMetadata).toMatchObject({ displayedEntries: 3, truncated: true });
  }
});

test("separate sessions, custom directory, symlink escape and unavailable output directory", async () => {
  const cwd = await workspace();
  const other = await workspace();
  const run = tools(cwd, { spillDir: "reports/generated" });
  const input = { command: "head -c 65536 /dev/zero" };
  const r = await run("Bash", input);
  const path = r.outputMetadata!.spill!.path!;
  expect(path.startsWith("reports/generated/")).toBe(true);
  const sibling = tools(cwd, { spillDir: "reports/generated" });
  await expect(sibling("Read", { file_path: path })).rejects.toThrow("another session");
  await symlink(join(cwd, path), join(cwd, "alias"));
  await expect(sibling("Read", { file_path: "alias" })).rejects.toThrow("another session");
  await expect(sibling("Write", { file_path: "alias", content: "overwrite" })).rejects.toThrow("another session");
  await expect(sibling("Edit", { file_path: "alias", old_string: "abc", new_string: "" })).rejects.toThrow("another session");
  await symlink(other, join(cwd, ".outputs"));
  const denied = await tools(cwd)("Bash", input);
  expect(denied.outputMetadata!.spill).toEqual({ storedBytes: 0, complete: false, incompleteReason: "write_failed" });
  expect(await readdir(other)).toEqual([]);
  expect(() => tools(cwd, { spillDir: "../escape" })).toThrow();
});

test.each(["timeout", "cancelled"])("Bash drains and terminates a process group on %s", async reason => {
  const cwd = await workspace();
  const abort = new AbortController();
  const pending = tools(cwd)("Bash", { command: "head -c 65536 /dev/zero; sleep 20 & wait", timeout_ms: reason === "timeout" ? 300 : 5000 },
    { toolUseId: "cancel", signal: abort.signal });
  if (reason === "cancelled") setTimeout(() => abort.abort(), 300);
  const result = await pending.catch(error => error);
  expect(result.outputMetadata.spill.complete).toBe(false);
  expect(result.outputMetadata.durationMs).toBeLessThan(4000);
  expect(result.outputMetadata[reason === "timeout" ? "timedOut" : "cancelled"]).toBe(true);
});

test.each(["read_medical_records", "Bash"])("custom %s results are never clipped", async name => {
  const text = "medical".repeat(100000);
  let turn = 0;
  const agent = createAgent({ model: "mock", workspace: name === "Bash" ? false : { cwd: await workspace(), output: { maxInlineBytes: 512 } },
    tools: [tool(name, "custom", z.object({}), () => ({ content: text }))],
    modelClient: { async createMessage() {
      return { role: "assistant", content: ++turn === 1 ? [{ type: "tool_use", name, id: "biz", input: {} }] : [{ type: "text", text: "done" }] };
    } },
  });
  for await (const message of agent.query("start")) if (message.type === "user") {
    expect(message.tool_output_metadata).toBeUndefined();
    expect(JSON.stringify(message.message).includes(text)).toBe(true);
  }
});

test("same-name agents sharing an explicit cwd get separate spill trees and quota resets per query", async () => {
  const cwd = await workspace();
  const make = () => {
    let turn = 0;
    return createAgent({ name: "worker", model: "fake", workspace: { cwd, output: { maxSpillFiles: 1, maxInlineBytes: 500 } },
      modelClient: { async createMessage() {
        return { role: "assistant", content: turn++ % 2 === 0
          ? [{ type: "tool_use", name: "Bash", id: "same", input: { command: "yes abc | head -c 2000" } }]
          : [{ type: "text", text: "done" }] };
      } } });
  };
  const a = make(), b = make();
  const collect = async (agent: typeof a) => {
    let path: string | undefined;
    for await (const event of agent.query("work")) if (event.type === "user") {
      const info = event.tool_output_metadata!.same!;
      expect(info.spill?.complete).toBe(true);
      path = info.spill?.path;
    }
    expect(path).toBeDefined();
    return path!;
  };
  const [first, second] = await Promise.all([collect(a), collect(b)]);
  expect(first.split("/")[1]).not.toBe(second.split("/")[1]);
  expect((await collect(a)).split("/")[1]).toBe(first.split("/")[1]);
});

test("per-call metadata survives parallel batches, including a hook replacing content", async () => {
  const cwd = await workspace();
  await writeFile(join(cwd, "a"), "测试".repeat(10000));
  let turn = 0;
  const agent = createAgent({ model: "fake", workspace: { cwd, output: { maxInlineBytes: 512 } },
    hooks: { onToolResult({ result, toolUseId }) {
      if (toolUseId === "two") return { ...result, content: "hidden" };
    } },
    modelClient: { async createMessage() {
      return { role: "assistant", content: turn++ ? [{ type: "text", text: "done" }] :
        ["one", "two"].map(id => ({ type: "tool_use" as const, name: "Read", id, input: { file_path: "a" } })) };
    } },
  });
  for await (const e of agent.query("run")) if (e.type === "user") {
    expect(e.tool_output_metadata!.one!.returnedBytes).toBeLessThanOrEqual(512);
    expect(e.tool_output_metadata!.two!.returnedBytes).toBe(6);
    expect(e.tool_output_metadata!.one!.hasMore).toBe(true);
    expect(JSON.stringify(e.message)).not.toContain("outputMetadata");
  }
});

test("explicit byte windows and short previews do not split UTF-8", async () => {
  const cwd = await workspace();
  const run = tools(cwd, { maxInlineBytes: 512, headPreviewBytes: 5, tailPreviewBytes: 5 });
  const body = "甲乙丙丁".repeat(500);
  await writeFile(join(cwd, "data"), body);
  const r = await run("Bash", { command: "cat data" });
  expect(r.content).not.toContain("�");
  expect(r.content).toContain("甲");
  expect(r.content).toContain("丁");
  const page = await run("Read", { file_path: "data", byteLimit: 7 });
  expect(page.outputMetadata).toMatchObject({ nextByteOffset: 6, truncated: false, hasMore: true });
  await expect(run("Read", { file_path: "data", byteOffset: 1 })).rejects.toThrow("UTF-8");
  await expect(run("Read", { file_path: "data", byteLimit: 1 })).rejects.toThrow("byteLimit");
});

test("workspace policy enforces write roots and invalid options fail early", async () => {
  const cwd = await workspace();
  const outside = await workspace();
  const bash = createAgentWorkspaceTools({ cwd, allowedDirectories: [outside] }).find(item => item.name === "Bash")!;
  const result = await bash.handler({ command: "head -c 40000 /dev/zero" }, { toolUseId: "test" });
  expect(result.outputMetadata?.spill?.incompleteReason).toBe("write_failed");
  expect(await readdir(cwd)).toEqual([]);
  expect(() => tools(cwd, { maxInlineBytes: -1 })).toThrow();
  expect(() => tools(cwd, { maxSpillFiles: 2.5 })).toThrow();
});

test("Read distinguishes requested pages from SDK clipping", async () => {
  const cwd = await workspace();
  const maxInlineBytes = 256;
  const run = tools(cwd, { maxInlineBytes, maxLineChars: 10 });
  await writeFile(join(cwd, "lines"), "1234\n".repeat(100));
  const read = async (range: { offset?: number; limit?: number; byteOffset?: number; byteLimit?: number }) =>
    (await run("Read", { file_path: "lines", ...range })).outputMetadata!;

  const normal = { truncated: false, hasMore: true, nextByteOffset: 10 };
  expect(await read({ offset: 1, limit: 2 })).toMatchObject(normal);
  expect(await read({ byteOffset: 0, byteLimit: 10 })).toMatchObject(normal);
  expect(await read({ byteOffset: 490, byteLimit: 500 })).toMatchObject({ truncated: false, hasMore: false });
  for (const range of [{}, { limit: 100 }, { byteLimit: maxInlineBytes + 100 }, { byteLimit: maxInlineBytes }]) {
    const meta = await read(range);
    expect(meta).toMatchObject({ truncated: true, hasMore: true });
    expect(meta.nextByteOffset!).toBeLessThan(maxInlineBytes);
    expect(meta.returnedBytes).toBeLessThanOrEqual(maxInlineBytes);
  }

  await writeFile(join(cwd, "lines"), "x".repeat(50));
  expect(await read({ byteLimit: 20 })).toMatchObject({ truncated: true, hasMore: true, nextByteOffset: 10 });
});

function directContext(runId: string): ToolExecutionContext {
  return { toolUseId: "spill", trace: { sessionId: "manual", runId } };
}

test("direct workspace tools share file counts within each run and isolate distinct run IDs", async () => {
  const run = tools(await workspace(), { maxInlineBytes: 256, maxSpillFiles: 1 });
  const spill = async (id: string) =>
    (await run("Bash", { command: "head -c 512 /dev/zero" }, directContext(id))).outputMetadata!.spill!;
  for (const id of ["a", "b", "c"]) expect((await spill(id)).complete).toBe(true);
  for (const id of ["b", "a", "c"]) expect((await spill(id)).incompleteReason).toBe("file_count_limit");
});

test("manual budgets evict the least recently used idle run after 1024 entries", async () => {
  const policy = createOutputPolicy(await workspace(), { maxSpillFiles: 1 });
  const writer = (id: string) => policy.writer(directContext(id), () => {});
  const spill = async (id: string) => {
    const w = writer(id);
    await w.start();
    return w.finish();
  };
  expect((await spill("hot")).complete).toBe(true);
  expect((await spill("cold")).complete).toBe(true);
  // Exercise the same acquisition path without spawning a thousand processes.
  for (let i = 0; i < 1022; i++) await writer(String(i)).finish();
  expect((await spill("hot")).incompleteReason).toBe("file_count_limit");
  await writer("new").finish();
  expect((await spill("hot")).incompleteReason).toBe("file_count_limit");
  expect((await spill("cold")).complete).toBe(true);
});

test("manual budgets pin concurrent writers, refuse overflow, then release capacity", async () => {
  const policy = createOutputPolicy(await workspace(), { maxSpillFiles: 1 });
  const writer = (id: string) => policy.writer(directContext(id), () => {});
  const first = writer("shared");
  await first.start();
  const second = writer("shared");
  await first.finish();
  const busy = Array.from({ length: 1023 }, (_, i) => writer(String(i)));
  const overflow = writer("new");
  await overflow.start();
  expect(await overflow.finish()).toEqual({ storedBytes: 0, complete: false, incompleteReason: "budget_capacity" });
  const managed = policy.writer({ toolUseId: "managed", trace: workspaceRunTrace("manual", "new") }, () => {});
  await managed.start();
  expect((await managed.finish()).complete).toBe(true);
  await busy[0]!.finish("cancelled");
  const retry = writer("new");
  await retry.start();
  expect((await retry.finish()).complete).toBe(true);
  const same = writer("shared");
  await same.start();
  expect((await same.finish()).incompleteReason).toBe("file_count_limit");
  await second.finish();
  await Promise.all(busy.slice(1).map(w => w.finish()));
});
