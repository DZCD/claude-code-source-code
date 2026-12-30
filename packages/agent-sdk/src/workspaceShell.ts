import { spawn } from "node:child_process";
import type { ToolExecutionContext } from "./index.js";
import { fit, output, prefix, suffix, type OutputPolicy, type ToolOutputMetadata } from "./workspaceOutput.js";

export class WorkspaceCommandError extends Error {
  constructor(message: string, readonly outputMetadata: ToolOutputMetadata) { super(message); }
}

function previewStream(headBytes: number, tailBytes: number) {
  const head = Buffer.alloc(headBytes);
  let count = 0;
  let tail: Buffer = Buffer.alloc(0);
  return {
    push(chunk: Buffer) {
      if (count < headBytes) chunk.copy(head, count, 0, headBytes - count);
      count += chunk.length;
      if (tailBytes) tail = chunk.length >= tailBytes
        ? Buffer.from(chunk.subarray(chunk.length - tailBytes))
        : Buffer.concat([tail.subarray(Math.max(0, tail.length + chunk.length - tailBytes)), chunk]);
    },
    size: () => count,
    first: () => head.subarray(0, Math.min(count, headBytes)),
    last: () => tail,
  };
}

export async function runWorkspaceShell(
  policy: OutputPolicy, cwd: string, command: string, timeoutMs: number,
  context: ToolExecutionContext, authorize: (path: string) => void,
) {
  const { limits } = policy;
  const max = limits.maxInlineBytes;
  const started = Date.now();
  const windows = process.platform === "win32";
  context.signal?.throwIfAborted();
  const child = spawn(windows ? "cmd.exe" : "/bin/sh", windows ? ["/d", "/s", "/c", command] : ["-c", command], {
    cwd, detached: !windows, stdio: ["ignore", "pipe", "pipe"], windowsHide: true,
  });
  const closed = new Promise<number | null>((resolve, reject) => {
    child.once("error", reject);
    child.once("close", resolve);
  });
  let stopped: "cancelled" | "timeout" | undefined;
  const stop = (reason: typeof stopped) => {
    if (stopped || !child.pid) return;
    stopped = reason;
    if (windows) {
      const killer = spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true });
      killer.on("error", () => child.kill("SIGKILL"));
      killer.on("exit", code => { if (code) child.kill("SIGKILL"); });
    } else {
      try { process.kill(-child.pid, "SIGKILL"); } catch { child.kill("SIGKILL"); }
    }
  };
  const cancel = () => stop("cancelled");
  const timer = setTimeout(() => stop("timeout"), timeoutMs);
  context.signal?.addEventListener("abort", cancel, { once: true });
  const head = Math.min(max, limits.headPreviewBytes);
  const tail = Math.min(max, limits.tailPreviewBytes);
  const stdout = previewStream(head, tail);
  const stderr = previewStream(head, tail);
  const pending: { chunk: Buffer; error: boolean }[] = [];
  let spill: ReturnType<OutputPolicy["writer"]> | undefined;
  let writes = Promise.resolve();
  // At most one pending chunk per pipe once the inline budget is exceeded.
  // Both readers share one ordered writer and continue draining after a cap.
  async function consume(stream: typeof child.stdout, error: boolean) {
    for await (const chunk of stream as AsyncIterable<Buffer>) {
      (error ? stderr : stdout).push(chunk);
      if (!spill && stdout.size() + stderr.size() <= max) {
        pending.push({ chunk, error });
        continue;
      }
      if (!spill) {
        const writer = spill = policy.writer(context, authorize);
        writes = (async () => {
          await writer.start();
          for (const entry of pending) await writer.write(entry.chunk);
          pending.length = 0;
        })();
      }
      const writer = spill;
      writes = writes.then(() => writer.write(chunk));
      await writes;
    }
  }
  let exit: number | null;
  try {
    [exit] = await Promise.all([closed, consume(child.stdout, false), consume(child.stderr, true)]);
  } catch (error) {
    stop("cancelled");
    await writes.catch(() => {});
    await spill?.finish("cancelled");
    throw error;
  } finally {
    clearTimeout(timer);
    context.signal?.removeEventListener("abort", cancel);
  }
  const info = await spill?.finish(stopped);
  const size = stdout.size() + stderr.size();
  const state = stopped ?? (exit === null ? "terminated" : "exit " + exit);
  let text: string;
  if (!info) {
    const channel = (error: boolean) => Buffer.concat(pending.filter(entry => entry.error === error).map(entry => entry.chunk)).toString();
    text = channel(false) + channel(true);
    if (stopped || (exit !== 0 && !text)) text = state + (text ? "\n" + text : "");
    text = fit(text, max);
  } else {
    const missing = info.complete ? "" : `Incomplete: ${info.incompleteReason}; ${size - info.storedBytes} captured bytes not saved.\n`;
    const location = info.path ? "Read/Grep: " + info.path : "No file saved";
    let header = `${state}; ${size} bytes. ${location}\n${missing}`;
    if (Buffer.byteLength(header) > max - 24) {
      header = `${state} ${size}B ${info.complete ? "" : "partial "}${info.path ?? missing}\n`;
    }
    const marker = "\n... omitted ...\n";
    const errLabel = stderr.size() ? "\nstderr:\n" : "";
    const free = Math.max(0, max - Buffer.byteLength(header + marker + errLabel));
    // Reserve stderr independently, even when stdout consumed the whole cap.
    const errBudget = stdout.size() ? Math.ceil(free / 2) : Math.ceil(free * 2 / 3);
    const err = fit(suffix(stderr.last(), errBudget).toString(), errBudget);
    const available = free - Buffer.byteLength(err);
    const leading = stdout.size() ? stdout : stderr;
    const startBudget = Math.min(head, stdout.size() && tail ? Math.ceil(available / 2) : available,
      leading.size() - (stdout.size() ? 0 : Buffer.byteLength(err)));
    // Streaming decode leaves an incomplete UTF-8 prefix out of the preview.
    const decoder = new TextDecoder("utf-8");
    const start = fit(decoder.decode(prefix(leading.first(), startBudget), { stream: true }), startBudget);
    const remaining = Math.min(available - Buffer.byteLength(start), stdout.size() - (stdout.size() ? Buffer.byteLength(start) : 0));
    const end = fit(suffix(stdout.last(), remaining).toString(), remaining);
    text = fit(header + start + marker + end + errLabel + err, max);
  }
  const result = output(text, {
    originalBytes: size, stdoutBytes: stdout.size(), stderrBytes: stderr.size(),
    durationMs: Date.now() - started, truncated: !!info || Buffer.byteLength(text) < size,
    ...(exit === null ? {} : { exitCode: exit }), ...(info ? { spill: info } : {}),
    ...(stopped === "timeout" ? { timedOut: true } : {}), ...(stopped === "cancelled" ? { cancelled: true } : {}),
  });
  if (exit !== 0 || stopped) throw new WorkspaceCommandError(text, result.outputMetadata);
  return result;
}
