import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, open, realpath, type FileHandle } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import type { ToolExecutionContext } from "./index.js";

export type WorkspaceOutputOptions = {
  maxInlineBytes?: number;
  headPreviewBytes?: number;
  tailPreviewBytes?: number;
  maxSpillFileBytes?: number;
  maxTotalSpillBytes?: number;
  maxSpillFiles?: number;
  spillDir?: string;
  maxLineChars?: number;
  maxGrepMatches?: number;
  maxListEntries?: number;
};

export type SpillInfo = {
  path?: string;
  storedBytes: number;
  complete: boolean;
  incompleteReason?: "file_size_limit" | "total_size_limit" | "file_count_limit" | "budget_capacity" | "write_failed" | "cancelled" | "timeout";
};

export type ToolOutputMetadata = {
  originalBytes?: number;
  returnedBytes: number;
  truncated: boolean;
  spill?: SpillInfo;
  exitCode?: number;
  durationMs?: number;
  stdoutBytes?: number;
  stderrBytes?: number;
  nextByteOffset?: number;
  hasMore?: boolean;
  displayedEntries?: number;
  timedOut?: boolean;
  cancelled?: boolean;
};

const defaults: Required<WorkspaceOutputOptions> = {
  maxInlineBytes: 32 * 1024, headPreviewBytes: 4096, tailPreviewBytes: 4096,
  maxSpillFileBytes: 64 * 1024 * 1024, maxTotalSpillBytes: 256 * 1024 * 1024,
  maxSpillFiles: 100, spillDir: ".outputs", maxLineChars: 2000, maxGrepMatches: 100, maxListEntries: 200,
};

export type Limits = typeof defaults;
type Budget = { files: number; bytes: number };
const maxManualBudgets = 1024;
type ManualBudget = Budget & { writers: number };
type Trace = NonNullable<ToolExecutionContext["trace"]>;

// All tool calls in a query share this object. The budget dies with the query.
const runs = new WeakMap<Trace, Budget>();
export function workspaceRunTrace(sessionId: string, runId: string): Trace {
  const trace = Object.freeze({ sessionId, runId });
  runs.set(trace, { files: 0, bytes: 0 });
  return trace;
}

export function prefix(bytes: Buffer, limit: number): Buffer {
  let end = Math.min(bytes.length, Math.max(0, limit));
  while (end && end < bytes.length && (bytes[end]! & 0xc0) === 0x80) end--;
  return bytes.subarray(0, end);
}

export function suffix(bytes: Buffer, limit: number): Buffer {
  let start = Math.max(0, bytes.length - Math.max(0, limit));
  while (start < bytes.length && (bytes[start]! & 0xc0) === 0x80) start++;
  return bytes.subarray(start);
}

export function fit(text: string, limit: number): string {
  return prefix(Buffer.from(text), limit).toString();
}

export function output(content: string, data: Omit<ToolOutputMetadata, "returnedBytes">) {
  return { content, outputMetadata: { ...data, returnedBytes: Buffer.byteLength(content) } };
}

const fingerprint = (id: string) => createHash("sha256").update(id).digest("hex").slice(0, 24);
const privateDirectory = /^al-session-[a-f0-9]{24}$/i;

export function createOutputPolicy(cwd: string, options: WorkspaceOutputOptions = {}) {
  const limits = { ...defaults };
  for (const [key, value] of Object.entries(options)) {
    if (!Object.hasOwn(defaults, key)) throw new Error("Unknown workspace.output option: " + key);
    if (value === undefined) continue;
    if (key === "spillDir") {
      if (typeof value !== "string" || !value.trim() || isAbsolute(value) || /[\x00-\x1f]/.test(value)
          || value.split(sep).some(part => !part || part === "." || part === ".." || privateDirectory.test(part))) {
        throw new Error("workspace.output.spillDir must be a relative subdirectory");
      }
      limits.spillDir = value;
    } else {
      const optional = ["headPreviewBytes", "tailPreviewBytes", "maxSpillFiles", "maxSpillFileBytes", "maxTotalSpillBytes"].includes(key);
      if (typeof value !== "number" || !Number.isSafeInteger(value) || value < (optional ? 0 : 1)) {
        throw new Error("Invalid workspace.output." + key);
      }
      limits[key as Exclude<keyof Limits, "spillDir">] = value;
    }
  }
  if (limits.maxInlineBytes < 128 || limits.maxInlineBytes > 64 * 1024 * 1024) {
    throw new Error("workspace.output.maxInlineBytes must be 128..67108864");
  }
  const root = resolve(cwd, limits.spillDir);
  if (Buffer.byteLength(limits.spillDir) + 115 > limits.maxInlineBytes) {
    throw new Error("workspace.output.spillDir is too long for maxInlineBytes");
  }
  let canonicalRoot: string | undefined;
  const direct = randomUUID();
  const manualBudgets = new Map<string, ManualBudget>();

  // Direct handlers have no run-end event. Keep the most recently used
  // counters and pin them until every concurrent writer has closed.
  function acquireManualBudget(key: string) {
    let budget = manualBudgets.get(key);
    if (budget) {
      manualBudgets.delete(key);
    } else {
      if (manualBudgets.size >= maxManualBudgets) {
        for (const [candidate, entry] of manualBudgets) {
          if (entry.writers) continue;
          manualBudgets.delete(candidate);
          break;
        }
        if (manualBudgets.size >= maxManualBudgets) return undefined;
      }
      budget = { files: 0, bytes: 0, writers: 0 };
    }
    budget.writers++;
    manualBudgets.set(key, budget);
    return budget;
  }

  const owner = (ctx: ToolExecutionContext) => "al-session-" + fingerprint(ctx.trace?.sessionId ?? direct);
  const checkOwner = (path: string, ctx: ToolExecutionContext) => {
    if (path.match(/al-session-[a-f0-9]{24}/gi)?.some(part => part !== owner(ctx))) {
      throw new Error("Output belongs to another session");
    }
  };
  const inspect = async (path: string, ctx: ToolExecutionContext) => {
    checkOwner(path, ctx);
    const canonical = await realpath(path);
    canonicalRoot ??= join(await realpath(cwd), limits.spillDir);
    checkOwner(canonical, ctx);
    return canonical;
  };
  // A new file may still have a symlinked ancestor in another session.
  async function checkWrite(path: string, ctx: ToolExecutionContext) {
    checkOwner(path, ctx);
    for (let cursor = path; ; cursor = dirname(cursor)) {
      try {
        await lstat(cursor);
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === "ENOENT" && cursor !== dirname(cursor)) continue;
        throw error;
      }
      checkOwner(await realpath(cursor), ctx);
      return;
    }
  }
  const skip = (path: string, ctx: ToolExecutionContext) =>
    path === root || path === canonicalRoot || (privateDirectory.test(basename(path)) && basename(path) !== owner(ctx));

  function writer(ctx: ToolExecutionContext, authorize: (path: string) => void) {
    const run = fingerprint(ctx.trace?.runId ?? direct).slice(0, 16);
    const session = owner(ctx);
    const key = session + "/" + run;
    const managed = ctx.trace && runs.get(ctx.trace);
    let manual = managed ? undefined : acquireManualBudget(key);
    const budget = managed ?? manual;
    const info: SpillInfo = { storedBytes: 0, complete: false };
    let file: FileHandle | undefined;
    async function start() {
      if (!budget) { info.incompleteReason = "budget_capacity"; return; }
      if (budget.files >= limits.maxSpillFiles) { info.incompleteReason = "file_count_limit"; return; }
      if (budget.bytes >= limits.maxTotalSpillBytes) { info.incompleteReason = "total_size_limit"; return; }
      if (!limits.maxSpillFileBytes) { info.incompleteReason = "file_size_limit"; return; }
      budget.files++;
      try {
        const dir = join(root, session, run);
        const path = join(dir, randomUUID().replaceAll("-", "") + ".txt");
        authorize(path);
        let cursor = cwd;
        let canonical = await realpath(cwd);
        for (const part of relative(cwd, dir).split(sep)) {
          cursor = join(cursor, part);
          canonical = join(canonical, part);
          await mkdir(cursor, { mode: 0o700 }).catch(error => {
            if (error.code !== "EEXIST") throw error;
          });
          if (!(await lstat(cursor)).isDirectory() || await realpath(cursor) !== canonical) {
            throw new Error("Unsafe output directory");
          }
        }
        file = await open(path, "wx", 0o600);
        info.path = relative(cwd, path).split(sep).join("/");
      } catch {
        budget.files--;
        info.incompleteReason = "write_failed";
      }
    }
    async function write(chunk: Buffer) {
      if (!budget || !file || info.incompleteReason) return;
      const left = limits.maxSpillFileBytes - info.storedBytes;
      const available = limits.maxTotalSpillBytes - budget.bytes;
      const size = Math.min(chunk.length, left, available);
      budget.bytes += size;
      let offset = 0;
      try {
        while (offset < size) {
          const { bytesWritten } = await file.write(chunk, offset, size - offset);
          if (!bytesWritten) throw new Error("Short write");
          offset += bytesWritten;
          info.storedBytes += bytesWritten;
        }
        if (size < chunk.length) info.incompleteReason = left <= available ? "file_size_limit" : "total_size_limit";
      } catch {
        budget.bytes -= size - offset;
        info.incompleteReason = "write_failed";
      }
    }
    async function finish(reason?: SpillInfo["incompleteReason"]) {
      try { await file?.close(); } catch { info.incompleteReason = "write_failed"; }
      if (manual) {
        manual.writers--;
        manual = undefined;
      }
      if (reason && !info.incompleteReason) info.incompleteReason = reason;
      info.complete = Boolean(info.path && !info.incompleteReason);
      return info;
    }
    return { start, write, finish };
  }
  return { limits, inspect, checkOwner, checkWrite, skip, writer };
}

export type OutputPolicy = ReturnType<typeof createOutputPolicy>;
