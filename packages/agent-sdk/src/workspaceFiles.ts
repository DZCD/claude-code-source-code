import { open, opendir, stat } from "node:fs/promises";
import { basename, join, relative, sep } from "node:path";
import type { ToolExecutionContext } from "./index.js";
import { fit, output, prefix, type Limits, type OutputPolicy } from "./workspaceOutput.js";

type ReadRange = { offset?: number; limit?: number; byteOffset?: number; byteLimit?: number };

async function lineStart(file: Awaited<ReturnType<typeof open>>, lines: number, signal?: AbortSignal) {
  if (!lines) return 0;
  const buffer = Buffer.alloc(65536);
  let position = 0;
  while (true) {
    signal?.throwIfAborted();
    const { bytesRead } = await file.read(buffer, 0, buffer.length, position);
    if (!bytesRead) return position;
    let cursor = 0;
    while (cursor < bytesRead) {
      const lf = buffer.indexOf(10, cursor);
      if (lf < 0 || lf >= bytesRead) break;
      cursor = lf + 1;
      if (--lines === 0) return position + cursor;
    }
    position += bytesRead;
  }
}

export async function readWindow(path: string, range: ReadRange, limits: Limits, signal?: AbortSignal) {
  const byLine = range.offset !== undefined || range.limit !== undefined;
  if (byLine && (range.byteOffset !== undefined || range.byteLimit !== undefined)) {
    throw new Error("Use either offset/limit or byteOffset/byteLimit, not both");
  }
  const file = await open(path, "r");
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new Error("Read requires a regular file");
    const start = range.byteOffset ?? await lineStart(file, (range.offset ?? 1) - 1, signal);
    const limit = Math.min(limits.maxInlineBytes, range.byteLimit ?? Infinity);
    const buffer = Buffer.alloc(Math.max(0, Math.min(info.size - start, limit + 1)));
    let n = 0;
    while (n < buffer.length) {
      signal?.throwIfAborted();
      const { bytesRead } = await file.read(buffer, n, buffer.length - n, start + n);
      if (!bytesRead) break;
      n += bytesRead;
    }
    if (n && (buffer[0]! & 0xc0) === 0x80) throw new Error("byteOffset must start on a UTF-8 character boundary");
    let bytes = prefix(buffer.subarray(0, n), limit);
    if (n && !bytes.length) throw new Error("byteLimit cannot fit the next UTF-8 character; use at least 4 bytes");
    // UTF-8 alignment at a requested page boundary is normal pagination.
    const pageBytes = bytes.length;
    let lines = 0, chars = 0;
    for (let i = 0; i < bytes.length; i++) {
      const byte = bytes[i]!;
      if (byte === 10) {
        chars = 0;
        if (++lines === range.limit) {
          const content = bytes.subarray(0, i).toString().replace(/\r?\n/g, "\n").replace(/\r$/, "");
          return output(fit(content, limits.maxInlineBytes), { originalBytes: info.size, truncated: Buffer.byteLength(content) > limits.maxInlineBytes, hasMore: start + i + 1 < info.size,
            nextByteOffset: start + i + 1 });
        }
      } else if ((byte & 0xc0) !== 0x80 && ++chars > limits.maxLineChars) {
        bytes = bytes.subarray(0, i);
        break;
      }
    }
    const hasMore = start + bytes.length < info.size;
    const format = (bytes: Buffer) => byLine ? bytes.toString().replace(/\r\n/g, "\n") : bytes.toString();
    if (!hasMore) return output(fit(format(bytes), limits.maxInlineBytes), { originalBytes: info.size, truncated: false, hasMore });
    const notice = (length: number) => `\n[Read bytes ${start}..${start + length} of ${info.size}; nextByteOffset=${start + length}; hasMore=true]`;
    bytes = prefix(bytes, limits.maxInlineBytes - Buffer.byteLength(notice(bytes.length)));
    return output(fit(format(bytes) + notice(bytes.length), limits.maxInlineBytes), {
      originalBytes: info.size,
      truncated: (range.byteLimit ?? Infinity) > limits.maxInlineBytes || bytes.length < pageBytes,
      nextByteOffset: start + bytes.length, hasMore,
    });
  } finally { await file.close(); }
}

function collector(maxEntries: number, maxBytes: number) {
  const rows: string[] = [];
  let size = 0;
  return {
    add(line: string) {
      const charge = Buffer.byteLength(line) + (rows.length ? 1 : 0);
      if (rows.length >= maxEntries) return false;
      if (size + charge > maxBytes) {
        if (!rows.length) {
          rows.push(fit(line, maxBytes - 96));
          size = Buffer.byteLength(rows[0]!);
        }
        return false;
      }
      rows.push(line);
      size += charge;
      return true;
    },
    finish(note = "", sort = false) {
      if (sort) rows.sort();
      const message = () => note ? `\n[Truncated: ${rows.length} shown. ${note}]` : "";
      while (rows.length > 1 && size + Buffer.byteLength(message()) > maxBytes) {
        size -= Buffer.byteLength(rows.pop()!) + (rows.length ? 1 : 0);
      }
      const content = fit(rows.join("\n"), maxBytes - Buffer.byteLength(message())) + fit(message(), maxBytes);
      return output(content, { truncated: !!note, displayedEntries: rows.length, ...(!note ? { originalBytes: size } : {}) });
    },
  };
}

async function* files(base: string, policy: OutputPolicy, ctx: ToolExecutionContext): AsyncGenerator<string> {
  const directory = await opendir(base);
  for await (const entry of directory) {
    ctx.signal?.throwIfAborted();
    const path = join(base, entry.name);
    if (entry.name === ".git" || entry.name === "node_modules" || policy.skip(path, ctx)) continue;
    if (entry.isDirectory()) yield* files(path, policy, ctx);
    else if (entry.isFile()) yield path;
  }
}

export async function listWindow(
  base: string, policy: OutputPolicy, ctx: ToolExecutionContext, glob?: RegExp,
) {
  const rows = collector(policy.limits.maxListEntries, policy.limits.maxInlineBytes);
  const more = "Narrow the path or pattern.";
  if (!glob) {
    for await (const entry of await opendir(base)) {
      ctx.signal?.throwIfAborted();
      if (policy.skip(join(base, entry.name), ctx)) continue;
      if (!rows.add(entry.name + (entry.isDirectory() ? "/" : ""))) return rows.finish(more, true);
    }
  } else {
    const directory = (await stat(base)).isDirectory();
    for await (const path of directory ? files(base, policy, ctx) : [base]) {
      const name = directory ? relative(base, path).split(sep).join("/") : basename(path);
      if (glob.test(name) && !rows.add(name)) return rows.finish(more, true);
    }
  }
  return rows.finish("", true);
}

// Normal lines retain JavaScript regexp semantics. A huge line is scanned in
// bounded overlapping windows for literal patterns. Never claim an incomplete
// regexp search was exhaustive.
async function* lineWindows(path: string, overlap: number, signal?: AbortSignal) {
  const file = await open(path, "r");
  try {
    if (!(await file.stat()).isFile()) return;
    const stream = file.createReadStream({ autoClose: false, encoding: "utf8", highWaterMark: 65536, signal });
    let current = "", number = 1, continued = false;
    for await (const chunk of stream) {
      const parts = (chunk as string).split("\n");
      for (let i = 0; i < parts.length; i++) {
        current += parts[i];
        if (i < parts.length - 1) {
          yield { text: current.replace(/\r$/, ""), number, partial: continued };
          number++;
          current = "";
          continued = false;
        } else if (current.length >= 131072) {
          yield { text: current, number, partial: true };
          continued = true;
          current = current.slice(-overlap);
        }
      }
    }
    yield { text: current, number, partial: continued };
  } finally { await file.close(); }
}

export async function grepWindow(
  base: string, policy: OutputPolicy, ctx: ToolExecutionContext, pattern: string, include?: RegExp,
) {
  const { maxGrepMatches, maxInlineBytes, maxLineChars } = policy.limits;
  const rows = collector(maxGrepMatches, maxInlineBytes);
  const matcher = new RegExp(pattern);
  const literal = pattern.length <= 65536 && !/[.*+?^$()|[\]{}\\]/.test(pattern);
  const directory = (await stat(base)).isDirectory();
  const notices = new Set<string>();
  for await (const path of directory ? files(base, policy, ctx) : [base]) {
    const name = directory ? relative(base, path).split(sep).join("/") : basename(path);
    if (include && !include.test(name)) continue;
    let matched = 0;
    try {
      await policy.inspect(path, ctx);
      for await (const line of lineWindows(path, Math.max(1, pattern.length - 1), ctx.signal)) {
        if (line.number === matched) continue;
        if (line.partial && !literal) {
          notices.add("Long lines skipped; use a literal or Read by byte.");
          continue;
        }
        const at = literal ? line.text.indexOf(pattern) : line.text.search(matcher);
        if (at < 0) continue;
        matched = line.number;
        const points = Array.from(line.text);
        const start = Math.max(0, Array.from(line.text.slice(0, at)).length - Math.floor(maxLineChars / 4));
        const short = line.partial || points.length > maxLineChars;
        if (short) notices.add("Long lines clipped.");
        const sample = short ? points.slice(start, start + maxLineChars).join("") : line.text;
        if (!rows.add(name + ":" + line.number + ":" + sample)) {
          notices.add("Narrow the path or pattern.");
          return rows.finish([...notices].join(" "));
        }
      }
    } catch (error) {
      ctx.signal?.throwIfAborted();
      if (!directory) throw error;
      notices.add("Some files unreadable.");
    }
  }
  return rows.finish([...notices].join(" "));
}
