import { constants } from "node:fs";
import { lstat, mkdir, open, readFile, rename, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { randomUUID } from "node:crypto";
import {
  DictionaryIndex,
  normalizeWord,
  validWord,
  wordsFromPrompt,
  type CommonWords,
  type DictionaryState,
  type WordStats,
  type PrefixStats,
} from "./lexicon.ts";
import { acquireDictionaryLock } from "./lock.ts";
import type { Suggestion } from "../completion/types.ts";

interface Options {
  common?: CommonWords;
  now?: () => number;
  read?: (path: string) => Promise<string>;
  debounceMs?: number;
  lockTimeoutMs?: number;
  onDiagnostic?: (message: string) => void;
}
type Delta =
  | { words: string[]; at: number }
  | { prefix: string; suffix: string; at: number };
const empty = (): DictionaryState => ({ words: [], pairs: [] });

async function openPrivatePath(path: string, directory = false) {
  // Check and tighten permissions on the opened object without following a symlink.
  const flags =
    constants.O_RDONLY |
    constants.O_NOFOLLOW |
    (directory ? constants.O_DIRECTORY : constants.O_NONBLOCK);
  const handle = await open(path, flags).catch(
    (error: NodeJS.ErrnoException) => {
      if (error.code !== "ENOENT") throw error;
    },
  );
  if (!handle) return;
  try {
    const info = await handle.stat();
    if (
      info.uid !== process.getuid!() ||
      (directory ? !info.isDirectory() : !info.isFile() || info.nlink > 1)
    )
      throw new Error(`Cannot secure dictionary storage at ${path}`);
    const mode = directory ? 0o700 : 0o600;
    if ((info.mode & 0o7777) !== mode) {
      await handle.chmod(mode);
      if (((await handle.stat()).mode & 0o7777) !== mode)
        throw new Error(`Cannot set private dictionary permissions at ${path}`);
    }
    return handle;
  } catch (error) {
    await handle.close();
    throw error;
  }
}

export class PersonalDictionaryStore {
  private path: string;
  private options: Options;
  private index = new DictionaryIndex([]);
  private pending: Delta[] = [];
  private loading?: Promise<void>;
  private writing: Promise<void> = Promise.resolve();
  private closing?: Promise<void>;
  private timer?: ReturnType<typeof setTimeout>;
  private closed = false;
  private loaded = false;
  private warnings = new Set<string>();
  private now: () => number;
  constructor(path: string, options: Options = {}) {
    this.path = path;
    this.options = options;
    this.now = options.now ?? Date.now;
  }
  get status(): string {
    return this.closed ? "closed" : this.loaded ? "ready" : "loading";
  }
  private warn(message: string): void {
    if (this.warnings.has(message)) return;
    this.warnings.add(message);
    this.options.onDiagnostic?.(message);
  }

  load(): Promise<void> {
    this.loading ??= (async () => {
      let common: CommonWords = [];
      try {
        common =
          this.options.common ??
          JSON.parse(
            await readFile(
              new URL("./common-en.json", import.meta.url),
              "utf8",
            ),
          );
        if (!Array.isArray(common)) throw new Error("invalid common asset");
      } catch (e) {
        this.warn(`Dictionary common load failed: ${String(e)}`);
      }
      this.index = new DictionaryIndex(common);
      try {
        if (await this.prepareDirectory(false))
          this.index.replace(await this.readState());
      } catch (e) {
        this.warn(`Dictionary personal load failed: ${String(e)}`);
      }
      for (const delta of this.pending) this.apply(this.index, delta);
      this.loaded = true;
    })();
    return this.loading;
  }

  lookup(prefix: string): Suggestion | undefined {
    return this.loaded && !this.closed
      ? this.index.lookup(prefix, this.now())
      : undefined;
  }

  recordPrompt(text: string): void {
    const words = wordsFromPrompt(text);
    if (words.length) this.record({ words, at: this.now() });
  }
  recordAcceptance(prefix: string, suffix: string): void {
    const normalized = normalizeWord(prefix + suffix);
    if (
      !validWord(normalized) ||
      !suffix ||
      !normalized.startsWith(normalizeWord(prefix))
    )
      return;
    this.record({ prefix, suffix, at: this.now() });
  }
  private record(delta: Delta): void {
    if (this.closed) return;
    // Fail explicitly rather than grow unbounded while storage remains inaccessible.
    if (this.pending.length >= 4096) {
      this.warn(
        "Dictionary pending buffer full; new learning is paused until storage recovers",
      );
      return;
    }
    this.pending.push(delta);
    if (this.loaded) this.apply(this.index, delta);
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.timer = undefined;
      void this.persist().catch((e) =>
        this.warn(`Dictionary save failed: ${String(e)}`),
      );
    }, this.options.debounceMs ?? 2000);
    this.timer.unref();
  }
  private apply(index: DictionaryIndex, delta: Delta): void {
    if ("words" in delta) index.learnWords(delta.words, delta.at);
    else index.accept(delta.prefix, delta.suffix, delta.at);
  }

  private async prepareDirectory(create: boolean): Promise<boolean> {
    const path = dirname(this.path);
    if (create) await mkdir(path, { recursive: true, mode: 0o700 });
    if (process.platform === "win32") return true;
    const handle = await openPrivatePath(path, true);
    if (!handle) {
      if (create)
        throw new Error(`Dictionary directory disappeared at ${path}`);
      return false;
    }
    await handle.close();
    return true;
  }

  private get learningMarker(): string {
    return join(dirname(this.path), "learning-disabled");
  }

  async readLearningPreference(): Promise<boolean> {
    if (!(await this.prepareDirectory(false))) return true;
    const marker = await lstat(this.learningMarker).catch(
      (error: NodeJS.ErrnoException) => {
        if (error.code !== "ENOENT") throw error;
      },
    );
    if (!marker) return true;
    if (!marker.isFile() || marker.size !== 0)
      throw new Error(`Invalid learning preference at ${this.learningMarker}`);
    return false;
  }

  async setLearningPreference(enabled: boolean): Promise<void> {
    if (!(await this.prepareDirectory(!enabled))) return;
    if (enabled) {
      await rm(this.learningMarker, { force: true });
    } else {
      const marker = await open(this.learningMarker, "wx", 0o600).catch(
        async (error: NodeJS.ErrnoException) => {
          if (error.code !== "EEXIST" || (await this.readLearningPreference()))
            throw error;
        },
      );
      await marker?.close();
    }
  }

  private async readState(): Promise<DictionaryState> {
    let text: string;
    const handle =
      process.platform === "win32"
        ? undefined
        : await openPrivatePath(this.path);
    try {
      if (this.options.read) text = await this.options.read(this.path);
      else if (handle) text = await handle.readFile("utf8");
      else if (process.platform === "win32")
        text = await readFile(this.path, "utf8");
      else return empty();
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === "ENOENT") return empty();
      throw e;
    } finally {
      await handle?.close();
    }
    let data: { version?: number; words?: unknown; pairs?: unknown };
    try {
      data = JSON.parse(text);
    } catch {
      this.warn(
        "Dictionary state is malformed; using an empty personal dictionary",
      );
      return empty();
    }
    if (
      !data ||
      data.version !== 1 ||
      !Array.isArray(data.words) ||
      !Array.isArray(data.pairs)
    ) {
      this.warn(
        "Dictionary state version/shape is unsupported; using an empty personal dictionary",
      );
      return empty();
    }
    const time = this.now();
    const validCount = (n: unknown) =>
      typeof n === "number" && Number.isFinite(n) && n >= 0 && n <= 1e9;
    const validTime = (n: unknown) =>
      typeof n === "number" && Number.isFinite(n) && n >= 0 && n <= time;
    const wordOK = (w: unknown): w is string =>
      typeof w === "string" && validWord(w) && normalizeWord(w) === w;
    const words = (data.words as WordStats[]).filter(
      (w) =>
        w &&
        wordOK(w.word) &&
        validCount(w.promptCount) &&
        validTime(w.updatedAt),
    );
    const pairs = (data.pairs as PrefixStats[]).filter(
      (p) =>
        p &&
        wordOK(p.word) &&
        typeof p.prefix === "string" &&
        p.prefix.length >= 2 &&
        normalizeWord(p.prefix) === p.prefix &&
        p.word.startsWith(p.prefix) &&
        p.word !== p.prefix &&
        validCount(p.acceptCount) &&
        validTime(p.updatedAt),
    );
    const bounded = new DictionaryIndex([]);
    bounded.replace({ words, pairs });
    return bounded.snapshot(time);
  }

  persist(): Promise<void> {
    if (this.closed) return this.closing ?? Promise.resolve();
    return this.enqueue(false);
  }
  clear(): Promise<void> {
    if (this.closed) return Promise.resolve();
    return this.enqueue(true);
  }
  private enqueue(clear: boolean): Promise<void> {
    const next = this.writing.catch(() => {}).then(() => this.commit(clear));
    this.writing = next;
    return next;
  }
  private async commit(clear: boolean): Promise<void> {
    await this.load();
    if (!clear && !this.pending.length) return;
    await this.prepareDirectory(true);
    const temp = `${this.path}.${randomUUID()}.tmp`;
    const release = await acquireDictionaryLock(
      this.path,
      this.options.lockTimeoutMs ?? 2000,
      (message) => this.warn(message),
    );
    let tempCreated = false;
    try {
      const merged = new DictionaryIndex([]);
      if (!clear) merged.replace(await this.readState());
      else if (process.platform !== "win32")
        await (await openPrivatePath(this.path))?.close();
      const count = this.pending.length;
      if (!clear)
        for (const delta of this.pending.slice(0, count))
          this.apply(merged, delta);
      const file = await open(temp, "wx", 0o600);
      tempCreated = true;
      try {
        await file.writeFile(
          JSON.stringify({ version: 1, ...merged.snapshot(this.now()) }) + "\n",
          "utf8",
        );
      } finally {
        await file.close();
      }
      await rename(temp, this.path);
      this.pending.splice(0, count);
      this.index.replace(merged.snapshot(this.now()));
      for (const delta of this.pending) this.apply(this.index, delta);
    } finally {
      try {
        if (tempCreated) await rm(temp, { force: true });
      } catch (error) {
        this.warn(
          `Dictionary temporary file cleanup failed at ${temp}: ${String(error)}`,
        );
      } finally {
        await release().catch((error) =>
          this.warn(
            `Dictionary lock cleanup failed at ${this.path}.lock-v2: ${String(error)}`,
          ),
        );
      }
    }
  }

  close(): Promise<void> {
    if (this.closing) return this.closing;
    this.closed = true;
    if (this.timer) clearTimeout(this.timer);
    this.timer = undefined;
    this.closing = this.enqueue(false).catch((e) =>
      this.warn(`Dictionary close has unsaved changes: ${String(e)}`),
    );
    return this.closing;
  }
}
