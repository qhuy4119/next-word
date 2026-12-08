import { createHash, randomUUID } from "node:crypto";
import { mkdir, open, readFile, rename, rm } from "node:fs/promises";
import { dirname } from "node:path";
import { acquireDictionaryLock } from "../dictionary/lock.ts";
import type { DictionaryState } from "../dictionary/lexicon.ts";
import type { Suggestion } from "../completion/types.ts";
import { Lexicon } from "./lexicon.ts";

/** The engine calls this tier uses; `Lexicon` in production. */
export type LexiconEngine = Pick<
  Lexicon,
  "lookup" | "learn" | "accept" | "saveState" | "loadState" | "reset"
>;

interface Options {
  /** Creates the engine; defaults to the shipped module and prior. */
  create?: () => Promise<LexiconEngine>;
  /** The old personal dictionary, imported once when no state file exists yet. */
  legacy?: () => Promise<DictionaryState>;
  now?: () => number;
  debounceMs?: number;
  lockTimeoutMs?: number;
  onDiagnostic?: (message: string) => void;
}

type Delta =
  | { kind: "learn"; prompt: string; at: number }
  | { kind: "accept"; prefix: string; suffix: string; at: number };

/** Repetitions an imported word or acceptance counts for at most; old counts decay anyway. */
const MAX_IMPORTED_REPEATS = 8;

let shipped:
  | Promise<{ module: WebAssembly.Module; prior: Uint8Array }>
  | undefined;

async function createShipped(): Promise<LexiconEngine> {
  shipped ??= Promise.all([
    readFile(new URL("./lexicon.wasm", import.meta.url)),
    readFile(new URL("./common-en.glxm", import.meta.url)),
  ]).then(([wasm, prior]) => ({ module: new WebAssembly.Module(wasm), prior }));
  const { module, prior } = await shipped;
  const lexicon = Lexicon.create(module, prior);
  lexicon.configure("ngram", 0.9);
  return lexicon;
}

const unreadable = (path: string) =>
  `${path} is not a state file this version reads; learning is kept in memory only`;

const digest = (bytes: Uint8Array) =>
  createHash("sha256").update(bytes).digest("hex");

/**
 * Tier-1 completion (the wasm lexicon: word n-gram over a general-English
 * prior) with the person's learned state in one file shared by every Pi
 * instance. A save takes the dictionary lock, reloads the file when another
 * instance changed it, replays this instance's unsaved learning on top and
 * replaces the file, so instances do not erase each other's learning.
 */
export class LexiconTier {
  private engine: LexiconEngine | undefined;
  private loading?: Promise<void>;
  private pending: Delta[] = [];
  private saved: string | undefined;
  private failed: string | undefined;
  private readOnly: string | undefined;
  private writing: Promise<unknown> = Promise.resolve();
  private timer?: ReturnType<typeof setTimeout>;
  private closed = false;
  private migrated = false;
  private bytes = 0;
  private readonly now: () => number;
  readonly path: string;
  private readonly options: Options;

  constructor(path: string, options: Options = {}) {
    this.path = path;
    this.options = options;
    this.now = options.now ?? Date.now;
  }

  get status(): string {
    if (this.failed) return `unavailable: ${this.failed}`;
    if (this.closed) return "closed";
    if (!this.engine) return "loading";
    return this.readOnly ?? "ready";
  }

  /** Whether lookups can come from this tier; false while loading or after a failure. */
  get isReady(): boolean {
    return Boolean(this.engine) && !this.closed;
  }

  get hasFailed(): boolean {
    return this.failed !== undefined;
  }

  get stateBytes(): number {
    return this.bytes;
  }

  load(): Promise<void> {
    this.loading ??= this.open().catch((error: unknown) => {
      this.failed = error instanceof Error ? error.message : String(error);
      throw error;
    });
    return this.loading;
  }

  private async open(): Promise<void> {
    const engine = await (this.options.create ?? createShipped)();
    const saved = await this.readFile();
    if (saved) {
      if (engine.loadState(saved)) {
        this.saved = digest(saved);
        this.bytes = saved.length;
      } else {
        this.readOnly = unreadable(this.path);
        this.options.onDiagnostic?.(this.readOnly);
      }
    } else if (this.options.legacy) {
      await this.importLegacy(engine);
    }
    for (const delta of this.pending) this.apply(engine, delta);
    this.engine = engine;
    if (this.pending.length || this.migrated) this.schedule(0);
  }

  lookup(before: string, prefix: string): Suggestion | undefined {
    if (!this.engine || this.closed) return;
    const found = this.engine.lookup(before, prefix, this.now());
    return found && { suffix: found.suffix, confidence: found.confidence };
  }

  learn(prompt: string): void {
    this.record({ kind: "learn", prompt, at: this.now() });
  }

  accept(prefix: string, suffix: string): void {
    this.record({ kind: "accept", prefix, suffix, at: this.now() });
  }

  persist(): Promise<void> {
    return this.enqueue(() => this.commit());
  }

  /** Forgets everything learned, in memory and on disk; the old personal dictionary is not re-imported. */
  clear(): Promise<void> {
    return this.enqueue(async () => {
      await this.load().catch(() => {});
      this.pending = [];
      this.migrated = false;
      if (!this.engine || this.readOnly) {
        this.engine?.reset();
        return;
      }
      this.engine.reset();
      const release = await this.lock();
      try {
        await this.write(this.engine.saveState(this.now()));
      } finally {
        await release();
      }
    });
  }

  close(): Promise<void> {
    if (this.closed) return this.writing.then(() => {});
    if (this.timer) clearTimeout(this.timer);
    this.timer = undefined;
    const done = this.persist().catch((error) =>
      this.options.onDiagnostic?.(
        `Lexicon close has unsaved changes: ${String(error)}`,
      ),
    );
    this.closed = true;
    return done;
  }

  private async importLegacy(engine: LexiconEngine): Promise<void> {
    let state: DictionaryState;
    try {
      state = await this.options.legacy!();
    } catch (error) {
      this.options.onDiagnostic?.(
        `Lexicon could not import the personal dictionary: ${String(error)}`,
      );
      return;
    }
    const repeats = (count: number) =>
      Math.min(MAX_IMPORTED_REPEATS, Math.max(1, Math.round(count)));
    for (const { word, promptCount, updatedAt } of state.words)
      for (let i = repeats(promptCount); i > 0; i--)
        engine.learn(word, updatedAt);
    for (const { prefix, word, acceptCount, updatedAt } of state.pairs)
      if (word.length > prefix.length && word.startsWith(prefix))
        for (let i = repeats(acceptCount); i > 0; i--)
          engine.accept(prefix, word.slice(prefix.length), updatedAt);
    this.migrated = state.words.length + state.pairs.length > 0;
  }

  private record(delta: Delta): void {
    if (this.closed) return;
    this.pending.push(delta);
    if (this.engine) this.apply(this.engine, delta);
    this.schedule(this.options.debounceMs ?? 2000);
  }

  private apply(engine: LexiconEngine, delta: Delta): void {
    if (delta.kind === "learn") engine.learn(delta.prompt, delta.at);
    else engine.accept(delta.prefix, delta.suffix, delta.at);
  }

  private schedule(ms: number): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.timer = undefined;
      void this.persist().catch((error) =>
        this.options.onDiagnostic?.(`Lexicon save failed: ${String(error)}`),
      );
    }, ms);
    this.timer.unref();
  }

  private enqueue<T>(operation: () => Promise<T>): Promise<T> {
    const next = this.writing.catch(() => {}).then(operation);
    this.writing = next;
    return next;
  }

  private async commit(): Promise<void> {
    const engine = this.engine;
    if (!engine || this.readOnly || (!this.pending.length && !this.migrated))
      return;
    const release = await this.lock();
    try {
      const current = await this.readFile();
      const changed = current ? digest(current) : undefined;
      if (changed !== this.saved) {
        if (current && !engine.loadState(current)) {
          this.readOnly = unreadable(this.path);
          throw new Error(this.readOnly);
        }
        if (!current) engine.reset();
        for (const delta of this.pending) this.apply(engine, delta);
      }
      const count = this.pending.length;
      await this.write(engine.saveState(this.now()));
      this.pending.splice(0, count);
      this.migrated = false;
    } finally {
      await release();
    }
  }

  /** The dictionary's cross-process lock, on this file; its release never throws. */
  private async lock(): Promise<() => Promise<void>> {
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
    const release = await acquireDictionaryLock(
      this.path,
      this.options.lockTimeoutMs ?? 2000,
      (message) => this.options.onDiagnostic?.(message),
    );
    return () =>
      release().catch((error) =>
        this.options.onDiagnostic?.(
          `Lexicon lock cleanup failed at ${this.path}.lock-v2: ${String(error)}`,
        ),
      );
  }

  private async readFile(): Promise<Uint8Array | undefined> {
    try {
      return await readFile(this.path);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
      throw error;
    }
  }

  private async write(bytes: Uint8Array): Promise<void> {
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
    const temp = `${this.path}.${randomUUID()}.tmp`;
    const file = await open(temp, "wx", 0o600);
    try {
      await file.writeFile(bytes);
    } finally {
      await file.close();
    }
    try {
      await rename(temp, this.path);
    } catch (error) {
      await rm(temp, { force: true });
      throw error;
    }
    this.saved = digest(bytes);
    this.bytes = bytes.length;
  }
}
