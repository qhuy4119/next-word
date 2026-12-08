import { constants } from "node:fs";
import {
  lstat,
  mkdir,
  open,
  readFile,
  realpath,
  rename,
  rm,
} from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { randomUUID } from "node:crypto";
import {
  DictionaryIndex,
  normalizeWord,
  pairKey,
  totalUsage,
  validWord,
  wordsFromPrompt,
  type CommonWords,
  type DictionaryState,
} from "./lexicon.ts";
import {
  checkCapacity,
  decodeDictionary,
  encodeDictionary,
  invalidDictionary,
  readDictionaryBackup,
  writeDictionaryBackup,
} from "./transfer.ts";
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
  private writing: Promise<unknown> = Promise.resolve();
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
  /** The personal dictionary file (`personal-v1.json`). */
  get filePath(): string {
    return this.path;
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

  private async readState(strict = false): Promise<DictionaryState> {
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
    const time = this.now();
    const state = decodeDictionary(
      text,
      time,
      strict
        ? invalidDictionary
        : (reason) =>
            this.warn(reason + "; using an empty personal dictionary"),
      strict,
    );
    if (strict) return state;
    const bounded = new DictionaryIndex([]);
    bounded.replace(state);
    return bounded.snapshot(time);
  }

  private withPending(state: DictionaryState, count: number): DictionaryState {
    const merged = new DictionaryIndex([]);
    merged.replace(state);
    for (const delta of this.pending.slice(0, count)) this.apply(merged, delta);
    return merged.snapshot(this.now());
  }

  readPersonalDictionary(): Promise<DictionaryState> {
    return this.enqueue(async () => {
      this.assertOpen();
      const state = (await this.prepareDirectory(false))
        ? await this.readState(true)
        : empty();
      return this.withPending(state, this.pending.length);
    });
  }

  forgetWord(rawWord: string): Promise<boolean> {
    const word = normalizeWord(rawWord);
    return this.editPersonalDictionary(false, (state) => {
      const words = state.words.filter(
        (entry) => normalizeWord(entry.word) !== word,
      );
      const pairs = state.pairs.filter(
        (entry) => normalizeWord(entry.word) !== word,
      );
      const removed =
        words.length !== state.words.length ||
        pairs.length !== state.pairs.length;
      if (!removed) return;
      const archivedUsage = totalUsage(
        state.words.filter((entry) => normalizeWord(entry.word) === word),
        state.archivedUsage,
      );
      return { state: { words, pairs, archivedUsage }, result: true };
    });
  }

  async importDictionary(
    path: string,
  ): Promise<{ words: number; pairs: number }> {
    const imported = await readDictionaryBackup(path, this.now());
    return this.editPersonalDictionary({ words: 0, pairs: 0 }, (state) => {
      const words = new Set(state.words.map(({ word }) => word));
      const pairs = new Set(
        state.pairs.map(({ prefix, word }) => pairKey(prefix, word)),
      );
      const newWords = imported.words.filter(({ word }) => !words.has(word));
      const newPairs = imported.pairs.filter(
        ({ prefix, word }) => !pairs.has(pairKey(prefix, word)),
      );
      if (!newWords.length && !newPairs.length) return;
      const merged = {
        ...state,
        words: [...state.words, ...newWords],
        pairs: [...state.pairs, ...newPairs],
      };
      checkCapacity(merged);
      return {
        state: merged,
        result: { words: newWords.length, pairs: newPairs.length },
      };
    });
  }

  async exportDictionary(path: string): Promise<number> {
    const state = await this.readPersonalDictionary();
    const samePath = (a: string, b: string) =>
      a.toLowerCase() === b.toLowerCase();
    const filename =
      process.platform === "win32"
        ? basename(path).replace(/[. ]+$/, "")
        : basename(path);
    if (
      [
        basename(this.path),
        basename(this.learningMarker),
        basename(this.path) + ".lock",
        basename(this.path) + ".lock-v2",
      ].some((name) => samePath(name, filename))
    ) {
      const directory = await realpath(dirname(path));
      const storage = await realpath(dirname(this.path)).catch(
        (error: NodeJS.ErrnoException) => {
          if (error.code !== "ENOENT") throw error;
        },
      );
      if (storage && samePath(directory, storage))
        throw new Error(
          "Choose a backup filename outside the live dictionary storage",
        );
    }
    await writeDictionaryBackup(path, state);
    return state.words.length;
  }

  private assertOpen(): void {
    if (this.closed) throw new Error("Personal dictionary is closed");
  }

  private editPersonalDictionary<T>(
    unchanged: T,
    transform: (
      state: DictionaryState,
    ) => { state: DictionaryState; result: T } | undefined,
  ): Promise<T> {
    return this.enqueue(async () => {
      this.assertOpen();
      let result = unchanged;
      await this.commit(false, (state) => {
        const edit = transform(state);
        if (!edit) return;
        result = edit.result;
        return edit.state;
      });
      return result;
    });
  }

  persist(): Promise<void> {
    if (this.closed) return this.closing ?? Promise.resolve();
    return this.enqueue(() => this.commit(false));
  }
  clear(): Promise<void> {
    if (this.closed) return Promise.resolve();
    return this.enqueue(() => this.commit(true));
  }
  private enqueue<T>(operation: () => Promise<T>): Promise<T> {
    const next = this.writing.catch(() => {}).then(operation);
    this.writing = next;
    return next;
  }
  private async commit(
    clear: boolean,
    edit?: (state: DictionaryState) => DictionaryState | undefined,
  ): Promise<void> {
    await this.load();
    if (!clear && !edit && !this.pending.length) return;
    await this.prepareDirectory(true);
    const temp = `${this.path}.${randomUUID()}.tmp`;
    const release = await acquireDictionaryLock(
      this.path,
      this.options.lockTimeoutMs ?? 2000,
      (message) => this.warn(message),
    );
    let tempCreated = false;
    try {
      let state = empty();
      if (!clear) state = await this.readState(Boolean(edit));
      else if (process.platform !== "win32")
        await (await openPrivatePath(this.path))?.close();
      const count = this.pending.length;
      if (!clear) state = this.withPending(state, count);
      if (edit) {
        const changed = edit(state);
        if (!changed) {
          this.index.replace(state);
          return;
        }
        state = changed;
      }
      const file = await open(temp, "wx", 0o600);
      tempCreated = true;
      try {
        await file.writeFile(encodeDictionary(state), "utf8");
      } finally {
        await file.close();
      }
      await rename(temp, this.path);
      this.pending.splice(0, count);
      this.index.replace(state);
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
    this.closing = this.enqueue(() => this.commit(false)).catch((e) =>
      this.warn(`Dictionary close has unsaved changes: ${String(e)}`),
    );
    return this.closing;
  }
}
