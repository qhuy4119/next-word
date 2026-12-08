// The fast in-memory tier answered synchronously inside `prompt.edit`, and the
// per-user file its learned state lives in.

export interface Tier1Suggestion {
  suffix: string
  confidence: number
}

/**
 * A dictionary / n-gram completer that answers from memory within the edit,
 * never awaiting anything. The model sidecar covers what it misses.
 */
export interface Tier1 {
  readonly name: string
  complete(before: string, prefix: string): Tier1Suggestion | undefined
  observe?(prompt: string): void
  painted?(before: string, prefix: string, suffix: string): void
  feedback?(before: string, prefix: string, suffix: string, accepted: boolean): void
}

/** No tier 1: every ghost comes from the model. */
export const noTier1: Tier1 = {
  name: 'none',
  complete: () => undefined,
}

/** The part of `Lexicon` (lexicon.ts) this tier uses. */
export interface LexiconEngine {
  lookup(before: string, prefix: string, now?: number): Tier1Suggestion | undefined
  learn(prompt: string, now?: number): void
  accept(prefix: string, suffix: string, now?: number): void
  saveState(now?: number): Uint8Array
  loadState(state: Uint8Array): boolean
  reset(): void
}

/**
 * The learned-state file, shared by every session of this user. Versions are
 * the host's compare-and-swap tokens; `undefined` means the host gave none,
 * and writes are then unconditional.
 */
export interface StateFile {
  readonly path: string
  read(): Promise<{ bytes: Uint8Array; version: number | undefined } | undefined>
  /** Writes while the file stands at `ifVersion` (0: absent); resolves the new version, or false on a miss. */
  write(bytes: Uint8Array, ifVersion: number | undefined): Promise<number | undefined | false>
}

type Delta =
  | { kind: 'learn'; prompt: string; at: number }
  | { kind: 'accept'; prefix: string; suffix: string; at: number }

const SAVE_ATTEMPTS = 4

const unreadable = (path: string) =>
  `${path} is not a state file this version reads; learning is kept in memory only`

/**
 * Tier 1 over the lexicon engine. Learning lands in memory at once; `save`
 * merges it into the shared file by reloading the file when another session
 * wrote it since, replaying this session's unsaved observations on top, and
 * writing conditionally, so concurrent sessions do not erase each other.
 */
export class LexiconTier1 implements Tier1 {
  readonly name = 'lexicon n-gram, threshold 0.90'
  /** Bytes of the learned state as last loaded or saved. */
  stateBytes = 0
  /** Why the file is not written, when it cannot be read back safely. */
  readOnly: string | undefined
  private pending: Delta[] = []
  private version: number | undefined = 0
  private saving: Promise<void> | undefined

  private constructor(
    private readonly lexicon: LexiconEngine,
    readonly file: StateFile,
    private readonly now: () => number,
  ) {}

  /** Loads the saved state, if any. An unreadable file is left untouched and never overwritten. */
  static async open(
    lexicon: LexiconEngine,
    file: StateFile,
    now: () => number = Date.now,
  ): Promise<LexiconTier1> {
    const tier = new LexiconTier1(lexicon, file, now)
    const saved = await file.read()
    if (saved) {
      if (lexicon.loadState(saved.bytes)) {
        tier.version = saved.version
        tier.stateBytes = saved.bytes.length
      } else {
        tier.readOnly = unreadable(file.path)
      }
    }
    return tier
  }

  get unsaved(): number {
    return this.pending.length
  }

  complete(before: string, prefix: string): Tier1Suggestion | undefined {
    const found = this.lexicon.lookup(before, prefix, this.now())
    return found && { suffix: found.suffix, confidence: found.confidence }
  }

  observe(prompt: string): void {
    this.apply({ kind: 'learn', prompt, at: this.now() })
  }

  feedback(_before: string, prefix: string, suffix: string, accepted: boolean): void {
    if (accepted) this.apply({ kind: 'accept', prefix, suffix, at: this.now() })
  }

  /** Writes unsaved learning to the file; one save runs at a time. */
  save(): Promise<void> {
    this.saving ??= this.merge().finally(() => {
      this.saving = undefined
    })
    return this.saving
  }

  /** Forgets everything learned, in memory and in the file. */
  async reset(): Promise<void> {
    await this.saving?.catch(() => {})
    this.pending = []
    this.lexicon.reset()
    if (this.readOnly) return
    const bytes = this.lexicon.saveState(this.now())
    const current = await this.file.read()
    const written = await this.file.write(bytes, current?.version ?? 0)
    if (written === false) throw new Error(`${this.file.path} changed while resetting; try again`)
    this.version = written
    this.stateBytes = bytes.length
  }

  private apply(delta: Delta): void {
    if (delta.kind === 'learn') this.lexicon.learn(delta.prompt, delta.at)
    else this.lexicon.accept(delta.prefix, delta.suffix, delta.at)
    this.pending.push(delta)
  }

  private async merge(): Promise<void> {
    if (this.readOnly || this.pending.length === 0) return
    for (let attempt = 0; attempt < SAVE_ATTEMPTS; attempt++) {
      const current = await this.file.read()
      const at = current ? current.version : 0
      if (at === undefined || at !== this.version) this.rebase(current?.bytes)
      const count = this.pending.length
      const bytes = this.lexicon.saveState(this.now())
      const written = await this.file.write(bytes, at)
      if (written === false) continue
      this.version = written
      this.stateBytes = bytes.length
      this.pending.splice(0, count)
      return
    }
    throw new Error(`${this.file.path} kept changing; will retry on the next save`)
  }

  /** Makes memory the file's state plus this session's unsaved learning. */
  private rebase(saved: Uint8Array | undefined): void {
    if (saved) {
      if (!this.lexicon.loadState(saved)) {
        this.readOnly = unreadable(this.file.path)
        throw new Error(this.readOnly)
      }
    } else {
      this.lexicon.reset()
    }
    for (const delta of this.pending) {
      if (delta.kind === 'learn') this.lexicon.learn(delta.prompt, delta.at)
      else this.lexicon.accept(delta.prefix, delta.suffix, delta.at)
    }
  }
}
