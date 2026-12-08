// Tier-1 word completion in WebAssembly for hosts with no file system or
// Node APIs (the Claude Code mod) as well as Node (the Pi extension). Uses
// only WebAssembly.Instance, Uint8Array, TextEncoder.encode and TextDecoder,
// the subset both hosts declare; the module needs no imports. Compiling is the
// host's job: Claude Code allows only `$.wasm.compile`, Node uses
// `new WebAssembly.Module`.
//
// Every call is synchronous and answers from in-memory state, so it is safe on
// a keystroke path. Times are milliseconds since the Unix epoch; pass them in
// explicitly when replaying, otherwise Date.now() is used.
//
// Copies of this file live in src/lexicon/ and claude-code-mod/hooks/; edit
// this one and run scripts/build-lexicon.mjs.

export type Mode = "dictionary" | "ngram" | "combined";

export interface Suggestion {
  /** Text to insert after the typed prefix, already in the prefix's casing. */
  suffix: string;
  /** Dictionary: share of the prefix's score mass. N-gram: share of the probability mass. */
  confidence: number;
  source: "dictionary" | "ngram";
}

interface Exports {
  memory: WebAssembly.Memory;
  glx_alloc(len: number): number;
  glx_free(ptr: number, len: number): void;
  glx_new(model: number, len: number): number;
  glx_new_default?(): number;
  glx_drop(h: number): void;
  glx_configure(h: number, mode: number, ngramThreshold: number, combinedThreshold: number): number;
  glx_lookup(h: number, before: number, beforeLen: number, prefix: number, prefixLen: number, now: number): number;
  glx_confidence(h: number): number;
  glx_source(h: number): number;
  glx_out_ptr(h: number): number;
  glx_learn(h: number, prompt: number, len: number, now: number): number;
  glx_accept(h: number, prefix: number, prefixLen: number, suffix: number, suffixLen: number, now: number): number;
  glx_save_state(h: number, now: number): number;
  glx_load_state(h: number, state: number, len: number): number;
  glx_reset(h: number): void;
}

const MODES: Record<Mode, number> = { dictionary: 0, ngram: 1, combined: 2 };
const encoder = new TextEncoder();
const decoder = new TextDecoder();

export class Lexicon {
  #x: Exports;
  #h: number;
  // Reused input buffer inside wasm memory, so a keystroke allocates nothing there.
  #scratch = 0;
  #scratchLen = 0;

  private constructor(x: Exports, h: number) {
    this.#x = x;
    this.#h = h;
  }

  /**
   * Creates an engine from a compiled module. `model` is a GLXM prior; without
   * it the module's bundled prior is used (built with `embedded-model`).
   */
  static create(module: WebAssembly.Module, model?: Uint8Array): Lexicon {
    const x = new WebAssembly.Instance(module, {}).exports as unknown as Exports;
    let h: number;
    if (model) {
      const p = x.glx_alloc(model.length);
      new Uint8Array(x.memory.buffer, p, model.length).set(model);
      h = x.glx_new(p, model.length);
      x.glx_free(p, model.length);
    } else {
      if (!x.glx_new_default) throw new Error("this lexicon module has no bundled model; pass one");
      h = x.glx_new_default();
    }
    if (!h) throw new Error("invalid lexicon model");
    return new Lexicon(x, h);
  }

  #reserve(len: number): number {
    if (len > this.#scratchLen) {
      if (this.#scratch) this.#x.glx_free(this.#scratch, this.#scratchLen);
      this.#scratchLen = Math.max(len, this.#scratchLen * 2, 4096);
      this.#scratch = this.#x.glx_alloc(this.#scratchLen);
    }
    return this.#scratch;
  }

  /** Writes strings back to back into scratch memory; returns [ptr, len] pairs. */
  #write(...texts: string[]): number[] {
    const encoded = texts.map((t) => encoder.encode(t));
    const total = encoded.reduce((n, b) => n + b.length, 0);
    const base = this.#reserve(total);
    const view = new Uint8Array(this.#x.memory.buffer, base, total);
    const out: number[] = [];
    let at = 0;
    for (const bytes of encoded) {
      view.set(bytes, at);
      out.push(base + at, bytes.length);
      at += bytes.length;
    }
    return out;
  }

  #out(len: number): Uint8Array {
    return new Uint8Array(this.#x.memory.buffer, this.#x.glx_out_ptr(this.#h), len);
  }

  /** Completion for the word `prefix` typed right after `before` (the text before the word). */
  lookup(before: string, prefix: string, now = Date.now()): Suggestion | undefined {
    const [bp = 0, bl = 0, pp = 0, pl = 0] = this.#write(before, prefix);
    const n = this.#x.glx_lookup(this.#h, bp, bl, pp, pl, now);
    if (n < 0) return undefined;
    return {
      suffix: decoder.decode(this.#out(n)),
      confidence: this.#x.glx_confidence(this.#h),
      source: this.#x.glx_source(this.#h) === 1 ? "dictionary" : "ngram",
    };
  }

  /** Learns a prompt the person submitted. */
  learn(prompt: string, now = Date.now()): void {
    const [p = 0, l = 0] = this.#write(prompt);
    this.#x.glx_learn(this.#h, p, l, now);
  }

  /** Records that the person accepted `suffix` after typing `prefix`. */
  accept(prefix: string, suffix: string, now = Date.now()): void {
    const [pp = 0, pl = 0, sp = 0, sl = 0] = this.#write(prefix, suffix);
    this.#x.glx_accept(this.#h, pp, pl, sp, sl, now);
  }

  /** Chooses the suggestion source and n-gram confidence thresholds (defaults: n-gram, 0.9). */
  configure(mode: Mode, ngramThreshold = 0.9, combinedThreshold = 0.9): void {
    this.#x.glx_configure(this.#h, MODES[mode], ngramThreshold, combinedThreshold);
  }

  /** The learned state as a GLXS file, for the host to persist per user. */
  saveState(now = Date.now()): Uint8Array {
    const n = this.#x.glx_save_state(this.#h, now);
    return this.#out(n).slice();
  }

  /** Restores a GLXS file; returns false (state unchanged) when it is malformed or of another version. */
  loadState(state: Uint8Array): boolean {
    const p = this.#reserve(state.length);
    new Uint8Array(this.#x.memory.buffer, p, state.length).set(state);
    return this.#x.glx_load_state(this.#h, p, state.length) === 0;
  }

  /** Forgets everything learned from the person; the general-English prior stays. */
  reset(): void {
    this.#x.glx_reset(this.#h);
  }

  dispose(): void {
    if (this.#scratch) this.#x.glx_free(this.#scratch, this.#scratchLen);
    this.#scratch = this.#scratchLen = 0;
    this.#x.glx_drop(this.#h);
    this.#h = 0;
  }
}
