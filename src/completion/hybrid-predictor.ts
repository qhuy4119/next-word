import type { PersonalDictionaryStore } from "../dictionary/store.ts";
import type { LexiconTier } from "../lexicon/tier.ts";
import type { Predictor, Suggestion } from "./types.ts";

/**
 * Tier 1 is the wasm lexicon when it is ready; the JS personal dictionary
 * answers while the lexicon loads or when it cannot load, and keeps learning
 * either way because it backs the dictionary menu. The model answers what
 * tier 1 does not.
 */
export class HybridPredictor implements Predictor {
  private model: Predictor;
  private dictionary: PersonalDictionaryStore;
  private lexicon: LexiconTier | undefined;
  private diagnostic: (message: string) => void;
  private learningEnabled: () => boolean;
  private readonly sources: { dictionary: boolean; model: boolean };
  private startup?: Promise<void>;
  private closing?: Promise<void>;
  private closed = false;
  private dictionaryFailed = false;
  private modelFailed = false;
  private modelState = "loading";
  constructor(
    model: Predictor,
    dictionary: PersonalDictionaryStore,
    diagnostic = (_message: string) => {},
    learningEnabled = () => true,
    sources = { dictionary: true, model: true },
    lexicon?: LexiconTier,
  ) {
    this.model = model;
    this.dictionary = dictionary;
    this.lexicon = lexicon;
    this.diagnostic = diagnostic;
    this.learningEnabled = learningEnabled;
    this.sources = sources;
  }
  get dictionaryStatus(): string {
    const dictionary = this.dictionaryFailed
      ? "unavailable"
      : this.dictionary.status;
    const lexicon = this.lexicon;
    if (!lexicon) return dictionary;
    if (lexicon.isReady)
      return `ready, lexicon n-gram, ${Math.round(lexicon.stateBytes / 1024)} KiB learned`;
    if (lexicon.hasFailed)
      return `${dictionary}, lexicon ${lexicon.status}; using the JS dictionary`;
    return `${dictionary}, lexicon ${lexicon.status}`;
  }
  get modelStatus(): string {
    return this.modelState;
  }
  private failModel(error: unknown): void {
    if (this.closed || this.modelFailed) return;
    this.modelFailed = true;
    this.modelState = `unavailable: ${error instanceof Error ? error.message : String(error)}`;
    this.diagnostic(`Ghost model ${this.modelState}`);
  }
  ready(): Promise<void> {
    if (this.closed) return Promise.resolve();
    this.startup ??= Promise.all([
      this.dictionary.load().catch((e) => {
        if (this.closed) return;
        this.dictionaryFailed = true;
        this.diagnostic(`Ghost dictionary unavailable: ${String(e)}`);
      }),
      this.lexicon?.load().catch((e) => {
        if (!this.closed)
          this.diagnostic(
            `Ghost lexicon unavailable, using the JS dictionary: ${String(e)}`,
          );
      }),
      this.model
        .ready()
        .then(() => {
          if (!this.closed) this.modelState = "ready";
        })
        .catch((e) => this.failModel(e)),
    ]).then(() => {});
    return this.startup;
  }
  fastComplete(before: string, prefix: string): Suggestion | undefined {
    if (this.closed || !this.sources.dictionary) return;
    if (this.lexicon?.isReady) return this.lexicon.lookup(before, prefix);
    if (this.dictionaryFailed) return;
    return this.dictionary.lookup(prefix);
  }
  async complete(
    before: string,
    prefix: string,
    generation?: number,
  ): Promise<Suggestion | null> {
    return (
      this.fastComplete(before, prefix) ??
      this.completeFallback(before, prefix, generation)
    );
  }
  async completeFallback(
    before: string,
    prefix: string,
    generation?: number,
  ): Promise<Suggestion | null> {
    if (this.closed || this.modelFailed || !this.sources.model) return null;
    try {
      return await this.model.complete(before, prefix, generation);
    } catch (e) {
      this.failModel(e);
      return null;
    }
  }
  cancel(generation: number): void {
    if (this.closed || this.modelFailed) return;
    try {
      this.model.cancel?.(generation);
    } catch (e) {
      this.failModel(e);
    }
  }
  async painted(before: string, prefix: string, suffix: string): Promise<void> {
    if (this.closed || this.modelFailed) return;
    try {
      await this.model.painted?.(before, prefix, suffix);
    } catch (e) {
      this.failModel(e);
    }
  }
  async observe(prompts: string[]): Promise<void> {
    if (this.closed || !this.learningEnabled()) return;
    for (const prompt of prompts) {
      this.dictionary.recordPrompt(prompt);
      this.lexicon?.learn(prompt);
    }
    if (!this.modelFailed)
      void this.model.observe(prompts).catch((e) => this.failModel(e));
  }
  async feedback(
    _before: string,
    prefix: string,
    suffix: string,
    accepted: boolean,
  ): Promise<void> {
    if (!this.closed && accepted && this.learningEnabled()) {
      this.dictionary.recordAcceptance(prefix, suffix);
      this.lexicon?.accept(prefix, suffix);
    }
    // Native SmolLM2 feedback is a no-op. Rejections also include context changes.
  }
  async persist(): Promise<void> {
    if (!this.closed)
      await Promise.all([
        this.dictionary.persist(),
        this.lexicon?.persist(),
        this.model.persist().catch((e) => this.failModel(e)),
      ]);
  }
  async clearDictionary(): Promise<void> {
    if (!this.closed)
      await Promise.all([this.dictionary.clear(), this.lexicon?.clear()]);
  }
  close(): Promise<void> {
    if (this.closing) return this.closing;
    this.closed = true;
    this.closing = Promise.all([
      this.dictionary.close(),
      this.lexicon?.close(),
      this.model.close(),
    ]).then(() => {});
    return this.closing;
  }
}
