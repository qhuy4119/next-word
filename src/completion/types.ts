export interface Query {
  before: string;
  prefix: string;
}
/** A cursor position in one editor state. `revision` changes whenever the text changes. */
export interface Snapshot {
  revision: number;
  line: number;
  col: number;
  session: string;
}
export interface Suggestion {
  suffix: string;
  confidence: number;
}
export interface Predictor {
  fastComplete?(before: string, prefix: string): Suggestion | undefined;
  completeFallback?(
    before: string,
    prefix: string,
    generation?: number,
  ): Promise<Suggestion | null>;
  ready(): Promise<void>;
  /** Records that a model suggestion was drawn, for typed-past exclusion. */
  painted?(before: string, prefix: string, suffix: string): Promise<void> | void;
  /**
   * `generation` identifies the request for `cancel`; generations only increase within
   * one predictor. A cancelled request resolves to null without failing the predictor.
   */
  complete(
    before: string,
    prefix: string,
    generation?: number,
  ): Promise<Suggestion | null>;
  /** Drops every request whose generation is at most `generation`. */
  cancel?(generation: number): void;
  observe(prompts: string[]): Promise<void>;
  feedback(
    before: string,
    prefix: string,
    suffix: string,
    accepted: boolean,
  ): Promise<void>;
  persist(): Promise<void>;
  close(): Promise<void>;
}
export interface CompletionController {
  /** Called when the text, cursor or eligibility changed; never on a plain repaint. */
  update(snapshot: Snapshot, query: Query | undefined): void;
  /** Read-only: the suggestion to paint for `snapshot`, if any. */
  visible(snapshot: Snapshot): string | null;
  /** Called after `suffix` was actually drawn for `snapshot`. */
  painted(snapshot: Snapshot, suffix: string): void;
  dismiss(snapshot: Snapshot): void;
  accepted(snapshot: Snapshot): void;
}
