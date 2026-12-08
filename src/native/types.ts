import type { Predictor, Suggestion } from "../completion/types.ts";
export type { Predictor, Suggestion };
export interface PredictorOptions {
  modelDir: string;
  stateDir: string;
}
/**
 * The addon's `TextPredictor`. Builds with cancellation take a generation (a safe
 * integer that only increases per predictor) as the third `complete` argument, expose a
 * synchronous `cancel`, and record typed-past exposure only through `painted`. Older
 * builds take two `complete` arguments, record exposure when `complete` computes a
 * word, and have neither `cancel` nor `painted`.
 */
export interface NativeTextPredictor extends Predictor {
  complete(
    before: string,
    prefix: string,
    generation?: number,
  ): Promise<Suggestion | null>;
  cancel?(generation: number): void;
  painted?(before: string, prefix: string, suffix: string): Promise<void> | void;
}
