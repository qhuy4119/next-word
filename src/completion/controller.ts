import type {
  Predictor,
  Snapshot,
  Query,
  CompletionController,
  Suggestion,
} from "./types.ts";
import { isSafeSuffix } from "./suffix.ts";

const validSuffix = (result: Suggestion | null | undefined): string | null =>
  result &&
  Number.isFinite(result.confidence) &&
  result.confidence >= 0.15 &&
  result.suffix.length <= 128 &&
  isSafeSuffix(result.suffix)
    ? result.suffix
    : null;

const key = (snapshot: Snapshot): string =>
  `${snapshot.revision}:${snapshot.line}:${snapshot.col}:${snapshot.session}`;
type Candidate = { suffix: string; dictionary?: Request };
type Request = {
  snapshot: Snapshot;
  key: string;
  query: Query;
  generation: number;
  /** Identifies one engine request so a newer query can cancel it. */
  id?: number;
  cancelled?: boolean;
};

export class GhostController implements CompletionController {
  private predictor: Predictor;
  private onUpdate: () => void;
  private onError: (error: unknown) => void;
  private session: string | undefined;
  private current: Request | undefined;
  private currentFast: string | null = null;
  private projected: Candidate | undefined;
  private inflight: Request | undefined;
  private queued: Request | undefined;
  private generation = 0;
  private requests = 0;
  private disposed = false;
  private failed = false;
  private dismissed: string | undefined;
  private cache = new Map<string, string | null>();
  private latest: { snapshot: Snapshot; query: Query | undefined } | undefined;
  private shown:
    | { request: Request; word: string; suffix: string; dictionary?: Request }
    | undefined;

  constructor(
    predictor: Predictor,
    onUpdate: () => void,
    onError = (_error: unknown) => {},
  ) {
    this.predictor = predictor;
    this.onUpdate = onUpdate;
    this.onError = onError;
  }

  update(snapshot: Snapshot, query: Query | undefined): void {
    if (this.disposed || this.failed) return;
    this.latest = { snapshot, query };
    if (this.session !== undefined && this.session !== snapshot.session)
      this.reset();
    this.session = snapshot.session;
    if (
      this.shown &&
      (this.shown.request.query.before !== query?.before ||
        !this.shown.word.startsWith(query?.prefix ?? "\0"))
    )
      this.report(false);
    this.currentFast = null;
    this.projected = undefined;
    if (!query) {
      this.current = undefined;
      this.queued = undefined;
      this.supersede();
      return;
    }
    const snapshotKey = key(snapshot);
    this.current = {
      snapshot: { ...snapshot },
      key: snapshotKey,
      query,
      generation: this.generation,
    };
    if (snapshotKey === this.dismissed) {
      this.queued = undefined;
      this.supersede();
      return;
    }
    this.currentFast = validSuffix(
      this.predictor.fastComplete?.(query.before, query.prefix),
    );
    if (!this.currentFast) this.projected = this.project(snapshotKey, query);
    if (this.currentFast || this.cache.has(snapshotKey)) {
      this.queued = undefined;
      this.supersede();
      return;
    }
    this.supersede();
    if (this.inflight) {
      this.queued =
        this.inflight.key !== snapshotKey ||
        this.inflight.generation !== this.generation ||
        this.inflight.cancelled
          ? this.current
          : undefined;
    } else this.run(this.current);
  }

  /** Asks the engine to drop the in-flight request once its answer can no longer be shown. */
  private supersede(): void {
    const inflight = this.inflight;
    if (!inflight || inflight.cancelled || inflight.id === undefined) return;
    if (!this.predictor.cancel) return;
    if (
      !this.disposed &&
      inflight.generation === this.generation &&
      inflight.key === this.current?.key
    )
      return;
    inflight.cancelled = true;
    try {
      this.predictor.cancel(inflight.id);
    } catch (error) {
      this.failure(error, this.generation);
    }
  }

  private run(request: Request): void {
    this.inflight = request;
    request.id = ++this.requests;
    const { before, prefix } = request.query;
    const complete = this.predictor.completeFallback ?? this.predictor.complete;
    void complete
      .call(this.predictor, before, prefix, request.id)
      .then((result) => {
        if (
          request.cancelled ||
          this.disposed ||
          request.generation !== this.generation ||
          request.key === this.dismissed
        )
          return;
        // A local answer may have arrived while this model request was running.
        if (
          this.cache.has(request.key) ||
          (this.current?.key === request.key && this.currentFast)
        )
          return;
        const suffix = validSuffix(result);
        this.cache.set(request.key, suffix);
        if (this.cache.size > 256)
          this.cache.delete(this.cache.keys().next().value!);
        if (this.current?.key === request.key) this.onUpdate();
      })
      .catch((error) => this.failure(error, request.generation))
      .finally(() => {
        this.inflight = undefined;
        const queued = this.queued;
        this.queued = undefined;
        if (
          !this.disposed &&
          !this.failed &&
          queued &&
          queued.generation === this.generation &&
          queued.key !== this.dismissed &&
          this.current?.key === queued.key
        ) {
          this.update(queued.snapshot, queued.query);
          if (this.currentFast) this.onUpdate();
        }
      });
  }

  /** Keeps a painted word visible while the user types the letters it predicted. */
  private project(snapshotKey: string, query: Query): Candidate | undefined {
    const shown = this.shown;
    if (
      !shown ||
      shown.request.query.before !== query.before ||
      !shown.word.startsWith(query.prefix) ||
      shown.word.length === query.prefix.length
    )
      return;
    const source = shown.dictionary;
    if (source) {
      // A projected local suggestion must still be supported by the dictionary.
      const fast =
        source.key !== snapshotKey
          ? validSuffix(
              this.predictor.fastComplete?.(
                source.query.before,
                source.query.prefix,
              ),
            )
          : null;
      if (!fast || source.query.prefix + fast !== shown.word) return;
    }
    return { suffix: shown.word.slice(query.prefix.length), dictionary: source };
  }

  private candidate(snapshot: Snapshot): Candidate | undefined {
    const current = this.current;
    if (this.disposed || this.failed || !current) return;
    const snapshotKey = key(snapshot);
    if (current.key !== snapshotKey || snapshotKey === this.dismissed) return;
    if (this.currentFast)
      return { suffix: this.currentFast, dictionary: current };
    const cached = this.cache.get(snapshotKey);
    if (cached) return { suffix: cached };
    return this.projected;
  }

  visible(snapshot: Snapshot): string | null {
    return this.candidate(snapshot)?.suffix ?? null;
  }

  /**
   * Records that `suffix` was actually drawn for `snapshot`. Only painted suggestions
   * are exposures: they drive projection, acceptance and rejection feedback, and model
   * exposure tracking.
   */
  painted(snapshot: Snapshot, suffix: string): void {
    const candidate = this.candidate(snapshot);
    const current = this.current;
    if (!candidate || !current || candidate.suffix !== suffix) return;
    const previous = this.shown;
    if (previous?.request === current && previous.suffix === suffix) return;
    const { before, prefix } = current.query;
    const word = prefix + suffix;
    this.shown = {
      request: current,
      word,
      suffix,
      dictionary: candidate.dictionary,
    };
    const exposed =
      previous?.word === word && previous.request.query.before === before;
    if (candidate.dictionary || exposed || !this.predictor.painted) return;
    const generation = this.generation;
    try {
      void Promise.resolve(this.predictor.painted(before, prefix, suffix)).catch(
        (error) => this.failure(error, generation),
      );
    } catch (error) {
      this.failure(error, generation);
    }
  }

  private report(accepted: boolean): void {
    const shown = this.shown;
    this.shown = undefined;
    const generation = this.generation;
    if (shown)
      void this.predictor
        .feedback(
          shown.request.query.before,
          shown.request.query.prefix,
          shown.suffix,
          accepted,
        )
        .catch((error) => this.failure(error, generation));
    this.cache.clear();
  }

  private failure(error: unknown, generation: number): void {
    if (this.disposed || this.failed || generation !== this.generation) return;
    this.failed = true;
    this.queued = undefined;
    this.cache.clear();
    this.shown = undefined;
    this.onError(error);
  }

  dismiss(snapshot: Snapshot): void {
    this.dismissed = key(snapshot);
    this.report(false);
    this.generation++;
    this.queued = undefined;
    this.supersede();
  }

  accepted(snapshot: Snapshot): void {
    this.report(true);
    this.dismissed = key(snapshot);
    this.generation++;
    this.queued = undefined;
    this.supersede();
  }

  reset(): void {
    this.generation++;
    this.cache.clear();
    this.session = undefined;
    this.current = undefined;
    this.currentFast = null;
    this.queued = undefined;
    this.shown = undefined;
    this.dismissed = undefined;
    this.supersede();
  }

  /** Re-evaluates the latest editor state after a suggestion source changed under it. */
  refresh(): void {
    const latest = this.latest;
    if (!latest || this.disposed) return;
    this.update(latest.snapshot, latest.query);
    this.onUpdate();
  }

  dispose(): void {
    this.disposed = true;
    this.reset();
  }
}
