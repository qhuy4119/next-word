// What ghost text the prompt shows, when the model is asked, and when a key
// accepts. Pure: the hooks module supplies the I/O through `GhostHost`.
import type { PromptDecoration } from 'claude-code'

import { finishedWordBefore, type Query, queryAt, validSuffix } from './query'
import type { Tier1 } from './tier1'

export interface Box {
  text: string
  cursor: number
}

/** A sidecar reply to `complete`, as far as the controller reads it. */
export interface CompleteReply {
  gen: number
  suffix?: string | null
  confidence?: number
}

export interface GhostHost {
  /** Fire-and-forget message to the sidecar; dropped while it is down. */
  send(message: Record<string, unknown>): void
  /** `$.prompt.paint` with a stale guard on `text`; resolves whether it painted. */
  paint(text: string, decorations: PromptDecoration[]): Promise<boolean>
  /** Takes down what `paint` put up; in the terminal, paints outlive the edits after them. */
  clearPaint(): void
}

export interface KeyPress {
  key: string
  ctrl?: true
  shift?: true
  meta?: true
  action?: string
}

type Source = 'model' | 'tier1'

export interface Shown {
  box: Box
  query: Query
  suffix: string
  source: Source
}

export interface Acceptance {
  suffix: string
  shown: Shown
}

/** The model's last answer, kept while the person types into it. */
interface Cached {
  before: string
  word: string
}

export function ghostDecoration(cursor: number, suffix: string): PromptDecoration {
  return { start: cursor, end: cursor, virtualText: suffix, dimColor: true }
}

const sameBox = (a: Box, b: Box) => a.text === b.text && a.cursor === b.cursor

/** The rest of a cached word the person is still typing, if it still fits. */
export function continuation(cached: Cached | undefined, query: Query): string | undefined {
  if (!cached || cached.before !== query.before) return
  if (!cached.word.startsWith(query.prefix) || cached.word.length <= query.prefix.length) return
  return cached.word.slice(query.prefix.length)
}

export class GhostController {
  enabled = true
  /** The box as the last edit or change left it. */
  box: Box = { text: '', cursor: 0 }
  private generation = 0
  private pending: { gen: number; box: Box; query: Query } | undefined
  private shown: Shown | undefined
  private cached: Cached | undefined
  private isPaintStanding = false

  constructor(
    private readonly host: GhostHost,
    private tier1: Tier1,
    private readonly session: string,
  ) {}

  get tier1Name(): string {
    return this.tier1.name
  }

  setTier1(tier1: Tier1): void {
    this.tier1 = tier1
  }

  /** The ghost on screen now, if any. */
  get visible(): { suffix: string; source: Source } | undefined {
    const shown = this.shown
    return shown && sameBox(shown.box, this.box)
      ? { suffix: shown.suffix, source: shown.source }
      : undefined
  }

  /**
   * One edit landed. Answers the decoration to show with it, from memory only
   * (the model's cached word, then tier 1), and asks the model in the
   * background only when memory has nothing.
   * `isKeyed` is false for pastes and folded bursts, which get no completion.
   */
  edit(box: Box, isKeyed: boolean): PromptDecoration | undefined {
    this.box = box
    this.clearPaint()
    if (!this.enabled) return
    const query = isKeyed ? queryAt(box.text, box.cursor) : undefined
    this.reportTypedPast(query)
    if (!query) {
      this.cancelPending()
      const before = isKeyed ? finishedWordBefore(box.text, box.cursor) : undefined
      if (before !== undefined) this.host.send({ op: 'warm', session: this.session, before })
      return
    }
    const fromModel = continuation(this.cached, query)
    const fromTier1 = fromModel
      ? undefined
      : validSuffix(this.tier1.complete(query.before, query.prefix))
    const suffix = fromModel ?? fromTier1
    if (suffix) {
      this.shown = { box, query, suffix, source: fromModel ? 'model' : 'tier1' }
      if (fromTier1) this.tier1.painted?.(query.before, query.prefix, fromTier1)
    }
    if (suffix) this.cancelPending()
    else this.request(box, query)
    return suffix ? ghostDecoration(box.cursor, suffix) : undefined
  }

  /** The box changed without an edit (history, clear, a plugin's fill). */
  changed(box: Box): void {
    this.box = box
    this.clearPaint()
    this.shown = undefined
    this.cancelPending()
  }

  /** A `complete` reply arrived; paints it if it is still for the draft on screen. */
  async result(reply: CompleteReply): Promise<boolean> {
    const pending = this.pending
    if (!pending || reply.gen !== pending.gen) return false
    this.pending = undefined
    if (!this.enabled || !sameBox(pending.box, this.box)) return false
    const suffix = validSuffix(
      reply.suffix == null ? undefined : { suffix: reply.suffix, confidence: reply.confidence ?? 0 },
    )
    if (!suffix) return false
    const { box, query } = pending
    const isPainted = await this.host.paint(box.text, [ghostDecoration(box.cursor, suffix)])
    if (isPainted) this.isPaintStanding = true
    if (!isPainted || !sameBox(box, this.box)) return false
    this.shown = { box, query, suffix, source: 'model' }
    this.cached = { before: query.before, word: query.prefix + suffix }
    this.host.send({ op: 'painted', session: this.session, ...query, suffix })
    return true
  }

  /**
   * What a key press should accept, or undefined to let the key do its own
   * job: only a bare Tab or Right, with a ghost on the current draft, and no
   * autocomplete menu claiming the key.
   */
  acceptance(press: KeyPress): Acceptance | undefined {
    if (!this.enabled || press.ctrl || press.shift || press.meta) return
    if (press.key !== 'tab' && press.key !== 'right') return
    if (press.action?.startsWith('autocomplete:')) return
    const shown = this.shown
    if (!shown || !sameBox(shown.box, this.box)) return
    return { suffix: shown.suffix, shown }
  }

  /**
   * `acceptance`'s suffix is in the draft. Takes the acceptance itself, since
   * the fill's own `prompt.change` may already have cleared the visible ghost.
   */
  accepted(acceptance: Acceptance): void {
    if (this.shown === acceptance.shown) this.shown = undefined
    this.cached = undefined
    this.cancelPending()
    this.feedback(acceptance.shown, true)
  }

  /** A prompt was sent: learn from it and start the next draft clean. */
  submitted(text: string): void {
    this.shown = undefined
    this.cached = undefined
    this.cancelPending()
    if (!this.enabled || text.trim().length === 0) return
    this.tier1.observe?.(text)
    this.host.send({ op: 'observe', session: this.session, prompt: text })
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled
    if (!enabled) {
      this.clearPaint()
      this.shown = undefined
      this.cached = undefined
      this.cancelPending()
    }
  }

  private clearPaint(): void {
    if (!this.isPaintStanding) return
    this.isPaintStanding = false
    this.host.clearPaint()
  }

  private request(box: Box, query: Query): void {
    this.cancelPending()
    const gen = ++this.generation
    this.pending = { gen, box, query }
    this.host.send({ op: 'complete', session: this.session, gen, ...query })
  }

  private cancelPending(): void {
    if (!this.pending) return
    this.host.send({ op: 'cancel', session: this.session, gen: this.pending.gen })
    this.pending = undefined
  }

  /** A shown ghost the person typed or moved away from counts as rejected. */
  private reportTypedPast(query: Query | undefined): void {
    const shown = this.shown
    if (!shown) return
    const word = shown.query.prefix + shown.suffix
    if (query && query.before === shown.query.before && word.startsWith(query.prefix)) return
    this.shown = undefined
    this.feedback(shown, false)
  }

  /** Tier 1 learns every acceptance, whichever source showed it; the model hears about its own. */
  private feedback(shown: Shown, accepted: boolean): void {
    const { before, prefix } = shown.query
    if (accepted || shown.source === 'tier1') {
      this.tier1.feedback?.(before, prefix, shown.suffix, accepted)
    }
    if (shown.source === 'tier1') return
    this.host.send({
      op: 'feedback',
      session: this.session,
      before,
      prefix,
      suffix: shown.suffix,
      accepted,
    })
  }
}
