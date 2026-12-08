// Prose gating adapted from src/completion/query.ts and prose-gate.ts (pinned
// OMP; see vendor/omp/PROVENANCE.md), over Claude Code's (text, cursor) box.
import { maskNonProse } from './markdown-prose'

export interface Query {
  /** Draft text before the word being typed, capped to a recent tail. */
  before: string
  /** Letters of the word typed so far, at least two letters. */
  prefix: string
}

const BEFORE_LIMIT = 2000
const MAX_PROSE_BUFFER_LENGTH = 20_000
const MAX_PROSE_LINE_LENGTH = 1_000
const CODEISH_CHARACTERS = '\\/@_=:{}[]<>'
const CAMEL_CASE = /\p{Ll}\p{Lu}/u
const WORD_TAIL = /[\p{L}\p{M}'’]+$/u
/** Placeholders the composer leaves for collapsed pastes; the draft is not typed prose. */
const PASTE_MARKERS = ['[Pasted text #', '[paste #']

function tokenAt(text: string, start: number, end: number): string {
  let tokenStart = start
  while (tokenStart > 0 && !/\s/.test(text[tokenStart - 1] ?? '')) tokenStart--
  let tokenEnd = end
  while (tokenEnd < text.length && !/\s/.test(text[tokenEnd] ?? '')) tokenEnd++
  return text.slice(tokenStart, tokenEnd)
}

/** Whether `line[start, end)` is a prose word, judged on the line alone. */
export function isProseWord(line: string, masked: string, start: number, end: number): boolean {
  if (start < 0 || end <= start || end > line.length) return false
  if (masked.slice(start, end).trim().length === 0) return false
  const token = tokenAt(line, start, end)
  for (const char of token) {
    if (CODEISH_CHARACTERS.includes(char)) return false
  }
  if (CAMEL_CASE.test(token) || /\d/.test(token)) return false
  return !line.trimStart().startsWith('/') && !line.startsWith('->') && !line.startsWith('=>')
}

/** Memoized whole-draft mask: fenced code spans lines, so one line alone cannot tell. */
class ProseSource {
  #text = ''
  #mask = ''

  isProse(text: string, offset: number, end: number): boolean {
    if (text.length > MAX_PROSE_BUFFER_LENGTH) return false
    if (this.#text !== text) {
      this.#text = text
      this.#mask = maskNonProse(text)
    }
    return this.#mask.slice(offset, end).trim().length > 0
  }
}

const prose = new ProseSource()

function capBefore(text: string): string {
  if (text.length <= BEFORE_LIMIT) return text
  let cut = text.length - BEFORE_LIMIT
  const unit = text.charCodeAt(cut)
  if (unit >= 0xdc00 && unit <= 0xdfff) cut++
  return text.slice(cut)
}

/**
 * The completion query for a caret at `cursor` in `text`, or undefined when the
 * caret is not at the end of a prose word of two or more letters on its line.
 */
export function queryAt(text: string, cursor: number): Query | undefined {
  if (cursor < 0 || cursor > text.length) return
  if (PASTE_MARKERS.some(marker => text.includes(marker))) return
  // A leading `!` runs the draft as a shell command.
  if (text.trimStart().startsWith('!')) return
  const lineStart = text.lastIndexOf('\n', cursor - 1) + 1
  const newline = text.indexOf('\n', cursor)
  const lineEnd = newline < 0 ? text.length : newline
  if (cursor !== lineEnd) return
  const line = text.slice(lineStart, lineEnd)
  if (line.length > MAX_PROSE_LINE_LENGTH) return
  const match = WORD_TAIL.exec(line)
  if (!match || [...match[0]].filter(c => /\p{L}/u.test(c)).length < 2) return
  const col = line.length
  const start = col - match[0].length
  if (!isProseWord(line, maskNonProse(line), start, col)) return
  if (!prose.isProse(text, lineStart + start, lineStart + col)) return
  return { before: capBefore(text.slice(0, lineStart + start)), prefix: match[0] }
}

/** Characters that end a word, after which the next word's context is known. */
const WORD_END = /[\s.,;:!?)\]"'’]/u

/**
 * The `before` of the next word when the edit at `cursor` just ended a prose
 * word with a space or punctuation, for warming the model ahead of it.
 */
export function finishedWordBefore(text: string, cursor: number): string | undefined {
  if (cursor < 1 || cursor > text.length) return
  const end = text[cursor - 1] ?? ''
  if (end === '\n' || !WORD_END.test(end)) return
  if (!queryAt(text.slice(0, cursor - 1), cursor - 1)) return
  const newline = text.indexOf('\n', cursor)
  if ((newline < 0 ? text.length : newline) !== cursor) return
  return capBefore(text.slice(0, cursor))
}

/** Upstream's display guard: confident, short, and letters only. */
export function validSuffix(
  suggestion: { suffix: string; confidence: number } | null | undefined,
): string | undefined {
  if (!suggestion) return
  const { suffix, confidence } = suggestion
  if (!Number.isFinite(confidence) || confidence < 0.15) return
  if (suffix.length === 0 || suffix.length > 128) return
  return /^[\p{L}\p{M}'’]+$/u.test(suffix) ? suffix : undefined
}
