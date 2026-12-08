import { expect, test } from 'claude-code/testing'

import type { PromptDecoration } from 'claude-code'

import { type Box, GhostController, type GhostHost } from '../hooks/ghost'
import { noTier1, type Tier1 } from '../hooks/tier1'

interface Painted {
  text: string
  decorations: PromptDecoration[]
}

function harness(tier1: Tier1 = noTier1) {
  const sent: Record<string, unknown>[] = []
  const painted: Painted[] = []
  const cleared = { count: 0 }
  /** What the prompt box reads when a paint lands; the engine's own guard. */
  let screen = ''
  const host: GhostHost = {
    send: message => {
      sent.push(message)
    },
    paint: async (text, decorations) => {
      if (text !== screen) return false
      painted.push({ text, decorations })
      return true
    },
    clearPaint: () => {
      cleared.count++
    },
  }
  const ghost = new GhostController(host, tier1, 'main')
  const type = (text: string, isKeyed = true) => {
    screen = text
    const box: Box = { text, cursor: text.length }
    return ghost.edit(box, isKeyed)
  }
  const ops = () => sent.map(message => message.op)
  const lastComplete = () => [...sent].reverse().find(message => message.op === 'complete')
  return { ghost, sent, painted, cleared, type, ops, lastComplete }
}

const dictionary: Tier1 = {
  name: 'test',
  complete: (_before, prefix) =>
    'deploy'.startsWith(prefix) && prefix.length < 6
      ? { suffix: 'deploy'.slice(prefix.length), confidence: 0.9 }
      : undefined,
}

test('a keyed edit asks the model with a new generation and cancels the previous', () => {
  const { type, sent } = harness()
  expect(type('please de')).toBeUndefined()
  expect(sent).toEqual([{ op: 'complete', session: 'main', gen: 1, before: 'please ', prefix: 'de' }])
  type('please dep')
  expect(sent.slice(1)).toEqual([
    { op: 'cancel', session: 'main', gen: 1 },
    { op: 'complete', session: 'main', gen: 2, before: 'please ', prefix: 'dep' },
  ])
})

test('pastes and folded bursts get no ghost and no request', () => {
  const { type, ops } = harness(dictionary)
  expect(type('please de', false)).toBeUndefined()
  expect(ops()).toEqual([])
})

test('a model result paints at the caret and is reported as painted', async () => {
  const { ghost, type, painted, sent } = harness()
  type('please dep')
  expect(await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.5 })).toBe(true)
  expect(painted).toEqual([
    { text: 'please dep', decorations: [{ start: 10, end: 10, virtualText: 'loy', dimColor: true }] },
  ])
  expect(sent.at(-1)).toEqual({
    op: 'painted', session: 'main', before: 'please ', prefix: 'dep', suffix: 'loy',
  })
  expect(ghost.visible).toEqual({ suffix: 'loy', source: 'model' })
})

test('a result for an older generation or a changed draft never paints', async () => {
  const { ghost, type, painted } = harness()
  type('please de')
  type('please dep')
  expect(await ghost.result({ gen: 1, suffix: 'ploy', confidence: 0.5 })).toBe(false)
  type('please depl')
  expect(await ghost.result({ gen: 2, suffix: 'loy', confidence: 0.5 })).toBe(false)
  // Same generation, but the caret moved since the request.
  ghost.edit({ text: 'please depl', cursor: 3 }, true)
  expect(await ghost.result({ gen: 3, suffix: 'oy', confidence: 0.5 })).toBe(false)
  expect(painted).toEqual([])
})

test('a draft that changes while the paint is in flight leaves no ghost', async () => {
  const sent: Record<string, unknown>[] = []
  let ghost: GhostController
  const host: GhostHost = {
    send: message => {
      sent.push(message)
    },
    paint: async () => {
      ghost.changed({ text: 'please depX', cursor: 11 })
      return true
    },    clearPaint: () => {},
  }
  ghost = new GhostController(host, noTier1, 'main')
  ghost.edit({ text: 'please dep', cursor: 10 }, true)
  expect(await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.5 })).toBe(false)
  expect(ghost.visible).toBeUndefined()
  expect(sent.some(message => message.op === 'painted')).toBe(false)
})

test('low-confidence and non-letter results are not shown', async () => {
  const { ghost, type, painted } = harness()
  type('please dep')
  expect(await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.05 })).toBe(false)
  type('please depl')
  expect(await ghost.result({ gen: 2, suffix: 'oy()', confidence: 0.9 })).toBe(false)
  type('please deplo')
  expect(await ghost.result({ gen: 3, suffix: null })).toBe(false)
  expect(painted).toEqual([])
})

test('typing into a painted model ghost keeps it without asking again', async () => {
  const { ghost, type, ops } = harness()
  type('please dep')
  await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.5 })
  const before = ops().length
  expect(type('please depl')).toEqual({ start: 11, end: 11, virtualText: 'oy', dimColor: true })
  expect(ops().slice(before).includes('complete')).toBe(false)
  expect(type('please deplo')?.virtualText).toBe('y')
  // The word is complete: nothing left to show, so the model is asked again.
  expect(type('please deploy')).toBeUndefined()
  expect(ops().at(-1)).toBe('complete')
})

test('the next edit takes down a painted model ghost, which the terminal would keep', async () => {
  const { ghost, type, cleared } = harness()
  type('please de')
  expect(cleared.count).toBe(0)
  await ghost.result({ gen: 1, suffix: 'ploy', confidence: 0.5 })
  expect(type('please dep')?.virtualText).toBe('loy')
  expect(cleared.count).toBe(1)
  type('please depl')
  expect(cleared.count).toBe(1)
})

test('typing past a model ghost reports it rejected', async () => {
  const { ghost, type, sent } = harness()
  type('please dep')
  await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.5 })
  type('please depe')
  expect(sent.find(message => message.op === 'feedback')).toEqual({
    op: 'feedback', session: 'main', before: 'please ', prefix: 'dep', suffix: 'loy', accepted: false,
  })
})

test('tier 1 answers inside the edit and the model is not asked', () => {
  const { type, ops } = harness(dictionary)
  expect(type('please dep')).toEqual({ start: 10, end: 10, virtualText: 'loy', dimColor: true })
  expect(ops()).toEqual([])
})

test('the model is asked when tier 1 has nothing, and a tier-1 hit cancels it', () => {
  const { type, ops } = harness(dictionary)
  type('please bu')
  expect(ops()).toEqual(['complete'])
  type('please bu de')
  expect(ops()).toEqual(['complete', 'cancel'])
})

test('tier 1 learns acceptances of model ghosts and its own', async () => {
  const accepted: string[] = []
  const learning: Tier1 = {
    ...dictionary,
    feedback: (_before, prefix, suffix, isAccepted) => {
      accepted.push(`${prefix}+${suffix}:${isAccepted}`)
    },
  }
  const { ghost, type } = harness(learning)
  type('please bu')
  await ghost.result({ gen: 1, suffix: 'ild', confidence: 0.5 })
  ghost.accepted(ghost.acceptance({ key: 'tab' })!)
  type('please build de')
  type('please build dex')
  expect(accepted).toEqual(['bu+ild:true', 'de+ploy:false'])
})

test('a bare Tab or Right accepts the visible ghost; anything else passes through', async () => {
  const { ghost, type, sent } = harness()
  expect(ghost.acceptance({ key: 'tab' })).toBeUndefined()
  type('please dep')
  await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.5 })
  expect(ghost.acceptance({ key: 'tab', shift: true })).toBeUndefined()
  expect(ghost.acceptance({ key: 'right', ctrl: true })).toBeUndefined()
  expect(ghost.acceptance({ key: 'right', meta: true })).toBeUndefined()
  expect(ghost.acceptance({ key: 'tab', action: 'autocomplete:accept' })).toBeUndefined()
  expect(ghost.acceptance({ key: 'return' })).toBeUndefined()
  const viaRight = ghost.acceptance({ key: 'right' })
  expect(viaRight?.suffix).toBe('loy')
  const acceptance = ghost.acceptance({ key: 'tab', action: 'chat:cycleMode' })
  expect(acceptance?.suffix).toBe('loy')
  // The fill's own prompt.change may land before the fill resolves.
  ghost.changed({ text: 'please deploy', cursor: 13 })
  ghost.accepted(acceptance!)
  expect(sent.at(-1)).toEqual({
    op: 'feedback', session: 'main', before: 'please ', prefix: 'dep', suffix: 'loy', accepted: true,
  })
  expect(ghost.acceptance({ key: 'tab' })).toBeUndefined()
})

test('a ghost for another draft is never accepted', async () => {
  const { ghost, type } = harness()
  type('please dep')
  await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.5 })
  ghost.changed({ text: 'something else', cursor: 14 })
  expect(ghost.acceptance({ key: 'tab' })).toBeUndefined()
})

test('submitting learns from the prompt and clears the ghost', async () => {
  const { ghost, type, sent } = harness()
  type('please dep')
  await ghost.result({ gen: 1, suffix: 'loy', confidence: 0.5 })
  ghost.submitted('please deploy')
  expect(sent.at(-1)).toEqual({ op: 'observe', session: 'main', prompt: 'please deploy' })
  expect(ghost.visible).toBeUndefined()
})

test('off stops requests, ghosts and learning', () => {
  const { ghost, type, ops } = harness(dictionary)
  type('please de')
  ghost.setEnabled(false)
  expect(type('please dep')).toBeUndefined()
  ghost.submitted('please deploy')
  expect(ops()).toEqual([])
})

test('finishing a prose word warms the model for the next one', () => {
  const { type, sent, ops } = harness()
  type('please deploy')
  type('please deploy ')
  expect(sent.at(-1)).toEqual({ op: 'warm', session: 'main', before: 'please deploy ' })
  expect(ops().slice(-2)).toEqual(['cancel', 'warm'])
  // Punctuation ends the word; the space after it ends nothing new.
  type('please deploy now')
  type('please deploy now,')
  expect(sent.at(-1)).toEqual({ op: 'warm', session: 'main', before: 'please deploy now,' })
  const warms = ops().filter(op => op === 'warm').length
  type('please deploy now, ')
  expect(ops().filter(op => op === 'warm').length).toBe(warms)
})

test('no warm after code, pastes, or a caret inside the line', () => {
  const { ghost, type, ops } = harness()
  type('run `npm` ')
  type('please deploy ', false)
  ghost.edit({ text: 'please deploy now', cursor: 14 }, true)
  expect(ops().includes('warm')).toBe(false)
})
