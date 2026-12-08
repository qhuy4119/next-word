import { expect, test } from 'claude-code/testing'

import { type LexiconEngine, LexiconTier1, type StateFile } from '../hooks/tier1'

/** A lexicon whose whole state is the list of prompts it learned, as text. */
class FakeLexicon implements LexiconEngine {
  learned: string[] = []
  lookup(_before: string, prefix: string) {
    const word = this.learned.flatMap(p => p.split(' ')).find(w => w.startsWith(prefix) && w !== prefix)
    return word ? { suffix: word.slice(prefix.length), confidence: 1 } : undefined
  }
  learn(prompt: string) {
    this.learned.push(prompt)
  }
  accept(prefix: string, suffix: string) {
    this.learned.push(`accept:${prefix}${suffix}`)
  }
  saveState() {
    return new TextEncoder().encode(JSON.stringify(this.learned))
  }
  loadState(state: Uint8Array) {
    try {
      const parsed: unknown = JSON.parse(new TextDecoder().decode(state))
      if (!Array.isArray(parsed)) return false
      this.learned = parsed.map(String)
      return true
    } catch {
      return false
    }
  }
  reset() {
    this.learned = []
  }
}

/** One file shared by every session, with compare-and-swap versions. */
function sharedFile(initial?: Uint8Array) {
  const disk = { bytes: initial, version: initial ? 1 : 0 }
  const file: StateFile = {
    path: '/data/lexicon/state-v1.glxs',
    read: async () => (disk.bytes ? { bytes: disk.bytes, version: disk.version } : undefined),
    write: async (bytes, ifVersion) => {
      if (ifVersion !== disk.version) return false
      disk.bytes = bytes
      disk.version++
      return disk.version
    },
  }
  const contents = () => (disk.bytes ? (JSON.parse(new TextDecoder().decode(disk.bytes)) as string[]) : undefined)
  return { file, disk, contents }
}

test('learning answers at once and is saved to the file', async () => {
  const { file, contents } = sharedFile()
  const tier = await LexiconTier1.open(new FakeLexicon(), file)
  tier.observe('please deploy')
  expect(tier.complete('please ', 'dep')).toEqual({ suffix: 'loy', confidence: 1 })
  expect(tier.unsaved).toBe(1)
  await tier.save()
  expect(tier.unsaved).toBe(0)
  expect(contents()).toEqual(['please deploy'])
  expect(tier.stateBytes).toBeGreaterThan(0)
})

test('only accepted ghosts are learned as acceptances', async () => {
  const { file, contents } = sharedFile()
  const tier = await LexiconTier1.open(new FakeLexicon(), file)
  tier.feedback('please ', 'dep', 'loy', false)
  expect(tier.unsaved).toBe(0)
  tier.feedback('please ', 'dep', 'loy', true)
  await tier.save()
  expect(contents()).toEqual(['accept:deploy'])
})

test('two sessions saving the same file keep both sessions learning', async () => {
  const { file, contents } = sharedFile()
  const a = await LexiconTier1.open(new FakeLexicon(), file)
  const b = await LexiconTier1.open(new FakeLexicon(), file)
  a.observe('first from a')
  b.observe('first from b')
  await a.save()
  await b.save()
  expect(contents()).toEqual(['first from a', 'first from b'])
  // b now also answers from what a learned.
  expect(b.complete('', 'fro')).toEqual({ suffix: 'm', confidence: 1 })
  a.observe('second from a')
  await a.save()
  expect(contents()).toEqual(['first from a', 'first from b', 'second from a'])
})

test('a saved state is loaded at start', async () => {
  const { file } = sharedFile(new TextEncoder().encode(JSON.stringify(['please deploy'])))
  const tier = await LexiconTier1.open(new FakeLexicon(), file)
  expect(tier.complete('', 'dep')?.suffix).toBe('loy')
  expect(tier.readOnly).toBeUndefined()
})

test('an unreadable state file is never overwritten', async () => {
  const garbage = new Uint8Array([1, 2, 3])
  const { file, disk } = sharedFile(garbage)
  const tier = await LexiconTier1.open(new FakeLexicon(), file)
  expect(tier.readOnly).toContain('not a state file')
  tier.observe('please deploy')
  await tier.save()
  await tier.reset()
  expect(disk.bytes).toBe(garbage)
  expect(tier.complete('', 'dep')).toBeUndefined()
})

test('reset forgets memory and empties the file', async () => {
  const { file, contents } = sharedFile(new TextEncoder().encode(JSON.stringify(['please deploy'])))
  const tier = await LexiconTier1.open(new FakeLexicon(), file)
  tier.observe('unsaved words')
  await tier.reset()
  expect(tier.unsaved).toBe(0)
  expect(tier.complete('', 'dep')).toBeUndefined()
  expect(contents()).toEqual([])
})
