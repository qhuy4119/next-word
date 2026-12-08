import { expect, mock, test } from 'claude-code/testing'

import type { On, PromptEditInput, PromptEditResult } from 'claude-code'

import { TINY_PRIOR_BASE64 } from './fixtures/tiny-prior'

const COMPOSER = { kind: 'composer' } as const
const run = (args: string) => ({
  command: 'next-word',
  args,
  origin: COMPOSER,
  presentation: { isFullscreen: false, columns: 120 },
})

/** The engine beneath the mod, as far as session.start reaches it. */
function engine(on: On, stored: Record<string, unknown> = {}) {
  const store = { ...stored }
  const files = disk(on)
  const clock = mock.clock(on)
  on('command.register', () => ({ value: { command: 'next-word' } }))
  on('store.get', (_, e) => ({ value: store[e.key] }))
  on('store.set', (_, e) => {
    store[e.key] = e.value
    return { value: { isSet: true, version: 1 } }
  })
  on('process.hookEnv', () => ({
    value: { CLAUDE_PLUGIN_ROOT: '/plugin', CLAUDE_PLUGIN_DATA: '/data' },
  }))
  on('env.get', () => ({ value: undefined }))
  on('prompt.read', () => ({ value: { text: '', cursor: 0 } }))
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('prompt.submit', (_, e) => ({ text: e.text }))
  on('session.end', () => ({ sessionId: 'test' }))
  on('prompt.edit', (_, e) => ({ text: e.text, cursor: e.cursor }))
  return Object.assign(store, { files, clock })
}

/** Files under the data folder, versioned like `$.fs`; the prior is the tiny fixture. */
function disk(on: On) {
  const files = new Map<string, { base64: string; version: number }>()
  on('fs.read', (_, e) => {
    if (/[\\/]lexicon[\\/]common-en\.glxm$/.test(e.path)) return { value: { base64: TINY_PRIOR_BASE64 } }
    const file = files.get(e.path)
    if (!file) return { deny: `fs.read ${e.path} failed: ENOENT` }
    return { value: { base64: file.base64 } }
  })
  on('fs.stat', (_, e) => {
    const file = files.get(e.path)
    if (!file) return { deny: 'fs.stat failed: ENOENT' }
    return { value: { kind: 'file', size: atob(file.base64).length, mtimeMs: 0, isLink: false, version: file.version } }
  })
  on('fs.write', (_, e) => {
    const version = files.get(e.path)?.version ?? 0
    if (e.ifVersion !== undefined && e.ifVersion !== version) return { value: { isSet: false, version } }
    files.set(e.path, { base64: e.base64 ?? '', version: version + 1 })
    return { value: { isSet: true, version: version + 1 } }
  })
  return files
}

const STATE = '/data/lexicon/state-v1.glxs'
/** The saved state file; `$.fs` hands hooks the path in the platform's own spelling. */
const savedState = (files: Map<string, { base64: string }>) =>
  [...files].find(([path]) => /[\\/]data[\\/]lexicon[\\/]state-v1\.glxs$/.test(path))?.[1].base64

test('/next-word status explains a missing model directory', async ($, on) => {
  engine(on)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  const status = await $.command.run(run('status'))
  expect(JSON.stringify(status)).toContain('no model directory')
  expect(JSON.stringify(status)).toContain('Ghost completion: on')
})

test('/next-word off is remembered across sessions', async ($, on) => {
  const store = engine(on)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  await $.command.run(run('off'))
  expect(store.enabled).toBe(false)
  const status = await $.command.run(run(''))
  expect(JSON.stringify(status)).toContain('Ghost completion: off')
})

test('a stored off starts the session off', async ($, on) => {
  engine(on, { enabled: false })
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  const status = await $.command.run(run('status'))
  expect(JSON.stringify(status)).toContain('Ghost completion: off')
})

test('submitting a prompt passes it on unchanged', async ($, on) => {
  engine(on)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  const submitted = await $.prompt.submit({
    text: 'please deploy the build',
    wait: false,
    origin: COMPOSER,
  })
  expect(JSON.stringify(submitted)).toContain('please deploy the build')
})

test('tier 1 runs the real lexicon module, learns on submit and saves shortly after', async ($, on) => {
  const store = engine(on)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  let status = JSON.stringify(await $.command.run(run('status')))
  expect(status).toContain('Tier 1: lexicon n-gram, threshold 0.90: ready')
  for (let i = 0; i < 3; i++) {
    await $.prompt.submit({ text: 'please deploy the service', wait: false, origin: COMPOSER })
  }
  status = JSON.stringify(await $.command.run(run('status')))
  expect(status).toContain('(3 unsaved)')
  await store.clock.advance(2_000)
  expect(savedState(store.files)).toBeDefined()
  status = JSON.stringify(await $.command.run(run('status')))
  expect(status).not.toContain('unsaved')
  expect(status).toContain(STATE)
})

test('learning is saved at session end; /next-word reset forgets it without asking', async ($, on) => {
  const store = engine(on)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  await $.command.run(run('status'))
  await $.prompt.submit({ text: 'please deploy the service', wait: false, origin: COMPOSER })
  await $.session.end({ reason: 'other', sessionId: 'test', resume: { id: 'test' } })
  const saved = savedState(store.files)
  expect(saved).toBeDefined()
  const reply = JSON.stringify(await $.command.run(run('reset')))
  expect(reply).toContain('forgot everything')
  expect(savedState(store.files)).not.toBe(saved)
})

test('prompt.edit shows a tier-1 ghost from what was learned, with no model', async ($, on) => {
  engine(on)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  await $.command.run(run('status'))
  // The engine raises prompt.edit itself, so the test `$` types carry no call for it.
  const edit = ($.prompt as unknown as { edit: (e: PromptEditInput) => Promise<PromptEditResult> }).edit
  const typed = (text: string) =>
    edit({
      origin: COMPOSER, key: { key: text.at(-1) ?? '' }, text, cursor: text.length,
      start: text.length - 1, end: text.length - 1, inputText: text.at(-1) ?? '',
    })
  expect((await typed('please dep')).decorations ?? []).toEqual([])
  for (let i = 0; i < 3; i++) {
    await $.prompt.submit({ text: 'please deploy the service', wait: false, origin: COMPOSER })
  }
  expect((await typed('please dep')).decorations).toEqual([
    { start: 10, end: 10, virtualText: 'loy', dimColor: true },
  ])
})
