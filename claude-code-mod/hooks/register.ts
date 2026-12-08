import type { Child, EngineInterface, PluginOptions, PromptDecoration, Register } from 'claude-code'

import { fromBase64, toBase64 } from './base64'
import { type Box, GhostController, type GhostHost } from './ghost'
import { Lexicon } from './lexicon'
import { percentile, type ProcessHost, type Reply, Sidecar } from './sidecar'
import { LexiconTier1, noTier1, type StateFile } from './tier1'

/** One engine session per Claude Code session; its learned state is shared on disk. */
const SESSION = 'main'
/** Prompts longer than this are pastes, not typing worth learning from. */
const MAX_OBSERVED = 100_000
/** Learning is written this long after the last prompt or acceptance, off the typing path. */
const SAVE_DELAY_MS = 2_000
/** `$.fs.read` answers at most 4 MiB of base64 per call. */
const READ_CHUNK = 2 * 1024 * 1024

const text = (value: PluginOptions[string] | undefined) =>
  typeof value === 'string' ? value.trim() : ''

/** Executables to try, the configured one first. */
function sidecarCandidates(configured: string, root: string | undefined): string[] {
  const local = root
    ? [
        `${root}/native/next-word-sidecar.exe`,
        `${root}/native/next-word-sidecar`,
        `${root}/../native/target/release/next-word-sidecar.exe`,
        `${root}/../native/target/release/next-word-sidecar`,
      ]
    : []
  return configured ? [configured, ...local] : local
}

/** The learned-state file through `$.fs`, versioned for compare-and-swap writes. */
function fsStateFile($: EngineInterface, path: string): StateFile {
  return {
    path,
    async read() {
      const stat = await $.fs.stat(path).catch((error: unknown) => {
        if (/ENOENT/.test(String(error))) return undefined
        throw error
      })
      if (!stat) return undefined
      const parts: Uint8Array[] = []
      for (let offset = 0; offset < stat.size; offset += READ_CHUNK) {
        const { base64 } = await $.fs.read(path, { as: 'bytes', offset, length: READ_CHUNK })
        parts.push(fromBase64(base64))
      }
      const bytes = new Uint8Array(parts.reduce((n, part) => n + part.length, 0))
      let at = 0
      for (const part of parts) {
        bytes.set(part, at)
        at += part.length
      }
      return { bytes, version: stat.version }
    },
    async write(bytes, ifVersion) {
      const data = { base64: toBase64(bytes) }
      if (ifVersion === undefined) {
        await $.fs.write(path, data)
        return (await $.fs.stat(path)).version
      }
      const { isSet, version } = await $.fs.write(path, data, { ifVersion })
      return isSet ? version : false
    },
  }
}

/** Tier 1 with the user's learned state, kept in the plugin's data folder outside any project. */
async function openTier1($: EngineInterface, dataDir: string | undefined): Promise<LexiconTier1> {
  const module = await $.wasm.compile('../lexicon/lexicon.wasm')
  const prior = await $.fs.read(`${$.plugin.root}/lexicon/common-en.glxm`, { as: 'bytes' })
  const lexicon = Lexicon.create(module, fromBase64(prior.base64))
  const file: StateFile = dataDir
    ? fsStateFile($, `${dataDir}/lexicon/state-v1.glxs`)
    : { path: '(memory only: no plugin data folder)', read: async () => undefined, write: async () => 0 }
  return LexiconTier1.open(lexicon, file)
}

const kib = (bytes: number) => `${Math.round(bytes / 1024)} KiB`

export const register: Register = (on, options) => {
  let sidecar: Sidecar<Child> | undefined
  let setupError: string | undefined
  let setup: Promise<void> = Promise.resolve()
  // Set by session.start: paints arrive from the read loop, outside any hook.
  let paint: ((draft: string, decorations: PromptDecoration[]) => Promise<boolean>) | undefined
  let clearPaint: (() => void) | undefined

  /** Why model answers did or did not reach the screen, for `/next-word status`. */
  const counts = { answers: 0, empty: 0, painted: 0, refused: 0, stale: 0 }
  const host: GhostHost = {
    send: message => sidecar?.post(message),
    paint: async (draft, decorations) => {
      const isPainted = paint ? await paint(draft, decorations) : false
      if (!isPainted) counts.refused++
      return isPainted
    },
    clearPaint: () => clearPaint?.(),
  }
  const ghost = new GhostController(host, noTier1, SESSION)
  let tier1: LexiconTier1 | undefined
  let tier1State = 'loading'
  let tier1Setup: Promise<void> = Promise.resolve()
  let saveQueued = false
  // Set by session.start, like `paint`.
  let scheduleSave = () => {}

  const onReply = (reply: Reply) => {
    if (typeof reply.gen === 'number' && 'suffix' in reply) {
      counts.answers++
      if (typeof reply.suffix !== 'string' || !reply.suffix) counts.empty++
      void ghost.result({
        gen: reply.gen,
        suffix: typeof reply.suffix === 'string' ? reply.suffix : null,
        confidence: typeof reply.confidence === 'number' ? reply.confidence : 0,
      }).then(isShown => {
        if (isShown) counts.painted++
        else if (typeof reply.suffix === 'string' && reply.suffix) counts.stale++
      })
    } else if (reply.ok === false && sidecar) {
      sidecar.lastError = String(reply.error)
    }
  }

  function startSidecar(
    processes: ProcessHost<Child>,
    env: Record<string, string>,
    envModelDir: string | undefined,
  ): void {
    const modelDir = text(options.modelDir) || (envModelDir ?? '').trim()
    if (!modelDir) {
      setupError = 'no model directory: set the modelDir option or NEXT_WORD_MODEL_DIR'
      return
    }
    const candidates = sidecarCandidates(text(options.sidecarPath), env.CLAUDE_PLUGIN_ROOT)
    if (candidates.length === 0) {
      setupError = 'no sidecar binary: set the sidecarPath option'
      return
    }
    const data = env.CLAUDE_PLUGIN_DATA
    if (!data) {
      setupError = 'no plugin data folder for the model state'
      return
    }
    sidecar = new Sidecar(
      processes,
      { candidates, session: SESSION, modelDir, stateDir: `${data}/state` },
      onReply,
    )
    if (ghost.enabled) sidecar.start()
  }

  on('session.start', async ($, e, next) => {
    const started = await next(e)
    paint = async (draft, decorations) =>
      (await $.prompt.paint({ text: draft, decorations })).isPainted
    clearPaint = () => {
      void $.prompt.paint({ decorations: [] })
    }
    // Paint's stale guard compares against the box as this module may read it,
    // which is the empty box for a module that never calls `$.prompt.read`.
    ghost.changed(await $.prompt.read())
    await $.command.register({
      name: 'next-word',
      description: 'Ghost-text word completion: status, on, off, or reset (forget what it learned)',
      argumentHint: 'status|on|off|reset',
    })
    ghost.setEnabled((await $.store.get('enabled')) !== false)
    scheduleSave = () => {
      if (saveQueued || !tier1) return
      saveQueued = true
      $.clock.after(SAVE_DELAY_MS, () => {
        saveQueued = false
        void tier1?.save().catch(error => {
          void $.ui.log(`ghost: saving learned state: ${String(error)}`, { to: 'debug' })
        })
      })
    }
    const processes: ProcessHost<Child> = {
      open: async argv => (await $.process.open({ argv })).token,
      send: (token, base64) => $.process.send({ token, base64 }),
      read: token => $.process.read({ token, as: 'bytes' }),
      close: token => $.process.close({ token }),
      after: (ms, fn) => {
        $.clock.after(ms, fn)
      },
      now: () => performance.now(),
      log: line => {
        void $.ui.log(line, { to: 'debug' })
      },
    }
    const env = $.process.hookEnv()
    tier1Setup = openTier1($, (await env).CLAUDE_PLUGIN_DATA).then(
      opened => {
        tier1 = opened
        ghost.setTier1(opened)
        tier1State = 'ready'
      },
      error => {
        tier1State = `failed: ${String(error)}`
      },
    )
    setup = (async () => {
      startSidecar(processes, await env, await $.env.get('NEXT_WORD_MODEL_DIR'))
    })().catch(error => {
      setupError = String(error)
    })
    return started
  })

  on('prompt.edit', async ($, e, next) => {
    const result = await next(e)
    try {
      const decoration = ghost.edit({ text: result.text, cursor: result.cursor }, e.key !== undefined)
      if (!decoration) return result
      return { ...result, decorations: [...(result.decorations ?? []), decoration] }
    } catch (error) {
      void $.ui.log(`ghost: edit: ${String(error)}`, { to: 'debug' })
      return result
    }
  })

  on('prompt.change', ($, e, next) => {
    const box: Box = { text: e.text, cursor: e.cursor }
    ghost.changed(box)
    return next(e)
  })

  on('ui.key', { component: 'Prompt', key: ['tab', 'right'] }, async ($, e, next) => {
    const acceptance = ghost.acceptance(e)
    if (!acceptance) return next(e)
    const filled = await $.prompt.fill({ text: acceptance.suffix, mode: 'insert' })
    if (!filled.isFilled) return next(e)
    ghost.accepted(acceptance)
    scheduleSave()
    return {}
  })

  on('prompt.submit', ($, e, next) => {
    const typed = e.origin.kind === 'composer' && !e.command && !e.isMeta
    if (typed && e.text.length <= MAX_OBSERVED) {
      ghost.submitted(e.text)
      scheduleSave()
    } else {
      ghost.changed({ text: '', cursor: 0 })
    }
    return next(e)
  })

  on('session.end', async ($, e, next) => {
    await tier1?.save().catch(error => {
      void $.ui.log(`ghost: saving learned state: ${String(error)}`, { to: 'debug' })
    })
    return next(e)
  })

  on('command.run', { command: 'next-word' }, async ($, e) => {
    const verb = e.args.trim().toLowerCase() || 'status'
    if (verb === 'on' || verb === 'off') {
      const enabled = verb === 'on'
      ghost.setEnabled(enabled)
      await $.store.set('enabled', enabled)
      if (enabled) sidecar?.start()
      else sidecar?.stop()
      return { text: `Ghost completion ${verb}.` }
    }
    if (verb === 'reset') return { text: await reset() }
    if (verb !== 'status') return { text: 'Usage: /next-word status|on|off|reset' }
    return { text: await status() }
  })

  async function reset(): Promise<string> {
    await tier1Setup
    if (!tier1) return `Nothing to reset: tier 1 is ${tier1State}.`
    try {
      await tier1.reset()
    } catch (error) {
      return `Reset in this session only: ${String(error)}`
    }
    return [
      `Tier 1 forgot everything it learned (${tier1.file.path}); the general-English prior stays.`,
      "The model's recent-prompt memory is not touched.",
    ].join('\n')
  }

  async function status(): Promise<string> {
    await Promise.all([setup, tier1Setup])
    const lines = [`Ghost completion: ${ghost.enabled ? 'on' : 'off'}`, `Tier 1: ${tier1 ? tier1.name : 'lexicon'}: ${tier1State}`]
    if (tier1) {
      const state = tier1.readOnly ?? `${kib(tier1.stateBytes)} learned state in ${tier1.file.path}`
      lines.push(`Tier 1 state: ${state}${tier1.unsaved ? ` (${tier1.unsaved} unsaved)` : ''}`)
    }
    if (setupError) lines.push(`Setup: ${setupError}`)
    if (!sidecar) return lines.join('\n')
    lines.push(`Sidecar: ${sidecar.state}${sidecar.binary ? ` (${sidecar.binary})` : ''}`)
    if (sidecar.restarts > 0) lines.push(`Restarts: ${sidecar.restarts}`)
    if (sidecar.lastError) lines.push(`Last error: ${sidecar.lastError}`)
    if (sidecar.state === 'running') {
      const health = await sidecar.request({ op: 'health' })
      if (health.ok === true) {
        lines.push(`Model: ${String(health.model)}`)
        if (typeof health.rssMb === 'number') lines.push(`Sidecar memory: ${health.rssMb} MiB`)
      } else {
        lines.push(`Health: ${String(health.error)}`)
      }
    }
    const p50 = percentile(sidecar.latencies, 0.5)
    const p95 = percentile(sidecar.latencies, 0.95)
    if (p50 !== undefined && p95 !== undefined) {
      lines.push(
        `Completion round trip (last ${sidecar.latencies.length}): p50 ${p50.toFixed(1)} ms, p95 ${p95.toFixed(1)} ms`,
      )
    }
    const { answers, empty, painted, refused, stale } = counts
    lines.push(
      `Model answers: ${answers} (${empty} empty), painted ${painted}, paint refused ${refused}, stale ${stale - refused}`,
    )
    return lines.join('\n')
  }
}
