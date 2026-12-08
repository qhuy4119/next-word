import { expect, test } from 'claude-code/testing'

import { encodeFrame, FrameDecoder, fromBase64, toBase64 } from '../hooks/framing'
import { percentile, type Piece, type ProcessHost, type Reply, Sidecar } from '../hooks/sidecar'

/** A scripted child per open: answers each request through `respond`. */
class FakeChild {
  readonly received: Record<string, unknown>[] = []
  private readonly frames = new FrameDecoder()
  private readonly pieces: Piece[] = []
  private wake: (() => void) | undefined

  constructor(private readonly respond: (request: Record<string, unknown>) => unknown[]) {}

  write(base64: string): void {
    for (const request of this.frames.push(fromBase64(base64)) as Record<string, unknown>[]) {
      this.received.push(request)
      for (const reply of this.respond(request)) this.emit(reply)
    }
  }

  /** Writes a reply split across two pipe pieces, as a real pipe may. */
  emit(reply: unknown): void {
    const bytes = encodeFrame(reply)
    const cut = Math.max(1, bytes.length >> 1)
    this.push({ stream: 'stdout', base64: toBase64(bytes.subarray(0, cut)) })
    this.push({ stream: 'stdout', base64: toBase64(bytes.subarray(cut)) })
  }

  exit(code: number): void {
    this.push({ exit: { code, signal: null } })
  }

  private push(piece: Piece): void {
    this.pieces.push(piece)
    this.wake?.()
  }

  async read(): Promise<Piece> {
    while (this.pieces.length === 0) await new Promise<void>(resolve => (this.wake = resolve))
    return this.pieces.shift()!
  }
}

const answerAll = (request: Record<string, unknown>) =>
  request.id === undefined ? [] : [{ id: request.id, ok: true, op: request.op, gen: request.gen }]

function harness(spawnable: (binary: string) => boolean = () => true) {
  const children: FakeChild[] = []
  const opened: string[] = []
  const timers: { ms: number; fn: () => void }[] = []
  let clock = 0
  const host: ProcessHost<FakeChild> = {
    open: async argv => {
      opened.push(argv[0]!)
      if (!spawnable(argv[0]!)) throw new Error('ENOENT')
      const child = new FakeChild(answerAll)
      children.push(child)
      return child
    },
    send: async (child, base64) => child.write(base64),
    read: child => child.read(),
    close: async () => {},
    after: (ms, fn) => {
      timers.push({ ms, fn })
    },
    now: () => clock,
    log: () => {},
  }
  const messages: Reply[] = []
  const sidecar = new Sidecar(
    host,
    { candidates: ['a.exe', 'b.exe'], session: 'main', modelDir: '/m', stateDir: '/s' },
    reply => messages.push(reply),
  )
  const settle = () => new Promise<void>(resolve => setTimeoutLike(resolve))
  const advance = (ms: number) => {
    clock += ms
  }
  /** Runs the restart timer the manager scheduled last; returns its delay. */
  const fireRestart = () => {
    const timer = timers.filter(t => t.ms !== 5000).at(-1)!
    timers.splice(timers.indexOf(timer), 1)
    timer.fn()
    return timer.ms
  }
  return { sidecar, children, opened, messages, settle, advance, fireRestart }
}

/** Lets queued promise callbacks run. */
function setTimeoutLike(resolve: () => void): void {
  let rounds = 20
  const spin = (): void => {
    if (--rounds === 0) resolve()
    else void Promise.resolve().then(spin)
  }
  spin()
}

test('starts the first binary that runs and opens the session', async () => {
  const { sidecar, children, opened, settle } = harness(binary => binary === 'b.exe')
  sidecar.start()
  await settle()
  expect(opened).toEqual(['a.exe', 'b.exe'])
  expect(sidecar.state).toBe('running')
  expect(sidecar.binary).toBe('b.exe')
  expect(children[0]!.received[0]).toEqual({
    op: 'open', session: 'main', modelDir: '/m', stateDir: '/s', id: 1,
  })
})

test('posted replies reach the handler and requests resolve by id', async () => {
  const { sidecar, children, messages, settle } = harness()
  sidecar.start()
  await settle()
  sidecar.post({ op: 'complete', session: 'main', gen: 4, before: '', prefix: 'de' })
  await settle()
  expect(messages).toEqual([{ id: 2, ok: true, op: 'complete', gen: 4 }])
  expect(sidecar.latencies.length).toBe(1)
  const health = await sidecar.request({ op: 'health' })
  expect(health.op).toBe('health')
  expect(children[0]!.received.map(r => r.op)).toEqual(['open', 'complete', 'health'])
})

test('nothing is sent while the sidecar is down', async () => {
  const { sidecar, children, settle } = harness()
  sidecar.post({ op: 'complete' })
  expect(await sidecar.request({ op: 'health' })).toEqual({ ok: false, error: 'sidecar stopped' })
  await settle()
  expect(children.length).toBe(0)
})

test('a crash restarts with doubling backoff, reset after a healthy run', async () => {
  const { sidecar, children, settle, advance, fireRestart } = harness()
  sidecar.start()
  await settle()
  children[0]!.exit(1)
  await settle()
  expect(sidecar.state).toBe('backoff')
  expect(sidecar.lastError).toBe('exited with 1')
  expect(fireRestart()).toBe(1000)
  await settle()
  expect(sidecar.state).toBe('running')
  children[1]!.exit(1)
  await settle()
  expect(fireRestart()).toBe(2000)
  await settle()
  advance(60_000)
  children[2]!.exit(1)
  await settle()
  expect(fireRestart()).toBe(1000)
  await settle()
  expect(sidecar.restarts).toBe(3)
  expect(children.length).toBe(4)
})

test('no runnable binary backs off and keeps trying', async () => {
  const { sidecar, opened, settle, fireRestart } = harness(() => false)
  sidecar.start()
  await settle()
  expect(sidecar.state).toBe('backoff')
  expect(sidecar.lastError).toBe('b.exe: Error: ENOENT')
  fireRestart()
  await settle()
  expect(opened).toEqual(['a.exe', 'b.exe', 'a.exe', 'b.exe'])
})

test('stop ends the child and cancels the pending restart', async () => {
  const { sidecar, children, settle, fireRestart } = harness()
  sidecar.start()
  await settle()
  children[0]!.exit(1)
  await settle()
  sidecar.stop()
  fireRestart()
  await settle()
  expect(sidecar.state).toBe('stopped')
  expect(children.length).toBe(1)
})

test('percentile picks the nearest rank', () => {
  expect(percentile([], 0.5)).toBeUndefined()
  expect(percentile([5, 1, 3], 0.5)).toBe(3)
  expect(percentile([1, 2, 3, 4, 100], 0.95)).toBe(100)
})
