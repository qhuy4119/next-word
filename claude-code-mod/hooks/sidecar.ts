// The sidecar process: started on demand, read in a background loop, restarted
// with backoff when it dies. Nothing here is ever awaited by a typing hook.
import { encodeFrame, FrameDecoder, fromBase64, toBase64 } from './framing'

/** The one child-process piece shape the loop reads (`$.process.read` as bytes). */
export type Piece =
  | { stream: 'stdout' | 'stderr'; text: string }
  | { stream: 'stdout' | 'stderr'; base64: string }
  | { exit: { code: number | null; signal: string | null } }

/** What the manager needs from `$`, so tests can drive it without a process. */
export interface ProcessHost<T> {
  open(argv: readonly string[]): Promise<T>
  send(token: T, base64: string): Promise<void>
  read(token: T): Promise<Piece>
  close(token: T): Promise<void>
  after(ms: number, fn: () => void): void
  now(): number
  log(text: string): void
}

export interface SidecarConfig {
  /** Executables to try in order; the first that starts and answers `open` wins. */
  candidates: readonly string[]
  session: string
  modelDir: string
  stateDir: string
}

export type Reply = Record<string, unknown> & { id?: number; ok?: boolean }

export type SidecarState = 'stopped' | 'starting' | 'running' | 'backoff'

const FIRST_BACKOFF_MS = 1000
const MAX_BACKOFF_MS = 60_000
/** A child that ran this long counts as healthy, so the next crash starts backoff over. */
const HEALTHY_RUN_MS = 30_000
const REQUEST_TIMEOUT_MS = 5000
const LATENCY_SAMPLES = 200

const encoder = new TextEncoder()

interface Waiter {
  resolve: (reply: Reply) => void
  sentAt: number
}

export class Sidecar<T> {
  state: SidecarState = 'stopped'
  restarts = 0
  lastError: string | undefined
  /** Client-side round trips of recent `complete` requests, in ms. */
  readonly latencies: number[] = []
  binary: string | undefined
  private token: T | undefined
  private epoch = 0
  private nextId = 1
  private backoffMs = FIRST_BACKOFF_MS
  private startedAt = 0
  private readonly waiters = new Map<number, Waiter>()
  private readonly sentAt = new Map<number, number>()

  constructor(
    private readonly host: ProcessHost<T>,
    private readonly config: SidecarConfig,
    private readonly onMessage: (reply: Reply) => void,
  ) {}

  /** Starts the child unless it is already up or starting. */
  start(): void {
    if (this.state === 'running' || this.state === 'starting') return
    void this.launch(++this.epoch)
  }

  /** Stops the child and any pending restart; `start` brings it back. */
  stop(): void {
    this.epoch++
    this.state = 'stopped'
    const token = this.token
    this.token = undefined
    this.failWaiters('sidecar stopped')
    if (token !== undefined) void this.host.close(token).catch(() => {})
  }

  /** Sends without waiting; dropped unless the child is running. */
  post(message: Record<string, unknown>): void {
    if (this.state !== 'running' || this.token === undefined) return
    const id = this.nextId++
    if (message.op === 'complete') this.sentAt.set(id, this.host.now())
    this.write(this.token, { ...message, id })
  }

  /** Sends and resolves the reply; an error reply once down or after a timeout. */
  request(message: Record<string, unknown>): Promise<Reply> {
    if (this.state !== 'running' || this.token === undefined) {
      return Promise.resolve({ ok: false, error: `sidecar ${this.state}` })
    }
    const id = this.nextId++
    const token = this.token
    return new Promise<Reply>(resolve => {
      this.waiters.set(id, { resolve, sentAt: this.host.now() })
      this.host.after(REQUEST_TIMEOUT_MS, () => {
        if (!this.waiters.delete(id)) return
        resolve({ ok: false, error: 'sidecar timed out' })
      })
      this.write(token, { ...message, id })
    })
  }

  private write(token: T, message: Record<string, unknown>): void {
    let base64: string
    try {
      base64 = toBase64(encodeFrame(message))
    } catch (error) {
      this.host.log(`ghost: not sent: ${String(error)}`)
      return
    }
    void this.host.send(token, base64).catch(error => {
      this.host.log(`ghost: send failed: ${String(error)}`)
    })
  }

  private async launch(epoch: number): Promise<void> {
    this.state = 'starting'
    for (const binary of this.config.candidates) {
      if (epoch !== this.epoch) return
      let token: T
      try {
        token = await this.host.open([binary])
      } catch (error) {
        this.lastError = `${binary}: ${String(error)}`
        continue
      }
      if (epoch !== this.epoch) {
        void this.host.close(token).catch(() => {})
        return
      }
      this.token = token
      this.binary = binary
      this.startedAt = this.host.now()
      this.state = 'running'
      const opened = this.request({
        op: 'open',
        session: this.config.session,
        modelDir: this.config.modelDir,
        stateDir: this.config.stateDir,
      })
      const ended = this.readLoop(token)
      const reply = await Promise.race([opened, ended.then((): Reply => ({ ok: false }))])
      if (reply.ok === true) {
        this.lastError = undefined
        const exit = await ended
        if (epoch !== this.epoch) return
        this.release(token, exit)
        if (this.host.now() - this.startedAt >= HEALTHY_RUN_MS) this.backoffMs = FIRST_BACKOFF_MS
        this.scheduleRestart(epoch)
        return
      }
      this.release(token, `${binary}: ${String(reply.error ?? 'exited before answering open')}`)
      await ended
      if (epoch !== this.epoch) return
      this.state = 'starting'
    }
    if (epoch === this.epoch) this.scheduleRestart(epoch)
  }

  /** Reads until the child's output ends; resolves how it ended. */
  private async readLoop(token: T): Promise<string> {
    const frames = new FrameDecoder()
    try {
      for (;;) {
        const piece = await this.host.read(token)
        if ('exit' in piece) return `exited with ${piece.exit.code ?? piece.exit.signal}`
        if (piece.stream === 'stderr') {
          this.host.log(`ghost sidecar: ${'text' in piece ? piece.text : atob(piece.base64)}`)
          continue
        }
        const bytes = 'base64' in piece ? fromBase64(piece.base64) : encoder.encode(piece.text)
        for (const message of frames.push(bytes)) this.dispatch(message as Reply)
      }
    } catch (error) {
      return String(error)
    }
  }

  private release(token: T, error: string): void {
    if (this.token === token) this.token = undefined
    this.lastError = error
    this.failWaiters(`sidecar ${error}`)
    void this.host.close(token).catch(() => {})
  }

  private dispatch(reply: Reply): void {
    const id = typeof reply.id === 'number' ? reply.id : undefined
    if (id !== undefined) {
      const sent = this.sentAt.get(id)
      if (sent !== undefined) {
        this.sentAt.delete(id)
        this.latencies.push(this.host.now() - sent)
        if (this.latencies.length > LATENCY_SAMPLES) this.latencies.shift()
      }
      const waiter = this.waiters.get(id)
      if (waiter) {
        this.waiters.delete(id)
        waiter.resolve(reply)
        return
      }
    }
    this.onMessage(reply)
  }

  private failWaiters(error: string): void {
    for (const [id, waiter] of this.waiters) {
      this.waiters.delete(id)
      waiter.resolve({ ok: false, error })
    }
    this.sentAt.clear()
  }

  private scheduleRestart(epoch: number): void {
    this.state = 'backoff'
    const delay = this.backoffMs
    this.backoffMs = Math.min(this.backoffMs * 2, MAX_BACKOFF_MS)
    this.host.after(delay, () => {
      if (epoch !== this.epoch) return
      this.restarts++
      void this.launch(epoch)
    })
  }
}

/** Nearest-rank percentile of `samples`, or undefined when there are none. */
export function percentile(samples: readonly number[], fraction: number): number | undefined {
  if (samples.length === 0) return
  const sorted = [...samples].sort((a, b) => a - b)
  return sorted[Math.min(sorted.length - 1, Math.round(fraction * (sorted.length - 1)))]
}
