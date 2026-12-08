// The sidecar's wire format: a 4-byte little-endian payload length, then that
// many bytes of UTF-8 JSON. Child pipes cross `$` as base64 so the binary
// header survives intact.

/** Largest frame either side accepts; matches the sidecar's limit. */
export const MAX_FRAME = 16 * 1024 * 1024

const encoder = new TextEncoder()
const decoder = new TextDecoder()

export function encodeFrame(message: unknown): Uint8Array {
  const payload = encoder.encode(JSON.stringify(message))
  if (payload.length > MAX_FRAME) throw new Error(`frame of ${payload.length} bytes is too large`)
  const frame = new Uint8Array(4 + payload.length)
  new DataView(frame.buffer).setUint32(0, payload.length, true)
  frame.set(payload, 4)
  return frame
}

export function toBase64(bytes: Uint8Array): string {
  let binary = ''
  const chunk = 0x8000
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk))
  }
  return btoa(binary)
}

export function fromBase64(text: string): Uint8Array {
  const binary = atob(text)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  return bytes
}

/** Reassembles frames from pipe pieces of any size. */
export class FrameDecoder {
  #buffer = new Uint8Array(0)

  /**
   * Adds a piece and returns every message it completes. Throws on a frame
   * that is oversized or not JSON: the stream cannot be resynchronised.
   */
  push(piece: Uint8Array): unknown[] {
    const joined = new Uint8Array(this.#buffer.length + piece.length)
    joined.set(this.#buffer)
    joined.set(piece, this.#buffer.length)
    const messages: unknown[] = []
    let offset = 0
    while (joined.length - offset >= 4) {
      const length = new DataView(joined.buffer, offset, 4).getUint32(0, true)
      if (length > MAX_FRAME) throw new Error(`frame of ${length} bytes exceeds the limit`)
      if (joined.length - offset - 4 < length) break
      const payload = joined.subarray(offset + 4, offset + 4 + length)
      messages.push(JSON.parse(decoder.decode(payload)))
      offset += 4 + length
    }
    this.#buffer = joined.slice(offset)
    return messages
  }

  get pending(): number {
    return this.#buffer.length
  }
}
