import { expect, test } from 'claude-code/testing'

import { encodeFrame, FrameDecoder, fromBase64, MAX_FRAME, toBase64 } from '../hooks/framing'

test('a frame is a little-endian length then UTF-8 JSON', () => {
  const frame = encodeFrame({ op: 'health', id: 7 })
  const json = '{"op":"health","id":7}'
  expect(Array.from(frame.subarray(0, 4))).toEqual([json.length, 0, 0, 0])
  expect(new TextDecoder().decode(frame.subarray(4))).toBe(json)
})

test('frames survive base64 and arbitrary piece boundaries', () => {
  const messages = [{ id: 1, suffix: 'loy' }, { id: 2, text: 'tiếng Việt ✓' }, { id: 3 }]
  const wire = new Uint8Array(messages.map(m => encodeFrame(m)).reduce((n, f) => n + f.length, 0))
  let offset = 0
  for (const message of messages) {
    const frame = encodeFrame(message)
    wire.set(frame, offset)
    offset += frame.length
  }
  const crossed = fromBase64(toBase64(wire))
  expect(Array.from(crossed)).toEqual(Array.from(wire))
  for (const size of [1, 3, 7, wire.length]) {
    const decoder = new FrameDecoder()
    const seen: unknown[] = []
    for (let i = 0; i < crossed.length; i += size) seen.push(...decoder.push(crossed.subarray(i, i + size)))
    expect(seen).toEqual(messages)
    expect(decoder.pending).toBe(0)
  }
})

test('an oversized length is refused rather than buffered', () => {
  const header = new Uint8Array(4)
  new DataView(header.buffer).setUint32(0, MAX_FRAME + 1, true)
  expect(() => new FrameDecoder().push(header)).toThrow('exceeds')
})
