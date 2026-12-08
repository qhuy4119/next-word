import { expect, test } from 'claude-code/testing'

import { queryAt, validSuffix } from '../hooks/query'

const at = (text: string) => queryAt(text, text.length)

test('a prose word at the caret is a query', () => {
  expect(at('please dep')).toEqual({ before: 'please ', prefix: 'dep' })
  expect(at("it doesn't")).toEqual({ before: 'it ', prefix: "doesn't" })
  expect(at('tiếng')).toEqual({ before: '', prefix: 'tiếng' })
})

test('before spans earlier lines and is capped to a tail', () => {
  expect(at('first line\nsecond wo')).toEqual({ before: 'first line\nsecond ', prefix: 'wo' })
  const long = 'some words here\n'.repeat(200) + 'ne'
  const query = at(long)
  expect(query?.prefix).toBe('ne')
  expect(query?.before.length).toBe(2000)
})

test('one letter, or a caret short of the line end, is no query', () => {
  expect(at('a d')).toBeUndefined()
  expect(queryAt('deploy now', 6)).toBeUndefined()
  expect(queryAt('deploy\nnow', 6)).toEqual({ before: '', prefix: 'deploy' })
  expect(at('trailing space ')).toBeUndefined()
})

test('code, paths, commands and pastes are not prose', () => {
  expect(at('```\nconst val')).toBeUndefined()
  expect(at('open src/compo')).toBeUndefined()
  expect(at('call fooBa')).toBeUndefined()
  expect(at('version v2ab')).toBeUndefined()
  expect(at('/next-word sta')).toBeUndefined()
  expect(at('!git sta')).toBeUndefined()
  expect(at('<note>a b</note> <b>ins')).toBeUndefined()
  expect(at('[Pasted text #1 +20 lines] and then som')).toBeUndefined()
  expect(at('ask @someo')).toBeUndefined()
})

test('a closed code span leaves the rest of the line prose', () => {
  expect(at('run `npm i` and then dep')).toEqual({ before: 'run `npm i` and then ', prefix: 'dep' })
})

test('huge drafts and lines get no completion', () => {
  expect(at(`${'word '.repeat(10)}\n`.repeat(400) + 'wo')).toBeUndefined()
  expect(at('y '.repeat(600) + 'wo')).toBeUndefined()
})

test('only confident letter suffixes are shown', () => {
  expect(validSuffix({ suffix: 'loy', confidence: 0.4 })).toBe('loy')
  expect(validSuffix({ suffix: 'loy', confidence: 0.1 })).toBeUndefined()
  expect(validSuffix({ suffix: 'lo y', confidence: 0.9 })).toBeUndefined()
  expect(validSuffix({ suffix: '', confidence: 0.9 })).toBeUndefined()
  expect(validSuffix({ suffix: 'x'.repeat(129), confidence: 0.9 })).toBeUndefined()
  expect(validSuffix({ suffix: 'ed', confidence: Number.NaN })).toBeUndefined()
  expect(validSuffix(null)).toBeUndefined()
})
