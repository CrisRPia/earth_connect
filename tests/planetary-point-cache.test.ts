import { strict as assert } from 'node:assert'
import test from 'node:test'
import {
  createPlanetaryPointCache,
  formatPointCall,
  type CachedPlanetarySample,
} from '../src/workspace/planetaryPointCache.ts'

const complete: CachedPlanetarySample = {
  measurements: [{ variableId: 'moon.slope_1km', unit: 'degree', status: 1, qualityFlags: [], decoded: 12.5 }],
  partial: false,
  cached: false,
}
const moon = { body: 'moon', latitude: 2, longitude: 180 } as const

test('samples are shared between consumers and keyed by body and canonical coordinates', async () => {
  const calls: { body: string; latitude: number; longitude: number }[] = []
  const read = createPlanetaryPointCache(async (body, latitude, longitude) => {
    calls.push({ body, latitude, longitude })
    return complete
  }, new AbortController().signal)
  const signal = new AbortController().signal
  await Promise.all([read(moon, signal), read({ ...moon, longitude: -180 }, signal)])
  await read(moon, signal)
  await read({ ...moon, body: 'mars' }, signal)
  assert.deepEqual(calls, [
    { body: 'moon', latitude: 2, longitude: -180 },
    { body: 'mars', latitude: 2, longitude: -180 },
  ])
  assert.equal(formatPointCall({ body: 'moon', latitude: 2, longitude: -14.5 }), 'moon_point(2.0, -14.5)')
})

test('cancelled revisions do not consume responses, while the next revision can reuse the request', async () => {
  const response = Promise.withResolvers<CachedPlanetarySample>()
  let calls = 0
  const read = createPlanetaryPointCache(() => {
    calls++
    return response.promise
  }, new AbortController().signal)
  const previous = new AbortController()
  const obsolete = read(moon, previous.signal)
  previous.abort()
  await assert.rejects(obsolete, { name: 'AbortError' })
  const current = read(moon, new AbortController().signal)
  response.resolve(complete)
  assert.equal(await current, complete)
  assert.equal(calls, 1)
})

test('partial and failed requests can be refreshed', async t => {
  t.mock.timers.enable({ apis: ['Date'] })
  let calls = 0
  const partial = { ...complete, partial: true }
  const read = createPlanetaryPointCache(async () => {
    calls++
    if (calls === 1) throw new Error('Unavailable')
    return calls === 2 ? partial : complete
  }, new AbortController().signal)
  const signal = new AbortController().signal
  await assert.rejects(read(moon, signal), /Unavailable/)
  assert.equal(await read(moon, signal), partial)
  assert.equal(await read(moon, signal), partial)
  t.mock.timers.tick(9000)
  assert.deepEqual(await read(moon, signal), complete)
  assert.equal(calls, 3)
})

test('in-memory cache evicts least-recently-used entries past maxEntries', async () => {
  const signal = new AbortController().signal
  let calls = 0
  const makeSample = (value: number): CachedPlanetarySample => ({
    measurements: [{ variableId: 'moon.elevation', unit: 'm', status: 1, qualityFlags: [], decoded: value }],
    partial: false,
    cached: false,
  })
  const p1 = { body: 'moon', latitude: 1, longitude: 1 } as const
  const p2 = { body: 'moon', latitude: 2, longitude: 2 } as const
  const p3 = { body: 'moon', latitude: 3, longitude: 3 } as const

  const cache = createPlanetaryPointCache(
    async (_b, lat) => {
      calls++
      return makeSample(lat * 10 + calls)
    },
    signal,
    { maxEntries: 2 },
  )

  const r1 = await cache(p1, signal)
  await cache(p2, signal)
  // Touch p1 so p2 becomes least-recently-used.
  assert.equal(await cache(p1, signal), r1)
  await cache(p3, signal)
  assert.equal(calls, 3)

  // p1 and p3 remain cached; p2 was evicted and reloads.
  assert.equal(await cache(p1, signal), r1)
  assert.equal(calls, 3)
  await cache(p2, signal)
  assert.equal(calls, 4)
})
