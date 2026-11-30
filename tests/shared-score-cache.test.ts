import { strict as assert } from 'node:assert'
import test from 'node:test'
import type { ScoreLayout } from '../src/earth-score/index.ts'
import type { ScoreTextures } from '../src/shader-test/computed-scores.ts'
import { ScoreDistribution } from '../src/shader-test/score-style.ts'
import { acquireSharedComputedScore, type SharedScoreData } from '../src/shader-test/sharedScores.ts'

function fakeDevice() {
  let resolveLost!: (info: GPUDeviceLostInfo) => void
  const lost = new Promise<GPUDeviceLostInfo>(resolve => {
    resolveLost = resolve
  })
  const device = { lost } as unknown as GPUDevice
  return {
    device,
    lose: () => resolveLost({ reason: 'unknown', message: 'lost' } as GPUDeviceLostInfo),
  }
}

function fakeScoreData(id: number) {
  let destroyed = 0
  const texture = () =>
    ({
      destroy() {
        destroyed++
      },
    }) as unknown as GPUTexture
  const textures: ScoreTextures = {
    lookup: texture(),
    banks: [texture(), texture()],
    bankSize: 256,
    sites: 472,
  }
  const data: SharedScoreData = {
    textures,
    computed: { layout: { rows: id, sites: [] } as unknown as ScoreLayout, bestAddress: id },
    distribution: new ScoreDistribution(new Uint32Array(256)),
    entries: id,
    bytes: id * 1024,
  }
  return {
    data,
    destroyedCount: () => destroyed,
  }
}

test('deduplicates concurrent requests and destroys textures only after last release', async () => {
  const { device } = fakeDevice()
  let computeCalls = 0
  let releaseCompute!: () => void
  const gate = new Promise<void>(resolve => {
    releaseCompute = resolve
  })
  const firstPayload = fakeScoreData(1)

  const pendingA = acquireSharedComputedScore({
    device,
    key: 'jezero',
    bankSize: 256,
    bankCount: 2,
    compute: async () => {
      computeCalls++
      await gate
      return firstPayload.data
    },
  })
  const pendingB = acquireSharedComputedScore({
    device,
    key: 'jezero',
    bankSize: 256,
    bankCount: 2,
    compute: async () => {
      computeCalls++
      return fakeScoreData(2).data
    },
  })

  releaseCompute()
  const [leaseA, leaseB] = await Promise.all([pendingA, pendingB])
  assert.equal(computeCalls, 1)
  assert.equal(leaseA.data, firstPayload.data)
  assert.equal(leaseB.data, firstPayload.data)

  // Releasing one lease keeps the shared textures alive for the other holder (and idempotent re-release is safe).
  leaseA.release()
  leaseA.release()
  assert.equal(firstPayload.destroyedCount(), 0)

  // A third caller still hits the live cache while leaseB holds a reference.
  const leaseC = await acquireSharedComputedScore({
    device,
    key: 'jezero',
    bankSize: 256,
    bankCount: 2,
    compute: async () => {
      computeCalls++
      return fakeScoreData(3).data
    },
  })
  assert.equal(computeCalls, 1)
  assert.equal(leaseC.data, firstPayload.data)

  leaseB.release()
  assert.equal(firstPayload.destroyedCount(), 0)
  leaseC.release()
  assert.equal(firstPayload.destroyedCount(), 3)

  // After all leases are released, the next call computes fresh textures.
  const freshPayload = fakeScoreData(4)
  const leaseD = await acquireSharedComputedScore({
    device,
    key: 'jezero',
    bankSize: 256,
    bankCount: 2,
    compute: async () => {
      computeCalls++
      return freshPayload.data
    },
  })
  assert.equal(computeCalls, 2)
  assert.equal(leaseD.data, freshPayload.data)
  leaseD.release()
  assert.equal(freshPayload.destroyedCount(), 3)
})

test('aborting one concurrent waiter preserves shared compute; aborting the sole caller cancels and cleans up', async () => {
  const { device } = fakeDevice()
  const abortA = new AbortController()
  let computeSignalAborted = false
  let releaseShared!: () => void
  const sharedGate = new Promise<void>(resolve => {
    releaseShared = resolve
  })
  const sharedPayload = fakeScoreData(10)

  const pendingA = acquireSharedComputedScore({
    device,
    key: 'apollo',
    bankSize: 256,
    bankCount: 2,
    signal: abortA.signal,
    compute: async s => {
      await sharedGate
      computeSignalAborted = s.aborted
      return sharedPayload.data
    },
  })
  const pendingB = acquireSharedComputedScore({
    device,
    key: 'apollo',
    bankSize: 256,
    bankCount: 2,
    compute: async () => fakeScoreData(11).data,
  })

  abortA.abort()
  await assert.rejects(pendingA, { name: 'AbortError' })
  releaseShared()
  const leaseB = await pendingB
  assert.equal(computeSignalAborted, false)
  assert.equal(leaseB.data, sharedPayload.data)
  leaseB.release()
  assert.equal(sharedPayload.destroyedCount(), 3)

  // Sole caller aborts before compute resolves -> compute signal aborts and late textures are destroyed.
  const abortSolo = new AbortController()
  let soloAborted = false
  let releaseSolo!: () => void
  const soloGate = new Promise<void>(resolve => {
    releaseSolo = resolve
  })
  const latePayload = fakeScoreData(12)

  const pendingSolo = acquireSharedComputedScore({
    device,
    key: 'tycho',
    bankSize: 256,
    bankCount: 2,
    signal: abortSolo.signal,
    compute: async s => {
      await soloGate
      soloAborted = s.aborted
      return latePayload.data
    },
  })
  abortSolo.abort()
  await assert.rejects(pendingSolo, { name: 'AbortError' })
  releaseSolo()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(soloAborted, true)
  assert.equal(latePayload.destroyedCount(), 3)
})

test('separates cache entries by bank config and rejects after device loss', async () => {
  const { device, lose } = fakeDevice()
  const p1 = fakeScoreData(21)
  const p2 = fakeScoreData(22)
  const lease1 = await acquireSharedComputedScore({
    device,
    key: 'same-shader',
    bankSize: 256,
    bankCount: 2,
    compute: async () => p1.data,
  })
  const lease2 = await acquireSharedComputedScore({
    device,
    key: 'same-shader',
    bankSize: 128,
    bankCount: 4,
    compute: async () => p2.data,
  })
  assert.notEqual(lease1.data, lease2.data)
  lease1.release()
  lease2.release()

  lose()
  await new Promise(resolve => setTimeout(resolve, 0))
  await assert.rejects(
    acquireSharedComputedScore({
      device,
      key: 'same-shader',
      bankSize: 256,
      bankCount: 2,
      compute: async () => fakeScoreData(23).data,
    }),
    /no longer available/,
  )
})
