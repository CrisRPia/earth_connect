import { strict as assert } from 'node:assert'
import test from 'node:test'
import { Av1Height10Decoder, Ecv3ChunkCache, ecv3TileKey } from '../src/shader-test/ecv3.ts'
import { Ecv3TileScheduler } from '../src/shader-test/ecv3TileScheduler.ts'
import {
  sameEcv3View,
  writeEcv3ViewSnapshot,
  type Ecv3BodyState,
  type Ecv3TileJob,
} from '../src/shader-test/ecv3TileTypes.ts'
import { GpuWorkScheduler } from '../src/shader-test/gpuWorkScheduler.ts'
import { intersectUnitSphere } from '../src/shader-test/virtual-tiles.ts'

function fakeDevice() {
  let resolveLost!: (info: GPUDeviceLostInfo) => void
  const lost = new Promise<GPUDeviceLostInfo>(resolve => {
    resolveLost = resolve
  })
  const fences: (() => void)[] = []
  const device = {
    lost,
    queue: {
      onSubmittedWorkDone() {
        return new Promise<void>(resolve => {
          fences.push(resolve)
        })
      },
    },
  } as unknown as GPUDevice
  return {
    device,
    fences,
    flushNextFence() {
      const fn = fences.shift()
      assert.ok(fn, 'expected a pending GPU fence')
      fn()
    },
    lose: () => resolveLost({ reason: 'unknown', message: 'lost' } as GPUDeviceLostInfo),
  }
}

test('drains background units strictly after critical frame submit and ramps up on clean fences', async () => {
  const { device, fences, flushNextFence } = fakeDevice()
  let nowMs = 100
  const idleCallbacks: (() => void)[] = []
  const scheduler = new GpuWorkScheduler(device, {
    now: () => nowMs,
    scheduleIdle: fn => {
      idleCallbacks.push(fn)
      return () => {
        const idx = idleCallbacks.indexOf(fn)
        if (idx >= 0) idleCallbacks.splice(idx, 1)
      }
    },
    initialUnits: 4,
    maxActiveUnits: 6,
    maxIdleUnits: 6,
  })

  let pending = 12
  const log: string[] = []
  let batchCompletes = 0
  scheduler.register({
    hasWork: () => pending > 0,
    runUnit: () => {
      pending--
      log.push(`unit:${12 - pending}`)
      return true
    },
    onBatchComplete: () => {
      batchCompletes++
    },
  })

  // Background work arrives, then critical frame submits before idle callback fires.
  scheduler.requestDrain()
  assert.equal(idleCallbacks.length, 1)
  log.push('frame:1')
  scheduler.notifyFrameSubmitted(nowMs)
  // Submitting a frame cancels the competing idle timer and runs post-frame microtask instead.
  assert.equal(idleCallbacks.length, 0)

  await Promise.resolve()
  // Starts at initialUnits = 4 right after frame 1.
  assert.deepEqual(log, ['frame:1', 'unit:1', 'unit:2', 'unit:3', 'unit:4'])
  assert.equal(batchCompletes, 1)
  assert.equal(fences.length, 1)

  // Clean fence completion before frame 2 ramps batch size up (4 -> 5).
  flushNextFence()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(scheduler.currentBatchUnits, 5)

  // Frame 2 drains 5 units right after frame submit.
  nowMs += 16
  log.push('frame:2')
  scheduler.notifyFrameSubmitted(nowMs)
  await Promise.resolve()
  assert.equal(pending, 3)
  assert.equal(batchCompletes, 2)
  assert.equal(log[5], 'frame:2')
  assert.equal(log[10], 'unit:9')

  // Complete batch 2 cleanly (5 -> 6), then idle callback drains remaining 3 units.
  flushNextFence()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(scheduler.currentBatchUnits, 6)
  nowMs += 80
  assert.equal(idleCallbacks.length, 1)
  idleCallbacks.shift()?.()
  assert.equal(pending, 0)
  assert.equal(batchCompletes, 3)
})

test('backs off batch size and skips upload when a critical frame arrives during an in-flight batch', async () => {
  const { device, fences, flushNextFence } = fakeDevice()
  let nowMs = 0
  const idleCallbacks: (() => void)[] = []
  const scheduler = new GpuWorkScheduler(device, {
    now: () => nowMs,
    scheduleIdle: fn => {
      idleCallbacks.push(fn)
      return () => {
        const idx = idleCallbacks.indexOf(fn)
        if (idx >= 0) idleCallbacks.splice(idx, 1)
      }
    },
    initialUnits: 6,
    maxActiveUnits: 6,
  })

  let pending = 20
  let ran = 0
  scheduler.register({
    hasWork: () => pending > 0,
    runUnit: () => {
      pending--
      ran++
      return true
    },
  })

  scheduler.requestDrain()
  scheduler.notifyFrameSubmitted(nowMs)
  await Promise.resolve()
  assert.equal(ran, 6)
  assert.equal(fences.length, 1)

  // Next critical frame arrives while batch 1 is still executing on the GPU -> skip upload & halve batch size (6 -> 3).
  nowMs += 16
  scheduler.notifyFrameSubmitted(nowMs)
  await Promise.resolve()
  assert.equal(ran, 6)
  assert.equal(scheduler.currentBatchUnits, 3)

  // A second overrun during the SAME in-flight batch does not double-halve.
  nowMs += 16
  scheduler.notifyFrameSubmitted(nowMs)
  assert.equal(scheduler.currentBatchUnits, 3)

  // Once batch 1 finishes, next frame drains the backed-off batch of 3 (does not ramp up on an overrun batch).
  flushNextFence()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(scheduler.currentBatchUnits, 3)
  nowMs += 16
  scheduler.notifyFrameSubmitted(nowMs)
  await Promise.resolve()
  assert.equal(ran, 9)
})

test('ecv3 view snapshot skips unchanged frames and invalidates on fine close-up pans, loupe, or indexRevision', () => {
  const cam = {
    eye: [0, 0, 3] as [number, number, number],
    back: [0, 0, 1] as [number, number, number],
    right: [1, 0, 0] as [number, number, number],
    aspect: 1.6,
    morph: 1,
  }
  const flags = { indexRevision: 1, coneSettled: false }
  const snap = writeEcv3ViewSnapshot(null, 'mars', cam, 4000, null, flags)

  assert.equal(sameEcv3View(snap, 'mars', cam, 4000, null, flags), true)
  assert.equal(sameEcv3View(snap, 'moon', cam, 4000, null, flags), false)
  assert.equal(sameEcv3View(snap, 'mars', cam, 4000, null, { ...flags, indexRevision: 2 }), false)
  assert.equal(sameEcv3View(snap, 'mars', cam, 4000, null, { ...flags, coneSettled: true }), false)
  // Close-up pan (~64 m on Earth unit sphere) must invalidate view demand.
  assert.equal(sameEcv3View(snap, 'mars', { ...cam, eye: [0, 0, 3.00001] }, 4000, null, flags), false)
  assert.equal(sameEcv3View(snap, 'mars', { ...cam, back: [0.00001, 0, 1] }, 4000, null, flags), false)
  assert.equal(sameEcv3View(snap, 'mars', cam, 4002, null, flags), false)
  assert.equal(sameEcv3View(snap, 'mars', cam, 4000, { lon: 0.1, lat: 0.2, zoom: 4 }, flags), false)
})

test('orbital prewarm keeps inFlight tiles in activeDemand when indexRevision advances', () => {
  const empty = new Uint8Array(new ArrayBuffer(0))
  const state: Ecv3BodyState = {
    packs: [
      {
        handle: { url: 'test' },
        packId: 0,
        templates: new Map(),
      },
      null,
      null,
      null,
    ],
    loadingPacks: new Set(),
    failedPacks: new Set(),
    index: new Map(),
    residentAlbedo: new Map(),
    residentNormal: new Map(),
    inFlight: new Set(),
    pageData: empty,
    pageAlbedoView: empty,
    pageNormalView: empty,
    pageTexture: {} as GPUTexture,
    albedoPageDirty: false,
    normalPageDirty: false,
    viewMaxLevel: 0,
    indexed: true,
    indexRevision: 0,
    lastEye: null,
    lastMpp: Infinity,
  }
  for (let ty = 0; ty < 12; ty++) {
    for (let tx = 0; tx < 24; tx++) {
      for (const kind of [0, 1] as const) {
        state.index.set(ecv3TileKey(kind, 0, tx, ty), { packId: 0, tplId: 0, offset: 0, length: 16, aux: 0 })
      }
    }
  }

  let lastDemand = new Set<string>()
  let lastQueue: Ecv3TileJob<'mars'>[] = []
  let cleared = 0
  const scheduler = new Ecv3TileScheduler<'mars'>(
    {
      bodies: ['mars'],
      baseCols: 24,
      baseRows: 12,
      levelCount: 5,
      packCount: 4,
      slotCapacity: 48,
      fadeStride: 96,
      labelPrefix: 'Planetary',
      storage: 'combined',
    },
    { mars: state },
    [new Array(48).fill(null), new Array(48).fill(null)],
    new Ecv3ChunkCache(),
    {
      hasPack: () => true,
      packIdForTile: () => 0,
      ensurePackLoaded: () => undefined,
      ensureGpuPool: () => undefined,
      flushPageTables: () => false,
      replaceViewQueue: (demand, queue) => {
        lastDemand = demand
        lastQueue = queue
      },
      clearViewQueue: () => {
        cleared++
        lastDemand = new Set()
        lastQueue = []
      },
      notifyTileReady: () => undefined,
      isInactive: () => false,
    },
  )

  const camera = {
    eye: [0, 0, 3.2] as [number, number, number],
    right: [1, 0, 0] as [number, number, number],
    up: [0, 1, 0] as [number, number, number],
    back: [0, 0, 1] as [number, number, number],
    aspect: 1.6,
    intersect: intersectUnitSphere,
    morph: 1,
    planetary: true,
  }
  // mpp chosen in the orbital prewarm band (entryThreshold < mpp <= entryThreshold * 5) for Mars.
  const mpp = 8000
  scheduler.updateView('mars', camera, 3_389_500, mpp)
  assert.ok(lastQueue.length > 1, 'initial orbital prewarm should queue visible L0 tiles')
  const firstBatch = lastQueue.slice()

  // Simulate all queued tiles entering inFlight and the first tile finishing upload.
  for (const job of firstBatch) state.inFlight.add(job.key)
  const uploaded = firstBatch[0]
  state.inFlight.delete(uploaded.key)
  state.residentAlbedo.set(uploaded.key, 0)
  state.indexRevision++

  scheduler.updateView('mars', camera, 3_389_500, mpp)
  assert.equal(cleared, 0, 'inFlight orbital tiles must not trigger clearViewQueue')
  const queuedKeys = new Set(lastQueue.map(job => job.key))
  for (const job of firstBatch.slice(1)) {
    assert.ok(lastDemand.has(`mars:${job.key}`), `inFlight tile ${job.key} must stay in activeDemand`)
    assert.ok(!queuedKeys.has(job.key), `already inFlight tile ${job.key} must not be re-queued`)
  }
  scheduler.cancelTimers()
})

test('Av1Height10Decoder batches bursts in priority order, skips stale tiles, and uses one flush per batch', async () => {
  const g = globalThis as unknown as { VideoDecoder?: unknown; EncodedVideoChunk?: unknown }
  const origVD = g.VideoDecoder
  const origEVC = g.EncodedVideoChunk

  const decodedBytes: number[] = []
  let flushCount = 0
  let closedFrames = 0

  class FakeEncodedVideoChunk {
    readonly timestamp: number
    readonly data: Uint8Array
    constructor(init: { type: string; timestamp: number; data: Uint8Array }) {
      this.timestamp = init.timestamp
      this.data = init.data
    }
  }
  class FakeVideoDecoder {
    state = 'configured'
    private readonly onOutput: (f: unknown) => void
    private readonly queued: FakeEncodedVideoChunk[] = []
    constructor(init: { output: (f: unknown) => void }) {
      this.onOutput = init.output
    }
    configure() {}
    decode(chunk: FakeEncodedVideoChunk) {
      decodedBytes.push(chunk.data[0])
      this.queued.push(chunk)
    }
    async flush() {
      flushCount++
      // Emit frames in reverse order to verify timestamp matching.
      const batch = this.queued.splice(0).reverse()
      for (const chunk of batch) {
        const marker = chunk.data[0]
        this.onOutput({
          format: 'I420P10',
          timestamp: chunk.timestamp,
          allocationSize: () => 512 * 16,
          copyTo: async (buf: ArrayBuffer) => {
            new Uint8Array(buf)[0] = marker
            return [{ offset: 0, stride: 512 }]
          },
          close: () => {
            closedFrames++
          },
        })
      }
    }
    close() {
      this.state = 'closed'
    }
  }

  g.VideoDecoder = FakeVideoDecoder
  g.EncodedVideoChunk = FakeEncodedVideoChunk
  try {
    const decoder = new Av1Height10Decoder(8, 1)
    const ac = new AbortController()
    let staleFlag = false
    const pLow = decoder.decode(new Uint8Array([10]), ac.signal, 20)
    const pStale = decoder.decode(new Uint8Array([99]), ac.signal, 5, () => staleFlag)
    const pHigh = decoder.decode(new Uint8Array([1]), ac.signal, 1)
    const pMid = decoder.decode(new Uint8Array([5]), ac.signal, 8)
    // Mark pStale stale before microtask dispatch fires.
    staleFlag = true

    const [rLow, rStale, rHigh, rMid] = await Promise.all([pLow, pStale, pHigh, pMid])
    assert.deepEqual(decodedBytes, [1, 5, 10], 'must decode strictly in priority order and skip stale tile')
    assert.equal(flushCount, 1, 'entire burst must coalesce into a single VideoDecoder.flush()')
    assert.equal(rStale, null)
    assert.equal(rHigh?.yPlane[0], 1)
    assert.equal(rMid?.yPlane[0], 5)
    assert.equal(rLow?.yPlane[0], 10)
    assert.equal(closedFrames, 3)
    decoder.destroy()
  } finally {
    g.VideoDecoder = origVD
    g.EncodedVideoChunk = origEVC
  }
})
