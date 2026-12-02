import { strict as assert } from 'node:assert'
import test from 'node:test'
import { BC7_TARGET_STRIP_BLOCKS, computeBc7StripPlan } from '../src/shader-test/bc7Layout.ts'
import { Av1Height10Decoder, Ecv3ChunkCache, ecv3TileKey } from '../src/shader-test/ecv3.ts'
import { Ecv3TileScheduler } from '../src/shader-test/ecv3TileScheduler.ts'
import {
  sameEcv3View,
  writeEcv3ViewSnapshot,
  type Ecv3BodyState,
  type Ecv3TileJob,
} from '../src/shader-test/ecv3TileTypes.ts'
import { acquireGpuFrameGuard, GpuWorkScheduler, isGpuFrameGuarded } from '../src/shader-test/gpuWorkScheduler.ts'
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

test('Ecv3TileScheduler preserves close-up demand when a second orbital preview shares the cache', () => {
  const empty = new Uint8Array(4)
  const state: Ecv3BodyState = {
    packs: [
      {
        handle: { url: 'http://test.invalid/earth.ecv3', key: 'earth:0' },
        packId: 0,
        templates: new Map(),
      },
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
  for (let lv = 0; lv < 2; lv++) {
    const cols = 4 << lv
    const rows = 2 << lv
    for (let ty = 0; ty < rows; ty++) {
      for (let tx = 0; tx < cols; tx++) {
        state.index.set(ecv3TileKey(0, lv, tx, ty), { packId: 0, tplId: 0, offset: 0, length: 16, aux: 0 })
      }
    }
  }

  let lastDemand = new Set<string>()
  let lastQueue: Ecv3TileJob<'earth'>[] = []
  let cleared = 0
  const scheduler = new Ecv3TileScheduler<'earth'>(
    {
      bodies: ['earth'],
      baseCols: 4,
      baseRows: 2,
      levelCount: 2,
      packCount: 1,
      slotCapacity: 32,
      fadeStride: 64,
      labelPrefix: 'Earth',
      storage: 'split',
    },
    { earth: state },
    [new Array(32).fill(null), new Array(32).fill(null)],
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

  const closeCamera = {
    eye: [0, 0, 1.05] as [number, number, number],
    right: [1, 0, 0] as [number, number, number],
    up: [0, 1, 0] as [number, number, number],
    back: [0, 0, 1] as [number, number, number],
    aspect: 1.6,
    intersect: intersectUnitSphere,
    morph: 1,
    planetary: false,
  }
  const orbitalCamera = { ...closeCamera, eye: [0, 0, 4.0] as [number, number, number] }
  const viewA = { id: 'closeup-pane' }
  const viewB = { id: 'orbital-pane' }

  scheduler.updateView('earth', closeCamera, 6_378_137, 2500, null, viewA)
  assert.ok(lastDemand.size > 0, 'close-up pane should demand tiles')
  const closeDemand = new Set(lastDemand)
  const closeMaxLevel = state.viewMaxLevel

  // Second pane at full-globe orbital zoom renders next and must NOT clear or clobber viewA.
  scheduler.updateView('earth', orbitalCamera, 6_378_137, 150_000, null, viewB)
  assert.equal(cleared, 0, 'orbital second pane must not clear close-up pane queue')
  assert.deepEqual(lastDemand, closeDemand)
  assert.equal(state.viewMaxLevel, closeMaxLevel)
  assert.ok(lastQueue.length > 0)

  // Releasing viewA leaves only orbital viewB -> queue clears cleanly.
  scheduler.releaseView(viewA)
  assert.equal(cleared, 1)
  assert.equal(lastDemand.size, 0)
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

function fakeEncoderDevice() {
  const base = fakeDevice()
  let encodersCreated = 0
  let submits = 0
  const device = Object.assign(base.device, {
    createCommandEncoder() {
      encodersCreated++
      return {
        finish: () => ({ id: encodersCreated }) as unknown as GPUCommandBuffer,
      } as unknown as GPUCommandEncoder
    },
  })
  const origQueue = base.device.queue
  Object.defineProperty(device, 'queue', {
    value: {
      onSubmittedWorkDone: origQueue.onSubmittedWorkDone.bind(origQueue),
      submit() {
        submits++
      },
    },
  })
  return {
    ...base,
    device,
    get encodersCreated() {
      return encodersCreated
    },
    get submits() {
      return submits
    },
  }
}

test('runUnits enforces priority order, shares one command encoder per batch, and awaits the final fence', async () => {
  const gpu = fakeEncoderDevice()
  const idleCallbacks: (() => void)[] = []
  const scheduler = new GpuWorkScheduler(gpu.device, {
    now: () => 1000,
    scheduleIdle: fn => {
      idleCallbacks.push(fn)
      return () => {
        const idx = idleCallbacks.indexOf(fn)
        if (idx >= 0) idleCallbacks.splice(idx, 1)
      }
    },
    maxIdleUnits: 4,
  })

  const order: string[] = []
  let bootDone = false
  let interactiveDone = false

  const bootJob = scheduler
    .runUnits({
      priority: 'boot',
      count: 3,
      run(i, batch) {
        batch.getEncoder()
        order.push(`boot:${i}`)
      },
    })
    .then(() => {
      bootDone = true
    })

  const streamingJob = scheduler.runUnits({
    priority: 'streaming',
    count: 2,
    run(i, batch) {
      batch.getEncoder()
      order.push(`stream:${i}`)
    },
  })

  const interactiveJob = scheduler
    .runUnits({
      priority: 'interactive',
      count: 2,
      run(i, batch) {
        batch.getEncoder()
        order.push(`interactive:${i}`)
      },
    })
    .then(() => {
      interactiveDone = true
    })

  assert.equal(idleCallbacks.length, 1)
  // Batch 1 (maxIdleUnits = 4): both interactive units, then both streaming units, sharing 1 encoder & 1 submit.
  idleCallbacks.shift()?.()
  assert.deepEqual(order, ['interactive:0', 'interactive:1', 'stream:0', 'stream:1'])
  assert.equal(gpu.encodersCreated, 1)
  assert.equal(gpu.submits, 1)
  // Final fence has not resolved yet.
  await Promise.resolve()
  assert.equal(interactiveDone, false)

  gpu.flushNextFence()
  await Promise.all([interactiveJob, streamingJob])
  assert.equal(interactiveDone, true)
  assert.equal(bootDone, false)

  // Batch 2 drains all 3 boot units.
  assert.equal(idleCallbacks.length, 1)
  idleCallbacks.shift()?.()
  assert.deepEqual(order, ['interactive:0', 'interactive:1', 'stream:0', 'stream:1', 'boot:0', 'boot:1', 'boot:2'])
  assert.equal(gpu.encodersCreated, 2)
  assert.equal(gpu.submits, 2)
  assert.equal(bootDone, false)

  gpu.flushNextFence()
  await bootJob
  assert.equal(bootDone, true)
  scheduler.dispose()
})

test('runUnits cancels cleanly mid-job on AbortSignal and isolates per-job errors', async () => {
  const gpu = fakeEncoderDevice()
  const idleCallbacks: (() => void)[] = []
  const scheduler = new GpuWorkScheduler(gpu.device, {
    now: () => 1000,
    scheduleIdle: fn => {
      idleCallbacks.push(fn)
      return () => {
        const idx = idleCallbacks.indexOf(fn)
        if (idx >= 0) idleCallbacks.splice(idx, 1)
      }
    },
    maxIdleUnits: 2,
  })

  const controller = new AbortController()
  const ranAbort: number[] = []
  const abortedJob = scheduler.runUnits({
    priority: 'boot',
    count: 5,
    signal: controller.signal,
    run(i, batch) {
      batch.getEncoder()
      ranAbort.push(i)
    },
  })

  // Batch 1 executes units 0 and 1, then aborts before fence 1 completes.
  idleCallbacks.shift()?.()
  assert.deepEqual(ranAbort, [0, 1])
  controller.abort(new DOMException('Cancelled', 'AbortError'))
  await assert.rejects(abortedJob, { name: 'AbortError' })
  gpu.flushNextFence()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(idleCallbacks.length, 0, 'cancelled job must not schedule further slices')

  // Error isolation: a throwing job rejects itself while a sibling job finishes cleanly.
  const healthyUnits: number[] = []
  const failingJob = scheduler.runUnits({
    priority: 'interactive',
    count: 2,
    run(i) {
      if (i === 0) throw new Error('boom')
    },
  })
  const healthyJob = scheduler.runUnits({
    priority: 'boot',
    count: 2,
    run(i, batch) {
      batch.getEncoder()
      healthyUnits.push(i)
    },
  })

  idleCallbacks.shift()?.()
  await assert.rejects(failingJob, { message: 'boom' })
  assert.deepEqual(healthyUnits, [0, 1])
  gpu.flushNextFence()
  await healthyJob
  scheduler.dispose()
})

test('global GPU frame guard paces slices adaptively and resumes full idle bursts on release', async () => {
  const gpu = fakeEncoderDevice()
  let nowMs = 100
  const idleCallbacks: (() => void)[] = []
  const scheduler = new GpuWorkScheduler(gpu.device, {
    now: () => nowMs,
    scheduleIdle: fn => {
      idleCallbacks.push(fn)
      return () => {
        const idx = idleCallbacks.indexOf(fn)
        if (idx >= 0) idleCallbacks.splice(idx, 1)
      }
    },
    initialGuardedUnits: 2,
    maxGuardedUnits: 4,
    maxIdleUnits: 16,
    guardedSliceBudgetMs: 6,
  })

  assert.equal(isGpuFrameGuarded(), false)
  assert.equal(scheduler.sliceBudgetMs(35), 35)

  const release1 = acquireGpuFrameGuard()
  const release2 = acquireGpuFrameGuard()
  try {
    assert.equal(isGpuFrameGuarded(), true)
    assert.equal(scheduler.sliceBudgetMs(35), 6)

    const ran: number[] = []
    const job = scheduler.runUnits({
      priority: 'boot',
      count: 15,
      run(i, batch) {
        batch.getEncoder()
        ran.push(i)
      },
    })

    // First guarded drain submits only initialGuardedUnits = 2 (never full idle 16).
    idleCallbacks.shift()?.()
    assert.equal(ran.length, 2)

    // Fast fence (2 ms <= 6 ms) ramps guarded batch size up: 2 -> 3.
    nowMs += 2
    gpu.flushNextFence()
    await new Promise(resolve => setTimeout(resolve, 0))
    assert.equal(scheduler.currentGuardedBatchUnits, 3)

    // Second guarded drain submits 3 units.
    idleCallbacks.shift()?.()
    assert.equal(ran.length, 5)

    // Slow fence (> 1.5 * guardedSliceBudgetMs = 9 ms) halves guarded batch size: 3 -> 1.
    nowMs += 12
    gpu.flushNextFence()
    await new Promise(resolve => setTimeout(resolve, 0))
    assert.equal(scheduler.currentGuardedBatchUnits, 1)

    // Releasing only one of two nested guards (including duplicate call) keeps guarded mode active.
    release1()
    release1()
    assert.equal(isGpuFrameGuarded(), true)
    idleCallbacks.shift()?.()
    assert.equal(ran.length, 6)
    nowMs += 2
    gpu.flushNextFence()
    await new Promise(resolve => setTimeout(resolve, 0))

    // Releasing the final guard kicks the remaining 9 units in one full idle burst via microtask.
    release2()
    assert.equal(isGpuFrameGuarded(), false)
    assert.equal(scheduler.sliceBudgetMs(35), 35)
    await Promise.resolve()
    assert.equal(ran.length, 15)
    gpu.flushNextFence()
    await job
  } finally {
    release1()
    release2()
    scheduler.dispose()
  }
})

test('computeBc7StripPlan partitions 8K and odd mip chains contiguously with bounded staging memory', () => {
  const plan8k = computeBc7StripPlan(8192, 4096, 14)
  assert.equal(plan8k.units.length, 11, '8K×4K should split into 8 mip0 + 2 mip1 + 1 coalesced tail unit')
  assert.equal(plan8k.maxUnitBytes, BC7_TARGET_STRIP_BLOCKS * 16)
  assert.ok(
    plan8k.maxUnitBytes * 10 < plan8k.layout.totalBytes,
    'staging buffer must be >10x smaller than full mip chain',
  )

  for (const [width, height, mips] of [
    [8192, 4096, 14],
    [4096, 2048, 13],
    [1000, 777, 10],
    [5, 3, 3],
  ] as const) {
    const plan = computeBc7StripPlan(width, height, mips)
    const stripsByMip = new Map<number, (typeof plan.units)[number]['strips']>()
    let expectedParamIndex = 0
    for (const unit of plan.units) {
      let localOffset = 0
      for (const strip of unit.strips) {
        assert.equal(strip.paramIndex, expectedParamIndex++)
        assert.equal(strip.localOffsetBlocks, localOffset)
        assert.equal(strip.localOffsetBytes, localOffset * 16)
        assert.equal(strip.startBlockY % 8, 0)
        localOffset += strip.blocks
        const list = stripsByMip.get(strip.mip.mip) ?? []
        list.push(strip)
        stripsByMip.set(strip.mip.mip, list)
      }
      assert.equal(localOffset, unit.totalBlocks)
      assert.ok(unit.totalBytes <= plan.maxUnitBytes)
    }
    assert.equal(expectedParamIndex, plan.totalStrips)
    for (const mip of plan.layout.mips) {
      const list = stripsByMip.get(mip.mip) ?? []
      assert.ok(list.length >= 1, `mip ${mip.mip} must have at least one strip`)
      let cursor = 0
      for (const strip of list) {
        assert.equal(strip.startBlockY, cursor, `mip ${mip.mip} strips must be contiguous`)
        assert.ok(strip.stripBlocksY > 0)
        cursor += strip.stripBlocksY
      }
      assert.equal(cursor, mip.blocksY, `mip ${mip.mip} strips must cover full blocksY`)
    }
  }
})

test('post-frame batches hold steady near budget and back off before missing vsync', async () => {
  const { device, flushNextFence } = fakeDevice()
  let nowMs = 100
  const scheduler = new GpuWorkScheduler(device, {
    now: () => nowMs,
    scheduleIdle: () => () => {},
    initialUnits: 3,
    maxActiveUnits: 4,
    maxIdleUnits: 6,
  })
  let pending = 12
  scheduler.register({
    hasWork: () => pending > 0,
    runUnit: () => {
      pending--
      return true
    },
  })

  // Slow fence (> 13.5 ms) backs off proactively even without a frame overrun.
  scheduler.notifyFrameSubmitted(nowMs)
  await Promise.resolve()
  nowMs += 14.5
  flushNextFence()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(scheduler.currentBatchUnits, 2)

  // Mid-range fence (10–13.5 ms) holds steady without ramping into the vsync deadline.
  nowMs += 3
  scheduler.notifyFrameSubmitted(nowMs)
  await Promise.resolve()
  nowMs += 11.5
  flushNextFence()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(scheduler.currentBatchUnits, 2)

  // Fast fence (<= 10 ms) ramps back up.
  nowMs += 6
  scheduler.notifyFrameSubmitted(nowMs)
  await Promise.resolve()
  nowMs += 7
  flushNextFence()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(scheduler.currentBatchUnits, 3)
  scheduler.dispose()
})
