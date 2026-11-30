import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import test, { type TestContext } from 'node:test'
import { decodeEcv3Albedo, isEcv3OpaqueAv1, type Ecv3Template } from '../src/shader-test/ecv3.ts'
import { Av1OpaqueAlbedoDecoder } from '../src/shader-test/ecv3Decoders.ts'
import type { Ecv3BodyState, Ecv3TileSlot } from '../src/shader-test/ecv3TileTypes.ts'
import { GpuWorkScheduler } from '../src/shader-test/gpuWorkScheduler.ts'
import { paintTilePageTable } from '../src/shader-test/virtual-tiles.ts'

const rawShaders = registerHooks({
  load(url, context, nextLoad) {
    if (!url.endsWith('.wgsl?raw')) return nextLoad(url, context)
    const text = readFileSync(new URL(url), 'utf8')
    return { format: 'module', shortCircuit: true, source: `export default ${JSON.stringify(text)}` }
  },
})
const { Ecv3TileGpuPool } = await import('../src/shader-test/ecv3TileGpuPool.ts')
rawShaders.deregister()

type Destination = { texture: MockTexture; origin?: number[]; mipLevel?: number }
type MockTexture = {
  label?: string
  width: number
  height: number
  pixels: Uint8Array
  createView: (desc?: GPUTextureViewDescriptor) => { texture: MockTexture; desc?: GPUTextureViewDescriptor }
  destroy: () => void
}
type PageWrite = { extent: readonly number[]; origin: readonly number[]; stride: number; bytes: number }

function stubGlobal(t: TestContext, name: string, value: unknown) {
  const old = Object.getOwnPropertyDescriptor(globalThis, name)
  Object.defineProperty(globalThis, name, { value, configurable: true })
  t.after(() => {
    if (old) Object.defineProperty(globalThis, name, old)
    else Reflect.deleteProperty(globalThis, name)
  })
}

function fakeGpu(t: TestContext, bc7 = false) {
  stubGlobal(t, 'GPUBufferUsage', { UNIFORM: 1, COPY_DST: 2, STORAGE: 4, COPY_SRC: 8 })
  stubGlobal(t, 'GPUTextureUsage', {
    TEXTURE_BINDING: 1,
    COPY_DST: 2,
    STORAGE_BINDING: 4,
    COPY_SRC: 8,
    RENDER_ATTACHMENT: 16,
  })
  const pageWrites: PageWrite[] = []
  const events: string[] = []
  const createComputePipeline = () => ({ getBindGroupLayout: () => ({}) })
  function writeTexture(
    { texture, origin = [0, 0, 0] }: Destination,
    data: Uint8Array,
    { bytesPerRow, offset = 0 }: GPUTexelCopyBufferLayout,
    extent: number[],
  ) {
    if (!texture.pixels.length) {
      events.push(`height input:${origin[2]}`)
      return
    }
    const [x, y] = origin
    const [width, height] = extent
    const stride = bytesPerRow ?? width * 4
    pageWrites.push({ extent, origin, stride, bytes: data.byteLength })
    for (let row = 0; row < height; row++) {
      const start = offset + row * stride
      const dest = ((y + row) * texture.width + x) * 4
      texture.pixels.set(data.subarray(start, start + width * 4), dest)
    }
  }
  const queue = {
    writeTexture,
    writeBuffer(_buffer: unknown, offset: number) {
      events.push(`uniform:${offset}`)
    },
    copyExternalImageToTexture({ source }: { source: { rejectCopy?: boolean } }, { origin }: Destination) {
      events.push(`albedo input:${origin?.[2]}`)
      if (source.rejectCopy) throw new Error('adapter rejected external image')
    },
    submit(commands: unknown[]) {
      events.push(`submit:${commands.length}`)
    },
    onSubmittedWorkDone: () => Promise.resolve(),
  }
  const device = {
    queue,
    limits: { minUniformBufferOffsetAlignment: 256 },
    features: new Set(bc7 ? ['texture-compression-bc'] : []),
    createBuffer: ({ size }: GPUBufferDescriptor) => ({
      destroy() {},
      unmap() {},
      getMappedRange: () => new ArrayBuffer(size),
    }),
    createShaderModule: () => ({}),
    createTexture({ label, size, format }: GPUTextureDescriptor) {
      const [width, height] = size as number[]
      const pixels = new Uint8Array(format === 'rgba8uint' ? width * height * 4 : 0)
      const texture: MockTexture = {
        label,
        width,
        height,
        pixels,
        createView: desc => ({ texture, desc }),
        destroy() {},
      }
      return texture
    },
    createComputePipeline,
    createComputePipelineAsync: async () => createComputePipeline(),
    createBindGroup: (desc: GPUBindGroupDescriptor) => desc,
    createCommandEncoder() {
      events.push('encoder')
      return {
        finish() {
          events.push('finish')
          return {}
        },
        copyTextureToTexture: () => events.push('texture copy'),
        copyBufferToTexture: () => events.push('BC7 block copy'),
        beginComputePass({ label }: { label: string }) {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              events.push(label)
            },
            end() {},
          }
        },
      }
    },
  } as unknown as GPUDevice
  return { device, events, pageWrites }
}

function makePool(device: GPUDevice, storage: 'separate' | 'combined' = 'separate') {
  const slots = [
    new Array<Ecv3TileSlot<'a' | 'b'> | null>(64).fill(null),
    new Array<Ecv3TileSlot<'a' | 'b'> | null>(64).fill(null),
  ] as const
  const pool = new Ecv3TileGpuPool(
    device,
    {
      bodies: ['a', 'b'],
      baseCols: 4,
      baseRows: 2,
      levelCount: 6,
      packCount: 1,
      slotCapacity: 64,
      fadeStride: 64,
      labelPrefix: 'Test',
      storage,
    },
    slots[0],
    slots[1],
    state => state.viewMaxLevel,
  )
  const bodies = {
    a: { ...pool.createPageTable('a'), viewMaxLevel: 5 } as Ecv3BodyState,
    b: { ...pool.createPageTable('b'), viewMaxLevel: 5 } as Ecv3BodyState,
  }
  return { pool, slots, bodies }
}

test('ECV3 page uploads match full paints for small edits, fallback changes, cross-body eviction and view caps', t => {
  const { device, pageWrites } = fakeGpu(t)
  const { pool, slots, bodies } = makePool(device)
  pool.ensureAllocated(bodies, 4, () => undefined)
  const replace = (kind: 0 | 1, index: number, body?: 'a' | 'b', level = 0, tx = 0, ty = 0) => {
    const old = slots[kind][index]
    if (old) bodies[old.body].pageDirty[kind].add(old)
    const next = body ? { body, kind, level, tx, ty, key: index, lastUsed: 0, readyAt: 0 } : null
    slots[kind][index] = next
    if (next) bodies[next.body].pageDirty[kind].add(next)
  }
  const flush = () => {
    pageWrites.length = 0
    pool.flushPageTables(bodies)
    for (const body of ['a', 'b'] as const) {
      const state = bodies[body]
      const pixels = (state.pageTexture as unknown as MockTexture).pixels
      const expected = new Uint8Array(pixels.length)
      const half = expected.length / 2
      for (const kind of [0, 1] as const) {
        paintTilePageTable(
          expected.subarray(kind * half, (kind + 1) * half),
          pool.pageW,
          6,
          slots[kind],
          slot => slot.body === body && slot.level <= state.viewMaxLevel,
        )
      }
      assert.deepEqual(state.pageData, expected)
      assert.deepEqual(pixels, expected)
    }
  }

  replace(0, 0, 'a')
  flush()
  assert.deepEqual(pageWrites, [{ extent: [32, 32], origin: [0, 0, 0], stride: 256, bytes: 31 * 256 + 128 }])
  replace(0, 1, 'a', 4, 4, 3)
  replace(1, 0, 'a', 5, 7, 9)
  flush()
  assert.deepEqual(pageWrites, [
    { extent: [2, 2], origin: [8, 6, 0], stride: 256, bytes: 256 + 8 },
    { extent: [1, 1], origin: [7, 9 + pool.pageH, 0], stride: 256, bytes: 4 },
  ])
  replace(0, 2, 'a', 5, 8, 7)
  flush()
  assert.deepEqual(pageWrites, [{ extent: [1, 1], origin: [8, 7, 0], stride: 256, bytes: 4 }])
  const cell = (7 * pool.pageW + 8) * 4
  assert.deepEqual(Array.from(bodies.a.pageAlbedoView.subarray(cell, cell + 4)), [2, 5, 1, 4])
  replace(0, 1, 'b', 5, 100, 20)
  flush()
  assert.deepEqual(Array.from(bodies.a.pageAlbedoView.subarray(cell, cell + 4)), [2, 5, 0, 0])
  bodies.a.viewMaxLevel = 0
  flush()
  assert.deepEqual(Array.from(bodies.a.pageAlbedoView.subarray(cell, cell + 4)), [0, 0, 255, 255])
  bodies.a.viewMaxLevel = 5
  replace(0, 2)
  flush()
  for (let i = 0; i < 40; i++) replace(0, i + 3, 'b', 5, i, 45)
  bodies.b.viewMaxLevel = 4
  flush()
  assert.deepEqual(pageWrites, [
    { extent: [pool.pageW, pool.pageH], origin: [0, 0, 0], stride: pool.pageW * 4, bytes: pool.pageW * pool.pageH * 4 },
  ])
  bodies.b.viewMaxLevel = 5
  flush()
  assert.deepEqual(pageWrites, [
    { extent: [pool.pageW, pool.pageH], origin: [0, 0, 0], stride: pool.pageW * 4, bytes: pool.pageW * pool.pageH * 4 },
  ])
  flush()
  assert.equal(pageWrites.length, 0)
  pool.destroy(bodies)
})

function opaqueTemplate(id = 1, range = 0x80, aux = false): Ecv3Template {
  const bytes = new Uint8Array(aux ? 71 : 63)
  const view = new DataView(bytes.buffer)
  const box = (at: number, size: number, type: number) => {
    view.setUint32(at, size)
    view.setUint32(at + 4, type)
  }
  box(0, bytes.length - 8, 0x6d657461) // meta
  box(12, bytes.length - 20, 0x69707270) // iprp
  box(20, bytes.length - 28, 0x6970636f) // ipco
  box(28, 19, 0x636f6c72) // colr/nclx, BT.709, sRGB, BT.601, full-range
  bytes.set([0x6e, 0x63, 0x6c, 0x78, 0, 1, 0, 13, 0, 6, range], 36)
  if (aux) box(47, 8, 0x61757843)
  const mdatOff = bytes.length - 8
  box(mdatOff, 8, 0x6d646174)
  return { id, bytes, ilocOff: mdatOff - 4, mdatOff }
}

test('only stripped opaque ECV3 styles with the expected CICP metadata use VideoDecoder', () => {
  assert.equal(isEcv3OpaqueAv1(opaqueTemplate(0)), true)
  assert.equal(isEcv3OpaqueAv1(opaqueTemplate(1)), true)
  assert.equal(isEcv3OpaqueAv1(opaqueTemplate(2)), false)
  assert.equal(isEcv3OpaqueAv1(opaqueTemplate(3)), false)
  assert.equal(isEcv3OpaqueAv1(opaqueTemplate(1, 0)), false)
  assert.equal(isEcv3OpaqueAv1(opaqueTemplate(1, 0x80, true)), false)
  assert.equal(isEcv3OpaqueAv1({ id: 0, bytes: new Uint8Array(), ilocOff: 0, mdatOff: 0 }), false)
  assert.equal(isEcv3OpaqueAv1({ ...opaqueTemplate(), mdatOff: 1000 }), false)
})

test('opaque albedo batches by priority, closes stale frames and falls back to the original AVIF', async t => {
  const queued: EncodedVideoChunkInit[] = []
  const order: number[] = []
  const closed: number[] = []
  const bitmapInputs: number[] = []
  let config: VideoDecoderConfig | undefined
  let flushes = 0
  let staleAfterAdmission = false
  class MockDecoder {
    state = 'configured'
    output: (frame: object) => void
    constructor({ output }: { output: (frame: object) => void }) {
      this.output = output
    }
    configure(value: VideoDecoderConfig) {
      config = value
    }
    decode({ init }: { init: EncodedVideoChunkInit & { data: Uint8Array } }) {
      if (init.data[0] === 55) throw new Error('unsupported AV1 stream')
      order.push(init.data[0])
      queued.push(init)
    }
    async flush() {
      flushes++
      staleAfterAdmission = true
      for (const { timestamp, data } of queued.splice(0).reverse()) {
        const marker = (data as Uint8Array)[0]
        this.output({ timestamp, marker, displayWidth: 512, displayHeight: 512, close: () => closed.push(marker) })
      }
    }
    close() {
      this.state = 'closed'
    }
  }
  stubGlobal(t, 'VideoDecoder', MockDecoder)
  stubGlobal(
    t,
    'EncodedVideoChunk',
    class {
      readonly init: EncodedVideoChunkInit
      constructor(init: EncodedVideoChunkInit) {
        this.init = init
      }
    },
  )
  stubGlobal(t, 'createImageBitmap', async (blob: Blob, options: ImageBitmapOptions) => {
    assert.deepEqual(options, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
    bitmapInputs.push(new Uint8Array(await blob.arrayBuffer()).at(-1) ?? -1)
    return { close() {} }
  })
  const signal = new AbortController().signal
  const decoder = new Av1OpaqueAlbedoDecoder()
  const decode = (value: number, priority: number, isStale = () => false, tpl = opaqueTemplate()) =>
    decodeEcv3Albedo(tpl, new Uint8Array([value]), decoder, { signal, priority, isStale })
  const [low, stale, high] = await Promise.all([decode(10, 10), decode(4, 5, () => staleAfterAdmission), decode(1, 1)])
  assert.deepEqual(order, [1, 4, 10])
  assert.equal(flushes, 1)
  assert.equal(stale, null)
  assert.deepEqual(closed, [4])
  assert.equal(config?.codec, 'av01.0.04M.08')
  assert.equal(config?.hardwareAcceleration, 'prefer-software')
  assert.deepEqual(config?.colorSpace, {
    primaries: 'bt709',
    transfer: 'iec61966-2-1',
    matrix: 'smpte170m',
    fullRange: true,
  })
  for (const [result, marker] of [
    [low, 10],
    [high, 1],
  ] as const) {
    assert.ok(result && 'frame' in result)
    assert.equal((result.frame as VideoFrame & { marker: number }).marker, marker)
    result.frame.close()
  }
  const rgbFallback = await decode(55, 0)
  const alpha = await decode(77, 0, () => false, { id: 2, bytes: new Uint8Array(), ilocOff: 0, mdatOff: 0 })
  assert.ok(rgbFallback && 'bitmap' in rgbFallback)
  assert.ok(alpha && 'bitmap' in alpha)
  assert.deepEqual(bitmapInputs, [55, 77])
  assert.deepEqual(order, [1, 4, 10])
  assert.deepEqual(closed, [4, 10, 1])
  decoder.destroy()
})

test('Earth and planetary ECV3 work shares one scheduler submission and uses distinct upload staging', async t => {
  const { device, events } = fakeGpu(t, true)
  const scheduler = new GpuWorkScheduler(device, { initialUnits: 12, maxIdleUnits: 16 })
  const earth = makePool(device)
  const planets = makePool(device, 'combined')
  for (const { pool, bodies } of [earth, planets])
    pool.ensureAllocated(bodies, scheduler.batchCapacity, () => undefined)
  events.length = 0
  const image = { close: () => events.push('closed bitmap') } as ImageBitmap
  const frame = { close: () => events.push('closed frame') } as VideoFrame
  for (const { pool } of [earth, planets]) {
    let left = 6
    scheduler.register({
      hasWork: () => left > 0,
      runUnit(batch) {
        const slot = --left
        if (slot % 2 === 0) {
          pool.uploadAlbedoSlot(batch, slot, pool === earth.pool ? image : frame, pool === planets.pool)
        } else {
          pool.uploadNormalSlot(
            batch,
            slot,
            { yPlane: new Uint8Array(4), bytesPerRow: 1024, maxVal: 1023 },
            { spanM: slot, radiusMeters: 100, relief: 1, cols: 2, rows: 1, ty: 0 },
          )
        }
        return true
      },
      onBatchComplete: () => events.push('page table'),
    })
  }
  scheduler.notifyFrameSubmitted()
  await Promise.resolve()
  assert.equal(events.filter(event => event === 'encoder').length, 1)
  assert.equal(events.filter(event => event.startsWith('submit:')).length, 1)
  assert.deepEqual(events.slice(-4), ['finish', 'submit:1', 'page table', 'page table'])
  assert.deepEqual(
    events.filter(event => event.startsWith('height input:')),
    [0, 1, 4, 5, 8, 9].map(i => `height input:${i}`),
  )
  assert.deepEqual(
    events.filter(event => event.startsWith('uniform:')),
    [0, 1, 4, 5, 8, 9].map(i => `uniform:${i * 256}`),
  )
  assert.deepEqual(
    events.filter(event => event.startsWith('albedo input:')),
    [3, 4, 7, 8, 11, 12].map(i => `albedo input:${i}`),
  )
  assert.equal(events.filter(event => event === 'closed bitmap').length, 3)
  assert.equal(events.filter(event => event === 'closed frame').length, 3)
  for (const [index, event] of events.entries()) {
    if (event.startsWith('albedo input:')) assert.match(events[index + 1], /^closed (bitmap|frame)$/)
  }
  assert.equal(events.filter(event => event === 'ECV3 tile mipmaps').length, 12)
  assert.equal(events.filter(event => event === 'ECV3 height-to-normal').length, 6)
  assert.equal(events.filter(event => event === 'BC7 block copy').length, 12 * 5)
  assert.equal(events.filter(event => event === 'texture copy').length, 0)
  scheduler.dispose()
  for (const { pool, bodies } of [earth, planets]) pool.destroy(bodies)
})

test('a rejected external image closes the frame before any GPU commands are recorded', t => {
  const { device, events } = fakeGpu(t)
  const { pool, bodies } = makePool(device)
  pool.ensureAllocated(bodies, 2, () => undefined)
  events.length = 0
  const frame = { rejectCopy: true, close: () => events.push('closed frame') } as unknown as VideoFrame
  const batch = { unitIndex: 0, getEncoder: () => assert.fail('failed copy must not start encoding') }
  assert.equal(pool.uploadAlbedoSlot(batch, 0, frame, false), false)
  assert.deepEqual(events, ['albedo input:0', 'closed frame'])
  pool.destroy(bodies)
})
