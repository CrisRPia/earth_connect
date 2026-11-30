import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { zstdCompressSync } from 'node:zlib'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'
import { prepareScoreShader } from '../../src/earth-score/custom-shader.ts'
import { EPB1_MAGIC } from '../../src/earth-score/epb2-gpu.ts'
import { loadEarthScore, SCORE_MAX, SCORE_MISSING } from '../../src/earth-score/index.ts'
import { PIXELS_PER_SITE } from '../../src/earth-score/layout.ts'
import { BLOCK_SIZE, parseManifest, TILE_SIZE } from '../../src/earth-score/manifest.ts'

const rawWgsl = registerHooks({
  load(url, context, nextLoad) {
    if (!url.endsWith('.wgsl?raw')) return nextLoad(url, context)
    const code = readFileSync(new URL(url), 'utf8')
    return { format: 'module', source: `export default ${JSON.stringify(code)}`, shortCircuit: true }
  },
})
const { destroyScoreTextures, prepareFusedComputedScores } = await import('../../src/shader-test/computed-scores.ts')
rawWgsl.deregister()

function scoreFixture() {
  const world = parseManifest(
    JSON.parse(readFileSync(new URL('../../compute-data/world/manifest.json', import.meta.url), 'utf8')),
  )
  const bare = world.columns.indexOf('bare_fraction')
  const frames: Record<string, number[]> = {}
  const chunks = [3, 1].map((tiles, index) => {
    const rows = tiles * PIXELS_PER_SITE
    const blocks = Math.ceil(rows / BLOCK_SIZE)
    const words = new Uint32Array(4 + 2 * blocks * world.columns.length)
    words.set([EPB1_MAGIC, BLOCK_SIZE, rows, world.columns.length])
    for (let block = 0; block < blocks; block++) words[5 + 2 * (bare * blocks + block)] = 1 + (block % 128)
    const frame = zstdCompressSync(Buffer.from(words.buffer))
    const file = `tile-${index}.zst`
    frames[file] = Array.from(frame)
    return { file, rows, packedBytes: words.byteLength, compressedBytes: frame.byteLength }
  })
  const manifest = { ...world, sites: world.sites.slice(0, 4), rows: 4 * PIXELS_PER_SITE, chunks }
  return { manifest, frames }
}

const fixture = scoreFixture()
const bankConfig = { bankSize: 2, bankCount: 2 }
const source = /* wgsl */ `
const earth_score_internal_0_collision = 0u;
var<private> call_count: u32;
fn score(cell: EarthCell) -> f32 {
  call_count++;
  if (call_count != 1u) { return NO_SCORE; }
  let x = cell.grid_x % ${TILE_SIZE}u;
  let y = cell.grid_y % ${TILE_SIZE}u;
  if (y == 0u && x < 8u) {
    var infinity = 0x7f800000u;
    var nan = 0x7fc00000u;
    let cases = array<f32, 8>(
      -1.0, -0.0, bitcast<f32>(infinity), bitcast<f32>(nan),
      2.5 / ${SCORE_MAX}.0, 3.5 / ${SCORE_MAX}.0, 0.5, 1.5,
    );
    return cases[x];
  }
  let pixel = y * ${TILE_SIZE}u + x;
  if (pixel == 65535u || pixel == 65536u) { return 1.0; }
  if (x > 266u || y > 266u) { return NO_SCORE; }
  return cell.bare_fraction;
}`

class FakeDecoderWorker {
  onmessage?: (message: { data: { ready?: boolean; packed?: ArrayBuffer } }) => void

  constructor() {
    queueMicrotask(() => this.onmessage?.({ data: { ready: true } }))
  }

  postMessage({ packedBytes }: { packedBytes: number }) {
    queueMicrotask(() => this.onmessage?.({ data: { packed: new ArrayBuffer(packedBytes) } }))
  }

  terminate() {}
}

type Dispatch = { kind: 'dispatch'; entry: string; x: number; y: number; z: number }
type Copy = { kind: 'copy'; mip: number; origin: number[]; size: number[]; bytesPerRow: number; offset: number }
type Operation = Dispatch | Copy

function fakeGpu() {
  const buffers: (GPUBufferDescriptor & { destroyCalls: number })[] = []
  const submissions: Operation[][] = []
  const modules: string[] = []
  const destroyedTextures: string[] = []
  let afterFence: (() => void | Promise<void>) | undefined
  const device = {
    lost: new Promise<GPUDeviceLostInfo>(() => undefined),
    limits: {
      maxBufferSize: 128 * 1024 ** 2,
      maxStorageBufferBindingSize: 128 * 1024 ** 2,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBuffersPerShaderStage: 8,
      minUniformBufferOffsetAlignment: 256,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    pushErrorScope() {},
    async popErrorScope() {
      return null
    },
    createBindGroupLayout: (value: unknown) => value,
    createBindGroup: (value: unknown) => value,
    createPipelineLayout: (value: unknown) => value,
    createShaderModule({ code }: GPUShaderModuleDescriptor) {
      modules.push(code)
      return { getCompilationInfo: async () => ({ messages: [] }) }
    },
    async createComputePipelineAsync({ compute }: GPUComputePipelineDescriptor) {
      return { entry: compute.entryPoint, getBindGroupLayout: () => ({}) }
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const record = { ...descriptor, destroyCalls: 0 }
      const data = new ArrayBuffer(descriptor.size)
      buffers.push(record)
      return {
        size: descriptor.size,
        mapState: descriptor.mappedAtCreation ? 'mapped' : 'unmapped',
        getMappedRange: () => data,
        async mapAsync() {
          this.mapState = 'mapped'
        },
        unmap() {
          this.mapState = 'unmapped'
        },
        destroy() {
          record.destroyCalls++
        },
      }
    },
    createTexture({ label = '', size }: GPUTextureDescriptor) {
      return {
        label,
        depthOrArrayLayers: Array.from(size as number[])[2] ?? 1,
        createView: () => ({}),
        destroy() {
          destroyedTextures.push(label)
        },
      }
    },
    createCommandEncoder() {
      const commands: Operation[] = []
      return {
        beginComputePass() {
          let entry = ''
          return {
            setPipeline(pipeline: { entry: string }) {
              entry = pipeline.entry
            },
            setBindGroup() {},
            dispatchWorkgroups(x: number, y = 1, z = 1) {
              commands.push({ kind: 'dispatch', entry, x, y, z })
            },
            end() {},
          }
        },
        clearBuffer() {},
        copyBufferToBuffer() {},
        copyBufferToTexture(
          { bytesPerRow, offset = 0 }: { bytesPerRow: number; offset?: number },
          { mipLevel, origin }: { mipLevel: number; origin: number[] },
          size: number[],
        ) {
          commands.push({ kind: 'copy', mip: mipLevel, origin, size, bytesPerRow, offset })
        },
        finish: () => commands,
      }
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit: (commands: Operation[][]) => submissions.push(...commands),
      async onSubmittedWorkDone() {
        await afterFence?.()
      },
    },
  } as unknown as GPUDevice
  return {
    device,
    buffers,
    submissions,
    modules,
    destroyedTextures,
    setFenceHook(hook: () => void | Promise<void>) {
      afterFence = hook
    },
  }
}

function installGpuGlobals() {
  const values = {
    Worker: FakeDecoderWorker,
    GPUShaderStage: { COMPUTE: 4 },
    GPUBufferUsage: { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, MAP_READ: 1 },
    GPUTextureUsage: { TEXTURE_BINDING: 4, COPY_SRC: 1, COPY_DST: 2 },
    GPUMapMode: { READ: 1 },
  }
  const originals = Object.keys(values).map(name => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const)
  for (const [name, value] of Object.entries(values)) {
    Object.defineProperty(globalThis, name, { configurable: true, value })
  }
  return () => {
    for (const [name, descriptor] of originals) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor)
      else Reflect.deleteProperty(globalThis, name)
    }
  }
}

function loadFixture(device: GPUDevice) {
  return loadEarthScore(device, {
    manifestUrl: 'https://earth-score.test/manifest.json',
    readAsset: async url => {
      const file = String(url).split('/').at(-1) ?? ''
      return file === 'manifest.json'
        ? Response.json(fixture.manifest)
        : new Response(new Uint8Array(fixture.frames[file]))
    },
  })
}

function standaloneOutputs(gpu: ReturnType<typeof fakeGpu>) {
  return gpu.buffers.filter(({ label }) => label?.startsWith('Earth Score output '))
}

test('fused WGSL shares the quantizer and packs scores and statistics in the tile dispatch', async t => {
  t.after(installGpuGlobals())
  const gpu = fakeGpu()
  const earth = await loadFixture(gpu.device)
  t.after(() => earth.destroy())
  const map = await prepareFusedComputedScores(gpu.device, earth, source, bankConfig)
  t.after(() => destroyScoreTextures(map.textures))
  const fused = gpu.modules.find(code => code.startsWith(source))
  assert.ok(fused)
  const standalone = prepareScoreShader(source, parseManifest(fixture.manifest))
  const evaluate = (code: string) => code.match(/fn earth_score_internal_1_evaluate\([\s\S]+?\n}/)?.[0]
  assert.ok(evaluate(fused))
  assert.equal(evaluate(fused), evaluate(standalone.code))
  assert.match(fused, /const earth_score_internal_1_SIZE: u32 = 278u/)
  assert.match(fused, /@group\(1\) @binding\(1\) var<storage, read_write> earth_score_internal_1_packed/)
  assert.match(fused, /lo = earth_score_internal_1_evaluate\(rows, row, firstSite\)/)
  assert.match(fused, /hi = earth_score_internal_1_pair_codes\[local \| 1u\]/)
  assert.match(fused, /earth_score_internal_1_storePair\(id,[^\n]+, lo, hi\)/)
  assert.match(fused, /lo \| \(hi << 16u\)/)
  assert.match(fused, /earth_score_internal_1_statistics\(shard, local, local, inBounds, lo, hi\)/)
  assert.match(fused, /atomicMax\(&earth_score_internal_1_peaks\[site \* 2u \+ \(pixel >> 16u\)\]/)
  assert.equal(fused.match(/workgroupBarrier\(\)/g)?.length, 3)
  assert.doesNotMatch(fused, /_scores:|arrayLength\(|\bfn base\(/)

  assert.equal(standaloneOutputs(gpu).length, 0)
  const baseSubmissions = gpu.submissions.filter(commands => commands.some(op => op.kind === 'copy' && op.mip === 0))
  assert.deepEqual(baseSubmissions[0], [
    { kind: 'dispatch', entry: standalone.entryPoint, x: 302, y: 1, z: 1 },
    { kind: 'copy', mip: 0, origin: [0, 0, 0], size: [278, 278, 1], bytesPerRow: 768, offset: 0 },
  ])
  const baseCopies = baseSubmissions.flat().filter(op => op.kind === 'copy')
  assert.equal(
    baseCopies.reduce((total, op) => total + op.size[2], 0),
    4,
  )
  assert.ok(baseCopies.every(op => op.origin[2] + op.size[2] <= bankConfig.bankSize))
  const final = gpu.submissions.at(-1) ?? []
  assert.ok(final.some(op => op.kind === 'copy' && op.mip === 1 && op.size[0] === 139))
  assert.ok(final.some(op => op.kind === 'copy' && op.mip === 8 && op.size[0] === 1))
  assert.ok(final.some(op => op.kind === 'dispatch' && op.entry === 'summarize'))
})

test('standalone dispatch and chunk access still allocate stable u32 buffers lazily', async t => {
  t.after(installGpuGlobals())
  const gpu = fakeGpu()
  const earth = await loadFixture(gpu.device)
  t.after(() => earth.destroy())
  assert.equal(standaloneOutputs(gpu).length, 0)
  await assert.rejects(earth.dispatchShader(source, AbortSignal.abort()), { name: 'AbortError' })
  assert.equal(standaloneOutputs(gpu).length, 0)
  await earth.dispatchShader(source)
  const chunks = earth.chunks
  assert.equal(earth.chunks, chunks)
  assert.ok(Object.isFrozen(chunks))
  assert.ok(chunks.every(Object.isFrozen))
  assert.deepEqual(
    chunks.map(c => c.scores.size),
    fixture.manifest.chunks.map(c => c.rows * 4),
  )
  assert.deepEqual(
    chunks.map(c => c.packedInput.size),
    fixture.manifest.chunks.map(c => c.packedBytes),
  )
  await earth.dispatchShader('fn score(cell: EarthCell) -> f32 { return 0.0; }')
  assert.equal(standaloneOutputs(gpu).length, chunks.length)
  earth.destroy()
  assert.ok(standaloneOutputs(gpu).every(buffer => buffer.destroyCalls === 1))

  const reader = fakeGpu()
  const readOnly = await loadFixture(reader.device)
  try {
    assert.equal(standaloneOutputs(reader).length, 0)
    assert.equal(readOnly.chunks.length, 2)
    assert.equal(standaloneOutputs(reader).length, 2)
  } finally {
    readOnly.destroy()
  }
})

test('cancelling the fenced probe drops the unpublished map and avoids standalone outputs', async t => {
  t.after(installGpuGlobals())
  const gpu = fakeGpu()
  const earth = await loadFixture(gpu.device)
  t.after(() => earth.destroy())
  const controller = new AbortController()
  gpu.setFenceHook(() => controller.abort())
  await assert.rejects(
    prepareFusedComputedScores(gpu.device, earth, source, bankConfig, { signal: controller.signal }),
    { name: 'AbortError' },
  )
  assert.equal(gpu.submissions.length, 1)
  assert.equal(standaloneOutputs(gpu).length, 0)
  assert.deepEqual(gpu.destroyedTextures, ['Sinusoidal tile lookup', 'Native scores 0', 'Native scores 1'])
  assert.equal(gpu.buffers.find(buffer => buffer.label === 'Score tile copy rows')?.destroyCalls, 1)
})

test('a newer packed dispatch supersedes an earlier dispatch at its next fence', async t => {
  t.after(installGpuGlobals())
  const gpu = fakeGpu()
  const earth = await loadFixture(gpu.device)
  t.after(() => earth.destroy())
  const probe = Promise.withResolvers<void>()
  const finish = Promise.withResolvers<void>()
  let fences = 0
  gpu.setFenceHook(() => {
    if (fences++ !== 0) return
    probe.resolve()
    return finish.promise
  })
  const first = prepareFusedComputedScores(gpu.device, earth, source, bankConfig)
  const superseded = assert.rejects(first, { name: 'AbortError', message: 'The score shader was superseded.' })
  await probe.promise
  try {
    const latest = await prepareFusedComputedScores(
      gpu.device,
      earth,
      'fn score(cell: EarthCell) -> f32 { return 0.0; }',
      bankConfig,
    )
    t.after(() => destroyScoreTextures(latest.textures))
  } finally {
    finish.resolve()
  }
  await superseded
  const earlier = gpu.submissions
    .flat()
    .filter(op => op.kind === 'dispatch' && op.entry === 'earth_score_internal_1_dispatch')
  assert.equal(earlier.length, 1)
  assert.equal(standaloneOutputs(gpu).length, 0)
})

const browserPath = process.env.EARTH_SCORE_CHROMIUM
test('WebGPU fused scores match standalone bins, first maximum, and all mip pixels', {
  skip: !browserPath && 'Set EARTH_SCORE_CHROMIUM to run WebGPU parity',
  timeout: 60_000,
}, async t => {
  const server = await createServer({
    root: fileURLToPath(new URL('../../', import.meta.url)),
    configFile: false,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
  })
  t.after(() => server.close())
  await server.listen()
  const browser = await chromium.launch({
    executablePath: browserPath,
    headless: true,
    args: JSON.parse(
      process.env.EARTH_SCORE_CHROMIUM_ARGS ??
        JSON.stringify([
          '--enable-unsafe-webgpu',
          ...(process.platform === 'linux'
            ? [
                '--ignore-gpu-blocklist',
                '--use-gl=angle',
                '--use-angle=vulkan',
                '--enable-features=Vulkan',
                '--disable-vulkan-surface',
              ]
            : []),
        ]),
    ),
  })
  t.after(() => browser.close())
  const page = await browser.newPage()
  const root = server.resolvedUrls?.local[0]
  assert.ok(root)
  await page.route(`${root}fused-score-fixture`, route =>
    route.fulfill({ contentType: 'text/html', body: '<title>Fused score fixture</title>' }),
  )
  await page.goto(`${root}fused-score-fixture`)
  const result = await page.evaluate(
    async ({ fixture, source, bankConfig, tileSize }) => {
      const { loadEarthScore } = await import('/src/earth-score/index.ts')
      const { destroyScoreTextures, prepareComputedScores, prepareFusedComputedScores } = await import(
        '/src/shader-test/computed-scores.ts'
      )
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) throw new Error('WebGPU is unavailable')
      const device = await adapter.requestDevice()
      const earth = await loadEarthScore(device, {
        manifestUrl: new URL('/manifest.json', location.href),
        readAsset: async (url: string | URL) => {
          const file = new URL(url).pathname.slice(1)
          if (file === 'manifest.json') return Response.json(fixture.manifest)
          return new Response(new Uint8Array(fixture.frames[file]))
        },
      })

      async function readMip(texture: GPUTexture, mipLevel: number) {
        const width = tileSize >> mipLevel
        const layers = texture.depthOrArrayLayers
        const bytesPerRow = Math.ceil((width * 2) / 256) * 256
        const buffer = device.createBuffer({
          size: bytesPerRow * width * layers,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
        try {
          const encoder = device.createCommandEncoder()
          encoder.copyTextureToBuffer({ texture, mipLevel }, { buffer, bytesPerRow, rowsPerImage: width }, [
            width,
            width,
            layers,
          ])
          device.queue.submit([encoder.finish()])
          await buffer.mapAsync(GPUMapMode.READ)
          const data = new Uint16Array(buffer.getMappedRange())
          const codes = new Uint16Array(width ** 2 * layers)
          for (let row = 0; row < width * layers; row++) {
            const start = (row * bytesPerRow) / 2
            codes.set(data.subarray(start, start + width), row * width)
          }
          return codes
        } finally {
          buffer.destroy()
        }
      }

      try {
        const fused = await prepareFusedComputedScores(device, earth, source, bankConfig)
        await earth.dispatchShader(source)
        const standalone = await prepareComputedScores(device, earth, bankConfig.bankSize, bankConfig.bankCount)
        const { histogram, bestAddress } = fused
        const moonCall = 'moon_point(0.0, 0.0)'
        const tieSource = `fn score(cell: EarthCell) -> f32 {
        let pixel = (cell.grid_y % ${tileSize}u) * ${tileSize}u + cell.grid_x % ${tileSize}u;
        if (pixel == 65535u || pixel == 65536u) { return ${moonCall}.terrain.elevation_m / 10000.0; }
        return NO_SCORE;
      }`
        const ties = await prepareFusedComputedScores(device, earth, tieSource, bankConfig, {
          points: {
            calls: [{ body: 'moon', slot: 0, offset: tieSource.indexOf(moonCall), length: moonCall.length }],
            samples: [
              {
                body: 'moon',
                latitude: 0,
                longitude: 0,
                measurements: [
                  { variableId: 'moon.elevation', unit: 'm', status: 1, qualityFlags: [], decoded: 10000 },
                ],
              },
            ],
          },
        })
        const compare = (left: Uint16Array, right: Uint16Array) => left.findIndex((code, i) => code !== right[i])
        const mismatches: { bank: number; mip: number; pixel: number }[] = []
        for (const [bank, texture] of fused.textures.banks.entries()) {
          for (let mip = 0; mip < texture.mipLevelCount; mip++) {
            const [a, b] = await Promise.all([readMip(texture, mip), readMip(standalone.textures.banks[bank], mip)])
            const pixel = compare(a, b)
            if (pixel >= 0) mismatches.push({ bank, mip, pixel })
          }
        }
        const firstCodes = Array.from((await readMip(fused.textures.banks[0], 0)).slice(0, 8))
        const result = {
          histogramMatch: histogram.every((count: number, code: number) => count === standalone.histogram[code]),
          bytesMatch: fused.bytes === standalone.bytes,
          bestMatch: bestAddress === standalone.bestAddress,
          bestAddress,
          firstCodes,
          mismatches,
          tieBestAddress: ties.bestAddress,
          tieHistogram: ties.histogram.reduce((total: number, count: number) => total + count, 0),
          tieMaxBin: ties.histogram[65534],
        }
        for (const map of [fused, standalone, ties]) destroyScoreTextures(map.textures)
        return result
      } finally {
        earth.destroy()
        device.destroy()
      }
    },
    { fixture, source, bankConfig, tileSize: TILE_SIZE },
  )

  assert.deepEqual(result, {
    histogramMatch: true,
    bytesMatch: true,
    bestMatch: true,
    bestAddress: 7,
    firstCodes: [SCORE_MISSING, 0, SCORE_MISSING, SCORE_MISSING, 2, 4, 32767, SCORE_MAX],
    mismatches: [],
    tieBestAddress: 65535,
    tieHistogram: 8,
    tieMaxBin: 8,
  })
})
