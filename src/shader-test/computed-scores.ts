import { ignoreRejection } from '../bestEffort.ts'
import { raceAbort } from '../earth-score/abort.ts'
import { checkedGpu } from '../earth-score/gpu.ts'
import type { EarthScore, PackedEarthScore, PackedScoreProgram, PlanetaryShaderData } from '../earth-score/index.ts'
import { GRID_COLS, GRID_ROWS, parseSiteKey, type ScoreLayout } from '../earth-score/layout.ts'
import { WORKGROUP_SIZE } from '../earth-score/manifest.ts'
import {
  computedScoreLayout,
  maxBatchLayers,
  scoreMipCount,
  tileCells,
  type ScoreBatch as Batch,
} from './computed-score-layout.ts'
import { createAsyncDeviceCache, createDeviceCache, uploadBuffer } from './gpu.ts'
import { getGpuWorkScheduler } from './gpuWorkScheduler.ts'
import computedScoresWgsl from './shaders/computed-scores.wgsl?raw'
import { BATCH_PARAMS_LAYOUT } from './wgslLayouts.generated.ts'
import { MISSING, SIZE } from './world-grid.ts'

export { scoreMipCount }

const bins = MISSING
const histogramShards = 16
const histogramBytes = bins * Uint32Array.BYTES_PER_ELEMENT
const groupWidth = 16
const groupHeight = 8
const mipConstants = {
  publish_MISSING: MISSING,
  publish_GROUP_WIDTH: groupWidth,
  publish_GROUP_HEIGHT: groupHeight,
}
const statisticsConstants = { publish_MISSING: MISSING, publish_HISTOGRAM_SHARDS: histogramShards }
const baseConstants = { ...mipConstants, ...statisticsConstants, publish_SIZE: SIZE, publish_TILE_CELLS: tileCells }
const baseWorkgroups = [Math.ceil(SIZE / (groupWidth * 2)), Math.ceil(SIZE / groupHeight)] as const

// Reuse the packing and reduction code in the editable shader's module.
const publicationWgsl = [
  ...Object.entries(baseConstants).map(([name, value]) => `const ${name}: u32 = ${value}u;`),
  computedScoresWgsl
    .split('// Begin score publication')[1]
    .split('// End score publication')[0]
    .replaceAll('@group(0)', '@group(1)'),
].join('\n')

const packedBindings = createDeviceCache(device =>
  device.createBindGroupLayout({
    label: 'Packed score rows and statistics',
    entries: [
      ...[1, 2, 3].map(binding => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'storage' as const },
      })),
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ],
  }),
)

export type ScoreTextures = { lookup: GPUTexture; banks: GPUTexture[] }

export function createScoreTextures(
  device: GPUDevice,
  bankSize: number,
  bankCount: number,
  sites: number,
): ScoreTextures {
  return {
    lookup: device.createTexture({
      label: 'Sinusoidal tile lookup',
      size: [36, 18],
      format: 'r16uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }),
    banks: Array.from({ length: bankCount }, (_, bank) =>
      device.createTexture({
        label: `Native scores ${bank}`,
        size: [SIZE, SIZE, Math.max(1, Math.min(bankSize, sites - bank * bankSize))],
        mipLevelCount: scoreMipCount,
        format: 'r16uint',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
      }),
    ),
  }
}

export function scoreTexturesMatch(map: ScoreTextures, bankSize: number, bankCount: number, sites: number) {
  return (
    map.banks.length === bankCount &&
    map.banks.every(
      (texture, bank) => texture.depthOrArrayLayers === Math.max(1, Math.min(bankSize, sites - bank * bankSize)),
    )
  )
}

export function destroyScoreTextures(map: ScoreTextures) {
  map.lookup.destroy()
  for (const texture of map.banks) texture.destroy()
}

export function writeScoreLookup(device: GPUDevice, map: ScoreTextures, lookup: Uint16Array) {
  device.queue.writeTexture({ texture: map.lookup }, lookup, { bytesPerRow: 72 }, [36, 18])
}

type Scratch = {
  pack: GPUBuffer
  histogram: GPUBuffer
  peaks: GPUBuffer
  summary: GPUBuffer
}

function destroyScratch(scratch: Scratch) {
  scratch.pack.destroy()
  scratch.histogram.destroy()
  scratch.peaks.destroy()
  scratch.summary.destroy()
}

const getScratchPool = createDeviceCache(device => {
  const pool: Scratch[] = []
  void device.lost.then(() => {
    for (const item of pool.splice(0)) destroyScratch(item)
  })
  return pool
})

function acquireScratch(device: GPUDevice, packBytes: number, peakBytes: number): Scratch {
  const pool = getScratchPool(device)
  const index = pool.findIndex(item => item.pack.size >= packBytes && item.peaks.size >= peakBytes)
  if (index >= 0) return pool.splice(index, 1)[0]
  const buf = (label: string, size: number, extra: number) =>
    device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | extra })
  return {
    pack: buf('Score tile copy rows', packBytes, GPUBufferUsage.COPY_SRC),
    histogram: buf('Score histogram shards', histogramBytes * histogramShards, GPUBufferUsage.COPY_DST),
    peaks: buf('Tile peak addresses', peakBytes, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
    summary: buf('Score histogram', histogramBytes, GPUBufferUsage.COPY_SRC),
  }
}

const scoreModule = createDeviceCache(device =>
  device.createShaderModule({ label: 'Native score tiles and max LODs', code: computedScoresWgsl }),
)

function scorePipeline(device: GPUDevice, entryPoint: string, constants: Record<string, number>) {
  return checkedGpu(
    device,
    () =>
      device.createComputePipelineAsync({
        label: `Native scores: ${entryPoint}`,
        layout: 'auto',
        compute: { module: scoreModule(device), entryPoint, constants },
      }),
    `Preparing the GPU score pipeline ${entryPoint}`,
  )
}

const legacyBasePipeline = createAsyncDeviceCache(device => scorePipeline(device, 'base', baseConstants))
const scorePipelines = createAsyncDeviceCache(async device => {
  const [mip, summarize] = await Promise.all([
    scorePipeline(device, 'mip', mipConstants),
    scorePipeline(device, 'summarize', statisticsConstants),
  ])
  return { mip, summarize }
})

export function warmComputedScorePipelines(device: GPUDevice) {
  ignoreRejection(scorePipelines(device))
}

function rowBytes(width: number) {
  return Math.ceil((width * 2) / 256) * 256
}

type ComputedMap = {
  textures: ScoreTextures
  histogram: Uint32Array<ArrayBuffer>
  bestAddress: number | null
  bytes: number
}

async function readBuffer<T>(buffer: GPUBuffer, read: (data: ArrayBuffer) => T, signal?: AbortSignal) {
  const cancel = () => buffer.destroy()
  signal?.addEventListener('abort', cancel, { once: true })
  try {
    signal?.throwIfAborted()
    await buffer.mapAsync(GPUMapMode.READ)
    signal?.throwIfAborted()
    return read(buffer.getMappedRange())
  } catch (error) {
    signal?.throwIfAborted()
    throw error
  } finally {
    signal?.removeEventListener('abort', cancel)
    if (buffer.mapState === 'mapped') buffer.unmap()
  }
}

const lod0RowBytes = rowBytes(SIZE)
const lod0LayerBytes = lod0RowBytes * SIZE

type TileBatch = Omit<Batch, 'chunk'> & { chunkTiles?: number }
type PackedTileBatch = TileBatch & { chunkIndex: number; chunkTiles: number }
type ScoreBatchPlacement<T extends TileBatch> = { index: number; batch: T; packLayer: number }

function prepareScoreBatches<T extends TileBatch>(device: GPUDevice, batches: T[], lod0Capacity: number) {
  const alignment = device.limits.minUniformBufferOffsetAlignment
  const stride = Math.ceil(BATCH_PARAMS_LAYOUT.byteSize / alignment) * alignment
  const offsets = new Uint32Array((stride * batches.length) / Uint32Array.BYTES_PER_ELEMENT)
  const fields = BATCH_PARAMS_LAYOUT.offsets
  // Group base-level batches into super-batches that share non-overlapping
  // slices of `pack`, so multiple chunks run concurrently in one pass.
  const superBatches: ScoreBatchPlacement<T>[][] = []
  let group: ScoreBatchPlacement<T>[] = []
  let usedLayers = 0
  for (const [index, batch] of batches.entries()) {
    if (usedLayers > 0 && usedLayers + batch.layers > lod0Capacity) {
      superBatches.push(group)
      group = []
      usedLayers = 0
    }
    const offset = (index * stride) / Uint32Array.BYTES_PER_ELEMENT
    offsets[offset + fields.firstSite] = batch.firstSite
    offsets[offset + fields.firstChunkTile] = batch.chunkTile
    offsets[offset + fields.packLayerOffset] = usedLayers
    // Keep the uniform layout and use its spare word for the packed shader's tile counts.
    if (batch.chunkTiles !== undefined) offsets[offset + fields._pad] = batch.chunkTiles | (batch.layers << 16)
    group.push({ index, batch, packLayer: usedLayers })
    usedLayers += batch.layers
  }
  if (group.length) superBatches.push(group)
  const params = uploadBuffer(device, 'Score tile batch offsets', offsets, GPUBufferUsage.UNIFORM)
  return { stride, superBatches, params }
}

function copyScoreTiles(
  encoder: GPUCommandEncoder,
  pack: GPUBuffer,
  banks: readonly GPUTexture[],
  items: readonly ScoreBatchPlacement<TileBatch>[],
) {
  for (const { batch, packLayer } of items) {
    encoder.copyBufferToTexture(
      { buffer: pack, offset: packLayer * lod0LayerBytes, bytesPerRow: lod0RowBytes, rowsPerImage: SIZE },
      { texture: banks[batch.bank], mipLevel: 0, origin: [0, 0, batch.layer] },
      [SIZE, SIZE, batch.layers],
    )
  }
}

function scoreOutputEntries(
  { pack, histogram, peaks }: Scratch,
  params: GPUBuffer,
  offset: number,
): GPUBindGroupEntry[] {
  return [
    { binding: 1, resource: { buffer: pack } },
    { binding: 2, resource: { buffer: histogram } },
    { binding: 3, resource: { buffer: peaks } },
    { binding: 4, resource: { buffer: params, offset, size: BATCH_PARAMS_LAYOUT.byteSize } },
  ]
}

function encodeBaseScores(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  base: GPUComputePipeline,
  banks: readonly GPUTexture[],
  scratch: Scratch,
  { stride, superBatches, params }: ReturnType<typeof prepareScoreBatches<Batch>>,
) {
  const baseLayout = base.getBindGroupLayout(0)
  for (const items of superBatches) {
    const pass = encoder.beginComputePass()
    pass.setPipeline(base)
    for (const { index, batch } of items) {
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: baseLayout,
          entries: [
            { binding: 0, resource: { buffer: batch.chunk.scores } },
            ...scoreOutputEntries(scratch, params, index * stride),
          ],
        }),
      )
      pass.dispatchWorkgroups(...baseWorkgroups, batch.layers)
    }
    pass.end()
    copyScoreTiles(encoder, scratch.pack, banks, items)
  }
}

function encodeScoreMips(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  mip: GPUComputePipeline,
  banks: readonly GPUTexture[],
  { pack }: Scratch,
  { bankSize, sites }: { bankSize: number; sites: number },
) {
  const mipLayout = mip.getBindGroupLayout(0)
  // Build higher mip levels bank-wide instead of per chunk batch.
  for (let lod = 1; lod < scoreMipCount; lod++) {
    const width = SIZE >> lod
    const mipRowBytes = rowBytes(width)
    const mipLayerBytes = mipRowBytes * width
    const maxLayers = Math.max(1, Math.floor(pack.size / mipLayerBytes))
    const x = Math.ceil(width / (groupWidth * 2)),
      y = Math.ceil(width / groupHeight)
    for (let bank = 0; bank < banks.length; bank++) {
      const bankLayers = Math.min(bankSize, sites - bank * bankSize)
      if (bankLayers <= 0) continue
      const texture = banks[bank]
      for (let first = 0; first < bankLayers; first += maxLayers) {
        const layers = Math.min(bankLayers - first, maxLayers)
        const previous = texture.createView({
          dimension: '2d-array',
          baseMipLevel: lod - 1,
          mipLevelCount: 1,
          baseArrayLayer: first,
          arrayLayerCount: layers,
        })
        const pass = encoder.beginComputePass()
        pass.setPipeline(mip)
        pass.setBindGroup(
          0,
          device.createBindGroup({
            layout: mipLayout,
            entries: [
              { binding: 1, resource: { buffer: pack } },
              { binding: 5, resource: previous },
            ],
          }),
        )
        pass.dispatchWorkgroups(x, y, layers)
        pass.end()
        encoder.copyBufferToTexture(
          { buffer: pack, bytesPerRow: mipRowBytes, rowsPerImage: width },
          { texture, mipLevel: lod, origin: [0, 0, first] },
          [width, width, layers],
        )
      }
    }
  }
}

function readScoreStatistics(data: ArrayBuffer, textures: ScoreTextures, bytes: number): ComputedMap {
  const counts = new Uint32Array(data, 0, bins).slice()
  const peaks = new Uint32Array(data, histogramBytes)
  let bestCode = 0,
    bestAddress: number | null = null
  for (const [half, peak] of peaks.entries()) {
    if (!peak) continue
    const code = (peak >>> 16) - 1
    // Iterating in address order preserves the first maximum on ties.
    if (bestAddress === null || code > bestCode) {
      bestCode = code
      bestAddress = (half >>> 1) * tileCells + (half % 2) * 65536 + 65535 - (peak & 65535)
    }
  }
  return { textures, histogram: counts, bestAddress, bytes }
}

type MapConfig = { bankSize: number; bankCount: number; sites: number }
type MapLayout = { lookup: Uint16Array<ArrayBuffer>; bytes: number }

function packedScoreMapLayout(layout: ScoreLayout, { bankSize, bankCount, sites }: MapConfig): MapLayout {
  if (layout.tileSize !== SIZE || layout.rows !== sites * tileCells || !sites || sites > bankSize * bankCount) {
    throw new Error('Earth Score does not match the lab’s native score grid.')
  }
  const lookup = new Uint16Array(GRID_COLS * GRID_ROWS).fill(MISSING)
  layout.sites.forEach((site, index) => {
    const { h, v } = parseSiteKey(site)
    lookup[v * GRID_COLS + h] = index
  })
  let bytes = 0
  for (let lod = 0; lod < scoreMipCount; lod++) bytes += (SIZE >> lod) ** 2 * 2 * sites
  return { lookup, bytes }
}

function packedScoreBatches(layout: ScoreLayout, bankSize: number, first: number, end: number): PackedTileBatch[] {
  const batches: PackedTileBatch[] = []
  for (const chunk of layout.chunks) {
    const chunkStart = chunk.firstAddress / tileCells
    const chunkTiles = chunk.rows / tileCells
    const last = Math.min(end, chunkStart + chunkTiles)
    for (let site = Math.max(first, chunkStart); site < last; ) {
      const layer = site % bankSize
      const layers = Math.min(last - site, bankSize - layer)
      batches.push({
        chunkIndex: chunk.index,
        chunkTiles,
        chunkTile: site - chunkStart,
        firstSite: site,
        bank: Math.floor(site / bankSize),
        layer,
        layers,
      })
      site += layers
    }
  }
  return batches
}

function encodePackedScores(
  device: GPUDevice,
  { encoder, map, scratch, ephemeral }: MapEncoding,
  program: PackedScoreProgram,
  batches: PackedTileBatch[],
  capacity: number,
) {
  const {
    stride,
    superBatches: [items],
    params,
  } = prepareScoreBatches(device, batches, capacity)
  ephemeral.push(params)
  const outputLayout = packedBindings(device)
  const pass = encoder.beginComputePass()
  pass.setPipeline(program.pipeline)
  for (const { index, batch } of items) {
    pass.setBindGroup(0, program.bindChunk(batch.chunkIndex))
    pass.setBindGroup(
      1,
      device.createBindGroup({
        layout: outputLayout,
        entries: scoreOutputEntries(scratch, params, index * stride),
      }),
    )
    const firstRow = batch.chunkTile * tileCells
    const endRow = firstRow + batch.layers * tileCells
    pass.dispatchWorkgroups(Math.ceil(endRow / WORKGROUP_SIZE) - Math.floor(firstRow / WORKGROUP_SIZE))
  }
  pass.end()
  copyScoreTiles(encoder, scratch.pack, map.banks, items)
}

async function publishPackedTiles(
  device: GPUDevice,
  encoding: MapEncoding,
  program: PackedScoreProgram,
  layout: ScoreLayout,
  { bankSize, sites }: MapConfig,
  signal?: AbortSignal,
) {
  const capacity = Math.min(lod0Capacity(encoding.scratch), maxBatchLayers)
  const queue = device.queue
  const scheduler = getGpuWorkScheduler(device)
  let encoder = encoding.encoder
  // Probe one tile, then adapt the pending GPU work before each new submission.
  let layers = 1
  for (let first = 0; first < sites; ) {
    program.checkCurrent()
    const end = Math.min(sites, first + layers)
    const batches = packedScoreBatches(layout, bankSize, first, end)
    const start = performance.now()
    const dispatched = checkedGpu(
      device,
      () => {
        encodePackedScores(device, { ...encoding, encoder }, program, batches, capacity)
        queue.submit([encoder.finish()])
      },
      'Scoring and publishing Earth tiles',
    )
    const completed = await Promise.allSettled([dispatched, queue.onSubmittedWorkDone()])
    const failure = completed.find(result => result.status === 'rejected')
    if (failure) throw failure.reason
    program.checkCurrent()
    const elapsed = Math.max(1, performance.now() - start)
    const count = end - first
    const targetMs = scheduler.sliceBudgetMs(35)
    // Always grow when the fenced wall time is within budget so Chromium's ~8–10 ms
    // onSubmittedWorkDone() IPC floor never traps guarded batches at 1 tile per submit.
    const scaled = Math.floor((count * targetMs) / elapsed)
    const nextLayers = elapsed <= targetMs ? Math.max(count * 2, scaled) : scaled
    layers = Math.max(1, Math.min(capacity, count * 4, nextLayers))
    first = end
    if (first < sites) {
      await scheduler.yieldBetweenSlices(signal)
      program.checkCurrent()
      encoder = device.createCommandEncoder({ label: 'Publish Earth Score tiles' })
    }
  }
}

function lod0Capacity(scratch: Scratch) {
  return Math.floor(scratch.pack.size / lod0LayerBytes)
}

function scoreScratchBytes(device: GPUDevice, { sites, bankSize }: MapConfig) {
  const lod1Width = SIZE >> 1
  const lod1LayerBytes = rowBytes(lod1Width) * lod1Width
  return Math.min(
    device.limits.maxStorageBufferBindingSize,
    device.limits.maxBufferSize,
    Math.max(Math.min(sites, maxBatchLayers) * lod0LayerBytes, Math.min(sites, bankSize) * lod1LayerBytes),
  )
}

function encodeScoreStatistics(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipeline: GPUComputePipeline,
  { histogram, summary, peaks }: Scratch,
  readback: GPUBuffer,
) {
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipeline)
  pass.setBindGroup(
    0,
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 2, resource: { buffer: histogram } },
        { binding: 6, resource: { buffer: summary } },
      ],
    }),
  )
  pass.dispatchWorkgroups(Math.ceil(bins / 256))
  pass.end()
  encoder.copyBufferToBuffer(summary, 0, readback, 0, histogramBytes)
  encoder.copyBufferToBuffer(peaks, 0, readback, histogramBytes, readback.size - histogramBytes)
}

type MapEncoding = {
  encoder: GPUCommandEncoder
  map: ScoreTextures
  scratch: Scratch
  ephemeral: GPUBuffer[]
}

type PublicationOptions = { signal?: AbortSignal; target?: ScoreTextures; checkCurrent?: () => void }

async function publishScoreMap(
  device: GPUDevice,
  config: MapConfig,
  { lookup, bytes }: MapLayout,
  encodeBase: (encoding: MapEncoding) => GPUCommandEncoder | Promise<GPUCommandEncoder>,
  { signal, target, checkCurrent = () => signal?.throwIfAborted() }: PublicationOptions,
): Promise<ComputedMap> {
  checkCurrent()
  const { mip, summarize } = await raceAbort(scorePipelines(device), signal)
  checkCurrent()
  const ephemeral: GPUBuffer[] = []
  let scratch: Scratch | undefined
  let textures: ScoreTextures | undefined
  let scratchReusable = false
  const { bankSize, bankCount, sites } = config
  const reuse = target && scoreTexturesMatch(target, bankSize, bankCount, sites)
  try {
    const prepared = await checkedGpu(
      device,
      () => {
        const packBytes = scoreScratchBytes(device, config)
        if (packBytes < lod0LayerBytes) throw new Error('The WebGPU device cannot stage a native score tile.')
        const map = (textures = reuse ? target : createScoreTextures(device, bankSize, bankCount, sites))
        const peakBytes = sites * 2 * 4
        const memory = (scratch = acquireScratch(device, packBytes, peakBytes))
        const readback = device.createBuffer({
          label: 'Score statistics readback',
          size: histogramBytes + peakBytes,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
        ephemeral.push(readback)
        const encoder = device.createCommandEncoder({ label: 'Publish Earth Score map' })
        encoder.clearBuffer(memory.histogram, 0, histogramBytes * histogramShards)
        encoder.clearBuffer(memory.peaks, 0, peakBytes)
        return { encoder, map, scratch: memory, ephemeral, readback }
      },
      'Preparing Earth Score map storage',
    )
    checkCurrent()
    const encoder = await encodeBase(prepared)
    checkCurrent()
    const { map, scratch: memory, readback } = prepared
    await checkedGpu(
      device,
      () => {
        encodeScoreMips(device, encoder, mip, map.banks, memory, config)
        encodeScoreStatistics(device, encoder, summarize, memory, readback)
        writeScoreLookup(device, map, lookup)
        device.queue.submit([encoder.finish()])
      },
      'Building the GPU score map',
    )
    const result = await readBuffer(readback, data => readScoreStatistics(data, map, bytes), signal)
    checkCurrent()
    scratchReusable = true
    return result
  } catch (error) {
    if (textures && !reuse) destroyScoreTextures(textures)
    signal?.throwIfAborted()
    throw error
  } finally {
    for (const buffer of ephemeral) buffer.destroy()
    if (scratch) {
      if (scratchReusable) getScratchPool(device).push(scratch)
      else destroyScratch(scratch)
    }
  }
}

export async function prepareComputedScores(
  device: GPUDevice,
  earth: Pick<EarthScore, 'chunks' | 'layout'>,
  bankSize: number,
  bankCount: number,
  signal?: AbortSignal,
  target?: ScoreTextures,
): Promise<ComputedMap> {
  signal?.throwIfAborted()
  const layout = computedScoreLayout(earth, bankSize, bankCount)
  const config = { bankSize, bankCount, sites: earth.layout.sites.length }
  const base = await raceAbort(legacyBasePipeline(device), signal)
  return publishScoreMap(
    device,
    config,
    layout,
    encoding =>
      checkedGpu(
        device,
        () => {
          const { encoder, map, scratch, ephemeral } = encoding
          const batches = prepareScoreBatches(device, layout.batches, lod0Capacity(scratch))
          ephemeral.push(batches.params)
          encodeBaseScores(device, encoder, base, map.banks, scratch, batches)
          return encoder
        },
        'Packing Earth Score tile rows',
      ),
    { signal, target },
  )
}

export async function prepareFusedComputedScores(
  device: GPUDevice,
  earth: PackedEarthScore,
  source: string,
  { bankSize, bankCount }: { bankSize: number; bankCount: number },
  { signal, points }: { signal?: AbortSignal; points?: PlanetaryShaderData } = {},
): Promise<ComputedMap> {
  signal?.throwIfAborted()
  const config = { bankSize, bankCount, sites: earth.layout.sites.length }
  const layout = packedScoreMapLayout(earth.layout, config)
  return earth.dispatchPackedShader(
    source,
    { wgsl: publicationWgsl, bindings: packedBindings(device), signal, points },
    program =>
      publishScoreMap(
        device,
        config,
        layout,
        async encoding => {
          await publishPackedTiles(device, encoding, program, earth.layout, config, signal)
          return device.createCommandEncoder({ label: 'Build Earth Score mips and statistics' })
        },
        { signal, checkCurrent: program.checkCurrent },
      ),
  )
}

export async function readComputedScore(
  device: GPUDevice,
  textures: ScoreTextures,
  bankSize: number,
  site: number,
  x: number,
  y: number,
) {
  const buffer = device.createBuffer({
    label: 'Selected score readback',
    size: 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  try {
    await checkedGpu(
      device,
      () => {
        const encoder = device.createCommandEncoder({ label: 'Inspect selected GPU score' })
        encoder.copyTextureToBuffer(
          {
            texture: textures.banks[Math.floor(site / bankSize)],
            origin: [x, y, site % bankSize],
          },
          { buffer },
          [1, 1, 1],
        )
        device.queue.submit([encoder.finish()])
      },
      'Reading the selected GPU score',
    )
    return await readBuffer(buffer, data => new DataView(data).getUint16(0, true))
  } finally {
    buffer.destroy()
  }
}
