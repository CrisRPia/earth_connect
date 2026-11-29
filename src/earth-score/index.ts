import { createDecoderPool } from './decoder-pool.ts'
import { makeScorePipeline, prepareScoreShader } from './custom-shader.ts'
import { EPB2_MAGIC, Epb2GpuUnpacker } from './epb2-gpu.ts'
import { checkDeviceLimits, checkedGpu, deviceLifetime } from './gpu.ts'
import { planetShaderBytes, packPlanetaryShaderPoints, type PlanetaryShaderData } from './planetShaderSchema.ts'
import { createLayout, PIXELS_PER_SITE, type ChunkLayout, type ScoreLayout } from './layout.ts'
import { parseManifest, WORKGROUP_SIZE, type FieldEncoding, type ScoreFeature, type ScoreManifest } from './manifest.ts'
import { createQueryShaderSource, type EarthQuery } from './query.ts'
import { createLookup } from './scoring.ts'

export {
  DEFAULT_SCORE_SHADER,
  EARTH_CELL_FIELDS,
  SCORE_SHADER_EXAMPLES,
  SCORE_SHADER_FIELDS,
  SCORE_SHADER_PRELUDE,
  ScoreShaderError,
} from './custom-shader.ts'
export type { EarthCellFieldDescriptor, ScoreShaderDiagnostic, ScoreShaderFieldDescriptor } from './custom-shader.ts'
export { freezePlanetaryShaderPoint } from './planetShaderSchema.ts'
export type {
  PlanetaryShaderCall,
  PlanetaryShaderData,
  PlanetaryShaderMeasurement,
  PlanetaryShaderSample,
} from './planetShaderSchema.ts'
export { buildEarthQuery } from './query.ts'
export type { EarthQuery, EarthQueryCriterion } from './query.ts'
export { SCORE_MAX, SCORE_MISSING, SOURCE_MISSING, sourceCodeWGSL } from './scoring.ts'
export type { ScoreAddress, ChunkLayout, ScoreLayout } from './layout.ts'
export type { FieldEncoding, ScoreFeature } from './manifest.ts'

export type ScoreChunk = Readonly<
  ChunkLayout & {
    packedInput: GPUBuffer
    scores: GPUBuffer
  }
>

export type EarthScore = Readonly<{
  layout: ScoreLayout
  fields: readonly Readonly<{ name: string; encoding: FieldEncoding }>[]
  baseline: readonly ScoreFeature[]
  lookup: GPUBuffer
  chunks: readonly ScoreChunk[]
  /** Generate editable WGSL for a validated criteria query on this dataset. */
  queryShaderSource(query: EarthQuery): string
  /** Compile and dispatch a WGSL module with an EarthCell scoring function. */
  dispatchShader(source: string, signal?: AbortSignal, points?: PlanetaryShaderData): Promise<void>
  /** Invalidate this instance's buffers. The caller still owns its GPUDevice. */
  destroy(): void
}>

export type EarthScoreOptions = Readonly<{
  manifestUrl: string | URL
  signal?: AbortSignal
  readAsset?: (url: string | URL, signal: AbortSignal) => Promise<Response>
}>

const workerCount = Math.min(6, Math.max(3, Math.floor((globalThis.navigator?.hardwareConcurrency || 4) * 0.6)))
const jobSlots = workerCount + 4
const shaderChunksPerFence = 4
const uploadMainThreadBudgetMs = 6

function yieldToMain(): Promise<void> {
  const sched = (globalThis as { scheduler?: { yield?: () => Promise<void> } }).scheduler
  if (typeof sched?.yield === 'function') return sched.yield()
  return new Promise(resolve => setTimeout(resolve, 0))
}

// A caller can cancel while the shared queue is waiting on unrelated GPU work.
function waitForLoad<T>(work: Promise<T>, signal: AbortSignal) {
  return new Promise<T>((resolve, reject) => {
    function abort() {
      reject(signal.reason)
    }
    signal.addEventListener('abort', abort, { once: true })
    if (signal.aborted) abort()
    void work.then(resolve, reject).then(() => signal.removeEventListener('abort', abort))
  })
}

type AllocateBuffer = (label: string, size: number, usage: number, mappedAtCreation?: boolean) => GPUBuffer
type ResidentChunk = { output: ScoreChunk; defaultGroup: GPUBindGroup; firstSiteOffset: number }

function createScoreGpuResources(
  device: GPUDevice,
  manifest: ScoreManifest,
  layout: ScoreLayout,
  buffer: AllocateBuffer,
) {
  const shaderBindings = device.createBindGroupLayout({
    label: 'Custom Earth score inputs',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ],
  })
  const shaderLayout = device.createPipelineLayout({ bindGroupLayouts: [shaderBindings] })
  const values = createLookup(manifest)
  const lookup = buffer('Earth Score float lookup', values.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
  device.queue.writeBuffer(lookup, 0, values)
  const emptyPoints = buffer('WGSL empty planetary samples', 4, GPUBufferUsage.STORAGE)
  const firstSiteStride = device.limits.minUniformBufferOffsetAlignment
  const siteWords = new Uint32Array((firstSiteStride / 4) * layout.chunks.length)
  layout.chunks.forEach((range, i) => {
    siteWords[i * (firstSiteStride / 4)] = range.firstAddress / PIXELS_PER_SITE
  })
  const firstSites = buffer(
    'Earth Score first sites',
    siteWords.byteLength,
    GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  )
  device.queue.writeBuffer(firstSites, 0, siteWords)
  return { shaderLayout, shaderBindings, lookup, emptyPoints, firstSites, firstSiteStride }
}

type ScoreGpuResources = ReturnType<typeof createScoreGpuResources>

function bindScoreChunk(
  device: GPUDevice,
  { shaderBindings, lookup, firstSites }: ScoreGpuResources,
  chunk: ScoreChunk,
  firstSiteOffset: number,
  points: GPUBuffer,
) {
  return device.createBindGroup({
    layout: shaderBindings,
    entries: [
      { binding: 0, resource: { buffer: chunk.packedInput } },
      { binding: 1, resource: { buffer: chunk.scores } },
      { binding: 2, resource: { buffer: lookup } },
      { binding: 3, resource: { buffer: points } },
      { binding: 4, resource: { buffer: firstSites, offset: firstSiteOffset, size: 4 } },
    ],
  })
}

function createResidentChunk(
  device: GPUDevice,
  resources: ScoreGpuResources,
  buffer: AllocateBuffer,
  range: ChunkLayout,
  packedInput: GPUBuffer,
): ResidentChunk {
  const scores = buffer(
    `Earth Score output ${range.index}`,
    range.rows * 4,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  )
  const firstSiteOffset = range.index * resources.firstSiteStride
  const output = Object.freeze({ ...range, packedInput, scores })
  const defaultGroup = bindScoreChunk(device, resources, output, firstSiteOffset, resources.emptyPoints)
  return { output, defaultGroup, firstSiteOffset }
}

async function loadScoreChunks(
  device: GPUDevice,
  manifest: ScoreManifest,
  chunks: readonly ChunkLayout[],
  resources: ScoreGpuResources,
  buffer: AllocateBuffer,
  { base, loading, fetchAsset }: { base: string; loading: AbortSignal; fetchAsset: (url: URL) => Promise<Response> },
) {
  const residents: ResidentChunk[] = []
  const queue = device.queue
  const decoder = createDecoderPool(Math.min(workerCount, manifest.chunks.length), loading)
  const maxChunkRows = manifest.chunks.reduce((max, chunk) => Math.max(max, chunk.rows), 0)
  let epb2Unpacker: Epb2GpuUnpacker | undefined
  try {
    const jobs = new Map<number, Promise<{ index: number; packed: ArrayBuffer } | { error: unknown }>>()
    let next = 0

    function launch() {
      if (next >= manifest.chunks.length) return
      const index = next++
      const { file, rows, compressedBytes, packedBytes } = manifest.chunks[index]
      const job = (async () => {
        const frame = await (await fetchAsset(new URL(file, base))).blob()
        loading.throwIfAborted()
        if (frame.size !== compressedBytes) throw new Error('Incorrect compressed length')
        const packed = await decoder.decode({ frame, packedBytes, rows, fields: manifest.columns.length })
        return { index, packed }
      })().catch(error => ({
        error: new Error(`Earth Score chunk ${file}: ${error instanceof Error ? error.message : String(error)}`, {
          cause: error,
        }),
      }))
      jobs.set(index, job)
    }

    for (let i = 0; i < jobSlots; i++) launch()
    const checks: Promise<unknown>[] = []
    let uploaded = 0
    let sliceStart = performance.now()
    while (jobs.size) {
      const ready = await Promise.race(jobs.values())
      loading.throwIfAborted()
      if ('error' in ready) throw ready.error
      const { index, packed } = ready
      const range = chunks[index]
      const isEpb2 = packed.byteLength >= 4 && new DataView(packed, 0, 4).getUint32(0, true) === EPB2_MAGIC
      jobs.delete(index)
      launch()
      const check = checkedGpu(
        device,
        () => {
          const inputLabel = `Earth Score input ${index}`
          let input: GPUBuffer
          if (isEpb2) {
            epb2Unpacker ??= new Epb2GpuUnpacker(device, maxChunkRows, manifest.columns.length)
            input = buffer(inputLabel, manifest.chunks[index].packedBytes, GPUBufferUsage.STORAGE)
            epb2Unpacker.unpackToBuffer(packed, input)
          } else {
            input = buffer(inputLabel, packed.byteLength, GPUBufferUsage.STORAGE, true)
            new Uint8Array(input.getMappedRange()).set(new Uint8Array(packed))
            input.unmap()
          }
          residents[index] = createResidentChunk(device, resources, buffer, range, input)
        },
        `Earth Score upload ${index}`,
      )
      checks.push(
        check.then(
          () => undefined,
          error => error,
        ),
      )
      // Flush pending unmap copies every 4 chunks without stalling on a CPU/GPU fence
      // so Dawn reclaims staging memory incrementally at full decode speed.
      if (!isEpb2 && (++uploaded & 3) === 0) queue.submit([])
      // Yield briefly only when continuous main-thread copy time exceeds ~6 ms so pointer
      // events stay responsive while Zstd decoder workers continue in parallel.
      if (jobs.size && performance.now() - sliceStart >= uploadMainThreadBudgetMs) {
        await yieldToMain()
        loading.throwIfAborted()
        sliceStart = performance.now()
      }
    }
    if (uploaded & 3) queue.submit([])
    const completed = await waitForLoad(Promise.all(checks), loading)
    const error = completed.find(Boolean)
    if (error) throw error
    if (epb2Unpacker) {
      await waitForLoad(queue.onSubmittedWorkDone(), loading)
    }
  } finally {
    epb2Unpacker?.destroy()
    decoder.close()
  }
  return residents
}

function submitScoreBatch(
  device: GPUDevice,
  resources: ScoreGpuResources,
  batch: readonly ResidentChunk[],
  pipeline: GPUComputePipeline,
  samplesBuffer: GPUBuffer | undefined,
) {
  const encoder = device.createCommandEncoder({ label: 'Earth Score query' })
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipeline)
  for (const { output, defaultGroup, firstSiteOffset } of batch) {
    const group = samplesBuffer
      ? bindScoreChunk(device, resources, output, firstSiteOffset, samplesBuffer)
      : defaultGroup
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(Math.ceil(output.rows / WORKGROUP_SIZE))
  }
  pass.end()
  device.queue.submit([encoder.finish()])
}

function createPipelineCache(device: GPUDevice, layout: GPUPipelineLayout) {
  const shaderPipelines = new Map<string, Promise<GPUComputePipeline>>()
  return {
    get(shader: ReturnType<typeof prepareScoreShader>) {
      let compilation = shaderPipelines.get(shader.code)
      if (compilation) {
        shaderPipelines.delete(shader.code)
        shaderPipelines.set(shader.code, compilation)
      } else {
        compilation = makeScorePipeline(device, layout, shader)
        shaderPipelines.set(shader.code, compilation)
        const oldest = shaderPipelines.keys().next().value
        if (shaderPipelines.size > 4 && oldest !== undefined) shaderPipelines.delete(oldest)
        void compilation.catch(() => {
          if (shaderPipelines.get(shader.code) === compilation) shaderPipelines.delete(shader.code)
        })
      }
      return compilation
    },
    clear() {
      shaderPipelines.clear()
    },
  }
}

function createShaderDispatcher(
  device: GPUDevice,
  manifest: ScoreManifest,
  resources: ScoreGpuResources,
  residents: readonly ResidentChunk[],
  lifetime: ReturnType<typeof deviceLifetime>['state'],
  { buffer, releaseBuffer }: { buffer: AllocateBuffer; releaseBuffer: (gpuBuffer: GPUBuffer) => void },
) {
  const queue = device.queue
  let work: readonly ResidentChunk[] | undefined = residents
  let shaderRevision = 0
  const pipelines = createPipelineCache(device, resources.shaderLayout)

  function activeWork() {
    if (!work) throw new Error('Earth Score instance was destroyed')
    if (lifetime.lost) throw lifetime.lost
    return work
  }

  async function dispatchShader(source: string, signal?: AbortSignal, points?: PlanetaryShaderData) {
    signal?.throwIfAborted()
    const active = activeWork()
    const limits = device.limits
    const samples = points?.samples
    if (planetShaderBytes(samples?.length ?? 0) > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)) {
      throw new Error('The planetary point data exceeds the device’s storage binding limit.')
    }
    const shader = prepareScoreShader(source, manifest, points)
    const pointData = samples?.length ? packPlanetaryShaderPoints(samples) : undefined
    const revision = ++shaderRevision
    function current() {
      signal?.throwIfAborted()
      if (revision !== shaderRevision) throw new DOMException('The score shader was superseded.', 'AbortError')
      activeWork()
    }

    const compilation = pipelines.get(shader)
    const pipeline = await (signal ? waitForLoad(compilation, signal) : compilation)
    current()
    let samplesBuffer: GPUBuffer | undefined
    try {
      // Start with a small probe batch so slow user shaders stay cancellable
      // and avoid GPU TDR, then widen to a single submit for fast shaders.
      let batchSize = shaderChunksPerFence
      for (let first = 0; first < active.length; ) {
        current()
        const batch = active.slice(first, first + batchSize)
        const batchStart = performance.now()
        const dispatched = checkedGpu(
          device,
          () => {
            if (pointData && !samplesBuffer) {
              samplesBuffer = buffer(
                'WGSL planetary samples',
                pointData.byteLength,
                GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
              )
              queue.writeBuffer(samplesBuffer, 0, pointData)
            }
            submitScoreBatch(device, resources, batch, pipeline, samplesBuffer)
          },
          'Custom Earth score dispatch',
        )
        const completed = await Promise.allSettled([dispatched, queue.onSubmittedWorkDone()])
        const failure = completed.find(result => result.status === 'rejected')
        if (failure) throw failure.reason
        first += batch.length
        const elapsed = performance.now() - batchStart
        batchSize = elapsed < 15 ? active.length - first : Math.max(1, Math.floor((batch.length * 50) / elapsed))
      }
      current()
    } finally {
      if (samplesBuffer) releaseBuffer(samplesBuffer)
    }
  }

  return {
    dispatchShader,
    destroy() {
      work = undefined
      pipelines.clear()
    },
  }
}

export async function loadEarthScore(
  device: GPUDevice,
  { manifestUrl, signal, readAsset = (url, signal) => fetch(url, { signal }) }: EarthScoreOptions,
): Promise<EarthScore> {
  signal?.throwIfAborted()
  const { controller, state: lifetime } = deviceLifetime(device)
  const loading = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal
  const buffers = new Set<GPUBuffer>()

  async function fetchAsset(url: string | URL) {
    const response = await readAsset(url, loading)
    if (!response.ok) throw new Error(`Earth Score asset ${url}: HTTP ${response.status}`)
    return response
  }

  function buffer(label: string, size: number, usage: number, mappedAtCreation?: boolean) {
    const gpuBuffer = device.createBuffer({ label, size, usage, mappedAtCreation })
    buffers.add(gpuBuffer)
    return gpuBuffer
  }

  function releaseBuffer(gpuBuffer: GPUBuffer) {
    if (buffers.delete(gpuBuffer)) gpuBuffer.destroy()
  }

  function releaseBuffers() {
    for (const gpuBuffer of buffers) gpuBuffer.destroy()
    buffers.clear()
  }

  try {
    loading.throwIfAborted()
    const response = await fetchAsset(manifestUrl)
    const manifest = parseManifest(await response.json())
    const base = response.url || new URL(manifestUrl, globalThis.location?.href).href
    checkDeviceLimits(device, manifest)
    const layout = createLayout(manifest)
    const fields = Object.freeze(
      manifest.columns.map((name, i) => Object.freeze({ name, encoding: manifest.encodings[i] })),
    )
    const resources = await waitForLoad(
      checkedGpu(device, () => createScoreGpuResources(device, manifest, layout, buffer), 'Earth Score GPU setup'),
      loading,
    )
    const residents = await loadScoreChunks(device, manifest, layout.chunks, resources, buffer, {
      base,
      loading,
      fetchAsset,
    })
    loading.throwIfAborted()

    const dispatcher = createShaderDispatcher(device, manifest, resources, residents, lifetime, {
      buffer,
      releaseBuffer,
    })
    return Object.freeze({
      fields,
      baseline: manifest.features,
      layout,
      lookup: resources.lookup,
      chunks: Object.freeze(residents.map(({ output }) => output)),
      dispatchShader: dispatcher.dispatchShader,
      queryShaderSource(query) {
        const limits = device.limits
        return createQueryShaderSource(
          manifest,
          query,
          Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize),
        )
      },
      destroy() {
        dispatcher.destroy()
        releaseBuffers()
      },
    })
  } catch (error) {
    releaseBuffers()
    throw error
  } finally {
    lifetime.loading = undefined
    controller.abort()
  }
}
