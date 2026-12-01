import { raceAbort } from './abort.ts'
import { createDecoderPool } from './decoder-pool.ts'
import { makeScorePipeline, prepareScoreShader } from './custom-shader.ts'
import { EPB2_MAGIC, Epb2GpuUnpacker } from './epb2-gpu.ts'
import { checkedGpu, checkDeviceLimits, deviceLifetime } from './gpu.ts'
import { GUARDED_GPU_SLICE_BUDGET_MS, isGpuFrameGuarded, waitForGpuFrameYield } from './gpuFrameGuard.ts'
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

export type PackedScoreProgram = Readonly<{
  pipeline: GPUComputePipeline
  bindChunk(index: number): GPUBindGroup
  checkCurrent(): void
}>

type ShaderOptions = { signal?: AbortSignal; points?: PlanetaryShaderData }

export type PackedEarthScore = EarthScore &
  Readonly<{
    dispatchPackedShader<T>(
      source: string,
      publication: ShaderOptions & { wgsl: string; bindings: GPUBindGroupLayout },
      publish: (program: PackedScoreProgram) => Promise<T>,
    ): Promise<T>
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

type AllocateBuffer = (label: string, size: number, usage: number, mappedAtCreation?: boolean) => GPUBuffer
type ResidentChunk = ChunkLayout & { packedInput: GPUBuffer }
type StandaloneChunk = { output: ScoreChunk; defaultGroup: GPUBindGroup }

function createScoreGpuResources(
  device: GPUDevice,
  manifest: ScoreManifest,
  layout: ScoreLayout,
  buffer: AllocateBuffer,
) {
  const inputBindings: GPUBindGroupLayoutEntry[] = [0, 2, 3].map(binding => ({
    binding,
    visibility: GPUShaderStage.COMPUTE,
    buffer: { type: 'read-only-storage' },
  }))
  const packedInputs = device.createBindGroupLayout({ label: 'Packed Earth score inputs', entries: inputBindings })
  const shaderBindings = device.createBindGroupLayout({
    label: 'Custom Earth score inputs and output',
    entries: [
      ...inputBindings,
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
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
  return { shaderLayout, shaderBindings, packedInputs, lookup, emptyPoints, firstSites, firstSiteStride }
}

type ScoreGpuResources = ReturnType<typeof createScoreGpuResources>

function scoreInputs(chunk: ResidentChunk, lookup: GPUBuffer, points: GPUBuffer): GPUBindGroupEntry[] {
  return [
    { binding: 0, resource: { buffer: chunk.packedInput } },
    { binding: 2, resource: { buffer: lookup } },
    { binding: 3, resource: { buffer: points } },
  ]
}

function bindScoreChunk(
  device: GPUDevice,
  { shaderBindings, lookup, firstSites, firstSiteStride }: ScoreGpuResources,
  chunk: ScoreChunk,
  points: GPUBuffer,
) {
  return device.createBindGroup({
    layout: shaderBindings,
    entries: [
      ...scoreInputs(chunk, lookup, points),
      { binding: 1, resource: { buffer: chunk.scores } },
      { binding: 4, resource: { buffer: firstSites, offset: chunk.index * firstSiteStride, size: 4 } },
    ],
  })
}

function createStandaloneChunks(
  device: GPUDevice,
  resources: ScoreGpuResources,
  buffer: AllocateBuffer,
  releaseBuffer: (gpuBuffer: GPUBuffer) => void,
  residents: readonly ResidentChunk[],
) {
  const allocated: GPUBuffer[] = []
  try {
    const chunks: StandaloneChunk[] = residents.map(chunk => {
      const scores = buffer(
        `Earth Score output ${chunk.index}`,
        chunk.rows * 4,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      )
      allocated.push(scores)
      const output = Object.freeze({ ...chunk, scores })
      const defaultGroup = bindScoreChunk(device, resources, output, resources.emptyPoints)
      return { output, defaultGroup }
    })
    return { chunks, outputs: Object.freeze(chunks.map(({ output }) => output)) }
  } catch (error) {
    for (const scores of allocated) releaseBuffer(scores)
    throw error
  }
}

function createChunkUploadPacer(queue: GPUQueue, loading: AbortSignal) {
  let uploaded = 0
  let epb2Pending = 0
  let sliceStart = performance.now()

  return {
    async afterChunk(isEpb2: boolean, hasMore: boolean) {
      if (isEpb2) {
        if (isGpuFrameGuarded() && ++epb2Pending >= 4) {
          // Bound queued EPB2 unpack depth without sleeping a full rAF; awaiting the
          // queue fence lets foreground worker draws interleave between 4-chunk bursts.
          await raceAbort(queue.onSubmittedWorkDone(), loading)
          epb2Pending = 0
          sliceStart = performance.now()
          return
        }
      } else if ((++uploaded & 3) === 0) {
        // Flush pending unmap copies every 4 chunks without stalling on a CPU/GPU fence
        // so Dawn reclaims staging memory incrementally at full decode speed.
        queue.submit([])
      }
      // Yield briefly only when continuous main-thread copy time exceeds ~6 ms so pointer
      // events stay responsive while Zstd decoder workers continue in parallel.
      if (hasMore && performance.now() - sliceStart >= uploadMainThreadBudgetMs) {
        await yieldToMain()
        loading.throwIfAborted()
        sliceStart = performance.now()
      }
    },
    flushPending() {
      if (uploaded & 3) queue.submit([])
    },
  }
}

async function loadScoreChunks(
  device: GPUDevice,
  manifest: ScoreManifest,
  chunks: readonly ChunkLayout[],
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
    const pacer = createChunkUploadPacer(queue, loading)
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
          residents[index] = { ...range, packedInput: input }
        },
        `Earth Score upload ${index}`,
      )
      checks.push(
        check.then(
          () => undefined,
          error => error,
        ),
      )
      await pacer.afterChunk(isEpb2, jobs.size > 0)
    }
    pacer.flushPending()
    const completed = await raceAbort(Promise.all(checks), loading)
    const error = completed.find(Boolean)
    if (error) throw error
    if (epb2Unpacker) {
      await raceAbort(queue.onSubmittedWorkDone(), loading)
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
  batch: readonly StandaloneChunk[],
  pipeline: GPUComputePipeline,
  points: GPUBuffer,
) {
  const encoder = device.createCommandEncoder({ label: 'Earth Score query' })
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipeline)
  for (const { output, defaultGroup } of batch) {
    const group = points !== resources.emptyPoints ? bindScoreChunk(device, resources, output, points) : defaultGroup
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

async function runStandaloneBatches(
  device: GPUDevice,
  resources: ScoreGpuResources,
  chunks: readonly StandaloneChunk[],
  { pipeline, points, checkCurrent }: ShaderRun,
  signal?: AbortSignal,
) {
  let batchSize = isGpuFrameGuarded() ? 1 : shaderChunksPerFence
  for (let first = 0; first < chunks.length; ) {
    checkCurrent()
    const batch = chunks.slice(first, first + batchSize)
    const batchStart = performance.now()
    const dispatched = checkedGpu(
      device,
      () => submitScoreBatch(device, resources, batch, pipeline, points),
      'Custom Earth score dispatch',
    )
    const completed = await Promise.allSettled([dispatched, device.queue.onSubmittedWorkDone()])
    const failure = completed.find(result => result.status === 'rejected')
    if (failure) throw failure.reason
    first += batch.length
    const elapsed = Math.max(1, performance.now() - batchStart)
    if (isGpuFrameGuarded()) {
      const scaled = Math.floor((batch.length * GUARDED_GPU_SLICE_BUDGET_MS) / elapsed)
      batchSize = Math.max(1, elapsed <= GUARDED_GPU_SLICE_BUDGET_MS ? Math.max(batch.length * 2, scaled) : scaled)
      if (first < chunks.length) await waitForGpuFrameYield(signal)
    } else {
      batchSize = elapsed < 15 ? chunks.length - first : Math.max(1, Math.floor((batch.length * 50) / elapsed))
    }
  }
  checkCurrent()
}

type ShaderRun = { pipeline: GPUComputePipeline; points: GPUBuffer; checkCurrent(): void }
type BufferOwner = { buffer: AllocateBuffer; releaseBuffer: (gpuBuffer: GPUBuffer) => void }

function createShaderRunner(
  device: GPUDevice,
  manifest: ScoreManifest,
  buffers: BufferOwner,
  emptyPoints: GPUBuffer,
  checkActive: () => void,
) {
  return (layout: GPUPipelineLayout, publication?: string) => {
    const pipelines = createPipelineCache(device, layout)
    let shaderRevision = 0

    return {
      clear: pipelines.clear,
      async run<T>(source: string, { signal, points }: ShaderOptions, execute: (shader: ShaderRun) => Promise<T>) {
        signal?.throwIfAborted()
        checkActive()
        const limits = device.limits
        const samples = points?.samples
        if (
          planetShaderBytes(samples?.length ?? 0) > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)
        ) {
          throw new Error('The planetary point data exceeds the device’s storage binding limit.')
        }
        const shader = prepareScoreShader(source, manifest, points, publication)
        const pointData = samples?.length ? packPlanetaryShaderPoints(samples) : undefined
        const revision = ++shaderRevision
        function checkCurrent() {
          signal?.throwIfAborted()
          if (revision !== shaderRevision) throw new DOMException('The score shader was superseded.', 'AbortError')
          checkActive()
        }

        const pipeline = await raceAbort(pipelines.get(shader), signal)
        checkCurrent()
        let samplesBuffer: GPUBuffer | undefined
        try {
          if (pointData) {
            await checkedGpu(
              device,
              () => {
                samplesBuffer = buffers.buffer(
                  'WGSL planetary samples',
                  pointData.byteLength,
                  GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                )
                device.queue.writeBuffer(samplesBuffer, 0, pointData)
              },
              'Uploading WGSL planetary samples',
            )
          }
          checkCurrent()
          return await execute({ pipeline, points: samplesBuffer ?? emptyPoints, checkCurrent })
        } finally {
          if (samplesBuffer) buffers.releaseBuffer(samplesBuffer)
        }
      },
    }
  }
}

function createShaderDispatcher(
  device: GPUDevice,
  manifest: ScoreManifest,
  resources: ScoreGpuResources,
  residents: readonly ResidentChunk[],
  lifetime: ReturnType<typeof deviceLifetime>['state'],
  buffers: BufferOwner,
) {
  let work: readonly ResidentChunk[] | undefined = residents
  let outputs: ReturnType<typeof createStandaloneChunks> | undefined
  const createRunner = createShaderRunner(device, manifest, buffers, resources.emptyPoints, activeWork)
  const standalone = createRunner(resources.shaderLayout)
  const packed = new Map<GPUBindGroupLayout, ReturnType<typeof createRunner>>()

  function activeWork() {
    if (!work) throw new Error('Earth Score instance was destroyed')
    if (lifetime.lost) throw lifetime.lost
    return work
  }

  function standaloneOutputs() {
    return (outputs ??= createStandaloneChunks(device, resources, buffers.buffer, buffers.releaseBuffer, activeWork()))
  }

  const dispatchPackedShader: PackedEarthScore['dispatchPackedShader'] = async (source, options, publish) => {
    options.signal?.throwIfAborted()
    const active = activeWork()
    const { wgsl, bindings } = options
    let runner = packed.get(bindings)
    if (!runner) {
      const layout = device.createPipelineLayout({ bindGroupLayouts: [resources.packedInputs, bindings] })
      runner = createRunner(layout, wgsl)
      packed.set(bindings, runner)
    }
    return runner.run(source, options, ({ pipeline, points, checkCurrent }) => {
      const groups = new Map<number, GPUBindGroup>()
      return publish({
        pipeline,
        checkCurrent,
        bindChunk(index) {
          let group = groups.get(index)
          if (!group) {
            group = device.createBindGroup({
              layout: resources.packedInputs,
              entries: scoreInputs(active[index], resources.lookup, points),
            })
            groups.set(index, group)
          }
          return group
        },
      })
    })
  }

  return {
    get chunks() {
      return standaloneOutputs().outputs
    },
    dispatchShader(source: string, signal?: AbortSignal, points?: PlanetaryShaderData) {
      return standalone.run(source, { signal, points }, async shader => {
        const { chunks } = await checkedGpu(device, standaloneOutputs, 'Allocating the Earth Score outputs')
        await runStandaloneBatches(device, resources, chunks, shader, signal)
      })
    },
    dispatchPackedShader,
    destroy() {
      work = undefined
      standalone.clear()
      for (const runner of packed.values()) runner.clear()
      packed.clear()
    },
  }
}

export async function loadEarthScore(
  device: GPUDevice,
  { manifestUrl, signal, readAsset = (url, signal) => fetch(url, { signal }) }: EarthScoreOptions,
): Promise<PackedEarthScore> {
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
    const resources = await raceAbort(
      checkedGpu(device, () => createScoreGpuResources(device, manifest, layout, buffer), 'Earth Score GPU setup'),
      loading,
    )
    const residents = await loadScoreChunks(device, manifest, layout.chunks, buffer, {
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
      get chunks() {
        return dispatcher.chunks
      },
      dispatchShader: dispatcher.dispatchShader,
      dispatchPackedShader: dispatcher.dispatchPackedShader,
      queryShaderSource(query: EarthQuery) {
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
