import { getPipelineCompileQueue, type DeferredComputePipeline } from './pipeline-queue.ts'
import { VIRTUAL_TILE_GUTTER, VIRTUAL_TILE_INNER, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

export type DecodedHeight10 = {
  yPlane: Uint8Array<ArrayBuffer>
  bytesPerRow: number
  maxVal: number
}

function height10Plane(
  buffer: ArrayBuffer,
  { stride, offset }: PlaneLayout,
  tileSize: number,
  format: string,
): DecodedHeight10 {
  const maxVal = format === 'P010' ? 65472 : 1023
  const rowBytes = tileSize * 2
  if (stride >= rowBytes && stride % 256 === 0) {
    // Zero-copy view over the decoded buffer when stride is already 256B-aligned.
    return { yPlane: new Uint8Array(buffer, offset, stride * tileSize), bytesPerRow: stride, maxVal }
  }
  const alignedStride = Math.ceil(rowBytes / 256) * 256
  const owned = new Uint8Array(alignedStride * tileSize)
  const src = new Uint8Array(buffer)
  for (let y = 0; y < tileSize; y++) {
    owned.set(src.subarray(offset + y * stride, offset + y * stride + rowBytes), y * alignedStride)
  }
  return { yPlane: owned, bytesPerRow: alignedStride, maxVal }
}

const MAX_AV1_BATCH = 6

function defaultHeight10PoolSize() {
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4
  return Math.min(6, Math.max(3, Math.floor(cores / 2)))
}

type Height10QueueJob = {
  obuBytes: Uint8Array
  signal: AbortSignal
  priority: number
  isStale?: () => boolean
  resolve: (decoded: DecodedHeight10 | null) => void
}

type InFlightHeight10 = {
  job: Height10QueueJob
  settled: boolean
  copyTask: Promise<void> | null
}

function canCopyVideoFrame(frame: VideoFrame) {
  return (
    typeof frame.format === 'string' &&
    frame.format.includes('10') &&
    typeof frame.allocationSize === 'function' &&
    typeof frame.copyTo === 'function'
  )
}

class SingleAv1Height10Decoder {
  private decoder: VideoDecoder | null = null
  private supported: boolean | null = null
  private inFlight = new Map<number, InFlightHeight10>()
  private inFlightOrder: InFlightHeight10[] = []
  private ts = 1
  private destroyed = false
  busy = false
  private readonly tileSize: number

  constructor(tileSize = VIRTUAL_TILE_SIZE) {
    this.tileSize = tileSize
  }

  private ensureDecoder(): VideoDecoder | null {
    if (this.destroyed || this.supported === false) return null
    if (typeof VideoDecoder === 'undefined' || typeof EncodedVideoChunk === 'undefined') {
      this.supported = false
      return null
    }
    if (!this.decoder || this.decoder.state === 'closed') {
      try {
        const vd = new VideoDecoder({
          output: frame => this.handleOutput(frame),
          error: () => {
            if (this.decoder === vd) this.decoder = null
            this.failAllInFlight()
          },
        })
        vd.configure({
          codec: 'av01.0.04M.10',
          codedWidth: this.tileSize,
          codedHeight: this.tileSize,
          // Hardware AV1 decoders reject monochrome YUV400 10-bit; prefer-software routes directly to
          // Chromium's libdav1d where batch-fed keyframes engage native frame-level multithreading.
          hardwareAcceleration: 'prefer-software',
        })
        this.decoder = vd
        this.supported = true
      } catch {
        this.supported = false
        return null
      }
    }
    return this.decoder
  }

  private takeInFlightForFrame(frame: VideoFrame): InFlightHeight10 | null {
    const ts = frame.timestamp
    if (typeof ts === 'number') {
      const matched = this.inFlight.get(ts)
      if (matched) {
        this.inFlight.delete(ts)
        return matched
      }
    }
    for (const entry of this.inFlightOrder) {
      if (!entry.settled && !entry.copyTask) return entry
    }
    return null
  }

  private handleOutput(frame: VideoFrame) {
    const entry = this.takeInFlightForFrame(frame)
    if (!entry || this.destroyed || entry.job.signal.aborted || !canCopyVideoFrame(frame)) {
      frame.close()
      if (entry && !entry.settled) {
        entry.settled = true
        entry.job.resolve(null)
      }
      return
    }
    // Start copyTo immediately while libdav1d decodes the rest of the batch so early tiles
    // reach GPU upload without waiting for the batch flush to complete.
    entry.copyTask = this.copyAndSettle(entry, frame)
  }

  private async copyAndSettle(entry: InFlightHeight10, frame: VideoFrame) {
    let decoded: DecodedHeight10 | null = null
    try {
      const format = frame.format ?? ''
      const buf = new ArrayBuffer(frame.allocationSize())
      const layout = await frame.copyTo(buf)
      if (!this.destroyed && !entry.job.signal.aborted && layout.length > 0) {
        decoded = height10Plane(buf, layout[0], this.tileSize, format)
      }
    } catch {
      // Fall back to 8-bit AVIF decode on transient copyTo error.
    } finally {
      frame.close()
      if (!entry.settled) {
        entry.settled = true
        entry.job.resolve(decoded)
      }
    }
  }

  private failAllInFlight() {
    this.inFlight.clear()
    for (const entry of this.inFlightOrder) {
      if (!entry.settled) {
        entry.settled = true
        entry.job.resolve(null)
      }
    }
    this.inFlightOrder.length = 0
  }

  async decodeBatch(jobs: Height10QueueJob[]) {
    this.busy = true
    const vd = this.ensureDecoder()
    if (!vd) {
      for (const job of jobs) job.resolve(null)
      this.busy = false
      return
    }
    const entries: InFlightHeight10[] = []
    this.inFlight.clear()
    this.inFlightOrder = entries
    try {
      for (const job of jobs) {
        if (this.destroyed || job.signal.aborted || job.isStale?.()) {
          job.resolve(null)
          continue
        }
        const ts = this.ts++
        const entry: InFlightHeight10 = { job, settled: false, copyTask: null }
        entries.push(entry)
        this.inFlight.set(ts, entry)
        vd.decode(new EncodedVideoChunk({ type: 'key', timestamp: ts, data: job.obuBytes }))
      }
      if (entries.length > 0) {
        // One coalesced flush per batch lets libdav1d frame-thread the entire burst while still
        // guaranteeing zero-output chunks never hang waiting for a frame.
        await vd.flush()
      }
    } catch {
      if (this.decoder === vd) this.decoder = null
    } finally {
      const copyTasks = entries.map(e => e.copyTask).filter((t): t is Promise<void> => t !== null)
      if (copyTasks.length > 0) await Promise.all(copyTasks)
      this.failAllInFlight()
      this.busy = false
    }
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.failAllInFlight()
    if (this.decoder && this.decoder.state !== 'closed') {
      try {
        this.decoder.close()
      } catch {
        // ignore close errors on shutdown
      }
    }
    this.decoder = null
  }
}

/**
 * Priority-batched pool of WebCodecs `VideoDecoder('av01.0.04M.10')` streams.
 * Coalesces concurrent 10-bit elevation keyframes by viewport priority, drops stale panned-away
 * tiles before decoding, and batch-feeds `libdav1d` so frame-level multithreading overlaps
 * decoding with streaming `VideoFrame.copyTo()`.
 */
export class Av1Height10Decoder {
  private readonly workers: SingleAv1Height10Decoder[]
  private readonly pending: Height10QueueJob[] = []
  private dispatchQueued = false
  private destroyed = false

  constructor(tileSize = VIRTUAL_TILE_SIZE, poolSize = defaultHeight10PoolSize()) {
    const count = Math.max(1, poolSize)
    this.workers = Array.from({ length: count }, () => new SingleAv1Height10Decoder(tileSize))
  }

  decode(
    obuBytes: Uint8Array,
    signal: AbortSignal,
    priority = 0,
    isStale?: () => boolean,
  ): Promise<DecodedHeight10 | null> {
    if (this.destroyed || signal.aborted || isStale?.()) return Promise.resolve(null)
    return new Promise(resolve => {
      this.pending.push({ obuBytes, signal, priority, isStale, resolve })
      if (!this.dispatchQueued) {
        this.dispatchQueued = true
        queueMicrotask(() => {
          this.dispatchQueued = false
          this.dispatch()
        })
      }
    })
  }

  private prunePending() {
    let write = 0
    for (let i = 0; i < this.pending.length; i++) {
      const job = this.pending[i]
      if (this.destroyed || job.signal.aborted || job.isStale?.()) {
        job.resolve(null)
      } else {
        this.pending[write++] = job
      }
    }
    this.pending.length = write
  }

  private dispatch() {
    this.prunePending()
    if (this.destroyed || this.pending.length === 0) return
    const idle = this.workers.filter(w => !w.busy)
    if (idle.length === 0) return
    if (this.pending.length > 1) {
      this.pending.sort((a, b) => a.priority - b.priority)
    }
    // Split ready bursts across idle decoders so both libdav1d frame-threading and multi-context
    // parallelism stay saturated while keeping high-priority viewport tiles at the front.
    const batchSize = Math.min(MAX_AV1_BATCH, Math.max(1, Math.ceil(this.pending.length / idle.length)))
    for (const worker of idle) {
      if (this.pending.length === 0) break
      const batch = this.pending.splice(0, batchSize)
      void worker.decodeBatch(batch).then(() => {
        if (!this.destroyed && this.pending.length > 0) this.dispatch()
      })
    }
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    for (const job of this.pending) job.resolve(null)
    this.pending.length = 0
    for (const w of this.workers) w.destroy()
  }
}

export type Ecv3DecodeRequest = { signal: AbortSignal; priority: number; isStale: () => boolean }

type AlbedoJob = Ecv3DecodeRequest & {
  bytes: Uint8Array
  resolve: (frame: VideoFrame | null) => void
}

function obsoleteAlbedoJob(job: Ecv3DecodeRequest): boolean {
  return job.signal.aborted || job.isStale()
}

/** A software AV1 stream for opaque still-image keyframes, ordered by viewport priority. */
export class Av1OpaqueAlbedoDecoder {
  private readonly pending: AlbedoJob[] = []
  private readonly inFlight = new Map<number, AlbedoJob>()
  private decoder: VideoDecoder | null = null
  private timestamp = 0
  private draining = false
  private unavailable = false
  private destroyed = false

  private readonly tileSize: number

  constructor(tileSize = VIRTUAL_TILE_SIZE) {
    this.tileSize = tileSize
  }

  decode(bytes: Uint8Array, request: Ecv3DecodeRequest): Promise<VideoFrame | null> {
    if (this.destroyed || this.unavailable || obsoleteAlbedoJob(request)) return Promise.resolve(null)
    return new Promise(resolve => {
      this.pending.push({ ...request, bytes, resolve })
      if (!this.draining) {
        this.draining = true
        queueMicrotask(() => void this.drain())
      }
    })
  }

  private open(): VideoDecoder | null {
    if (this.unavailable) return null
    if (this.decoder && this.decoder.state !== 'closed') return this.decoder
    if (typeof VideoDecoder === 'undefined' || typeof EncodedVideoChunk === 'undefined') {
      this.unavailable = true
      return null
    }
    try {
      const decoder = new VideoDecoder({
        output: frame => {
          if (this.decoder === decoder) this.deliver(frame)
          else frame.close()
        },
        error: error => {
          if (this.decoder !== decoder) return
          this.decoder = null
          if (error.name === 'NotSupportedError') this.unavailable = true
          this.settleInFlight()
        },
      })
      this.decoder = decoder
      decoder.configure({
        codec: 'av01.0.04M.08',
        codedWidth: this.tileSize,
        codedHeight: this.tileSize,
        hardwareAcceleration: 'prefer-software',
        colorSpace: { primaries: 'bt709', transfer: 'iec61966-2-1', matrix: 'smpte170m', fullRange: true },
      })
      return decoder
    } catch {
      this.unavailable = true
      this.closeDecoder()
      return null
    }
  }

  private deliver(frame: VideoFrame) {
    const job = this.inFlight.get(frame.timestamp)
    this.inFlight.delete(frame.timestamp)
    if (
      !job ||
      this.destroyed ||
      obsoleteAlbedoJob(job) ||
      frame.displayWidth !== this.tileSize ||
      frame.displayHeight !== this.tileSize
    ) {
      frame.close()
      job?.resolve(null)
      return
    }
    job.resolve(frame)
  }

  private async drain() {
    while (!this.destroyed && this.pending.length > 0) {
      this.pending.sort((a, b) => a.priority - b.priority)
      await this.decodeBatch(this.pending.splice(0, MAX_AV1_BATCH))
    }
    this.draining = false
  }

  private async decodeBatch(jobs: AlbedoJob[]) {
    const ready = jobs.filter(job => {
      if (!obsoleteAlbedoJob(job)) return true
      job.resolve(null)
      return false
    })
    if (ready.length === 0) return
    const decoder = this.open()
    for (const job of ready) this.inFlight.set(++this.timestamp, job)
    try {
      if (!decoder) return
      for (const [timestamp, job] of this.inFlight) {
        decoder.decode(new EncodedVideoChunk({ type: 'key', timestamp, data: job.bytes }))
      }
      await decoder.flush()
    } catch {
      this.closeDecoder()
    } finally {
      this.settleInFlight()
    }
  }

  private settleInFlight() {
    for (const job of this.inFlight.values()) job.resolve(null)
    this.inFlight.clear()
  }

  private closeDecoder() {
    const decoder = this.decoder
    this.decoder = null
    if (decoder && decoder.state !== 'closed') decoder.close()
  }

  destroy() {
    this.destroyed = true
    for (const job of this.pending.splice(0)) job.resolve(null)
    this.settleInFlight()
    this.closeDecoder()
  }
}

const heightToNormalWgsl = (sampleType: 'u32' | 'f32') => /* wgsl */ `
struct HeightNormalParams {
  relief: f32,
  dyM: f32,
  dxEqM: f32,
  latTopRad: f32,
  dLatPerPx: f32,
  tileSize: u32,
  spanM: f32,
  invMaxVal: f32,
}

@group(0) @binding(0) var height: texture_2d<${sampleType}>;
@group(0) @binding(1) var outNormal: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> p: HeightNormalParams;

// 5x5 Gaussian-derivative kernel (wSmooth=[1,4,6,4,1]/16, wDeriv=[-1,-2,0,2,1]/8 => scale 1/128).
// Fits strictly within GUTTER=2 for all inner pixels [2..509] (zero tile seams).
// Each 8x8 workgroup stages a 12x12 shared-memory apron once, cutting global loads from 25/px to ~2.25/px.
const W_SMOOTH = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
const W_DERIV  = array<f32, 5>(-1.0, -2.0, 0.0, 2.0, 1.0);

var<workgroup> tileH: array<f32, 144>;

@compute @workgroup_size(8, 8)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(workgroup_id) wgId: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) localIdx: u32,
) {
  let sizeI = i32(p.tileSize);
  let maxI = sizeI - 1;
  let base = vec2i(wgId.xy) * 8 - vec2i(2);
  for (var idx = localIdx; idx < 144u; idx = idx + 64u) {
    let lx = i32(idx % 12u);
    let ly = i32(idx / 12u);
    let pos = clamp(base + vec2i(lx, ly), vec2i(0), vec2i(maxI));
    tileH[idx] = f32(textureLoad(height, pos, 0).r) * p.invMaxVal * p.spanM;
  }
  workgroupBarrier();

  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= sizeI || y >= sizeI) { return; }

  let cx = i32(lid.x) + 2;
  let cy = i32(lid.y) + 2;
  var gx = 0.0;
  var gy = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    let wsY = W_SMOOTH[dy + 2];
    let wdY = W_DERIV[dy + 2];
    let rowBase = (cy + dy) * 12 + cx;
    for (var dx = -2; dx <= 2; dx++) {
      let h = tileH[rowBase + dx];
      gx += h * W_DERIV[dx + 2] * wsY;
      gy += h * W_SMOOTH[dx + 2] * wdY;
    }
  }
  let dhEast  = gx * 0.0078125 * p.relief;
  let dhSouth = gy * 0.0078125 * p.relief;

  let lat = p.latTopRad - (f32(y) + 0.5) * p.dLatPerPx;
  let dxM = max(p.dxEqM * max(cos(lat), 0.02), 1.0);
  let dyM = max(p.dyM, 1.0);

  let tn = normalize(vec3f(-dhEast / dxM, dhSouth / dyM, 1.0));
  textureStore(outNormal, vec2i(x, y), vec4f(tn.x * 0.5 + 0.5, tn.y * 0.5 + 0.5, max(0.0, tn.z), 1.0));
}
`

type DeferredHeightPipelines = { u16: DeferredComputePipeline; bitmap: DeferredComputePipeline }
const deferredHeightPipelinesCache = new WeakMap<GPUDevice, DeferredHeightPipelines>()

/** Queue async compilation of the two ECV3 height-to-normal pipelines before the first tile arrives. */
export function warmHeightPipelines(device: GPUDevice): DeferredHeightPipelines {
  let handles = deferredHeightPipelinesCache.get(device)
  if (!handles) {
    const queue = getPipelineCompileQueue(device)
    const reg = (order: number, label: string, sampleType: 'u32' | 'f32') =>
      queue.registerCompute(order, () => ({
        label,
        layout: 'auto',
        compute: {
          module: device.createShaderModule({ label, code: heightToNormalWgsl(sampleType) }),
          entryPoint: 'main',
        },
      }))
    handles = {
      u16: reg(16, 'ECV3 height10 to normal', 'u32'),
      bitmap: reg(72, 'ECV3 bitmap height to normal', 'f32'),
    }
    deferredHeightPipelinesCache.set(device, handles)
  }
  return handles
}

export type HeightNormalParams = {
  spanM: number
  relief: number
  radiusMeters: number
  cols: number
  rows: number
  ty: number
}

/** Fuse height unpacking into the shared-memory apron and write mip 0 directly to its destination. */
export class HeightToNormalEncoder {
  private readonly device: GPUDevice
  private readonly capacity: number
  private readonly tileSize: number
  private readonly pipelines: DeferredHeightPipelines
  private readonly heightU16Scratch: GPUTexture
  private heightBitmapScratch: GPUTexture | null = null
  private readonly paramBuffer: GPUBuffer
  private readonly uniformStride: number
  private readonly normalData = new ArrayBuffer(32)
  private readonly normalF32 = new Float32Array(this.normalData)
  private readonly normalU32 = new Uint32Array(this.normalData)

  constructor(device: GPUDevice, capacity: number, tileSize = VIRTUAL_TILE_SIZE) {
    this.device = device
    this.capacity = capacity
    this.tileSize = tileSize
    this.pipelines = warmHeightPipelines(device)
    this.heightU16Scratch = this.createHeightScratch('r16uint')
    this.uniformStride = Math.max(32, device.limits.minUniformBufferOffsetAlignment)
    this.paramBuffer = device.createBuffer({
      label: 'ECV3 height-to-normal params',
      size: this.uniformStride * capacity,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }

  private createHeightScratch(format: 'r16uint' | 'rgba16float') {
    const usage = GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING
    return this.device.createTexture({
      label: `ECV3 ${format} height staging`,
      size: [this.tileSize, this.tileSize, this.capacity],
      format,
      usage: format === 'rgba16float' ? usage | GPUTextureUsage.RENDER_ATTACHMENT : usage,
    })
  }

  private stageInput(source: DecodedHeight10 | ImageBitmap, layer: number) {
    const origin = [0, 0, layer]
    const size = [this.tileSize, this.tileSize]
    if ('yPlane' in source) {
      this.device.queue.writeTexture(
        { texture: this.heightU16Scratch, origin },
        source.yPlane,
        { bytesPerRow: source.bytesPerRow, rowsPerImage: this.tileSize },
        size,
      )
      return {
        texture: this.heightU16Scratch,
        pipeline: this.pipelines.u16.get(),
        invMaxVal: 1 / Math.max(1, source.maxVal),
      }
    }
    const texture = (this.heightBitmapScratch ??= this.createHeightScratch('rgba16float'))
    this.device.queue.copyExternalImageToTexture({ source }, { texture, origin }, size)
    return { texture, pipeline: this.pipelines.bitmap.get(), invMaxVal: 1 }
  }

  private writeParams(
    { relief, radiusMeters, cols, rows, ty, spanM }: HeightNormalParams,
    invMaxVal: number,
    offset: number,
  ) {
    const totalY = rows * VIRTUAL_TILE_INNER
    const totalX = cols * VIRTUAL_TILE_INNER
    const dLatPerPx = Math.PI / totalY
    this.normalF32[0] = relief
    this.normalF32[1] = (Math.PI * radiusMeters) / totalY
    this.normalF32[2] = (2 * Math.PI * radiusMeters) / totalX
    this.normalF32[3] = Math.PI * 0.5 - (ty * VIRTUAL_TILE_INNER - VIRTUAL_TILE_GUTTER) * dLatPerPx
    this.normalF32[4] = dLatPerPx
    this.normalU32[5] = this.tileSize
    this.normalF32[6] = spanM
    this.normalF32[7] = invMaxVal
    this.device.queue.writeBuffer(this.paramBuffer, offset, this.normalData)
  }

  encode(
    encoder: GPUCommandEncoder,
    source: DecodedHeight10 | ImageBitmap,
    params: HeightNormalParams,
    layer: number,
    output: GPUTextureView,
  ) {
    const { texture, pipeline, invMaxVal } = this.stageInput(source, layer)
    const offset = layer * this.uniformStride
    this.writeParams(params, invMaxVal, offset)
    const bindings = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1 }) },
        { binding: 1, resource: output },
        { binding: 2, resource: { buffer: this.paramBuffer, offset, size: this.normalData.byteLength } },
      ],
    })
    const groupCount = Math.ceil(this.tileSize / 8)
    const pass = encoder.beginComputePass({ label: 'ECV3 height-to-normal' })
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindings)
    pass.dispatchWorkgroups(groupCount, groupCount)
    pass.end()
  }

  destroy() {
    this.heightU16Scratch.destroy()
    this.heightBitmapScratch?.destroy()
    this.paramBuffer.destroy()
  }
}
