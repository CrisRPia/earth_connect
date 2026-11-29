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

class SingleAv1Height10Decoder {
  private decoder: VideoDecoder | null = null
  private supported: boolean | null = null
  private activeJob: { deliver: (frame: VideoFrame | null) => void } | null = null
  private chain: Promise<void> = Promise.resolve()
  private ts = 0
  private destroyed = false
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
          output: frame => {
            const job = this.activeJob
            if (job) {
              this.activeJob = null
              job.deliver(frame)
            } else {
              frame.close()
            }
          },
          error: () => {
            const job = this.activeJob
            this.activeJob = null
            job?.deliver(null)
            if (this.decoder === vd) this.decoder = null
          },
        })
        vd.configure({
          codec: 'av01.0.04M.10',
          codedWidth: this.tileSize,
          codedHeight: this.tileSize,
          // Hardware AV1 decoders often reject monochrome YUV400 10-bit or return opaque GPU VideoFrames;
          // prefer-software routes directly to Chromium's libdav1d (<0.4 ms/tile, exact 10-bit I420P10).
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

  async decode(obuBytes: Uint8Array, signal: AbortSignal): Promise<DecodedHeight10 | null> {
    if (this.destroyed || signal.aborted || this.supported === false) return null
    let result: DecodedHeight10 | null = null
    const run = async () => {
      if (this.destroyed || signal.aborted) return
      const vd = this.ensureDecoder()
      if (!vd) return
      let frame: VideoFrame | null = null
      let closed = false
      const job = {
        deliver: (next: VideoFrame | null) => {
          if (!next) return
          if (closed || this.destroyed || signal.aborted || frame) {
            next.close()
            return
          }
          frame = next
        },
      }
      try {
        this.activeJob = job
        vd.decode(new EncodedVideoChunk({ type: 'key', timestamp: this.ts++, data: obuBytes }))
        // WebCodecs guarantees all outputs for prior decode() calls are emitted before flush() resolves.
        // Never await a separate unbounded output promise after flush(), since a zero-output flush is valid.
        await vd.flush()
        if (this.activeJob === job) this.activeJob = null
        if (!frame || this.destroyed || signal.aborted) return
        const decodedFrame: VideoFrame = frame
        const format: string = decodedFrame.format ?? ''
        if (!format.includes('10')) return
        const buf = new ArrayBuffer(decodedFrame.allocationSize())
        const layout = await decodedFrame.copyTo(buf)
        if (this.destroyed || signal.aborted || !layout.length) return
        result = height10Plane(buf, layout[0], this.tileSize, format)
      } catch {
        // Degrade gracefully to 8-bit AVIF fallback on WebCodecs flush/decode error.
      } finally {
        closed = true
        if (this.activeJob === job) this.activeJob = null
        const toClose = frame as VideoFrame | null
        frame = null
        toClose?.close()
      }
    }
    const next = this.chain.then(run, run)
    this.chain = next
    await next
    return result
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    const job = this.activeJob
    this.activeJob = null
    job?.deliver(null)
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
 * Parallel pool of WebCodecs VideoDecoder('av01.0.04M.10') instances so 10-bit elevation
 * tiles decode concurrently without serializing behind flush().
 */
export class Av1Height10Decoder {
  private readonly workers: SingleAv1Height10Decoder[]
  private cursor = 0

  constructor(tileSize = VIRTUAL_TILE_SIZE, poolSize = 4) {
    this.workers = Array.from({ length: poolSize }, () => new SingleAv1Height10Decoder(tileSize))
  }

  decode(obuBytes: Uint8Array, signal: AbortSignal): Promise<DecodedHeight10 | null> {
    const worker = this.workers[this.cursor++ % this.workers.length]
    return worker.decode(obuBytes, signal)
  }

  destroy() {
    for (const w of this.workers) w.destroy()
  }
}

const UNPACK_U16_WGSL = /* wgsl */ `
struct UnpackParams {
  spanM: f32,
  invMaxVal: f32,
  tileSize: u32,
  _pad0: u32,
}
@group(0) @binding(0) var srcTex: texture_2d<u32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> p: UnpackParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let s = i32(p.tileSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= s || y >= s) { return; }
  let h = f32(textureLoad(srcTex, vec2i(x, y), 0).r) * p.invMaxVal * p.spanM;
  textureStore(dstTex, vec2i(x, y), vec4f(h, 0.0, 0.0, 0.0));
}
`

const UNPACK_F32_WGSL = /* wgsl */ `
struct UnpackParams {
  spanM: f32,
  invMaxVal: f32,
  tileSize: u32,
  _pad0: u32,
}
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> p: UnpackParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let s = i32(p.tileSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= s || y >= s) { return; }
  let h = textureLoad(srcTex, vec2i(x, y), 0).r * p.spanM;
  textureStore(dstTex, vec2i(x, y), vec4f(h, 0.0, 0.0, 0.0));
}
`

const HEIGHT_METERS_TO_NORMAL_WGSL = /* wgsl */ `
struct HeightNormalParams {
  relief: f32,
  dyM: f32,
  dxEqM: f32,
  latTopRad: f32,
  dLatPerPx: f32,
  tileSize: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var heightM: texture_2d<f32>;
@group(0) @binding(1) var outNormal: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> p: HeightNormalParams;

// 5x5 Gaussian-derivative kernel (wSmooth=[1,4,6,4,1]/16, wDeriv=[-1,-2,0,2,1]/8 => scale 1/128).
// Fits strictly within GUTTER=2 for all inner pixels [2..509] (zero tile seams).
const W_SMOOTH = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
const W_DERIV  = array<f32, 5>(-1.0, -2.0, 0.0, 2.0, 1.0);

fn readH(x: i32, y: i32, maxI: i32) -> f32 {
  return textureLoad(heightM, vec2i(clamp(x, 0, maxI), clamp(y, 0, maxI)), 0).r;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let sizeI = i32(p.tileSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= sizeI || y >= sizeI) { return; }
  let maxI = sizeI - 1;

  var gx = 0.0;
  var gy = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    let wsY = W_SMOOTH[dy + 2];
    let wdY = W_DERIV[dy + 2];
    for (var dx = -2; dx <= 2; dx++) {
      let h = readH(x + dx, y + dy, maxI);
      gx += h * W_DERIV[dx + 2] * wsY;
      gy += h * W_SMOOTH[dx + 2] * wdY;
    }
  }
  let dhEast  = gx * 0.0078125 * p.relief;
  let dhSouth = gy * 0.0078125 * p.relief;

  let lat = p.latTopRad - (f32(y) + 0.5) * p.dLatPerPx;
  let dxM = max(p.dxEqM * max(cos(lat), 0.08), 1.0);
  let dyM = max(p.dyM, 1.0);

  let tn = normalize(vec3f(-dhEast / dxM, dhSouth / dyM, 1.0));
  textureStore(outNormal, vec2i(x, y), vec4f(tn.x * 0.5 + 0.5, tn.y * 0.5 + 0.5, max(0.0, tn.z), 1.0));
}
`

type DeferredHeightPipelines = {
  unpackU16: DeferredComputePipeline
  unpackF32: DeferredComputePipeline
  toNormal: DeferredComputePipeline
}

type HeightPipelines = {
  unpackU16: GPUComputePipeline
  unpackF32: GPUComputePipeline
  toNormal: GPUComputePipeline
}

const deferredHeightPipelinesCache = new WeakMap<GPUDevice, DeferredHeightPipelines>()

/** Queue async compilation of ECV3 height-to-normal compute pipelines before the first tile arrives. */
export function warmHeightPipelines(device: GPUDevice): DeferredHeightPipelines {
  let handles = deferredHeightPipelinesCache.get(device)
  if (!handles) {
    const queue = getPipelineCompileQueue(device)
    const reg = (order: number, label: string, code: string) =>
      queue.registerCompute(order, () => ({
        label,
        layout: 'auto',
        compute: { module: device.createShaderModule({ label, code }), entryPoint: 'main' },
      }))
    handles = {
      unpackU16: reg(16, 'ECV3 unpack r16uint height', UNPACK_U16_WGSL),
      toNormal: reg(17, 'ECV3 height-meters to normal', HEIGHT_METERS_TO_NORMAL_WGSL),
      unpackF32: reg(72, 'ECV3 unpack f32 height', UNPACK_F32_WGSL),
    }
    deferredHeightPipelinesCache.set(device, handles)
  }
  return handles
}

function getHeightPipelines(device: GPUDevice): HeightPipelines {
  const handles = warmHeightPipelines(device)
  return {
    unpackU16: handles.unpackU16.get(),
    unpackF32: handles.unpackF32.get(),
    toNormal: handles.toNormal.get(),
  }
}

export type HeightNormalParams = {
  spanM: number
  relief: number
  radiusMeters: number
  cols: number
  rows: number
  ty: number
}

/**
 * Reusable GPU compute converter: unpacks a true 10-bit r16uint height plane (or fallback
 * ImageBitmap) into meters and emits a physically scaled, seam-free 512x512 tangent-space normal map.
 */
export class HeightToNormalEncoder {
  private readonly device: GPUDevice
  private readonly pipelines: HeightPipelines
  private readonly tileSize: number
  private readonly heightU16Scratch: GPUTexture
  private readonly heightF32Scratch: GPUTexture
  private readonly workA: GPUTexture
  private readonly normalScratch: GPUTexture
  private readonly unpackParamBuffer: GPUBuffer
  private readonly normalParamBuffer: GPUBuffer
  private readonly unpackU16BG: GPUBindGroup
  private readonly unpackF32BG: GPUBindGroup
  private readonly toNormalBG: GPUBindGroup
  private readonly unpackData = new ArrayBuffer(16)
  private readonly unpackF32 = new Float32Array(this.unpackData)
  private readonly unpackU32 = new Uint32Array(this.unpackData)
  private readonly normalData = new ArrayBuffer(32)
  private readonly normalF32 = new Float32Array(this.normalData)
  private readonly normalU32 = new Uint32Array(this.normalData)
  private destroyed = false

  constructor(device: GPUDevice, tileSize = VIRTUAL_TILE_SIZE) {
    this.device = device
    this.tileSize = tileSize
    this.pipelines = getHeightPipelines(device)
    this.heightU16Scratch = device.createTexture({
      label: 'ECV3 height10 r16uint scratch',
      size: [tileSize, tileSize],
      format: 'r16uint',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
    })
    this.heightF32Scratch = device.createTexture({
      label: 'ECV3 height fallback bitmap scratch',
      size: [tileSize, tileSize],
      format: 'rgba16float',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    })
    this.workA = device.createTexture({
      label: 'ECV3 height meters workA',
      size: [tileSize, tileSize],
      format: 'r32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    })
    this.normalScratch = device.createTexture({
      label: 'ECV3 derived normal scratch',
      size: [tileSize, tileSize],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
    })
    this.unpackParamBuffer = device.createBuffer({
      label: 'ECV3 height unpack params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.normalParamBuffer = device.createBuffer({
      label: 'ECV3 height-to-normal params',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })

    const vA = this.workA.createView()

    this.unpackU16BG = device.createBindGroup({
      layout: this.pipelines.unpackU16.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.heightU16Scratch.createView() },
        { binding: 1, resource: vA },
        { binding: 2, resource: { buffer: this.unpackParamBuffer } },
      ],
    })
    this.unpackF32BG = device.createBindGroup({
      layout: this.pipelines.unpackF32.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.heightF32Scratch.createView() },
        { binding: 1, resource: vA },
        { binding: 2, resource: { buffer: this.unpackParamBuffer } },
      ],
    })
    this.toNormalBG = device.createBindGroup({
      layout: this.pipelines.toNormal.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: vA },
        { binding: 1, resource: this.normalScratch.createView() },
        { binding: 2, resource: { buffer: this.normalParamBuffer } },
      ],
    })
  }

  get outputTexture(): GPUTexture {
    return this.normalScratch
  }

  private runTail(encoder: GPUCommandEncoder, { relief, radiusMeters, cols, rows, ty }: HeightNormalParams) {
    const wg = Math.ceil(this.tileSize / 8)
    const totalY = rows * VIRTUAL_TILE_INNER
    const totalX = cols * VIRTUAL_TILE_INNER
    const dLatPerPx = Math.PI / totalY
    const latTopRad = Math.PI * 0.5 - (ty * VIRTUAL_TILE_INNER - VIRTUAL_TILE_GUTTER) * dLatPerPx
    this.normalF32[0] = relief
    this.normalF32[1] = (Math.PI * radiusMeters) / totalY
    this.normalF32[2] = (2 * Math.PI * radiusMeters) / totalX
    this.normalF32[3] = latTopRad
    this.normalF32[4] = dLatPerPx
    this.normalU32[5] = this.tileSize
    this.normalU32[6] = 0
    this.normalU32[7] = 0
    this.device.queue.writeBuffer(this.normalParamBuffer, 0, this.normalData)

    const pn = encoder.beginComputePass({ label: 'ECV3 height-to-normal' })
    pn.setPipeline(this.pipelines.toNormal)
    pn.setBindGroup(0, this.toNormalBG)
    pn.dispatchWorkgroups(wg, wg)
    pn.end()
  }

  /** True 10-bit path: upload native r16uint Y-plane from WebCodecs VideoDecoder. */
  encodeFromHeight10(encoder: GPUCommandEncoder, decoded: DecodedHeight10, params: HeightNormalParams) {
    if (this.destroyed) return
    this.device.queue.writeTexture(
      { texture: this.heightU16Scratch },
      decoded.yPlane,
      { bytesPerRow: decoded.bytesPerRow, rowsPerImage: this.tileSize },
      [this.tileSize, this.tileSize],
    )
    this.unpackF32[0] = params.spanM
    this.unpackF32[1] = 1 / Math.max(1, decoded.maxVal)
    this.unpackU32[2] = this.tileSize
    this.unpackU32[3] = 0
    this.device.queue.writeBuffer(this.unpackParamBuffer, 0, this.unpackData)

    const wg = Math.ceil(this.tileSize / 8)
    const pu = encoder.beginComputePass({ label: 'ECV3 unpack height10' })
    pu.setPipeline(this.pipelines.unpackU16)
    pu.setBindGroup(0, this.unpackU16BG)
    pu.dispatchWorkgroups(wg, wg)
    pu.end()

    this.runTail(encoder, params)
  }

  /** Fallback path when WebCodecs VideoDecoder is unavailable. */
  encodeFromBitmap(encoder: GPUCommandEncoder, heightBitmap: ImageBitmap, params: HeightNormalParams) {
    if (this.destroyed) return
    this.device.queue.copyExternalImageToTexture({ source: heightBitmap }, { texture: this.heightF32Scratch }, [
      this.tileSize,
      this.tileSize,
    ])
    this.unpackF32[0] = params.spanM
    this.unpackF32[1] = 1
    this.unpackU32[2] = this.tileSize
    this.unpackU32[3] = 0
    this.device.queue.writeBuffer(this.unpackParamBuffer, 0, this.unpackData)

    const wg = Math.ceil(this.tileSize / 8)
    const pu = encoder.beginComputePass({ label: 'ECV3 unpack heightBitmap' })
    pu.setPipeline(this.pipelines.unpackF32)
    pu.setBindGroup(0, this.unpackF32BG)
    pu.dispatchWorkgroups(wg, wg)
    pu.end()

    this.runTail(encoder, params)
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.heightU16Scratch.destroy()
    this.heightF32Scratch.destroy()
    this.workA.destroy()
    this.normalScratch.destroy()
    this.unpackParamBuffer.destroy()
    this.normalParamBuffer.destroy()
  }
}
