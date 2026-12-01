import { checkedGpu } from '../earth-score/gpu.ts'
import { transcodeSrgbTextureToBc7Gpu } from './bc7-gpu.ts'
import { createDeviceCache, raceAbort } from './gpuCache.ts'
import { isGpuFrameGuarded } from './gpuWorkScheduler.ts'
import { getPipelineCompileQueue, type DeferredComputePipeline } from './pipeline-queue.ts'
import fullscreenWgsl from './shaders/fullscreen.wgsl?raw'
import mipBlitWgsl from './shaders/mip-blit.wgsl?raw'

export { createAsyncDeviceCache, createDeviceCache, getCachedResource, raceAbort } from './gpuCache.ts'

export function createUniformBuffer(device: GPUDevice, label: string, size: number) {
  return device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
}

export function createSolidTexture(
  device: GPUDevice,
  label: string,
  format: GPUTextureFormat,
  pixel: ArrayBufferView<ArrayBuffer>,
) {
  const texture = device.createTexture({
    label,
    size: [1, 1],
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  })
  try {
    device.queue.writeTexture({ texture }, pixel, {}, [1, 1])
    return texture
  } catch (error) {
    texture.destroy()
    throw error
  }
}

export function joinWgsl(...parts: string[]) {
  return parts.join('\n')
}

// WebGPU owns resource lifetime explicitly; uploads never read numeric data
// through canvas or image color conversion.
export async function shaderModule(device: GPUDevice, label: string, code: string) {
  const module = device.createShaderModule({ label, code })
  const info = await module.getCompilationInfo()
  const errors = info.messages.filter(message => message.type === 'error')
  if (errors.length)
    throw new Error(
      `${label}: ${errors.map(message => `${message.lineNum}:${message.linePos} ${message.message}`).join('\n')}`,
    )
  return module
}

export function uploadBuffer(
  device: GPUDevice,
  label: string,
  data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>,
  usage: GPUBufferUsageFlags,
) {
  const size = Math.ceil(data.byteLength / 4) * 4
  const buffer = device.createBuffer({ label, size, usage, mappedAtCreation: true })
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
  buffer.unmap()
  return buffer
}

function waitForQueue(queue: GPUQueue, signal?: AbortSignal) {
  return raceAbort(queue.onSubmittedWorkDone(), signal)
}

const GUARDED_UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024

// Stream large texture mip levels in bounded strips, flushing the GPU queue
// between strips so Dawn reuses a single small IPC shared-memory slab instead
// of growing its MappedMemoryManager pool to tens/hundreds of MiB.
export async function writeTextureChunkedAsync(
  queue: GPUQueue,
  target: { texture: GPUTexture; mipLevel: number; width: number; height: number; bytesPerPixel: number },
  data: ArrayBufferView<ArrayBuffer>,
  options?: { signal?: AbortSignal; maxChunkBytes?: number },
) {
  const { texture, mipLevel, width, height, bytesPerPixel } = target
  const requestedBytes = options?.maxChunkBytes ?? 32 * 1024 * 1024
  const maxChunkBytes = isGpuFrameGuarded() ? Math.min(requestedBytes, GUARDED_UPLOAD_CHUNK_BYTES) : requestedBytes
  const signal = options?.signal
  const bytesPerRow = width * bytesPerPixel
  const rowsPerChunk = Math.max(1, Math.floor(maxChunkBytes / bytesPerRow))
  if (height <= rowsPerChunk) {
    queue.writeTexture({ texture, mipLevel }, data, { bytesPerRow }, [width, height])
    if (data.byteLength >= maxChunkBytes / 2) await waitForQueue(queue, signal)
    return
  }
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  for (let y = 0; y < height; y += rowsPerChunk) {
    signal?.throwIfAborted()
    const rows = Math.min(rowsPerChunk, height - y)
    const slice = bytes.subarray(y * bytesPerRow, (y + rows) * bytesPerRow)
    queue.writeTexture({ texture, mipLevel, origin: [0, y, 0] }, slice, { bytesPerRow }, [width, rows])
    await waitForQueue(queue, signal)
  }
}

export async function uploadPackedMipTexture(
  device: GPUDevice,
  label: string,
  format: 'rg32float' | 'rg8unorm',
  levels: readonly { width: number; height: number; data: ArrayBufferView<ArrayBuffer> }[],
  signal: AbortSignal,
) {
  signal.throwIfAborted()
  const texture = device.createTexture({
    label,
    size: [levels[0].width, levels[0].height],
    mipLevelCount: levels.length,
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  })
  const bytesPerPixel = format === 'rg32float' ? 8 : 2
  try {
    for (const [mipLevel, { width, height, data }] of levels.entries()) {
      signal.throwIfAborted()
      await writeTextureChunkedAsync(device.queue, { texture, mipLevel, width, height, bytesPerPixel }, data, {
        signal,
      })
    }
    signal.throwIfAborted()
    return texture
  } catch (error) {
    texture.destroy()
    throw error
  }
}

// Stream large ImageBitmaps in bounded row strips, flushing the GPU queue
// between strips so Dawn never retains a 128 MiB IPC shared-memory pool.
export async function copyExternalImageChunked(
  queue: GPUQueue,
  source: ImageBitmap,
  texture: GPUTexture,
  signal?: AbortSignal,
  maxChunkBytes = 32 * 1024 * 1024,
) {
  const effectiveBytes = isGpuFrameGuarded() ? Math.min(maxChunkBytes, GUARDED_UPLOAD_CHUNK_BYTES) : maxChunkBytes
  const bytesPerRow = source.width * 4
  const rowsPerChunk = Math.max(1, Math.floor(effectiveBytes / bytesPerRow))
  if (source.height <= rowsPerChunk) {
    queue.copyExternalImageToTexture({ source }, { texture }, [source.width, source.height])
    if (source.width * source.height * 4 >= effectiveBytes / 2) await waitForQueue(queue, signal)
    return
  }
  for (let y = 0; y < source.height; y += rowsPerChunk) {
    signal?.throwIfAborted()
    const rows = Math.min(rowsPerChunk, source.height - y)
    queue.copyExternalImageToTexture({ source, origin: [0, y] }, { texture, origin: [0, y, 0] }, [source.width, rows])
    await waitForQueue(queue, signal)
  }
}

const mipBlitShader = joinWgsl(fullscreenWgsl, mipBlitWgsl)

type DeviceMipCache = {
  module: GPUShaderModule
  pipelines: Map<GPUTextureFormat, GPURenderPipeline>
  samplers: Map<GPUAddressMode, GPUSampler>
}

const mipResources = createDeviceCache<DeviceMipCache>(device => ({
  module: device.createShaderModule({ label: 'Bilinear mipmap generator', code: mipBlitShader }),
  pipelines: new Map(),
  samplers: new Map(),
}))

function getMipResources(device: GPUDevice, format: GPUTextureFormat, addressModeU: GPUAddressMode) {
  const cache = mipResources(device)
  let pipeline = cache.pipelines.get(format)
  if (!pipeline) {
    pipeline = device.createRenderPipeline({
      label: `Bilinear mipmaps (${format})`,
      layout: 'auto',
      vertex: { module: cache.module, entryPoint: 'screenVertex' },
      fragment: { module: cache.module, entryPoint: 'mipFragment', targets: [{ format }] },
    })
    cache.pipelines.set(format, pipeline)
  }
  let sampler = cache.samplers.get(addressModeU)
  if (!sampler) {
    sampler = device.createSampler({
      addressModeU,
      addressModeV: 'clamp-to-edge',
      minFilter: 'linear',
      magFilter: 'linear',
    })
    cache.samplers.set(addressModeU, sampler)
  }
  return { pipeline, sampler }
}

/**
 * Generate bilinear image mipmaps on the GPU for one or more 2D / 2D-array texture layers.
 * Numeric elevation/score textures retain their own averaging/max rules and never use this helper.
 */
export function generateMipmaps(
  device: GPUDevice,
  texture: GPUTexture,
  {
    layers = [0],
    mipLevelCount = texture.mipLevelCount,
    addressModeU = 'clamp-to-edge',
    label = 'Generate mipmaps',
    encoder,
  }: {
    layers?: readonly number[]
    mipLevelCount?: number
    addressModeU?: GPUAddressMode
    label?: string
    encoder?: GPUCommandEncoder
  } = {},
) {
  if (mipLevelCount <= 1) return
  const { pipeline, sampler } = getMipResources(device, texture.format, addressModeU)
  const ownEncoder = !encoder
  const cmd = encoder ?? device.createCommandEncoder({ label })
  const isArray = texture.depthOrArrayLayers > 1
  for (const layer of layers) {
    for (let mip = 1; mip < mipLevelCount; mip++) {
      const viewDesc = (baseMipLevel: number): GPUTextureViewDescriptor =>
        isArray
          ? { dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel, mipLevelCount: 1 }
          : { baseMipLevel, mipLevelCount: 1 }
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: texture.createView(viewDesc(mip - 1)) },
          { binding: 1, resource: sampler },
        ],
      })
      const pass = cmd.beginRenderPass({
        colorAttachments: [{ view: texture.createView(viewDesc(mip)), loadOp: 'clear', storeOp: 'store' }],
      })
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.draw(3)
      pass.end()
    }
  }
  if (ownEncoder) device.queue.submit([cmd.finish()])
}

const TILE_MIPS_WGSL = /* wgsl */ `
override SRGB: bool = false;

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var mip1: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var mip2: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var mip3: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var mip4: texture_storage_2d<rgba8unorm, write>;

// Disjoint regions hold each quantized mip, matching the old intermediate RGBA8 render targets.
var<workgroup> reduced: array<u32, 1344>;

fn toLinear(color: vec4f) -> vec4f {
  if (!SRGB) { return color; }
  let rgb = select(color.rgb / 12.92, pow((color.rgb + 0.055) / 1.055, vec3f(2.4)), color.rgb > vec3f(0.04045));
  return vec4f(rgb, color.a);
}

fn toEncoded(color: vec4f) -> vec4f {
  if (!SRGB) { return color; }
  let rgb = select(color.rgb * 12.92, pow(color.rgb, vec3f(1.0 / 2.4)) * 1.055 - 0.055, color.rgb > vec3f(0.0031308));
  return vec4f(rgb, color.a);
}

fn average(a: vec4f, b: vec4f, c: vec4f, d: vec4f) -> vec4f {
  let top = mix(toLinear(a), toLinear(b), 0.5);
  let bottom = mix(toLinear(c), toLinear(d), 0.5);
  return toEncoded(mix(top, bottom, 0.5));
}

fn reduceShared(offset: u32, stride: u32, pos: vec2u) -> vec4f {
  let i = offset + 2u * (pos.y * stride + pos.x);
  return average(
    unpack4x8unorm(reduced[i]), unpack4x8unorm(reduced[i + 1u]),
    unpack4x8unorm(reduced[i + stride]), unpack4x8unorm(reduced[i + stride + 1u]),
  );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  for (var i = lane; i < 1024u; i += 64u) {
    let local = vec2u(i % 32u, i / 32u);
    let dest = group.xy * 32u + local;
    let src = vec2i(dest * 2u);
    let color = average(
      textureLoad(source, src, 0), textureLoad(source, src + vec2i(1, 0), 0),
      textureLoad(source, src + vec2i(0, 1), 0), textureLoad(source, src + vec2i(1, 1), 0),
    );
    let packed = pack4x8unorm(color);
    reduced[i] = packed;
    textureStore(mip1, dest, unpack4x8unorm(packed));
  }
  workgroupBarrier();
  for (var i = lane; i < 256u; i += 64u) {
    let local = vec2u(i % 16u, i / 16u);
    let packed = pack4x8unorm(reduceShared(0u, 32u, local));
    reduced[1024u + i] = packed;
    textureStore(mip2, group.xy * 16u + local, unpack4x8unorm(packed));
  }
  workgroupBarrier();
  let local = vec2u(lane % 8u, lane / 8u);
  let packed = pack4x8unorm(reduceShared(1024u, 16u, local));
  reduced[1280u + lane] = packed;
  textureStore(mip3, group.xy * 8u + local, unpack4x8unorm(packed));
  workgroupBarrier();
  if (lane < 16u) {
    let pos = vec2u(lane % 4u, lane / 4u);
    textureStore(mip4, group.xy * 4u + pos, reduceShared(1280u, 8u, pos));
  }
}
`

const tileMipResources = createDeviceCache(device => {
  const module = device.createShaderModule({ label: 'ECV3 four-level mipmap downsample', code: TILE_MIPS_WGSL })
  const pipelines = new Map<boolean, DeferredComputePipeline>()
  return { module, pipelines }
})

export function tileMipView(texture: GPUTexture, layer: number, mip = 0): GPUTextureView {
  return texture.createView({
    dimension: '2d',
    baseArrayLayer: layer,
    arrayLayerCount: 1,
    baseMipLevel: mip,
    mipLevelCount: 1,
  })
}

export function warmTileMipPipeline(device: GPUDevice, srgb: boolean) {
  const { module, pipelines } = tileMipResources(device)
  let handle = pipelines.get(srgb)
  if (!handle) {
    handle = getPipelineCompileQueue(device).registerCompute(19, () => ({
      label: srgb ? 'ECV3 sRGB mipmap downsample' : 'ECV3 linear mipmap downsample',
      layout: 'auto',
      compute: { module, entryPoint: 'main', constants: { SRGB: Number(srgb) } },
    }))
    pipelines.set(srgb, handle)
  }
  return handle
}

/** Generate the four ECV3 mip levels independently in aligned 64x64 source patches. */
export function generateTileMipmaps(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  texture: GPUTexture,
  layer: number,
  srgb: boolean,
) {
  const pipeline = warmTileMipPipeline(device, srgb).get()
  const bindings = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [0, 1, 2, 3, 4].map(mip => ({ binding: mip, resource: tileMipView(texture, layer, mip) })),
  })
  const pass = encoder.beginComputePass({ label: 'ECV3 tile mipmaps' })
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, bindings)
  pass.dispatchWorkgroups(texture.width / 64, texture.height / 64)
  pass.end()
}

export type SrgbTextureLoadOptions = {
  label: string
  mipLabel?: string
  downloadErrorMessage?: string
  maxWidth?: number
  addressModeU?: GPUAddressMode
  validateGpu?: boolean
  createStepLabel?: string
  uploadStepLabel?: string
  bc7?: boolean
}

/**
 * Fetch an image, decode without color-space conversion, upload into a mipmapped
 * texture in bounded strips, and generate GPU mipmaps. When the device supports
 * `texture-compression-bc`, transcodes on the GPU into `bc7-rgba-unorm-srgb`
 * (~7–56 ms, 4× less VRAM, zero CPU readback or disk bloat).
 * Destroys the texture on any error or abort; callers own lifetime on success.
 */
export async function loadSrgbMipmappedTexture(
  device: GPUDevice,
  url: string,
  signal: AbortSignal,
  options: SrgbTextureLoadOptions,
): Promise<GPUTexture> {
  const useBc7 = options.bc7 !== false && device.features.has('texture-compression-bc')

  const response = await fetch(url, { signal })
  if (!response.ok) {
    throw new Error(options.downloadErrorMessage ?? `${options.label} download failed (${response.status}).`)
  }
  const blob = await response.blob()
  const bitmap = await createImageBitmap(
    blob,
    options.maxWidth
      ? {
          colorSpaceConversion: 'none',
          resizeWidth: options.maxWidth,
          resizeHeight: options.maxWidth >> 1,
          resizeQuality: 'high',
        }
      : { colorSpaceConversion: 'none' },
  )
  let texture: GPUTexture | undefined
  try {
    signal.throwIfAborted()
    const createTexture = () => {
      texture = device.createTexture({
        label: options.label,
        size: [bitmap.width, bitmap.height],
        mipLevelCount: Math.floor(Math.log2(Math.max(bitmap.width, bitmap.height))) + 1,
        format: 'rgba8unorm-srgb',
        viewFormats: useBc7 ? ['rgba8unorm'] : [],
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
      })
      return texture
    }
    const created = options.validateGpu
      ? await checkedGpu(device, createTexture, options.createStepLabel ?? `Creating ${options.label}`)
      : createTexture()
    signal.throwIfAborted()
    await copyExternalImageChunked(device.queue, bitmap, created, signal)
    signal.throwIfAborted()
    const buildMips = () => {
      generateMipmaps(device, created, {
        label: options.mipLabel ?? `${options.label} mipmaps`,
        addressModeU: options.addressModeU,
      })
      return created
    }
    const finished = options.validateGpu
      ? await checkedGpu(device, buildMips, options.uploadStepLabel ?? `Uploading ${options.label}`)
      : buildMips()
    signal.throwIfAborted()
    if (useBc7) {
      const bc7Texture = await transcodeSrgbTextureToBc7Gpu(device, finished, options.label, signal)
      finished.destroy()
      texture = bc7Texture
      return bc7Texture
    }
    return finished
  } catch (error) {
    texture?.destroy()
    throw error
  } finally {
    bitmap.close()
  }
}
