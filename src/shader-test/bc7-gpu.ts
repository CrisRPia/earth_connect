import { createDeviceCache } from './gpuCache.ts'
import { getPipelineCompileQueue } from './pipeline-queue.ts'
import bc7EncodeWgsl from './shaders/bc7-encode.wgsl?raw'

type TileLayer = { texture: GPUTexture; layer: number }

type Bc7MipLevel = {
  mip: number
  width: number
  height: number
  blocksX: number
  blocksY: number
  rowStrideBlocks: number
  bytesPerRow: number
  offsetBlocks: number
  offsetBytes: number
  byteLength: number
}

type Bc7MipLayout = {
  width: number
  height: number
  mipCount: number
  totalBlocks: number
  totalBytes: number
  mips: Bc7MipLevel[]
}

const bc7Pipelines = createDeviceCache(device => {
  const queue = getPipelineCompileQueue(device)
  const module = device.createShaderModule({ label: 'BC7 Mode 6 compute encoder', code: bc7EncodeWgsl })
  const register = (grayscale: boolean) =>
    queue.registerCompute(grayscale ? 18 : 15, () => ({
      label: grayscale ? 'Grayscale BC7 Mode 6 compute pipeline' : 'BC7 Mode 6 compute pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'encodeBc7Mode6', constants: { IS_GRAYSCALE: Number(grayscale) } },
    }))
  return { color: register(false), registerGrayscale: () => register(true) }
})

const grayscalePipeline = createDeviceCache(device => bc7Pipelines(device).registerGrayscale())

export function warmBc7Pipeline(device: GPUDevice, grayscale = false) {
  return grayscale ? grayscalePipeline(device) : bc7Pipelines(device).color
}

function getBc7Pipeline(device: GPUDevice, grayscale = false): GPUComputePipeline {
  return warmBc7Pipeline(device, grayscale).get()
}

export function computeBc7Layout(width: number, height: number, mipCount: number): Bc7MipLayout {
  const mips: Bc7MipLevel[] = []
  let offsetBlocks = 0
  for (let mip = 0; mip < mipCount; mip++) {
    const mw = Math.max(1, width >> mip)
    const mh = Math.max(1, height >> mip)
    const blocksX = Math.ceil(mw / 4)
    const blocksY = Math.ceil(mh / 4)
    // Align row stride to 16 BC7 blocks (256 bytes) so copyBufferToTexture works for every mip.
    const rowStrideBlocks = Math.ceil(blocksX / 16) * 16
    const bytesPerRow = rowStrideBlocks * 16
    const mipBlocks = rowStrideBlocks * blocksY
    mips.push({
      mip,
      width: mw,
      height: mh,
      blocksX,
      blocksY,
      rowStrideBlocks,
      bytesPerRow,
      offsetBlocks,
      offsetBytes: offsetBlocks * 16,
      byteLength: mipBlocks * 16,
    })
    offsetBlocks += mipBlocks
  }
  return {
    width,
    height,
    mipCount,
    totalBlocks: offsetBlocks,
    totalBytes: offsetBlocks * 16,
    mips,
  }
}

/**
 * Encode all mip levels of an `rgba8unorm-srgb` texture (created with `viewFormats: ['rgba8unorm']`)
 * into a new `bc7-rgba-unorm-srgb` texture completely on the GPU (~7–56 ms, zero CPU readback).
 */
export function transcodeSrgbTextureToBc7Gpu(device: GPUDevice, srcTexture: GPUTexture, label: string): GPUTexture {
  const width = srcTexture.width
  const height = srcTexture.height
  const mipCount = srcTexture.mipLevelCount
  const layout = computeBc7Layout(width, height, mipCount)
  const pipeline = getBc7Pipeline(device)

  const uniformStride = Math.max(256, device.limits.minUniformBufferOffsetAlignment)
  const paramBuffer = device.createBuffer({
    label: `${label} BC7 encode params`,
    size: mipCount * uniformStride,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  })
  const paramWords = new Uint32Array(paramBuffer.getMappedRange())
  const strideWords = uniformStride >> 2
  for (const m of layout.mips) {
    const o = m.mip * strideWords
    paramWords[o] = m.width
    paramWords[o + 1] = m.height
    paramWords[o + 2] = m.blocksX
    paramWords[o + 3] = m.blocksY
    paramWords[o + 4] = m.rowStrideBlocks
    paramWords[o + 5] = m.offsetBlocks
  }
  paramBuffer.unmap()

  const blockBuffer = device.createBuffer({
    label: `${label} BC7 encoded blocks`,
    size: layout.totalBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  })

  const bc7Texture = device.createTexture({
    label: `${label} (BC7)`,
    size: [width, height],
    mipLevelCount: mipCount,
    format: 'bc7-rgba-unorm-srgb',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
  })

  try {
    const encoder = device.createCommandEncoder({ label: `${label} GPU BC7 transcode` })
    const pass = encoder.beginComputePass({ label: `${label} BC7 Mode 6` })
    pass.setPipeline(pipeline)
    for (const m of layout.mips) {
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          {
            binding: 0,
            resource: srcTexture.createView({ format: 'rgba8unorm', baseMipLevel: m.mip, mipLevelCount: 1 }),
          },
          { binding: 1, resource: { buffer: paramBuffer, offset: m.mip * uniformStride, size: 32 } },
          { binding: 2, resource: { buffer: blockBuffer } },
        ],
      })
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(Math.ceil(m.blocksX / 8), Math.ceil(m.blocksY / 8))
    }
    pass.end()

    for (const m of layout.mips) {
      encoder.copyBufferToTexture(
        { buffer: blockBuffer, offset: m.offsetBytes, bytesPerRow: m.bytesPerRow, rowsPerImage: m.blocksY },
        { texture: bc7Texture, mipLevel: m.mip },
        [m.blocksX * 4, m.blocksY * 4],
      )
    }

    device.queue.submit([encoder.finish()])
  } catch (error) {
    paramBuffer.destroy()
    blockBuffer.destroy()
    bc7Texture.destroy()
    throw error
  }

  void device.queue
    .onSubmittedWorkDone()
    .catch(() => undefined)
    .finally(() => {
      paramBuffer.destroy()
      blockBuffer.destroy()
    })

  return bc7Texture
}

/**
 * Reusable BC7 Mode 6 encoder with one block buffer shared across sequential passes.
 */
export class Bc7TileEncoder {
  private readonly device: GPUDevice
  private readonly layout: Bc7MipLayout
  private readonly paramBuffer: GPUBuffer
  private readonly blockBuffer: GPUBuffer
  private readonly uniformStride: number
  private readonly bindGroups = new WeakMap<GPUTexture, Map<number, GPUBindGroup[]>>()
  private destroyed = false

  constructor(device: GPUDevice, tileSize: number, mipCount: number) {
    this.device = device
    this.layout = computeBc7Layout(tileSize, tileSize, mipCount)
    const uniformStride = (this.uniformStride = Math.max(256, device.limits.minUniformBufferOffsetAlignment))
    this.paramBuffer = device.createBuffer({
      label: 'BC7 tile encode params',
      size: mipCount * uniformStride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    })
    const paramWords = new Uint32Array(this.paramBuffer.getMappedRange())
    const strideWords = uniformStride >> 2
    for (const m of this.layout.mips) {
      const o = m.mip * strideWords
      paramWords[o] = m.width
      paramWords[o + 1] = m.height
      paramWords[o + 2] = m.blocksX
      paramWords[o + 3] = m.blocksY
      paramWords[o + 4] = m.rowStrideBlocks
      paramWords[o + 5] = m.offsetBlocks
    }
    this.paramBuffer.unmap()

    this.blockBuffer = device.createBuffer({
      label: 'BC7 tile encode blocks',
      size: this.layout.totalBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
  }

  private groups(source: TileLayer, grayscale: boolean, pipeline: GPUComputePipeline) {
    const { texture, layer } = source
    let byLayer = this.bindGroups.get(texture)
    if (!byLayer) {
      byLayer = new Map()
      this.bindGroups.set(texture, byLayer)
    }
    const key = layer * 2 + Number(grayscale)
    let groups = byLayer.get(key)
    if (!groups) {
      groups = this.layout.mips.map(m =>
        this.device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            {
              binding: 0,
              resource: texture.createView({
                dimension: '2d',
                baseArrayLayer: layer,
                arrayLayerCount: 1,
                baseMipLevel: m.mip,
                mipLevelCount: 1,
              }),
            },
            { binding: 1, resource: { buffer: this.paramBuffer, offset: m.mip * this.uniformStride, size: 32 } },
            { binding: 2, resource: { buffer: this.blockBuffer } },
          ],
        }),
      )
      byLayer.set(key, groups)
    }
    return groups
  }

  encodeIntoArrayLayer(encoder: GPUCommandEncoder, source: TileLayer, dest: TileLayer, grayscale = false) {
    if (this.destroyed) return
    const pipeline = getBc7Pipeline(this.device, grayscale)
    const groups = this.groups(source, grayscale, pipeline)
    const pass = encoder.beginComputePass({ label: 'BC7 virtual tile encode' })
    pass.setPipeline(pipeline)
    for (let i = 0; i < this.layout.mips.length; i++) {
      const m = this.layout.mips[i]
      pass.setBindGroup(0, groups[i])
      pass.dispatchWorkgroups(Math.ceil(m.blocksX / 8), Math.ceil(m.blocksY / 8))
    }
    pass.end()
    for (const m of this.layout.mips) {
      encoder.copyBufferToTexture(
        { buffer: this.blockBuffer, offset: m.offsetBytes, bytesPerRow: m.bytesPerRow, rowsPerImage: m.blocksY },
        { texture: dest.texture, mipLevel: m.mip, origin: [0, 0, dest.layer] },
        [m.blocksX * 4, m.blocksY * 4, 1],
      )
    }
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.paramBuffer.destroy()
    this.blockBuffer.destroy()
  }
}
