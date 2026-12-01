import { computeBc7Layout, computeBc7StripPlan, type Bc7MipLayout, type Bc7StripPlan } from './bc7Layout.ts'
import { createDeviceCache } from './gpuCache.ts'
import { getGpuWorkScheduler } from './gpuWorkScheduler.ts'
import { getPipelineCompileQueue } from './pipeline-queue.ts'
import bc7EncodeWgsl from './shaders/bc7-encode.wgsl?raw'

export { BC7_TARGET_STRIP_BLOCKS, computeBc7Layout, computeBc7StripPlan } from './bc7Layout.ts'
export type { Bc7MipLayout, Bc7MipLevel, Bc7Strip, Bc7StripPlan, Bc7StripUnit } from './bc7Layout.ts'

type TileLayer = { texture: GPUTexture; layer: number }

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

function createStripParamBuffer(device: GPUDevice, plan: Bc7StripPlan, uniformStride: number, label: string) {
  const paramBuffer = device.createBuffer({
    label: `${label} BC7 encode params`,
    size: Math.max(1, plan.totalStrips) * uniformStride,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  })
  const paramWords = new Uint32Array(paramBuffer.getMappedRange())
  const strideWords = uniformStride >> 2
  for (const unit of plan.units) {
    for (const strip of unit.strips) {
      const o = strip.paramIndex * strideWords
      paramWords[o] = strip.mip.width
      paramWords[o + 1] = strip.mip.height
      paramWords[o + 2] = strip.mip.blocksX
      paramWords[o + 3] = strip.mip.blocksY
      paramWords[o + 4] = strip.mip.rowStrideBlocks
      paramWords[o + 5] = strip.localOffsetBlocks
      paramWords[o + 6] = strip.startBlockY
      paramWords[o + 7] = strip.stripBlocksY
    }
  }
  paramBuffer.unmap()
  return paramBuffer
}

function destroyScratchAfterQueue(device: GPUDevice, buffers: readonly GPUBuffer[]) {
  const cleanup = () => {
    for (const buffer of buffers) buffer.destroy()
  }
  const fence = device.queue.onSubmittedWorkDone?.()
  if (!fence) {
    cleanup()
    return
  }
  void fence.catch(() => undefined).finally(cleanup)
}

/**
 * Encode all mip levels of an `rgba8unorm-srgb` texture (created with `viewFormats: ['rgba8unorm']`)
 * into a new `bc7-rgba-unorm-srgb` texture completely on the GPU (zero CPU readback).
 *
 * Splits large mips into horizontal ~4 MiB strips scheduled through `GpuWorkScheduler` so
 * foreground animations and render frames stay smooth while full-speed bursts run when idle.
 */
export async function transcodeSrgbTextureToBc7Gpu(
  device: GPUDevice,
  srcTexture: GPUTexture,
  label: string,
  signal?: AbortSignal,
): Promise<GPUTexture> {
  signal?.throwIfAborted()
  const width = srcTexture.width
  const height = srcTexture.height
  const mipCount = srcTexture.mipLevelCount
  const plan = computeBc7StripPlan(width, height, mipCount)
  const pipeline = getBc7Pipeline(device)
  const uniformStride = Math.max(256, device.limits.minUniformBufferOffsetAlignment)

  const paramBuffer = createStripParamBuffer(device, plan, uniformStride, label)
  const blockBuffer = device.createBuffer({
    label: `${label} BC7 encoded blocks`,
    size: plan.maxUnitBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  })
  const bc7Texture = device.createTexture({
    label: `${label} (BC7)`,
    size: [width, height],
    mipLevelCount: mipCount,
    format: 'bc7-rgba-unorm-srgb',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
  })

  const bindGroupLayout = pipeline.getBindGroupLayout(0)
  const srcViews = plan.layout.mips.map(m =>
    srcTexture.createView({ format: 'rgba8unorm', baseMipLevel: m.mip, mipLevelCount: 1 }),
  )

  try {
    await getGpuWorkScheduler(device).runUnits({
      priority: 'boot',
      count: plan.units.length,
      signal,
      run(unitIndex, batch) {
        const unit = plan.units[unitIndex]
        const encoder = batch.getEncoder()
        const pass = encoder.beginComputePass({ label: `${label} BC7 Mode 6 strip ${unitIndex}` })
        pass.setPipeline(pipeline)
        for (const strip of unit.strips) {
          const bindGroup = device.createBindGroup({
            layout: bindGroupLayout,
            entries: [
              { binding: 0, resource: srcViews[strip.mip.mip] },
              { binding: 1, resource: { buffer: paramBuffer, offset: strip.paramIndex * uniformStride, size: 32 } },
              { binding: 2, resource: { buffer: blockBuffer } },
            ],
          })
          pass.setBindGroup(0, bindGroup)
          pass.dispatchWorkgroups(Math.ceil(strip.mip.blocksX / 8), Math.ceil(strip.stripBlocksY / 8))
        }
        pass.end()
        for (const strip of unit.strips) {
          encoder.copyBufferToTexture(
            {
              buffer: blockBuffer,
              offset: strip.localOffsetBytes,
              bytesPerRow: strip.mip.bytesPerRow,
              rowsPerImage: strip.stripBlocksY,
            },
            { texture: bc7Texture, mipLevel: strip.mip.mip, origin: [0, strip.startBlockY * 4] },
            [strip.mip.blocksX * 4, strip.stripBlocksY * 4],
          )
        }
        return true
      },
    })
    paramBuffer.destroy()
    blockBuffer.destroy()
    return bc7Texture
  } catch (error) {
    bc7Texture.destroy()
    destroyScratchAfterQueue(device, [paramBuffer, blockBuffer])
    throw error
  }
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
