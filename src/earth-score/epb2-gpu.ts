import { epb2UnpackWgsl } from './epb2-unpack-wgsl.ts'
import { BLOCK_SIZE } from './manifest.ts'

export const EPB1_MAGIC = 0x31425045
export const EPB2_MAGIC = 0x32425045
export const EPB2_HEADER_BYTES = 64

type Epb2Pipelines = {
  layout: GPUBindGroupLayout
  undelta: GPUComputePipeline
  undoCrossCol: GPUComputePipeline
  scanLocal: GPUComputePipeline
  scanGroups: GPUComputePipeline
  writeDescriptors: GPUComputePipeline
  pack: GPUComputePipeline
}

const pipelineCache = new WeakMap<GPUDevice, Epb2Pipelines>()

function getPipelines(device: GPUDevice): Epb2Pipelines {
  let cached = pipelineCache.get(device)
  if (!cached) {
    const module = device.createShaderModule({ label: 'EPB2 GPU unpacker', code: epb2UnpackWgsl })
    const layout = device.createBindGroupLayout({
      label: 'EPB2 unpack bind group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    })
    const pipelineLayout = device.createPipelineLayout({
      label: 'EPB2 unpack pipeline layout',
      bindGroupLayouts: [layout],
    })
    const make = (entryPoint: string) =>
      device.createComputePipeline({
        label: `EPB2 ${entryPoint}`,
        layout: pipelineLayout,
        compute: { module, entryPoint },
      })
    cached = {
      layout,
      undelta: make('undeltaBlocks'),
      undoCrossCol: make('undoCrossCol'),
      scanLocal: make('scanLocal'),
      scanGroups: make('scanGroups'),
      writeDescriptors: make('writeDescriptors'),
      pack: make('packEpb1'),
    }
    pipelineCache.set(device, cached)
  }
  return cached
}

export class Epb2GpuUnpacker {
  private readonly device: GPUDevice
  private readonly pipelines: Epb2Pipelines
  private readonly paramsBuffer: GPUBuffer
  private readonly retiredBuffers: GPUBuffer[] = []
  private srcBuffer: GPUBuffer
  private readonly scratchBuffer: GPUBuffer
  private readonly blockConfigsBuffer: GPUBuffer
  private readonly blockWordCountsBuffer: GPUBuffer
  private readonly blockOffsetsBuffer: GPUBuffer
  private readonly groupSumsBuffer: GPUBuffer
  private destroyed = false

  private readonly maxRows: number
  private readonly maxFields: number

  constructor(device: GPUDevice, maxRows: number, maxFields: number) {
    this.device = device
    this.maxRows = maxRows
    this.maxFields = maxFields
    this.pipelines = getPipelines(device)
    this.paramsBuffer = device.createBuffer({
      label: 'EPB2 unpack params',
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const maxTotalBlocks = maxFields * Math.ceil(maxRows / BLOCK_SIZE)
    const maxGroups = Math.ceil(maxTotalBlocks / 256)
    const scratch = (label: string, size: number) => device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE })
    const blockBytes = Math.max(256, Math.ceil(maxTotalBlocks / 1024) * 1024) * 4
    const pairBytes = maxFields * ((maxRows + 1) >> 1) * 4
    this.scratchBuffer = scratch('EPB2 u16 scratch', Math.ceil(pairBytes / 4096) * 4096)
    this.blockConfigsBuffer = scratch('EPB2 block configs', blockBytes)
    this.blockWordCountsBuffer = scratch('EPB2 block word counts', blockBytes)
    this.blockOffsetsBuffer = scratch('EPB2 block offsets', blockBytes)
    this.groupSumsBuffer = scratch('EPB2 group sums', Math.max(16, Math.ceil(maxGroups / 64) * 64) * 4)
    // Reserve escape headroom so typical chunks reuse this buffer.
    this.srcBuffer = this.allocateSource(EPB2_HEADER_BYTES + Math.ceil(maxFields * maxRows * 1.3) + maxTotalBlocks * 4)
  }

  private allocateSource(bytes: number) {
    return this.device.createBuffer({
      label: 'EPB2 source scratch',
      size: Math.ceil(bytes / 4096) * 4096,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
  }

  /**
   * Unpack an EPB2 buffer (header + lo + hi + blockEscapeOffsets) straight into `outEpb1`
   * on the GPU in a single submitted command buffer.
   */
  unpackToBuffer(epb2Buffer: ArrayBuffer, outEpb1: GPUBuffer) {
    if (this.destroyed) throw new Error('EPB2 GPU unpacker was destroyed.')
    const header = new Uint32Array(epb2Buffer, 0, 16)
    if (header[0] !== EPB2_MAGIC) throw new Error('Invalid EPB2 magic.')
    const blockSize = header[1]
    const rows = header[2]
    const fields = header[3]
    const flags = header[5]
    const loBytes = header[6]
    const escapeCount = header[7]
    if (blockSize !== BLOCK_SIZE) throw new Error(`Unsupported EPB2 block size ${blockSize}.`)

    if (rows > this.maxRows || fields > this.maxFields) throw new Error('EPB2 chunk exceeds unpacker capacity.')

    const blocks = Math.ceil(rows / BLOCK_SIZE)
    const totalBlocks = fields * blocks
    const numGroups = Math.ceil(totalBlocks / 256)
    const fieldStridePairs = (rows + 1) >> 1

    const loAlignedBytes = (loBytes + 3) & ~3
    const hiAlignedBytes = (escapeCount * 2 + 3) & ~3
    const loWordOffset = EPB2_HEADER_BYTES >> 2
    const hiWordOffset = loWordOffset + (loAlignedBytes >> 2)
    const escWordOffset = hiWordOffset + (hiAlignedBytes >> 2)
    const payloadBytes = (escWordOffset + totalBlocks) * 4
    if (epb2Buffer.byteLength < payloadBytes) {
      throw new Error('Truncated EPB2 buffer.')
    }

    if (payloadBytes > this.srcBuffer.size) {
      const next = this.allocateSource(payloadBytes)
      this.retiredBuffers.push(this.srcBuffer)
      this.srcBuffer = next
    }
    const { srcBuffer, scratchBuffer, blockConfigsBuffer, blockWordCountsBuffer, blockOffsetsBuffer, groupSumsBuffer } =
      this

    const params = new Uint32Array(20)
    params[0] = rows
    params[1] = fields
    params[2] = blocks
    params[3] = totalBlocks
    params[4] = fieldStridePairs
    params[5] = loWordOffset
    params[6] = hiWordOffset
    params[7] = escWordOffset
    params[8] = flags
    params[9] = numGroups
    for (let i = 0; i < 8; i++) params[10 + i] = header[8 + i]
    params[18] = escapeCount

    const device = this.device
    device.queue.writeBuffer(this.paramsBuffer, 0, params)
    device.queue.writeBuffer(srcBuffer, 0, epb2Buffer, 0, payloadBytes)

    const bindGroup = device.createBindGroup({
      label: 'EPB2 unpack bind group',
      layout: this.pipelines.layout,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: srcBuffer } },
        { binding: 2, resource: { buffer: scratchBuffer } },
        { binding: 3, resource: { buffer: blockConfigsBuffer } },
        { binding: 4, resource: { buffer: blockWordCountsBuffer } },
        { binding: 5, resource: { buffer: blockOffsetsBuffer } },
        { binding: 6, resource: { buffer: groupSumsBuffer } },
        { binding: 7, resource: { buffer: outEpb1 } },
      ],
    })

    const encoder = device.createCommandEncoder({ label: 'EPB2 -> EPB1 GPU unpack' })
    const pass = encoder.beginComputePass({ label: 'EPB2 unpack passes' })
    pass.setBindGroup(0, bindGroup)

    pass.setPipeline(this.pipelines.undelta)
    pass.dispatchWorkgroups(blocks, fields, 1)

    if ((flags & 1) !== 0) {
      pass.setPipeline(this.pipelines.undoCrossCol)
      pass.dispatchWorkgroups(blocks, 1, 1)
    }

    pass.setPipeline(this.pipelines.scanLocal)
    pass.dispatchWorkgroups(numGroups, 1, 1)
    pass.setPipeline(this.pipelines.scanGroups)
    pass.dispatchWorkgroups(1, 1, 1)
    pass.setPipeline(this.pipelines.writeDescriptors)
    pass.dispatchWorkgroups(numGroups, 1, 1)

    pass.setPipeline(this.pipelines.pack)
    pass.dispatchWorkgroups(blocks, fields, 1)

    pass.end()
    device.queue.submit([encoder.finish()])
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.paramsBuffer.destroy()
    this.srcBuffer.destroy()
    this.scratchBuffer.destroy()
    this.blockConfigsBuffer.destroy()
    this.blockWordCountsBuffer.destroy()
    this.blockOffsetsBuffer.destroy()
    this.groupSumsBuffer.destroy()
    for (const buf of this.retiredBuffers) buf.destroy()
    this.retiredBuffers.length = 0
  }
}
