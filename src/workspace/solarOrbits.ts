import { createUniformBuffer } from '../shader-test/gpu.ts'
import { ORBIT_BATCH_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import { colors, ids } from './solarBodies.ts'
import type { SolarFrame } from './solarCamera.ts'
import type { SolarPipelines } from './solarPipelines.ts'
import { OrbitGeometry } from './solarSceneOrbitGeometry.ts'
import { orbitPolyline, type BodyId, type Vec3 } from './solarSystem.ts'
import { writeFloat4 } from './solarUniforms.ts'

export type OrbitCoverage = readonly [OrbitBatch, OrbitBatch]

type OrbitBatch = { view: GPUTextureView; colors: GPUBuffer }
type OrbitTargets = {
  width: number
  height: number
  textures: readonly [GPUTexture, GPUTexture]
  batches: OrbitCoverage
}

export class SolarOrbits {
  private readonly orbitBuffer: GPUBuffer
  private readonly orbitBatchBuffers: readonly [GPUBuffer, GPUBuffer]
  private readonly orbitDepthGroups = new WeakMap<GPUTextureView, GPUBindGroup>()
  private readonly orbits: { id: BodyId; vertices: readonly Vec3[] }[]
  private readonly orbitGeometry: OrbitGeometry
  private targets?: OrbitTargets

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: SolarPipelines,
    date: Date,
    customBodies: boolean,
  ) {
    this.orbits = customBodies
      ? []
      : ids.flatMap(id => {
          const vertices = orbitPolyline(id, date)
          return vertices.length > 1 ? [{ id, vertices }] : []
        })
    this.orbitGeometry = new OrbitGeometry(this.orbits)
    this.orbitBuffer = device.createBuffer({
      label: 'Camera-relative orbit ribbons',
      size: this.orbitGeometry.data.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.VERTEX,
    })
    this.orbitBatchBuffers = [this.createBatchColors(0), this.createBatchColors(1)]
  }

  private createBatchColors(batch: number) {
    const buffer = createUniformBuffer(this.device, `Orbit batch colors ${batch}`, ORBIT_BATCH_LAYOUT.byteSize)
    const scratch = new Float32Array(ORBIT_BATCH_LAYOUT.floatSize)
    for (let channel = 0; channel < 4; channel++) {
      const path = this.orbits[batch * 4 + channel]
      if (!path) break
      const color = colors[path.id]
      writeFloat4(scratch, ORBIT_BATCH_LAYOUT.offsets.colors + channel * 4, color[0], color[1], color[2], 0.42)
    }
    this.device.queue.writeBuffer(buffer, 0, scratch)
    return buffer
  }

  private ensureTargets(width: number, height: number) {
    const current = this.targets
    if (current?.width === width && current.height === height) return current
    for (const texture of current?.textures ?? []) texture.destroy()
    const createMask = (batch: number) =>
      this.device.createTexture({
        label: `Orbit coverage batch ${batch} 4x MSAA`,
        size: [width, height],
        format: 'rgba8unorm',
        sampleCount: 4,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      })
    const textures = [createMask(0), createMask(1)] as const
    const batches = [
      { view: textures[0].createView(), colors: this.orbitBatchBuffers[0] },
      { view: textures[1].createView(), colors: this.orbitBatchBuffers[1] },
    ] as const
    return (this.targets = { width, height, textures, batches })
  }

  prepare(
    encoder: GPUCommandEncoder,
    depthView: GPUTextureView,
    width: number,
    height: number,
    frame: SolarFrame,
    pixelRatio: number,
  ): OrbitCoverage | null {
    if (!this.orbits.length) return null
    const { data, firstVertices, vertexCounts } = this.orbitGeometry
    const size = this.orbitGeometry.write(frame, width, height, pixelRatio)
    if (!size) return null
    const { batches } = this.ensureTargets(width, height)
    this.device.queue.writeBuffer(this.orbitBuffer, 0, data, 0, size)
    const orbitCoveragePipelines = this.pipelines.getOrbitCoveragePipelines()
    let coverageDepthGroup = this.orbitDepthGroups.get(depthView)
    if (!coverageDepthGroup) {
      coverageDepthGroup = this.device.createBindGroup({
        layout: orbitCoveragePipelines[0].getBindGroupLayout(0),
        entries: [{ binding: 0, resource: depthView }],
      })
      this.orbitDepthGroups.set(depthView, coverageDepthGroup)
    }
    for (let batch = 0; batch < batches.length; batch++) {
      const firstPath = batch * 4
      const endPath = Math.min(firstPath + 4, this.orbits.length)
      const covPass = encoder.beginRenderPass({
        label: `Orbit coverage batch ${batch}`,
        colorAttachments: [
          {
            view: batches[batch].view,
            clearValue: [0, 0, 0, 0],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      })
      covPass.setVertexBuffer(0, this.orbitBuffer)
      covPass.setBindGroup(0, coverageDepthGroup)
      for (let path = firstPath; path < endPath; path++) {
        const vertexCount = vertexCounts[path]
        if (!vertexCount) continue
        const channel = path - firstPath
        covPass.setPipeline(orbitCoveragePipelines[channel])
        covPass.draw(vertexCount, 1, firstVertices[path], 0)
      }
      covPass.end()
    }
    return batches
  }

  destroy() {
    this.orbitBuffer.destroy()
    for (const buffer of this.orbitBatchBuffers) buffer.destroy()
    for (const texture of this.targets?.textures ?? []) texture.destroy()
  }
}
