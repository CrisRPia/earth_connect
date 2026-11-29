import { createUniformBuffer } from '../shader-test/gpu.ts'
import { ORBIT_BATCH_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import { colors, ids } from './solarBodies.ts'
import type { SolarFrame } from './solarCamera.ts'
import type { SolarPipelines } from './solarPipelines.ts'
import { OrbitGeometry } from './solarSceneOrbitGeometry.ts'
import { orbitPolyline, type BodyId, type Vec3 } from './solarSystem.ts'
import { writeFloat4 } from './solarUniforms.ts'

type OrbitTargets = {
  width: number
  height: number
  coverage: GPUTexture
  accumulation: GPUTexture
  coverageView: GPUTextureView
  accumulationView: GPUTextureView
  groups: GPUBindGroup[]
}

export class SolarOrbits {
  private readonly orbitBuffer: GPUBuffer
  private readonly orbitBatchBuffers: GPUBuffer[]
  private readonly orbitBatchScratch = new Float32Array(ORBIT_BATCH_LAYOUT.floatSize)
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
    const batchCount = Math.max(1, Math.ceil(this.orbits.length / 4))
    this.orbitBatchBuffers = Array.from({ length: batchCount }, (_, i) =>
      createUniformBuffer(device, `Orbit batch colors ${i}`, ORBIT_BATCH_LAYOUT.byteSize),
    )
  }

  private ensureTargets(width: number, height: number): OrbitTargets {
    const current = this.targets
    if (current?.width === width && current.height === height) return current
    current?.coverage.destroy()
    current?.accumulation.destroy()
    const coverage = this.device.createTexture({
      label: 'Orbit coverage 4x MSAA',
      size: [width, height],
      format: 'rgba8unorm',
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    })
    const accumulation = this.device.createTexture({
      label: 'Orbit accumulated 4x MSAA',
      size: [width, height],
      format: 'rgba16float',
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    })
    const coverageView = coverage.createView()
    const accumulationView = accumulation.createView()
    const accumLayout = this.pipelines.getOrbitAccumPipeline().getBindGroupLayout(0)
    const groups = this.orbitBatchBuffers.map(buffer =>
      this.device.createBindGroup({
        layout: accumLayout,
        entries: [
          { binding: 0, resource: { buffer } },
          { binding: 1, resource: coverageView },
        ],
      }),
    )
    const targets = { width, height, coverage, accumulation, coverageView, accumulationView, groups }
    this.targets = targets
    return targets
  }

  prepare(
    encoder: GPUCommandEncoder,
    depthView: GPUTextureView,
    width: number,
    height: number,
    frame: SolarFrame,
    pixelRatio: number,
  ): GPUTextureView | null {
    if (!this.orbits.length) return null
    const { coverageView, accumulationView, groups } = this.ensureTargets(width, height)
    const { data, firstVertices, vertexCounts } = this.orbitGeometry
    const size = this.orbitGeometry.write(frame, width, height, pixelRatio)
    if (!size) return null
    this.device.queue.writeBuffer(this.orbitBuffer, 0, data, 0, size)
    const orbitCoveragePipelines = this.pipelines.getOrbitCoveragePipelines()
    const orbitAccumPipeline = this.pipelines.getOrbitAccumPipeline()
    let coverageDepthGroup = this.orbitDepthGroups.get(depthView)
    if (!coverageDepthGroup) {
      coverageDepthGroup = this.device.createBindGroup({
        layout: orbitCoveragePipelines[0].getBindGroupLayout(0),
        entries: [{ binding: 0, resource: depthView }],
      })
      this.orbitDepthGroups.set(depthView, coverageDepthGroup)
    }
    let accumulated = false
    for (let batch = 0; batch < this.orbitBatchBuffers.length; batch++) {
      const firstPath = batch * 4
      const endPath = Math.min(firstPath + 4, this.orbits.length)
      let active = false
      for (let path = firstPath; path < endPath; path++) {
        if (vertexCounts[path]) {
          active = true
          break
        }
      }
      if (!active) continue
      this.orbitBatchScratch.fill(0)
      const covPass = encoder.beginRenderPass({
        label: `Orbit coverage batch ${batch}`,
        colorAttachments: [
          {
            view: coverageView,
            clearValue: [0, 0, 0, 0],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      })
      covPass.setVertexBuffer(0, this.orbitBuffer)
      for (let path = firstPath; path < endPath; path++) {
        const vertexCount = vertexCounts[path]
        if (!vertexCount) continue
        const channel = path - firstPath
        const color = colors[this.orbits[path].id]
        const colorOffset = ORBIT_BATCH_LAYOUT.offsets.colors + channel * 4
        writeFloat4(this.orbitBatchScratch, colorOffset, color[0], color[1], color[2], 0.42)
        covPass.setPipeline(orbitCoveragePipelines[channel])
        covPass.setBindGroup(0, coverageDepthGroup)
        covPass.draw(vertexCount, 1, firstVertices[path], 0)
      }
      covPass.end()
      this.device.queue.writeBuffer(this.orbitBatchBuffers[batch], 0, this.orbitBatchScratch)
      const accumPass = encoder.beginRenderPass({
        label: `Orbit accumulate batch ${batch}`,
        colorAttachments: [
          {
            view: accumulationView,
            clearValue: [0, 0, 0, 0],
            loadOp: accumulated ? 'load' : 'clear',
            storeOp: 'store',
          },
        ],
      })
      accumPass.setPipeline(orbitAccumPipeline)
      accumPass.setBindGroup(0, groups[batch])
      accumPass.draw(3)
      accumPass.end()
      accumulated = true
    }
    return accumulationView
  }

  destroy() {
    this.orbitBuffer.destroy()
    for (const buffer of this.orbitBatchBuffers) buffer.destroy()
    this.targets?.coverage.destroy()
    this.targets?.accumulation.destroy()
  }
}
