import { EARTH_AXIS, FOV } from '../shader-test/geometry.ts'
import type { PlanetTerrainRenderer } from './planetTerrain.ts'
import {
  dot,
  length,
  raySphere,
  relativeToEye,
  sceneRay,
  subtract,
  type SolarBodies,
  type SolarFrame,
  type SourceBody,
} from './solarCamera.ts'
import type { SolarPipelines } from './solarPipelines.ts'
import type { BodyId, Vec3 } from './solarSystem.ts'
import { bindSceneBuffers, writeFloat4 } from './solarUniforms.ts'

export const EARTH_EQUATORIAL_KM = EARTH_AXIS / 1000
const tanHalfFov = Math.tan(FOV / 2)
export const ids: readonly BodyId[] = [
  'sun',
  'mercury',
  'venus',
  'earth',
  'moon',
  'mars',
  'jupiter',
  'saturn',
  'uranus',
  'neptune',
]
export const colors: Record<BodyId, Vec3> = {
  sun: [10.0, 9.4, 8.6],
  mercury: [0.17, 0.14, 0.12],
  venus: [0.57, 0.46, 0.27],
  earth: [0.1, 0.19, 0.39],
  moon: [0.18, 0.185, 0.2],
  mars: [0.26, 0.11, 0.052],
  jupiter: [0.62, 0.46, 0.35],
  saturn: [0.59, 0.49, 0.36],
  uranus: [0.24, 0.45, 0.5],
  neptune: [0.18, 0.27, 0.57],
}

export function bodyRadiusCss(bodies: SolarBodies, frame: SolarFrame, id: BodyId, clientHeight: number) {
  const body = bodies[id]
  const radius = id === 'earth' ? EARTH_EQUATORIAL_KM : body.radius
  const distance = Math.max(1e-6, length(subtract(body.center, frame.eye)))
  return ((radius / distance) * Math.max(1, clientHeight)) / (2 * tanHalfFov)
}

export function detailed(bodies: SolarBodies, frame: SolarFrame, id: BodyId, clientHeight: number) {
  // Use CSS-pixel height consistently across moving (DPR 1) and settled (DPR 2) passes
  // so bodies never flip between billboard disks and 3D meshes during progressive settle.
  return bodyRadiusCss(bodies, frame, id, clientHeight) >= 4
}

export function visiblePoint(
  bodies: SolarBodies,
  frame: SolarFrame,
  nx: number,
  ny: number,
  focus: BodyId,
  distance: number,
) {
  const ray = sceneRay(frame, nx, ny)
  return !ids.some(id => {
    if (id === focus) return false
    const body = bodies[id]
    return raySphere(frame.eye, ray, body.center, body.radius) < distance
  })
}

type BillboardView = {
  frame: SolarFrame
  clientHeight: number
  overview?: boolean
  flightTarget?: SourceBody | 'earth'
}

type BodyDistance = { id: BodyId; distSq: number }

function flightGlint(bodies: SolarBodies, frame: SolarFrame, id: BodyId, [x, y, z]: Vec3, clientHeight: number) {
  if (-z <= frame.near) return 0
  const nx = x / (-z * tanHalfFov * frame.aspect)
  const ny = y / (-z * tanHalfFov)
  if (!(Math.abs(nx) < 1 && Math.abs(ny) < 1)) return 0
  const body = bodies[id]
  if (!visiblePoint(bodies, frame, nx, ny, id, length(subtract(body.center, frame.eye)) - body.radius)) return 0
  const radiusCss = (body.radius * Math.max(1, clientHeight)) / (-2 * z * tanHalfFov)
  return Math.max(0, Math.min(1, (3.5 - radiusCss) / 2.5))
}

type BillboardBatch = {
  buffer: GPUBuffer
  group: GPUBindGroup
  ordered: BodyDistance[]
  meshFlags: boolean[]
}

function farthestFirst(a: BodyDistance, b: BodyDistance) {
  return b.distSq - a.distSq
}

export class SolarBillboards {
  private readonly main: BillboardBatch
  private readonly annotations: BillboardBatch
  private readonly bodyData = new Float32Array(ids.length * 12)
  private readonly distances = ids.map(id => ({ id, distSq: 0 }))

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: SolarPipelines,
    view: GPUBuffer,
    annotationView: GPUBuffer,
  ) {
    this.main = this.createBatch(
      'Solar system centers in camera space',
      pipelines.bodyPipeline.getBindGroupLayout(0),
      view,
    )
    this.annotations = this.createBatch(
      'Annotation billboard bodies in camera space',
      pipelines.bodyAnnotationLayout,
      annotationView,
    )
  }

  private createBatch(label: string, layout: GPUBindGroupLayout, view: GPUBuffer): BillboardBatch {
    const buffer = this.device.createBuffer({
      label,
      size: this.bodyData.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
    })
    return {
      buffer,
      group: bindSceneBuffers(this.device, layout, view, buffer),
      ordered: this.distances.slice(),
      meshFlags: new Array(ids.length),
    }
  }

  prepare(
    bodies: SolarBodies,
    terrain: PlanetTerrainRenderer | undefined,
    { frame, clientHeight, overview = false, flightTarget }: BillboardView,
    pixelRatio: number,
    annotation = false,
  ) {
    // Refill in ephemeris order before the stable far-to-near sort.
    const batch = annotation ? this.annotations : this.main
    const { ordered, meshFlags } = batch
    for (let i = 0; i < ids.length; i++) {
      const record = this.distances[i]
      const delta = subtract(bodies[record.id].center, frame.eye)
      record.distSq = dot(delta, delta)
      ordered[i] = record
    }
    ordered.sort(farthestFirst)
    for (let index = 0; index < ordered.length; index++) {
      const { id } = ordered[index]
      const body = bodies[id]
      const mesh =
        (id === 'earth' || ((id === 'moon' || id === 'mars') && Boolean(terrain?.getTerrain(id)))) &&
        detailed(bodies, frame, id, clientHeight)
      meshFlags[index] = mesh
      const color = colors[id]
      const position = relativeToEye(frame, body.center)
      const glint = !mesh && id === flightTarget ? flightGlint(bodies, frame, id, position, clientHeight) : 0
      // Scale CSS disk minimum radius by pixelRatio so billboard disks keep identical CSS size
      // between moving DPR-1 frames and settled DPR-2 passes.
      const minDiskPx = id === 'sun' ? 0 : (overview ? 1.9 : 1 + 2.2 * glint) * pixelRatio
      const offset = index * 12
      writeFloat4(this.bodyData, offset, position[0], position[1], position[2], body.radius)
      writeFloat4(this.bodyData, offset + 4, color[0], color[1], color[2], Number(id === 'sun'))
      writeFloat4(this.bodyData, offset + 8, Number(!mesh), minDiskPx, glint, 0)
    }
    this.device.queue.writeBuffer(batch.buffer, 0, this.bodyData)
    return batch
  }

  draw(pass: GPURenderPassEncoder, annotation = false, includeCoverage = false) {
    const pipeline = annotation
      ? this.pipelines.getBodyAnnotationPipeline(includeCoverage)
      : this.pipelines.bodyPipeline
    const { group, meshFlags } = annotation ? this.annotations : this.main
    let runStart = -1
    const flushBodies = (end: number) => {
      if (runStart < 0) return
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.draw(6, end - runStart, 0, runStart)
      runStart = -1
    }
    for (let i = 0; i < meshFlags.length; i++) {
      if (meshFlags[i]) {
        flushBodies(i)
        continue
      }
      if (runStart < 0) runStart = i
    }
    flushBodies(meshFlags.length)
  }

  destroy() {
    this.main.buffer.destroy()
    this.annotations.buffer.destroy()
  }
}
