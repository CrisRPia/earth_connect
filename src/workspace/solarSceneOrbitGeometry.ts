import { FOV } from '../shader-test/geometry.ts'
import type { SolarFrame } from './solarCamera.ts'
import type { BodyId, Vec3 } from './solarSystem.ts'

type OrbitPath = { id: BodyId; vertices: readonly Vec3[] }
const floatsPerVertex = 12
const floatsPerSegment = 6 * floatsPerVertex
const focalLength = 1 / Math.tan(FOV / 2)

function writeViewPosition(out: [number, number, number], frame: SolarFrame, center: Vec3) {
  const x = center[0] - frame.eye[0]
  const y = center[1] - frame.eye[1]
  const z = center[2] - frame.eye[2]
  out[0] = x * frame.right[0] + y * frame.right[1] + z * frame.right[2]
  out[1] = x * frame.up[0] + y * frame.up[1] + z * frame.up[2]
  out[2] = x * frame.back[0] + y * frame.back[1] + z * frame.back[2]
}

export class OrbitGeometry {
  readonly data: Float32Array<ArrayBuffer>
  readonly firstVertices: Uint32Array
  readonly vertexCounts: Uint32Array
  private readonly paths: readonly OrbitPath[]
  private readonly start: [number, number, number] = [0, 0, 0]
  private readonly end: [number, number, number] = [0, 0, 0]
  private offset = 0
  private width = 0
  private height = 0
  private ndcPerPxX = 0
  private ndcPerPxY = 0
  private halfWidthPx = 0
  private geomPadPx = 0
  private clipMargin = 0
  private t0 = 0
  private t1 = 1
  private axPx = 0
  private ayPx = 0
  private bxPx = 0
  private byPx = 0
  private zA = 0
  private zB = 0

  constructor(paths: readonly OrbitPath[]) {
    this.paths = paths
    // One 6-vertex capsule quad per segment.
    const size = paths.reduce((count, path) => count + (path.vertices.length - 1) * floatsPerSegment, 0)
    this.data = new Float32Array(Math.max(floatsPerVertex, size))
    this.firstVertices = new Uint32Array(paths.length)
    this.vertexCounts = new Uint32Array(paths.length)
  }

  write(frame: SolarFrame, width: number, height: number, pixelRatio: number) {
    this.offset = 0
    this.width = Math.max(1, width)
    this.height = Math.max(1, height)
    this.ndcPerPxX = 2 / this.width
    this.ndcPerPxY = 2 / this.height
    this.halfWidthPx = 0.55 * pixelRatio
    // Include the maximum MSAA sample offset at every DPR.
    this.geomPadPx = this.halfWidthPx + 1.65
    this.clipMargin = this.geomPadPx + 2
    for (let path = 0; path < this.paths.length; path++) {
      const { vertices } = this.paths[path]
      const first = this.offset / floatsPerVertex
      let prev = this.start
      let next = this.end
      writeViewPosition(prev, frame, vertices[0])
      for (let i = 1; i < vertices.length; i++) {
        writeViewPosition(next, frame, vertices[i])
        this.writeSegment(prev, next, frame.near, frame.aspect)
        const swap = prev
        prev = next
        next = swap
      }
      this.firstVertices[path] = first
      this.vertexCounts[path] = this.offset / floatsPerVertex - first
    }
    return this.offset
  }

  private writeSegment(start: Vec3, end: Vec3, near: number, aspect: number) {
    let x0 = start[0]
    let y0 = start[1]
    let z0 = start[2]
    let x1 = end[0]
    let y1 = end[1]
    let z1 = end[2]
    if (z0 >= -near && z1 >= -near) return
    if (z0 >= -near) {
      const t = (-near - z0) / (z1 - z0)
      x0 += (x1 - x0) * t
      y0 += (y1 - y0) * t
      z0 = -near
    } else if (z1 >= -near) {
      const t = (-near - z0) / (z1 - z0)
      x1 = x0 + (x1 - x0) * t
      y1 = y0 + (y1 - y0) * t
      z1 = -near
    }
    const aw0 = -z0
    const bw0 = -z1
    const axPx0 = (((x0 * focalLength) / aspect / aw0) * 0.5 + 0.5) * this.width
    const ayPx0 = (0.5 - ((y0 * focalLength) / aw0) * 0.5) * this.height
    const bxPx0 = (((x1 * focalLength) / aspect / bw0) * 0.5 + 0.5) * this.width
    const byPx0 = (0.5 - ((y1 * focalLength) / bw0) * 0.5) * this.height
    const zA0 = near / aw0
    const zB0 = near / bw0
    // Clip in CPU f64 against the padded viewport to retain f32 precision in the fragment shader.
    const sdx = bxPx0 - axPx0
    const sdy = byPx0 - ayPx0
    const margin = this.clipMargin
    this.t0 = 0
    this.t1 = 1
    if (
      !this.clipEdge(-sdx, axPx0 + margin) ||
      !this.clipEdge(sdx, this.width + margin - axPx0) ||
      !this.clipEdge(-sdy, ayPx0 + margin) ||
      !this.clipEdge(sdy, this.height + margin - ayPx0)
    )
      return
    const t0 = this.t0
    const t1 = this.t1
    this.axPx = axPx0 + sdx * t0
    this.ayPx = ayPx0 + sdy * t0
    this.bxPx = axPx0 + sdx * t1
    this.byPx = ayPx0 + sdy * t1
    this.zA = zA0 + (zB0 - zA0) * t0
    this.zB = zA0 + (zB0 - zA0) * t1
    this.writeQuad(near)
  }

  private clipEdge(p: number, q: number) {
    if (p === 0) return q >= 0
    const r = q / p
    if (p < 0) {
      if (r > this.t1) return false
      if (r > this.t0) this.t0 = r
    } else {
      if (r < this.t0) return false
      if (r < this.t1) this.t1 = r
    }
    return true
  }

  private writeQuad(near: number) {
    const { axPx, ayPx, bxPx, byPx, zA, zB, geomPadPx } = this
    const aw = near / Math.max(1e-30, zA)
    const bw = near / Math.max(1e-30, zB)
    const ax = ((axPx / this.width) * 2 - 1) * aw
    const ay = (1 - (ayPx / this.height) * 2) * aw
    const bx = ((bxPx / this.width) * 2 - 1) * bw
    const by = (1 - (byPx / this.height) * 2) * bw
    // Flip framebuffer Y-down into clip-space Y-up for the tangent and normal.
    const dx = bxPx - axPx
    const dy = ayPx - byPx
    const len = Math.hypot(dx, dy)
    if (len < 1e-4) {
      // An end-on segment uses an axis-aligned quad while retaining both endpoint depths.
      const nearA = zA >= zB
      const cx = nearA ? ax : bx
      const cy = nearA ? ay : by
      const cw = nearA ? aw : bw
      this.writeVertex(cx, cy, cw, -geomPadPx, -geomPadPx)
      this.writeVertex(cx, cy, cw, geomPadPx, -geomPadPx)
      this.writeVertex(cx, cy, cw, -geomPadPx, geomPadPx)
      this.writeVertex(cx, cy, cw, -geomPadPx, geomPadPx)
      this.writeVertex(cx, cy, cw, geomPadPx, -geomPadPx)
      this.writeVertex(cx, cy, cw, geomPadPx, geomPadPx)
      return
    }
    const tx = dx / len
    const ty = dy / len
    const tOx = tx * geomPadPx
    const tOy = ty * geomPadPx
    const nOx = -ty * geomPadPx
    const nOy = tx * geomPadPx
    // Pad the finite capsule in both longitudinal and perpendicular directions.
    // Max blending combines each segment's coverage into the coverage of the visible polyline.
    this.writeVertex(ax, ay, aw, -tOx - nOx, -tOy - nOy)
    this.writeVertex(bx, by, bw, tOx - nOx, tOy - nOy)
    this.writeVertex(ax, ay, aw, -tOx + nOx, -tOy + nOy)
    this.writeVertex(ax, ay, aw, -tOx + nOx, -tOy + nOy)
    this.writeVertex(bx, by, bw, tOx - nOx, tOy - nOy)
    this.writeVertex(bx, by, bw, tOx + nOx, tOy + nOy)
  }

  private writeVertex(cx: number, cy: number, cw: number, oxPx: number, oyPx: number) {
    const { data, offset } = this
    data[offset] = cx + oxPx * this.ndcPerPxX * cw
    data[offset + 1] = cy + oyPx * this.ndcPerPxY * cw
    data[offset + 2] = 0.5 * cw
    data[offset + 3] = cw
    data[offset + 4] = this.axPx
    data[offset + 5] = this.ayPx
    data[offset + 6] = this.zA
    data[offset + 7] = this.halfWidthPx
    data[offset + 8] = this.bxPx
    data[offset + 9] = this.byPx
    data[offset + 10] = this.zB
    data[offset + 11] = 0
    this.offset += floatsPerVertex
  }
}
