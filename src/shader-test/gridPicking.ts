import type { MutableVec3, ReadonlyVec3 } from './vec3.ts'

type PickBlock = {
  x: number
  y: number
  endX: number
  endY: number
  min: MutableVec3
  max: MutableVec3
}
type PickRay = { eye: ReadonlyVec3; direction: ReadonlyVec3 }
type PickTolerances = { pad: number; dirEps: number; detEps: number; edgeEps: number }
type Positions = Float32Array | Float64Array
type PickingGrid = {
  columns: number
  indices: ArrayLike<number>
  positions: Positions
  unitDisp?: Positions
  exaggeration?: number
  blocks: PickBlock[]
}
type GridHit = { triangle: number; u: number; v: number }

function includePoint(min: MutableVec3, max: MutableVec3, x: number, y: number, z: number) {
  if (x < min[0]) min[0] = x
  if (y < min[1]) min[1] = y
  if (z < min[2]) min[2] = z
  if (x > max[0]) max[0] = x
  if (y > max[1]) max[1] = y
  if (z > max[2]) max[2] = z
}

export function buildPickingBlocks(
  positions: Positions,
  columns: number,
  rows: number,
  unitDisp?: Positions,
  maxExaggeration = 0,
) {
  const hasDisp = Boolean(unitDisp && maxExaggeration > 0)
  const buildBlock = (x: number, y: number, endX: number, endY: number): PickBlock => {
    const min: MutableVec3 = [Infinity, Infinity, Infinity]
    const max: MutableVec3 = [-Infinity, -Infinity, -Infinity]
    for (let row = y; row <= endY; row++) {
      for (let col = x; col <= endX; col++) {
        const offset = (row * (columns + 1) + col) * 3
        const px = positions[offset]
        const py = positions[offset + 1]
        const pz = positions[offset + 2]
        includePoint(min, max, px, py, pz)
        if (hasDisp && unitDisp) {
          includePoint(
            min,
            max,
            px + unitDisp[offset] * maxExaggeration,
            py + unitDisp[offset + 1] * maxExaggeration,
            pz + unitDisp[offset + 2] * maxExaggeration,
          )
        }
      }
    }
    return { x, y, endX, endY, min, max }
  }
  const blocks: PickBlock[] = []
  for (let y = 0; y < rows; y += 8) {
    const endY = Math.min(y + 8, rows)
    for (let x = 0; x < columns; x += 8) {
      blocks.push(buildBlock(x, y, Math.min(x + 8, columns), endY))
    }
  }
  return blocks
}

function intersectsAabb(bounds: PickBlock, ray: PickRay, nearest: number, { pad, dirEps }: PickTolerances) {
  const { min: minBound, max: maxBound } = bounds
  const { eye, direction } = ray
  let near = 0,
    far = nearest
  for (let axis = 0; axis < 3; axis++) {
    const min = minBound[axis] - pad,
      max = maxBound[axis] + pad
    if (Math.abs(direction[axis]) < dirEps) {
      if (eye[axis] < min || eye[axis] > max) return false
    } else {
      const a = (min - eye[axis]) / direction[axis],
        b = (max - eye[axis]) / direction[axis]
      near = Math.max(near, Math.min(a, b))
      far = Math.min(far, Math.max(a, b))
      if (near > far) return false
    }
  }
  return true
}

// Scalar Möller–Trumbore. Only Earth needs the hit triangle and barycentric weights.
export function intersectPickingGrid(
  { columns, indices, positions, unitDisp, exaggeration, blocks }: PickingGrid,
  ray: PickRay,
  tolerances: PickTolerances,
  radius = 0,
  reliefFade = 1,
  hit?: GridHit,
) {
  const { detEps, edgeEps } = tolerances
  const [ox, oy, oz] = ray.eye
  const [dx, dy, dz] = ray.direction
  const reliefTaper = (1 - reliefFade) * radius
  const exag = exaggeration ?? 1
  let nearest = Infinity
  for (const block of blocks) {
    if (!intersectsAabb(block, ray, nearest, tolerances)) continue
    for (let row = block.y; row < block.endY; row++) {
      const rowStart = row * columns
      const end = (rowStart + block.endX) * 6
      for (let i = (rowStart + block.x) * 6; i < end; i += 3) {
        const a = indices[i] * 3
        const b = indices[i + 1] * 3
        const c = indices[i + 2] * 3
        let ax = positions[a],
          ay = positions[a + 1],
          az = positions[a + 2]
        let bx = positions[b],
          by = positions[b + 1],
          bz = positions[b + 2]
        let cx = positions[c],
          cy = positions[c + 1],
          cz = positions[c + 2]
        if (unitDisp) {
          ax += unitDisp[a] * exag
          ay += unitDisp[a + 1] * exag
          az += unitDisp[a + 2] * exag
          bx += unitDisp[b] * exag
          by += unitDisp[b + 1] * exag
          bz += unitDisp[b + 2] * exag
          cx += unitDisp[c] * exag
          cy += unitDisp[c + 1] * exag
          cz += unitDisp[c + 2] * exag
        }
        if (reliefTaper > 0) {
          const sa = reliefFade + reliefTaper / Math.hypot(ax, ay, az)
          const sb = reliefFade + reliefTaper / Math.hypot(bx, by, bz)
          const sc = reliefFade + reliefTaper / Math.hypot(cx, cy, cz)
          ax *= sa
          ay *= sa
          az *= sa
          bx *= sb
          by *= sb
          bz *= sb
          cx *= sc
          cy *= sc
          cz *= sc
        }
        const ex = bx - ax,
          ey = by - ay,
          ez = bz - az
        const fx = cx - ax,
          fy = cy - ay,
          fz = cz - az
        const px = dy * fz - dz * fy,
          py = dz * fx - dx * fz,
          pz = dx * fy - dy * fx
        const determinant = ex * px + ey * py + ez * pz
        if (Math.abs(determinant) < detEps) continue
        const sx = ox - ax,
          sy = oy - ay,
          sz = oz - az
        const u = (sx * px + sy * py + sz * pz) / determinant
        if (u < -edgeEps || u > 1 + edgeEps) continue
        const qx = sy * ez - sz * ey,
          qy = sz * ex - sx * ez,
          qz = sx * ey - sy * ex
        const v = (dx * qx + dy * qy + dz * qz) / determinant
        if (v < -edgeEps || u + v > 1 + edgeEps) continue
        const distance = (fx * qx + fy * qy + fz * qz) / determinant
        if (!(distance > 0 && distance < nearest)) continue
        nearest = distance
        if (!hit) continue
        hit.triangle = i
        hit.u = u
        hit.v = v
      }
    }
  }
  return nearest
}
