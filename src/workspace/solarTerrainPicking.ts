import { intersectsAabb } from '../shader-test/geometry.ts'
import type { PlanetPickingMesh } from './planetTerrainMesh.ts'
import type { Vec3 } from './solarSystem.ts'

// Ray/triangle intersection on the CPU picking mesh (including smooth radial relief taper
// across [SMALL_PLANET_CSS_PX, 65] CSS px), accelerated by 8x8-cell blocks.
export function pickTerrain(
  { columns, indices, positions, blocks, radius }: PlanetPickingMesh,
  eye: Vec3,
  ray: Vec3,
  reliefFade = 1,
) {
  const [ox, oy, oz] = eye,
    [dx, dy, dz] = ray
  const tapered = reliefFade < 1
  const pickRay = { eye, direction: ray }
  const tolerances = { pad: (tapered ? 80 : 0) + 1e-6, dirEps: 1e-12 }
  let nearest = Infinity
  for (const block of blocks) {
    if (!intersectsAabb(block, pickRay, nearest, tolerances)) continue
    for (let row = block.y; row < block.endY; row++) {
      const rowStart = row * columns
      const end = (rowStart + block.endX) * 6
      for (let i = (rowStart + block.x) * 6; i < end; i += 3) {
        const a = indices[i] * 3,
          b = indices[i + 1] * 3,
          c = indices[i + 2] * 3
        let ax = positions[a],
          ay = positions[a + 1],
          az = positions[a + 2]
        let bx = positions[b],
          by = positions[b + 1],
          bz = positions[b + 2]
        let cx = positions[c],
          cy = positions[c + 1],
          cz = positions[c + 2]
        if (tapered) {
          const sa = reliefFade + (1 - reliefFade) * (radius / Math.hypot(ax, ay, az))
          const sb = reliefFade + (1 - reliefFade) * (radius / Math.hypot(bx, by, bz))
          const sc = reliefFade + (1 - reliefFade) * (radius / Math.hypot(cx, cy, cz))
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
        if (Math.abs(determinant) < 1e-8) continue
        const sx = ox - ax,
          sy = oy - ay,
          sz = oz - az
        const u = (sx * px + sy * py + sz * pz) / determinant
        if (u < -1e-8 || u > 1 + 1e-8) continue
        const qx = sy * ez - sz * ey,
          qy = sz * ex - sx * ez,
          qz = sx * ey - sy * ex
        const v = (dx * qx + dy * qy + dz * qz) / determinant
        if (v < -1e-8 || u + v > 1 + 1e-8) continue
        const distance = (fx * qx + fy * qy + fz * qz) / determinant
        if (distance > 0 && distance < nearest) nearest = distance
      }
    }
  }
  return nearest
}
