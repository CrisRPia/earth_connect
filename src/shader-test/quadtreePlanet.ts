import type { Vec3 } from './geometry.ts'
import { CUBE_INSTANCE_FLOATS, MAX_PATCH_INSTANCES, PATCH_SEGMENTS } from './quadtreePatchMesh.ts'
import {
  exceedsPatchError,
  extractCameraView,
  pixelsPerUnitForSphere,
  probeCellRoughness,
  sphereOutsideFrustum,
} from './quadtreeMetrics.ts'
import { elevationAt, type Terrain } from './terrain.ts'

export type PlanetPatchSelectArgs = {
  matrix: ArrayLike<number>
  eyeKm: readonly [number, number, number]
  width: number
  height: number
  relief: number
  reliefFade: number
  targetErrorPx?: number
}

const CUBE_PYRAMID_LEVELS = 5 // level 0: 1×1 per face ... level 4: 16×16 per face (256×256 effective)
const CUBE_MAX_DEPTH = 5 // up to 32×32 patches/face × 16 = 512×512 per cube face

// Orthonormal cube faces with uAxis × vAxis = +center (CCW outward winding).
const CUBE_FACES: readonly { center: Vec3; u: Vec3; v: Vec3 }[] = [
  { center: [1, 0, 0], u: [0, 0, -1], v: [0, 1, 0] }, // 0: +X
  { center: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0] }, // 1: -X
  { center: [0, 1, 0], u: [1, 0, 0], v: [0, 0, -1] }, // 2: +Y
  { center: [0, -1, 0], u: [1, 0, 0], v: [0, 0, 1] }, // 3: -Y
  { center: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] }, // 4: +Z
  { center: [0, 0, -1], u: [-1, 0, 0], v: [0, 1, 0] }, // 5: -Z
]

function cubeFaceDir(face: number, fx: number, fy: number): Vec3 {
  const f = CUBE_FACES[face]
  const tx = Math.tan(fx * (Math.PI * 0.25))
  const ty = Math.tan(fy * (Math.PI * 0.25))
  const x = f.center[0] + f.u[0] * tx + f.v[0] * ty
  const y = f.center[1] + f.u[1] * tx + f.v[1] * ty
  const z = f.center[2] + f.u[2] * tx + f.v[2] * ty
  const inv = 1 / Math.hypot(x, y, z)
  return [x * inv, y * inv, z * inv]
}

type CubeRoughnessLevel = {
  dim: number
  /** Max elevation deviation from bilinear corners (km, at relief = 1). */
  roughnessKm: Float32Array
  /** Max elevation (km, at relief = 1). */
  maxElevKm: Float32Array
  /** Min elevation (km, at relief = 1). */
  minElevKm: Float32Array
}

function cubePatchHalfCone(face: number, fx0: number, fy0: number, size: number, dMid: Vec3) {
  // Compute tight bounding sphere radius from the 4 corners + radial thickness
  const c00 = cubeFaceDir(face, fx0, fy0)
  const c10 = cubeFaceDir(face, fx0 + size, fy0)
  const c01 = cubeFaceDir(face, fx0, fy0 + size)
  const c11 = cubeFaceDir(face, fx0 + size, fy0 + size)
  const minDot = Math.min(
    dMid[0] * c00[0] + dMid[1] * c00[1] + dMid[2] * c00[2],
    dMid[0] * c10[0] + dMid[1] * c10[1] + dMid[2] * c10[2],
    dMid[0] * c01[0] + dMid[1] * c01[1] + dMid[2] * c01[2],
    dMid[0] * c11[0] + dMid[1] * c11[1] + dMid[2] * c11[2],
  )
  return Math.acos(Math.max(-1, Math.min(1, minDot)))
}

export class PlanetCubeQuadtree {
  // levels[face][level]
  private readonly levels: CubeRoughnessLevel[][]
  readonly radiusKm: number
  readonly demHeight: number
  readonly maxDemMip: number

  private constructor(levels: CubeRoughnessLevel[][], radiusKm: number, demHeight: number, demWidth: number) {
    this.levels = levels
    this.radiusKm = radiusKm
    this.demHeight = demHeight
    this.maxDemMip = Math.max(0, Math.floor(Math.log2(Math.max(demWidth, demHeight))))
  }

  static fromTerrain(terrain: Terrain, radiusKm: number): PlanetCubeQuadtree {
    const leafLevel = CUBE_PYRAMID_LEVELS - 1
    const leafDim = 1 << leafLevel // 16
    const allLevels: CubeRoughnessLevel[][] = []

    const sampleElevKm = (dir: Vec3) => {
      const lon = Math.atan2(dir[0], dir[2])
      const lat = Math.atan2(dir[1], Math.hypot(dir[0], dir[2]))
      return elevationAt(terrain, lon, lat) * 0.001
    }

    const cellSpan = 2 / leafDim
    for (let face = 0; face < 6; face++) {
      const leafRough = new Float32Array(leafDim * leafDim)
      const leafMax = new Float32Array(leafDim * leafDim)
      const leafMin = new Float32Array(leafDim * leafDim)

      for (let ry = 0; ry < leafDim; ry++) {
        const fy0 = -1 + ry * cellSpan
        for (let rx = 0; rx < leafDim; rx++) {
          const fx0 = -1 + rx * cellSpan
          const { roughness, maxH, minH } = probeCellRoughness((tx, ty) =>
            sampleElevKm(cubeFaceDir(face, fx0 + cellSpan * tx, fy0 + cellSpan * ty)),
          )
          const idx = ry * leafDim + rx
          leafRough[idx] = roughness
          leafMax[idx] = maxH
          leafMin[idx] = minH
        }
      }

      const faceLevels: CubeRoughnessLevel[] = new Array(CUBE_PYRAMID_LEVELS)
      faceLevels[leafLevel] = { dim: leafDim, roughnessKm: leafRough, maxElevKm: leafMax, minElevKm: leafMin }

      for (let l = leafLevel - 1; l >= 0; l--) {
        const child = faceLevels[l + 1]
        const dim = 1 << l
        const roughnessKm = new Float32Array(dim * dim)
        const maxElevKm = new Float32Array(dim * dim)
        const minElevKm = new Float32Array(dim * dim)
        for (let r = 0; r < dim; r++) {
          const cr = r * 2
          for (let c = 0; c < dim; c++) {
            const cc = c * 2
            const i00 = cr * child.dim + cc
            const i10 = i00 + 1
            const i01 = (cr + 1) * child.dim + cc
            const i11 = i01 + 1
            const maxH = Math.max(
              child.maxElevKm[i00],
              child.maxElevKm[i10],
              child.maxElevKm[i01],
              child.maxElevKm[i11],
            )
            const minH = Math.min(
              child.minElevKm[i00],
              child.minElevKm[i10],
              child.minElevKm[i01],
              child.minElevKm[i11],
            )
            const childR = Math.max(
              child.roughnessKm[i00],
              child.roughnessKm[i10],
              child.roughnessKm[i01],
              child.roughnessKm[i11],
            )
            const idx = r * dim + c
            maxElevKm[idx] = maxH
            minElevKm[idx] = minH
            roughnessKm[idx] = Math.max(childR, (maxH - minH) * 0.35)
          }
        }
        faceLevels[l] = { dim, roughnessKm, maxElevKm, minElevKm }
      }
      allLevels.push(faceLevels)
    }

    return new PlanetCubeQuadtree(allLevels, radiusKm, terrain.height, terrain.width)
  }

  /**
   * Select visible cube-sphere patches into `out`
   * (6 words per patch: fx0, fy0, size, face [u32], demMip, skirtDepthKm).
   */
  selectPatches(
    out: Float32Array,
    { matrix, eyeKm, width, height, relief, reliefFade, targetErrorPx = 0.75 }: PlanetPatchSelectArgs,
  ): number {
    const outU32 = new Uint32Array(out.buffer, out.byteOffset, out.length)
    const view = extractCameraView(matrix, width, height)
    const eyeDist = Math.hypot(eyeKm[0], eyeKm[1], eyeKm[2])
    const invEye = eyeDist > 1e-6 ? 1 / eyeDist : 0
    const eyeDirX = eyeKm[0] * invEye
    const eyeDirY = eyeKm[1] * invEye
    const eyeDirZ = eyeKm[2] * invEye
    const effRelief = relief * reliefFade
    const rMinSphere = Math.max(1, this.radiusKm - 15 * Math.max(1, effRelief))
    const useHorizon = eyeDist > this.radiusKm * 1.005
    const baseHorizonAngle = useHorizon ? Math.acos(Math.min(1, rMinSphere / eyeDist)) : Math.PI

    let count = 0
    // Reserve one slot per unvisited visible node (starting with all 6 cube faces) so an
    // early face can never exhaust MAX_PATCH_INSTANCES and drop later visible terrain.
    let reserved = 6
    const emit = (face: number, fx0: number, fy0: number, size: number, roughKm: number, curvatureErrKm: number) => {
      if (count >= MAX_PATCH_INSTANCES) return
      const angularSpan = size * (Math.PI * 0.25)
      const texelsPerVert = ((angularSpan / Math.PI) * this.demHeight) / PATCH_SEGMENTS
      // Keep DEM mip sharp (<= 1.0) so crater rims and ridges retain full 3D exaggeration.
      const demMip = Math.max(0, Math.min(Math.min(this.maxDemMip, 1.0), Math.log2(Math.max(1, texelsPerVert)) - 2.5))
      const skirtDepthKm = Math.max(
        curvatureErrKm * 4.5 + roughKm * effRelief * 1.5,
        this.radiusKm * angularSpan * 0.008,
      )
      const o = count * CUBE_INSTANCE_FLOATS
      out[o] = fx0
      out[o + 1] = fy0
      out[o + 2] = size
      outU32[o + 3] = face
      out[o + 4] = demMip
      out[o + 5] = skirtDepthKm
      count++
    }

    const visit = (face: number, depth: number, ix: number, iy: number) => {
      const size = 2 / (1 << depth)
      const fx0 = -1 + ix * size
      const fy0 = -1 + iy * size
      const lvlIdx = Math.min(depth, CUBE_PYRAMID_LEVELS - 1)
      const shift = depth - lvlIdx
      const lvl = this.levels[face][lvlIdx]
      const cellIdx = (iy >> shift) * lvl.dim + (ix >> shift)
      const roughKm = lvl.roughnessKm[cellIdx] * (shift > 0 ? Math.pow(0.55, shift) : 1)
      const maxElevKm = lvl.maxElevKm[cellIdx] * effRelief
      const minElevKm = lvl.minElevKm[cellIdx] * effRelief
      const rMid = this.radiusKm + (maxElevKm + minElevKm) * 0.5
      const rTop = this.radiusKm + Math.max(0, maxElevKm)

      const fxMid = fx0 + size * 0.5
      const fyMid = fy0 + size * 0.5
      const dMid = cubeFaceDir(face, fxMid, fyMid)
      const cx = dMid[0] * rMid
      const cy = dMid[1] * rMid
      const cz = dMid[2] * rMid

      const halfCone = cubePatchHalfCone(face, fx0, fy0, size, dMid)
      const chordRadius = 2 * rTop * Math.sin(halfCone * 0.5)
      const radialPad = Math.max(Math.abs(maxElevKm - minElevKm) * 0.5, this.radiusKm * (1 - Math.cos(halfCone)))
      const radius = chordRadius + radialPad + 2.0

      // 1. Frustum cull
      if (sphereOutsideFrustum(view, cx, cy, cz, radius)) {
        reserved--
        return
      }

      // 2. Horizon cone cull
      if (useHorizon) {
        const elevHorizon = Math.acos(Math.min(1, rMinSphere / Math.max(rMinSphere, rTop)))
        const maxVisAngle = Math.min(Math.PI, baseHorizonAngle + elevHorizon + halfCone + 0.05)
        const cosDot = dMid[0] * eyeDirX + dMid[1] * eyeDirY + dMid[2] * eyeDirZ
        if (cosDot < Math.cos(maxVisAngle)) {
          reserved--
          return
        }
      }

      // 3. Projected screen-space geometric error (curvature + full terrain roughness).
      const pxPerKm = pixelsPerUnitForSphere(view, cx, cy, cz, radius)
      const angularSpan = size * (Math.PI * 0.25)
      const curvatureErrKm = this.radiusKm * (1 - Math.cos(angularSpan / (2 * PATCH_SEGMENTS)))
      const reliefErrKm = roughKm * effRelief * (depth < 3 ? 1.0 : 0.55)
      const screenErrorPx = (curvatureErrKm + reliefErrKm) * pxPerKm
      const cellPx = ((this.radiusKm * angularSpan) / PATCH_SEGMENTS) * pxPerKm

      const shouldSplit =
        depth < CUBE_MAX_DEPTH &&
        reserved + 3 <= MAX_PATCH_INSTANCES &&
        exceedsPatchError(cellPx, screenErrorPx, targetErrorPx)

      if (!shouldSplit) {
        emit(face, fx0, fy0, size, roughKm, curvatureErrKm)
        return
      }

      reserved += 3
      const cx2 = ix * 2
      const cy2 = iy * 2
      visit(face, depth + 1, cx2, cy2)
      visit(face, depth + 1, cx2 + 1, cy2)
      visit(face, depth + 1, cx2, cy2 + 1)
      visit(face, depth + 1, cx2 + 1, cy2 + 1)
    }

    for (let face = 0; face < 6; face++) {
      visit(face, 0, 0, 0)
    }
    return count
  }
}
