import { EARTH_AXIS, EARTH_E2, EARTH_FLATTENING, equalEarthProject, type Vec3 } from './geometry.ts'
import { EARTH_INSTANCE_FLOATS, MAX_PATCH_INSTANCES, PATCH_SEGMENTS } from './quadtreePatchMesh.ts'
import {
  exceedsPatchError,
  extractCameraView,
  pixelsPerUnitForSphere,
  probeCellRoughness,
  sphereOutsideFrustum,
} from './quadtreeMetrics.ts'
import { elevationAt, type Terrain } from './terrain.ts'

export type EarthPatchSelectArgs = {
  matrix: ArrayLike<number>
  eye: readonly [number, number, number]
  width: number
  height: number
  morph: number
  activeRelief: number
  targetErrorPx?: number
}

const EARTH_PYRAMID_LEVELS = 5 // level 0: 4×2 ... level 4: 64×32
const EARTH_ROOT_COLS = 4
const EARTH_ROOT_ROWS = 2
const EARTH_MAX_DEPTH = 7 // up to 512×256 patches × 16 = 8192×4096 effective vertices (depth 7 only at extreme close-up)

type EarthRoughnessLevel = {
  cols: number
  rows: number
  /** Max elevation deviation from bilinear corners (metres, land clamped >= 0). */
  roughness: Float32Array
  /** Max positive elevation in metres (0 over pure ocean). */
  maxElev: Float32Array
}

type EarthPatchPoint = (u: number, v: number, hUnit: number) => Vec3

function createEarthPatchEvaluator(morph: number, isFlat: boolean, isGlobe: boolean): EarthPatchPoint {
  return (u, v, hUnit) => {
    const lon = (u - 0.5) * 2 * Math.PI
    const lat = (v - 0.5) * Math.PI
    if (isFlat) {
      const [px, py] = equalEarthProject(lon, lat)
      return [px, py, hUnit]
    }
    const sinLat = Math.sin(lat)
    const cosLat = Math.abs(lat) >= Math.PI / 2 - 1e-7 ? 0 : Math.cos(lat)
    const n = 1 / Math.sqrt(1 - EARTH_E2 * sinLat * sinLat)
    const nx = cosLat * Math.sin(lon)
    const ny = sinLat
    const nz = cosLat * Math.cos(lon)
    const sx = (n + hUnit) * nx
    const sy = (n * (1 - EARTH_E2) + hUnit) * ny
    const sz = (n + hUnit) * nz
    if (isGlobe) return [sx, sy, sz]
    const [px, py] = equalEarthProject(lon, lat)
    const im = 1 - morph
    return [px * im + sx * morph, py * im + sy * morph, hUnit * im + sz * morph]
  }
}

type EarthPatchBounds = {
  cx: number
  cy: number
  cz: number
  maxHUnit: number
  depth: number
}

function earthPatchRadius(
  evalPoint: EarthPatchPoint,
  u0: number,
  v0: number,
  du: number,
  dv: number,
  bounds: EarthPatchBounds,
) {
  const { cx, cy, cz, maxHUnit, depth } = bounds
  // Bounding sphere from center + 4 corners (plus 4 edge midpoints at coarse depth 0-1).
  const p00 = evalPoint(u0, v0, 0)
  const p10 = evalPoint(u0 + du, v0, 0)
  const p01 = evalPoint(u0, v0 + dv, 0)
  const p11 = evalPoint(u0 + du, v0 + dv, 0)
  let r2 = Math.max(
    (p00[0] - cx) ** 2 + (p00[1] - cy) ** 2 + (p00[2] - cz) ** 2,
    (p10[0] - cx) ** 2 + (p10[1] - cy) ** 2 + (p10[2] - cz) ** 2,
    (p01[0] - cx) ** 2 + (p01[1] - cy) ** 2 + (p01[2] - cz) ** 2,
    (p11[0] - cx) ** 2 + (p11[1] - cy) ** 2 + (p11[2] - cz) ** 2,
  )
  if (depth <= 1) {
    const pm0 = evalPoint(u0 + du * 0.5, v0, maxHUnit)
    const pm1 = evalPoint(u0 + du * 0.5, v0 + dv, maxHUnit)
    const p0m = evalPoint(u0, v0 + dv * 0.5, maxHUnit)
    const p1m = evalPoint(u0 + du, v0 + dv * 0.5, maxHUnit)
    r2 = Math.max(
      r2,
      (pm0[0] - cx) ** 2 + (pm0[1] - cy) ** 2 + (pm0[2] - cz) ** 2,
      (pm1[0] - cx) ** 2 + (pm1[1] - cy) ** 2 + (pm1[2] - cz) ** 2,
      (p0m[0] - cx) ** 2 + (p0m[1] - cy) ** 2 + (p0m[2] - cz) ** 2,
      (p1m[0] - cx) ** 2 + (p1m[1] - cy) ** 2 + (p1m[2] - cz) ** 2,
    )
  }
  return Math.sqrt(r2) + maxHUnit + 0.004
}

function earthPatchLongitudeArc(du: number, v0: number, dv: number) {
  const lat0 = (v0 - 0.5) * Math.PI
  const lat1 = (v0 + dv - 0.5) * Math.PI
  const latClosestEq = lat0 <= 0 && lat1 >= 0 ? 0 : Math.min(Math.abs(lat0), Math.abs(lat1))
  const cosLatMax = Math.cos(latClosestEq)
  return du * 2 * Math.PI * cosLatMax
}

function outsideEarthHorizon(
  bounds: EarthPatchBounds,
  eyeDirection: Vec3,
  arcU: number,
  arcV: number,
  baseHorizonAngle: number,
) {
  const { cx, cy, cz, maxHUnit } = bounds
  const cLen = Math.hypot(cx, cy, cz)
  if (!(cLen > 1e-6)) return false
  const halfCone = Math.min(Math.PI * 0.5, Math.hypot(arcU, arcV) * 0.55)
  const elevHorizon = Math.acos(Math.min(1, (1 - EARTH_FLATTENING) / (1 + maxHUnit + 0.002)))
  const maxVisAngle = Math.min(Math.PI, baseHorizonAngle + elevHorizon + halfCone + 0.05)
  const cosDot = (cx * eyeDirection[0] + cy * eyeDirection[1] + cz * eyeDirection[2]) / cLen
  return cosDot < Math.cos(maxVisAngle)
}

export class EarthQuadtree {
  private readonly levels: EarthRoughnessLevel[]
  private readonly patchBounds: EarthPatchBounds = { cx: 0, cy: 0, cz: 0, maxHUnit: 0, depth: 0 }
  private readonly eyeDirection: Vec3 = [0, 0, 0]
  readonly demWidth: number
  readonly demHeight: number
  readonly maxDemMip: number

  private constructor(levels: EarthRoughnessLevel[], demWidth: number, demHeight: number) {
    this.levels = levels
    this.demWidth = demWidth
    this.demHeight = demHeight
    this.maxDemMip = Math.max(0, Math.floor(Math.log2(Math.max(demWidth, demHeight))))
  }

  static createFlat(): EarthQuadtree {
    const levels: EarthRoughnessLevel[] = []
    for (let l = 0; l < EARTH_PYRAMID_LEVELS; l++) {
      const cols = EARTH_ROOT_COLS << l
      const rows = EARTH_ROOT_ROWS << l
      levels.push({
        cols,
        rows,
        roughness: new Float32Array(cols * rows),
        maxElev: new Float32Array(cols * rows),
      })
    }
    return new EarthQuadtree(levels, 4096, 2048)
  }

  static fromTerrain(terrain: Terrain): EarthQuadtree {
    const leafLevel = EARTH_PYRAMID_LEVELS - 1
    const leafCols = EARTH_ROOT_COLS << leafLevel // 64
    const leafRows = EARTH_ROOT_ROWS << leafLevel // 32
    const leafRough = new Float32Array(leafCols * leafRows)
    const leafMax = new Float32Array(leafCols * leafRows)

    const sampleLand = (u: number, v: number) => {
      const lon = (u - 0.5) * 2 * Math.PI
      const lat = (v - 0.5) * Math.PI
      const h = elevationAt(terrain, lon, lat)
      return h > 0 ? h : 0
    }

    // Compute actual DEM roughness (deviation from bilinear corner plane) on a 5×5 probe per leaf.
    const du = 1 / leafCols
    const dv = 1 / leafRows
    for (let row = 0; row < leafRows; row++) {
      const v0 = row * dv
      for (let col = 0; col < leafCols; col++) {
        const u0 = col * du
        const { roughness, maxH } = probeCellRoughness((fx, fy) => sampleLand(u0 + du * fx, v0 + dv * fy))
        const idx = row * leafCols + col
        leafRough[idx] = roughness
        leafMax[idx] = maxH
      }
    }

    const levels: EarthRoughnessLevel[] = new Array(EARTH_PYRAMID_LEVELS)
    levels[leafLevel] = { cols: leafCols, rows: leafRows, roughness: leafRough, maxElev: leafMax }

    // Propagate bottom-up; coarser nodes also capture inter-child elevation range.
    for (let l = leafLevel - 1; l >= 0; l--) {
      const child = levels[l + 1]
      const cols = EARTH_ROOT_COLS << l
      const rows = EARTH_ROOT_ROWS << l
      const roughness = new Float32Array(cols * rows)
      const maxElev = new Float32Array(cols * rows)
      for (let r = 0; r < rows; r++) {
        const cr = r * 2
        for (let c = 0; c < cols; c++) {
          const cc = c * 2
          const i00 = cr * child.cols + cc
          const i10 = i00 + 1
          const i01 = (cr + 1) * child.cols + cc
          const i11 = i01 + 1
          const m00 = child.maxElev[i00]
          const m10 = child.maxElev[i10]
          const m01 = child.maxElev[i01]
          const m11 = child.maxElev[i11]
          const maxH = Math.max(m00, m10, m01, m11)
          const minH = Math.min(m00, m10, m01, m11)
          const childR = Math.max(
            child.roughness[i00],
            child.roughness[i10],
            child.roughness[i01],
            child.roughness[i11],
          )
          const idx = r * cols + c
          maxElev[idx] = maxH
          roughness[idx] = Math.max(childR, (maxH - minH) * 0.5)
        }
      }
      levels[l] = { cols, rows, roughness, maxElev }
    }

    return new EarthQuadtree(levels, terrain.width, terrain.height)
  }

  private lookupMetrics(u0: number, v0: number, du: number, dv: number) {
    // Pick pyramid level whose cell size best matches min(du, dv)
    const span = Math.max(du, dv)
    const idealLevel = Math.round(Math.log2(0.5 / Math.max(1e-6, span)))
    const lvlIdx = Math.max(0, Math.min(EARTH_PYRAMID_LEVELS - 1, idealLevel))
    const lvl = this.levels[lvlIdx]
    const c0 = Math.max(0, Math.min(lvl.cols - 1, Math.floor(u0 * lvl.cols)))
    const c1 = Math.max(c0, Math.min(lvl.cols - 1, Math.ceil((u0 + du) * lvl.cols) - 1))
    const r0 = Math.max(0, Math.min(lvl.rows - 1, Math.floor(v0 * lvl.rows)))
    const r1 = Math.max(r0, Math.min(lvl.rows - 1, Math.ceil((v0 + dv) * lvl.rows) - 1))
    let rough = 0
    let maxH = 0
    for (let r = r0; r <= r1; r++) {
      const rowOff = r * lvl.cols
      for (let c = c0; c <= c1; c++) {
        const idx = rowOff + c
        if (lvl.roughness[idx] > rough) rough = lvl.roughness[idx]
        if (lvl.maxElev[idx] > maxH) maxH = lvl.maxElev[idx]
      }
    }
    // Past stored leaf depth, decay roughness gently with each deeper split.
    if (idealLevel > lvlIdx) {
      rough *= Math.pow(0.55, idealLevel - lvlIdx)
    }
    return { rough, maxH }
  }

  /**
   * Select visible Earth patches into `out` (6 floats per patch: u0, v0, du, dv, demMip, skirtDepth).
   * Returns number of emitted patch instances.
   */
  selectPatches(
    out: Float32Array,
    { matrix, eye, width, height, morph, activeRelief, targetErrorPx = 1.25 }: EarthPatchSelectArgs,
  ): number {
    const view = extractCameraView(matrix, width, height)
    const eyeDist = Math.hypot(eye[0], eye[1], eye[2])
    const invEyeDist = eyeDist > 1e-6 ? 1 / eyeDist : 0
    const eyeDirection = this.eyeDirection
    eyeDirection[0] = eye[0] * invEyeDist
    eyeDirection[1] = eye[1] * invEyeDist
    eyeDirection[2] = eye[2] * invEyeDist
    const useHorizon = morph > 0.995 && eyeDist > 1.002
    const rMin = 1 - EARTH_FLATTENING // polar radius ~0.99665
    const baseHorizonAngle = useHorizon ? Math.acos(Math.min(1, rMin / eyeDist)) : Math.PI
    const reliefScale = activeRelief / EARTH_AXIS
    const isGlobe = morph > 0.995
    const isFlat = morph < 0.005

    let count = 0
    // Reserve one slot per unvisited visible node (starting with all root patches) so an
    // early subtree can never exhaust MAX_PATCH_INSTANCES and drop later visible terrain.
    let reserved = EARTH_ROOT_COLS * EARTH_ROOT_ROWS
    const emit = (u0: number, v0: number, du: number, dv: number, rough: number, curvatureErr: number) => {
      if (count >= MAX_PATCH_INSTANCES) return
      const texelsPerVert = Math.max(du * this.demWidth, dv * this.demHeight) / PATCH_SEGMENTS
      // Cap DEM mip at 2.0 (matching the original ~40 km vertex footprint) so coarse patches
      // never wash out mountain peaks, while zoomed-in patches sharpen down to mip 0.
      const demMip = Math.max(0, Math.min(Math.min(this.maxDemMip, 2), Math.log2(Math.max(1, texelsPerVert)) - 1.5))
      const roughUnit = rough * reliefScale
      const skirtDepth = Math.max(
        curvatureErr * 4.0 + roughUnit * 1.35,
        isFlat ? 0.002 : 0.0012 * Math.max(du, dv) * Math.PI,
      )
      const o = count * EARTH_INSTANCE_FLOATS
      out[o] = u0
      out[o + 1] = v0
      out[o + 2] = du
      out[o + 3] = dv
      out[o + 4] = demMip
      out[o + 5] = skirtDepth
      count++
    }

    const evalPoint = createEarthPatchEvaluator(morph, isFlat, isGlobe)
    const bounds = this.patchBounds

    const visit = (u0: number, v0: number, du: number, dv: number, depth: number) => {
      const { rough, maxH } = this.lookupMetrics(u0, v0, du, dv)
      const maxHUnit = maxH * reliefScale
      const uMid = u0 + du * 0.5
      const vMid = v0 + dv * 0.5

      const center = evalPoint(uMid, vMid, maxHUnit * 0.5)
      const cx = center[0],
        cy = center[1],
        cz = center[2]
      bounds.cx = cx
      bounds.cy = cy
      bounds.cz = cz
      bounds.maxHUnit = maxHUnit
      bounds.depth = depth
      const radius = earthPatchRadius(evalPoint, u0, v0, du, dv, bounds)

      // 1. Frustum cull
      if (sphereOutsideFrustum(view, cx, cy, cz, radius)) {
        reserved--
        return
      }

      // 2. Horizon cone cull (globe mode only)
      const arcU = earthPatchLongitudeArc(du, v0, dv)
      const arcV = dv * Math.PI
      const maxArc = Math.max(arcU, arcV)

      if (useHorizon && outsideEarthHorizon(bounds, eyeDirection, arcU, arcV, baseHorizonAngle)) {
        reserved--
        return
      }

      // 3. Projected screen-space geometric error (curvature + full terrain roughness + Equal Earth boundary).
      // Flat oceans have rough === 0 and stay coarse; mountain ridges subdivide until sub-pixel accurate.
      const pxPerUnit = pixelsPerUnitForSphere(view, cx, cy, cz, radius)
      const cellHalfAngle = maxArc / (2 * PATCH_SEGMENTS)
      const curvatureErr = morph * (1 - Math.cos(cellHalfAngle))
      // Scale roughness inversely with depth past the root so each subdivision resolves half the ridge error
      // until vertices are dense enough to sample narrow mountain chains cleanly.
      const reliefErr = rough * reliefScale * (depth < 3 ? 1.0 : 0.55)
      const onDatelineEdge = !isGlobe && (u0 <= 1e-5 || u0 + du >= 1 - 1e-5)
      const neatlineErr = onDatelineEdge ? 0.03 * dv * dv * (1 - morph) : 0
      const screenErrorPx = (curvatureErr + reliefErr + neatlineErr) * pxPerUnit
      // Also cap per-quad screen size so curved lighting / Equal Earth projection stays smooth.
      const cellWorldSpan = isGlobe ? maxArc / PATCH_SEGMENTS : Math.max(du * 5.4, dv * 2.65) / PATCH_SEGMENTS
      const cellPx = cellWorldSpan * pxPerUnit

      // Latitude-coarsened splitting: near the poles in globe mode, split 1×2 in latitude only
      // so triangles stay near-isotropic instead of bunching 512 columns into polar slivers.
      const splitU = !isGlobe || arcU >= arcV * 0.55
      const extraSlots = splitU ? 3 : 1
      const wantsSplit = depth >= 6 ? cellPx > 80 : exceedsPatchError(cellPx, screenErrorPx, targetErrorPx)
      const shouldSplit = depth < EARTH_MAX_DEPTH && reserved + extraSlots <= MAX_PATCH_INSTANCES && wantsSplit

      if (!shouldSplit) {
        emit(u0, v0, du, dv, rough, curvatureErr)
        return
      }

      reserved += extraSlots
      const halfV = dv * 0.5
      if (!splitU) {
        visit(u0, v0, du, halfV, depth + 1)
        visit(u0, v0 + halfV, du, halfV, depth + 1)
      } else {
        const halfU = du * 0.5
        visit(u0, v0, halfU, halfV, depth + 1)
        visit(u0 + halfU, v0, halfU, halfV, depth + 1)
        visit(u0, v0 + halfV, halfU, halfV, depth + 1)
        visit(u0 + halfU, v0 + halfV, halfU, halfV, depth + 1)
      }
    }

    const rootDu = 1 / EARTH_ROOT_COLS
    const rootDv = 1 / EARTH_ROOT_ROWS
    for (let r = 0; r < EARTH_ROOT_ROWS; r++) {
      for (let c = 0; c < EARTH_ROOT_COLS; c++) {
        visit(c * rootDu, r * rootDv, rootDu, rootDv, 0)
      }
    }
    return count
  }
}
