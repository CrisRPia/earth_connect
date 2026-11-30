import { EARTH_AXIS, EARTH_E2, equalEarthProject, sphericalNormal, type Vec3 } from './geometry.ts'

export const PATCH_SEGMENTS = 16
export const MAX_PATCH_INSTANCES = 1024
export const EARTH_INSTANCE_FLOATS = 6 // patchOrigin (2), patchSize (2), demMip (1), skirtDepth (1)
export const CUBE_INSTANCE_FLOATS = 6 // patchOrigin (2), patchSize (1), face (u32), demMip (1), skirtDepthKm (1)

type Range = [number, number]
type SplitPlane = [number, number, number, number]
type PatchBounds = { xyz: [Range, Range, Range]; normal: Vec3; normalRadius: number; displacement: Range }

const tau = 2 * Math.PI
// Terrain heights are signed 16-bit metres. Filtering and pole averaging stay within this range.
const maxTerrainHeight = 32767 / EARTH_AXIS

function productRange([a, b]: Range, [c, d]: Range): Range {
  return [Math.min(a * c, a * d, b * c, b * d), Math.max(a * c, a * d, b * c, b * d)]
}

function cosineRange(lo: number, hi: number): Range {
  const a = Math.cos(lo)
  const b = Math.cos(hi)
  const includes = (peak: number) => Math.ceil((lo - peak) / tau) <= Math.floor((hi - peak) / tau)
  return [includes(Math.PI) ? -1 : Math.min(a, b), includes(0) ? 1 : Math.max(a, b)]
}

function earthPatchBounds(instances: Float32Array, offset: number, morph: number, relief: number): PatchBounds {
  // Progressive settling uses the unshifted map. The peak loupe's shifted view bypasses these bins.
  const lon0 = (instances[offset] - 0.5) * tau
  const lon1 = lon0 + instances[offset + 2] * tau
  const lat0 = (instances[offset + 1] - 0.5) * Math.PI
  const lat1 = lat0 + instances[offset + 3] * Math.PI
  const nearEquator = Math.max(lat0, Math.min(0, lat1))
  const farEquator = Math.abs(lat0) > Math.abs(lat1) ? lat0 : lat1
  const polarFactor = (lat: number) => 1 / Math.sqrt(1 - EARTH_E2 * Math.sin(lat) ** 2)
  const radiusAt = (lat: number) => Math.cos(lat) * polarFactor(lat)
  const globeY = (lat: number) => (1 - EARTH_E2) * Math.sin(lat) * polarFactor(lat)
  const radius: Range = [radiusAt(farEquator), radiusAt(nearEquator)]
  const planeX = productRange([lon0, lon1], [equalEarthProject(1, farEquator)[0], equalEarthProject(1, nearEquator)[0]])
  const mixBounds = ([a, b]: Range, [c, d]: Range): Range => [a * (1 - morph) + c * morph, b * (1 - morph) + d * morph]
  const lat = (lat0 + lat1) * 0.5
  const lon = (lon0 + lon1) * 0.5
  const extremeHeight = relief * maxTerrainHeight
  return {
    xyz: [
      mixBounds(planeX, productRange(radius, cosineRange(lon0 - Math.PI / 2, lon1 - Math.PI / 2))),
      mixBounds([equalEarthProject(0, lat0)[1], equalEarthProject(0, lat1)[1]], [globeY(lat0), globeY(lat1)]),
      mixBounds([0, 0], productRange(radius, cosineRange(lon0, lon1))),
    ],
    normal: sphericalNormal(lon, lat),
    normalRadius: (lat1 - lat0 + (lon1 - lon0) * Math.cos(nearEquator)) * 0.5,
    displacement: [Math.min(0, extremeHeight) - instances[offset + 5], Math.max(0, extremeHeight)],
  }
}

function projectedPatchRange(bounds: PatchBounds, plane: SplitPlane, morph: number): Range {
  const { xyz, normal, normalRadius, displacement } = bounds
  const [x, y, z, w] = plane
  const [x0, x1] = productRange(xyz[0], [x, x])
  const [y0, y1] = productRange(xyz[1], [y, y])
  const [z0, z1] = productRange(xyz[2], [z, z])
  const len = Math.hypot(x, y, z)
  const n = (x * normal[0] + y * normal[1] + z * normal[2]) * morph + (1 - morph) * z
  const spread = len * normalRadius * morph
  const [h0, h1] = productRange(displacement, [n - spread, n + spread])
  // Split in homogeneous clip space so near-plane crossings cannot drop triangles.
  // Leave room for f32 vertex and matrix arithmetic on either side of the scissor edge.
  const pad = 1e-5 * (1 + len + Math.abs(w))
  return [x0 + y0 + z0 + w + h0 - pad, x1 + y1 + z1 + w + h1 + pad]
}

/** Even-aligned split shared by the scissor and the instance bins. */
export function earthSettleSplit(size: number) {
  return (size >> 1) & ~1
}

type EarthBinView = { matrix: ArrayLike<number>; width: number; height: number; morph: number; activeRelief: number }

/** Pack the full list for geography, then the per-quadrant lists in the same draw order. */
export function binEarthPatches(
  out: Float32Array,
  instances: Float32Array,
  count: number,
  { matrix, width, height, morph, activeRelief }: EarthBinView,
) {
  const plane = (axis: number, split: number): SplitPlane => [
    matrix[axis] - split * matrix[3],
    matrix[axis + 4] - split * matrix[7],
    matrix[axis + 8] - split * matrix[11],
    matrix[axis + 12] - split * matrix[15],
  ]
  const horizontal = plane(0, (2 * earthSettleSplit(width)) / width - 1)
  const vertical = plane(1, 1 - (2 * earthSettleSplit(height)) / height)
  const counts = [0, 0, 0, 0]
  const masks = new Uint8Array(count)
  for (let i = 0; i < count; i++) {
    const bounds = earthPatchBounds(instances, i * EARTH_INSTANCE_FLOATS, morph, activeRelief)
    const [left, right] = projectedPatchRange(bounds, horizontal, morph)
    const [bottom, top] = projectedPatchRange(bounds, vertical, morph)
    const columns = Number(left <= 0) | (Number(right >= 0) << 1)
    const mask = (bottom <= 0 ? columns << 2 : 0) | (top >= 0 ? columns : 0)
    masks[i] = mask
    for (let q = 0; q < 4; q++) counts[q] += (mask >> q) & 1
  }
  out.set(instances.subarray(0, count * EARTH_INSTANCE_FLOATS))
  let instanceCount = count
  const ranges = counts.map(binCount => {
    const range = { firstInstance: instanceCount, instanceCount: binCount }
    instanceCount += binCount
    return range
  })
  const next = ranges.map(range => range.firstInstance * EARTH_INSTANCE_FLOATS)
  for (let i = 0; i < masks.length; i++) {
    const offset = i * EARTH_INSTANCE_FLOATS
    const instance = instances.subarray(offset, offset + EARTH_INSTANCE_FLOATS)
    for (let q = 0; q < 4; q++) {
      if (!(masks[i] & (1 << q))) continue
      out.set(instance, next[q])
      next[q] += EARTH_INSTANCE_FLOATS
    }
  }
  return { ranges, instanceCount }
}

export type PatchMesh = {
  /** Interleaved float32x3: (s, t, skirt) where s, t ∈ [0, 1] and skirt ∈ {0, 1}. */
  vertices: Float32Array<ArrayBuffer>
  /** Triangle list indices (uint16) with cache-friendly strips + 4 outward-facing skirts. */
  indices: Uint16Array<ArrayBuffer>
  vertexCount: number
  indexCount: number
}

/**
 * Shared 16×16 terrain patch mesh with 1-cell border skirts along all 4 edges.
 * - Inner grid is emitted in 8-column vertical strips for high post-transform vertex-cache reuse.
 * - Border skirts drop inward along -normal in the vertex shader to seal any LOD T-junction crack.
 */
export function createPatchMesh(segments = PATCH_SEGMENTS): PatchMesh {
  const n = segments
  const side = n + 1
  const innerCount = side * side
  const skirtCount = side * 4
  const vertexCount = innerCount + skirtCount
  const vertices = new Float32Array(vertexCount * 3)

  const botStart = innerCount
  const topStart = botStart + side
  const leftStart = topStart + side
  const rightStart = leftStart + side
  writePatchVertices(vertices, n, side, { botStart, topStart, leftStart, rightStart })

  const innerTris = n * n * 2
  const skirtTris = n * 4 * 2
  const indices = new Uint16Array((innerTris + skirtTris) * 3)
  let ptr = 0

  // Emit inner grid in 8-column vertical strips for GPU vertex-cache locality.
  const stripWidth = 8
  for (let x0 = 0; x0 < n; x0 += stripWidth) {
    const x1 = Math.min(n, x0 + stripWidth)
    for (let y = 0; y < n; y++) {
      for (let x = x0; x < x1; x++) {
        const a = y * side + x
        const b = a + 1
        const c = a + side
        const d = c + 1
        indices[ptr++] = a
        indices[ptr++] = b
        indices[ptr++] = c
        indices[ptr++] = b
        indices[ptr++] = d
        indices[ptr++] = c
      }
    }
  }

  // Bottom skirt (t = 0): outward face points -V.
  for (let i = 0; i < n; i++) {
    const o0 = i
    const o1 = i + 1
    const s0 = botStart + i
    const s1 = botStart + i + 1
    indices[ptr++] = o0
    indices[ptr++] = s0
    indices[ptr++] = o1
    indices[ptr++] = s0
    indices[ptr++] = s1
    indices[ptr++] = o1
  }

  // Top skirt (t = 1): outward face points +V.
  for (let i = 0; i < n; i++) {
    const o0 = n * side + i
    const o1 = o0 + 1
    const s0 = topStart + i
    const s1 = topStart + i + 1
    indices[ptr++] = o0
    indices[ptr++] = o1
    indices[ptr++] = s0
    indices[ptr++] = o1
    indices[ptr++] = s1
    indices[ptr++] = s0
  }

  // Left skirt (s = 0): outward face points -U.
  for (let i = 0; i < n; i++) {
    const o0 = i * side
    const o1 = (i + 1) * side
    const s0 = leftStart + i
    const s1 = leftStart + i + 1
    indices[ptr++] = o0
    indices[ptr++] = o1
    indices[ptr++] = s0
    indices[ptr++] = o1
    indices[ptr++] = s1
    indices[ptr++] = s0
  }

  // Right skirt (s = 1): outward face points +U.
  for (let i = 0; i < n; i++) {
    const o0 = i * side + n
    const o1 = (i + 1) * side + n
    const s0 = rightStart + i
    const s1 = rightStart + i + 1
    indices[ptr++] = o0
    indices[ptr++] = s0
    indices[ptr++] = o1
    indices[ptr++] = s0
    indices[ptr++] = s1
    indices[ptr++] = o1
  }

  return { vertices, indices, vertexCount, indexCount: indices.length }
}

function writePatchVertices(
  vertices: Float32Array,
  n: number,
  side: number,
  {
    botStart,
    topStart,
    leftStart,
    rightStart,
  }: { botStart: number; topStart: number; leftStart: number; rightStart: number },
) {
  // Inner grid vertices: (s, t, 0)
  for (let iy = 0; iy <= n; iy++) {
    const t = iy / n
    for (let ix = 0; ix <= n; ix++) {
      const idx = (iy * side + ix) * 3
      vertices[idx] = ix / n
      vertices[idx + 1] = t
      vertices[idx + 2] = 0
    }
  }

  // Border skirt vertices: (s, t, 1)
  for (let i = 0; i <= n; i++) {
    const f = i / n
    let o = (botStart + i) * 3
    vertices[o] = f
    vertices[o + 1] = 0
    vertices[o + 2] = 1

    o = (topStart + i) * 3
    vertices[o] = f
    vertices[o + 1] = 1
    vertices[o + 2] = 1

    o = (leftStart + i) * 3
    vertices[o] = 0
    vertices[o + 1] = f
    vertices[o + 2] = 1

    o = (rightStart + i) * 3
    vertices[o] = 1
    vertices[o + 1] = f
    vertices[o + 2] = 1
  }
}
