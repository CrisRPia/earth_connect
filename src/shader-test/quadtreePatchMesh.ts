export const PATCH_SEGMENTS = 16
export const MAX_PATCH_INSTANCES = 1024
export const EARTH_INSTANCE_FLOATS = 6 // patchOrigin (2), patchSize (2), demMip (1), skirtDepth (1)
export const CUBE_INSTANCE_FLOATS = 6 // patchOrigin (2), patchSize (1), face (u32), demMip (1), skirtDepthKm (1)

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
