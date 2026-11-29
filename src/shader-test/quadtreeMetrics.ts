type Plane = [number, number, number, number]

type CameraView = {
  planes: [Plane, Plane, Plane, Plane, Plane]
  r3x: number
  r3y: number
  r3z: number
  r3w: number
  r3Len: number
  projScale: number
}

function normalizePlane(a: number, b: number, c: number, d: number): Plane {
  const len = Math.hypot(a, b, c)
  if (len < 1e-12) return [0, 0, 0, 1]
  const inv = 1 / len
  return [a * inv, b * inv, c * inv, d * inv]
}

/**
 * Extract 5 normalized clip-space frustum planes (left, right, bottom, top, front w>=0)
 * and exact projected pixels-per-unit scale from any column-major 4×4 projection*view matrix.
 * Works identically for reverse-Z, standard depth, and zoomed optical loupe matrices.
 */
export function extractCameraView(m: ArrayLike<number>, width: number, height: number): CameraView {
  const r0x = m[0],
    r0y = m[4],
    r0z = m[8],
    r0w = m[12]
  const r1x = m[1],
    r1y = m[5],
    r1z = m[9],
    r1w = m[13]
  const r3x = m[3],
    r3y = m[7],
    r3z = m[11],
    r3w = m[15]

  const planes: [Plane, Plane, Plane, Plane, Plane] = [
    normalizePlane(r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w), // left
    normalizePlane(r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w), // right
    normalizePlane(r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w), // bottom
    normalizePlane(r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w), // top
    normalizePlane(r3x, r3y, r3z, r3w), // in front of camera (w >= 0)
  ]

  const r3LenSq = r3x * r3x + r3y * r3y + r3z * r3z
  const r3Len = Math.sqrt(r3LenSq)
  let scaleX: number
  let scaleY: number
  if (r3LenSq > 1e-16) {
    // Project out row3 so off-center zoomed loupe matrices recover exact focal scale.
    const k0 = (r0x * r3x + r0y * r3y + r0z * r3z) / r3LenSq
    const k1 = (r1x * r3x + r1y * r3y + r1z * r3z) / r3LenSq
    scaleX = Math.hypot(r0x - k0 * r3x, r0y - k0 * r3y, r0z - k0 * r3z) * (width * 0.5)
    scaleY = Math.hypot(r1x - k1 * r3x, r1y - k1 * r3y, r1z - k1 * r3z) * (height * 0.5)
  } else {
    scaleX = Math.hypot(r0x, r0y, r0z) * (width * 0.5)
    scaleY = Math.hypot(r1x, r1y, r1z) * (height * 0.5)
  }
  return { planes, r3x, r3y, r3z, r3w, r3Len, projScale: Math.max(scaleX, scaleY) }
}

export function sphereOutsideFrustum(view: CameraView, cx: number, cy: number, cz: number, radius: number) {
  const { planes } = view
  for (let i = 0; i < 5; i++) {
    const p = planes[i]
    if (p[0] * cx + p[1] * cy + p[2] * cz + p[3] < -radius) return true
  }
  return false
}

export function pixelsPerUnitForSphere(view: CameraView, cx: number, cy: number, cz: number, radius: number) {
  const wCenter = view.r3x * cx + view.r3y * cy + view.r3z * cz + view.r3w
  const wNear = Math.max(1e-4, wCenter - radius * view.r3Len)
  return view.projScale / wNear
}

/**
 * Measure a terrain cell's roughness via a 5×5 bilinear-plane deviation probe,
 * combining peak-to-bilinear error and peak-to-valley amplitude so narrow mountain
 * chains always refine while flat plains/oceans stay at 0.
 */
export function exceedsPatchError(cellPx: number, screenErrorPx: number, targetErrorPx: number) {
  return (cellPx > 6.5 && screenErrorPx > targetErrorPx) || cellPx > 32
}

export function probeCellRoughness(sample: (fx: number, fy: number) => number) {
  const h00 = sample(0, 0)
  const h10 = sample(1, 0)
  const h01 = sample(0, 1)
  const h11 = sample(1, 1)
  let maxH = Math.max(h00, h10, h01, h11)
  let minH = Math.min(h00, h10, h01, h11)
  let maxErr = 0
  for (let sy = 0; sy <= 4; sy++) {
    const fy = sy * 0.25
    for (let sx = 0; sx <= 4; sx++) {
      const fx = sx * 0.25
      const h = sample(fx, fy)
      if (h > maxH) maxH = h
      if (h < minH) minH = h
      const interp = (h00 * (1 - fx) + h10 * fx) * (1 - fy) + (h01 * (1 - fx) + h11 * fx) * fy
      const err = Math.abs(h - interp)
      if (err > maxErr) maxErr = err
    }
  }
  return { roughness: Math.max(maxErr, (maxH - minH) * 0.65), maxH, minH }
}
