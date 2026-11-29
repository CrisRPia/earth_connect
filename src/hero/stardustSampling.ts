// Exact linear-time 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher).
const INF = 1e20

function edt1d(f: Float32Array, n: number, out: Float32Array, v: Int32Array, z: Float32Array) {
  let k = 0
  v[0] = 0
  z[0] = -INF
  z[1] = INF
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
    while (s <= z[k]) {
      k--
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
    }
    k++
    v[k] = q
    z[k] = s
    z[k + 1] = INF
  }
  k = 0
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++
    const dx = q - v[k]
    out[q] = dx * dx + f[v[k]]
  }
}

function edt2d(grid: Float32Array, width: number, height: number): Float32Array {
  const maxDim = Math.max(width, height)
  const f = new Float32Array(maxDim)
  const out = new Float32Array(maxDim)
  const v = new Int32Array(maxDim)
  const z = new Float32Array(maxDim + 1)
  const tmp = new Float32Array(width * height)
  const res = new Float32Array(width * height)

  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) f[x] = grid[row + x]
    edt1d(f, width, out, v, z)
    for (let x = 0; x < width; x++) tmp[row + x] = out[x]
  }
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) f[y] = tmp[y * width + x]
    edt1d(f, height, out, v, z)
    for (let y = 0; y < height; y++) res[y * width + x] = Math.sqrt(out[y])
  }
  return res
}

export function sampleBilinear(field: Float32Array, width: number, height: number, x: number, y: number): number {
  const cx = Math.max(0, Math.min(width - 1.0001, x))
  const cy = Math.max(0, Math.min(height - 1.0001, y))
  const x0 = Math.floor(cx)
  const y0 = Math.floor(cy)
  const x1 = Math.min(width - 1, x0 + 1)
  const y1 = Math.min(height - 1, y0 + 1)
  const tx = cx - x0
  const ty = cy - y0
  const a = field[y0 * width + x0]
  const b = field[y0 * width + x1]
  const c = field[y1 * width + x0]
  const d = field[y1 * width + x1]
  return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty
}

export function mulberry32(seed: number) {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function buildSignedDistanceField(
  fillPixels: Uint8ClampedArray,
  fieldW: number,
  fieldH: number,
  supersample: number,
  sampleMode: 'average2x2' | 'center',
): Float32Array {
  const texW = fieldW * supersample
  const outsideSeed = new Float32Array(fieldW * fieldH)
  const insideSeed = new Float32Array(fieldW * fieldH)
  const centerOff = Math.floor(supersample / 2)

  for (let y = 0; y < fieldH; y++) {
    for (let x = 0; x < fieldW; x++) {
      const sx = x * supersample
      const sy = y * supersample
      let fAlpha: number
      if (sampleMode === 'average2x2') {
        const i00 = (sy * texW + sx) * 4 + 3
        const i10 = (sy * texW + sx + 1) * 4 + 3
        const i01 = ((sy + 1) * texW + sx) * 4 + 3
        const i11 = ((sy + 1) * texW + sx + 1) * 4 + 3
        fAlpha = (fillPixels[i00] + fillPixels[i10] + fillPixels[i01] + fillPixels[i11]) * 0.25
      } else {
        fAlpha = fillPixels[((sy + centerOff) * texW + sx + centerOff) * 4 + 3]
      }
      const idx = y * fieldW + x
      outsideSeed[idx] = fAlpha >= 128 ? 0 : INF
      insideSeed[idx] = fAlpha < 128 ? 0 : INF
    }
  }

  const dOut = edt2d(outsideSeed, fieldW, fieldH)
  const dIn = edt2d(insideSeed, fieldW, fieldH)
  const signedDist = new Float32Array(fieldW * fieldH)
  for (let i = 0; i < signedDist.length; i++) signedDist[i] = dOut[i] - dIn[i]
  return signedDist
}

export type CandidateColumns = {
  x: number[]
  y: number[]
  weight: number[]
}

export function createCandidates(): CandidateColumns {
  return { x: [], y: [], weight: [] }
}

export function sampleBlueNoiseCandidates(
  primaryCand: CandidateColumns,
  secondaryCand: CandidateColumns,
  opts: {
    fieldW: number
    fieldH: number
    pad: number
    supersample: number
    minDistView: number
    jitter: number
    maxPoints: number
    rand: () => number
  },
): CandidateColumns {
  const { fieldW, fieldH, pad, supersample, minDistView, jitter, maxPoints, rand } = opts
  const pCount = primaryCand.x.length
  const sCount = secondaryCand.x.length
  if (pCount + sCount === 0 || maxPoints <= 0) return createCandidates()

  const shuffleIndices = (n: number) => {
    const arr = new Int32Array(n)
    for (let i = 0; i < n; i++) arr[i] = i
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1))
      const tmp = arr[i]
      arr[i] = arr[j]
      arr[j] = tmp
    }
    return arr
  }
  const pOrder = shuffleIndices(pCount)
  const sOrder = sCount > 0 ? shuffleIndices(sCount) : new Int32Array(0)

  const cell = minDistView / Math.SQRT2
  const gridW = Math.ceil(fieldW / cell)
  const gridH = Math.ceil(fieldH / cell)
  const grid = new Int32Array(gridW * gridH)
  grid.fill(-1)

  const acceptedX: number[] = []
  const acceptedY: number[] = []
  const acceptedW: number[] = []
  const minDist2 = minDistView * minDistView

  const visitTier = (cand: CandidateColumns, order: Int32Array) => {
    for (let k = 0; k < order.length && acceptedX.length < maxPoints; k++) {
      const idx = order[k]
      const fx = (cand.x[idx] + 0.5) / supersample + (rand() - 0.5) * jitter
      const fy = (cand.y[idx] + 0.5) / supersample + (rand() - 0.5) * jitter
      const gx = Math.floor(fx / cell)
      const gy = Math.floor(fy / cell)
      if (gx < 0 || gx >= gridW || gy < 0 || gy >= gridH) continue

      let blocked = false
      const yMin = Math.max(0, gy - 2)
      const yMax = Math.min(gridH - 1, gy + 2)
      const xMin = Math.max(0, gx - 2)
      const xMax = Math.min(gridW - 1, gx + 2)
      for (let ny = yMin; ny <= yMax && !blocked; ny++) {
        const row = ny * gridW
        for (let nx = xMin; nx <= xMax; nx++) {
          const hit = grid[row + nx]
          if (hit < 0) continue
          const dx = fx - acceptedX[hit]
          const dy = fy - acceptedY[hit]
          if (dx * dx + dy * dy < minDist2) {
            blocked = true
            break
          }
        }
      }
      if (blocked) continue

      grid[gy * gridW + gx] = acceptedX.length
      acceptedX.push(fx)
      acceptedY.push(fy)
      acceptedW.push(cand.weight[idx])
    }
  }

  visitTier(primaryCand, pOrder)
  visitTier(secondaryCand, sOrder)

  for (let i = 0; i < acceptedX.length; i++) {
    acceptedX[i] -= pad
    acceptedY[i] -= pad
  }
  return { x: acceptedX, y: acceptedY, weight: acceptedW }
}
