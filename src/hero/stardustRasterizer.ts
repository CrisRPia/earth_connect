import {
  COMPANION_STARS,
  CONSTELLATION_LETTERS,
  EARTH_CONNECT_WORDMARK,
  FIELD_H,
  FIELD_PAD,
  FIELD_W,
  STAR_TINT_RGB,
} from './constellationData.ts'
import {
  buildSignedDistanceField,
  type CandidateColumns,
  createCandidates,
  mulberry32,
  sampleBilinear,
  sampleBlueNoiseCandidates,
} from './stardustSampling.ts'

export const MAX_DUST_PARTICLES = 20000
export const CTA_VIEW_W = 378
export const CTA_VIEW_H = 62
export const CTA_PAD = 24
export const CTA_FIELD_W = CTA_VIEW_W + CTA_PAD * 2
export const CTA_FIELD_H = CTA_VIEW_H + CTA_PAD * 2
export const CTA_STATE_FLOATS = 6 // CtaDustState: pos(2), settleFlash(1), releaseDelay(1), fallProgress(1), _pad(1)
const MAX_CTA_PARTICLES = 6400
const CTA_STREAM_MOTES = 220

export type CtaStar = {
  x: number
  y: number
  z: number
  mag: 1 | 2 | 3
  tint: keyof typeof STAR_TINT_RGB
  delay: number
  spiked: boolean
}

export const CTA_STARS: readonly CtaStar[] = [
  { x: 11, y: 12, z: 0.9, mag: 2, tint: 'warm', delay: 0.4, spiked: false },
  { x: 14, y: 50, z: 0.55, mag: 3, tint: 'white', delay: 1.5, spiked: false },
  { x: 318, y: 50, z: 0.48, mag: 3, tint: 'blue', delay: 2.6, spiked: false },
  { x: 362, y: 34, z: 0.96, mag: 1, tint: 'warm', delay: 0.9, spiked: true },
  { x: 349, y: 29, z: 0.72, mag: 3, tint: 'white', delay: 2.1, spiked: false },
  { x: 354, y: 46, z: 0.72, mag: 3, tint: 'white', delay: 3.1, spiked: false },
]

export const CTA_EDGES: readonly (readonly [number, number])[] = [
  [1, 2],
  [2, 3],
  [4, 3],
  [5, 3],
]

export type TitleDustAssets = {
  dustCount: number
  dustHomeData: Float32Array
  dustInitState: Float32Array
}

type ShadingStar = {
  x: number
  y: number
  mag: 1 | 2 | 3
  tint: keyof typeof STAR_TINT_RGB
}

type StardustShading = {
  signedDist: Float32Array
  edtW: number
  edtH: number
  pad: number
  stars: readonly ShadingStar[]
  rand: () => number
  cfg: {
    keyMin: number
    keyRange: number
    maxStarDist2: number
    heroWeight: number
    midWeight: number
    faintWeight: number
    heroRadius: number
    otherRadius: number
    baseMinRgb: readonly [number, number, number]
    baseMaxRgb: readonly [number, number, number]
    baseGain: number
    starGain: number
    covMin: number
  }
}

function writeStardustColor(
  out: Float32Array,
  offset: number,
  vx: number,
  vy: number,
  coverage: number,
  shading: StardustShading,
) {
  const { signedDist, edtW, edtH, pad, stars, rand, cfg } = shading
  const gx = Math.max(1, Math.min(edtW - 2, Math.round(vx + pad)))
  const gy = Math.max(1, Math.min(edtH - 2, Math.round(vy + pad)))
  const ddx = signedDist[gy * edtW + gx + 1] - signedDist[gy * edtW + gx - 1]
  const ddy = signedDist[(gy + 1) * edtW + gx] - signedDist[(gy - 1) * edtW + gx]
  const nLen = Math.hypot(ddx, ddy)
  const nx = nLen > 1e-4 ? ddx / nLen : 0
  const ny = nLen > 1e-4 ? ddy / nLen : -1
  const keyDot = nx * -0.48 + ny * -0.88
  const keyShade = cfg.keyMin + cfg.keyRange * Math.max(0, Math.min(1, (keyDot + 0.75) / 1.6))

  let sr = 0
  let sg = 0
  let sb = 0
  for (const st of stars) {
    const dx = vx - st.x
    const dy = vy - st.y
    const d2 = dx * dx + dy * dy
    if (d2 > cfg.maxStarDist2) continue
    const isHero = st.mag === 1
    const w = isHero ? cfg.heroWeight : st.mag === 2 ? cfg.midWeight : cfg.faintWeight
    const rT = isHero ? cfg.heroRadius : cfg.otherRadius
    const tight = Math.exp(-d2 / (2 * rT * rT)) * w
    const rgb = STAR_TINT_RGB[st.tint]
    sr += rgb[0] * tight
    sg += rgb[1] * tight
    sb += rgb[2] * tight
  }

  const grainVar = 0.92 + rand() * 0.16
  const cov = cfg.covMin + (1 - cfg.covMin) * coverage
  const shadeScale = cfg.baseGain * keyShade * grainVar
  out[offset] =
    ((cfg.baseMinRgb[0] + (cfg.baseMaxRgb[0] - cfg.baseMinRgb[0]) * keyShade) * shadeScale + sr * cfg.starGain) * cov
  out[offset + 1] =
    ((cfg.baseMinRgb[1] + (cfg.baseMaxRgb[1] - cfg.baseMinRgb[1]) * keyShade) * shadeScale + sg * cfg.starGain) * cov
  out[offset + 2] =
    ((cfg.baseMinRgb[2] + (cfg.baseMaxRgb[2] - cfg.baseMinRgb[2]) * keyShade) * shadeScale + sb * cfg.starGain) * cov
}

type DualCanvasSpec = {
  fonts: readonly string[]
  fieldW: number
  fieldH: number
  pad: number
  supersample: number
  textAlign: CanvasTextAlign
  lineWidth: number
  draw: (sCtx: CanvasRenderingContext2D, fCtx: CanvasRenderingContext2D) => void
}

async function rasterizeDualTextCanvas(spec: DualCanvasSpec) {
  try {
    await Promise.all(spec.fonts.map(f => document.fonts.load(f)))
  } catch {
    // Proceed with fallback serif if webfont fails to load.
  }
  const texW = spec.fieldW * spec.supersample
  const texH = spec.fieldH * spec.supersample
  const makeCtx = () => {
    const canvas = document.createElement('canvas')
    canvas.width = texW
    canvas.height = texH
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Could not create a 2D canvas context for stardust')
    ctx.scale(spec.supersample, spec.supersample)
    ctx.translate(spec.pad, spec.pad)
    ctx.textAlign = spec.textAlign
    ctx.textBaseline = 'alphabetic'
    return ctx
  }
  const sCtx = makeCtx()
  sCtx.strokeStyle = '#ffffff'
  sCtx.lineWidth = spec.lineWidth
  sCtx.lineJoin = 'round'
  sCtx.lineCap = 'round'
  const fCtx = makeCtx()
  fCtx.fillStyle = '#ffffff'
  spec.draw(sCtx, fCtx)
  return {
    texW,
    texH,
    strokePixels: sCtx.getImageData(0, 0, texW, texH).data,
    fillPixels: fCtx.getImageData(0, 0, texW, texH).data,
  }
}

function pushCandidate(columns: CandidateColumns, x: number, y: number, weight: number) {
  columns.x.push(x)
  columns.y.push(y)
  columns.weight.push(weight)
}

function createParticleWriter(home: Float32Array, state: Float32Array, stateStride: number) {
  return (index: number, x: number, y: number, size: number, seed: number, kind: 0 | 1) => {
    const homeOffset = index * 8
    home[homeOffset] = x
    home[homeOffset + 1] = y
    home[homeOffset + 2] = size
    home[homeOffset + 3] = seed
    home[homeOffset + 7] = kind
    const stateOffset = index * stateStride
    state[stateOffset] = x
    state[stateOffset + 1] = y
  }
}

async function buildDustAssets(): Promise<TitleDustAssets> {
  const supersample = 2
  const glyphs = EARTH_CONNECT_WORDMARK.join('')
  const { texW, texH, strokePixels, fillPixels } = await rasterizeDualTextCanvas({
    fonts: ['400 96px "Cinzel Decorative"', '400 82px "Cinzel Decorative"'],
    fieldW: FIELD_W,
    fieldH: FIELD_H,
    pad: FIELD_PAD,
    supersample,
    textAlign: 'center',
    lineWidth: 1.08,
    draw: (sCtx, fCtx) => {
      for (const [index, letter] of CONSTELLATION_LETTERS.entries()) {
        const font = `400 ${letter.fontSize}px "Cinzel Decorative", Georgia, serif`
        sCtx.font = font
        sCtx.strokeText(glyphs[index], letter.cx, letter.baselineY)
        fCtx.font = font
        fCtx.fillText(glyphs[index], letter.cx, letter.baselineY)
      }
    },
  })
  const signedDist = buildSignedDistanceField(fillPixels, FIELD_W, FIELD_H, supersample, 'average2x2')

  const { coreOutlineCand, edgeOutlineCand, bevelCand } = collectTitleCandidates(
    texW,
    texH,
    strokePixels,
    fillPixels,
    signedDist,
    supersample,
  )

  const rand = mulberry32(0x9e3779b9)
  const targetOutline = Math.floor(MAX_DUST_PARTICLES * 0.82)
  const outlinePicked = sampleBlueNoiseCandidates(coreOutlineCand, edgeOutlineCand, {
    fieldW: FIELD_W,
    fieldH: FIELD_H,
    pad: FIELD_PAD,
    supersample,
    minDistView: 0.58,
    jitter: 0.22,
    maxPoints: targetOutline,
    rand,
  })
  const bevelPicked = sampleBlueNoiseCandidates(bevelCand, createCandidates(), {
    fieldW: FIELD_W,
    fieldH: FIELD_H,
    pad: FIELD_PAD,
    supersample,
    minDistView: 1.08,
    jitter: 0.22,
    maxPoints: MAX_DUST_PARTICLES - outlinePicked.x.length,
    rand,
  })

  const allStars = [...CONSTELLATION_LETTERS.flatMap(l => l.stars), ...COMPANION_STARS]
  const oPickedCount = outlinePicked.x.length
  const bPickedCount = bevelPicked.x.length
  const dustCount = Math.max(1, oPickedCount + bPickedCount)

  const dustHomeData = new Float32Array(dustCount * 8)
  const dustInitState = new Float32Array(dustCount * 8)
  const shading: StardustShading = {
    signedDist,
    edtW: FIELD_W,
    edtH: FIELD_H,
    pad: FIELD_PAD,
    stars: allStars,
    rand,
    cfg: {
      keyMin: 0.58,
      keyRange: 0.42,
      maxStarDist2: 3200,
      heroWeight: 1.0,
      midWeight: 0.48,
      faintWeight: 0.18,
      heroRadius: 16.5,
      otherRadius: 9.5,
      baseMinRgb: [0.62, 0.57, 0.52],
      baseMaxRgb: [0.9, 0.8, 0.66],
      baseGain: 0.45,
      starGain: 0.56,
      covMin: 0.42,
    },
  }

  const writeParticle = createParticleWriter(dustHomeData, dustInitState, 8)
  let outIdx = 0
  const emitParticle = (vx: number, vy: number, coverage: number, kind: 0 | 1) => {
    writeStardustColor(dustHomeData, outIdx * 8 + 4, vx, vy, coverage, shading)
    const size = kind === 0 ? 0.58 + rand() * 0.18 : 0.56 + rand() * 0.22
    writeParticle(outIdx++, vx, vy, size, rand(), kind)
  }

  for (let i = 0; i < oPickedCount; i++) {
    emitParticle(outlinePicked.x[i], outlinePicked.y[i], outlinePicked.weight[i], 0)
  }
  for (let i = 0; i < bPickedCount; i++) {
    emitParticle(bevelPicked.x[i], bevelPicked.y[i], bevelPicked.weight[i], 1)
  }

  return { dustCount, dustHomeData, dustInitState }
}

function collectTitleCandidates(
  texW: number,
  texH: number,
  strokePixels: Uint8ClampedArray,
  fillPixels: Uint8ClampedArray,
  signedDist: Float32Array,
  supersample: number,
) {
  const coreOutlineCand = createCandidates()
  const edgeOutlineCand = createCandidates()
  const bevelCand = createCandidates()

  for (let y = 0; y < texH; y++) {
    const ey = (y + 0.5) / supersample - 0.5
    for (let x = 0; x < texW; x++) {
      const ex = (x + 0.5) / supersample - 0.5
      const pIdx = (y * texW + x) * 4
      const sA = strokePixels[pIdx + 3]
      const fA = fillPixels[pIdx + 3]
      if (sA >= 160) {
        pushCandidate(coreOutlineCand, x, y, Math.min(1, sA / 235))
      } else if (sA > 78) {
        pushCandidate(edgeOutlineCand, x, y, (sA - 60) / 195)
      } else if (fA > 150) {
        const sd = sampleBilinear(signedDist, FIELD_W, FIELD_H, ex, ey)
        if (sd < -0.35 && sd > -3.1) {
          pushCandidate(bevelCand, x, y, Math.exp(sd / 1.9))
        }
      }
    }
  }
  return { coreOutlineCand, edgeOutlineCand, bevelCand }
}

async function buildCtaDustAssets(): Promise<TitleDustAssets> {
  const supersample = 3
  const letters: readonly { glyph: string; size: number; advance?: number }[] = [
    { glyph: 'O', size: 32 },
    { glyph: 'p', size: 26 },
    { glyph: 'e', size: 26 },
    { glyph: 'n', size: 26 },
    { glyph: ' ', size: 26, advance: 11 },
    { glyph: 'W', size: 32 },
    { glyph: 'o', size: 26 },
    { glyph: 'r', size: 26 },
    { glyph: 'k', size: 26 },
    { glyph: 's', size: 26 },
    { glyph: 'p', size: 26 },
    { glyph: 'a', size: 26 },
    { glyph: 'c', size: 26 },
    { glyph: 'e', size: 26 },
  ]
  const { texW, texH, strokePixels, fillPixels } = await rasterizeDualTextCanvas({
    fonts: ['400 32px "Cinzel Decorative"', '400 26px "Cinzel Decorative"'],
    fieldW: CTA_FIELD_W,
    fieldH: CTA_FIELD_H,
    pad: CTA_PAD,
    supersample,
    textAlign: 'left',
    lineWidth: 0.68,
    draw: (sCtx, fCtx) => {
      let cursorX = 14
      for (const item of letters) {
        if (item.advance !== undefined) {
          cursorX += item.advance
          continue
        }
        const font = `400 ${item.size}px "Cinzel Decorative", Georgia, serif`
        sCtx.font = font
        fCtx.font = font
        sCtx.strokeText(item.glyph, cursorX, 41)
        fCtx.fillText(item.glyph, cursorX, 41)
        cursorX += sCtx.measureText(item.glyph).width + 3.6
      }
    },
  })
  const signedDist = buildSignedDistanceField(fillPixels, CTA_FIELD_W, CTA_FIELD_H, supersample, 'center')

  const { coreCand, edgeCand } = collectCtaCandidates(texW, texH, strokePixels)

  const rand = mulberry32(0x517cc1b7)
  const picked = sampleBlueNoiseCandidates(coreCand, edgeCand, {
    fieldW: CTA_FIELD_W,
    fieldH: CTA_FIELD_H,
    pad: CTA_PAD,
    supersample,
    minDistView: 0.44,
    jitter: 0.14,
    maxPoints: MAX_CTA_PARTICLES,
    rand,
  })
  const pickedCount = picked.x.length
  const letterCount = Math.max(1, pickedCount)
  const streamCount = pickedCount > 0 ? Math.min(CTA_STREAM_MOTES, pickedCount) : 0
  const dustCount = letterCount + streamCount
  const dustHomeData = new Float32Array(dustCount * 8)
  const dustInitState = new Float32Array(dustCount * CTA_STATE_FLOATS)
  const assets = { dustCount, dustHomeData, dustInitState }
  const bounds = fillCtaLetterParticles(picked, signedDist, rand, dustHomeData, dustInitState)
  fillCtaStreamParticles(picked, rand, assets, bounds, letterCount)
  return assets
}

function collectCtaCandidates(texW: number, texH: number, strokePixels: Uint8ClampedArray) {
  const coreCand = createCandidates()
  const edgeCand = createCandidates()
  for (let y = 0; y < texH; y++) {
    for (let x = 0; x < texW; x++) {
      const sA = strokePixels[(y * texW + x) * 4 + 3]
      if (sA >= 155) {
        pushCandidate(coreCand, x, y, Math.min(1, sA / 235))
      } else if (sA > 72) {
        pushCandidate(edgeCand, x, y, (sA - 55) / 195)
      }
    }
  }
  return { coreCand, edgeCand }
}

function fillCtaLetterParticles(
  picked: CandidateColumns,
  signedDist: Float32Array,
  rand: () => number,
  dustHomeData: Float32Array,
  dustInitState: Float32Array,
) {
  const pickedCount = picked.x.length
  const shading: StardustShading = {
    signedDist,
    edtW: CTA_FIELD_W,
    edtH: CTA_FIELD_H,
    pad: CTA_PAD,
    stars: CTA_STARS,
    rand,
    cfg: {
      keyMin: 0.62,
      keyRange: 0.38,
      maxStarDist2: 2400,
      heroWeight: 0.9,
      midWeight: 0.45,
      faintWeight: 0.16,
      heroRadius: 18,
      otherRadius: 10,
      baseMinRgb: [0.64, 0.59, 0.54],
      baseMaxRgb: [0.92, 0.82, 0.68],
      baseGain: 0.46,
      starGain: 0.48,
      covMin: 0.45,
    },
  }

  const writeParticle = createParticleWriter(dustHomeData, dustInitState, CTA_STATE_FLOATS)
  let minY = Infinity
  let maxY = -Infinity
  for (let i = 0; i < pickedCount; i++) {
    const vx = picked.x[i]
    const vy = picked.y[i]
    const cov = picked.weight[i]
    if (vy < minY) minY = vy
    if (vy > maxY) maxY = vy

    writeStardustColor(dustHomeData, i * 8 + 4, vx, vy, cov, shading)
    writeParticle(i, vx, vy, 0.46 + rand() * 0.14, rand(), 0)
  }
  return { minY, maxY }
}

function fillCtaStreamParticles(
  picked: CandidateColumns,
  rand: () => number,
  { dustCount, dustHomeData, dustInitState }: TitleDustAssets,
  { minY, maxY }: { minY: number; maxY: number },
  letterCount: number,
) {
  const streamCount = dustCount - letterCount
  const pickedCount = picked.x.length
  const ySpan = Math.max(1, maxY - minY)
  const lowerPool: number[] = []
  for (let i = 0; i < pickedCount; i++) {
    const ny = (picked.y[i] - minY) / ySpan
    if (ny >= 0.48) lowerPool.push(i)
  }
  const srcPool = lowerPool.length >= streamCount ? lowerPool : null

  const writeParticle = createParticleWriter(dustHomeData, dustInitState, CTA_STATE_FLOATS)
  for (let m = 0; m < streamCount; m++) {
    const srcIdx = srcPool
      ? srcPool[Math.floor((m / streamCount) * srcPool.length)]
      : Math.floor((m / streamCount) * pickedCount)
    const vx = picked.x[srcIdx]
    const vy = picked.y[srcIdx]
    const seed = rand()
    const age = (m + rand()) / streamCount

    const idx = letterCount + m
    writeParticle(idx, vx, vy, 0.34 + rand() * 0.16, seed, 1)
    const hOff = idx * 8
    dustHomeData[hOff + 4] = 0.92
    dustHomeData[hOff + 5] = 0.86
    dustHomeData[hOff + 6] = 0.74
    dustInitState[idx * CTA_STATE_FLOATS + 4] = age
  }
}

function cacheDustAssets(build: () => Promise<TitleDustAssets>) {
  let cached: Promise<TitleDustAssets> | undefined
  return () => {
    cached ??= build().catch(err => {
      cached = undefined
      throw err
    })
    return cached
  }
}

export const getTitleDustAssets = cacheDustAssets(buildDustAssets)
export const getCtaDustAssets = cacheDustAssets(buildCtaDustAssets)
