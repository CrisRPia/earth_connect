import { joinWgsl, shaderModule } from '../shader-test/gpu.ts'
import fullscreenWgsl from '../shader-test/shaders/fullscreen.wgsl?raw'
import {
  BLACK_HOLE_UNIFORM_LAYOUT,
  CUE_PARAMS_LAYOUT,
  HOLE_GEOMETRY_LAYOUT,
  LENS_PARAMS_LAYOUT,
} from '../shader-test/wgslLayouts.generated.ts'
import blackHoleWgsl from './blackHole.wgsl?raw'
import { smoothstep } from './constellationData.ts'
import noiseWgsl from './noise.wgsl?raw'

const blackHoleShader = joinWgsl(fullscreenWgsl, noiseWgsl, blackHoleWgsl)
const blackHoleOffsets = BLACK_HOLE_UNIFORM_LAYOUT.offsets
const holeOffsets = HOLE_GEOMETRY_LAYOUT.offsets
const lensOffsets = LENS_PARAMS_LAYOUT.offsets
const cueOffsets = CUE_PARAMS_LAYOUT.offsets

export type BlackHoleCueState = {
  /** 0..1 visibility of the etched chevron texture inside the peeking horizon. */
  opacity: number
  /** +1 for entry bottom crest (pointing down), -1 for exit top crest (pointing up). */
  direction: 1 | -1
  /** Cursor viewport UV (0..1). */
  hoverU: number
  hoverV: number
  /** 0..1 smooth pointer proximity wake. */
  hoverStrength: number
  /** Device pixel ratio for CSS-pixel stroke width calibration. */
  dpr: number
  /** Disables wave travel when true. */
  reducedMotion: boolean
}

export function createBlackHoleCueState(): BlackHoleCueState {
  return { opacity: 1, direction: 1, hoverU: 0.5, hoverV: 0.5, hoverStrength: 0, dpr: 1, reducedMotion: false }
}

export function updateBlackHoleCueState(
  cue: BlackHoleCueState,
  inExit: boolean,
  opacity: number,
  hoverStrength: number,
  dpr: number,
  reducedMotion: boolean,
) {
  cue.opacity = opacity
  cue.direction = inExit ? -1 : 1
  cue.hoverStrength = hoverStrength
  cue.dpr = dpr
  cue.reducedMotion = reducedMotion
  return cue
}

export type BlackHoleGeometry = {
  /** Horizontal center in normalized viewport UV (0..1). */
  cx: number
  /** Vertical center in normalized viewport UV (0..1; >1 is below bottom edge). */
  cy: number
  /** Event horizon radius in viewport-height units (1.0 = full viewport height). */
  rh: number
  /** Current viewport aspect ratio (width / height). */
  aspect: number
  /** Overall gravitational lens deflection strength (0..1+). */
  lensStrength: number
  /** Interstellar photon-ring & corona HDR intensity. */
  ringIntensity: number
  /** Normalized scroll progress (0..1). */
  scroll: number
  /** Extra gravitational reach added when hovering the event horizon scroll cue. */
  reachBoost?: number
}

export function applyBlackHoleHoverWake(
  geom: BlackHoleGeometry,
  hoverAmount: number,
  inExit: boolean,
  reducedMotion: boolean,
): BlackHoleGeometry {
  if (hoverAmount <= 1e-4) return geom
  const swell = reducedMotion ? 0 : hoverAmount * 0.0065
  geom.cy += inExit ? swell : -swell
  geom.lensStrength += hoverAmount * 0.42
  geom.ringIntensity += hoverAmount * 0.28
  geom.reachBoost = hoverAmount * 0.07
  return geom
}

function clamp01(v: number) {
  return Math.max(0, Math.min(1, v))
}

function applyBoundedOffset(u: number, delta: number) {
  if (delta > 0) {
    const room = Math.max(0.999 - u, 0)
    return u + room * (delta / (delta + Math.max(room, 0.06)))
  }
  if (delta < 0) {
    const room = Math.max(u - 0.001, 0)
    const ad = -delta
    return u - room * (ad / (ad + Math.max(room, 0.06)))
  }
  return u
}

/**
 * Exact inverse-screen lookup matching `blackHole.wgsl`: given a screen UV under the
 * user's cursor, returns the pre-lens scene UV that is visually rendered at that pixel,
 * or `null` when the cursor lies inside the pitch-black event horizon shadow.
 */
export function unlensBlackHoleUv(uvX: number, uvY: number, geom: BlackHoleGeometry): { u: number; v: number } | null {
  const dx = (uvX - geom.cx) * geom.aspect
  const dy = uvY - geom.cy
  const r = Math.hypot(dx, dy)
  const dr = r - geom.rh

  // Inside the pitch-black event horizon: nothing behind it is visible or interactive.
  if (dr <= 0) return null

  const reach = 0.33 + (0.54 - 0.33) * smoothstep(0, 0.35, geom.scroll) + (geom.reachBoost ?? 0)
  const prox = smoothstep(reach, 0, dr)
  if (prox <= 0.0001) return { u: uvX, v: uvY }

  const invR = 1 / Math.max(r, 1e-5)
  const dirX = dx * invR
  const dirY = dy * invR
  const tangX = -dirY
  const tangY = dirX

  const soften = 0.052
  const baseCurve = 1 / (dr + soften) - 1 / (reach + soften)
  const deflect = baseCurve * 0.027 * prox * geom.lensStrength
  const frameDrag = Math.exp(-dr / 0.075) * 0.014 * geom.lensStrength * prox

  const invAspect = 1 / Math.max(geom.aspect, 0.001)
  const offX = -(dirX * deflect + tangX * frameDrag) * invAspect
  const offY = -(dirY * deflect + tangY * frameDrag)

  return {
    u: applyBoundedOffset(uvX, offX),
    v: applyBoundedOffset(uvY, offY),
  }
}

function pushOutsideHorizon(u: number, v: number, geom: BlackHoleGeometry, minDr: number) {
  const dx = (u - geom.cx) * geom.aspect
  const dy = v - geom.cy
  const r = Math.hypot(dx, dy)
  if (r >= geom.rh + minDr) return { u, v }
  const inv = 1 / Math.max(r, 1e-5)
  const targetR = geom.rh + minDr
  return {
    u: geom.cx + (dx * inv * targetR) / geom.aspect,
    v: geom.cy + dy * inv * targetR,
  }
}

/**
 * Exact forward black-hole lens lookup (2x2 damped Newton inverse of `unlensBlackHoleUv`):
 * given a pre-lens scene UV, returns the visible screen UV where `blackHole.wgsl` renders it.
 */
export function lensBlackHoleUv(sceneU: number, sceneV: number, geom: BlackHoleGeometry): { u: number; v: number } {
  let { u, v } = pushOutsideHorizon(sceneU, sceneV, geom, 0.04)
  const eps = 1e-4
  for (let i = 0; i < 10; i++) {
    const f0 = unlensBlackHoleUv(u, v, geom)
    if (!f0) {
      ;({ u, v } = pushOutsideHorizon(u, v, geom, 0.01))
      continue
    }
    const eu = sceneU - f0.u
    const ev = sceneV - f0.v
    if (eu * eu + ev * ev < 1e-12) break
    const fu = unlensBlackHoleUv(u + eps, v, geom) ?? f0
    const fv = unlensBlackHoleUv(u, v + eps, geom) ?? f0
    const j00 = (fu.u - f0.u) / eps
    const j10 = (fu.v - f0.v) / eps
    const j01 = (fv.u - f0.u) / eps
    const j11 = (fv.v - f0.v) / eps
    const det = j00 * j11 - j01 * j10
    if (Math.abs(det) < 1e-8) break
    let du = (j11 * eu - j01 * ev) / det
    let dv = (-j10 * eu + j00 * ev) / det
    const step = Math.hypot(du, dv)
    if (step > 0.08) {
      const scale = 0.08 / step
      du *= scale
      dv *= scale
    }
    ;({ u, v } = pushOutsideHorizon(u + du, v + dv, geom, 0.0005))
  }
  return { u, v }
}

type RectBox = { left: number; top: number; width: number; height: number }
type BoxInsetFractions = { left: number; top: number; right: number; bottom: number }

/**
 * Computes a CSS `matrix3d(...)` transform (requiring `transform-origin: 0 0`) that warps a DOM
 * box at `restBox` onto the forward-lensed screen quad of `skyBox` under `geom`.
 */
export function computeLensedBoxMatrix3d(
  restBox: RectBox,
  skyBox: RectBox,
  viewportW: number,
  viewportH: number,
  geom: BlackHoleGeometry,
  inset: BoxInsetFractions = { left: 0, top: 0, right: 1, bottom: 1 },
): string | null {
  if (viewportW <= 1 || viewportH <= 1 || restBox.width <= 1 || restBox.height <= 1) return null
  const leftU = (skyBox.left + skyBox.width * inset.left) / viewportW
  const rightU = (skyBox.left + skyBox.width * inset.right) / viewportW
  const topV = (skyBox.top + skyBox.height * inset.top) / viewportH
  const bottomV = (skyBox.top + skyBox.height * inset.bottom) / viewportH

  const mapCorner = (u: number, v: number) => {
    const lensed = lensBlackHoleUv(u, v, geom)
    return {
      x: lensed.u * viewportW - restBox.left,
      y: lensed.v * viewportH - restBox.top,
    }
  }

  const p0 = mapCorner(leftU, topV)
  const p1 = mapCorner(rightU, topV)
  const p2 = mapCorner(rightU, bottomV)
  const p3 = mapCorner(leftU, bottomV)

  const dx1 = p1.x - p2.x
  const dx2 = p3.x - p2.x
  const sx = p0.x - p1.x + p2.x - p3.x
  const dy1 = p1.y - p2.y
  const dy2 = p3.y - p2.y
  const sy = p0.y - p1.y + p2.y - p3.y
  const det = dx1 * dy2 - dx2 * dy1
  if (!Number.isFinite(det) || Math.abs(det) < 1e-3) return null

  const g = (sx * dy2 - sy * dx2) / det
  const h = (dx1 * sy - dy1 * sx) / det
  const invW = 1 / restBox.width
  const invH = 1 / restBox.height

  const a = (p1.x - p0.x + g * p1.x) * invW
  const b = (p3.x - p0.x + h * p3.x) * invH
  const c = p0.x
  const d = (p1.y - p0.y + g * p1.y) * invW
  const e = (p3.y - p0.y + h * p3.y) * invH
  const f = p0.y
  const h20 = g * invW
  const h21 = h * invH
  const values = [a, d, 0, h20, b, e, 0, h21, 0, 0, 1, 0, c, f, 0, 1]
  if (values.some(val => !Number.isFinite(val))) return null
  return `matrix3d(${values.map(val => val.toFixed(6)).join(',')})`
}

/**
 * Single source of truth for the black hole event horizon geometry as a function of
 * scroll progress (0..1) and viewport aspect ratio — shared between the WebGPU lensing
 * shader and the CSS `clip-path: circle(...)` revealing the dark site inside the horizon.
 */
export function computeBlackHoleGeometry(scrollRaw: number, aspectRaw: number): BlackHoleGeometry {
  const scroll = clamp01(scrollRaw)
  const aspect = Math.max(0.45, Math.min(3.0, aspectRaw))

  // At scroll = 0: massive black hole centered horizontally just below the bottom fold,
  // with its pitch-black event horizon and critical photon ring cresting ~5.4% above the
  // bottom edge so visitors immediately see it is cut off below the fold.
  const rhStart = Math.max(1.12, aspect * 0.7)
  // At scroll = 1: horizon centered on screen with radius comfortably swallowing all 4 corners.
  const rhFull = Math.max(rhStart, Math.hypot(aspect * 0.5, 0.5) + 0.28)

  const rise = clamp01(scroll / 0.92)
  // Balanced linear-eased climb so the horizon sweeps steadily across the full scroll runway:
  // s=0: cresting ~5.4% above bottom; s=0.25: ~26% up; s=0.50: ~58% up; s=0.88+: swallows all 4 corners.
  const ease = rise * 0.65 + rise * rise * (3 - 2 * rise) * 0.35

  const rh = rhStart + (rhFull - rhStart) * (rise * rise)
  const cyStart = rhStart + 0.946
  const cyEnd = 0.5
  const cy = cyStart + (cyEnd - cyStart) * ease

  // Subtle, eerie gravitational warp at rest; amplifies cleanly as the horizon climbs into frame.
  const lensStrength = 0.9 + smoothstep(0.02, 0.45, scroll) * 0.42
  // Crisp Interstellar photon ring already legible on the peeking crest at scroll=0; full intensity on scroll.
  const ringIntensity = 0.68 + smoothstep(0.01, 0.22, scroll) * 0.45

  return {
    cx: 0.5,
    cy,
    rh,
    aspect,
    lensStrength,
    ringIntensity,
    scroll,
  }
}

/**
 * Mirror exit horizon geometry at the bottom of the landing page:
 * - `exit = 0`: pitch-black event horizon swallows all 4 corners (seamless #000000 throat).
 * - `exit ~ 0.15..0.85`: curved golden horizon sweeps upward from the bottom, revealing the
 *   Moon -> Earth mirror bridge and closing Explore CTA below.
 * - `exit = 1`: horizon settles cresting ~5.4% down from the top edge — exact upside-down
 *   mirror of the opening hero's bottom black-hole crest.
 */
export function computeExitBlackHoleGeometry(exitRaw: number, aspectRaw: number): BlackHoleGeometry {
  const exit = clamp01(exitRaw)
  const aspect = Math.max(0.45, Math.min(3.0, aspectRaw))

  const rhMin = Math.max(1.12, aspect * 0.7)
  const rhFull = Math.max(rhMin, Math.hypot(aspect * 0.5, 0.5) + 0.28)

  const settle = clamp01(exit / 0.92)
  const rh = rhFull + (rhMin - rhFull) * (1 - (1 - settle) * (1 - settle))

  // Start just past full 4-corner coverage (zero scroll dead-zone) and settle cresting ~5.4%
  // down from the top edge, mirroring computeBlackHoleGeometry's resting bottom crest.
  const halfSpan = aspect * 0.5
  const cornerVert = Math.sqrt(Math.max(0.01, rhFull * rhFull - halfSpan * halfSpan))
  const cyStart = 1 - cornerVert + 0.06
  const cyEnd = -(rhMin - 0.054)
  const ease = settle * 0.58 + settle * settle * (3 - 2 * settle) * 0.42
  const cy = cyStart + (cyEnd - cyStart) * ease

  // Match the top hero's resting lens warp (0.90) and photon-ring intensity (0.68) at exit = 1.
  const lensStrength = 0.9 + smoothstep(0.96, 0.45, exit) * 0.42
  const ringIntensity = 0.68 + smoothstep(0.98, 0.55, exit) * 0.45

  return {
    cx: 0.5,
    cy,
    rh,
    aspect,
    lensStrength,
    ringIntensity,
    scroll: exit,
  }
}

type BlackHolePipeline = {
  pipeline: GPURenderPipeline
  layout: GPUBindGroupLayout
}

const pipelineCache = new WeakMap<GPUDevice, Promise<BlackHolePipeline>>()

function getBlackHolePipeline(device: GPUDevice): Promise<BlackHolePipeline> {
  let pending = pipelineCache.get(device)
  if (!pending) {
    pending = (async () => {
      const module = await shaderModule(device, 'Hero black hole gravitational lens shader', blackHoleShader)
      const layout = device.createBindGroupLayout({
        label: 'Hero black hole lens layout',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      })
      const pipeline = await device.createRenderPipelineAsync({
        label: 'Hero black hole gravitational lens',
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        vertex: { module, entryPoint: 'screenVertex' },
        fragment: {
          module,
          entryPoint: 'lensFragment',
          targets: [{ format: 'rgba16float' }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      })
      return { pipeline, layout }
    })()
    pipelineCache.set(device, pending)
    void pending.catch(() => {
      if (pipelineCache.get(device) === pending) pipelineCache.delete(device)
    })
  }
  return pending
}

export type BlackHolePassFrame = {
  width: number
  height: number
  timeSeconds: number
  geom: BlackHoleGeometry
  cue?: BlackHoleCueState
}

export class BlackHoleLensPass {
  private readonly uniformData = new Float32Array(BLACK_HOLE_UNIFORM_LAYOUT.floatSize)
  private readonly uniformBuffer: GPUBuffer
  private readonly linearSampler: GPUSampler
  private output: { texture: GPUTexture; view: GPUTextureView; width: number; height: number } | null = null
  private boundSourceView: GPUTextureView | null = null
  private bindGroup: GPUBindGroup | null = null
  private destroyed = false

  private constructor(
    private readonly device: GPUDevice,
    private readonly gpu: BlackHolePipeline,
  ) {
    this.uniformBuffer = device.createBuffer({
      label: 'Hero black hole lens uniforms',
      size: this.uniformData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.linearSampler = device.createSampler({
      label: 'Hero black hole linear sampler',
      minFilter: 'linear',
      magFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
  }

  static async create(device: GPUDevice) {
    const gpu = await getBlackHolePipeline(device)
    return new BlackHoleLensPass(device, gpu)
  }

  private ensureOutput(width: number, height: number) {
    if (!this.output || this.output.width !== width || this.output.height !== height) {
      this.output?.texture.destroy()
      const texture = this.device.createTexture({
        label: 'Hero black hole lensed HDR scene',
        size: [width, height],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      })
      this.output = { texture, view: texture.createView(), width, height }
    }
    return this.output.view
  }

  private getBindGroup(sceneView: GPUTextureView) {
    if (!this.bindGroup || this.boundSourceView !== sceneView) {
      this.bindGroup = this.device.createBindGroup({
        layout: this.gpu.layout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: sceneView },
          { binding: 2, resource: this.linearSampler },
        ],
      })
      this.boundSourceView = sceneView
    }
    return this.bindGroup
  }

  apply(
    encoder: GPUCommandEncoder,
    sceneView: GPUTextureView,
    { width, height, timeSeconds, geom, cue }: BlackHolePassFrame,
  ): GPUTextureView | null {
    if (this.destroyed || width < 2 || height < 2) return null
    if (geom.scroll <= 0.0005 && geom.lensStrength <= 0.0005 && geom.ringIntensity <= 0.0005) return null
    const outputView = this.ensureOutput(width, height)
    const bindGroup = this.getBindGroup(sceneView)

    const out = this.uniformData
    const { hole, params, cue: cueBase, viewportHeightPx } = blackHoleOffsets
    out[hole + holeOffsets.center] = geom.cx
    out[hole + holeOffsets.center + 1] = geom.cy
    out[hole + holeOffsets.rh] = geom.rh
    out[hole + holeOffsets.aspect] = geom.aspect
    out[params + lensOffsets.timeSeconds] = timeSeconds
    out[params + lensOffsets.scrollProgress] = geom.scroll
    out[params + lensOffsets.lensStrength] = geom.lensStrength
    out[params + lensOffsets.ringIntensity] = geom.ringIntensity
    out[cueBase + cueOffsets.hoverUv] = cue ? cue.hoverU : 0.5
    out[cueBase + cueOffsets.hoverUv + 1] = cue ? cue.hoverV : 0.5
    out[cueBase + cueOffsets.opacity] = cue ? cue.opacity : 0
    out[cueBase + cueOffsets.direction] = cue ? cue.direction : 1
    out[cueBase + cueOffsets.hoverStrength] = cue ? cue.hoverStrength : 0
    out[cueBase + cueOffsets.dpr] = cue ? cue.dpr : 1
    out[cueBase + cueOffsets.reducedMotion] = cue?.reducedMotion ? 1 : 0
    out[cueBase + cueOffsets._pad] = 0
    out[viewportHeightPx] = height
    this.device.queue.writeBuffer(this.uniformBuffer, 0, out)

    const pass = encoder.beginRenderPass({
      label: 'Hero black hole gravitational lens',
      colorAttachments: [{ view: outputView, loadOp: 'clear', storeOp: 'store' }],
    })
    pass.setPipeline(this.gpu.pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.draw(3)
    pass.end()
    return outputView
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.output?.texture.destroy()
    this.uniformBuffer.destroy()
  }
}
