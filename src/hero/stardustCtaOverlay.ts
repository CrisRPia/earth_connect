import { CTA_INPUT_LAYOUT, TITLE_UNIFORM_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import { unlensBlackHoleUv } from './blackHoleLens.ts'
import { MAX_PARALLAX_X, MAX_PARALLAX_Y } from './constellationData.ts'
import {
  type CanvasBounds,
  createTitleUniformData,
  type CtaPipelines,
  EDGE_FLOATS,
  getTitlePipelines,
  initStarRecord,
  NO_PARALLAX,
  STAR_FLOATS,
  type TitleFrame,
  type TitleStageRect,
  type ViewPoint,
  writeTitleFrameUniforms,
} from './constellationTitleGpu.ts'
import { CTA_EDGES, CTA_PAD, CTA_STARS, CTA_VIEW_H, CTA_VIEW_W, getCtaDustAssets } from './stardustRasterizer.ts'

const cta = TITLE_UNIFORM_LAYOUT.offsets.cta
const ctaOffsets = CTA_INPUT_LAYOUT.offsets

export class StardustCtaOverlay {
  private readonly uniformData: Float32Array<ArrayBuffer>
  private readonly uniformBuffer: GPUBuffer
  private readonly starData = new Float32Array(CTA_STARS.length * STAR_FLOATS)
  private readonly starBuffer: GPUBuffer
  private readonly edgeData = new Float32Array(CTA_EDGES.length * EDGE_FLOATS)
  private readonly edgeBuffer: GPUBuffer
  private readonly dustHomeBuffer: GPUBuffer
  private readonly dustStateBuffer: GPUBuffer
  private readonly dustCount: number

  private readonly dustBindGroup: GPUBindGroup
  private readonly renderBindGroup: GPUBindGroup

  private prepared = false
  private destroyed = false
  private pointerClient: { x: number; y: number } | null = null
  private smoothParallax = { x: 0, y: 0 }
  private lastEdgeCount = 0
  private lastTime = -1
  private hovered = false
  private focused = false
  private pressed = false
  private hoverLevel = 0
  private pressedLevel = 0
  private starsUploaded = false
  private lastStarKeyX = 0
  private lastStarKeyY = 0
  private lastArrowAdvance = 0
  private edgesUploaded = false
  private lastEdgeRatio = 0
  private hitTestReady = false
  private readonly hitContext: Pick<TitleFrame, 'canvasRect' | 'width' | 'height' | 'blackHole'> & {
    stageRect: TitleStageRect
  } = {
    stageRect: { leftPx: 0, topPx: 0, widthPx: 0, heightPx: 0 },
    canvasRect: { left: 0, top: 0, width: 0, height: 0 },
    width: 0,
    height: 0,
  }
  private readonly projectedStars = CTA_STARS.map(st => ({ x: st.x, y: st.y }))

  private constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: CtaPipelines,
    assets: { dustCount: number; dustHomeData: Float32Array; dustInitState: Float32Array },
  ) {
    this.dustCount = assets.dustCount
    this.uniformData = createTitleUniformData(CTA_VIEW_W, CTA_VIEW_H, CTA_PAD, this.dustCount)

    let sOff = 0
    for (const st of CTA_STARS) {
      sOff = initStarRecord(this.starData, sOff, st, st.spiked)
    }

    this.uniformBuffer = device.createBuffer({
      label: 'Hero CTA uniforms',
      size: this.uniformData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.starBuffer = device.createBuffer({
      label: 'Hero CTA stars storage',
      size: this.starData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.edgeBuffer = device.createBuffer({
      label: 'Hero CTA edges storage',
      size: this.edgeData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.dustHomeBuffer = device.createBuffer({
      label: 'Hero CTA dust home storage',
      size: assets.dustHomeData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.dustHomeBuffer, 0, assets.dustHomeData)

    this.dustStateBuffer = device.createBuffer({
      label: 'Hero CTA dust state storage',
      size: assets.dustInitState.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.dustStateBuffer, 0, assets.dustInitState)

    this.dustBindGroup = device.createBindGroup({
      layout: pipelines.ctaDustLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.dustHomeBuffer } },
        { binding: 5, resource: { buffer: this.dustStateBuffer } },
      ],
    })
    this.renderBindGroup = device.createBindGroup({
      layout: pipelines.ctaRenderLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.starBuffer } },
        { binding: 3, resource: { buffer: this.edgeBuffer } },
        { binding: 4, resource: { buffer: this.dustHomeBuffer } },
        { binding: 7, resource: { buffer: this.dustStateBuffer } },
      ],
    })
  }

  static async create(device: GPUDevice) {
    const [pipelines, assets] = await Promise.all([getTitlePipelines(device), getCtaDustAssets()])
    if (!pipelines.cta) throw new Error('Hero stardust CTA pipelines unavailable')
    return new StardustCtaOverlay(device, pipelines.cta, assets)
  }

  setPointer(clientX: number | null, clientY: number | null) {
    this.pointerClient = clientX === null || clientY === null ? null : { x: clientX, y: clientY }
  }

  setHovered(hovered: boolean) {
    this.hovered = hovered
  }

  setFocused(focused: boolean) {
    this.focused = focused
  }

  setPressed(pressed: boolean) {
    this.pressed = pressed
  }

  /** Lensed-aware pointer hit test matching the visible GPU CTA stardust bounds. */
  hitTestClient(clientX: number, clientY: number): boolean {
    const ctx = this.hitContext
    if (!this.hitTestReady || ctx.canvasRect.width <= 0 || ctx.canvasRect.height <= 0) return false
    const screenU = (clientX - ctx.canvasRect.left) / ctx.canvasRect.width
    const screenV = (clientY - ctx.canvasRect.top) / ctx.canvasRect.height
    const sceneUv = ctx.blackHole ? unlensBlackHoleUv(screenU, screenV, ctx.blackHole) : { u: screenU, v: screenV }
    if (!sceneUv) return false
    const localPxX = sceneUv.u * ctx.width - ctx.stageRect.leftPx
    const localPxY = sceneUv.v * ctx.height - ctx.stageRect.topPx
    const viewX = (localPxX / ctx.stageRect.widthPx) * CTA_VIEW_W
    const viewY = (localPxY / ctx.stageRect.heightPx) * CTA_VIEW_H
    return viewX >= -6 && viewX <= CTA_VIEW_W + 6 && viewY >= -6 && viewY <= CTA_VIEW_H + 6
  }

  prepare(encoder: GPUCommandEncoder, stageRect: TitleStageRect, frame: TitleFrame) {
    const { ratio, timeSeconds, reducedMotion, opacity = 1 } = frame
    this.prepared = false
    if (this.destroyed || opacity <= 0.001 || stageRect.widthPx < 2 || stageRect.heightPx < 2) {
      this.hitTestReady = false
      return
    }
    const hit = this.hitContext
    hit.stageRect.leftPx = stageRect.leftPx
    hit.stageRect.topPx = stageRect.topPx
    hit.stageRect.widthPx = stageRect.widthPx
    hit.stageRect.heightPx = stageRect.heightPx
    hit.canvasRect = frame.canvasRect
    hit.width = frame.width
    hit.height = frame.height
    hit.blackHole = frame.blackHole
    this.hitTestReady = true

    const dt = this.lastTime < 0 ? 1 / 60 : Math.min(0.05, Math.max(0.001, timeSeconds - this.lastTime))
    this.lastTime = timeSeconds
    this.updateInteraction(frame.canvasRect, dt, reducedMotion)
    const parallax = reducedMotion ? NO_PARALLAX : this.smoothParallax

    // Gently nudge the ↗ constellation arrow tip forward along its travel vector on hover for tactile button affordance.
    const arrowAdvance = this.hoverLevel * 6.5 + this.pressedLevel * 2.5
    const starsDirty =
      !this.starsUploaded ||
      Math.abs(parallax.x - this.lastStarKeyX) > 1e-6 ||
      Math.abs(parallax.y - this.lastStarKeyY) > 1e-6 ||
      Math.abs(arrowAdvance - this.lastArrowAdvance) > 1e-6
    if (starsDirty) this.uploadStars(parallax, arrowAdvance)
    if (!this.edgesUploaded || starsDirty || Math.abs(ratio - this.lastEdgeRatio) > 1e-6) this.uploadEdges(ratio)

    const outlineShiftX = -parallax.x * 0.22 * MAX_PARALLAX_X
    const outlineShiftY = -parallax.y * 0.22 * MAX_PARALLAX_Y
    writeTitleFrameUniforms(this.uniformData, stageRect, frame, dt, outlineShiftX, outlineShiftY)
    this.writeStreamUniforms(stageRect, frame)
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData)

    const compute = encoder.beginComputePass({ label: 'Hero CTA stardust simulation' })
    compute.setPipeline(this.pipelines.ctaDustCompute)
    compute.setBindGroup(0, this.dustBindGroup)
    compute.dispatchWorkgroups(Math.ceil(this.dustCount / 128))
    compute.end()
    this.prepared = true
  }

  private writeStreamUniforms(stageRect: TitleStageRect, frame: TitleFrame) {
    const { width, height, blackHole } = frame
    const sinkPxX = (blackHole ? blackHole.cx : 0.5) * width
    const sinkPxY = (blackHole ? blackHole.cy : 2.155) * height
    const sinkViewX = ((sinkPxX - stageRect.leftPx) / stageRect.widthPx) * CTA_VIEW_W
    const sinkViewY = ((sinkPxY - stageRect.topPx) / stageRect.heightPx) * CTA_VIEW_H
    const horizonViewR = (((blackHole ? blackHole.rh : 1.12) * height) / stageRect.heightPx) * CTA_VIEW_H
    const bottomViewY = ((height - stageRect.topPx) / stageRect.heightPx) * CTA_VIEW_H
    const out = this.uniformData
    out[cta + ctaOffsets.sinkPos] = sinkViewX
    out[cta + ctaOffsets.sinkPos + 1] = sinkViewY
    out[cta + ctaOffsets.horizonViewR] = horizonViewR
    out[cta + ctaOffsets.bottomViewY] = bottomViewY
    out[cta + ctaOffsets.hover] = this.hoverLevel
    out[cta + ctaOffsets.pressed] = this.pressedLevel
  }

  private updateInteraction(canvasRect: CanvasBounds, dt: number, reducedMotion: boolean) {
    const parallaxLerp = reducedMotion ? 1 : 1 - Math.exp(-dt * 3.8)

    let targetParX = 0
    let targetParY = 0
    let pointerInside = false

    if (this.pointerClient && canvasRect.width > 0 && canvasRect.height > 0) {
      const screenU = (this.pointerClient.x - canvasRect.left) / canvasRect.width
      const screenV = (this.pointerClient.y - canvasRect.top) / canvasRect.height
      if (!reducedMotion) {
        targetParX = screenU * 2 - 1
        targetParY = screenV * 2 - 1
      }
      pointerInside = this.hitTestClient(this.pointerClient.x, this.pointerClient.y)
    }

    this.smoothParallax.x += (targetParX - this.smoothParallax.x) * parallaxLerp
    this.smoothParallax.y += (targetParY - this.smoothParallax.y) * parallaxLerp

    // Smooth cohesive whole-button hover & press charge (never flees from cursor!).
    // When pointer coordinates are tracked, use the lensed-aware `pointerInside` check so
    // hovering inside the black hole void never triggers the hidden CTA behind it.
    const pointerHover = this.pointerClient ? pointerInside : this.hovered
    const targetHover = pointerHover || this.focused ? 1 : 0
    const hoverRate = targetHover > this.hoverLevel ? 10.5 : 5.5
    this.hoverLevel += (targetHover - this.hoverLevel) * (reducedMotion ? 1 : 1 - Math.exp(-dt * hoverRate))
    const targetPressed = this.pressed ? 1 : 0
    this.pressedLevel += (targetPressed - this.pressedLevel) * (reducedMotion ? 1 : 1 - Math.exp(-dt * 18))
  }

  private uploadStars(parallax: ViewPoint, arrowAdvance: number) {
    const arrowDx = arrowAdvance * 0.94
    const arrowDy = arrowAdvance * -0.34
    let sOff = 0
    for (let idx = 0; idx < CTA_STARS.length; idx++) {
      const st = CTA_STARS[idx]
      const isArrowStar = idx >= 3
      const px = st.x + parallax.x * (st.z - 0.5) * 2.2 + (isArrowStar ? arrowDx : 0)
      const py = st.y + parallax.y * (st.z - 0.5) * 1.6 + (isArrowStar ? arrowDy : 0)
      this.projectedStars[idx].x = px
      this.projectedStars[idx].y = py
      this.starData[sOff] = px
      this.starData[sOff + 1] = py
      sOff += STAR_FLOATS
    }
    this.device.queue.writeBuffer(this.starBuffer, 0, this.starData)
    this.starsUploaded = true
    this.lastStarKeyX = parallax.x
    this.lastStarKeyY = parallax.y
    this.lastArrowAdvance = arrowAdvance
  }

  private uploadEdges(ratio: number) {
    let eOff = 0
    let edgeCount = 0
    for (const [i, j] of CTA_EDGES) {
      const a = this.projectedStars[i]
      const b = this.projectedStars[j]
      const dx = b.x - a.x
      const dy = b.y - a.y
      const len = Math.hypot(dx, dy)
      if (len < 6) continue
      const pad = Math.min(3.5, len * 0.14)
      const ux = dx / len
      const uy = dy / len
      this.edgeData[eOff++] = a.x + ux * pad
      this.edgeData[eOff++] = a.y + uy * pad
      this.edgeData[eOff++] = b.x - ux * pad
      this.edgeData[eOff++] = b.y - uy * pad
      this.edgeData[eOff++] = i >= 2 ? 0.24 : 0.14
      this.edgeData[eOff++] = 0.72 * ratio
      this.edgeData[eOff++] = 0
      this.edgeData[eOff++] = 0
      edgeCount++
    }
    this.lastEdgeCount = edgeCount
    this.edgesUploaded = true
    this.lastEdgeRatio = ratio
    if (edgeCount > 0) {
      this.device.queue.writeBuffer(this.edgeBuffer, 0, this.edgeData.subarray(0, edgeCount * EDGE_FLOATS))
    }
  }

  draw(pass: GPURenderPassEncoder) {
    if (this.destroyed || !this.prepared) return
    this.prepared = false
    pass.setBindGroup(0, this.renderBindGroup)

    pass.setPipeline(this.pipelines.ctaDustRender)
    pass.draw(6, this.dustCount)

    if (this.lastEdgeCount > 0) {
      pass.setPipeline(this.pipelines.ctaEdgeRender)
      pass.draw(6, this.lastEdgeCount)
    }

    pass.setPipeline(this.pipelines.ctaStarRender)
    pass.draw(6, CTA_STARS.length)
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.uniformBuffer.destroy()
    this.starBuffer.destroy()
    this.edgeBuffer.destroy()
    this.dustHomeBuffer.destroy()
    this.dustStateBuffer.destroy()
  }
}
