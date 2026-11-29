import { CTA_INPUT_LAYOUT, TITLE_UNIFORM_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import {
  type CtaPipelines,
  EDGE_FLOATS,
  getTitlePipelines,
  STAR_FLOATS,
  type TitleFrame,
  type TitleStageRect,
  type ViewPoint,
} from './constellationTitleGpu.ts'
import { StardustOverlayCore, type StardustProjection } from './stardustOverlayCore.ts'
import {
  CTA_EDGES,
  CTA_PAD,
  CTA_STARS,
  CTA_VIEW_H,
  CTA_VIEW_W,
  getCtaDustAssets,
  type TitleDustAssets,
} from './stardustRasterizer.ts'

const cta = TITLE_UNIFORM_LAYOUT.offsets.cta
const ctaOffsets = CTA_INPUT_LAYOUT.offsets

const CTA_LAYOUT = {
  viewWidth: CTA_VIEW_W,
  viewHeight: CTA_VIEW_H,
  pad: CTA_PAD,
  stars: CTA_STARS,
  edgeCapacity: CTA_EDGES.length,
}

function insideCta(view: ViewPoint | null) {
  return view !== null && view.x >= -6 && view.x <= CTA_VIEW_W + 6 && view.y >= -6 && view.y <= CTA_VIEW_H + 6
}

export class StardustCtaOverlay {
  private readonly core: StardustOverlayCore
  private readonly renderPipelines
  private readonly dustBindGroup: GPUBindGroup
  private readonly renderBindGroup: GPUBindGroup
  private hovered = false
  private focused = false
  private pressed = false
  private hoverLevel = 0
  private pressedLevel = 0
  private hitTestReady = false
  private readonly hitContext: StardustProjection & { stageRect: TitleStageRect } = {
    stageRect: { leftPx: 0, topPx: 0, widthPx: 0, heightPx: 0 },
    canvasRect: { left: 0, top: 0, width: 0, height: 0 },
    width: 0,
    height: 0,
  }
  private readonly projectedStars = CTA_STARS.map(st => ({ x: st.x, y: st.y }))

  private constructor(
    device: GPUDevice,
    private readonly pipelines: CtaPipelines,
    assets: TitleDustAssets,
  ) {
    this.core = new StardustOverlayCore(device, 'Hero CTA', CTA_LAYOUT, assets)
    const { buffers } = this.core
    this.renderPipelines = {
      dustRender: pipelines.ctaDustRender,
      edgeRender: pipelines.ctaEdgeRender,
      starRender: pipelines.ctaStarRender,
    }
    this.dustBindGroup = device.createBindGroup({
      layout: pipelines.ctaDustLayout,
      entries: [
        { binding: 0, resource: { buffer: buffers.uniforms } },
        { binding: 1, resource: { buffer: buffers.dustHome } },
        { binding: 5, resource: { buffer: buffers.dustState } },
      ],
    })
    this.renderBindGroup = device.createBindGroup({
      layout: pipelines.ctaRenderLayout,
      entries: [
        { binding: 0, resource: { buffer: buffers.uniforms } },
        { binding: 1, resource: { buffer: buffers.stars } },
        { binding: 3, resource: { buffer: buffers.edges } },
        { binding: 4, resource: { buffer: buffers.dustHome } },
        { binding: 7, resource: { buffer: buffers.dustState } },
      ],
    })
  }

  static async create(device: GPUDevice) {
    const [pipelines, assets] = await Promise.all([getTitlePipelines(device), getCtaDustAssets()])
    if (!pipelines.cta) throw new Error('Hero stardust CTA pipelines unavailable')
    return new StardustCtaOverlay(device, pipelines.cta, assets)
  }

  setPointer(clientX: number | null, clientY: number | null) {
    this.core.setPointer(clientX, clientY)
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
    return this.hitTestReady && insideCta(this.core.clientView(clientX, clientY, ctx.stageRect, ctx))
  }

  prepare(encoder: GPUCommandEncoder, stageRect: TitleStageRect, frame: TitleFrame) {
    const core = this.core
    const dt = core.beginFrame(stageRect, frame)
    this.hitTestReady = dt !== null
    if (dt === null) return
    const hit = this.hitContext
    hit.stageRect.leftPx = stageRect.leftPx
    hit.stageRect.topPx = stageRect.topPx
    hit.stageRect.widthPx = stageRect.widthPx
    hit.stageRect.heightPx = stageRect.heightPx
    hit.canvasRect = frame.canvasRect
    hit.width = frame.width
    hit.height = frame.height
    hit.blackHole = frame.blackHole

    this.updateInteraction(insideCta(core.pointerView(stageRect, frame)), dt, frame.reducedMotion)
    // Nudge the constellation arrow forward during hover and press.
    const arrowAdvance = this.hoverLevel * 6.5 + this.pressedLevel * 2.5
    core.syncGeometry(frame.ratio, arrowAdvance, this.writeStars, this.writeEdges)
    core.writeFrame(stageRect, frame, dt, 0.22)
    this.writeStreamUniforms(stageRect, frame)
    core.uploadUniforms()

    const compute = encoder.beginComputePass({ label: 'Hero CTA stardust simulation' })
    compute.setPipeline(this.pipelines.ctaDustCompute)
    compute.setBindGroup(0, this.dustBindGroup)
    compute.dispatchWorkgroups(Math.ceil(core.dustCount / 128))
    compute.end()
    core.prepared = true
  }

  private writeStreamUniforms(stageRect: TitleStageRect, frame: TitleFrame) {
    const { width, height, blackHole } = frame
    const sinkPxX = (blackHole ? blackHole.cx : 0.5) * width
    const sinkPxY = (blackHole ? blackHole.cy : 2.155) * height
    const sinkViewX = ((sinkPxX - stageRect.leftPx) / stageRect.widthPx) * CTA_VIEW_W
    const sinkViewY = ((sinkPxY - stageRect.topPx) / stageRect.heightPx) * CTA_VIEW_H
    const horizonViewR = (((blackHole ? blackHole.rh : 1.12) * height) / stageRect.heightPx) * CTA_VIEW_H
    const bottomViewY = ((height - stageRect.topPx) / stageRect.heightPx) * CTA_VIEW_H
    const out = this.core.uniforms
    out[cta + ctaOffsets.sinkPos] = sinkViewX
    out[cta + ctaOffsets.sinkPos + 1] = sinkViewY
    out[cta + ctaOffsets.horizonViewR] = horizonViewR
    out[cta + ctaOffsets.bottomViewY] = bottomViewY
    out[cta + ctaOffsets.hover] = this.hoverLevel
    out[cta + ctaOffsets.pressed] = this.pressedLevel
  }

  private updateInteraction(pointerInside: boolean, dt: number, reducedMotion: boolean) {
    // Use the lensed hit test whenever client coordinates are available.
    const pointerHover = this.core.hasPointer ? pointerInside : this.hovered
    const targetHover = pointerHover || this.focused ? 1 : 0
    const hoverRate = targetHover > this.hoverLevel ? 10.5 : 5.5
    this.hoverLevel += (targetHover - this.hoverLevel) * (reducedMotion ? 1 : 1 - Math.exp(-dt * hoverRate))
    const targetPressed = this.pressed ? 1 : 0
    this.pressedLevel += (targetPressed - this.pressedLevel) * (reducedMotion ? 1 : 1 - Math.exp(-dt * 18))
  }

  private readonly writeStars = (arrowAdvance: number) => {
    const { parallax, starData } = this.core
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
      starData[sOff] = px
      starData[sOff + 1] = py
      sOff += STAR_FLOATS
    }
  }

  private readonly writeEdges = (ratio: number) => {
    const { edgeData } = this.core
    let eOff = 0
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
      edgeData[eOff++] = a.x + ux * pad
      edgeData[eOff++] = a.y + uy * pad
      edgeData[eOff++] = b.x - ux * pad
      edgeData[eOff++] = b.y - uy * pad
      edgeData[eOff++] = i >= 2 ? 0.24 : 0.14
      edgeData[eOff++] = 0.72 * ratio
      edgeData[eOff++] = 0
      edgeData[eOff++] = 0
    }
    return eOff / EDGE_FLOATS
  }

  draw(pass: GPURenderPassEncoder) {
    this.core.draw(pass, this.renderBindGroup, this.renderPipelines)
  }

  destroy() {
    this.core.destroy()
  }
}
