import { unlensBlackHoleUv } from './blackHoleLens.ts'
import { MAX_PARALLAX_X, MAX_PARALLAX_Y } from './constellationData.ts'
import {
  type CanvasBounds,
  createTitleUniformData,
  EDGE_FLOATS,
  initStarRecord,
  STAR_FLOATS,
  type TitleFrame,
  type TitleStageRect,
  type ViewPoint,
  writeTitleFrameUniforms,
} from './constellationTitleGpu.ts'
import type { TitleDustAssets } from './stardustRasterizer.ts'

export type StardustBuffers = {
  uniforms: GPUBuffer
  stars: GPUBuffer
  edges: GPUBuffer
  dustHome: GPUBuffer
  dustState: GPUBuffer
}

type StardustStar = Parameters<typeof initStarRecord>[2] & { spiked: boolean }
export type StardustProjection = Pick<TitleFrame, 'canvasRect' | 'width' | 'height' | 'blackHole'>
type StardustRenderPipelines = {
  dustRender: GPURenderPipeline
  edgeRender: GPURenderPipeline
  starRender: GPURenderPipeline
}

type StardustLayout = {
  viewWidth: number
  viewHeight: number
  pad: number
  stars: readonly StardustStar[]
  edgeCapacity: number
}

function clientUv({ x, y }: ViewPoint, bounds: CanvasBounds) {
  if (bounds.width <= 0 || bounds.height <= 0) return null
  return { u: (x - bounds.left) / bounds.width, v: (y - bounds.top) / bounds.height }
}

export class StardustOverlayCore {
  readonly buffers: StardustBuffers
  readonly uniforms: Float32Array<ArrayBuffer>
  readonly starData: Float32Array<ArrayBuffer>
  readonly edgeData: Float32Array<ArrayBuffer>
  readonly parallax = { x: 0, y: 0 }
  readonly dustCount: number
  prepared = false
  private destroyed = false
  private pointerClient: ViewPoint | null = null
  private pointerUv: ReturnType<typeof clientUv> = null
  private lastTime = -1
  private lastStarX = NaN
  private lastStarY = NaN
  private lastAdvance = NaN
  private lastRatio = NaN
  private edgeCount = 0

  constructor(
    private readonly device: GPUDevice,
    label: string,
    private readonly layout: StardustLayout,
    { dustCount, dustHomeData, dustInitState }: TitleDustAssets,
  ) {
    this.dustCount = dustCount
    this.uniforms = createTitleUniformData(layout.viewWidth, layout.viewHeight, layout.pad, dustCount)
    this.starData = new Float32Array(layout.stars.length * STAR_FLOATS)
    this.edgeData = new Float32Array(layout.edgeCapacity * EDGE_FLOATS)
    let offset = 0
    for (const star of layout.stars) offset = initStarRecord(this.starData, offset, star, star.spiked)
    const buffer = (name: string, data: Float32Array, usage = GPUBufferUsage.STORAGE) =>
      device.createBuffer({ label: `${label} ${name}`, size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST })
    this.buffers = {
      uniforms: buffer('uniforms', this.uniforms, GPUBufferUsage.UNIFORM),
      stars: buffer('stars storage', this.starData),
      edges: buffer('edges storage', this.edgeData),
      dustHome: buffer('dust home storage', dustHomeData),
      dustState: buffer('dust state storage', dustInitState),
    }
    device.queue.writeBuffer(this.buffers.dustHome, 0, dustHomeData)
    device.queue.writeBuffer(this.buffers.dustState, 0, dustInitState)
  }

  setPointer(x: number | null, y: number | null) {
    this.pointerClient = x === null || y === null ? null : { x, y }
  }

  get hasPointer() {
    return this.pointerClient !== null
  }

  beginFrame(stage: TitleStageRect, { opacity = 1, timeSeconds, reducedMotion, canvasRect }: TitleFrame) {
    this.prepared = false
    if (this.destroyed || opacity <= 0.001 || stage.widthPx < 2 || stage.heightPx < 2) return null
    const dt = this.lastTime < 0 ? 1 / 60 : Math.min(0.05, Math.max(0.001, timeSeconds - this.lastTime))
    this.lastTime = timeSeconds
    const uv = this.pointerClient && clientUv(this.pointerClient, canvasRect)
    this.pointerUv = uv
    const lerp = reducedMotion ? 1 : 1 - Math.exp(-dt * 3.8)
    const targetX = uv && !reducedMotion ? uv.u * 2 - 1 : 0
    const targetY = uv && !reducedMotion ? uv.v * 2 - 1 : 0
    this.parallax.x += (targetX - this.parallax.x) * lerp
    this.parallax.y += (targetY - this.parallax.y) * lerp
    return dt
  }

  pointerView(stage: TitleStageRect, frame: StardustProjection) {
    return this.viewFromUv(this.pointerUv, stage, frame)
  }

  clientView(x: number, y: number, stage: TitleStageRect, frame: StardustProjection) {
    return this.viewFromUv(clientUv({ x, y }, frame.canvasRect), stage, frame)
  }

  private viewFromUv(uv: ReturnType<typeof clientUv>, stage: TitleStageRect, frame: StardustProjection) {
    // Use the shader's inverse lens so the cursor and visible stars stay aligned.
    if (!uv) return null
    const scene = frame.blackHole ? unlensBlackHoleUv(uv.u, uv.v, frame.blackHole) : uv
    if (!scene) return null
    return {
      x: ((scene.u * frame.width - stage.leftPx) / stage.widthPx) * this.layout.viewWidth,
      y: ((scene.v * frame.height - stage.topPx) / stage.heightPx) * this.layout.viewHeight,
    }
  }

  syncGeometry(
    ratio: number,
    advance: number,
    writeStars: (advance: number) => void,
    writeEdges: (ratio: number) => number,
  ) {
    const { x, y } = this.parallax
    const changed = (a: number, b: number) => Number.isNaN(b) || Math.abs(a - b) > 1e-6
    const starsDirty = changed(x, this.lastStarX) || changed(y, this.lastStarY) || changed(advance, this.lastAdvance)
    if (starsDirty) {
      writeStars(advance)
      this.device.queue.writeBuffer(this.buffers.stars, 0, this.starData)
      this.lastStarX = x
      this.lastStarY = y
      this.lastAdvance = advance
    }
    if (starsDirty || changed(ratio, this.lastRatio)) {
      this.edgeCount = writeEdges(ratio)
      this.lastRatio = ratio
      if (this.edgeCount > 0) {
        this.device.queue.writeBuffer(this.buffers.edges, 0, this.edgeData, 0, this.edgeCount * EDGE_FLOATS)
      }
    }
  }

  writeFrame(stage: TitleStageRect, frame: TitleFrame, dt: number, outlineShift: number) {
    writeTitleFrameUniforms(
      this.uniforms,
      stage,
      frame,
      dt,
      -this.parallax.x * outlineShift * MAX_PARALLAX_X,
      -this.parallax.y * outlineShift * MAX_PARALLAX_Y,
    )
  }

  uploadUniforms() {
    this.device.queue.writeBuffer(this.buffers.uniforms, 0, this.uniforms)
  }

  draw(pass: GPURenderPassEncoder, bindGroup: GPUBindGroup, pipelines: StardustRenderPipelines) {
    if (this.destroyed || !this.prepared) return false
    this.prepared = false
    pass.setBindGroup(0, bindGroup)
    pass.setPipeline(pipelines.dustRender)
    pass.draw(6, this.dustCount)
    if (this.edgeCount > 0) {
      pass.setPipeline(pipelines.edgeRender)
      pass.draw(6, this.edgeCount)
    }
    pass.setPipeline(pipelines.starRender)
    pass.draw(6, this.layout.stars.length)
    return true
  }

  destroy() {
    if (this.destroyed) return false
    this.destroyed = true
    for (const buffer of Object.values(this.buffers)) buffer.destroy()
    return true
  }
}
