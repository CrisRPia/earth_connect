import { SLASH_INPUT_LAYOUT, TITLE_UNIFORM_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import { unlensBlackHoleUv } from './blackHoleLens.ts'
import {
  COMPANION_STARS,
  CONSTELLATION_LETTERS,
  CROSS_SIGHTLINES,
  FIELD_H,
  FIELD_PAD,
  FIELD_W,
  MAX_PARALLAX_X,
  MAX_PARALLAX_Y,
  projectStar,
  trimmedSegment,
  VIEW_H,
  VIEW_W,
} from './constellationData.ts'
import {
  createTitleUniformData,
  EDGE_FLOATS,
  getTitlePipelines,
  initStarRecord,
  NO_PARALLAX,
  STAR_FLOATS,
  type TitleFrame,
  type TitlePipelines,
  type TitlePipelineTarget,
  type TitleStageRect,
  type ViewPoint,
  writeTitleFrameUniforms,
} from './constellationTitleGpu.ts'
import { getTitleDustAssets, type TitleDustAssets } from './stardustRasterizer.ts'

export type { TitleFrame, TitlePipelineTarget, TitleStageRect } from './constellationTitleGpu.ts'
export { StardustCtaOverlay } from './stardustCtaOverlay.ts'
export { CTA_VIEW_H, CTA_VIEW_W, getTitleDustAssets, type TitleDustAssets } from './stardustRasterizer.ts'

export const WAKE_RADIUS = 72

const VEL_W = Math.ceil(FIELD_W / 4) // 172
const VEL_H = Math.ceil(FIELD_H / 4) // 80
const slash = TITLE_UNIFORM_LAYOUT.offsets.slash
const slashOffsets = SLASH_INPUT_LAYOUT.offsets

function createTitleBindGroups(
  device: GPUDevice,
  pipelines: TitlePipelines,
  buffers: { uniforms: GPUBuffer; stars: GPUBuffer; edges: GPUBuffer; dustHome: GPUBuffer; dustState: GPUBuffer },
  velViews: readonly [GPUTextureView, GPUTextureView],
  sampler: GPUSampler,
) {
  const velocity = (read: GPUTextureView, write: GPUTextureView) =>
    device.createBindGroup({
      layout: pipelines.velLayout,
      entries: [
        { binding: 0, resource: { buffer: buffers.uniforms } },
        { binding: 1, resource: read },
        { binding: 2, resource: sampler },
        { binding: 3, resource: write },
      ],
    })
  const dust = (velocityView: GPUTextureView) =>
    device.createBindGroup({
      layout: pipelines.dustLayout,
      entries: [
        { binding: 0, resource: { buffer: buffers.uniforms } },
        { binding: 1, resource: { buffer: buffers.dustHome } },
        { binding: 2, resource: { buffer: buffers.dustState } },
        { binding: 3, resource: velocityView },
        { binding: 4, resource: sampler },
      ],
    })
  const render = (velocityView: GPUTextureView) =>
    device.createBindGroup({
      layout: pipelines.renderLayout,
      entries: [
        { binding: 0, resource: { buffer: buffers.uniforms } },
        { binding: 1, resource: { buffer: buffers.stars } },
        { binding: 2, resource: sampler },
        { binding: 3, resource: { buffer: buffers.edges } },
        { binding: 4, resource: { buffer: buffers.dustHome } },
        { binding: 5, resource: { buffer: buffers.dustState } },
        { binding: 6, resource: velocityView },
      ],
    })

  // Each frame reads its current velocity texture and renders from the updated texture.
  return {
    velocity: [velocity(velViews[0], velViews[1]), velocity(velViews[1], velViews[0])] as const,
    dust: [dust(velViews[1]), dust(velViews[0])] as const,
    render: [render(velViews[1]), render(velViews[0])] as const,
  }
}

const TOTAL_STARS = CONSTELLATION_LETTERS.reduce((sum, letter) => sum + letter.stars.length, 0) + COMPANION_STARS.length
const MAX_EDGES = CONSTELLATION_LETTERS.reduce((sum, letter) => sum + letter.edges.length, 0) + CROSS_SIGHTLINES.length

export class ConstellationTitleOverlay {
  private readonly uniformData: Float32Array<ArrayBuffer>
  private readonly uniformBuffer: GPUBuffer
  private readonly starData = new Float32Array(TOTAL_STARS * STAR_FLOATS)
  private readonly starBuffer: GPUBuffer
  private readonly edgeData = new Float32Array(MAX_EDGES * EDGE_FLOATS)
  private readonly edgeBuffer: GPUBuffer
  private readonly dustHomeBuffer: GPUBuffer
  private readonly dustStateBuffer: GPUBuffer
  private readonly dustCount: number
  private readonly velTextures: readonly [GPUTexture, GPUTexture]
  private readonly sampler: GPUSampler

  private readonly velBindGroups: readonly [GPUBindGroup, GPUBindGroup]
  private readonly dustBindGroups: readonly [GPUBindGroup, GPUBindGroup]
  private readonly renderBindGroups: readonly [GPUBindGroup, GPUBindGroup]

  private ping = 0
  private prepared = false
  private destroyed = false

  private readonly projectedLetterStars = CONSTELLATION_LETTERS.map(letter =>
    letter.stars.map(star => ({
      x: star.x,
      y: star.y,
      z: star.z,
      mag: star.mag,
      tint: star.tint,
      delay: star.delay,
      label: star.label,
    })),
  )
  private readonly projectedCompanionStars = COMPANION_STARS.map(star => ({
    x: star.x,
    y: star.y,
    z: star.z,
    mag: star.mag,
    tint: star.tint,
    delay: star.delay,
    label: star.label,
  }))

  private pointerClient: { x: number; y: number } | null = null
  private smoothParallax = { x: 0, y: 0 }
  private prevCursorView: { x: number; y: number } | null = null
  private lastEdgeCount = 0
  private lastTime = -1
  private starsUploaded = false
  private lastStarParallaxX = 0
  private lastStarParallaxY = 0
  private edgesUploaded = false
  private lastEdgeRatio = 0

  private constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: TitlePipelines,
    assets: {
      dustCount: number
      dustHomeData: Float32Array
      dustInitState: Float32Array
    },
  ) {
    this.dustCount = assets.dustCount
    this.uniformData = createTitleUniformData(VIEW_W, VIEW_H, FIELD_PAD, this.dustCount)

    let sOff = 0
    for (const letter of CONSTELLATION_LETTERS) {
      for (const star of letter.stars) {
        sOff = initStarRecord(this.starData, sOff, star, Boolean(star.label))
      }
    }
    for (const star of COMPANION_STARS) {
      sOff = initStarRecord(this.starData, sOff, star, Boolean(star.label))
    }

    this.uniformBuffer = device.createBuffer({
      label: 'Hero title uniforms',
      size: this.uniformData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.starBuffer = device.createBuffer({
      label: 'Hero title stars storage',
      size: this.starData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.edgeBuffer = device.createBuffer({
      label: 'Hero title edges storage',
      size: this.edgeData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    this.dustHomeBuffer = device.createBuffer({
      label: 'Hero title dust home storage',
      size: assets.dustHomeData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.dustHomeBuffer, 0, assets.dustHomeData)

    this.dustStateBuffer = device.createBuffer({
      label: 'Hero title dust state storage',
      size: assets.dustInitState.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.dustStateBuffer, 0, assets.dustInitState)

    this.velTextures = [
      device.createTexture({
        label: 'Hero title fluid velocity A',
        size: [VEL_W, VEL_H, 1],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      }),
      device.createTexture({
        label: 'Hero title fluid velocity B',
        size: [VEL_W, VEL_H, 1],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      }),
    ]

    this.sampler = device.createSampler({
      label: 'Hero title linear sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })

    const velViews = [this.velTextures[0].createView(), this.velTextures[1].createView()] as const

    const groups = createTitleBindGroups(
      device,
      pipelines,
      {
        uniforms: this.uniformBuffer,
        stars: this.starBuffer,
        edges: this.edgeBuffer,
        dustHome: this.dustHomeBuffer,
        dustState: this.dustStateBuffer,
      },
      velViews,
      this.sampler,
    )
    this.velBindGroups = groups.velocity
    this.dustBindGroups = groups.dust
    this.renderBindGroups = groups.render
  }

  static async fromAssets(device: GPUDevice, assets: TitleDustAssets, target?: TitlePipelineTarget) {
    const pipelines = await getTitlePipelines(device, target)
    return new ConstellationTitleOverlay(device, pipelines, assets)
  }

  static async create(device: GPUDevice, target?: TitlePipelineTarget) {
    const [pipelines, assets] = await Promise.all([getTitlePipelines(device, target), getTitleDustAssets()])
    return new ConstellationTitleOverlay(device, pipelines, assets)
  }

  setPointer(clientX: number | null, clientY: number | null) {
    if (clientX === null || clientY === null) {
      this.pointerClient = null
    } else {
      this.pointerClient = { x: clientX, y: clientY }
    }
  }

  /** Run GPU compute passes (fluid velocity + 24k stardust particles) before the HDR render pass. */
  prepare(encoder: GPUCommandEncoder, stageRect: TitleStageRect, frame: TitleFrame) {
    const { ratio, timeSeconds, reducedMotion, opacity = 1 } = frame
    this.prepared = false
    if (this.destroyed || opacity <= 0.001 || stageRect.widthPx < 2 || stageRect.heightPx < 2) return

    const dt = this.lastTime < 0 ? 1 / 60 : Math.min(0.05, Math.max(0.001, timeSeconds - this.lastTime))
    this.lastTime = timeSeconds
    const cursorView = this.updatePointer(stageRect, frame, dt)
    const parallax = reducedMotion ? NO_PARALLAX : this.smoothParallax
    const starsDirty =
      !this.starsUploaded ||
      Math.abs(parallax.x - this.lastStarParallaxX) > 1e-6 ||
      Math.abs(parallax.y - this.lastStarParallaxY) > 1e-6
    if (starsDirty) this.uploadStars(parallax)
    if (!this.edgesUploaded || starsDirty || Math.abs(ratio - this.lastEdgeRatio) > 1e-6) this.uploadEdges(ratio)

    const outlineShiftX = -parallax.x * 0.35 * MAX_PARALLAX_X
    const outlineShiftY = -parallax.y * 0.35 * MAX_PARALLAX_Y
    writeTitleFrameUniforms(this.uniformData, stageRect, frame, dt, outlineShiftX, outlineShiftY)
    this.writeSlashUniforms(cursorView, dt)
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData)

    const compute = encoder.beginComputePass({ label: 'Hero title stardust simulation' })

    // 1. Update 2D fluid velocity & slash wake field.
    compute.setPipeline(this.pipelines.velCompute)
    compute.setBindGroup(0, this.velBindGroups[this.ping])
    compute.dispatchWorkgroups(Math.ceil(VEL_W / 8), Math.ceil(VEL_H / 8))

    // 2. Advance 24k GPU stardust particles forming the typography.
    compute.setPipeline(this.pipelines.dustCompute)
    compute.setBindGroup(0, this.dustBindGroups[this.ping])
    compute.dispatchWorkgroups(Math.ceil(this.dustCount / 128))

    compute.end()
    this.prepared = true
  }

  private updatePointer(stageRect: TitleStageRect, frame: TitleFrame, dt: number) {
    const { canvasRect, width, height, reducedMotion, blackHole } = frame
    const parallaxLerp = reducedMotion ? 1 : 1 - Math.exp(-dt * 3.8)

    let targetParX = 0
    let targetParY = 0
    let cursorView: ViewPoint | null = null

    if (this.pointerClient && canvasRect.width > 0 && canvasRect.height > 0) {
      const screenU = (this.pointerClient.x - canvasRect.left) / canvasRect.width
      const screenV = (this.pointerClient.y - canvasRect.top) / canvasRect.height
      if (!reducedMotion) {
        targetParX = screenU * 2 - 1
        targetParY = screenV * 2 - 1
      }
      // Map screen cursor through the exact inverse black hole lensing equation so hovering
      // distorted letters slashes pixel-exact under the visible cursor (and never inside the void).
      const sceneUv = blackHole ? unlensBlackHoleUv(screenU, screenV, blackHole) : { u: screenU, v: screenV }
      if (sceneUv) {
        const localPxX = sceneUv.u * width - stageRect.leftPx
        const localPxY = sceneUv.v * height - stageRect.topPx
        const viewX = (localPxX / stageRect.widthPx) * VIEW_W
        const viewY = (localPxY / stageRect.heightPx) * VIEW_H
        const margin = WAKE_RADIUS + 42
        if (viewX > -margin && viewX < VIEW_W + margin && viewY > -margin && viewY < VIEW_H + margin) {
          cursorView = { x: viewX, y: viewY }
        }
      }
    }

    this.smoothParallax.x += (targetParX - this.smoothParallax.x) * parallaxLerp
    this.smoothParallax.y += (targetParY - this.smoothParallax.y) * parallaxLerp
    return cursorView
  }

  private writeSlashUniforms(cursorView: ViewPoint | null, dt: number) {
    let slashAx = 0
    let slashAy = 0
    let slashBx = 0
    let slashBy = 0
    let slashVx = 0
    let slashVy = 0
    let slashActive = 0
    let brushRadius = WAKE_RADIUS

    if (cursorView) {
      const prev = this.prevCursorView ?? cursorView
      slashAx = prev.x
      slashAy = prev.y
      slashBx = cursorView.x
      slashBy = cursorView.y
      const dx = slashBx - slashAx
      const dy = slashBy - slashAy
      const dist = Math.hypot(dx, dy)
      const speed = Math.min(1800, dist / dt)
      if (dist > 0.01) {
        const clamped = Math.min(720, speed)
        slashVx = (dx / dist) * clamped
        slashVy = (dy / dist) * clamped
      }
      brushRadius = WAKE_RADIUS + Math.min(18, speed * 0.022)
      slashActive = 1
      this.prevCursorView = cursorView
    } else {
      this.prevCursorView = null
    }
    const out = this.uniformData
    out[slash + slashOffsets.start] = slashAx
    out[slash + slashOffsets.start + 1] = slashAy
    out[slash + slashOffsets.end] = slashBx
    out[slash + slashOffsets.end + 1] = slashBy
    out[slash + slashOffsets.velocity] = slashVx
    out[slash + slashOffsets.velocity + 1] = slashVy
    out[slash + slashOffsets.isActive] = slashActive
    out[slash + slashOffsets.brushRadius] = brushRadius
  }

  private uploadStars(parallax: ViewPoint) {
    let sOff = 0
    for (let li = 0; li < CONSTELLATION_LETTERS.length; li++) {
      const srcStars = CONSTELLATION_LETTERS[li].stars
      const dstStars = this.projectedLetterStars[li]
      for (let si = 0; si < srcStars.length; si++) {
        const pos = projectStar(srcStars[si], parallax)
        const dst = dstStars[si]
        dst.x = pos.x
        dst.y = pos.y
        this.starData[sOff] = pos.x
        this.starData[sOff + 1] = pos.y
        sOff += STAR_FLOATS
      }
    }
    for (let ci = 0; ci < COMPANION_STARS.length; ci++) {
      const pos = projectStar(COMPANION_STARS[ci], parallax)
      const dst = this.projectedCompanionStars[ci]
      dst.x = pos.x
      dst.y = pos.y
      this.starData[sOff] = pos.x
      this.starData[sOff + 1] = pos.y
      sOff += STAR_FLOATS
    }
    this.device.queue.writeBuffer(this.starBuffer, 0, this.starData)
    this.starsUploaded = true
    this.lastStarParallaxX = parallax.x
    this.lastStarParallaxY = parallax.y
  }

  private uploadEdges(ratio: number) {
    let eOff = 0
    let edgeCount = 0
    const pushEdge = (
      { x1, y1, x2, y2 }: NonNullable<ReturnType<typeof trimmedSegment>>,
      baseOp: number,
      baseWidthPx: number,
      kind: number,
    ) => {
      this.edgeData[eOff++] = x1
      this.edgeData[eOff++] = y1
      this.edgeData[eOff++] = x2
      this.edgeData[eOff++] = y2
      this.edgeData[eOff++] = baseOp
      this.edgeData[eOff++] = baseWidthPx
      this.edgeData[eOff++] = kind
      this.edgeData[eOff++] = 0
      edgeCount++
    }

    for (let li = 0; li < CONSTELLATION_LETTERS.length; li++) {
      const letter = CONSTELLATION_LETTERS[li]
      const stars = this.projectedLetterStars[li]
      for (const [i, j] of letter.edges) {
        const a = stars[i]
        const b = stars[j]
        const seg = trimmedSegment(a, b)
        if (!seg) continue
        const avgDepth = (a.z + b.z) * 0.5
        pushEdge(seg, 0.09 + avgDepth * 0.08, (0.65 + avgDepth * 0.22) * ratio, 0)
      }
    }

    for (const [refA, refB] of CROSS_SIGHTLINES) {
      const a =
        'companion' in refA
          ? this.projectedCompanionStars[refA.companion]
          : this.projectedLetterStars[refA.letter][refA.star]
      const b =
        'companion' in refB
          ? this.projectedCompanionStars[refB.companion]
          : this.projectedLetterStars[refB.letter][refB.star]
      const seg = trimmedSegment(a, b)
      if (!seg) continue
      pushEdge(seg, 0.1, 0.7 * ratio, 1)
    }
    this.lastEdgeCount = edgeCount
    this.edgesUploaded = true
    this.lastEdgeRatio = ratio
    if (edgeCount > 0) {
      this.device.queue.writeBuffer(this.edgeBuffer, 0, this.edgeData.subarray(0, edgeCount * EDGE_FLOATS))
    }
  }

  /** Draw the 24k GPU stardust typography + underlying constellations inside the HDR pass. */
  draw(pass: GPURenderPassEncoder) {
    if (this.destroyed || !this.prepared) return
    this.prepared = false
    const bindGroup = this.renderBindGroups[this.ping]
    pass.setBindGroup(0, bindGroup)

    // 1. 24k GPU stardust particles forming the Cinzel Decorative letterforms.
    pass.setPipeline(this.pipelines.dustRender)
    pass.draw(6, this.dustCount)

    // 2. Constellation hairlines & cross-sightlines emerging cleanly inside the parted rift.
    if (this.lastEdgeCount > 0) {
      pass.setPipeline(this.pipelines.edgeRender)
      pass.draw(6, this.lastEdgeCount)
    }

    // 3. True HDR optical stars with scintillation and diffraction spikes.
    pass.setPipeline(this.pipelines.starRender)
    pass.draw(6, TOTAL_STARS)

    // Swap ping-pong index for next frame's compute pass.
    this.ping = 1 - this.ping
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.uniformBuffer.destroy()
    this.starBuffer.destroy()
    this.edgeBuffer.destroy()
    this.dustHomeBuffer.destroy()
    this.dustStateBuffer.destroy()
    this.velTextures[0].destroy()
    this.velTextures[1].destroy()
  }
}
