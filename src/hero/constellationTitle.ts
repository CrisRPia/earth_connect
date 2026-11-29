import { SLASH_INPUT_LAYOUT, TITLE_UNIFORM_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import {
  COMPANION_STARS,
  CONSTELLATION_LETTERS,
  CROSS_SIGHTLINES,
  FIELD_H,
  MAX_PARALLAX_X,
  MAX_PARALLAX_Y,
  FIELD_PAD,
  FIELD_W,
  projectStar,
  trimmedSegment,
  VIEW_H,
  VIEW_W,
} from './constellationData.ts'
import {
  EDGE_FLOATS,
  getTitlePipelines,
  STAR_FLOATS,
  type TitleFrame,
  type TitlePipelines,
  type TitlePipelineTarget,
  type TitleStageRect,
  type ViewPoint,
} from './constellationTitleGpu.ts'
import { type StardustBuffers, StardustOverlayCore } from './stardustOverlayCore.ts'
import { getTitleDustAssets, type TitleDustAssets } from './stardustRasterizer.ts'

export type { TitleFrame, TitleStageRect } from './constellationTitleGpu.ts'
export { StardustCtaOverlay } from './stardustCtaOverlay.ts'
export { getTitleDustAssets, type TitleDustAssets } from './stardustRasterizer.ts'

export const WAKE_RADIUS = 72

const VEL_W = Math.ceil(FIELD_W / 4) // 172
const VEL_H = Math.ceil(FIELD_H / 4) // 80
const slash = TITLE_UNIFORM_LAYOUT.offsets.slash
const slashOffsets = SLASH_INPUT_LAYOUT.offsets

function createTitleBindGroups(
  device: GPUDevice,
  pipelines: TitlePipelines,
  buffers: StardustBuffers,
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

function flattenTitleGeometry() {
  const stars = CONSTELLATION_LETTERS.flatMap(letter =>
    letter.stars.map(star => ({ ...star, spiked: Boolean(star.label) })),
  )
  const offsets: number[] = []
  const edges: { a: number; b: number; opacity: number; width: number; kind: number }[] = []
  let start = 0
  for (const letter of CONSTELLATION_LETTERS) {
    offsets.push(start)
    for (const [i, j] of letter.edges) {
      const avgDepth = (letter.stars[i].z + letter.stars[j].z) * 0.5
      edges.push({
        a: start + i,
        b: start + j,
        opacity: 0.09 + avgDepth * 0.08,
        width: 0.65 + avgDepth * 0.22,
        kind: 0,
      })
    }
    start += letter.stars.length
  }
  const index = (ref: (typeof CROSS_SIGHTLINES)[number][number]) =>
    'companion' in ref ? start + ref.companion : offsets[ref.letter] + ref.star
  stars.push(...COMPANION_STARS.map(star => ({ ...star, spiked: Boolean(star.label) })))
  for (const [a, b] of CROSS_SIGHTLINES) edges.push({ a: index(a), b: index(b), opacity: 0.1, width: 0.7, kind: 1 })
  return { stars, edges }
}

const { stars: TITLE_STARS, edges: TITLE_EDGES } = flattenTitleGeometry()
const TITLE_LAYOUT = {
  viewWidth: VIEW_W,
  viewHeight: VIEW_H,
  pad: FIELD_PAD,
  stars: TITLE_STARS,
  edgeCapacity: TITLE_EDGES.length,
}

export class ConstellationTitleOverlay {
  private readonly core: StardustOverlayCore
  private readonly velTextures: readonly [GPUTexture, GPUTexture]
  private readonly velBindGroups: readonly [GPUBindGroup, GPUBindGroup]
  private readonly dustBindGroups: readonly [GPUBindGroup, GPUBindGroup]
  private readonly renderBindGroups: readonly [GPUBindGroup, GPUBindGroup]
  private readonly projectedStars = TITLE_STARS.map(({ x, y, mag }) => ({ x, y, mag }))
  private ping = 0
  private prevCursorView: ViewPoint | null = null

  private constructor(
    device: GPUDevice,
    private readonly pipelines: TitlePipelines,
    assets: TitleDustAssets,
  ) {
    this.core = new StardustOverlayCore(device, 'Hero title', TITLE_LAYOUT, assets)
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

    const sampler = device.createSampler({
      label: 'Hero title linear sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })

    const velViews = [this.velTextures[0].createView(), this.velTextures[1].createView()] as const

    const groups = createTitleBindGroups(device, pipelines, this.core.buffers, velViews, sampler)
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
    this.core.setPointer(clientX, clientY)
  }

  /** Run the fluid velocity and stardust passes before the HDR render pass. */
  prepare(encoder: GPUCommandEncoder, stageRect: TitleStageRect, frame: TitleFrame) {
    const core = this.core
    const dt = core.beginFrame(stageRect, frame)
    if (dt === null) return

    const pointer = core.pointerView(stageRect, frame)
    const margin = WAKE_RADIUS + 42
    const cursor =
      pointer &&
      pointer.x > -margin &&
      pointer.x < VIEW_W + margin &&
      pointer.y > -margin &&
      pointer.y < VIEW_H + margin
        ? pointer
        : null
    core.syncGeometry(frame.ratio, 0, this.writeStars, this.writeEdges)
    core.writeFrame(stageRect, frame, dt, 0.35)
    this.writeSlashUniforms(cursor, dt)
    core.uploadUniforms()

    const compute = encoder.beginComputePass({ label: 'Hero title stardust simulation' })

    // 1. Update 2D fluid velocity & slash wake field.
    compute.setPipeline(this.pipelines.velCompute)
    compute.setBindGroup(0, this.velBindGroups[this.ping])
    compute.dispatchWorkgroups(Math.ceil(VEL_W / 8), Math.ceil(VEL_H / 8))

    // 2. Advance 24k GPU stardust particles forming the typography.
    compute.setPipeline(this.pipelines.dustCompute)
    compute.setBindGroup(0, this.dustBindGroups[this.ping])
    compute.dispatchWorkgroups(Math.ceil(core.dustCount / 128))

    compute.end()
    core.prepared = true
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
    const out = this.core.uniforms
    out[slash + slashOffsets.start] = slashAx
    out[slash + slashOffsets.start + 1] = slashAy
    out[slash + slashOffsets.end] = slashBx
    out[slash + slashOffsets.end + 1] = slashBy
    out[slash + slashOffsets.velocity] = slashVx
    out[slash + slashOffsets.velocity + 1] = slashVy
    out[slash + slashOffsets.isActive] = slashActive
    out[slash + slashOffsets.brushRadius] = brushRadius
  }

  private readonly writeStars = () => {
    const { starData, parallax } = this.core
    for (let i = 0; i < TITLE_STARS.length; i++) {
      const pos = projectStar(TITLE_STARS[i], parallax, MAX_PARALLAX_X, MAX_PARALLAX_Y, this.projectedStars[i])
      starData[i * STAR_FLOATS] = pos.x
      starData[i * STAR_FLOATS + 1] = pos.y
    }
  }

  private readonly writeEdges = (ratio: number) => {
    const { edgeData } = this.core
    let offset = 0
    for (const { a, b, opacity, width, kind } of TITLE_EDGES) {
      const segment = trimmedSegment(this.projectedStars[a], this.projectedStars[b])
      if (!segment) continue
      edgeData[offset++] = segment.x1
      edgeData[offset++] = segment.y1
      edgeData[offset++] = segment.x2
      edgeData[offset++] = segment.y2
      edgeData[offset++] = opacity
      edgeData[offset++] = width * ratio
      edgeData[offset++] = kind
      offset++ // Padding stays zero.
    }
    return offset / EDGE_FLOATS
  }

  draw(pass: GPURenderPassEncoder) {
    if (this.core.draw(pass, this.renderBindGroups[this.ping], this.pipelines)) this.ping = 1 - this.ping
  }

  destroy() {
    if (this.core.destroy()) {
      this.velTextures[0].destroy()
      this.velTextures[1].destroy()
    }
  }
}
