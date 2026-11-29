import type { PostPipelines } from './postPipelines.ts'
import type { PostUniforms } from './postUniforms.ts'

type TextureTarget = { texture: GPUTexture; view: GPUTextureView }

export type SceneBindings = {
  view: GPUTextureView
  bloomGroup: GPUBindGroup
  compositionGroup: GPUBindGroup
}

export type RenderBank = {
  label: string
  width: number
  height: number
  scene: TextureTarget
  multisample: TextureTarget
  depth: TextureTarget
  geographyView: GPUTextureView
  annotations?: { geography: TextureTarget; depth: TextureTarget }
  coverage?: { stable: TextureTarget; msaa: TextureTarget }
  boundCoverageView: GPUTextureView
  backdrop?: TextureTarget & { group: GPUBindGroup }
  backdropValid: boolean
  coverageValid: boolean
  annotationsValid: boolean
  annotationsUpdated: boolean
  bloomValid: boolean
  hasMultisample: boolean
  lastOrbitView: GPUTextureView | null
  bloom: [TextureTarget, TextureTarget]
  bloomBlurGroups: [GPUBindGroup, GPUBindGroup]
  baseSource: SceneBindings
  presentationGroup: GPUBindGroup
  staticResolveGroup?: GPUBindGroup
  staticResolveOrbitView?: GPUTextureView
  motion?: TextureTarget & SceneBindings
  motionGroup?: GPUBindGroup
  motionOrbitView?: GPUTextureView
  postScene?: SceneBindings
}

export type ReadyTargets = {
  width: number
  height: number
  ratio: number
  display: TextureTarget
  high: RenderBank
  low: RenderBank | null
  active: RenderBank
  pipelines: PostPipelines
}

type LoupeTargets = {
  scene: TextureTarget
  multisample: TextureTarget
  depth: TextureTarget
  group: GPUBindGroup
}

export class PostTargets {
  readonly emptyCoverage: TextureTarget
  readonly emptyOrbitMsaa: TextureTarget
  private readonly emptyGeographyMsaa: TextureTarget
  private readonly sampler: GPUSampler
  private ready: ReadyTargets | null = null
  loupe?: LoupeTargets

  constructor(
    private readonly device: GPUDevice,
    private readonly format: GPUTextureFormat,
    private readonly reverseDepth: boolean,
    private readonly uniforms: PostUniforms,
  ) {
    this.sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' })
    this.emptyCoverage = this.placeholder('Unused coverage binding', 'rg8unorm', 1)
    this.emptyOrbitMsaa = this.placeholder('Unused 4x MSAA orbit binding', 'rgba16float', 4)
    this.emptyGeographyMsaa = this.placeholder('Unused 4x MSAA geography binding', 'rgba16float', 4)
  }

  get current() {
    return this.ready
  }

  requireReady() {
    if (!this.ready) throw new Error('Postprocess render targets have not been configured')
    return this.ready
  }

  configure(
    width: number,
    height: number,
    outWidth: number,
    outHeight: number,
    ratio: number,
    pipelines: PostPipelines,
  ) {
    const ready = this.ready
    if (
      ready &&
      ready.width === width &&
      ready.height === height &&
      ready.high.width === outWidth &&
      ready.high.height === outHeight &&
      ready.ratio === ratio
    ) {
      return false
    }
    this.release()
    const display = this.target('Cached display image', outWidth, outHeight, this.format)
    const high = this.createBank('Native', outWidth, outHeight, display.view, pipelines)
    this.ready = { width, height, ratio, display, high, low: null, active: high, pipelines }
    return true
  }

  surfaceBank(ready: ReadyTargets, lowRes?: boolean) {
    const { high, width, height } = ready
    if (!lowRes || (width === high.width && height === high.height)) return high
    return (ready.low ??= this.createBank('Motion', width, height, ready.display.view, ready.pipelines))
  }

  private placeholder(label: string, format: GPUTextureFormat, sampleCount: number): TextureTarget {
    const texture = this.device.createTexture({
      label,
      size: [1, 1],
      format,
      sampleCount,
      usage: GPUTextureUsage.TEXTURE_BINDING | (sampleCount === 4 ? GPUTextureUsage.RENDER_ATTACHMENT : 0),
    })
    return { texture, view: texture.createView() }
  }

  private target(
    label: string,
    width: number,
    height: number,
    format: GPUTextureFormat = 'rgba16float',
    sampleCount = 1,
    sampled = sampleCount === 1,
  ): TextureTarget {
    const usage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      (sampled ? GPUTextureUsage.TEXTURE_BINDING : 0) |
      (sampleCount === 1 ? GPUTextureUsage.COPY_SRC : 0)
    const texture = this.device.createTexture({ label, size: [width, height], format, sampleCount, usage })
    return {
      texture,
      view: texture.createView(
        format === 'depth32float' || format === 'depth24plus' ? { aspect: 'depth-only' } : undefined,
      ),
    }
  }

  private get depthFormat(): GPUTextureFormat {
    return this.reverseDepth ? 'depth32float' : 'depth24plus'
  }

  private createBank(
    label: string,
    width: number,
    height: number,
    displayView: GPUTextureView,
    pipelines: PostPipelines,
  ): RenderBank {
    const scene = this.target(`${label} HDR scene`, width, height)
    const multisample = this.target(`${label} 4x MSAA HDR scene`, width, height, 'rgba16float', 4, true)
    const depth = this.target(`${label} 4x MSAA surface depth`, width, height, this.depthFormat, 4, this.reverseDepth)
    const geographyView = this.emptyGeographyMsaa.view
    const coverageView = this.emptyCoverage.view
    const scale = Math.min(0.5, 1024 / Math.max(width, height))
    const bloomWidth = Math.max(1, Math.ceil(width * scale))
    const bloomHeight = Math.max(1, Math.ceil(height * scale))
    const bloom0 = this.target(`${label} Bloom 0`, bloomWidth, bloomHeight)
    const bloom1 = this.target(`${label} Bloom 1`, bloomWidth, bloomHeight)
    return {
      label,
      width,
      height,
      scene,
      multisample,
      depth,
      geographyView,
      boundCoverageView: coverageView,
      backdropValid: false,
      coverageValid: false,
      annotationsValid: false,
      annotationsUpdated: false,
      bloomValid: false,
      hasMultisample: false,
      lastOrbitView: null,
      bloom: [bloom0, bloom1],
      bloomBlurGroups: [this.bloomBinding(pipelines, bloom0.view, 1), this.bloomBinding(pipelines, bloom1.view, 2)],
      baseSource: this.sceneBindings(pipelines, scene.view, bloom0.view, coverageView),
      presentationGroup: this.presentationBinding(pipelines, displayView, geographyView, multisample.view, bloom0.view),
    }
  }

  private bloomBinding(pipelines: PostPipelines, view: GPUTextureView, uniformIndex: number) {
    return this.device.createBindGroup({
      layout: pipelines.bloom.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms.bloom[uniformIndex] } },
        { binding: 1, resource: view },
        { binding: 2, resource: this.sampler },
      ],
    })
  }

  private compositionBinding(
    pipelines: PostPipelines,
    sourceView: GPUTextureView,
    bloomView: GPUTextureView,
    coverageView: GPUTextureView,
  ) {
    return this.device.createBindGroup({
      layout: pipelines.composition.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms.composite } },
        { binding: 1, resource: sourceView },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: bloomView },
        { binding: 4, resource: coverageView },
      ],
    })
  }

  private sceneBindings(
    pipelines: PostPipelines,
    view: GPUTextureView,
    bloomView: GPUTextureView,
    coverageView: GPUTextureView,
  ): SceneBindings {
    return {
      view,
      bloomGroup: this.bloomBinding(pipelines, view, 0),
      compositionGroup: this.compositionBinding(pipelines, view, bloomView, coverageView),
    }
  }

  private presentationBinding(
    pipelines: PostPipelines,
    displayView: GPUTextureView,
    geographyView: GPUTextureView,
    multisampleView: GPUTextureView,
    bloomView: GPUTextureView,
  ) {
    return this.device.createBindGroup({
      layout: pipelines.presentation.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms.composite } },
        { binding: 1, resource: displayView },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: geographyView },
        { binding: 4, resource: multisampleView },
        { binding: 5, resource: bloomView },
      ],
    })
  }

  ensureAnnotations(ready: ReadyTargets, bank: RenderBank) {
    if (bank.annotations) return bank.annotations
    const { label, width, height } = bank
    const geography = this.target(`${label} 4x MSAA Geographic coordinates`, width, height, 'rgba16float', 4, true)
    const depth = this.target(`${label} 4x MSAA Annotation depth`, width, height, this.depthFormat, 4, false)
    bank.presentationGroup = this.presentationBinding(
      ready.pipelines,
      ready.display.view,
      geography.view,
      bank.multisample.view,
      bank.bloom[0].view,
    )
    bank.geographyView = geography.view
    bank.staticResolveGroup = undefined
    bank.motionGroup = undefined
    return (bank.annotations = { geography, depth })
  }

  ensureCoverage(bank: RenderBank) {
    if (bank.coverage) return bank.coverage
    const { label, width, height } = bank
    const stable = this.target(`${label} Score coverage`, width, height, 'rg8unorm')
    const msaa = this.target(`${label} 4x MSAA Score coverage`, width, height, 'rg8unorm', 4, false)
    return (bank.coverage = { stable, msaa })
  }

  bindCoverage(pipelines: PostPipelines, bank: RenderBank, view: GPUTextureView) {
    if (bank.boundCoverageView === view) return
    const bloom = bank.bloom[0].view
    const { baseSource, motion, postScene } = bank
    const baseGroup = this.compositionBinding(pipelines, baseSource.view, bloom, view)
    const motionGroup = motion && this.compositionBinding(pipelines, motion.view, bloom, view)
    const postSceneGroup = postScene && this.compositionBinding(pipelines, postScene.view, bloom, view)
    bank.boundCoverageView = view
    baseSource.compositionGroup = baseGroup
    if (motion && motionGroup) motion.compositionGroup = motionGroup
    if (postScene && postSceneGroup) postScene.compositionGroup = postSceneGroup
  }

  ensureMotion(pipelines: PostPipelines, bank: RenderBank) {
    if (bank.motion) return bank.motion
    const target = this.target(`${bank.label} Motion-filtered HDR scene`, bank.width, bank.height)
    return (bank.motion = {
      ...this.sceneBindings(pipelines, target.view, bank.bloom[0].view, bank.boundCoverageView),
      texture: target.texture,
    })
  }

  bindPostScene(pipelines: PostPipelines, bank: RenderBank, view: GPUTextureView) {
    if (bank.postScene?.view === view) return bank.postScene
    return (bank.postScene = this.sceneBindings(pipelines, view, bank.bloom[0].view, bank.boundCoverageView))
  }

  ensureBackdrop(bank: RenderBank, pipeline: GPURenderPipeline | undefined) {
    if (bank.backdrop || !pipeline) return bank.backdrop
    const target = this.target('Hero cached HDR backdrop', bank.width, bank.height)
    const group = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: target.view }],
    })
    return (bank.backdrop = { ...target, group })
  }

  ensureLoupe(pipelines: PostPipelines, size: number) {
    if (this.loupe) return this.loupe
    const scene = this.target('Optical loupe HDR scene', size, size)
    const multisample = this.target('Optical loupe 4x MSAA HDR', size, size, 'rgba16float', 4)
    const depth = this.target('Optical loupe depth', size, size, this.depthFormat, 4, false)
    const group = this.device.createBindGroup({
      layout: pipelines.getLoupe().getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniforms.loupe } },
        { binding: 1, resource: scene.view },
        { binding: 2, resource: this.sampler },
      ],
    })
    return (this.loupe = { scene, multisample, depth, group })
  }

  private destroyBank(bank: RenderBank) {
    bank.scene.texture.destroy()
    bank.multisample.texture.destroy()
    bank.depth.texture.destroy()
    bank.annotations?.geography.texture.destroy()
    bank.annotations?.depth.texture.destroy()
    bank.backdrop?.texture.destroy()
    bank.coverage?.stable.texture.destroy()
    bank.coverage?.msaa.texture.destroy()
    for (const target of bank.bloom) target.texture.destroy()
    bank.motion?.texture.destroy()
  }

  release() {
    const ready = this.ready
    if (!ready) return
    this.ready = null
    this.destroyBank(ready.high)
    if (ready.low) this.destroyBank(ready.low)
    ready.display.texture.destroy()
  }

  destroy() {
    this.release()
    this.loupe?.scene.texture.destroy()
    this.loupe?.multisample.texture.destroy()
    this.loupe?.depth.texture.destroy()
    this.loupe = undefined
    this.emptyCoverage.texture.destroy()
    this.emptyOrbitMsaa.texture.destroy()
    this.emptyGeographyMsaa.texture.destroy()
  }
}
