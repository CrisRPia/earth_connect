import type { OrbitCoverage } from '../workspace/solarOrbits.ts'
import type { MotionBlurUniforms } from './motion-blur.ts'
import { getPostPipelines, type PostPipelines } from './postPipelines.ts'
import { PostTargets, type ReadyTargets, type RenderBank, type SceneBindings } from './postTargets.ts'
import { packSelectedMarkers, PostUniforms, selectedMarkerStorage } from './postUniforms.ts'

export const LOUPE_TEXTURE_SIZE = 320
export type LoupeOverlay = {
  x: number
  y: number
  radiusCss: number
  aimX: number
  aimY: number
  locked: boolean
  zoom: number
  selected?: [number, number] | null
}
export type MarkerUniform = {
  u: number
  v: number
  opacity: number
  unitsPerPixel: number
}
export type PostMarkers = {
  hover: MarkerUniform
  earthMorph: number
  selEarth: MarkerUniform
  selMoon: MarkerUniform
  selMars: MarkerUniform
}
export type TileRect = { x: number; y: number; width: number; height: number; index: number; count: number }
export type PrepareOrbits = (
  encoder: GPUCommandEncoder,
  depthView: GPUTextureView,
  width: number,
  height: number,
) => OrbitCoverage | null
export type PostMotionAtmospheres = (
  encoder: GPUCommandEncoder,
  targetView: GPUTextureView,
  depthView: GPUTextureView,
) => void
export type PostSceneEffect = (
  encoder: GPUCommandEncoder,
  sceneView: GPUTextureView,
  width: number,
  height: number,
) => GPUTextureView | null | void
export type Presentation = {
  hdr: boolean
  exposure: number
  glow: number
  ratio: number
  cursor: [number, number] | null
  hoverScreen?: [number, number] | null
  hoverBody: number
  markers: PostMarkers
  loupe?: LoupeOverlay | null
  motion?: MotionBlurUniforms
  lowRes?: boolean
  tile?: TileRect
  prepareOrbits?: PrepareOrbits
  postMotionAtmospheres?: PostMotionAtmospheres
  postScene?: PostSceneEffect
  directCompose?: boolean
}

const transparentClear = [0, 0, 0, 0]
const hdrClear = [0.018 / 12.92, 0.026 / 12.92, 0.039 / 12.92, 1]
const sdrClear = [0.018, 0.026, 0.039, 1]
const backdropClear = [0, 0, 0, 1]
const geographyClear = [0, 0, -1, 0]
const bloomLabels = ['Bloom pass 0', 'Bloom pass 1', 'Bloom pass 2']

// WebGPU consumes pass descriptors synchronously, so the next pass can reuse their attachments.
class PostPasses {
  readonly color: GPURenderPassColorAttachment
  readonly depth: GPURenderPassDepthStencilAttachment
  private readonly surfacePass: GPURenderPassDescriptor
  private readonly fullscreenPass: GPURenderPassDescriptor
  private readonly fullscreenColor: GPURenderPassColorAttachment

  constructor(unusedView: GPUTextureView, reverseDepth: boolean) {
    this.color = { view: unusedView, loadOp: 'clear', storeOp: 'store' }
    this.depth = {
      view: unusedView,
      depthClearValue: reverseDepth ? 0 : 1,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
    }
    this.surfacePass = { colorAttachments: [this.color], depthStencilAttachment: this.depth }
    this.fullscreenColor = { view: unusedView, loadOp: 'clear', storeOp: 'store' }
    this.fullscreenPass = { colorAttachments: [this.fullscreenColor] }
  }

  beginSurface(encoder: GPUCommandEncoder, label: string) {
    this.surfacePass.label = label
    return encoder.beginRenderPass(this.surfacePass)
  }

  beginFullscreen(encoder: GPUCommandEncoder, label: string, view: GPUTextureView) {
    this.fullscreenPass.label = label
    this.fullscreenColor.view = view
    return encoder.beginRenderPass(this.fullscreenPass)
  }

  reset(unusedView: GPUTextureView) {
    this.fullscreenColor.view = this.color.view = this.depth.view = unusedView
    this.color.resolveTarget = undefined
  }
}

export class PostProcess {
  private readonly targets: PostTargets
  private readonly uniforms: PostUniforms
  private readonly passes: PostPasses
  private readonly lastStaticMarkers = selectedMarkerStorage()
  private readonly selectedMarkerScratch = selectedMarkerStorage()
  private pipelines?: PostPipelines
  private displayValid = false
  private displayedMotion = false
  private displayedStaticResolve = false
  private bakedStaticMarkers = false
  private cursorGroup?: GPUBindGroup

  constructor(
    private device: GPUDevice,
    private format: GPUTextureFormat,
    private transparent: boolean,
    private reverseDepth = false,
  ) {
    this.uniforms = new PostUniforms(device)
    this.targets = new PostTargets(device, format, reverseDepth, this.uniforms)
    this.passes = new PostPasses(this.targets.emptyOrbit.view, reverseDepth)
  }

  async initialize() {
    this.pipelines = await getPostPipelines(this.device, this.format, this.reverseDepth)
  }

  private requirePipelines() {
    if (!this.pipelines) throw new Error('Postprocess pipelines have not been initialized')
    return this.pipelines
  }

  configure(width: number, height: number, outWidth: number, outHeight: number, ratio: number) {
    if (!this.targets.configure(width, height, outWidth, outHeight, ratio, this.requirePipelines())) return false
    this.resetDisplay()
    return true
  }

  get isLowResActive() {
    const ready = this.targets.current
    return ready !== null && ready.active === ready.low
  }
  get hasValidDisplay() {
    return this.displayValid
  }
  hasAnnotations(lowRes = false) {
    const ready = this.targets.current
    return (lowRes ? ready?.low?.annotationsValid : ready?.high.annotationsValid) ?? false
  }

  invalidateAnnotations() {
    const ready = this.targets.current
    if (!ready) return
    ready.high.annotationsValid = false
    if (ready.low) ready.low.annotationsValid = false
  }

  annotationBankIsLowRes(lowRes: boolean, tile: TileRect | undefined) {
    return tile && tile.index < tile.count - 1 ? this.isLowResActive : lowRes
  }
  get hasValidHeroBackdrop() {
    return this.targets.current?.high.backdropValid ?? false
  }

  beginAnnotations(encoder: GPUCommandEncoder, lowRes = false) {
    const ready = this.targets.requireReady()
    const bank = this.targets.surfaceBank(ready, lowRes)
    const annotations = this.targets.ensureAnnotations(ready, bank)
    const { color, depth } = this.passes
    color.view = annotations.geography.view
    color.resolveTarget = undefined
    color.clearValue = geographyClear
    color.loadOp = 'clear'
    color.storeOp = 'store'
    depth.view = annotations.depth.view
    depth.depthLoadOp = 'clear'
    depth.depthStoreOp = 'discard'
    return this.passes.beginSurface(encoder, 'Geographic annotations')
  }

  recordAnnotations(lowRes: boolean) {
    const bank = this.targets.surfaceBank(this.targets.requireReady(), lowRes)
    bank.annotationsValid = true
    bank.annotationsUpdated = true
  }

  beginLoupe(encoder: GPUCommandEncoder, hdr: boolean) {
    const loupe = this.targets.ensureLoupe(this.requirePipelines(), LOUPE_TEXTURE_SIZE)
    const { color, depth } = this.passes
    color.view = loupe.multisample.view
    color.resolveTarget = loupe.scene.view
    color.clearValue = hdr ? hdrClear : sdrClear
    color.loadOp = 'clear'
    color.storeOp = 'discard'
    depth.view = loupe.depth.view
    depth.depthLoadOp = 'clear'
    depth.depthStoreOp = 'discard'
    return this.passes.beginSurface(encoder, 'Optical loupe mini-pass')
  }

  /**
   * Single-pass 4x MSAA hero render when the camera is actively moving (scrolling):
   * draws planets, atmospheres, and overlays together and discards MSAA color + depth
   * right after resolving to HDR `scene`, avoiding a 2-pass MSAA RAM round-trip.
   */
  beginHeroDirect(encoder: GPUCommandEncoder, hdr: boolean) {
    const { high: bank } = this.targets.requireReady()
    bank.backdropValid = false
    bank.needsStaticAtmosphere = false
    const { color, depth } = this.passes
    color.view = bank.multisample.view
    color.resolveTarget = bank.scene.view
    color.clearValue = hdr ? hdrClear : sdrClear
    color.loadOp = 'clear'
    color.storeOp = 'discard'
    depth.view = bank.depth.view
    depth.depthLoadOp = 'clear'
    depth.depthStoreOp = 'discard'
    return this.passes.beginSurface(encoder, '4x MSAA Hero scene')
  }

  /**
   * Render the slow-changing hero planet backdrop (Mars, Earth, Moon, Sky, Atmospheres) into
   * 4x MSAA, resolving to a cached 1x HDR backdrop while preserving 4x MSAA color + depth
   * for the immediately following live overlay pass.
   */
  beginHeroBackdrop(encoder: GPUCommandEncoder, hdr: boolean) {
    const { high: bank, pipelines } = this.targets.requireReady()
    const backdrop = this.targets.ensureBackdrop(bank, pipelines.backdropBlit)
    bank.backdropValid = Boolean(backdrop)
    bank.needsStaticAtmosphere = false
    const { color, depth } = this.passes
    color.view = bank.multisample.view
    color.resolveTarget = backdrop?.view
    color.clearValue = hdr ? hdrClear : sdrClear
    color.loadOp = 'clear'
    color.storeOp = 'store'
    depth.view = bank.depth.view
    depth.depthLoadOp = 'clear'
    depth.depthStoreOp = 'store'
    return this.passes.beginSurface(encoder, '4x MSAA Earth surface')
  }

  /**
   * Draw live 60 FPS hero overlays (Bridge arc + Stardust Title/CTA) onto the 4x MSAA target
   * while reusing the exact 4x MSAA planet depth buffer. When `fromCache` is true, blits the
   * cached HDR backdrop in 1 fullscreen triangle instead of re-rendering all planets.
   */
  beginHeroOverlay(encoder: GPUCommandEncoder, fromCache: boolean) {
    const { high: bank, pipelines } = this.targets.requireReady()
    const { color, depth } = this.passes
    color.view = bank.multisample.view
    color.resolveTarget = bank.scene.view
    color.clearValue = backdropClear
    color.loadOp = fromCache ? 'clear' : 'load'
    color.storeOp = 'discard'
    depth.view = bank.depth.view
    depth.depthLoadOp = 'load'
    depth.depthStoreOp = 'store'
    const pass = this.passes.beginSurface(
      encoder,
      fromCache ? 'Hero cached backdrop and overlays' : 'Hero live overlays',
    )
    if (fromCache && pipelines.backdropBlit && bank.backdrop) {
      pass.setPipeline(pipelines.backdropBlit)
      pass.setBindGroup(0, bank.backdrop.group)
      pass.draw(3)
    }
    return pass
  }

  begin(encoder: GPUCommandEncoder, hdr: boolean, storeDepth = false, lowRes = false, tile?: TileRect) {
    const ready = this.targets.requireReady()
    const bank = this.targets.surfaceBank(ready, lowRes)
    const firstTile = !tile || tile.index === 0
    const lastTile = !tile || tile.index === tile.count - 1
    const loadOp = firstTile ? 'clear' : 'load'
    const keepDepth = storeDepth || !lastTile
    const { color, depth } = this.passes
    color.view = bank.multisample.view
    color.resolveTarget = lastTile ? bank.scene.view : undefined
    color.clearValue = this.transparent ? transparentClear : hdr ? hdrClear : sdrClear
    color.loadOp = loadOp
    color.storeOp = lastTile ? 'discard' : 'store'
    depth.view = bank.depth.view
    depth.depthLoadOp = loadOp
    depth.depthStoreOp = keepDepth ? 'store' : 'discard'
    const pass = this.passes.beginSurface(encoder, '4x MSAA Earth surface')
    if (tile) pass.setScissorRect(tile.x, tile.y, tile.width, tile.height)
    return pass
  }

  finish(
    encoder: GPUCommandEncoder,
    output: GPUTextureView,
    p: Presentation,
    redrawSurface: boolean,
    rebuildDisplay: boolean,
  ) {
    const ready = this.targets.requireReady()
    const pendingTile = redrawSurface && Boolean(p.tile && p.tile.index < p.tile.count - 1)
    if (pendingTile) {
      // Show the last completed image while the high-res bank accumulates the next image.
      const bank = ready.active
      const bakedMode = this.displayedMotion ? 2 : this.bakedStaticMarkers ? 1 : 0
      this.uniforms.writePresentation(p, ready.high, bank === ready.high, bakedMode, Boolean(bank.lastOrbitCoverage))
      this.present(encoder, output, p, ready, 'Present cached surface during tile settle')
      return { bloom: false, composition: false, motion: false }
    }
    return this.finishScene(encoder, output, p, ready, redrawSurface, rebuildDisplay)
  }

  private finishScene(
    encoder: GPUCommandEncoder,
    output: GPUTextureView,
    p: Presentation,
    ready: ReadyTargets,
    redrawSurface: boolean,
    rebuildDisplay: boolean,
  ) {
    const bank = redrawSurface ? this.targets.surfaceBank(ready, p.lowRes) : ready.active
    const bankSwitched = bank !== ready.active
    ready.active = bank
    const resolved = this.resolveScene(encoder, ready, p, redrawSurface, rebuildDisplay)
    const motion = resolved.motion
    const postScene = redrawSurface ? this.encodePostScene(encoder, ready, p) : null
    const source = resolved.source ?? postScene ?? bank.baseSource
    const motionChanged = motion !== this.displayedMotion
    const sceneUpdated = redrawSurface || resolved.updated
    if (sceneUpdated || motionChanged) bank.bloomValid = false
    const rebuildBloom = p.hdr && p.glow > 0 && !bank.bloomValid
    if (rebuildBloom) this.encodeBloom(encoder, ready, p.ratio, source)
    const composition = this.finishOutput(encoder, output, p, ready, source, {
      redrawSurface,
      rebuildDisplay,
      sceneUpdated,
      rebuildBloom,
      motion,
      motionChanged,
      bankSwitched,
    })
    this.displayedMotion = motion
    return { bloom: rebuildBloom, composition, motion }
  }

  private finishOutput(
    encoder: GPUCommandEncoder,
    output: GPUTextureView,
    p: Presentation,
    ready: ReadyTargets,
    source: SceneBindings,
    flags: {
      redrawSurface: boolean
      rebuildDisplay: boolean
      sceneUpdated: boolean
      rebuildBloom: boolean
      motion: boolean
      motionChanged: boolean
      bankSwitched: boolean
    },
  ) {
    if (p.directCompose && flags.redrawSurface && !flags.motion) {
      this.encodeComposition(encoder, ready, source, output, 'Direct tone map')
      this.displayValid = false
      return true
    }
    const composition =
      flags.rebuildDisplay ||
      flags.sceneUpdated ||
      flags.rebuildBloom ||
      flags.motionChanged ||
      flags.bankSwitched ||
      !this.displayValid
    if (composition) this.encodeComposition(encoder, ready, source)
    this.present(encoder, output, p, ready, 'Present cached surface and markers')
    return composition
  }

  private prepareOrbits(encoder: GPUCommandEncoder, bank: RenderBank, prepare: PrepareOrbits | undefined) {
    return (bank.lastOrbitCoverage = prepare?.(encoder, bank.depth.view, bank.width, bank.height) ?? null)
  }

  private resolveScene(
    encoder: GPUCommandEncoder,
    ready: ReadyTargets,
    p: Presentation,
    redrawSurface: boolean,
    rebuildDisplay: boolean,
  ): { source: SceneBindings | null; motion: boolean; updated: boolean } {
    const { active: bank, high, pipelines } = ready
    const motionInput = redrawSurface && pipelines.getMotion ? p.motion : undefined
    const activeOrbits = redrawSurface ? this.prepareOrbits(encoder, bank, p.prepareOrbits) : bank.lastOrbitCoverage
    const canBakeStatic = Boolean(pipelines.getStaticResolve)
    const hasSelectedMarkers = packSelectedMarkers(this.selectedMarkerScratch, p.markers)
    const willBakeStaticMarkers = !motionInput && canBakeStatic && hasSelectedMarkers
    const needsStaticTarget = !motionInput && canBakeStatic && (willBakeStaticMarkers || Boolean(activeOrbits))
    const rebuildStatic =
      needsStaticTarget &&
      this.needsStaticResolve(redrawSurface, rebuildDisplay, bank, activeOrbits, willBakeStaticMarkers)
    this.uniforms.writePresentation(
      p,
      high,
      false,
      motionInput ? 2 : willBakeStaticMarkers ? 1 : 0,
      Boolean(activeOrbits),
    )
    const motion = motionInput ? this.encodeMotion(encoder, ready, motionInput, activeOrbits) : null
    const restoredAtmosphere = this.encodePostMotionAtmospheres(encoder, bank, p, redrawSurface, motion)
    bank.annotationsUpdated = false
    if (motion) {
      this.displayedStaticResolve = false
      return { source: motion, motion: true, updated: true }
    }
    return this.resolveStaticTarget(encoder, ready, activeOrbits, {
      needsTarget: needsStaticTarget,
      needsRebuild: rebuildStatic || restoredAtmosphere,
      willBakeMarkers: willBakeStaticMarkers,
      restoredAtmosphere,
    })
  }

  private encodePostMotionAtmospheres(
    encoder: GPUCommandEncoder,
    bank: RenderBank,
    p: Presentation,
    redrawSurface: boolean,
    motion: SceneBindings | null,
  ) {
    if (redrawSurface) {
      if (motion && p.postMotionAtmospheres) {
        p.postMotionAtmospheres(encoder, motion.view, bank.depth.view)
        bank.needsStaticAtmosphere = true
      } else {
        bank.needsStaticAtmosphere = false
      }
      return false
    }
    if (!motion && bank.needsStaticAtmosphere && p.postMotionAtmospheres) {
      p.postMotionAtmospheres(encoder, bank.scene.view, bank.depth.view)
      bank.needsStaticAtmosphere = false
      return true
    }
    return false
  }

  private resolveStaticTarget(
    encoder: GPUCommandEncoder,
    ready: ReadyTargets,
    orbits: OrbitCoverage | null,
    state: {
      needsTarget: boolean
      needsRebuild: boolean
      willBakeMarkers: boolean
      restoredAtmosphere: boolean
    },
  ): { source: SceneBindings | null; motion: boolean; updated: boolean } {
    if (state.needsTarget) {
      if (state.needsRebuild || !ready.active.motion) {
        const target = this.encodeStaticResolve(encoder, ready, orbits)
        this.bakedStaticMarkers = state.willBakeMarkers
        this.lastStaticMarkers.set(this.selectedMarkerScratch)
        this.displayedStaticResolve = Boolean(target)
        return { source: target, motion: false, updated: Boolean(target) || state.restoredAtmosphere }
      }
      this.displayedStaticResolve = true
      return { source: ready.active.motion, motion: false, updated: false }
    }
    const cleared = this.bakedStaticMarkers || this.displayedStaticResolve
    this.bakedStaticMarkers = false
    this.lastStaticMarkers.fill(0)
    this.displayedStaticResolve = false
    return { source: null, motion: false, updated: state.restoredAtmosphere || cleared }
  }

  private needsStaticResolve(
    redrawSurface: boolean,
    rebuildDisplay: boolean,
    bank: RenderBank,
    orbits: OrbitCoverage | null,
    willBakeMarkers: boolean,
  ) {
    const needsResolve = willBakeMarkers || Boolean(orbits)
    if (redrawSurface) return needsResolve
    if (this.displayedMotion && needsResolve) return true
    if (this.bakedStaticMarkers !== willBakeMarkers) return true
    if (!willBakeMarkers) return false
    if (rebuildDisplay || bank.annotationsUpdated) return true
    for (let i = 0; i < this.lastStaticMarkers.length; i++) {
      if (this.lastStaticMarkers[i] !== this.selectedMarkerScratch[i]) return true
    }
    return false
  }

  private encodeStaticResolve(
    encoder: GPUCommandEncoder,
    { active: bank, pipelines }: ReadyTargets,
    orbits: OrbitCoverage | null,
  ) {
    const pipeline = pipelines.getStaticResolve?.()
    if (!pipeline) return null
    const target = this.targets.ensureMotion(pipelines, bank)
    if (!bank.staticResolveGroup || bank.staticResolveOrbits !== orbits) {
      bank.staticResolveGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 1, resource: bank.scene.view },
          { binding: 3, resource: { buffer: this.uniforms.composite } },
          { binding: 4, resource: bank.geographyView },
          ...this.targets.orbitEntries(orbits),
        ],
      })
      bank.staticResolveOrbits = orbits
    }
    const pass = this.passes.beginFullscreen(encoder, 'Static marker and orbit resolve', target.view)
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bank.staticResolveGroup)
    pass.draw(3)
    pass.end()
    return target
  }

  private encodeMotion(
    encoder: GPUCommandEncoder,
    { active: bank, pipelines }: ReadyTargets,
    motion: MotionBlurUniforms,
    orbits: OrbitCoverage | null,
  ) {
    const pipeline = pipelines.getMotion?.()
    if (!pipeline) return null
    const motionUniform = this.uniforms.motionBuffer()
    const target = this.targets.ensureMotion(pipelines, bank)
    if (!bank.motionGroup || bank.motionOrbits !== orbits) {
      bank.motionGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: motionUniform } },
          { binding: 1, resource: bank.scene.view },
          { binding: 2, resource: bank.depth.view },
          { binding: 3, resource: { buffer: this.uniforms.composite } },
          { binding: 4, resource: bank.geographyView },
          ...this.targets.orbitEntries(orbits),
        ],
      })
      bank.motionOrbits = orbits
    }
    this.device.queue.writeBuffer(motionUniform, 0, motion)
    const pass = this.passes.beginFullscreen(encoder, 'Camera motion blur', target.view)
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bank.motionGroup)
    pass.draw(3)
    pass.end()
    return target
  }

  private encodePostScene(encoder: GPUCommandEncoder, { active: bank, pipelines }: ReadyTargets, p: Presentation) {
    const view = p.postScene?.(encoder, bank.scene.view, bank.width, bank.height)
    return view ? this.targets.bindPostScene(pipelines, bank, view) : null
  }

  private encodeBloom(
    encoder: GPUCommandEncoder,
    { active: bank, high, pipelines }: ReadyTargets,
    ratio: number,
    source: SceneBindings,
  ) {
    const bloomRatio = (bank.width / Math.max(1, high.width)) * ratio
    for (let i = 0; i < bloomLabels.length; i++) {
      this.uniforms.writeBloom(i, bank.width, bank.height, bloomRatio)
      const pass = this.passes.beginFullscreen(encoder, bloomLabels[i], bank.bloom[i % 2].view)
      pass.setPipeline(pipelines.bloom)
      pass.setBindGroup(0, i === 0 ? source.bloomGroup : bank.bloomBlurGroups[i - 1])
      pass.draw(3)
      pass.end()
    }
    bank.bloomValid = true
  }

  private encodeComposition(
    encoder: GPUCommandEncoder,
    { display, pipelines }: ReadyTargets,
    source: SceneBindings,
    targetView: GPUTextureView = display.view,
    label = 'Cache tone map',
  ) {
    const pass = this.passes.beginFullscreen(encoder, label, targetView)
    pass.setPipeline(pipelines.composition)
    pass.setBindGroup(0, source.compositionGroup)
    pass.draw(3)
    pass.end()
    if (targetView === display.view) this.displayValid = true
  }

  private present(
    encoder: GPUCommandEncoder,
    output: GPUTextureView,
    p: Presentation,
    { active, high, pipelines }: ReadyTargets,
    label: string,
  ) {
    const pass = this.passes.beginFullscreen(encoder, label, output)
    pass.setPipeline(pipelines.presentation)
    pass.setBindGroup(0, active.presentationGroup)
    pass.draw(3)
    this.drawOverlay(pass, p, high, pipelines)
    pass.end()
  }

  private drawOverlay(pass: GPURenderPassEncoder, p: Presentation, viewport: RenderBank, pipelines: PostPipelines) {
    const loupe = this.targets.loupe
    if (p.loupe && loupe) {
      this.uniforms.writeLoupe(p, p.loupe, viewport)
      pass.setPipeline(pipelines.getLoupe())
      pass.setBindGroup(0, loupe.group)
      pass.draw(6)
    } else if (p.cursor) {
      this.uniforms.writeCursor(p.cursor, viewport, p.ratio)
      const pipeline = pipelines.getCursor()
      this.cursorGroup ??= this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.uniforms.cursor } }],
      })
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, this.cursorGroup)
      pass.draw(6)
    }
  }

  private resetDisplay() {
    this.passes.reset(this.targets.emptyOrbit.view)
    this.displayValid = false
    this.displayedMotion = false
    this.displayedStaticResolve = false
    this.bakedStaticMarkers = false
    this.lastStaticMarkers.fill(0)
  }

  suspend() {
    this.targets.release()
    this.resetDisplay()
  }

  destroy() {
    this.suspend()
    this.targets.destroy()
    this.uniforms.destroy()
  }
}
