import { type TileRect } from './postprocess.ts'
import { cameraChanged, motionBlurUniforms } from './motion-blur.ts'
import { raceAbort } from './gpu.ts'
import { cameraBasis, EARTH_AXIS, ease, FOV, type Camera, type Rotation } from './geometry.ts'
import { contourDetail } from './contours.ts'
import { scoreMipCount } from './computed-scores.ts'
import type { SolarBodies, SolarFrame } from '../workspace/solarCamera.ts'
import type { SolarScene } from '../workspace/solarScene.ts'
import type { RenderPhase, HeroStage, SurfaceCursor, SurfaceCameraHistory, SurfaceScoreStyle } from './surfaceTypes.ts'
import type { SurfaceUniformBase } from './surfaceUniforms.ts'
import type { SurfaceState } from './surfaceState.ts'

type FrameDimensions = ReturnType<SurfaceFrameLoop['configureFrame']>
export type FrameView = ReturnType<SurfaceFrameLoop['updateFrameView']>
type FrameResolution = ReturnType<SurfaceFrameLoop['planResolution']>
type RenderFrameEarth = ReturnType<SurfaceFrameLoop['planEarthGeometry']>
export type FrameInteraction = ReturnType<SurfaceFrameLoop['planInteraction']>
export type RenderFrame = ReturnType<SurfaceFrameLoop['planFrame']>

function settleTile(width: number, height: number, index: number): TileRect {
  // Split on even coordinates so every 2x2 derivative quad lies strictly inside one tile.
  const midX = (width >> 1) & ~1
  const midY = (height >> 1) & ~1
  if (midX < 2 || midY < 2) return { x: 0, y: 0, width, height, index: 0, count: 1 }
  const col = index & 1
  const row = (index >> 1) & 1
  return {
    x: col ? midX : 0,
    y: row ? midY : 0,
    width: col ? width - midX : midX,
    height: row ? height - midY : midY,
    index,
    count: 4,
  }
}

export class SurfaceFrameLoop {
  private frameWaiters = new Set<() => void>()
  private overlayDirty = false
  private displayDirty = false
  private annotationsDirty = false
  private dirty = false
  private lastStandaloneCamera?: { distance: number; rotation: Rotation; center: [number, number, number] }
  private animationFrame = 0
  private rendering = false
  private readonly heroStartedAt = performance.now()
  private readonly uniformScratch: SurfaceUniformBase = {
    anchors: [],
    cutoff: 0,
    contrast: 0,
    topRange: 0,
    emission: 0,
    contextFloor: 0,
    contextOpacity: 0,
    minimumScore: 0,
    highlightOpacity: 0,
    morph: 0,
    relief: 0,
    bestScore: 0,
    scoreMipCount: scoreMipCount,
    landContourInterval: 0,
    depthContourInterval: 0,
    contourOpacity: 0,
    hdr: false,
    autoPalette: false,
    showGrid: false,
    preservePeaks: false,
    showImagery: false,
    terrainReady: false,
    nativeDepth: false,
    earthReady: false,
    earthTilesReady: 0,
    poleHeights: [0, 0],
    meshRelief: 0,
    lonShift: 0,
    sunDirection: [0, 0, 0],
    eyePos: [0, 0, 0],
  }

  constructor(private readonly state: SurfaceState) {}

  setHeroBodies(bodies: SolarBodies) {
    if (!this.state.heroStage) return
    this.state.heroStage.bodies = bodies
    this.state.heroBackdrop = null
    this.state.solar?.setBodies(bodies)
    this.invalidate(false)
  }

  setPaused(paused: boolean) {
    this.state.heroPaused = paused
    if (!paused && this.state.phase === 'live' && !this.state.destroyed && !this.state.lost) {
      if (this.state.heroStage?.animate) this.invalidate(false)
      else if (this.state.peakLoupe && this.state.peakLoupeState) {
        this.state.peakLoupeState.lastTime = performance.now()
        this.invalidateOverlay()
      }
    }
  }

  setPhase(phase: RenderPhase) {
    if (this.state.phase === phase) return
    this.state.phase = phase
    if (phase === 'prepare') this.state.tilesFading = false
    if (phase !== 'prepare' && !this.state.destroyed && !this.state.lost) this.invalidate(false)
  }

  /** Transition out of `prepare`, render one settled frame, and await its GPU queue fence. */
  async settleFrame(signal?: AbortSignal): Promise<void> {
    signal?.throwIfAborted()
    if (this.state.destroyed || this.state.lost) return
    if (this.state.phase === 'prepare') this.state.phase = 'settle'
    let waiter!: () => void
    const submitted = new Promise<void>(resolve => {
      waiter = resolve
      this.frameWaiters.add(resolve)
    })
    this.invalidate(false)
    await raceAbort(submitted, signal).finally(() => this.frameWaiters.delete(waiter))
    signal?.throwIfAborted()
    if (this.state.destroyed || this.state.lost) return
    await raceAbort(this.state.device.queue.onSubmittedWorkDone(), signal)
  }

  invalidateHeroFrame() {
    if (!this.state.heroStage || this.state.destroyed || this.state.lost) return
    this.invalidate(false)
  }

  cancelFrame() {
    cancelAnimationFrame(this.animationFrame)
    this.animationFrame = 0
  }

  private schedule() {
    this.state.telemetry.setBoolean('idle', false)
    if (this.animationFrame || this.rendering || this.state.lost || this.state.destroyed) return
    this.animationFrame = requestAnimationFrame(this.renderFrame)
  }

  invalidate(annotations = true) {
    this.dirty = true
    this.state.settlePass = -1
    this.annotationsDirty ||= annotations
    this.displayDirty = true
    if (this.state.lockedLoupe) this.state.lockedLoupe.dirty = true
    this.schedule()
  }

  invalidateDisplay() {
    this.displayDirty = true
    this.schedule()
  }

  invalidateOverlay() {
    this.overlayDirty = true
    this.schedule()
  }

  private renderFrame = async () => {
    this.animationFrame = 0
    if (this.state.lost || this.state.destroyed || this.rendering) return
    // Keep the scene state and redraw when the preview becomes visible.
    if (!this.state.canvas.clientWidth || !this.state.canvas.clientHeight) return
    this.rendering = true
    try {
      this.state.input.applyPendingMove()
      if (this.hasPendingDraw()) {
        const redraw = this.dirty,
          annotations = this.annotationsDirty,
          display = this.displayDirty
        this.dirty = false
        this.annotationsDirty = false
        this.displayDirty = false
        this.overlayDirty = false
        this.render(redraw, annotations, display)
      }
    } catch (error) {
      this.state.tilesFading = false
      if (!this.state.destroyed && !this.state.lost)
        this.state.onError(error instanceof Error ? error : new Error(String(error)))
    } finally {
      this.rendering = false
      this.schedulePendingFrame()
    }
  }

  hasPendingDraw() {
    return this.dirty || this.annotationsDirty || this.displayDirty || this.overlayDirty
  }

  private schedulePendingFrame() {
    const keepFading = this.state.tilesFading && this.state.phase !== 'prepare'
    const flying = this.state.solar?.camera.flying
    // Input events schedule work. Keep flights ticking even if a frame was skipped or errored.
    if (this.hasPendingDraw() || flying || keepFading) {
      if (flying || keepFading) this.dirty = true
      this.schedule()
    }
  }

  private render(redraw = true, annotations = true, display = true) {
    const { device, pipelines } = this.state
    if (this.state.destroyed || this.state.lost || this.state.phase === 'prepare' || !pipelines) return false
    const frame = this.planFrame(redraw, annotations, display)
    this.state.draws.prepareEarthDraw(device, frame)
    const encoder = device.createCommandEncoder({ label: 'Surface frame' })
    if (frame.redraw) this.state.draws.encodeScene(encoder, frame, pipelines)
    this.state.draws.encodeAnnotations(encoder, frame, pipelines)
    const rect = this.state.canvas.getBoundingClientRect()
    const locked = frame.view.flying ? null : this.state.lockedLoupe
    const loupeOverlay = this.state.loupe.renderLoupe(encoder, frame, rect, locked)
    const built = this.state.display.finishFrame(encoder, frame, rect, loupeOverlay)
    device.queue.submit([encoder.finish()])
    this.state.display.updateFrameTiles(frame, rect, locked, loupeOverlay)
    this.recordFrameCamera(frame)
    this.scheduleRefinement(frame, built.motion)
    this.state.display.writeDrawTelemetry(frame, built)
    this.state.display.writeDisplayTelemetry(frame, built, loupeOverlay)
    const { sceneFrame, solar } = frame.view
    if (sceneFrame && solar) this.state.display.publishSolarFrame(solar, sceneFrame, frame.hero, frame.redraw)
    this.completeFrame(frame)
    return true
  }

  private planFrame(redraw: boolean, annotations: boolean, display: boolean) {
    const hero = this.state.heroStage
    const size = this.configureFrame(hero)
    if (size.resized) redraw = annotations = display = true
    const hdr = this.state.options.hdr
    const camera = this.state.view.camera()
    const style = this.state.style
    const view = this.updateFrameView(camera, hero, redraw)
    const clientHeight = Math.max(1, this.state.canvas.clientHeight)
    const { sceneFrame, solar } = view
    const renderEarth = sceneFrame && solar ? solar.drawEarth(sceneFrame, clientHeight) : true
    if (this.needsEarthCoverage()) annotations = true
    const resolution = this.planResolution(size, view, redraw)
    const earth = this.planEarthGeometry(sceneFrame, solar, clientHeight)
    const interaction = this.planInteraction(hero, view, resolution)
    if (this.needsFrameAnnotations(redraw, resolution, interaction)) annotations = true
    const { earthMorph } = earth
    const metresPerPixel = (2 * Math.tan(FOV / 2) * (view.camera.distance - earthMorph) * EARTH_AXIS) / clientHeight
    const detail = contourDetail(metresPerPixel)
    const tileRevision = (this.state.earthTiles?.revision ?? 0) + (solar?.tileRevision ?? 0)
    const heroBackdropEligible = this.canEncodeHeroBackdrop(hero, view, resolution)
    const canUseHeroBackdrop =
      redraw && heroBackdropEligible && this.canReuseHeroBackdrop(hero, view, resolution, hdr, tileRevision)
    const { peakLoupeAnimating, peakCmChanged } = this.state.loupe.updatePeakLoupe(view.frameTime)
    if (peakCmChanged) redraw = display = true
    const tileFade = view.flying && solar ? solar.camera.flightTileFade(view.frameTime) : 1
    const surfaceUniformBase = this.surfaceUniformBase(view, earth, style, hdr, tileFade)
    return {
      hero,
      hdr,
      size,
      view,
      clientHeight,
      renderEarth,
      resolution,
      earth,
      interaction,
      metresPerPixel,
      detail,
      tileRevision,
      heroBackdropEligible,
      canUseHeroBackdrop,
      peakLoupeAnimating,
      peakCmChanged,
      tileFade,
      surfaceUniformBase,
      drawSystemOrbits: Boolean(sceneFrame && this.state.solarFocus === 'system'),
      redraw,
      annotations,
      display,
    }
  }

  private needsEarthCoverage() {
    return this.state.options.dataBoundary && this.state.solarFocus === 'earth' && !this.state.post.hasCurrentCoverage
  }

  private needsFrameAnnotations(redraw: boolean, resolution: FrameResolution, interaction: FrameInteraction) {
    const { skipAnnotations, hasSelectedMarker, hover, earthBoundary } = interaction
    if (skipAnnotations) return false
    if (redraw && !this.state.post.hasAnnotations(resolution.useLowRes)) return true
    return this.state.annotationsStale && Boolean(hasSelectedMarker || hover || earthBoundary)
  }

  private canEncodeHeroBackdrop(hero: HeroStage | undefined, view: FrameView, resolution: FrameResolution) {
    return Boolean(hero && view.solar && view.sceneFrame && !view.motion && !resolution.tile && !resolution.useLowRes)
  }

  private configureFrame(hero: HeroStage | undefined) {
    const canvas = this.state.canvas
    const displayRatio = hero || this.state.peakLoupe ? 1 : Math.min(window.devicePixelRatio || 1, 2)
    const progressive = !hero && displayRatio > 1.25
    const maxDim = this.state.device.limits.maxTextureDimension2D
    // Render interactive motion/preview frames at DPR 1 and refine into native DPR 2
    // across 4 even-aligned scissor tiles once motion stops on HiDPI screens.
    const baseWidth = Math.min(
      progressive ? maxDim >> 1 : maxDim,
      Math.max(1, Math.round(canvas.clientWidth * (hero ? displayRatio : 1))),
    )
    const baseHeight = Math.min(
      progressive ? maxDim >> 1 : maxDim,
      Math.max(1, Math.round(canvas.clientHeight * (hero ? displayRatio : 1))),
    )
    const width = progressive ? baseWidth * 2 : baseWidth
    const height = progressive ? baseHeight * 2 : baseHeight
    const ratio = width / Math.max(1, canvas.clientWidth)
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    const resized = this.state.post.configure(baseWidth, baseHeight, width, height, ratio)
    if (resized) {
      this.state.annotationsStale = true
      this.state.settlePass = -1
      this.state.cameraHistory = undefined
      this.lastStandaloneCamera = undefined
    }
    return { baseWidth, baseHeight, width, height, ratio, progressive, resized }
  }

  private updateFrameView(camera: Camera, hero: HeroStage | undefined, redraw: boolean) {
    const solar = this.state.solar
    const frameTime = performance.now()
    const heroTimeSeconds = hero ? (frameTime - this.heroStartedAt) / 1000 : 0
    const sceneFrame = hero
      ? hero.frame(camera.aspect, heroTimeSeconds)
      : solar?.camera.update(solar.bodies, this.state.solarFocus, camera, frameTime)
    const flying = hero ? false : (solar?.camera.flying ?? false)
    this.updateTileFades(solar, frameTime, flying)
    const stableCamera = sceneFrame
    const prior = this.state.cameraHistory
    const cameraMoved = !hero && redraw && this.frameCameraMoved(camera, stableCamera, prior)
    const motion =
      !hero && stableCamera && redraw && !this.state.reducedMotion.matches && prior?.flying === flying
        ? motionBlurUniforms(prior.camera, stableCamera, frameTime - prior.time, 1, !flying)
        : undefined
    const arrival = hero ? undefined : solar?.camera.takeArrival()
    if (arrival) {
      this.state.rotation = arrival
      this.state.center = [0, 0, 0]
      camera = this.state.view.camera()
    }
    this.state.view.applyPendingSolarProjection(solar)
    return { camera, solar, frameTime, heroTimeSeconds, sceneFrame, flying, prior, cameraMoved, motion }
  }

  private updateTileFades(solar: SolarScene | undefined, frameTime: number, flying: boolean) {
    const earthFading =
      !flying && this.state.solarFocus === 'earth' && this.state.earthTiles
        ? this.state.earthTiles.updateFades(frameTime)
        : false
    const planetFading = !flying && solar ? solar.updatePlanetTileFades(frameTime) : false
    this.state.tilesFading = earthFading || planetFading
  }

  private frameCameraMoved(
    camera: Camera,
    sceneFrame: SolarFrame | undefined,
    prior: SurfaceCameraHistory | undefined,
  ) {
    if (sceneFrame) return Boolean(prior && cameraChanged(prior.camera, sceneFrame))
    const previous = this.lastStandaloneCamera
    return Boolean(
      previous &&
        (Math.abs(camera.distance - previous.distance) > 1e-7 ||
          this.state.rotation.some((v, i) => Math.abs(v - previous.rotation[i]) > 1e-9) ||
          this.state.center.some((v, i) => Math.abs(v - previous.center[i]) > 1e-9)),
    )
  }

  private planResolution(size: FrameDimensions, view: FrameView, redraw: boolean) {
    const { progressive, baseWidth, baseHeight, width, height, ratio } = size
    const { motion, cameraMoved, flying } = view
    const dragging = this.state.input.isDragging()
    const needsPreview = progressive && redraw && !this.state.post.hasValidDisplay
    const inMotion = Boolean(motion) || cameraMoved || dragging || flying || this.state.tilesFading
    const renderPreview = inMotion || needsPreview
    const activeSettlePass = progressive && redraw && !renderPreview ? Math.max(0, this.state.settlePass) : -1
    const useLowRes = redraw ? progressive && renderPreview : this.state.post.isLowResActive
    const tile = activeSettlePass >= 0 ? settleTile(width, height, activeSettlePass) : undefined
    const renderWidth = useLowRes ? baseWidth : width
    const renderHeight = useLowRes ? baseHeight : height
    const renderRatio = useLowRes ? 1 : ratio
    return { dragging, activeSettlePass, useLowRes, tile, renderWidth, renderHeight, renderRatio }
  }

  private planEarthGeometry(sceneFrame: SolarFrame | undefined, solar: SolarScene | undefined, clientHeight: number) {
    const o = this.state.options
    const earthMorph = ease(o.morph)
    // Smoothly taper 3D mesh relief to zero before the small-planet analytical switch so
    // neither the rendered silhouette nor annotations pop when crossing the size threshold.
    const earthRadiusCss = sceneFrame && solar ? solar.bodyRadiusCss(sceneFrame, 'earth', clientHeight) : 1000
    const reliefT = Math.max(0, Math.min(1, (earthRadiusCss - 38) / 27))
    const activeMeshRelief = this.state.view.meshRelief * (reliefT * reliefT * (3 - 2 * reliefT))
    this.state.displayedMeshRelief = activeMeshRelief
    // Single CPU decision for small-planet mode shared by draw order and pipeline selection.
    const earthSmall = Boolean(
      sceneFrame && solar && earthMorph >= 0.999 && solar.isSmallBody(sceneFrame, 'earth', clientHeight),
    )
    const marsSmall = Boolean(sceneFrame && solar && solar.isSmallBody(sceneFrame, 'mars', clientHeight))
    return { earthMorph, activeMeshRelief, earthSmall, marsSmall }
  }

  private planInteraction(hero: HeroStage | undefined, view: FrameView, resolution: FrameResolution) {
    const { flying } = view
    const { dragging, activeSettlePass } = resolution
    const o = this.state.options
    const cursor =
      !hero &&
      this.state.cursor &&
      document.elementFromPoint(this.state.cursor.x, this.state.cursor.y) === this.state.canvas
        ? this.state.cursor
        : null
    const hover = this.pickFrameHover(cursor, dragging, flying)
    const earthBoundary = !hero && o.dataBoundary && this.state.solarFocus === 'earth'
    const hasSelectedMarker =
      !hero && Boolean(this.state.selected || this.state.sourcePoints.moon || this.state.sourcePoints.mars)
    const skipAnnotations =
      Boolean(hero) || activeSettlePass > 0 || ((flying || dragging) && !hasSelectedMarker && !hover && !o.dataBoundary)
    return { cursor, hover, earthBoundary, hasSelectedMarker, skipAnnotations }
  }

  private pickFrameHover(cursor: SurfaceCursor, dragging: boolean, flying: boolean) {
    if (!cursor || dragging || flying) return null
    return this.state.solarFocus === 'earth'
      ? this.state.picking.pickAt(cursor.x, cursor.y)
      : (this.state.picking.pickSourceAt(cursor.x, cursor.y) ?? null)
  }

  private canReuseHeroBackdrop(
    hero: HeroStage | undefined,
    { solar, sceneFrame }: FrameView,
    { renderWidth, renderHeight }: FrameResolution,
    hdr: boolean,
    tileRevision: number,
  ) {
    if (!hero || !sceneFrame) return false
    const backdrop = this.state.heroBackdrop
    if (this.state.tilesFading || !this.state.post.hasValidHeroBackdrop || !backdrop) return false
    return Boolean(
      backdrop.width === renderWidth &&
        backdrop.height === renderHeight &&
        backdrop.hdr === hdr &&
        backdrop.bodies === hero.bodies &&
        backdrop.earthReady === this.state.earthReady &&
        backdrop.terrainReady === this.state.terrainGpuReady &&
        backdrop.solarTerrainCount === (solar?.terrainReadyCount ?? 0) &&
        backdrop.tileRevision === tileRevision &&
        backdrop.scoreRevision === this.state.scoreRevision &&
        this.heroBackdropAligned(backdrop.frame, sceneFrame),
    )
  }

  private heroBackdropAligned(previous: SolarFrame, current: SolarFrame) {
    return (
      Math.abs(previous.aspect - current.aspect) < 1e-4 &&
      Math.hypot(previous.eye[0] - current.eye[0], previous.eye[1] - current.eye[1], previous.eye[2] - current.eye[2]) <
        2.2 &&
      Math.max(
        Math.abs(previous.back[0] - current.back[0]),
        Math.abs(previous.back[1] - current.back[1]),
        Math.abs(previous.back[2] - current.back[2]),
        Math.abs(previous.right[0] - current.right[0]),
        Math.abs(previous.right[1] - current.right[1]),
        Math.abs(previous.right[2] - current.right[2]),
      ) < 0.00022
    )
  }

  private surfaceUniformBase(
    view: FrameView,
    earth: RenderFrameEarth,
    s: SurfaceScoreStyle,
    hdr: boolean,
    tileFade: number,
  ): SurfaceUniformBase {
    const { camera, sceneFrame, solar } = view
    const { earthMorph, activeMeshRelief } = earth
    const o = this.state.options
    const peakLonShift = this.state.loupe.longitudeShift
    const earthSun = sceneFrame && solar ? solar.sunlight('earth') : this.state.sun.direction
    const earthEye = sceneFrame && solar ? solar.earthEye(sceneFrame) : cameraBasis(camera).eye
    const uniform = this.uniformScratch
    uniform.anchors = s.anchors
    uniform.cutoff = s.cutoff
    uniform.contrast = s.contrast
    uniform.topRange = s.topRange
    uniform.emission = o.emission * s.emissionScale
    uniform.contextFloor = o.contextFloor
    uniform.contextOpacity = o.contextOpacity
    uniform.minimumScore = o.minimumScore
    uniform.highlightOpacity = o.opacity
    uniform.morph = earthMorph
    uniform.relief = o.relief
    uniform.bestScore = s.best
    uniform.landContourInterval = o.contourInterval
    uniform.depthContourInterval = o.depthInterval
    uniform.contourOpacity = o.contourOpacity
    uniform.hdr = hdr
    uniform.autoPalette = s.kind === 'auto'
    uniform.showGrid = o.grid
    uniform.preservePeaks = o.peaks
    uniform.showImagery = o.imagery
    uniform.terrainReady = this.state.terrainGpuReady
    uniform.nativeDepth = Boolean(sceneFrame)
    uniform.earthReady = this.state.earthReady
    uniform.earthTilesReady = this.state.earthTiles?.ready ? tileFade : 0
    uniform.poleHeights = this.state.poleHeights
    uniform.meshRelief = activeMeshRelief
    uniform.lonShift = peakLonShift
    uniform.sunDirection = earthSun
    uniform.eyePos = earthEye
    return uniform
  }

  private recordFrameCamera(frame: RenderFrame) {
    const { redraw } = frame
    const { sceneFrame: stableCamera, frameTime, flying, camera, prior } = frame.view
    if (redraw || !prior) this.state.cameraHistory = stableCamera && { camera: stableCamera, time: frameTime, flying }
    if (redraw && !stableCamera) {
      this.lastStandaloneCamera = {
        distance: camera.distance,
        rotation: [...this.state.rotation] as Rotation,
        center: [...this.state.center] as [number, number, number],
      }
    }
  }

  private scheduleRefinement(frame: RenderFrame, motion: boolean) {
    const { redraw } = frame
    const { progressive } = frame.size
    const { flying } = frame.view
    const { useLowRes, tile, dragging } = frame.resolution
    // Input may stop after this frame. In progressive HiDPI mode, render interactive/preview
    // frames at DPR 1 and refine into native DPR 2 across 4 even-aligned scissor tiles.
    if (progressive) {
      if ((motion || (redraw && useLowRes)) && !flying) {
        if (dragging) {
          if (motion) this.invalidateDisplay()
        } else {
          this.state.settlePass = 0
          this.dirty = true
          this.schedule()
        }
      } else if (tile && tile.index < tile.count - 1) {
        this.state.settlePass = tile.index + 1
        this.dirty = true
        this.schedule()
      } else if (tile && tile.index === tile.count - 1) {
        this.state.settlePass = -1
      }
    } else if (motion && !flying) {
      this.invalidateDisplay()
    }
  }

  private completeFrame(frame: RenderFrame) {
    const canvas = this.state.canvas
    const { peakLoupeAnimating, peakCmChanged } = frame
    if (peakLoupeAnimating && this.state.phase === 'live' && !this.state.heroPaused && !document.hidden) {
      if (peakCmChanged) this.invalidate(false)
      else this.invalidateOverlay()
    }
    canvas.dispatchEvent(new Event('renderstatus'))
    if (this.frameWaiters.size) {
      for (const resolve of this.frameWaiters) resolve()
      this.frameWaiters.clear()
    }
  }
}
