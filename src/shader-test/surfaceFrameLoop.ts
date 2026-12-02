import { type TileRect } from './postprocess.ts'
import { cameraChanged, motionBlurUniforms } from './motion-blur.ts'
import { raceAbort } from './gpu.ts'
import { notifyGpuProfilerIdle } from './gpuPassProfiler.ts'
import { getGpuWorkScheduler } from './gpuWorkScheduler.ts'
import { cameraBasis, EARTH_AXIS, ease, FOV, type Camera, type Rotation } from './geometry.ts'
import { contourDetail } from './contours.ts'
import { scoreMipCount } from './computed-scores.ts'
import type { SolarBodies, SolarFrame } from '../workspace/solarCamera.ts'
import type { SolarScene } from '../workspace/solarScene.ts'
import type { RenderPhase, HeroStage, SurfaceCursor, SurfaceCameraHistory, SurfaceScoreStyle } from './surfaceTypes.ts'
import { SURFACE_UNIFORMS_LAYOUT } from './wgslLayouts.generated.ts'
import type { SurfaceState } from './surfaceState.ts'
import { earthSettleSplit } from './quadtreePatchMesh.ts'

type FrameDimensions = ReturnType<SurfaceFrameLoop['configureFrame']>
export type FrameView = ReturnType<SurfaceFrameLoop['updateFrameView']>
type FrameResolution = ReturnType<SurfaceFrameLoop['planResolution']>
type RenderFrameEarth = ReturnType<SurfaceFrameLoop['planEarthGeometry']>
export type FrameInteraction = ReturnType<SurfaceFrameLoop['planInteraction']>
export type RenderFrame = ReturnType<SurfaceFrameLoop['planFrame']>

function settleTile(width: number, height: number, index: number): TileRect {
  // Split on even coordinates so every 2x2 derivative quad lies strictly inside one tile.
  const midX = earthSettleSplit(width)
  const midY = earthSettleSplit(height)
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
    const wasSettled = this.state.phase === 'settle'
    this.state.phase = phase
    if (phase === 'prepare') this.state.tilesFading = false
    if (phase !== 'prepare' && !this.state.destroyed && !this.state.lost && !(wasSettled && this.state.heroPaused)) {
      this.invalidate(false)
    }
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
          display = this.displayDirty,
          overlay = this.overlayDirty
        this.dirty = false
        this.annotationsDirty = false
        this.displayDirty = false
        this.overlayDirty = false
        this.render(redraw, annotations, display, overlay)
      }
    } catch (error) {
      this.state.tilesFading = false
      this.state.post?.invalidateAnnotations()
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
    } else if (!this.animationFrame && !this.state.destroyed && !this.state.lost) {
      notifyGpuProfilerIdle(this.state.device)
    }
  }

  private render(redraw: boolean, annotations: boolean, display: boolean, overlay: boolean) {
    const { device, pipelines } = this.state
    if (this.state.destroyed || this.state.lost || this.state.phase === 'prepare' || !pipelines) return false
    const frame = this.planFrame(redraw, annotations, display, overlay)
    this.state.draws.prepareEarthDraw(device, frame)
    const encoder = device.createCommandEncoder({ label: 'Surface frame' })
    if (frame.redraw) this.state.draws.encodeScene(encoder, frame, pipelines)
    const rect = this.state.canvas.getBoundingClientRect()
    const locked = frame.view.flying ? null : this.state.lockedLoupe
    const loupeOverlay = this.state.loupe.renderLoupe(encoder, frame, rect, locked)
    const markers = this.state.display.frameMarkers(frame, loupeOverlay)
    const annotationsDrawn = this.state.draws.encodeAnnotations(encoder, frame, pipelines, markers)
    const built = this.state.display.finishFrame(encoder, frame, rect, loupeOverlay, markers)
    const submittedAt = performance.now()
    device.queue.submit([encoder.finish()])
    getGpuWorkScheduler(device).notifyFrameSubmitted(submittedAt, built.motion || frame.resolution.dragging)
    this.state.display.updateFrameTiles(frame, rect, locked, loupeOverlay)
    this.recordFrameCamera(frame)
    this.scheduleRefinement(frame, built.motion)
    this.state.display.writeDrawTelemetry(frame, built, annotationsDrawn)
    this.state.display.writeDisplayTelemetry(frame, built, loupeOverlay)
    const { sceneFrame, solar } = frame.view
    if (sceneFrame && solar) this.state.display.publishSolarFrame(solar, sceneFrame, frame.hero, frame.redraw)
    this.completeFrame(frame)
    return true
  }

  private planFrame(redraw: boolean, annotations: boolean, display: boolean, overlay: boolean) {
    const hero = this.state.heroStage
    const size = this.configureFrame(hero)
    if (size.resized) redraw = annotations = display = true
    const hdr = this.state.options.hdr
    const camera = this.state.view.camera()
    const view = this.updateFrameView(camera, hero, redraw)
    const clientHeight = Math.max(1, this.state.canvas.clientHeight)
    const { sceneFrame, solar } = view
    const renderEarth = sceneFrame && solar ? solar.drawEarth(sceneFrame, clientHeight) : true
    const earth = this.planEarthGeometry(view, clientHeight)
    const interaction = this.planInteraction(hero, view)
    const resolution = this.planAnnotationResolution(size, view, interaction, redraw, annotations, display || overlay)
    const { earthMorph } = earth
    const metresPerPixel = (2 * Math.tan(FOV / 2) * (view.camera.distance - earthMorph) * EARTH_AXIS) / clientHeight
    const detail = contourDetail(metresPerPixel)
    const tileRevision = (this.state.earthTiles?.revision ?? 0) + (solar?.tileRevision ?? 0)
    const heroBackdropEligible = this.canEncodeHeroBackdrop(hero, view, resolution)
    const canUseHeroBackdrop =
      redraw && heroBackdropEligible && this.canReuseHeroBackdrop(hero, view, resolution, hdr, tileRevision)
    const { peakLoupeAnimating, peakCmChanged } = this.state.loupe.updatePeakLoupe(view.frameTime)
    if (peakCmChanged) {
      redraw = display = true
      this.state.post.invalidateAnnotations()
    }
    const tileFade = view.flying && solar ? solar.camera.flightTileFade(view.frameTime) : 1
    this.writeEarthUniforms(view, earth, this.state.style, hdr, tileFade)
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
      drawSystemOrbits: Boolean(sceneFrame && this.state.solarFocus === 'system'),
      redraw,
      display,
    }
  }

  private planAnnotationResolution(
    size: FrameDimensions,
    view: FrameView,
    interaction: FrameInteraction,
    redraw: boolean,
    annotations: boolean,
    overlayChanged: boolean,
  ) {
    if (redraw && (annotations || view.cameraMoved || view.flying || view.motion)) {
      this.state.post.invalidateAnnotations()
    }
    const resolution = this.planResolution(size, view, redraw)
    return this.needsMarkerPreview(resolution, interaction, annotations, overlayChanged)
      ? this.planResolution(size, view, redraw, true)
      : resolution
  }

  private needsMarkerPreview(
    { tile }: FrameResolution,
    { hasSelectedMarker, hover }: FrameInteraction,
    annotations: boolean,
    overlayChanged: boolean,
  ) {
    // Pending tiles show the previous low-resolution bank. Refresh that bank once
    // if a newly visible marker needs geography before the native image is ready.
    const { post } = this.state
    return Boolean(
      tile &&
        tile.index < tile.count - 1 &&
        post.isLowResActive &&
        (hasSelectedMarker || hover) &&
        (annotations || (overlayChanged && !post.hasAnnotations(true))),
    )
  }

  private canEncodeHeroBackdrop(hero: HeroStage | undefined, view: FrameView, resolution: FrameResolution) {
    if (!hero || !view.solar || !view.sceneFrame || view.motion || resolution.tile || resolution.useLowRes) return false
    // Skip caching the planet backdrop while the camera is actively moving (scrolling) so the
    // hero renders planets + overlays in a single discard-MSAA pass instead of two MSAA passes.
    if (view.prior && !this.heroBackdropAligned(view.prior.camera, view.sceneFrame)) return false
    return true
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

  private planResolution(size: FrameDimensions, view: FrameView, redraw: boolean, markerPreview = false) {
    const { progressive, baseWidth, baseHeight, width, height, ratio } = size
    const { motion, cameraMoved, flying } = view
    const dragging = this.state.input.isDragging()
    const progressiveRedraw = progressive && redraw
    const needsPreview = progressiveRedraw && !this.state.post.hasValidDisplay
    const inMotion = Boolean(motion) || cameraMoved || dragging || flying || this.state.tilesFading
    const renderPreview = inMotion || needsPreview || markerPreview
    const activeSettlePass = progressiveRedraw && !renderPreview ? Math.max(0, this.state.settlePass) : -1
    const useLowRes = redraw ? progressive && renderPreview : this.state.post.isLowResActive
    const tile = activeSettlePass >= 0 ? settleTile(width, height, activeSettlePass) : undefined
    const renderWidth = useLowRes ? baseWidth : width
    const renderHeight = useLowRes ? baseHeight : height
    const renderRatio = useLowRes ? 1 : ratio
    return { dragging, useLowRes, tile, renderWidth, renderHeight, renderRatio }
  }

  private planEarthGeometry({ sceneFrame, solar, camera }: FrameView, clientHeight: number) {
    const earthEye = sceneFrame && solar ? solar.earthEye(sceneFrame) : cameraBasis(camera).eye
    const o = this.state.options
    const earthMorph = ease(o.morph)
    // Smoothly taper 3D mesh relief to zero before the small-planet analytical switch so
    // neither the rendered silhouette nor annotations pop when crossing the size threshold.
    const earthRadiusCss = sceneFrame && solar ? solar.bodyRadiusCss(sceneFrame, 'earth', clientHeight) : 1000
    const farT = Math.max(0, Math.min(1, (earthRadiusCss - 38) / 27))
    const farEase = farT * farT * (3 - 2 * farT)
    // Taper vertical exaggeration smoothly down toward near-physical scale (~1.5x) at close zoom
    // so steep mountain fronts don't stretch coarse DEM vertices into tall polygonal walls while
    // the 60 m ECV3 tangent-space normals preserve crisp close-up relief shading.
    const eyeAlt =
      earthMorph > 0.5
        ? Math.max(0, Math.hypot(earthEye[0], earthEye[1], earthEye[2]) - 1)
        : Math.max(0, Math.abs(earthEye[2]))
    const closeT = Math.max(0, Math.min(1, (eyeAlt - 0.04) / 0.28))
    const closeEase = closeT * closeT * (3 - 2 * closeT)
    const baseRelief = this.state.view.meshRelief
    const closeFloor = Math.min(baseRelief, 1.5)
    const activeMeshRelief = (closeFloor + (baseRelief - closeFloor) * closeEase) * farEase
    this.state.displayedMeshRelief = activeMeshRelief
    // Single CPU decision for small-planet mode shared by draw order and pipeline selection.
    const earthSmall = Boolean(
      sceneFrame && solar && earthMorph >= 0.999 && solar.isSmallBody(sceneFrame, 'earth', clientHeight),
    )
    const marsSmall = Boolean(sceneFrame && solar && solar.isSmallBody(sceneFrame, 'mars', clientHeight))
    return { earthEye, earthMorph, activeMeshRelief, earthSmall, marsSmall }
  }

  private planInteraction(hero: HeroStage | undefined, view: FrameView) {
    const { flying } = view
    const dragging = this.state.input.isDragging()
    const cursor =
      !hero &&
      this.state.cursor &&
      document.elementFromPoint(this.state.cursor.x, this.state.cursor.y) === this.state.canvas
        ? this.state.cursor
        : null
    const hover = this.pickFrameHover(cursor, dragging, flying)
    const hasSelectedMarker =
      !hero && Boolean(this.state.selected || this.state.sourcePoints.moon || this.state.sourcePoints.mars)
    return { cursor, hover, hasSelectedMarker }
  }

  private pickFrameHover(cursor: SurfaceCursor, dragging: boolean, flying: boolean) {
    if (!cursor || dragging || flying) return null
    return this.state.solarFocus === 'earth'
      ? this.state.picking.pickAt(cursor.x, cursor.y, true)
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

  private writeEarthUniforms(
    view: FrameView,
    earth: RenderFrameEarth,
    s: SurfaceScoreStyle,
    hdr: boolean,
    tileFade: number,
  ) {
    const { sceneFrame, solar } = view
    const { earthEye, earthMorph, activeMeshRelief } = earth
    const { options: o, uniformValues: out, poleHeights } = this.state
    const { offsets } = SURFACE_UNIFORMS_LAYOUT
    out.set(s.anchors, offsets.anchors)
    out[offsets.cutoff] = s.cutoff
    out[offsets.contrast] = s.contrast
    out[offsets.topRange] = s.topRange
    out[offsets.emission] = o.emission * s.emissionScale
    out[offsets.contextFloor] = o.contextFloor
    out[offsets.contextOpacity] = o.contextOpacity
    out[offsets.minimumScore] = o.minimumScore
    out[offsets.highlightOpacity] = o.opacity
    out[offsets.morph] = earthMorph
    out[offsets.relief] = o.relief
    out[offsets.bestScore] = s.best
    out[offsets.scoreMipCount] = scoreMipCount
    out[offsets.landContourInterval] = o.contourInterval
    out[offsets.depthContourInterval] = o.depthInterval
    out[offsets.contourOpacity] = o.contourOpacity
    out[offsets.hdr] = Number(hdr)
    out[offsets.autoPalette] = Number(s.kind === 'auto')
    out[offsets.showGrid] = Number(o.grid)
    out[offsets.preservePeaks] = Number(o.peaks)
    out[offsets.showImagery] = Number(o.imagery)
    out[offsets.terrainReady] = Number(this.state.terrainGpuReady)
    out[offsets.nativeDepth] = Number(Boolean(sceneFrame))
    out[offsets.earthReady] = Number(this.state.earthReady)
    out[offsets.earthTilesReady] = this.state.earthTiles?.ready ? tileFade : 0
    out[offsets.southPoleHeight] = poleHeights[0]
    out[offsets.northPoleHeight] = poleHeights[1]
    out[offsets.meshRelief] = activeMeshRelief
    out[offsets.lonShift] = this.state.loupe.longitudeShift
    out.set(sceneFrame && solar ? solar.sunlight('earth') : this.state.sun.direction, offsets.sunDirection)
    out.set(earthEye, offsets.eyePos)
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
    this.completeSolarFrame(frame)
    this.state.picking.scheduleWarmup()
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

  private completeSolarFrame({ view: { solar }, renderEarth, redraw, hero }: RenderFrame) {
    if (!redraw || !solar) return
    const { solarFocus, options, earthReady, terrain, computed } = this.state
    const needsSolarTerrain = Boolean(hero) || solarFocus === 'moon' || solarFocus === 'mars'
    const settled =
      renderEarth &&
      (!options.imagery || earthReady) &&
      terrain &&
      solar.skySettled &&
      (!needsSolarTerrain || solar.terrainReady) &&
      (!hero || Boolean(computed))
    this.state.display.writeFrameSource(Boolean(settled))
    // Defer planetary uploads until Earth's first settled frame has been submitted.
    if (settled && !solar.terrainReady) solar.loadTerrain()
  }
}
