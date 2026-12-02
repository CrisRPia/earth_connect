import type {
  LoupeOverlay,
  MarkerUniform,
  PostMarkers,
  PostMotionAtmospheres,
  PostProcess,
  PostSceneEffect,
  PrepareOrbits,
} from './postprocess.ts'
import { EARTH_AXIS, ease } from './geometry.ts'
import type { SolarFrame } from '../workspace/solarCamera.ts'
import type { SolarPostMotionAtmoArgs, SolarScene } from '../workspace/solarScene.ts'
import type { HeroStage, SurfaceCursor, LockedLoupe } from './surfaceTypes.ts'
import type { SurfaceState } from './surfaceState.ts'
import type { FrameInteraction, RenderFrame } from './surfaceFrameLoop.ts'

export type FrameBuilds = ReturnType<PostProcess['finish']>

const hoverBodyIndex = { earth: 0, moon: 1, mars: 2, system: -1 } as const

export function needsAnnotationPass({ hover, selEarth, selMoon, selMars }: PostMarkers, valid: boolean) {
  return (
    !valid && (hover.opacity > 0.5 || selEarth.opacity > 0.005 || selMoon.opacity > 0.005 || selMars.opacity > 0.005)
  )
}

function withoutAnnotations(markers: PostMarkers): PostMarkers {
  if (!needsAnnotationPass(markers, false)) return markers
  return {
    ...markers,
    hover: { ...markers.hover, opacity: 0 },
    selEarth: { ...markers.selEarth, opacity: 0 },
    selMoon: { ...markers.selMoon, opacity: 0 },
    selMars: { ...markers.selMars, opacity: 0 },
  }
}

export class SurfaceDisplay {
  private atmosphereArgs?: SolarPostMotionAtmoArgs
  private presenting?: RenderFrame

  private readonly state: SurfaceState

  constructor(state: SurfaceState) {
    this.state = state
  }

  private readonly prepareOrbits: PrepareOrbits = (encoder, depthView, width, height) => {
    const frame = this.presenting
    if (!frame) return null
    const { solar, sceneFrame } = frame.view
    return solar && sceneFrame
      ? solar.prepareOrbits(encoder, depthView, width, height, sceneFrame, frame.resolution.renderRatio)
      : null
  }

  private readonly postMotionAtmospheres: PostMotionAtmospheres = (encoder, targetView, depthView) => {
    const frame = this.presenting
    if (!frame) return
    const { solar, sceneFrame } = frame.view
    if (!solar || !sceneFrame) return
    const args = (this.atmosphereArgs ??= {
      targetView,
      depthView,
      frame: sceneFrame,
      renderEarth: false,
      earthMorph: 0,
      clientHeight: 0,
      earthSmall: false,
      marsSmall: false,
    })
    args.targetView = targetView
    args.depthView = depthView
    args.frame = sceneFrame
    args.renderEarth = frame.renderEarth
    args.earthMorph = frame.earth.earthMorph
    args.clientHeight = frame.clientHeight
    args.earthSmall = frame.earth.earthSmall
    args.marsSmall = frame.earth.marsSmall
    solar.drawPostMotionAtmospheres(encoder, args)
  }

  private readonly postScene: PostSceneEffect = (encoder, sceneView, width, height) => {
    const frame = this.presenting
    if (frame) return frame.hero?.postScene?.(encoder, sceneView, width, height, frame.view.heroTimeSeconds)
  }

  releaseResources() {
    this.atmosphereArgs = undefined
    this.state.draws.releaseResources()
  }

  finishFrame(
    encoder: GPUCommandEncoder,
    frame: RenderFrame,
    rect: DOMRect,
    loupeOverlay: LoupeOverlay | null,
    markers: PostMarkers,
  ) {
    const { hero, hdr, redraw, display, drawSystemOrbits } = frame
    const { sceneFrame, motion } = frame.view
    const { ratio } = frame.size
    const { useLowRes, tile } = frame.resolution
    const { options, solarFocus, context, post } = this.state
    const validGeography = post.hasAnnotations(post.annotationBankIsLowRes(useLowRes, tile))
    const hover = validGeography && markers.hover.opacity > 0.5
    const cursorScreen = this.cursorScreen(frame, rect, loupeOverlay)
    const hoverBody = hoverBodyIndex[solarFocus]
    this.presenting = frame
    try {
      return post.finish(
        encoder,
        context.getCurrentTexture().createView(),
        {
          hdr,
          exposure: options.exposure,
          glow: options.bloom,
          ratio,
          cursor: hover ? null : cursorScreen,
          hoverScreen: hover ? cursorScreen : null,
          hoverBody,
          markers: validGeography ? markers : withoutAnnotations(markers),
          loupe: loupeOverlay,
          motion,
          lowRes: useLowRes,
          tile,
          prepareOrbits: drawSystemOrbits ? this.prepareOrbits : undefined,
          postMotionAtmospheres: sceneFrame ? this.postMotionAtmospheres : undefined,
          postScene: sceneFrame && hero?.postScene ? this.postScene : undefined,
          directCompose: Boolean(hero && !loupeOverlay && !cursorScreen && !hover),
        },
        redraw,
        display,
      )
    } finally {
      this.presenting = undefined
    }
  }

  private cursorScreen(frame: RenderFrame, rect: DOMRect, loupeOverlay: LoupeOverlay | null): [number, number] | null {
    const { cursor } = frame.interaction
    if (!cursor || loupeOverlay || this.state.peakLoupe) return null
    return [
      ((cursor.x - rect.left) * frame.size.width) / Math.max(1, rect.width),
      ((cursor.y - rect.top) * frame.size.height) / Math.max(1, rect.height),
    ]
  }

  frameMarkers(frame: RenderFrame, loupeOverlay: LoupeOverlay | null): PostMarkers {
    const { clientHeight, metresPerPixel } = frame
    const { sceneFrame, solar } = frame.view
    const { hover } = frame.interaction
    const { earthMorph } = frame.earth
    const o = this.state.options
    const hoverBody = hoverBodyIndex[this.state.solarFocus]
    const earthMetrics =
      sceneFrame && solar && o.morph === 1
        ? solar.bodyMarkerMetrics(sceneFrame, 'earth', clientHeight)
        : { scale: metresPerPixel / EARTH_AXIS, alpha: 1 }
    const moonMetrics =
      sceneFrame && solar ? solar.bodyMarkerMetrics(sceneFrame, 'moon', clientHeight) : { scale: 1, alpha: 0 }
    const marsMetrics =
      sceneFrame && solar ? solar.bodyMarkerMetrics(sceneFrame, 'mars', clientHeight) : { scale: 1, alpha: 0 }
    const hoverScale =
      hoverBody === 0
        ? earthMetrics.scale
        : hoverBody === 1
          ? moonMetrics.scale
          : hoverBody === 2
            ? marsMetrics.scale
            : metresPerPixel / EARTH_AXIS
    const moonPoint = this.state.sourcePoints.moon
    const marsPoint = this.state.sourcePoints.mars
    return {
      hover: this.frameMarker(hover, hoverScale, Number(Boolean(hover && !loupeOverlay))),
      earthMorph,
      selEarth: this.frameMarker(this.state.selected, earthMetrics.scale, this.state.selected ? earthMetrics.alpha : 0),
      selMoon: this.frameMarker(moonPoint, moonMetrics.scale, moonPoint ? moonMetrics.alpha : 0),
      selMars: this.frameMarker(marsPoint, marsMetrics.scale, marsPoint ? marsMetrics.alpha : 0),
    }
  }

  private frameMarker(
    point: { longitude: number; latitude: number } | null | undefined,
    unitsPerPixel: number,
    opacity: number,
  ): MarkerUniform {
    return {
      u: (point?.longitude ?? 0) / 360 + 0.5,
      v: (point?.latitude ?? 0) / 180 + 0.5,
      opacity,
      unitsPerPixel,
    }
  }

  updateFrameTiles(frame: RenderFrame, rect: DOMRect, locked: LockedLoupe, loupeOverlay: LoupeOverlay | null) {
    const { hero, redraw, clientHeight } = frame
    const { solar, sceneFrame, flying } = frame.view
    const { ratio } = frame.size
    if (hero) {
      if (sceneFrame && solar?.terrainReady && redraw) {
        solar.updatePlanetTiles(sceneFrame, 'mars', clientHeight, ratio, null, this.state)
      }
      return
    }
    if (flying || (!redraw && !loupeOverlay)) return
    this.syncBodyTiles(frame, rect, locked, loupeOverlay)
  }

  private syncBodyTiles(frame: RenderFrame, rect: DOMRect, locked: LockedLoupe, loupeOverlay: LoupeOverlay | null) {
    const { renderEarth, clientHeight, metresPerPixel } = frame
    const { camera, solar, sceneFrame } = frame.view
    const { ratio } = frame.size
    const { hover } = frame.interaction
    const focus = this.state.solarFocus
    const viewId = this.state
    if (renderEarth && focus === 'earth' && this.state.earthTiles?.attached) {
      const loupePoint = this.loupeTilePoint(loupeOverlay, rect, locked, hover, true)
      this.state.earthTiles.updateView(
        camera,
        ease(this.state.options.morph),
        metresPerPixel / ratio,
        loupePoint,
        viewId,
      )
      solar?.releasePlanetTileView(viewId)
      return
    }
    this.state.earthTiles?.releaseView(viewId)
    if (sceneFrame && solar && (focus === 'moon' || focus === 'mars')) {
      const loupePoint = this.loupeTilePoint(loupeOverlay, rect, locked, hover, false)
      solar.updatePlanetTiles(sceneFrame, focus, clientHeight, ratio, loupePoint, viewId)
      return
    }
    solar?.releasePlanetTileView(viewId)
  }

  private loupeTilePoint(
    loupeOverlay: LoupeOverlay | null,
    rect: DOMRect,
    locked: LockedLoupe,
    hover: FrameInteraction['hover'],
    earth: boolean,
  ) {
    if (!loupeOverlay) return null
    const pick = locked
      ? earth
        ? this.state.picking.pickAt(rect.left + locked.rx, rect.top + locked.ry)
        : this.state.picking.pickSourceAt(rect.left + locked.rx, rect.top + locked.ry)
      : hover
    return pick
      ? { lon: (pick.longitude * Math.PI) / 180, lat: (pick.latitude * Math.PI) / 180, zoom: loupeOverlay.zoom }
      : null
  }

  writeDrawTelemetry(frame: RenderFrame, built: FrameBuilds, annotationsDrawn: boolean) {
    const { telemetry } = this.state
    const { detail, redraw } = frame
    const { width, height } = frame.size
    const { sceneFrame, flying } = frame.view
    telemetry.set('contourDetail', `${detail[0].toFixed(3)},${detail[1].toFixed(3)}`)
    telemetry.set('samples', '4')
    if (sceneFrame) this.writeMotionTelemetry(built.motion, flying)
    telemetry.set('renderSize', `${width} × ${height}`)
    if (annotationsDrawn) telemetry.increment('annotationDraws')
    if (redraw) telemetry.increment('sceneDraws')
  }

  private writeMotionTelemetry(motion: boolean, flying: boolean) {
    const { telemetry } = this.state
    telemetry.setBoolean('cameraBlur', motion)
    telemetry.setBoolean('flightBlur', motion && flying)
    if (motion) {
      telemetry.increment('cameraBlurBuilds')
      if (flying) telemetry.increment('flightBlurBuilds')
    }
  }

  writeFrameSource(settled: boolean) {
    const { telemetry } = this.state
    telemetry.set('frameSource', settled ? telemetry.get('source') || 'surface' : '')
  }

  writeDisplayTelemetry(frame: RenderFrame, built: FrameBuilds, loupeOverlay: LoupeOverlay | null) {
    const { telemetry } = this.state
    const { solar } = frame.view
    const { cursor, hover } = frame.interaction
    if (built.bloom) telemetry.increment('bloomBuilds')
    if (built.composition) telemetry.increment('displayBuilds')
    telemetry.setBoolean('idle', !this.state.frameLoop.hasPendingDraw() && this.state.settlePass < 0)
    this.writeCursorTelemetry(loupeOverlay, cursor, hover)
    telemetry.set(
      'earthTiles',
      this.state.earthTiles?.ready
        ? `${this.state.earthTiles.residentCount}/${this.state.earthTiles.indexedCount}`
        : '',
    )
    telemetry.set('planetTiles', solar ? solar.planetTileStatus() : '')
    telemetry.setBoolean('ready', Boolean(this.state.distribution))
    telemetry.increment('draws')
  }

  private writeCursorTelemetry(
    loupeOverlay: LoupeOverlay | null,
    cursor: SurfaceCursor,
    hover: FrameInteraction['hover'],
  ) {
    const { telemetry } = this.state
    telemetry.set(
      'cursor',
      this.state.peakLoupe
        ? 'hidden'
        : loupeOverlay
          ? loupeOverlay.locked
            ? 'loupe-locked'
            : 'loupe'
          : cursor
            ? hover
              ? 'surface'
              : 'space'
            : 'hidden',
    )
    telemetry.set('loupeZoom', loupeOverlay ? loupeOverlay.zoom.toFixed(2) : '')
  }

  publishSolarFrame(solar: SolarScene, sceneFrame: SolarFrame, hero: HeroStage | undefined, redraw: boolean) {
    const { telemetry } = this.state
    telemetry.set('solarFocus', this.state.solarFocus)
    telemetry.setBoolean('cameraFlight', solar.camera.flying)
    telemetry.set('cameraKm', sceneFrame.eye.map(value => value.toFixed(3)).join(','))
    telemetry.setBoolean('solarTerrain', solar.terrainReady)
    const { canvas } = this.state
    const showLabels = this.state.solarFocus === 'system' && !solar.camera.flying
    if ((showLabels && redraw) || (!showLabels && this.state.hasSolarLabels)) {
      canvas.dispatchEvent(new CustomEvent('solarlabels', { detail: showLabels ? solar.labels(sceneFrame) : [] }))
      this.state.hasSolarLabels = showLabels
    }
    if (
      solar.camera.flying ||
      (hero?.animate &&
        this.state.phase === 'live' &&
        !this.state.heroPaused &&
        !this.state.reducedMotion.matches &&
        !document.hidden)
    )
      this.state.frameLoop.invalidate(false)
  }
}
