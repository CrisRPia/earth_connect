import { resolveScoreStyle } from './score-style.ts'
import {
  EARTH_AXIS,
  ease,
  EQUAL_EARTH_HALF_HEIGHT,
  EQUAL_EARTH_HALF_WIDTH,
  equalEarthProject,
  FOV,
  orbitRotation,
  surfacePoint,
  type Camera,
  type Rotation,
} from './geometry.ts'
import type { SolarFocus } from '../workspace/solarCamera.ts'
import type { SolarScene } from '../workspace/solarScene.ts'
import type { Options, OrbitView } from './surfaceTypes.ts'
import type { SurfaceState } from './surfaceState.ts'

export function viewRotation(longitude: number, latitude: number) {
  return orbitRotation(orbitRotation([0, 0, 0, 1], -longitude, 0), 0, latitude)
}

export class SurfaceView {
  private globeView: { rotation: Rotation; zoom: number } | null = null
  private pendingSolarProjection?: 'globe' | 'plane'
  private readonly solarViews = new Map<SolarFocus, OrbitView>()

  constructor(private readonly state: SurfaceState) {}

  update(options: Partial<Options>) {
    const keys = (Object.keys(options) as (keyof Options)[]).filter(key => options[key] !== this.state.options[key])
    if (!keys.length) return
    if (keys.includes('morph')) {
      this.state.center = [0, 0, 0]
      this.state.grab = null
    }
    if (keys.includes('morph') || keys.includes('relief')) this.state.cameraHistory = undefined
    Object.assign(this.state.options, options)
    if (options.imagery && !this.state.earthImageRequested) this.state.resources.requestEarthImage()
    if (['colorMode', 'base', 'focus', 'topRange', 'emphasis'].some(key => keys.includes(key as keyof Options)))
      this.state.style = resolveScoreStyle(this.state.distribution, this.state.options, this.state.style)
    const surface = keys.some(key => !['exposure', 'bloom'].includes(key))
    if (surface) {
      this.state.heroBackdrop = null
      this.state.frameLoop.invalidate(keys.some(key => ['morph', 'relief', 'peaks'].includes(key)))
    } else if ((window.devicePixelRatio || 1) > 1.25) this.state.frameLoop.invalidate(false)
    else this.state.frameLoop.invalidateDisplay()
  }

  resetCamera() {
    this.state.cameraHistory = undefined
    this.state.lockedLoupe = null
    this.state.rotation = [0, 0, 0, 1]
    this.state.center = [0, 0, 0]
    this.state.grab = null
    this.state.zoom = 1
    this.state.frameLoop.invalidate()
  }

  focusSolarBody(focus: SolarFocus) {
    if (!this.state.solarSettings || this.state.solarFocus === focus) return
    this.state.lockedLoupe = null
    this.pendingSolarProjection = undefined
    this.restoreGlobeProjection()
    this.state.input.pointerBlur()
    this.solarViews.set(this.state.solarFocus, {
      rotation: this.state.rotation,
      zoom: this.state.zoom,
      center: this.state.center,
    })
    this.state.solarFocus = focus
    const previous = this.solarViews.get(focus)
    const initial = focus === 'mars' ? viewRotation((-75 * Math.PI) / 180, 0.25) : viewRotation(0, 0)
    this.state.rotation = previous?.rotation ?? initial
    this.state.zoom = previous?.zoom ?? 1
    this.state.center = previous?.center ?? [0, 0, 0]
    this.state.earthTiles?.releaseView(this.state)
    this.state.solar?.releasePlanetTileView(this.state)
    this.promoteSmallPipelines()
    this.state.solarCamera?.startFlight(this.state.reducedMotion.matches)
    if (focus === 'moon' || focus === 'mars') this.state.solar?.loadTerrain(focus)
    this.state.frameLoop.invalidate()
  }

  private promoteSmallPipelines() {
    this.state.pipelines?.surfaceSmall?.promote()
    this.state.pipelines?.annotationSmall?.promote()
  }

  private restoreGlobeProjection() {
    if (this.state.options.morph !== 1) {
      if (this.globeView) {
        this.state.rotation = this.globeView.rotation
        this.state.zoom = this.globeView.zoom
      }
      this.update({ morph: 1 })
    }
  }

  setProjection(projection: 'globe' | 'plane') {
    if (this.state.solarCamera?.transitioning) {
      this.pendingSolarProjection = projection
      return
    }
    this.state.lockedLoupe = null
    const targetMorph = Number(projection === 'globe')
    if (this.state.options.morph === targetMorph) return
    if (this.state.options.morph === 1) this.globeView = { rotation: this.state.rotation, zoom: this.state.zoom }
    const target =
      projection === 'globe' && this.globeView ? this.globeView : { rotation: [0, 0, 0, 1] as Rotation, zoom: 1 }
    this.state.rotation = target.rotation
    this.state.zoom = target.zoom
    this.update({ morph: targetMorph })
  }

  get meshRelief() {
    return this.state.options.relief * 0.7
  }

  focusScore(longitude: number, latitude: number, score: number) {
    this.state.cameraHistory = undefined
    this.state.lockedLoupe = null
    if (this.state.options.morph < 1) {
      const [px, py] = equalEarthProject(longitude, latitude)
      this.state.rotation = [0, 0, 0, 1]
      this.state.center = [px, py, 0]
    } else {
      this.state.rotation = viewRotation(longitude, latitude)
      this.state.center = [0, 0, 0]
    }
    this.state.grab = null
    this.state.zoom = 12
    const elevation = this.state.terrain ? this.state.picking.terrainHeight(longitude, latitude) : 0
    this.state.selected = {
      longitude: (longitude * 180) / Math.PI,
      latitude: (latitude * 180) / Math.PI,
      elevation,
      position: surfacePoint(longitude, latitude, ease(this.state.options.morph), elevation, this.meshRelief),
    }
    this.state.onPick(this.state.selected, score)
    this.state.frameLoop.invalidate()
  }

  camera(): Camera {
    const aspect = this.state.canvas.clientWidth / Math.max(1, this.state.canvas.clientHeight)
    if (this.state.solarFocus === 'system') {
      const distance = 1 / (Math.tan(FOV / 2) * Math.min(1, aspect) * this.state.zoom)
      return { yaw: 0, pitch: 0, rotation: this.state.rotation, distance, aspect }
    }
    const morph = ease(this.state.options.morph)
    // Fit both endpoints and intermediate shapes, including portrait viewports.
    const halfWidth = EQUAL_EARTH_HALF_WIDTH * (1 - morph) + morph
    const halfHeight = EQUAL_EARTH_HALF_HEIGHT * (1 - morph) + morph
    const margin = 1.06 * (1 - morph) + morph
    const fit = (Math.max(halfHeight, halfWidth / aspect) * margin) / Math.tan(Math.PI / 8) + 1.4 * morph
    const gap = (fit - morph) / this.state.zoom
    const clearance = this.state.solarFocus === 'earth' ? (9000 / EARTH_AXIS) * this.meshRelief : 0.035
    return {
      yaw: 0,
      pitch: 0,
      rotation: this.state.rotation,
      center: this.state.center,
      distance: morph + clearance + gap,
      aspect,
      near: Math.max(0.000001, Math.min(0.05, gap * 0.08)),
    }
  }

  applyPendingSolarProjection(solar: SolarScene | undefined) {
    if (this.pendingSolarProjection && solar && !solar.camera.transitioning) {
      const projection = this.pendingSolarProjection
      this.pendingSolarProjection = undefined
      queueMicrotask(() => {
        if (!this.state.destroyed && this.state.solarFocus === 'earth') this.setProjection(projection)
      })
    }
  }

  setZoom(value: number) {
    this.state.zoom =
      this.state.solarFocus === 'system' ? Math.max(0.04, Math.min(22, value)) : Math.max(0.4, Math.min(1000, value))
  }
}
