import { createMesh, cameraBasis, EARTH_AXIS, ease, SurfacePicker } from './geometry.ts'
import { elevationAt } from './terrain.ts'
import type { SourceBody } from '../workspace/solarCamera.ts'
import type { SourcePoint } from '../workspace/solarScene.ts'
import type { SurfaceState } from './surfaceState.ts'

export class SurfacePicking {
  private picker: SurfacePicker | null = null
  private warmupPending = false
  private reliefTimer: ReturnType<typeof setTimeout> | null = null

  private readonly state: SurfaceState

  constructor(state: SurfaceState) {
    this.state = state
  }

  terrainHeight = (longitude: number, latitude: number) =>
    Math.abs(latitude) === Math.PI / 2
      ? this.state.poleHeights[latitude > 0 ? 1 : 0]
      : this.state.terrain
        ? elevationAt(this.state.terrain, longitude, latitude)
        : 0

  setSourcePoint(body: SourceBody, point: SourcePoint) {
    this.state.sourcePoints[body] = point
    if ((window.devicePixelRatio || 1) > 1.25 && this.state.post.isLowResActive) this.state.frameLoop.invalidate(false)
    else this.state.frameLoop.invalidateOverlay()
  }

  pointerCoordinates(x: number, y: number): [number, number] {
    const rect = this.state.canvas.getBoundingClientRect()
    return [((x - rect.left) / rect.width) * 2 - 1, 1 - ((y - rect.top) / rect.height) * 2]
  }

  private surfaceRevision() {
    const { terrain, options, displayedMeshRelief } = this.state
    const exaggeration = Math.round(displayedMeshRelief * 2) / 2
    const surface = terrain ? { heightAt: this.terrainHeight, exaggeration, revision: terrain } : undefined
    return [ease(options.morph), surface] as const
  }

  private getPicker(allowStaleRelief = false) {
    const [morph, surface] = this.surfaceRevision()
    if (!this.picker) {
      this.picker = new SurfacePicker(createMesh(), morph, surface)
    } else if (allowStaleRelief && this.picker.matchesBase(morph, surface)) {
      // Avoid 30ms synchronous CPU pick-mesh rebuilds mid-zoom on hover; idle warmup catches up once motion settles.
      if (!this.picker.isSurfaceCurrent(morph, surface)) this.scheduleWarmup()
    } else {
      this.picker.setSurface(morph, surface)
    }
    return this.picker
  }

  scheduleWarmup() {
    if (!this.canWarmPicker()) return
    // When only exaggeration changed (smooth close-up zoom taper), debounce until motion settles
    // instead of firing inside short gaps between wheel frames.
    if (this.picker?.matchesBase(...this.surfaceRevision())) {
      if (this.reliefTimer !== null) clearTimeout(this.reliefTimer)
      this.reliefTimer = setTimeout(() => {
        this.reliefTimer = null
        if (this.canWarmPicker()) this.getPicker()
      }, 350)
      return
    }
    if (this.warmupPending) return
    this.warmupPending = true
    const warm = () => {
      this.warmupPending = false
      if (this.canWarmPicker()) this.getPicker()
    }
    if (typeof requestIdleCallback === 'function') requestIdleCallback(warm)
    else setTimeout(warm, 0)
  }

  private canWarmPicker() {
    const { terrain, solarFocus, heroStage, peakLoupe, destroyed, lost, solar, frameLoop, input } = this.state
    const idleEarth =
      terrain &&
      solarFocus === 'earth' &&
      !heroStage &&
      !peakLoupe &&
      !destroyed &&
      !lost &&
      !solar?.camera.flying &&
      !input.isDragging() &&
      !frameLoop.hasPendingDraw()
    return idleEarth && !this.picker?.isSurfaceCurrent(...this.surfaceRevision())
  }

  pickAt(x: number, y: number, allowStaleRelief = false) {
    const { solar } = this.state
    if (solar?.camera.flying || this.state.solarFocus !== 'earth') return null
    const picker = this.getPicker(allowStaleRelief)
    const [nx, ny] = this.pointerCoordinates(x, y)
    const camera = this.state.view.camera()
    const result = picker.pick(nx, ny, camera)
    const frame = solar?.camera.frame
    if (result && solar && frame) {
      const eye = cameraBasis(camera).eye
      const distance =
        (Math.hypot(result.position[0] - eye[0], result.position[1] - eye[1], result.position[2] - eye[2]) *
          EARTH_AXIS) /
        1000
      if (!solar.visiblePoint(frame, nx, ny, 'earth', distance)) return null
    }
    return result
  }

  pickSourceAt(clientX: number, clientY: number) {
    const body = this.state.solarFocus
    if (body === 'earth' || body === 'system' || this.state.solar?.camera.flying) return
    const frame = this.state.solar?.camera.frame
    if (!frame) return
    const [px, py] = this.state.loupe.loupeWorldPoint(clientX, clientY)
    const [nx, ny] = this.pointerCoordinates(px, py)
    const point = this.state.solar?.pickSource(frame, body, nx, ny, Math.max(1, this.state.canvas.clientHeight))
    if (point) return { body, ...point }
  }
}
