import { cameraBasis, EARTH_AXIS, ease, SurfacePicker } from './geometry.ts'
import { elevationAt } from './terrain.ts'
import type { SourceBody } from '../workspace/solarCamera.ts'
import type { SourcePoint } from '../workspace/solarScene.ts'
import { getSharedMesh } from './surfacePipelines.ts'
import type { SurfaceState } from './surfaceState.ts'

export class SurfacePicking {
  private picker: SurfacePicker | null = null

  constructor(private readonly state: SurfaceState) {}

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

  private getPicker() {
    const picker = (this.picker ??= new SurfacePicker(getSharedMesh()))
    picker.setSurface(
      ease(this.state.options.morph),
      this.state.terrain ? { heightAt: this.terrainHeight, exaggeration: this.state.displayedMeshRelief } : undefined,
    )
    return picker
  }

  pickAt(x: number, y: number) {
    const { solar } = this.state
    if (solar?.camera.flying || this.state.solarFocus !== 'earth') return null
    const picker = this.getPicker()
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
