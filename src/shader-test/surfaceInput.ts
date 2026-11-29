import {
  cameraBasis,
  dragGlobeRotation,
  EQUAL_EARTH_HALF_HEIGHT,
  EQUAL_EARTH_HALF_WIDTH,
  FOV,
  grabCenter,
  orbitRotation,
  type Vec3,
} from './geometry.ts'
import { elevationAt } from './terrain.ts'
import type { SurfaceState } from './surfaceState.ts'

export class SurfaceInput {
  private pendingMove: { id: number; x: number; y: number } | null = null

  constructor(private readonly state: SurfaceState) {}

  connect() {
    const { canvas } = this.state
    canvas.addEventListener('pointerdown', this.pointerDown)
    canvas.addEventListener('pointermove', this.pointerMove)
    canvas.addEventListener('pointerleave', this.pointerLeave)
    canvas.addEventListener('pointerup', this.pointerUp)
    canvas.addEventListener('pointercancel', this.pointerCancel)
    canvas.addEventListener('wheel', this.wheel, { passive: false })
    canvas.addEventListener('keydown', this.keyDown)
    window.addEventListener('keydown', this.shiftKey)
    window.addEventListener('keyup', this.shiftKey)
    window.addEventListener('blur', this.pointerBlur)
  }

  disconnect() {
    const { canvas } = this.state
    canvas.removeEventListener('pointerdown', this.pointerDown)
    canvas.removeEventListener('pointermove', this.pointerMove)
    canvas.removeEventListener('pointerleave', this.pointerLeave)
    canvas.removeEventListener('pointerup', this.pointerUp)
    canvas.removeEventListener('pointercancel', this.pointerCancel)
    canvas.removeEventListener('wheel', this.wheel)
    canvas.removeEventListener('keydown', this.keyDown)
    window.removeEventListener('keydown', this.shiftKey)
    window.removeEventListener('keyup', this.shiftKey)
    window.removeEventListener('blur', this.pointerBlur)
  }

  isDragging() {
    return this.state.pointers.size > 0 && Boolean(this.state.gesture?.moved)
  }

  private readonly shiftKey = (event: KeyboardEvent) => {
    if (event.key === 'Escape' && this.state.lockedLoupe) {
      this.state.lockedLoupe = null
      this.state.frameLoop.invalidateOverlay()
      return
    }
    const next = event.shiftKey
    if (next === this.state.shiftDown) return
    this.state.shiftDown = next
    if (this.state.cursor) this.state.frameLoop.invalidateOverlay()
  }

  private trackCursor(event: PointerEvent) {
    this.state.shiftDown = event.shiftKey
    if (event.pointerType === 'touch') this.state.cursor = null
    else if (this.state.cursor) {
      this.state.cursor.x = event.clientX
      this.state.cursor.y = event.clientY
    } else this.state.cursor = { x: event.clientX, y: event.clientY }
    if (
      this.state.lockedLoupe &&
      this.state.pointers.size === 0 &&
      !this.state.loupe.isInsideLockedLoupe(event.clientX, event.clientY, 10)
    ) {
      this.state.lockedLoupe = null
    }
    this.state.frameLoop.invalidateOverlay()
  }

  private readonly pointerLeave = () => {
    this.state.cursor = null
    this.state.frameLoop.invalidateOverlay()
  }

  readonly pointerBlur = () => {
    this.state.cameraHistory = undefined
    this.state.shiftDown = false
    this.state.lockedLoupe = null
    this.state.cursor = null
    this.pendingMove = null
    this.state.grab = null
    this.state.gesture = null
    for (const id of this.state.pointers.keys())
      if (this.state.canvas.hasPointerCapture(id)) this.state.canvas.releasePointerCapture(id)
    this.state.pointers.clear()
    this.state.frameLoop.invalidateOverlay()
  }

  private clampPlaneCenter(center: Vec3): Vec3 {
    return [
      Math.max(-EQUAL_EARTH_HALF_WIDTH, Math.min(EQUAL_EARTH_HALF_WIDTH, center[0])),
      Math.max(-EQUAL_EARTH_HALF_HEIGHT, Math.min(EQUAL_EARTH_HALF_HEIGHT, center[1])),
      0,
    ]
  }

  private regrab() {
    const pointer = this.state.pointers.size === 1 ? [...this.state.pointers.values()][0] : null
    const camera = this.state.view.camera()
    let position: Vec3 | null = null
    if (pointer && this.state.options.morph < 1) {
      position = this.state.picking.pickAt(pointer.x, pointer.y)?.position ?? null
      if (!position) {
        const [nx, ny] = this.state.picking.pointerCoordinates(pointer.x, pointer.y)
        const { right, up, back, eye } = cameraBasis(camera)
        const t = Math.tan(FOV / 2)
        const dir = back.map((value, i) => -value + right[i] * nx * t * camera.aspect + up[i] * ny * t) as Vec3
        if (Math.abs(dir[2]) > 1e-6) {
          const hitT = -eye[2] / dir[2]
          if (hitT > 0) position = [eye[0] + dir[0] * hitT, eye[1] + dir[1] * hitT, 0]
        }
      }
    }
    this.state.grab = pointer ? { ...pointer, camera, position } : null
  }

  private readonly pointerDown = (event: PointerEvent) => {
    if (this.state.solar?.camera.flying) return
    if (event.button === 2 && (this.state.solarFocus === 'moon' || this.state.solarFocus === 'mars')) return
    this.trackCursor(event)
    this.applyPendingMove()
    this.state.canvas.focus()
    this.state.canvas.setPointerCapture(event.pointerId)
    this.state.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
    this.regrab()
    if (this.state.pointers.size === 1)
      this.state.gesture = { startX: event.clientX, startY: event.clientY, moved: false }
    else if (this.state.gesture) this.state.gesture.moved = true
    this.state.frameLoop.invalidateOverlay()
  }

  private readonly pointerMove = (event: PointerEvent) => {
    this.trackCursor(event)
    const previous = this.state.pointers.get(event.pointerId)
    if (!previous) return
    if (
      this.state.gesture &&
      Math.hypot(event.clientX - this.state.gesture.startX, event.clientY - this.state.gesture.startY) > 4
    ) {
      this.state.gesture.moved = true
      if (this.state.lockedLoupe) this.state.lockedLoupe = null
    }
    if (this.state.pointers.size > 1) {
      if (this.state.lockedLoupe) this.state.lockedLoupe = null
      const other = [...this.state.pointers.entries()].find(([id]) => id !== event.pointerId)?.[1]
      if (!other) return
      const old = Math.hypot(previous.x - other.x, previous.y - other.y)
      const next = Math.hypot(event.clientX - other.x, event.clientY - other.y)
      if (old > 0) this.state.view.setZoom((this.state.zoom * next) / old)
      this.state.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
    } else if ((!this.state.lockedLoupe && !this.state.shiftDown) || this.state.gesture?.moved) {
      // Mouse reports can greatly outnumber display frames. Keep the newest
      // position; solve the exact anchor once, immediately before drawing it.
      if (!this.pendingMove) this.pendingMove = { id: event.pointerId, x: event.clientX, y: event.clientY }
      else {
        this.pendingMove.x = event.clientX
        this.pendingMove.y = event.clientY
      }
    }
    this.state.frameLoop.invalidate()
  }

  applyPendingMove() {
    const pending = this.pendingMove
    if (!pending) return
    this.pendingMove = null
    const previous = this.state.pointers.get(pending.id)
    if (!previous) return
    // Solve against mouse-down, not the previous frame. Returning to a cursor
    // position restores the same orientation regardless of the intervening path.
    const camera = this.state.grab?.camera ?? this.state.view.camera()
    if (this.state.options.morph < 1) {
      if (this.state.grab?.position) {
        const [nx, ny] = this.state.picking.pointerCoordinates(pending.x, pending.y)
        this.state.center = this.clampPlaneCenter(grabCenter(camera, this.state.grab.position, nx, ny))
      }
    } else {
      this.state.rotation = dragGlobeRotation(
        camera,
        this.state.rotation,
        pending.x - (this.state.grab?.x ?? previous.x),
        pending.y - (this.state.grab?.y ?? previous.y),
        this.state.canvas.clientHeight,
        this.state.options.morph,
      )
    }
    this.state.pointers.set(pending.id, { x: pending.x, y: pending.y })
  }

  private readonly pointerUp = (event: PointerEvent) => {
    this.trackCursor(event)
    this.applyPendingMove()
    if (!this.state.pointers.has(event.pointerId)) return
    if (this.state.pointers.size === 1 && this.state.gesture && !this.state.gesture.moved) {
      if (this.state.loupe.tryLockLoupe(event)) {
        this.releasePointer(event.pointerId)
        return
      }
      const [px, py] = this.state.loupe.loupeWorldPoint(event.clientX, event.clientY)
      if (this.state.solarFocus === 'earth') {
        this.state.selected = this.state.picking.pickAt(px, py)
        if (this.state.selected && this.state.terrain)
          this.state.selected.elevation = elevationAt(
            this.state.terrain,
            (this.state.selected.longitude * Math.PI) / 180,
            (this.state.selected.latitude * Math.PI) / 180,
          )
        this.state.scores.reportPickedScore(this.state.selected)
      } else {
        const point = this.state.picking.pickSourceAt(event.clientX, event.clientY)
        if (point) this.state.solarSettings?.onSourcePick(point.body, point)
      }
      if ((window.devicePixelRatio || 1) > 1.25 && this.state.post.isLowResActive)
        this.state.frameLoop.invalidate(false)
      else this.state.frameLoop.invalidateOverlay()
    }
    const wasDrag = Boolean(this.state.gesture?.moved)
    this.releasePointer(event.pointerId)
    if (wasDrag) this.state.frameLoop.invalidate(true)
  }

  private releasePointer(id: number) {
    this.state.pointers.delete(id)
    this.regrab()
    if (this.state.canvas.hasPointerCapture(id)) this.state.canvas.releasePointerCapture(id)
    if (!this.state.pointers.size) this.state.gesture = null
  }

  private readonly pointerCancel = (event: PointerEvent) => {
    this.state.cursor = null
    this.state.frameLoop.invalidate()
    this.applyPendingMove()
    this.state.pointers.delete(event.pointerId)
    this.regrab()
    if (this.state.gesture) this.state.gesture.moved = true
    if (!this.state.pointers.size) this.state.gesture = null
  }

  private readonly wheel = (event: WheelEvent) => {
    this.applyPendingMove()
    event.preventDefault()
    if (this.state.solar?.camera.flying) return
    const deltaScale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? this.state.canvas.clientHeight : 1
    if (event.shiftKey || this.state.loupe.isInsideLockedLoupe(event.clientX, event.clientY, 4)) {
      const raw = Math.abs(event.deltaY) >= Math.abs(event.deltaX) ? event.deltaY : event.deltaX
      const current = this.state.lockedLoupe?.zoom ?? this.state.loupe.effectiveLoupeZoom()
      const next = Math.max(1.5, Math.min(24, current * Math.exp(-raw * deltaScale * 0.0018)))
      this.state.loupeZoom = next
      if (this.state.lockedLoupe) {
        this.state.lockedLoupe.zoom = next
        this.state.lockedLoupe.dirty = true
      }
      this.state.frameLoop.invalidateOverlay()
      return
    }
    if (this.state.lockedLoupe) this.state.lockedLoupe = null
    const delta = event.deltaY * deltaScale
    this.state.view.setZoom(this.state.zoom * Math.exp(-delta * 0.001))
    this.regrab()
    this.state.frameLoop.invalidate()
  }

  private readonly keyDown = (event: KeyboardEvent) => {
    if (this.state.solar?.camera.flying) return
    this.applyPendingMove()
    const panStep = 0.3 / Math.max(0.25, this.state.zoom)
    if (this.state.options.morph < 1) {
      if (event.key === 'ArrowLeft')
        this.state.center = this.clampPlaneCenter([this.state.center[0] - panStep, this.state.center[1], 0])
      else if (event.key === 'ArrowRight')
        this.state.center = this.clampPlaneCenter([this.state.center[0] + panStep, this.state.center[1], 0])
      else if (event.key === 'ArrowUp')
        this.state.center = this.clampPlaneCenter([this.state.center[0], this.state.center[1] + panStep, 0])
      else if (event.key === 'ArrowDown')
        this.state.center = this.clampPlaneCenter([this.state.center[0], this.state.center[1] - panStep, 0])
      else if (!this.handleCameraShortcut(event.key)) return
    } else if (event.key === 'ArrowLeft') this.state.rotation = orbitRotation(this.state.rotation, 0.12, 0)
    else if (event.key === 'ArrowRight') this.state.rotation = orbitRotation(this.state.rotation, -0.12, 0)
    else if (event.key === 'ArrowUp') this.state.rotation = orbitRotation(this.state.rotation, 0, 0.12)
    else if (event.key === 'ArrowDown') this.state.rotation = orbitRotation(this.state.rotation, 0, -0.12)
    else if (!this.handleCameraShortcut(event.key)) return
    this.regrab()
    event.preventDefault()
    this.state.frameLoop.invalidate()
  }

  private handleCameraShortcut(key: string) {
    if (key === '+' || key === '=') this.state.view.setZoom(this.state.zoom * 1.12)
    else if (key === '-') this.state.view.setZoom(this.state.zoom / 1.12)
    else if (key === 'Home') this.state.view.resetCamera()
    else return false
    return true
  }
}
