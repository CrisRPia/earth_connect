import { LOUPE_TEXTURE_SIZE, type LoupeOverlay } from './postprocess.ts'
import {
  cameraBasis,
  cameraMatrix,
  EARTH_AXIS,
  ease,
  equalEarthProject,
  surfacePoint,
  type Camera,
} from './geometry.ts'
import { contourDetail } from './contours.ts'
import type { SolarFrame } from '../workspace/solarCamera.ts'
import type { SolarLoupeArgs, SolarScene } from '../workspace/solarScene.ts'
import type { LockedLoupe } from './surfaceTypes.ts'
import { writeSurfaceView } from './surfaceUniforms.ts'
import type { SurfaceState } from './surfaceState.ts'
import type { FrameView, RenderFrame } from './surfaceFrameLoop.ts'

function zoomProjectionMatrix(base: Float32Array, nx: number, ny: number, sx: number, sy: number) {
  const out = new Float32Array(16)
  for (let col = 0; col < 4; col++) {
    const o = col * 4
    const x = base[o],
      y = base[o + 1],
      z = base[o + 2],
      w = base[o + 3]
    out[o] = sx * (x - nx * w)
    out[o + 1] = sy * (y - ny * w)
    out[o + 2] = z
    out[o + 3] = w
  }
  return out
}

function wrapRadians(angle: number) {
  return angle - Math.round(angle / (2 * Math.PI)) * (2 * Math.PI)
}

function wrap01(value: number) {
  return value - Math.floor(value)
}

export class SurfaceLoupe {
  private solarLoupeArgs?: SolarLoupeArgs

  constructor(private readonly state: SurfaceState) {}

  get longitudeShift() {
    const peak = this.state.peakLoupeState
    return this.state.peakLoupe && peak ? wrap01(peak.cm / (2 * Math.PI)) : 0
  }

  private peakLoupeRadiusCss(clientWidth: number) {
    return Math.round(Math.max(38, Math.min(60, clientWidth * 0.06)))
  }

  syncPeakLoupeTarget() {
    if (!this.state.peakLoupe) return
    const best = this.state.scores.bestScoreLocation
    if (!best) {
      this.state.peakLoupeState = null
      return
    }
    const lonRad = (best.longitude * Math.PI) / 180
    const latRad = (best.latitude * Math.PI) / 180
    const elevation = this.state.terrain ? this.state.picking.terrainHeight(lonRad, latRad) : 0
    const targetZ = (Math.max(0, elevation) / EARTH_AXIS) * this.state.displayedMeshRelief
    const now = performance.now()
    const safeWest = (80 * Math.PI) / 180
    const safeEast = (55 * Math.PI) / 180
    const targetWest = (50 * Math.PI) / 180
    const targetEast = (30 * Math.PI) / 180
    const homeBand = (50 * Math.PI) / 180

    if (!this.state.peakLoupeState || this.state.reducedMotion.matches) {
      const wrapped = wrapRadians(lonRad)
      const cm = wrapped < -safeWest ? wrapped + targetWest : wrapped > safeEast ? wrapped - targetEast : 0
      this.state.peakLoupeState = {
        lon: wrapped,
        lat: latRad,
        z: targetZ,
        vLon: 0,
        vLat: 0,
        vZ: 0,
        targetLon: wrapped,
        targetLat: latRad,
        targetZ,
        cm,
        vCm: 0,
        targetCm: cm,
        lastTime: now,
      }
      return
    }
    const s = this.state.peakLoupeState
    const targetLon = s.lon + wrapRadians(lonRad - s.lon)
    const wrappedTarget = wrapRadians(lonRad)
    let targetCm: number
    if (Math.abs(wrappedTarget) <= homeBand) {
      // Return smoothly to the prime meridian whenever the peak sits comfortably near Greenwich.
      targetCm = targetLon - wrappedTarget
    } else {
      const rel = targetLon - s.cm
      targetCm = rel < -safeWest ? targetLon + targetWest : rel > safeEast ? targetLon - targetEast : s.cm
    }
    s.targetLon = targetLon
    s.targetLat = latRad
    s.targetZ = targetZ
    s.targetCm = targetCm
    s.lastTime = now
  }

  updatePeakLoupe(frameTime: number) {
    let peakLoupeAnimating = false
    let peakCmChanged = false
    if (this.state.peakLoupe && this.state.peakLoupeState) {
      const s = this.state.peakLoupeState
      if (this.state.reducedMotion.matches) {
        if (s.cm !== s.targetCm) peakCmChanged = true
        s.lon = s.targetLon
        s.lat = s.targetLat
        s.z = s.targetZ
        s.cm = s.targetCm
        s.vLon = s.vLat = s.vZ = s.vCm = 0
      } else {
        const dt = Math.min(0.05, Math.max(0, (frameTime - s.lastTime) / 1000))
        s.lastTime = frameTime
        const omega = 7.2
        const e = Math.exp(-omega * dt)
        const step = (pos: number, vel: number, target: number): [number, number] => {
          const d = pos - target
          const a = vel + omega * d
          return [target + (d + a * dt) * e, (vel - omega * a * dt) * e]
        }
        const prevCm = s.cm
        ;[s.lon, s.vLon] = step(s.lon, s.vLon, s.targetLon)
        ;[s.lat, s.vLat] = step(s.lat, s.vLat, s.targetLat)
        ;[s.z, s.vZ] = step(s.z, s.vZ, s.targetZ)
        ;[s.cm, s.vCm] = step(s.cm, s.vCm, s.targetCm)
        const loupeSettled =
          Math.hypot(s.lon - s.targetLon, s.lat - s.targetLat) < 0.0006 && Math.hypot(s.vLon, s.vLat) < 0.0015
        const cmSettled = Math.abs(s.cm - s.targetCm) < 0.0005 && Math.abs(s.vCm) < 0.0015
        if (loupeSettled) {
          s.lon = s.targetLon
          s.lat = s.targetLat
          s.z = s.targetZ
          s.vLon = s.vLat = s.vZ = 0
        }
        if (cmSettled) {
          s.cm = s.targetCm
          s.vCm = 0
        }
        if (Math.abs(s.cm - prevCm) > 1e-6) peakCmChanged = true
        if (!loupeSettled || !cmSettled) peakLoupeAnimating = true
      }
    }
    return { peakLoupeAnimating, peakCmChanged }
  }

  renderLoupe(encoder: GPUCommandEncoder, frame: RenderFrame, rect: DOMRect, locked: LockedLoupe): LoupeOverlay | null {
    if (this.state.peakLoupe) return this.renderPeakLoupe(encoder, frame, rect)
    const { cursor } = frame.interaction
    let centerClientX: number
    let centerClientY: number
    if (locked) {
      centerClientX = rect.left + locked.rx
      centerClientY = rect.top + locked.ry
    } else {
      if (!cursor || !this.canScanLoupe(frame)) return null
      centerClientX = cursor.x
      centerClientY = cursor.y
    }
    const { width, height } = frame.size
    const loupeRadiusCss = locked ? locked.radiusCss : 76
    const loupeZoom = locked ? locked.zoom : this.effectiveLoupeZoom()
    let loupeMatrix = locked?.matrix ?? null
    if (!locked || locked.dirty || frame.redraw) {
      loupeMatrix = this.encodeOpticalLoupe(
        encoder,
        frame,
        rect,
        loupeRadiusCss,
        loupeZoom,
        this.state.picking.pointerCoordinates(centerClientX, centerClientY),
      )
      if (!loupeMatrix) return null
      if (locked) {
        locked.dirty = false
        locked.matrix = loupeMatrix
      }
    }
    const selected = this.selectedLoupeOffset(frame.view, loupeMatrix, loupeRadiusCss)
    const aimCursor = locked ? cursor : null
    return {
      x: ((centerClientX - rect.left) * width) / Math.max(1, rect.width),
      y: ((centerClientY - rect.top) * height) / Math.max(1, rect.height),
      radiusCss: loupeRadiusCss,
      aimX: aimCursor ? aimCursor.x - centerClientX : 0,
      aimY: aimCursor ? aimCursor.y - centerClientY : 0,
      locked: Boolean(locked),
      zoom: loupeZoom,
      selected,
    }
  }

  private canScanLoupe(frame: RenderFrame) {
    return (
      this.state.shiftDown &&
      Boolean(frame.interaction.hover) &&
      !frame.view.flying &&
      !this.state.gesture?.moved &&
      this.state.pointers.size <= 1
    )
  }

  private renderPeakLoupe(encoder: GPUCommandEncoder, frame: RenderFrame, rect: DOMRect): LoupeOverlay | null {
    const { camera, flying } = frame.view
    const { width, height } = frame.size
    const s = this.state.peakLoupeState
    if (!s || !this.state.computed || flying || this.state.solarFocus !== 'earth') return null
    const baseMatrix = cameraMatrix(camera)
    const [px, py] = equalEarthProject(wrapRadians(s.lon - s.cm), s.lat)
    const cw = baseMatrix[3] * px + baseMatrix[7] * py + baseMatrix[11] * s.z + baseMatrix[15]
    if (cw <= 0) return null
    const nx = (baseMatrix[0] * px + baseMatrix[4] * py + baseMatrix[8] * s.z + baseMatrix[12]) / cw
    const ny = (baseMatrix[1] * px + baseMatrix[5] * py + baseMatrix[9] * s.z + baseMatrix[13]) / cw
    const loupeRadiusCss = this.peakLoupeRadiusCss(rect.width)
    const loupeZoom = 5.2
    const sx = (Math.max(1, rect.width) / (2 * loupeRadiusCss)) * loupeZoom
    const sy = (Math.max(1, rect.height) / (2 * loupeRadiusCss)) * loupeZoom
    const loupeMatrix = zoomProjectionMatrix(baseMatrix, nx, ny, sx, sy)
    const loupeRatio = LOUPE_TEXTURE_SIZE / (2 * loupeRadiusCss)
    const pass = this.state.post.beginLoupe(encoder, frame.hdr)
    this.drawLoupeEarth(pass, frame, loupeMatrix, loupeRatio, loupeZoom)
    pass.end()
    return {
      x: (nx + 1) * 0.5 * width,
      y: (1 - ny) * 0.5 * height,
      radiusCss: loupeRadiusCss,
      aimX: 0,
      aimY: 0,
      locked: false,
      zoom: loupeZoom,
      selected: null,
    }
  }

  private drawLoupeEarth(
    pass: GPURenderPassEncoder,
    frame: RenderFrame,
    matrix: Float32Array,
    ratio: number,
    zoom: number,
  ) {
    const { metresPerPixel } = frame
    const { draws, pipelines, uniformValues, loupePatchInstances, loupePatchInstanceBuffer } = this.state
    if (!pipelines) return
    writeSurfaceView(uniformValues, matrix, ratio, contourDetail(metresPerPixel / zoom))
    this.state.device.queue.writeBuffer(this.state.loupeUniform, 0, uniformValues)
    const loupePatches = draws.selectEarthPatches(
      loupePatchInstances,
      loupePatchInstanceBuffer,
      matrix,
      frame.earth,
      LOUPE_TEXTURE_SIZE,
      LOUPE_TEXTURE_SIZE,
    )
    draws.drawMesh(pass, pipelines.surface, this.state.loupeBindings, loupePatchInstanceBuffer, loupePatches)
  }

  private loupeBaseMatrix(camera: Camera, sceneFrame: SolarFrame | undefined, solar: SolarScene | undefined) {
    if (this.state.solarFocus === 'earth')
      return sceneFrame && solar ? solar.earthMatrix(sceneFrame) : cameraMatrix(camera)
    if (sceneFrame && solar && (this.state.solarFocus === 'moon' || this.state.solarFocus === 'mars'))
      return solar.sourceMatrix(sceneFrame, this.state.solarFocus)
    return null
  }

  private encodeOpticalLoupe(
    encoder: GPUCommandEncoder,
    frame: RenderFrame,
    rect: DOMRect,
    radiusCss: number,
    zoom: number,
    [nx, ny]: [number, number],
  ) {
    const { camera, sceneFrame, solar } = frame.view
    const { solarFocus } = this.state
    const baseMatrix = this.loupeBaseMatrix(camera, sceneFrame, solar)
    if (!baseMatrix) return null
    const sx = (Math.max(1, rect.width) / (2 * radiusCss)) * zoom
    const sy = (Math.max(1, rect.height) / (2 * radiusCss)) * zoom
    const matrix = zoomProjectionMatrix(baseMatrix, nx, ny, sx, sy)
    const ratio = LOUPE_TEXTURE_SIZE / (2 * radiusCss)
    const pass = this.state.post.beginLoupe(encoder, frame.hdr)
    if (solarFocus === 'earth') this.drawLoupeEarth(pass, frame, matrix, ratio, zoom)
    if (sceneFrame && solar) {
      if (solarFocus === 'moon' || solarFocus === 'mars') {
        const bodyMetrics = solar.bodyMarkerMetrics(sceneFrame, solarFocus, frame.clientHeight)
        const metresPerPixel = (bodyMetrics.scale * solar.bodies[solarFocus].radius * 1000) / zoom
        const args = (this.solarLoupeArgs ??= {
          frame: sceneFrame,
          body: solarFocus,
          matrix,
          metresPerPixel,
          hdr: frame.hdr,
          pixelRatio: ratio,
        })
        args.frame = sceneFrame
        args.body = solarFocus
        args.matrix = matrix
        args.metresPerPixel = metresPerPixel
        args.hdr = frame.hdr
        args.pixelRatio = ratio
        solar.drawLoupe(pass, args)
      }
      solar.drawLoupeSky(pass, sceneFrame, nx, ny, 1 / sx, 1 / sy)
      if (solarFocus === 'mars') solar.drawLoupeMarsAtmosphere(pass, sceneFrame)
      if (solarFocus === 'earth' && this.state.options.morph > 0.001)
        solar.drawLoupeEarthAtmosphere(pass, sceneFrame, ease(this.state.options.morph))
    }
    pass.end()
    return matrix
  }

  private selectedLoupeOffset(view: FrameView, matrix: Float32Array | null, radius: number): [number, number] | null {
    if (!matrix) return null
    if (this.state.solarFocus === 'earth') {
      const sel = this.state.selected
      if (!sel) return null
      const eye = cameraBasis(view.camera).eye
      const pos = surfacePoint(
        (sel.longitude * Math.PI) / 180,
        (sel.latitude * Math.PI) / 180,
        ease(this.state.options.morph),
        sel.elevation ?? 0,
        this.state.displayedMeshRelief,
      )
      return this.projectLoupeSelection(pos, eye, matrix, radius, this.state.options.morph < 1)
    }
    if (this.state.solarFocus !== 'moon' && this.state.solarFocus !== 'mars') return null
    const selected = this.state.sourcePoints[this.state.solarFocus]
    const { solar, sceneFrame } = view
    if (!selected || !sceneFrame || !solar) return null
    const pos = solar.sourcePosition(this.state.solarFocus, selected)
    const eye = solar.sourceEye(sceneFrame, this.state.solarFocus)
    if (!pos || !eye) return null
    return this.projectLoupeSelection(pos, eye, matrix, radius)
  }

  private projectLoupeSelection(
    [px, py, pz]: readonly [number, number, number],
    eye: readonly [number, number, number],
    m: Float32Array,
    radius: number,
    planar = false,
  ): [number, number] | null {
    const r2 = px * px + py * py + pz * pz
    const frontFacing = planar || px * (eye[0] - px) + py * (eye[1] - py) + pz * (eye[2] - pz) > -0.02 * r2
    if (!frontFacing) return null
    const cw = m[3] * px + m[7] * py + m[11] * pz + m[15]
    if (!(cw > 0)) return null
    const lx = ((m[0] * px + m[4] * py + m[8] * pz + m[12]) / cw) * radius
    const ly = (-(m[1] * px + m[5] * py + m[9] * pz + m[13]) / cw) * radius
    return Math.hypot(lx, ly) <= radius + 8 ? [lx, ly] : null
  }

  effectiveLoupeZoom() {
    return this.state.loupeZoom ?? Math.max(2.2, Math.min(5.5, 5.5 / Math.pow(Math.max(1, this.state.zoom), 0.16)))
  }

  isInsideLockedLoupe(clientX: number, clientY: number, margin = 0) {
    const locked = this.state.lockedLoupe
    if (!locked) return false
    const rect = this.state.canvas.getBoundingClientRect()
    return Math.hypot(clientX - (rect.left + locked.rx), clientY - (rect.top + locked.ry)) <= locked.radiusCss + margin
  }

  loupeWorldPoint(clientX: number, clientY: number): [number, number] {
    const locked = this.state.lockedLoupe
    if (!locked) return [clientX, clientY]
    const rect = this.state.canvas.getBoundingClientRect()
    const cx = rect.left + locked.rx,
      cy = rect.top + locked.ry
    if (Math.hypot(clientX - cx, clientY - cy) > locked.radiusCss + 4) return [clientX, clientY]
    return [cx + (clientX - cx) / locked.zoom, cy + (clientY - cy) / locked.zoom]
  }

  tryLockLoupe(event: PointerEvent) {
    if (event.button === 0 && !this.state.lockedLoupe && this.state.shiftDown && !this.state.solar?.camera.flying) {
      const hit =
        this.state.solarFocus === 'earth'
          ? this.state.picking.pickAt(event.clientX, event.clientY)
          : this.state.picking.pickSourceAt(event.clientX, event.clientY)
      if (hit) {
        const rect = this.state.canvas.getBoundingClientRect()
        this.state.lockedLoupe = {
          rx: event.clientX - rect.left,
          ry: event.clientY - rect.top,
          radiusCss: 76,
          zoom: this.effectiveLoupeZoom(),
          dirty: true,
        }
        this.state.frameLoop.invalidateOverlay()
        return true
      }
    }
    return false
  }
}
