import { FOV } from '../shader-test/geometry.ts'
import { raceAbort } from '../shader-test/gpu.ts'
import { LOUPE_TEXTURE_SIZE } from '../shader-test/postprocess.ts'
import type { TerrainLoader } from './earthWorkspaceResources.ts'
import { PlanetTerrainRenderer } from './planetTerrain.ts'
import type { PlanetTerrainAnnotationArgs, PlanetTerrainDrawArgs } from './planetTerrainUniforms.ts'
import type { PlanetTileView } from './planetTiles.ts'
import { loadSkyMap } from './skyMap.ts'
import { SolarAtmosphere } from './solarAtmosphere.ts'
import { bodyRadiusCss, detailed, EARTH_EQUATORIAL_KM, ids, SolarBillboards, visiblePoint } from './solarBodies.ts'
import {
  add,
  bodyMatrix,
  length,
  normalized,
  raySphere,
  relativeToEye,
  scale,
  sceneRay,
  SolarCamera,
  subtract,
  worldToGeographic,
  type SolarBodies,
  type SolarFrame,
  type SourceBody,
} from './solarCamera.ts'

import { SolarOrbits } from './solarOrbits.ts'
import { getSolarPipelines, type SolarPipelines } from './solarPipelines.ts'
import { solarSystemAt, type BodyId, type Vec3 } from './solarSystem.ts'
import { pickTerrain } from './solarTerrainPicking.ts'
import { writeFloat4 } from './solarUniforms.ts'
import { SolarView } from './solarView.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'

const SMALL_PLANET_CSS_PX = 38
const sources: readonly SourceBody[] = ['moon', 'mars']
const zero: [number, number, number] = [0, 0, 0]

export type SourcePoint = { latitude: number; longitude: number }
export type SolarLabel = { id: BodyId; x: number; y: number }
export type SolarSceneOptions = {
  bodies?: SolarBodies
  eagerTerrain?: boolean
  albedoMaxWidths?: Partial<Record<'moon' | 'mars', number>>
}

export type SolarSceneCreateArgs = {
  device: GPUDevice
  date: Date
  invalidate: () => void
  onError: (error: Error) => void
  camera?: SolarCamera
  assetUrl: WorkspaceAssets['url']
  terrainLoader?: TerrainLoader
  options?: SolarSceneOptions
}

export type SolarDrawArgs = {
  frame: SolarFrame
  width: number
  height: number
  clientHeight: number
  hdr: boolean
  pixelRatio: number
  overview: boolean
  flightTarget?: SourceBody | 'earth'
  drawEarth?: () => void
  tileFade?: number
}

export type SolarPostMotionAtmoArgs = {
  targetView: GPUTextureView
  depthView: GPUTextureView
  frame: SolarFrame
  renderEarth: boolean
  earthMorph: number
  clientHeight: number
  earthSmall: boolean
  marsSmall: boolean
}

export type SolarAnnotationArgs = {
  frame: SolarFrame
  clientHeight: number
  width?: number
  height?: number
  overview?: boolean
  flightTarget?: SourceBody | 'earth'
  pixelRatio?: number
}

export type SolarLoupeArgs = {
  body: SourceBody
  frame: SolarFrame
  matrix: Float32Array
  metresPerPixel: number
  hdr: boolean
  pixelRatio: number
}

function createTerrainDrawArgs(matrix: Float32Array): PlanetTerrainDrawArgs {
  return { matrix, sunlight: zero, eye: zero, metresPerPixel: 0, hdr: false, pixelRatio: 1, width: 0, height: 0 }
}

export class SolarScene {
  bodies: SolarBodies
  readonly camera: SolarCamera
  private terrain?: PlanetTerrainRenderer
  private loadingTerrain = false
  skySettled = false
  terrainSettled = false
  private readonly skyPromise: Promise<void>
  private terrainPromise?: Promise<void>
  private readonly controller = new AbortController()
  private readonly view: SolarView
  private readonly orbits: SolarOrbits
  private readonly billboards: SolarBillboards
  private readonly atmosphere: SolarAtmosphere
  private readonly smallViewScratch = new Float32Array(16)
  private readonly loupeCrop = { centerX: 0, centerY: 0, scaleX: 1, scaleY: 1 }
  private readonly tileView: PlanetTileView = {
    eye: zero,
    right: zero,
    up: zero,
    back: zero,
    aspect: 1,
    physicalMetresPerPixel: 0,
  }
  private readonly terrainDrawArgs: PlanetTerrainDrawArgs
  private readonly terrainLoupeArgs: PlanetTerrainDrawArgs
  private readonly terrainAnnotationArgs: PlanetTerrainAnnotationArgs

  static async create(args: SolarSceneCreateArgs): Promise<SolarScene> {
    const config = { ...args }
    return new SolarScene(config, await getSolarPipelines(config.device))
  }

  private constructor(
    private readonly args: SolarSceneCreateArgs,
    pipelines: SolarPipelines,
  ) {
    const { device, date, camera, options } = args
    this.bodies = options?.bodies ?? solarSystemAt(date)
    this.camera = camera ?? new SolarCamera()
    this.orbits = new SolarOrbits(device, pipelines, date, Boolean(options?.bodies))
    this.view = new SolarView(device, pipelines)
    this.billboards = new SolarBillboards(device, pipelines, this.view.viewBuffer, this.view.annotationViewBuffer)
    this.atmosphere = new SolarAtmosphere(device, pipelines, this.view.viewBuffer, this.view.loupeViewBuffer)
    const initialMatrix = new Float32Array(16)
    this.terrainDrawArgs = createTerrainDrawArgs(initialMatrix)
    this.terrainLoupeArgs = createTerrainDrawArgs(initialMatrix)
    this.terrainLoupeArgs.width = LOUPE_TEXTURE_SIZE
    this.terrainLoupeArgs.height = LOUPE_TEXTURE_SIZE
    this.terrainAnnotationArgs = { matrix: initialMatrix }
    this.skyPromise = this.loadSky()
    if (options?.eagerTerrain) this.loadTerrain()
  }

  private loadSky() {
    const { signal } = this.controller
    return this.args
      .assetUrl('textures/nasa-deep-star-map.avif', signal)
      .then(avifUrl => loadSkyMap(this.args.device, signal, avifUrl))
      .then(texture => {
        if (signal.aborted) return
        this.view.setSky(texture)
      })
      .catch(() => {
        // Keep rendering the planets over dark space if the atlas is unavailable.
      })
      .finally(() => {
        if (signal.aborted) return
        this.skySettled = true
        this.args.invalidate()
      })
  }

  setBodies(bodies: SolarBodies) {
    this.bodies = bodies
    this.args.invalidate()
  }

  get terrainReady() {
    return Boolean(this.terrain && this.terrain.readyBodyCount >= 2)
  }

  get terrainReadyCount() {
    return this.terrain?.readyBodyCount ?? 0
  }

  get tileRevision() {
    return this.terrain?.tileRevision ?? 0
  }

  whenSkySettled(signal?: AbortSignal): Promise<void> {
    if (this.skySettled) return Promise.resolve()
    return raceAbort(this.skyPromise, signal)
  }

  whenTerrainSettled(signal?: AbortSignal): Promise<void> {
    if (this.terrainSettled) return Promise.resolve()
    this.loadTerrain()
    return this.terrainPromise ? raceAbort(this.terrainPromise, signal) : Promise.resolve()
  }

  loadTerrain(priorityBody?: SourceBody) {
    if (this.loadingTerrain || this.terrain || this.controller.signal.aborted) return
    this.loadingTerrain = true
    const { signal } = this.controller
    const { device, assetUrl, terrainLoader, invalidate, onError, options } = this.args
    this.terrainPromise = PlanetTerrainRenderer.create({
      device,
      signal,
      assetUrl,
      loadTerrain: terrainLoader,
      onTileUpdate: invalidate,
      albedoMaxWidths: options?.albedoMaxWidths,
      priorityBody,
      onRendererReady: renderer => {
        if (!signal.aborted) this.terrain = renderer
      },
    })
      .then(
        terrain => {
          if (signal.aborted) {
            terrain.destroy()
            return
          }
          this.terrain = terrain
          invalidate()
        },
        error => {
          if (this.terrain) {
            this.terrain = undefined
          }
          if (!signal.aborted) onError(error instanceof Error ? error : new Error(String(error)))
        },
      )
      .finally(() => {
        this.loadingTerrain = false
        if (!signal.aborted) {
          this.terrainSettled = true
          invalidate()
        }
      })
  }

  pauseTilesForFlight() {
    this.terrain?.pauseTilesForFlight()
  }

  releasePlanetTileView(viewId: unknown) {
    this.terrain?.releaseTileView(viewId)
  }

  updatePlanetTileFades(now: number): boolean {
    return this.terrain?.updateTileFades(now) ?? false
  }

  updatePlanetTiles(
    frame: SolarFrame,
    body: SourceBody,
    clientHeight: number,
    pixelRatio: number,
    loupe?: { lon: number; lat: number; zoom: number } | null,
    viewId?: unknown,
  ) {
    if (!this.terrain) return
    const state = this.bodies[body]
    const view = this.tileView
    view.eye = scale(worldToGeographic(state, subtract(frame.eye, state.center)), 1 / state.radius)
    view.right = worldToGeographic(state, frame.right)
    view.up = worldToGeographic(state, frame.up)
    view.back = worldToGeographic(state, frame.back)
    view.aspect = frame.aspect
    const metrics = this.bodyMarkerMetrics(frame, body, clientHeight)
    view.physicalMetresPerPixel = (metrics.scale * state.radius * 1000) / Math.max(1, pixelRatio)
    view.loupe = loupe
    this.terrain.updateTiles(body, view, viewId)
  }

  planetTileStatus() {
    return this.terrain?.tileStatus() ?? ''
  }

  sunlight(id: BodyId) {
    const body = this.bodies[id]
    return normalized(worldToGeographic(body, subtract(this.bodies.sun.center, body.center)))
  }

  bodyRadiusCss(frame: SolarFrame, id: BodyId, clientHeight: number) {
    return bodyRadiusCss(this.bodies, frame, id, clientHeight)
  }

  drawEarth(frame: SolarFrame, clientHeight: number) {
    return detailed(this.bodies, frame, 'earth', clientHeight)
  }

  /** True iff detailed 3D planet should use analytical per-sample raycasting (< SMALL_PLANET_CSS_PX). */
  isSmallBody(frame: SolarFrame, id: 'earth' | SourceBody, clientHeight: number) {
    if (id !== 'earth' && !this.terrain?.hasBody(id)) return false
    const radiusCss = this.bodyRadiusCss(frame, id, clientHeight)
    return radiusCss >= 4 && radiusCss < SMALL_PLANET_CSS_PX
  }

  /** Smoothly tapers Moon/Mars mesh displacement to zero across [SMALL_PLANET_CSS_PX, 65] CSS px. */
  bodyReliefFade(frame: SolarFrame, id: BodyId, clientHeight: number) {
    const radiusCss = this.bodyRadiusCss(frame, id, clientHeight)
    const t = Math.max(0, Math.min(1, (radiusCss - SMALL_PLANET_CSS_PX) / 27))
    return t * t * (3 - 2 * t)
  }

  earthMatrix(frame: SolarFrame) {
    return bodyMatrix(frame, this.bodies.earth, EARTH_EQUATORIAL_KM)
  }

  earthEye(frame: SolarFrame): Vec3 {
    const earth = this.bodies.earth
    return scale(worldToGeographic(earth, subtract(frame.eye, earth.center)), 1 / EARTH_EQUATORIAL_KM)
  }

  /** Body-local camera basis + CPU f64 center NDC for analytical small-planet raycasting. */
  bodySmallView(frame: SolarFrame, id: 'earth' | SourceBody, outWidth: number, outHeight: number) {
    const body = this.bodies[id]
    const unitScale = id === 'earth' ? 1 / EARTH_EQUATORIAL_KM : 1
    const right = worldToGeographic(body, frame.right)
    const up = worldToGeographic(body, frame.up)
    const back = worldToGeographic(body, frame.back)
    const [cx, cy, cz] = relativeToEye(frame, body.center)
    const tanY = Math.tan(FOV / 2)
    const tanX = tanY * frame.aspect
    const depthKm = -cz
    const invDepth = 1 / Math.max(1e-6, depthKm)
    const centerNdcX = (cx * invDepth) / tanX
    const centerNdcY = (cy * invDepth) / tanY
    const out = this.smallViewScratch
    writeFloat4(out, 0, right[0], right[1], right[2], tanX)
    writeFloat4(out, 4, up[0], up[1], up[2], tanY)
    writeFloat4(out, 8, back[0], back[1], back[2], depthKm * unitScale)
    writeFloat4(out, 12, centerNdcX, centerNdcY, 2 / Math.max(1, outWidth), 2 / Math.max(1, outHeight))
    return out
  }

  draw(pass: GPURenderPassEncoder, args: SolarDrawArgs) {
    const { frame, width, height, pixelRatio, drawEarth } = args
    this.view.writeMainView(this.bodies, frame, width, height)
    const { ordered, meshFlags } = this.billboards.prepare(this.bodies, this.terrain, args, pixelRatio)
    // Draw detailed meshes front-to-back so the sky fills only uncovered MSAA samples.
    for (let i = ordered.length - 1; i >= 0; i--) {
      if (!meshFlags[i]) continue
      const { id } = ordered[i]
      if (id === 'earth') {
        drawEarth?.()
      } else if (id === 'moon' || id === 'mars') {
        this.drawTerrain(pass, id, args)
      }
    }
    this.billboards.draw(pass)
    this.view.drawSky(pass)
  }

  private drawTerrain(pass: GPURenderPassEncoder, body: SourceBody, args: SolarDrawArgs) {
    const terrain = this.terrain
    if (!terrain?.hasBody(body)) return
    const { frame, clientHeight, width, height, hdr, pixelRatio, tileFade } = args
    const metrics = this.bodyMarkerMetrics(frame, body, clientHeight)
    const isSmall = this.isSmallBody(frame, body, clientHeight)
    const draw = this.terrainDrawArgs
    draw.matrix = bodyMatrix(frame, this.bodies[body], 1)
    draw.sunlight = this.sunlight(body)
    draw.eye = this.sourceEye(frame, body)
    draw.metresPerPixel = metrics.scale * this.bodies[body].radius * 1000
    draw.hdr = hdr
    draw.pixelRatio = pixelRatio
    draw.width = width
    draw.height = height
    draw.isSmall = isSmall
    draw.reliefFade = this.bodyReliefFade(frame, body, clientHeight)
    draw.smallView = isSmall ? this.bodySmallView(frame, body, width, height) : undefined
    draw.tileFade = tileFade
    terrain.draw(pass, body, draw)
  }

  drawHalo(pass: GPURenderPassEncoder) {
    this.view.drawHalo(pass)
  }

  drawEarthAtmosphere(
    pass: GPURenderPassEncoder,
    frame: SolarFrame,
    morph: number,
    clientHeight: number,
    isSmall = false,
  ) {
    this.atmosphere.drawEarth(pass, this.bodies, frame, morph, clientHeight, isSmall)
  }

  drawLoupeEarthAtmosphere(pass: GPURenderPassEncoder, frame: SolarFrame, morph: number) {
    this.atmosphere.drawLoupeEarth(pass, this.bodies, frame, morph)
  }

  drawMarsAtmosphere(pass: GPURenderPassEncoder, frame: SolarFrame, clientHeight: number, isSmall = false) {
    if (!this.terrain?.hasBody('mars') || !detailed(this.bodies, frame, 'mars', clientHeight)) return
    this.atmosphere.drawMars(pass, this.bodies, frame, clientHeight, isSmall)
  }

  drawLoupeMarsAtmosphere(pass: GPURenderPassEncoder, frame: SolarFrame) {
    if (!this.terrain?.hasBody('mars')) return
    this.atmosphere.drawLoupeMars(pass, this.bodies, frame)
  }

  drawPostMotionAtmospheres(encoder: GPUCommandEncoder, args: SolarPostMotionAtmoArgs) {
    this.atmosphere.drawPostMotion(encoder, this.bodies, this.terrain, args)
  }

  drawAnnotations(pass: GPURenderPassEncoder, args: SolarAnnotationArgs) {
    const {
      frame,
      clientHeight,
      width = Math.max(1, Math.round(clientHeight * frame.aspect)),
      height = Math.max(1, clientHeight),
      pixelRatio = height / Math.max(1, clientHeight),
    } = args
    const draw = this.terrainAnnotationArgs
    draw.width = width
    draw.height = height
    for (const body of sources) {
      if (!this.terrain?.hasBody(body) || !detailed(this.bodies, frame, body, clientHeight)) continue
      const isSmall = this.isSmallBody(frame, body, clientHeight)
      draw.matrix = bodyMatrix(frame, this.bodies[body], 1)
      draw.eye = this.sourceEye(frame, body)
      draw.reliefFade = this.bodyReliefFade(frame, body, clientHeight)
      draw.isSmall = isSmall
      draw.smallView = isSmall ? this.bodySmallView(frame, body, width, height) : undefined
      this.terrain.drawAnnotation(pass, body, draw)
    }
    // Billboard disks occlude markers with exact per-sample depth and sky-clear geography.
    this.view.writeAnnotationView(this.bodies, frame, width, height)
    this.billboards.prepare(this.bodies, this.terrain, args, pixelRatio, true)
    this.billboards.draw(pass, true)
  }

  bodyMarkerMetrics(frame: SolarFrame, id: SourceBody | 'earth', clientHeight: number) {
    const body = this.bodies[id]
    const radius = id === 'earth' ? EARTH_EQUATORIAL_KM : body.radius
    const distance = length(subtract(frame.eye, body.center))
    const tanHalf = Math.tan(FOV / 2)
    const h = Math.max(1, clientHeight)
    const scale = (2 * tanHalf * Math.max(0.001, distance / radius - 1)) / h
    const radiusPx = ((radius / Math.max(radius, distance)) * h) / (2 * tanHalf)
    const t = Math.max(0, Math.min(1, (radiusPx - 12) / 22))
    const alpha = t * t * (3 - 2 * t)
    return { scale, alpha }
  }

  sourceMatrix(frame: SolarFrame, body: SourceBody) {
    return bodyMatrix(frame, this.bodies[body], 1)
  }

  sourcePosition(body: SourceBody, point: SourcePoint): Vec3 | null {
    if (!this.terrain) return null
    const rad = Math.PI / 180
    return this.terrain.positionAt(body, point.longitude * rad, point.latitude * rad)
  }

  sourceEye(frame: SolarFrame, body: SourceBody): Vec3 {
    const state = this.bodies[body]
    return worldToGeographic(state, subtract(frame.eye, state.center))
  }

  drawLoupeSky(pass: GPURenderPassEncoder, frame: SolarFrame, nx: number, ny: number, invSx: number, invSy: number) {
    const crop = this.loupeCrop
    crop.centerX = nx
    crop.centerY = ny
    crop.scaleX = invSx
    crop.scaleY = invSy
    this.view.writeLoupeView(this.bodies, frame, LOUPE_TEXTURE_SIZE, crop)
    this.view.drawSky(pass, true)
  }

  drawLoupe(pass: GPURenderPassEncoder, { body, frame, matrix, metresPerPixel, hdr, pixelRatio }: SolarLoupeArgs) {
    if (!this.terrain?.hasBody(body)) return
    const draw = this.terrainLoupeArgs
    draw.matrix = matrix
    draw.sunlight = this.sunlight(body)
    draw.eye = this.sourceEye(frame, body)
    draw.metresPerPixel = metresPerPixel
    draw.hdr = hdr
    draw.pixelRatio = pixelRatio
    this.terrain.drawLoupe(pass, body, draw)
  }

  labels(frame: SolarFrame): SolarLabel[] {
    const tan = Math.tan(FOV / 2)
    return ids.flatMap(id => {
      if (id === 'moon') return []
      const body = this.bodies[id]
      const [x, y, z] = relativeToEye(frame, body.center)
      const px = 0.5 - x / (2 * z * tan * frame.aspect)
      const py = 0.5 + y / (2 * z * tan)
      if (z >= -frame.near || px < 0 || px > 1 || py < 0 || py > 1) return []
      const distance = length(subtract(frame.eye, body.center)) - body.radius
      if (!this.visiblePoint(frame, px * 2 - 1, 1 - py * 2, id, distance)) return []
      return [{ id, x: px, y: py }]
    })
  }

  prepareOrbits(
    encoder: GPUCommandEncoder,
    depthView: GPUTextureView,
    width: number,
    height: number,
    frame: SolarFrame,
    pixelRatio: number,
  ) {
    return this.orbits.prepare(encoder, depthView, width, height, frame, pixelRatio)
  }

  visiblePoint(frame: SolarFrame, nx: number, ny: number, focus: BodyId, distance: number) {
    return visiblePoint(this.bodies, frame, nx, ny, focus, distance)
  }

  pickSource(frame: SolarFrame, body: SourceBody, nx: number, ny: number, clientHeight = 1000): SourcePoint | null {
    if (!this.terrain?.hasBody(body)) return null
    const state = this.bodies[body]
    const radius = state.radius
    const ray = sceneRay(frame, nx, ny)
    if (!Number.isFinite(raySphere(frame.eye, ray, state.center, radius + 100))) return null
    const eye = worldToGeographic(state, subtract(frame.eye, state.center))
    const direction = worldToGeographic(state, ray)
    const radiusCss = this.bodyRadiusCss(frame, body, clientHeight)
    const reliefFade = this.bodyReliefFade(frame, body, clientHeight)
    let distance: number
    if (radiusCss < SMALL_PLANET_CSS_PX) {
      distance = raySphere(eye, direction, [0, 0, 0], radius)
    } else {
      const terrain = this.terrain.getPickingMesh(body)
      if (!terrain) return null
      distance = pickTerrain(terrain, eye, direction, reliefFade)
    }
    if (!Number.isFinite(distance) || !this.visiblePoint(frame, nx, ny, body, distance)) return null
    const [x, y, z] = add(eye, scale(direction, distance))
    return {
      longitude: (Math.atan2(x, z) * 180) / Math.PI,
      latitude: (Math.atan2(y, Math.hypot(x, z)) * 180) / Math.PI,
    }
  }

  destroy() {
    this.controller.abort()
    this.terrain?.destroy()
    this.view.destroy()
    this.billboards.destroy()
    this.atmosphere.destroy()
    this.orbits.destroy()
  }
}
