import { SURFACE_UNIFORMS_LAYOUT } from './wgslLayouts.generated.ts'
import { solarPosition } from './sun.ts'
import { resolveScoreStyle, type ScoreDistribution } from './score-style.ts'
import type { PostProcess } from './postprocess.ts'
import { orbitRotation, type Camera, type Rotation, type Selection, type Vec3 } from './geometry.ts'
import { EARTH_INSTANCE_FLOATS, EarthQuadtree, MAX_PATCH_INSTANCES } from './quadtreeLod.ts'
import { type Terrain } from './terrain.ts'
import { type ScoreTextures } from './computed-scores.ts'
import type { SolarBodies, SolarCamera, SolarFocus, SolarFrame, SourceBody } from '../workspace/solarCamera.ts'
import type { SolarScene, SourcePoint } from '../workspace/solarScene.ts'
import type { EarthTileCache } from './earth-tiles.ts'
import type {
  Options,
  SolarSettings,
  RenderPhase,
  HeroStage,
  RendererSettings,
  ComputedSource,
  SurfaceCallbacks,
  LockedLoupe,
  SurfaceCameraHistory,
  SurfaceCursor,
} from './surfaceTypes.ts'
import type { SurfacePipelines } from './surfacePipelines.ts'
import { CanvasTelemetry } from './surfaceTelemetry.ts'
import { SurfaceResources } from './surfaceResources.ts'
import { SurfaceScoring } from './surfaceScoring.ts'
import { SurfaceView } from './surfaceView.ts'
import { SurfaceFrameLoop } from './surfaceFrameLoop.ts'
import { SurfaceDraws } from './surfaceDraws.ts'
import { SurfaceDisplay } from './surfaceDisplay.ts'
import { SurfaceLoupe } from './surfaceLoupe.ts'
import { SurfaceInput } from './surfaceInput.ts'
import { SurfacePicking } from './surfacePicking.ts'

/** Per-canvas state shared by the renderer's device, frame and interaction collaborators. */
export class SurfaceState {
  device!: GPUDevice
  context!: GPUCanvasContext
  pipelines: SurfacePipelines | null = null
  bindings!: GPUBindGroup
  loupeUniform!: GPUBuffer
  loupeBindings!: GPUBindGroup
  uniformBuffer!: GPUBuffer
  readonly uniformValues = new Float32Array(SURFACE_UNIFORMS_LAYOUT.floatSize)
  shiftDown = false
  loupeZoom: number | null = null
  lockedLoupe: LockedLoupe = null
  peakLoupeState: {
    lon: number
    lat: number
    z: number
    vLon: number
    vLat: number
    vZ: number
    targetLon: number
    targetLat: number
    targetZ: number
    cm: number
    vCm: number
    targetCm: number
    lastTime: number
  } | null = null
  readonly sun = solarPosition(new Date(performance.timeOrigin))
  post!: PostProcess
  cursor: SurfaceCursor = null
  scoreMap: ScoreTextures | null = null
  bankSize = 256
  earthReady = false
  terrainGpuReady = false
  earthImageRequested = false
  phase: RenderPhase = 'live'
  earthTiles?: EarthTileCache
  terrain: Terrain | null = null
  poleHeights: [number, number] = [0, 0]
  vertexBuffer!: GPUBuffer
  indexBuffer!: GPUBuffer
  patchInstanceBuffer!: GPUBuffer
  loupePatchInstanceBuffer!: GPUBuffer
  readonly patchInstances = new Float32Array(MAX_PATCH_INSTANCES * EARTH_INSTANCE_FLOATS)
  readonly loupePatchInstances = new Float32Array(MAX_PATCH_INSTANCES * EARTH_INSTANCE_FLOATS)
  earthQuadtree = EarthQuadtree.createFlat()
  scoreRevision = 0
  tilesFading = false
  heroBackdrop: {
    frame: SolarFrame
    width: number
    height: number
    hdr: boolean
    bodies: SolarBodies
    earthReady: boolean
    terrainReady: boolean
    solarTerrainCount: number
    tileRevision: number
    scoreRevision: number
  } | null = null
  computed: ComputedSource | null = null
  pendingComputed: AbortController | null = null
  distribution: ScoreDistribution | null = null
  annotationsStale = true
  settlePass = -1
  lost = true
  destroyed = false
  pointers = new Map<number, { x: number; y: number }>()
  gesture: { startX: number; startY: number; moved: boolean } | null = null
  selected: Selection | null = null
  grab: { position: Vec3 | null; camera: Camera; x: number; y: number } | null = null
  center: Vec3 = [0, 0, 0]
  rotation: Rotation = orbitRotation([0, 0, 0, 1], 0, 0.1)
  zoom = 1
  solar?: SolarScene
  solarCamera?: SolarCamera
  hasSolarLabels = false
  solarFocus: SolarFocus = 'earth'
  readonly sourcePoints: Partial<Record<SourceBody, SourcePoint>> = {}
  cameraHistory?: SurfaceCameraHistory
  readonly reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
  heroPaused = false
  readonly options: Options = {
    dataBoundary: false,
    contextFloor: 0.1,
    contextOpacity: 0.2,
    minimumScore: 0,
    colorMode: 'auto',
    focus: 0.22,
    morph: 1,
    base: 0.31,
    emphasis: 1,
    topRange: 0.1,
    emission: 1.5,
    opacity: 0.76,
    exposure: 1,
    bloom: 0.24,
    hdr: true,
    relief: 20,
    contourInterval: 500,
    depthInterval: 1000,
    contourOpacity: 0.45,
    grid: false,
    peaks: true,
    imagery: false,
  }
  style = resolveScoreStyle(null, this.options)
  displayedMeshRelief = 20 * 0.7
  readonly telemetry: CanvasTelemetry
  readonly onPick: SurfaceCallbacks['onPick']
  readonly onError: SurfaceCallbacks['onError']
  readonly onStatus: SurfaceCallbacks['onStatus']
  readonly heroStage?: HeroStage
  readonly solarSettings?: SolarSettings
  readonly peakLoupe: boolean

  readonly resources: SurfaceResources
  readonly scores: SurfaceScoring
  readonly view: SurfaceView
  readonly frameLoop: SurfaceFrameLoop
  readonly draws: SurfaceDraws
  readonly display: SurfaceDisplay
  readonly loupe: SurfaceLoupe
  readonly input: SurfaceInput
  readonly picking: SurfacePicking

  constructor(
    readonly canvas: HTMLCanvasElement,
    callbacks: SurfaceCallbacks,
    settings: RendererSettings,
  ) {
    this.onPick = callbacks.onPick
    this.onError = callbacks.onError
    this.onStatus = callbacks.onStatus
    this.heroStage = settings.hero
    this.solarSettings = settings.solar
    this.peakLoupe = settings.peakLoupe ?? false
    this.telemetry = new CanvasTelemetry(canvas)
    this.resources = new SurfaceResources(this, settings)
    this.scores = new SurfaceScoring(this)
    this.view = new SurfaceView(this)
    this.frameLoop = new SurfaceFrameLoop(this)
    this.draws = new SurfaceDraws(this)
    this.display = new SurfaceDisplay(this)
    this.loupe = new SurfaceLoupe(this)
    this.input = new SurfaceInput(this)
    this.picking = new SurfacePicking(this)
    this.resources.connect(settings)
  }
}
