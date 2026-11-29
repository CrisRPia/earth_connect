import type { WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { resolveScoreStyle, ScoreDistribution, type ColorMode } from './score-style.ts'
import { type Rotation, type Selection, type Vec3 } from './geometry.ts'
import type { ScoreLayout } from '../earth-score/index.ts'
import { type ScoreTextures } from './computed-scores.ts'
import type { SolarBodies, SolarFrame, SourceBody } from '../workspace/solarCamera.ts'
import type { SolarScene, SourcePoint } from '../workspace/solarScene.ts'
import { createSurfaceDevicePool } from './surface-device.ts'
import type { TerrainLoader } from '../workspace/earthWorkspaceResources.ts'

export type Options = {
  dataBoundary: boolean
  contextFloor: number
  contextOpacity: number
  minimumScore: number
  colorMode: ColorMode
  focus: number
  morph: number
  base: number
  emphasis: number
  topRange: number
  emission: number
  opacity: number
  exposure: number
  bloom: number
  hdr: boolean
  relief: number
  contourInterval: number
  depthInterval: number
  contourOpacity: number
  grid: boolean
  peaks: boolean
  imagery: boolean
}
export type ScoreDescription = { name: string; description: string }
export type SolarSettings = {
  createScene: typeof SolarScene.create
  assetUrl: WorkspaceAssets['url']
  loadTerrain?: TerrainLoader
  onSourcePick: (body: SourceBody, point: SourcePoint) => void
}
export type SurfaceAssets = WorkspaceAssets['url']
export type RenderPhase = 'prepare' | 'settle' | 'live'

export type HeroStage = {
  bodies: SolarBodies
  frame: (aspect: number, timeSeconds: number) => SolarFrame
  prepareOverlay?: (
    encoder: GPUCommandEncoder,
    frame: SolarFrame,
    width: number,
    height: number,
    ratio: number,
    timeSeconds: number,
  ) => void
  drawOverlay?: (
    pass: GPURenderPassEncoder,
    frame: SolarFrame,
    width: number,
    height: number,
    ratio: number,
    timeSeconds: number,
  ) => void
  postScene?: (
    encoder: GPUCommandEncoder,
    sceneView: GPUTextureView,
    width: number,
    height: number,
    timeSeconds: number,
  ) => GPUTextureView | null | void
  animate?: boolean
  options?: Partial<Options>
}
export type RendererSettings = {
  assets?: SurfaceAssets
  loadTerrain?: TerrainLoader
  onDevice?: (device: GPUDevice) => void
  acquireDevice?: ReturnType<typeof createSurfaceDevicePool>
  transparent?: boolean
  signal?: AbortSignal
  initialView?: { latitude: number; longitude: number }
  solar?: SolarSettings
  hero?: HeroStage
  peakLoupe?: boolean
  initialProjection?: 'globe' | 'plane'
  initialOptions?: Partial<Options>
  initialPhase?: RenderPhase
}

export type ComputedSource = { layout: ScoreLayout; bestAddress: number | null }
export type SavedScoreSlot = {
  textures: ScoreTextures
  computed: ComputedSource
  distribution: ScoreDistribution
  score: ScoreDescription
  entries: number
  bytes: number
}
export type OrbitView = { rotation: Rotation; zoom: number; center: Vec3 }

export type SurfaceCursor = { x: number; y: number } | null
export type LockedLoupe = {
  rx: number
  ry: number
  radiusCss: number
  zoom: number
  dirty: boolean
  matrix?: Float32Array
} | null
export type SurfaceCameraHistory = { camera: SolarFrame; time: number; flying: boolean }
export type SurfaceScoreStyle = ReturnType<typeof resolveScoreStyle>
export type SurfaceDeviceLease = ReturnType<ReturnType<typeof createSurfaceDevicePool>>
export type SurfaceCallbacks = {
  onPick: (selection: Selection | null, score: number | null) => void
  onError: (error: Error) => void
  onStatus: (status: string) => void
}
