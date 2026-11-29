import type { WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { solarPosition } from './sun.ts'
import { HIGHLIGHT_FULL, HIGHLIGHT_START, resolveScoreStyle, ScoreDistribution, type ColorMode } from './score-style.ts'
import {
  LOUPE_TEXTURE_SIZE,
  PostProcess,
  type LoupeOverlay,
  type PostMarkers,
  type MarkerUniform,
  type TileRect,
} from './postprocess.ts'
import { cameraChanged, motionBlurUniforms } from './motion-blur.ts'
import { loadSrgbMipmappedTexture, raceAbort, shaderModule, uploadBuffer, writeTextureChunkedAsync } from './gpu.ts'
import { getPipelineCompileQueue, type DeferredPipeline } from './pipeline-queue.ts'
import { surfaceShader } from './surface-shader.ts'
import { getSharedTerrainNormals } from './terrain-normals.ts'
import {
  cameraBasis,
  cameraMatrix,
  createMesh,
  dragGlobeRotation,
  EARTH_AXIS,
  ease,
  EQUAL_EARTH_HALF_HEIGHT,
  EQUAL_EARTH_HALF_WIDTH,
  equalEarthProject,
  FOV,
  grabCenter,
  orbitRotation,
  surfacePoint,
  SurfacePicker,
  type Camera,
  type Rotation,
  type Selection,
  type Vec3,
} from './geometry.ts'
import { createPatchMesh, EARTH_INSTANCE_FLOATS, EarthQuadtree, MAX_PATCH_INSTANCES } from './quadtreeLod.ts'
import { contourDetail } from './contours.ts'
import { MISSING, SIZE, worldTiles } from './world-grid.ts'
import { elevationAt, elevationPyramid, packRg32FloatLevels, type Terrain } from './terrain.ts'
import { buildRg32FloatTerrainTextureGpu } from './terrain-gpu-mips.ts'
import { loadPreparedTerrain, type PreparedTerrain } from './terrain-loader.ts'
import type { EarthScore, ScoreLayout } from '../earth-score/index.ts'
import {
  createScoreTextures,
  destroyScoreTextures,
  prepareComputedScores,
  readComputedScore,
  scoreMipCount,
  scoreTexturesMatch,
  writeScoreLookup,
  type ScoreTextures,
} from './computed-scores.ts'
import type { SolarBodies, SolarCamera, SolarFocus, SolarFrame, SourceBody } from '../workspace/solarCamera.ts'
import type { SolarScene, SourcePoint } from '../workspace/solarScene.ts'
import { createSurfaceDevicePool } from './surface-device.ts'
import type { TerrainLoader } from '../workspace/earthWorkspaceResources.ts'
import { EARTH_TILE_BASE_COLS, EARTH_TILE_BASE_ROWS, EarthTileCache } from './earth-tiles.ts'
import { VIRTUAL_TILE_GUTTER, VIRTUAL_TILE_INNER, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

type Options = {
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
type ScoreDescription = { name: string; description: string }
type SolarSettings = {
  createScene: typeof SolarScene.create
  assetUrl: WorkspaceAssets['url']
  loadTerrain?: TerrainLoader
  onSourcePick: (body: SourceBody, point: SourcePoint) => void
}
type SurfaceAssets = WorkspaceAssets['url']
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
type RendererSettings = {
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
type SurfaceUniformParams = {
  matrix: Float32Array
  anchors: readonly number[]
  cutoff: number
  contrast: number
  topRange: number
  emission: number
  contextFloor: number
  contextOpacity: number
  minimumScore: number
  highlightOpacity: number
  morph: number
  relief: number
  bestScore: number
  scoreMipCount: number
  landContourInterval: number
  depthContourInterval: number
  contourOpacity: number
  pixelRatio: number
  contourDetail: readonly [number, number]
  hdr: boolean
  autoPalette: boolean
  showGrid: boolean
  preservePeaks: boolean
  showImagery: boolean
  terrainReady: boolean
  nativeDepth: boolean
  earthReady: boolean
  earthTilesReady: number
  poleHeights: readonly [number, number]
  meshRelief: number
  lonShift?: number
  sunDirection: readonly [number, number, number]
  eyePos: readonly [number, number, number]
  smallView?: Float32Array
}

function writeSurfaceUniforms(out: Float32Array, p: SurfaceUniformParams) {
  out.set(p.matrix, 0)
  out.set(p.anchors, 16)
  out[20] = p.cutoff
  out[21] = p.contrast
  out[22] = p.topRange
  out[23] = p.emission
  out[24] = p.contextFloor
  out[25] = p.contextOpacity
  out[26] = p.minimumScore
  out[27] = p.highlightOpacity
  out[28] = p.morph
  out[29] = p.relief
  out[30] = p.bestScore
  out[31] = p.scoreMipCount
  out[32] = p.landContourInterval
  out[33] = p.depthContourInterval
  out[34] = p.contourOpacity
  out[35] = p.pixelRatio
  out[36] = p.contourDetail[0]
  out[37] = p.contourDetail[1]
  out[38] = 0
  out[39] = Number(p.hdr)
  out[40] = Number(p.autoPalette)
  out[41] = Number(p.showGrid)
  out[42] = Number(p.preservePeaks)
  out[43] = Number(p.showImagery)
  out[44] = Number(p.terrainReady)
  out[45] = Number(p.nativeDepth)
  out[46] = Number(p.earthReady)
  out[47] = Number(p.earthTilesReady)
  out[48] = p.poleHeights[0]
  out[49] = p.poleHeights[1]
  out[50] = p.meshRelief
  out[51] = p.lonShift ?? 0
  out[52] = p.sunDirection[0]
  out[53] = p.sunDirection[1]
  out[54] = p.sunDirection[2]
  out[55] = 0
  out[56] = p.eyePos[0]
  out[57] = p.eyePos[1]
  out[58] = p.eyePos[2]
  out[59] = 0
  if (p.smallView) out.set(p.smallView, 60)
  else out.fill(0, 60, 76)
}

type ComputedSource = { layout: ScoreLayout; bestAddress: number | null }
type SavedScoreSlot = {
  textures: ScoreTextures
  computed: ComputedSource
  distribution: ScoreDistribution
  score: ScoreDescription
  entries: number
  bytes: number
}
type OrbitView = { rotation: Rotation; zoom: number; center: Vec3 }
type SurfacePipelines = {
  layout: GPUBindGroupLayout
  surface: GPURenderPipeline
  surfaceSmall: DeferredPipeline
  annotation: DeferredPipeline
  annotationSmall: DeferredPipeline
  coverage: DeferredPipeline
  coverageSmall: DeferredPipeline
}
type SharedMeshGpu = {
  vertexBuffer: GPUBuffer
  indexBuffer: GPUBuffer
  geographicSampler: GPUSampler
}
type DeviceSurfaceCache = {
  controller: AbortController
  pipelines: Map<string, Promise<SurfacePipelines>>
  mesh?: SharedMeshGpu
  earthTiles?: EarthTileCache
  terrains: WeakMap<object, Promise<GPUTexture>>
  earthTextures: Map<string, Promise<GPUTexture>>
  createdTextures: GPUTexture[]
}

const tileCount = worldTiles().length
let sharedMesh: ReturnType<typeof createMesh> | null = null
function getSharedMesh() {
  return (sharedMesh ??= createMesh())
}
const sharedPatchMesh = createPatchMesh()
const earthQuadtrees = new WeakMap<Terrain, EarthQuadtree>()
function getEarthQuadtree(terrain: Terrain): EarthQuadtree {
  let tree = earthQuadtrees.get(terrain)
  if (!tree) {
    tree = EarthQuadtree.fromTerrain(terrain)
    earthQuadtrees.set(terrain, tree)
  }
  return tree
}
const surfaceCache = new WeakMap<GPUDevice, DeviceSurfaceCache>()
function settleTile(width: number, height: number, index: number): TileRect {
  // Split on even coordinates so every 2x2 derivative quad lies strictly inside one tile.
  const midX = (width >> 1) & ~1
  const midY = (height >> 1) & ~1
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

function getSurfaceCache(device: GPUDevice): DeviceSurfaceCache {
  let entry = surfaceCache.get(device)
  if (!entry) {
    const controller = new AbortController()
    const createdTextures: GPUTexture[] = []
    entry = { controller, pipelines: new Map(), terrains: new WeakMap(), earthTextures: new Map(), createdTextures }
    surfaceCache.set(device, entry)
    void device.lost.then(() => {
      controller.abort()
      entry!.mesh?.vertexBuffer.destroy()
      entry!.mesh?.indexBuffer.destroy()
      entry!.earthTiles?.destroy()
      for (const texture of createdTextures) texture.destroy()
      createdTextures.length = 0
      surfaceCache.delete(device)
    })
  }
  return entry
}

// Unified 8192x4096 Sentinel-2 L0 + Blue Marble ocean orbital Earth texture baked to match
// surface.wgsl's calibrateS2() curve so orbit -> 61 m uses a single dataset, season, and palette.
const EARTH_SENTINEL2_ORBITAL_URL =
  'https://earth-connect-assets.pages.dev/assets/textures/earth-sentinel2-3c9c39f42ba523d3f8fd26240ca9b629fc0e4508737012c0e611fe1917c90c54.webp'

async function buildEarthTexture(
  device: GPUDevice,
  cache: DeviceSurfaceCache,
  url: string,
  maxWidth?: number,
): Promise<GPUTexture> {
  const texture = await loadSrgbMipmappedTexture(device, url, cache.controller.signal, {
    label: 'Earth Sentinel-2 orbital imagery',
    mipLabel: 'Earth imagery mipmaps',
    downloadErrorMessage: 'Could not load the Earth background. Reload to retry.',
    maxWidth,
  })
  cache.createdTextures.push(texture)
  return texture
}

function loadSharedEarthTexture(
  device: GPUDevice,
  url: string,
  signal: AbortSignal,
  maxWidth?: number,
): Promise<GPUTexture> {
  signal.throwIfAborted()
  const cache = getSurfaceCache(device)
  const key = maxWidth ? `${url}@${maxWidth}` : url
  let pending = cache.earthTextures.get(key)
  if (!pending) {
    pending = buildEarthTexture(device, cache, url, maxWidth)
    cache.earthTextures.set(key, pending)
    void pending.catch(() => {
      if (cache.earthTextures.get(key) === pending) cache.earthTextures.delete(key)
    })
  }
  return raceAbort(pending, signal)
}

function loadSharedTerrainTexture(
  device: GPUDevice,
  terrain: Terrain,
  prepared: PreparedTerrain<'rg32float'> | null,
  signal: AbortSignal,
): Promise<GPUTexture> {
  signal.throwIfAborted()
  const cache = getSurfaceCache(device)
  let pending = cache.terrains.get(terrain)
  if (!pending) {
    pending = (async () => {
      if (!prepared?.levels && (terrain.stride ?? 4) === 4) {
        const texture = await buildRg32FloatTerrainTextureGpu(device, terrain, cache.controller.signal)
        cache.createdTextures.push(texture)
        return texture
      }
      const levels = prepared?.levels ?? packRg32FloatLevels(elevationPyramid(terrain))
      const first = levels[0]
      const texture = device.createTexture({
        label: 'Numeric elevation and coast distance',
        size: [first.width, first.height],
        mipLevelCount: levels.length,
        format: 'rg32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      })
      try {
        for (const [index, level] of levels.entries()) {
          await writeTextureChunkedAsync(
            device.queue,
            texture,
            index,
            level.data,
            level.width,
            level.height,
            8,
            cache.controller.signal,
          )
        }
        cache.createdTextures.push(texture)
        // Drop the ~85 MiB float32 mip pyramid from CPU RAM once uploaded to the GPU.
        if (prepared) prepared.levels = null
        return texture
      } catch (error) {
        texture.destroy()
        throw error
      }
    })()
    cache.terrains.set(terrain, pending)
    void pending.catch(() => {
      if (cache.terrains.get(terrain) === pending) cache.terrains.delete(terrain)
    })
  }
  return raceAbort(pending, signal)
}

function getSurfacePipelines(
  device: GPUDevice,
  banks: number,
  bankSize: number,
  filterable: boolean,
  reverseDepth: boolean,
): Promise<SurfacePipelines> {
  const cache = getSurfaceCache(device)
  const key = `${banks}:${bankSize}:${filterable}:${reverseDepth}`
  let pending = cache.pipelines.get(key)
  if (!pending) {
    pending = compileSurfacePipelines(device, banks, bankSize, filterable, reverseDepth)
    cache.pipelines.set(key, pending)
    void pending.catch(() => {
      if (cache.pipelines.get(key) === pending) cache.pipelines.delete(key)
    })
  }
  return pending
}

function createSurfaceBindLayout(device: GPUDevice, banks: number, filterable: boolean) {
  const vf = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT
  return device.createBindGroupLayout({
    label: 'Surface resources',
    entries: [
      { binding: 0, visibility: vf, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: vf, texture: { sampleType: filterable ? 'float' : 'unfilterable-float' } },
      { binding: 4, visibility: vf, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ...Array.from({ length: banks }, (_, i) => ({
        binding: 6 + i,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'uint' as const, viewDimension: '2d-array' as const },
      })),
      { binding: 6 + banks, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint' } },
      {
        binding: 7 + banks,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      },
      { binding: 8 + banks, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      {
        binding: 9 + banks,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      },
      { binding: 10 + banks, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    ],
  })
}

function surfacePipelineDescriptors(layout: GPUPipelineLayout, module: GPUShaderModule, reverseDepth: boolean) {
  const pipeline = (
    label: string,
    entryPoint: string,
    targets: GPUColorTargetState[],
    count = 1,
    vertexEntry = 'surfaceVertex',
    depthWriteEnabled = true,
    constants?: Record<string, number>,
  ): GPURenderPipelineDescriptor => ({
    label,
    layout,
    vertex: {
      module,
      entryPoint: vertexEntry,
      buffers: [
        {
          arrayStride: 12,
          stepMode: 'vertex',
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        },
        {
          arrayStride: EARTH_INSTANCE_FLOATS * 4,
          stepMode: 'instance',
          attributes: [
            { shaderLocation: 1, offset: 0, format: 'float32x2' },
            { shaderLocation: 2, offset: 8, format: 'float32x2' },
            { shaderLocation: 3, offset: 16, format: 'float32' },
            { shaderLocation: 4, offset: 20, format: 'float32' },
          ],
        },
      ],
    },
    fragment: { module, entryPoint, targets, constants },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: {
      format: reverseDepth ? 'depth32float' : 'depth24plus',
      depthWriteEnabled,
      depthCompare: reverseDepth ? 'greater' : 'less',
    },
    multisample: { count },
  })
  const smallPipeline = (
    label: string,
    entryPoint: string,
    targets: GPUColorTargetState[],
    constants?: Record<string, number>,
  ): GPURenderPipelineDescriptor => ({
    label,
    layout,
    vertex: { module, entryPoint: 'smallSurfaceVertex' },
    fragment: { module, entryPoint, targets, constants },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: {
      format: reverseDepth ? 'depth32float' : 'depth24plus',
      depthWriteEnabled: true,
      depthCompare: reverseDepth ? 'greater' : 'less',
    },
    multisample: { count: 4 },
  })
  return { pipeline, smallPipeline }
}

async function compileSurfacePipelines(
  device: GPUDevice,
  banks: number,
  bankSize: number,
  filterable: boolean,
  reverseDepth: boolean,
): Promise<SurfacePipelines> {
  const bindLayout = createSurfaceBindLayout(device, banks, filterable)
  const module = await shaderModule(device, 'Earth surface WGSL', surfaceShader(banks, filterable))
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindLayout] })
  const surfaceConstants = {
    TILE_SIZE: SIZE,
    BANK_SIZE: bankSize,
    HIGHLIGHT_START,
    HIGHLIGHT_FULL,
    VIRTUAL_TILE_SIZE,
    VIRTUAL_TILE_INNER,
    VIRTUAL_TILE_GUTTER,
    EARTH_TILE_BASE_COLS,
    EARTH_TILE_BASE_ROWS,
  }
  const coverageConstants = { TILE_SIZE: SIZE, BANK_SIZE: bankSize }
  const { pipeline, smallPipeline } = surfacePipelineDescriptors(layout, module, reverseDepth)
  const surface = await device.createRenderPipelineAsync(
    pipeline(
      '4x MSAA Earth surface',
      'surfaceFragment',
      [{ format: 'rgba16float' }],
      4,
      'surfaceVertex',
      true,
      surfaceConstants,
    ),
  )
  const compileQueue = getPipelineCompileQueue(device)
  return {
    layout: bindLayout,
    surface,
    annotation: compileQueue.register(20, () =>
      pipeline('Geographic annotations', 'annotationFragment', [{ format: 'rgba16float' }], 4, 'annotationVertex'),
    ),
    surfaceSmall: compileQueue.register(40, () =>
      smallPipeline(
        '4x MSAA Earth small per-sample ellipsoid',
        'smallSurfaceFragment',
        [{ format: 'rgba16float' }],
        surfaceConstants,
      ),
    ),
    annotationSmall: compileQueue.register(60, () =>
      smallPipeline('4x MSAA Earth small per-sample annotations', 'smallAnnotationFragment', [
        { format: 'rgba16float' },
      ]),
    ),
    coverage: compileQueue.register(80, () =>
      pipeline(
        'Geographic annotations with coverage',
        'coverageAnnotationFragment',
        [{ format: 'rgba16float' }, { format: 'rg8unorm' }],
        4,
        'annotationVertex',
        true,
        coverageConstants,
      ),
    ),
    coverageSmall: compileQueue.register(81, () =>
      smallPipeline(
        '4x MSAA Earth small per-sample annotations with coverage',
        'smallCoverageAnnotationFragment',
        [{ format: 'rgba16float' }, { format: 'rg8unorm' }],
        coverageConstants,
      ),
    ),
  }
}

function getSharedMeshGpu(device: GPUDevice): SharedMeshGpu {
  const cache = getSurfaceCache(device)
  if (!cache.mesh) {
    cache.mesh = {
      vertexBuffer: uploadBuffer(
        device,
        'Earth quadtree patch vertices',
        sharedPatchMesh.vertices,
        GPUBufferUsage.VERTEX,
      ),
      indexBuffer: uploadBuffer(device, 'Earth quadtree patch indices', sharedPatchMesh.indices, GPUBufferUsage.INDEX),
      geographicSampler: device.createSampler({
        addressModeU: 'repeat',
        addressModeV: 'clamp-to-edge',
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        maxAnisotropy: 4,
      }),
    }
  }
  return cache.mesh
}

type FrameDimensions = ReturnType<SurfaceRenderer['configureFrame']>
type FrameView = ReturnType<SurfaceRenderer['updateFrameView']>
type FrameResolution = ReturnType<SurfaceRenderer['planResolution']>
type RenderFrameEarth = ReturnType<SurfaceRenderer['planEarthGeometry']>
type FrameInteraction = ReturnType<SurfaceRenderer['planInteraction']>
type SurfaceUniformBase = Omit<SurfaceUniformParams, 'matrix' | 'pixelRatio' | 'contourDetail' | 'smallView'>
type RenderFrame = ReturnType<SurfaceRenderer['planFrame']>
type FrameBuilds = ReturnType<PostProcess['finish']>

export class SurfaceRenderer {
  private device!: GPUDevice
  private deviceLease?: ReturnType<ReturnType<typeof createSurfaceDevicePool>>
  private deviceErrors?: AbortController
  private context!: GPUCanvasContext
  private format: GPUTextureFormat = 'bgra8unorm'
  private pipelines: SurfacePipelines | null = null
  private layout!: GPUBindGroupLayout
  private bindings!: GPUBindGroup
  private loupeUniform!: GPUBuffer
  private loupeBindings!: GPUBindGroup
  private loupeUniformValues = new Float32Array(76)
  private uniformBuffer!: GPUBuffer
  private uniformValues = new Float32Array(76)
  private shiftDown = false
  private loupeZoom: number | null = null
  private lockedLoupe: {
    rx: number
    ry: number
    radiusCss: number
    zoom: number
    dirty: boolean
    matrix?: Float32Array
  } | null = null
  private peakLoupeState: {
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
  private readonly sun = solarPosition(new Date(performance.timeOrigin))
  private post!: PostProcess
  private cursor: { x: number; y: number } | null = null
  private scoreMap: ScoreTextures | null = null
  private spareScoreMap: ScoreTextures | null = null
  private readonly scoreSlots = new Map<string, SavedScoreSlot>()
  private activeScoreSlot: string | null = null
  private bankSize = 256
  private earthTexture!: GPUTexture
  private earthOwned = true
  private earthReady = false
  private terrainGpuReady = false
  private earthImageUrl: string | null = null
  private earthImageRequested = false
  private phase: RenderPhase = 'live'
  private terrainReadyWaiters = new Set<() => void>()
  private frameWaiters = new Set<() => void>()
  private assets?: SurfaceAssets
  private earthTiles?: EarthTileCache
  private unsubscribeEarthTiles?: () => void
  private terrainTexture!: GPUTexture
  private terrainOwned = true
  private terrainNormalsTexture!: GPUTexture
  private terrainNormalsOwned = true
  private terrainRequest = new AbortController()
  private terrain: Terrain | null = null
  private poleHeights: [number, number] = [0, 0]
  private preparedTerrain: PreparedTerrain<'rg32float'> | null = null
  private vertexBuffer!: GPUBuffer
  private indexBuffer!: GPUBuffer
  private patchInstanceBuffer!: GPUBuffer
  private loupePatchInstanceBuffer!: GPUBuffer
  private readonly patchInstances = new Float32Array(MAX_PATCH_INSTANCES * EARTH_INSTANCE_FLOATS)
  private readonly loupePatchInstances = new Float32Array(MAX_PATCH_INSTANCES * EARTH_INSTANCE_FLOATS)
  private earthQuadtree = EarthQuadtree.createFlat()
  private earthPatchCount = 0
  private scoreRevision = 0
  private tilesFading = false
  private heroBackdrop: {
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
  private geographicSampler!: GPUSampler
  private picker: SurfacePicker | null = null
  private terrainHeight = (longitude: number, latitude: number) =>
    Math.abs(latitude) === Math.PI / 2
      ? this.poleHeights[latitude > 0 ? 1 : 0]
      : elevationAt(this.terrain!, longitude, latitude)
  private computed: ComputedSource | null = null
  private pendingComputed: AbortController | null = null
  private distribution: ScoreDistribution | null = null
  private frame = 0
  private overlayDirty = false
  private displayDirty = false
  private annotationsDirty = false
  private annotationsStale = true
  private dirty = false
  private settlePass = -1
  private lastStandaloneCamera?: { distance: number; rotation: Rotation; center: [number, number, number] }
  private rendering = false
  private pendingMove: { id: number; x: number; y: number } | null = null
  private lost = true
  private destroyed = false
  private observer: ResizeObserver
  private pointers = new Map<number, { x: number; y: number }>()
  private gesture: { startX: number; startY: number; moved: boolean } | null = null
  private selected: Selection | null = null
  private grab: { position: Vec3 | null; camera: Camera; x: number; y: number } | null = null
  private center: Vec3 = [0, 0, 0]
  private rotation: Rotation = orbitRotation([0, 0, 0, 1], 0, 0.1)
  private zoom = 1
  private globeView: { rotation: Rotation; zoom: number } | null = null
  private solar?: SolarScene
  private solarCamera?: SolarCamera
  private pendingSolarProjection?: 'globe' | 'plane'
  private hasSolarLabels = false
  private solarFocus: SolarFocus = 'earth'
  private readonly sourcePoints: Partial<Record<SourceBody, SourcePoint>> = {}
  private readonly solarViews = new Map<SolarFocus, OrbitView>()
  private cameraHistory?: { camera: SolarFrame; time: number; flying: boolean }
  private readonly reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
  private readonly heroStartedAt = performance.now()
  private heroPaused = false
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

  private style = resolveScoreStyle(null, this.options)
  get matchingScoreCount() {
    return this.distribution?.atLeast(this.options.minimumScore) ?? 0
  }
  /** Load and dispatch Earth Score on this exact device. Device recovery replaces it. */
  get computeDevice(): GPUDevice | null {
    return this.lost || this.destroyed ? null : this.device
  }
  get solarScene(): SolarScene | undefined {
    return this.solar
  }
  get bestScoreLocation(): { latitude: number; longitude: number; score: number } | null {
    if (!this.computed || !this.distribution?.valid || this.computed.bestAddress === null) return null
    const center = this.computed.layout.locate(this.computed.bestAddress)?.center
    return center ? { latitude: center.latitude, longitude: center.longitude, score: this.distribution.best } : null
  }
  setHeroBodies(bodies: SolarBodies) {
    if (!this.heroStage) return
    this.heroStage.bodies = bodies
    this.heroBackdrop = null
    this.solar?.setBodies(bodies)
    this.invalidate(false)
  }
  setPaused(paused: boolean) {
    this.heroPaused = paused
    if (!paused && this.phase === 'live' && !this.destroyed && !this.lost) {
      if (this.heroStage?.animate) this.invalidate(false)
      else if (this.peakLoupe && this.peakLoupeState) {
        this.peakLoupeState.lastTime = performance.now()
        this.invalidateOverlay()
      }
    }
  }
  setPhase(phase: RenderPhase) {
    if (this.phase === phase) return
    this.phase = phase
    if (phase === 'prepare') this.tilesFading = false
    if (phase !== 'prepare' && !this.destroyed && !this.lost) this.invalidate(false)
  }
  waitForTerrainReady(signal?: AbortSignal): Promise<void> {
    if (this.terrainGpuReady) return Promise.resolve()
    let waiter!: () => void
    const pending = new Promise<void>(resolve => {
      waiter = resolve
      this.terrainReadyWaiters.add(resolve)
    })
    return raceAbort(pending, signal).finally(() => this.terrainReadyWaiters.delete(waiter))
  }
  /** Transition out of `prepare`, render one settled frame, and await its GPU queue fence. */
  async settleFrame(signal?: AbortSignal): Promise<void> {
    signal?.throwIfAborted()
    if (this.destroyed || this.lost) return
    if (this.phase === 'prepare') this.phase = 'settle'
    let waiter!: () => void
    const submitted = new Promise<void>(resolve => {
      waiter = resolve
      this.frameWaiters.add(resolve)
    })
    this.invalidate(false)
    await raceAbort(submitted, signal).finally(() => this.frameWaiters.delete(waiter))
    signal?.throwIfAborted()
    if (this.destroyed || this.lost) return
    await raceAbort(this.device.queue.onSubmittedWorkDone(), signal)
  }
  invalidateHeroFrame() {
    if (!this.heroStage || this.destroyed || this.lost) return
    this.invalidate(false)
  }

  private constructor(
    private canvas: HTMLCanvasElement,
    private onPick: (selection: Selection | null, score: number | null) => void,
    private onError: (error: Error) => void,
    private onStatus: (status: string) => void,
    private transparent: boolean,
    private solarSettings?: SolarSettings,
    private acquireDevice = createSurfaceDevicePool(),
    assets?: SurfaceAssets,
    private onDevice?: RendererSettings['onDevice'],
    loadTerrain?: TerrainLoader,
    private heroStage?: HeroStage,
    private peakLoupe = false,
    initialProjection?: 'globe' | 'plane',
    initialOptions?: Partial<Options>,
    initialPhase: RenderPhase = 'live',
  ) {
    if (heroStage?.options) Object.assign(this.options, heroStage.options)
    if (initialOptions) Object.assign(this.options, initialOptions)
    this.phase = initialPhase
    this.style = resolveScoreStyle(null, this.options)
    if (initialProjection === 'plane') {
      this.options.morph = 0
      this.rotation = [0, 0, 0, 1]
      this.zoom = 1
      this.center = [0, 0, 0]
    }
    const context = canvas.getContext('webgpu')
    if (!context) throw new Error('Could not create the WebGPU surface.')
    this.context = context
    const { signal } = this.terrainRequest
    const assetError = (error: unknown) => {
      if (!signal.aborted) this.onError(error instanceof Error ? error : new Error(String(error)))
    }
    this.assets = assets
    const terrain = assets
      ? loadTerrain
        ? loadTerrain('textures/earth-terrain.bin', 'rg32float', s => assets('textures/earth-terrain.bin', s), signal)
        : assets('textures/earth-terrain.bin', signal).then(url => loadPreparedTerrain(url, 'rg32float', signal))
      : loadPreparedTerrain(`${import.meta.env.BASE_URL}textures/earth-terrain.bin`, 'rg32float', signal)
    // Skip decoding the 8K Blue Marble texture when the hero disables Earth imagery.
    if (!this.heroStage || this.options.imagery) this.requestEarthImage()
    void terrain
      .then(prepared => {
        if (this.destroyed) return
        this.terrain = prepared.terrain
        this.earthQuadtree = getEarthQuadtree(prepared.terrain)
        this.poleHeights = prepared.poles
        this.preparedTerrain = prepared
        if (!this.lost) this.uploadTerrain()
        this.syncPeakLoupeTarget()
        this.invalidate()
      })
      .catch(assetError)
    this.observer = new ResizeObserver(() => {
      if (this.lost || this.destroyed) return
      if (!canvas.clientWidth || !canvas.clientHeight) {
        this.post.suspend()
        this.cameraHistory = undefined
        canvas.width = canvas.height = 1
        return
      }
      this.invalidate()
    })
    this.observer.observe(canvas)
    if (!this.heroStage && !this.peakLoupe) {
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
    } else if (this.heroStage) {
      document.addEventListener('visibilitychange', this.onVisibilityChange)
    }
    this.invalidate()
  }

  private requestEarthImage() {
    if (this.earthImageRequested) return
    this.earthImageRequested = true
    this.earthImageUrl = EARTH_SENTINEL2_ORBITAL_URL
    if (!this.destroyed && !this.lost) this.startEarthUpload(EARTH_SENTINEL2_ORBITAL_URL)
  }

  private onVisibilityChange = () => {
    if (
      !document.hidden &&
      this.heroStage?.animate &&
      this.phase === 'live' &&
      !this.heroPaused &&
      !this.destroyed &&
      !this.lost
    ) {
      this.invalidate(false)
    }
  }

  static async create(
    canvas: HTMLCanvasElement,
    onPick: (selection: Selection | null, score: number | null) => void,
    onError: (error: Error) => void,
    onStatus: (status: string) => void,
    {
      transparent = false,
      signal,
      initialView,
      solar,
      acquireDevice,
      assets,
      loadTerrain,
      onDevice,
      hero,
      peakLoupe,
      initialProjection,
      initialOptions,
      initialPhase,
    }: RendererSettings = {},
  ) {
    signal?.throwIfAborted()
    const renderer = new SurfaceRenderer(
      canvas,
      onPick,
      onError,
      onStatus,
      transparent,
      solar,
      acquireDevice,
      assets,
      onDevice,
      loadTerrain,
      hero,
      peakLoupe,
      initialProjection,
      initialOptions,
      initialPhase,
    )
    if (initialView)
      renderer.rotation = viewRotation((initialView.longitude * Math.PI) / 180, (initialView.latitude * Math.PI) / 180)
    const cancel = () => renderer.destroy()
    signal?.addEventListener('abort', cancel, { once: true })
    try {
      await renderer.initialize()
      signal?.throwIfAborted()
      return renderer
    } catch (error) {
      renderer.destroy()
      throw error
    } finally {
      signal?.removeEventListener('abort', cancel)
    }
  }

  private async initialize(restoreScores = false) {
    const lease = (this.deviceLease = this.acquireDevice())
    const { adapter, device } = await lease.ready
    if (this.destroyed || this.deviceLease !== lease) return
    const filterable = device.features.has('float32-filterable')
    this.writeAdapterTelemetry(adapter.info)
    this.device = device
    this.observeDeviceLoss(device, lease, restoreScores)
    this.format = navigator.gpu.getPreferredCanvasFormat()
    this.context.configure({ device, format: this.format, alphaMode: this.transparent ? 'premultiplied' : 'opaque' })
    this.onDevice?.(device)
    this.bankSize = Math.min(256, device.limits.maxTextureArrayLayers)
    const banks = Math.ceil(tileCount / this.bankSize)
    const reverseDepth = Boolean(this.solarSettings)
    const post = new PostProcess(device, this.format, this.transparent, reverseDepth)
    this.post = post
    const [pipelines, solar] = await Promise.all([
      getSurfacePipelines(device, banks, this.bankSize, filterable, reverseDepth),
      this.createSolarScene(device),
      post.initialize(),
    ])
    if (this.destroyed || this.device !== device) {
      solar?.destroy()
      return
    }
    this.layout = pipelines.layout
    this.pipelines = pipelines
    if (solar) {
      this.solar = solar
      this.solarCamera = solar.camera
    }
    const sunlight = this.solar?.sunlight('earth') as Vec3 | undefined
    if (this.destroyed || this.device !== device) return
    this.createSurfaceResources(device, banks)
    this.writeDeviceTelemetry(sunlight, filterable)
    this.bindResources()
    this.finishInitialization(restoreScores)
  }

  private finishInitialization(restoreScores: boolean) {
    this.lost = false
    if (this.terrain) this.uploadTerrain()
    if (this.earthImageUrl) this.startEarthUpload(this.earthImageUrl)
    this.canvas.dispatchEvent(new Event('computedevicechange'))
    if (!this.heroStage && !this.peakLoupe) this.canvas.classList.add('custom-cursor')
    if (restoreScores && !this.distribution) {
      this.onStatus('WebGPU recovered. Run the live query again to restore the score map.')
    }
    this.invalidate()
  }

  private writeAdapterTelemetry(adapterInfo: GPUAdapterInfo) {
    this.canvas.dataset.adapter = [
      adapterInfo?.vendor,
      adapterInfo?.architecture,
      adapterInfo?.device,
      adapterInfo?.description,
    ]
      .filter(Boolean)
      .join(' · ')
  }

  private observeDeviceLoss(
    device: GPUDevice,
    lease: NonNullable<SurfaceRenderer['deviceLease']>,
    restoreScores: boolean,
  ) {
    const deviceErrors = (this.deviceErrors = new AbortController())
    device.addEventListener(
      'uncapturederror',
      event => {
        if (!this.destroyed && this.device === device) this.onError(new Error(`WebGPU: ${event.error.message}`))
      },
      { signal: deviceErrors.signal },
    )
    lease.onLost(info => {
      if (this.destroyed || this.device !== device) return
      deviceErrors.abort()
      lease.release()
      this.lost = true
      this.pendingComputed?.abort(new Error(`The WebGPU device was reset: ${info.message || info.reason}`))
      this.canvas.dataset.ready = 'false'
      delete this.canvas.dataset.frameSource
      this.canvas.classList.remove('custom-cursor')
      cancelAnimationFrame(this.frame)
      this.frame = 0
      this.releaseGpuResources()
      const hadComputedScores = Boolean(this.computed)
      if (hadComputedScores) this.clearComputedScores()
      this.canvas.dispatchEvent(new Event('computedevicechange'))
      void this.initialize(hadComputedScores || restoreScores).catch(error => {
        if (!this.destroyed) this.onError(error instanceof Error ? error : new Error(String(error)))
      })
    })
  }

  private createSolarScene(device: GPUDevice) {
    return this.solarSettings
      ? this.solarSettings.createScene(
          device,
          new Date(this.sun.timestamp),
          () => this.invalidate(),
          this.onError,
          this.solarCamera,
          this.solarSettings.assetUrl,
          this.solarSettings.loadTerrain,
          this.heroStage
            ? { bodies: this.heroStage.bodies, eagerTerrain: true, albedoMaxWidths: { moon: 4096, mars: 4096 } }
            : undefined,
        )
      : Promise.resolve(undefined)
  }

  private createSurfaceResources(device: GPUDevice, banks: number) {
    this.uniformBuffer = device.createBuffer({
      label: 'Surface parameters',
      size: this.uniformValues.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.loupeUniform = device.createBuffer({
      label: 'Optical loupe surface parameters',
      size: this.uniformValues.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.patchInstanceBuffer = device.createBuffer({
      label: 'Earth quadtree patch instances',
      size: this.patchInstances.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.loupePatchInstanceBuffer = device.createBuffer({
      label: 'Earth loupe quadtree patch instances',
      size: this.loupePatchInstances.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    const sharedGpu = getSharedMeshGpu(device)
    this.vertexBuffer = sharedGpu.vertexBuffer
    this.indexBuffer = sharedGpu.indexBuffer
    this.geographicSampler = sharedGpu.geographicSampler
    this.scoreMap = createScoreTextures(device, this.bankSize, banks, 0)
    writeScoreLookup(device, this.scoreMap, new Uint16Array(36 * 18).fill(MISSING))
    this.earthTexture = device.createTexture({
      label: 'Earth imagery placeholder',
      size: [1, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    this.earthOwned = true
    device.queue.writeTexture({ texture: this.earthTexture }, new Uint8Array([18, 30, 42, 255]), {}, [1, 1])
    const surfaceDeviceCache = getSurfaceCache(device)
    const earthTiles = (surfaceDeviceCache.earthTiles ??= new EarthTileCache(device))
    this.earthTiles = earthTiles
    this.unsubscribeEarthTiles = earthTiles.subscribe(
      () => {
        if (!this.destroyed && !this.lost) this.invalidate(false)
      },
      () => {
        if (!this.destroyed && !this.lost) {
          this.bindResources()
          this.invalidate(false)
        }
      },
    )
    earthTiles.attachPacks()
    this.terrainTexture = device.createTexture({
      label: 'Terrain placeholder',
      size: [1, 1],
      format: 'rg32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    this.terrainOwned = true
    device.queue.writeTexture({ texture: this.terrainTexture }, new Float32Array([0, 32]), {}, [1, 1])
    this.terrainNormalsTexture = device.createTexture({
      label: 'Terrain normals placeholder',
      size: [1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    this.terrainNormalsOwned = true
    device.queue.writeTexture({ texture: this.terrainNormalsTexture }, new Uint8Array([128, 128, 255, 128]), {}, [1, 1])
  }

  private writeDeviceTelemetry(sunlight: Vec3 | undefined, filterable: boolean) {
    this.canvas.dataset.sunTime = this.sun.timestamp
    this.canvas.dataset.sunLatitude = (sunlight ? (Math.asin(sunlight[1]) * 180) / Math.PI : this.sun.latitude).toFixed(
      6,
    )
    this.canvas.dataset.sunLongitude = (
      sunlight ? (Math.atan2(sunlight[0], sunlight[2]) * 180) / Math.PI : this.sun.longitude
    ).toFixed(6)
    this.canvas.dataset.backend = 'webgpu'
    this.canvas.dataset.hdr = 'float16'
    this.canvas.dataset.terrainPrecision = 'float32'
    this.canvas.dataset.terrainFiltering = filterable ? 'hardware' : 'shader'
  }

  private bindResources() {
    const map = this.scoreMap
    const tiles = this.earthTiles
    if (!this.uniformBuffer || !map || !tiles) return
    const banks = map.banks.length
    const sharedEntries: GPUBindGroupEntry[] = [
      { binding: 1, resource: map.lookup.createView() },
      { binding: 2, resource: this.earthTexture.createView() },
      { binding: 3, resource: this.terrainTexture.createView() },
      { binding: 4, resource: this.geographicSampler },
      { binding: 5, resource: this.terrainNormalsTexture.createView() },
      ...map.banks.map((texture, i) => ({
        binding: 6 + i,
        resource: texture.createView({ dimension: '2d-array' }),
      })),
      { binding: 6 + banks, resource: tiles.pageTexture.createView() },
      { binding: 7 + banks, resource: tiles.poolTexture.createView({ dimension: '2d-array' }) },
      { binding: 8 + banks, resource: tiles.sampler },
      { binding: 9 + banks, resource: tiles.normalPoolTexture.createView({ dimension: '2d-array' }) },
      { binding: 10 + banks, resource: { buffer: tiles.slotFadeBuffer } },
    ]
    const bind = (buffer: GPUBuffer) =>
      this.device.createBindGroup({
        label: 'Earth surface bindings',
        layout: this.layout,
        entries: [{ binding: 0, resource: { buffer } }, ...sharedEntries],
      })
    this.bindings = bind(this.uniformBuffer)
    this.loupeBindings = bind(this.loupeUniform)
  }

  private uploadTerrain() {
    const device = this.device
    const terrain = this.terrain!
    const { signal } = this.terrainRequest
    void loadSharedTerrainTexture(device, terrain, this.preparedTerrain, signal)
      .then(async texture => {
        const normals = await raceAbort(getSharedTerrainNormals(device, texture), signal)
        if (this.destroyed || this.lost || this.device !== device || this.terrain !== terrain) return
        if (this.preparedTerrain) this.preparedTerrain.levels = null
        if (this.terrainOwned) this.terrainTexture.destroy()
        if (this.terrainNormalsOwned) this.terrainNormalsTexture.destroy()
        this.terrainTexture = texture
        this.terrainOwned = false
        this.terrainNormalsTexture = normals
        this.terrainNormalsOwned = false
        this.terrainGpuReady = true
        this.heroBackdrop = null
        this.bindResources()
        this.canvas.dataset.terrainReady = 'true'
        for (const resolve of this.terrainReadyWaiters) resolve()
        this.terrainReadyWaiters.clear()
        this.invalidate()
      })
      .catch(error => {
        if (
          !this.destroyed &&
          !this.lost &&
          !signal.aborted &&
          this.device === device &&
          !getSurfaceCache(device).controller.signal.aborted
        ) {
          this.onError(error instanceof Error ? error : new Error(String(error)))
        }
      })
  }

  private startEarthUpload(url: string) {
    const device = this.device
    const { signal } = this.terrainRequest
    void loadSharedEarthTexture(device, url, signal, this.heroStage ? 2048 : undefined)
      .then(texture => {
        if (this.destroyed || this.lost || this.device !== device || this.earthImageUrl !== url) return
        if (this.earthOwned) this.earthTexture.destroy()
        this.earthTexture = texture
        this.earthOwned = false
        this.earthReady = true
        this.bindResources()
        this.canvas.dataset.earthReady = 'true'
        this.invalidate(false)
      })
      .catch(error => {
        if (
          this.destroyed ||
          this.lost ||
          signal.aborted ||
          this.device !== device ||
          getSurfaceCache(device).controller.signal.aborted
        ) {
          return
        }
        if (url === EARTH_SENTINEL2_ORBITAL_URL && !this.assets) {
          const fallbackUrl = `${import.meta.env.BASE_URL}textures/earth-blue-marble.jpg`
          this.earthImageUrl = fallbackUrl
          this.startEarthUpload(fallbackUrl)
          return
        }
        this.onError(error instanceof Error ? error : new Error(String(error)))
      })
  }

  private isSlotOwned(textures: ScoreTextures | null): boolean {
    if (!textures) return false
    for (const slot of this.scoreSlots.values()) {
      if (slot.textures === textures) return true
    }
    return false
  }

  /**
   * Prepare and retain a computed score texture set under a named slot without
   * interrupting the currently displayed score map (unless that slot is active).
   */
  async cacheComputedScores(
    slot: string,
    earth: EarthScore,
    { name, description }: ScoreDescription,
    signal?: AbortSignal,
  ): Promise<{ latitude: number; longitude: number; score: number } | null> {
    signal?.throwIfAborted()
    const device = this.computeDevice
    if (!device) throw new Error('WebGPU is still initializing. Try again shortly.')
    const bankCount = this.scoreMap!.banks.length
    const sites = earth.layout.sites.length
    const existingTextures = this.reusableSlotTextures(slot, bankCount, sites)
    const { textures, histogram, bestAddress, bytes } = await prepareComputedScores(
      device,
      earth,
      this.bankSize,
      bankCount,
      signal,
      existingTextures,
    )
    if (signal?.aborted || this.computeDevice !== device) {
      if (!existingTextures) destroyScoreTextures(textures)
      signal?.throwIfAborted()
      throw new Error('The WebGPU device changed while preparing scores.')
    }
    const previous = this.scoreSlots.get(slot)
    if (previous && previous.textures !== textures && previous.textures !== this.scoreMap) {
      destroyScoreTextures(previous.textures)
    }
    const distribution = new ScoreDistribution(histogram)
    const entry: SavedScoreSlot = {
      textures,
      computed: { layout: earth.layout, bestAddress },
      distribution,
      score: { name, description },
      entries: earth.layout.rows,
      bytes,
    }
    this.scoreSlots.set(slot, entry)
    if (this.activeScoreSlot === slot) this.refreshActiveScoreSlot(entry)
    if (!distribution.valid || bestAddress === null) return null
    const center = earth.layout.locate(bestAddress)?.center
    return center ? { latitude: center.latitude, longitude: center.longitude, score: distribution.best } : null
  }

  private reusableSlotTextures(slot: string, bankCount: number, sites: number) {
    const textures = this.scoreSlots.get(slot)?.textures
    if (textures && textures !== this.scoreMap && scoreTexturesMatch(textures, this.bankSize, bankCount, sites))
      return textures
  }

  private refreshActiveScoreSlot(entry: SavedScoreSlot) {
    const oldMap = this.scoreMap
    this.scoreMap = entry.textures
    this.computed = entry.computed
    this.bindResources()
    if (oldMap && oldMap !== entry.textures && !this.isSlotOwned(oldMap)) {
      destroyScoreTextures(oldMap)
    }
    this.publishScoreInfo(entry.score, entry.distribution, entry.entries, entry.bytes)
    this.invalidate()
  }

  /** Instant O(1) swap to a previously cached score slot (no GPU recompute). */
  activateScoreSlot(slot: string): boolean {
    if (this.activeScoreSlot === slot) return true
    const entry = this.scoreSlots.get(slot)
    if (!entry) return false
    const previous = this.scoreMap
    this.scoreMap = entry.textures
    this.computed = entry.computed
    this.activeScoreSlot = slot
    this.bindResources()
    if (previous && previous !== entry.textures && !this.isSlotOwned(previous)) {
      if (
        !this.spareScoreMap &&
        scoreTexturesMatch(previous, this.bankSize, entry.textures.banks.length, entry.computed.layout.sites.length)
      ) {
        this.spareScoreMap = previous
      } else {
        destroyScoreTextures(previous)
      }
    }
    this.publishScoreInfo(entry.score, entry.distribution, entry.entries, entry.bytes)
    this.invalidate()
    return true
  }

  /**
   * Publish previously dispatched scores from this device. The caller owns
   * EarthScore and serializes dispatches that share its output buffers.
   */
  async setComputedScores(earth: EarthScore, { name, description }: ScoreDescription, signal?: AbortSignal) {
    signal?.throwIfAborted()
    const device = this.computeDevice
    if (!device) throw new Error('WebGPU is still initializing. Try again shortly.')
    this.pendingComputed?.abort()
    const request = new AbortController()
    this.pendingComputed = request
    const active = signal ? AbortSignal.any([signal, request.signal]) : request.signal
    const started = performance.now()
    const bankCount = this.scoreMap!.banks.length
    const sites = earth.layout.sites.length
    let target = this.takeSpareScoreMap(bankCount, sites)
    try {
      const { textures, histogram, bestAddress, bytes } = await prepareComputedScores(
        device,
        earth,
        this.bankSize,
        bankCount,
        active,
        target ?? undefined,
      )
      target = null
      if (active.aborted || this.computeDevice !== device) {
        if (this.computeDevice === device) this.recycleScoreMap(textures, bankCount, sites)
        else destroyScoreTextures(textures)
        active.throwIfAborted()
        throw new Error('The WebGPU device changed while preparing scores.')
      }
      const previous = this.scoreMap!
      this.scoreMap = textures
      this.computed = { layout: earth.layout, bestAddress }
      this.activeScoreSlot = null
      this.bindResources()
      if (!this.isSlotOwned(previous)) this.recycleScoreMap(previous, bankCount, sites)
      const entries = earth.layout.rows
      const distribution = new ScoreDistribution(histogram)
      this.publishScoreInfo({ name, description }, distribution, entries, bytes)
      this.invalidate()
      this.onStatus(
        `Live query · ${name}\n${description}\n4 × 4 km · ${distribution.valid.toLocaleString()} valid cells\n${earth.layout.sites.length} × ${SIZE}² tiles · ${(bytes / 2 ** 20).toFixed(1)} MiB GPU incl. LODs\nPrepared in ${((performance.now() - started) / 1000).toFixed(1)} s (WebGPU)`,
      )
    } catch (error) {
      if (target) {
        if (this.computeDevice === device && !this.spareScoreMap) this.spareScoreMap = target
        else destroyScoreTextures(target)
      }
      throw error
    } finally {
      if (this.pendingComputed === request) this.pendingComputed = null
    }
  }

  private takeSpareScoreMap(bankCount: number, sites: number) {
    const target = this.spareScoreMap
    this.spareScoreMap = null
    if (!target || scoreTexturesMatch(target, this.bankSize, bankCount, sites)) return target
    destroyScoreTextures(target)
    return null
  }

  private recycleScoreMap(textures: ScoreTextures, bankCount: number, sites: number) {
    if (!this.spareScoreMap && scoreTexturesMatch(textures, this.bankSize, bankCount, sites)) {
      this.spareScoreMap = textures
    } else {
      destroyScoreTextures(textures)
    }
  }

  private publishScoreInfo(score: ScoreDescription, distribution: ScoreDistribution, entries: number, bytes: number) {
    this.scoreRevision++
    this.heroBackdrop = null
    this.distribution = distribution
    this.style = resolveScoreStyle(distribution, this.options, this.style)
    this.selected = null
    this.syncPeakLoupeTarget()
    Object.assign(this.canvas.dataset, {
      source: 'computed',
      cells: String(distribution.valid),
      entries: String(entries),
      scoreBytes: String(entries * 2),
      gpuScoreBytes: String(bytes),
      bestScore: String(distribution.best),
      scoreName: score.name,
      scoreDescription: score.description,
    })
    this.onPick(null, null)
  }

  private peakLoupeRadiusCss(clientWidth: number) {
    return Math.round(Math.max(38, Math.min(60, clientWidth * 0.06)))
  }

  private syncPeakLoupeTarget() {
    if (!this.peakLoupe) return
    const best = this.bestScoreLocation
    if (!best) {
      this.peakLoupeState = null
      return
    }
    const lonRad = (best.longitude * Math.PI) / 180
    const latRad = (best.latitude * Math.PI) / 180
    const elevation = this.terrain ? this.terrainHeight(lonRad, latRad) : 0
    const targetZ = (Math.max(0, elevation) / EARTH_AXIS) * this.meshRelief
    const now = performance.now()
    const safeWest = (80 * Math.PI) / 180
    const safeEast = (55 * Math.PI) / 180
    const targetWest = (50 * Math.PI) / 180
    const targetEast = (30 * Math.PI) / 180
    const homeBand = (50 * Math.PI) / 180

    if (!this.peakLoupeState || this.reducedMotion.matches) {
      const wrapped = wrapRadians(lonRad)
      const cm = wrapped < -safeWest ? wrapped + targetWest : wrapped > safeEast ? wrapped - targetEast : 0
      this.peakLoupeState = {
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
    const s = this.peakLoupeState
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

  private clearComputedScores() {
    this.computed = null
    this.distribution = null
    this.peakLoupeState = null
    this.style = resolveScoreStyle(null, this.options, this.style)
    this.selected = null
    for (const key of [
      'source',
      'cells',
      'entries',
      'scoreBytes',
      'gpuScoreBytes',
      'bestScore',
      'scoreName',
      'scoreDescription',
    ])
      delete this.canvas.dataset[key]
    this.onPick(null, null)
    this.onStatus('Recovering WebGPU…')
  }

  update(options: Partial<Options>) {
    const keys = (Object.keys(options) as (keyof Options)[]).filter(key => options[key] !== this.options[key])
    if (!keys.length) return
    if (keys.includes('morph')) {
      this.center = [0, 0, 0]
      this.grab = null
    }
    if (keys.includes('morph') || keys.includes('relief')) this.cameraHistory = undefined
    Object.assign(this.options, options)
    if (options.imagery && !this.earthImageRequested) this.requestEarthImage()
    if (['colorMode', 'base', 'focus', 'topRange', 'emphasis'].some(key => keys.includes(key as keyof Options)))
      this.style = resolveScoreStyle(this.distribution, this.options, this.style)
    const surface = keys.some(key => !['exposure', 'bloom', 'dataBoundary'].includes(key))
    if (surface) {
      this.heroBackdrop = null
      this.invalidate(keys.some(key => ['morph', 'relief', 'peaks'].includes(key)))
    } else if ((window.devicePixelRatio || 1) > 1.25) this.invalidate(false)
    else this.invalidateDisplay()
  }

  resetCamera() {
    this.cameraHistory = undefined
    this.lockedLoupe = null
    this.rotation = [0, 0, 0, 1]
    this.center = [0, 0, 0]
    this.grab = null
    this.zoom = 1
    this.invalidate()
  }

  focusSolarBody(focus: SolarFocus) {
    if (!this.solarSettings || this.solarFocus === focus) return
    this.lockedLoupe = null
    this.pendingSolarProjection = undefined
    this.restoreGlobeProjection()
    this.pointerBlur()
    this.solarViews.set(this.solarFocus, { rotation: this.rotation, zoom: this.zoom, center: this.center })
    this.solarFocus = focus
    const previous = this.solarViews.get(focus)
    const initial = focus === 'mars' ? viewRotation((-75 * Math.PI) / 180, 0.25) : viewRotation(0, 0)
    this.rotation = previous?.rotation ?? initial
    this.zoom = previous?.zoom ?? 1
    this.center = previous?.center ?? [0, 0, 0]
    this.earthTiles?.pauseForFlight()
    this.solar?.pauseTilesForFlight()
    this.pipelines?.surfaceSmall.promote()
    this.pipelines?.annotationSmall.promote()
    this.solarCamera?.startFlight(this.reducedMotion.matches)
    if (focus === 'moon' || focus === 'mars') this.solar?.loadTerrain(focus)
    this.invalidate()
  }

  private restoreGlobeProjection() {
    if (this.options.morph !== 1) {
      if (this.globeView) {
        this.rotation = this.globeView.rotation
        this.zoom = this.globeView.zoom
      }
      this.update({ morph: 1 })
    }
  }

  setSourcePoint(body: SourceBody, point: SourcePoint) {
    this.sourcePoints[body] = point
    if ((window.devicePixelRatio || 1) > 1.25 && this.post.isLowResActive) this.invalidate(false)
    else this.invalidateOverlay()
  }

  retrySolarTerrain() {
    this.solar?.loadTerrain()
  }

  setProjection(projection: 'globe' | 'plane') {
    if (this.solarCamera?.transitioning) {
      this.pendingSolarProjection = projection
      return
    }
    this.lockedLoupe = null
    const targetMorph = Number(projection === 'globe')
    if (this.options.morph === targetMorph) return
    if (this.options.morph === 1) this.globeView = { rotation: this.rotation, zoom: this.zoom }
    const target =
      projection === 'globe' && this.globeView ? this.globeView : { rotation: [0, 0, 0, 1] as Rotation, zoom: 1 }
    this.rotation = target.rotation
    this.zoom = target.zoom
    this.update({ morph: targetMorph })
  }

  focusBest() {
    if (!this.distribution?.valid || this.distribution.best < this.options.minimumScore || !this.computed) return
    const { bestAddress, layout } = this.computed
    const center = bestAddress === null ? null : layout.locate(bestAddress)?.center
    if (center) this.focusScore((center.longitude * Math.PI) / 180, (center.latitude * Math.PI) / 180)
  }

  private get meshRelief() {
    return this.options.relief * 0.7
  }
  private displayedMeshRelief = 20 * 0.7

  private focusScore(longitude: number, latitude: number) {
    this.cameraHistory = undefined
    this.lockedLoupe = null
    if (this.options.morph < 1) {
      const [px, py] = equalEarthProject(longitude, latitude)
      this.rotation = [0, 0, 0, 1]
      this.center = [px, py, 0]
    } else {
      this.rotation = viewRotation(longitude, latitude)
      this.center = [0, 0, 0]
    }
    this.grab = null
    this.zoom = 12
    const elevation = this.terrain ? this.terrainHeight(longitude, latitude) : 0
    this.selected = {
      longitude: (longitude * 180) / Math.PI,
      latitude: (latitude * 180) / Math.PI,
      elevation,
      position: surfacePoint(longitude, latitude, ease(this.options.morph), elevation, this.meshRelief),
    }
    this.onPick(this.selected, this.distribution!.best)
    this.invalidate()
  }

  private camera(): Camera {
    const aspect = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight)
    if (this.solarFocus === 'system') {
      const distance = 1 / (Math.tan(FOV / 2) * Math.min(1, aspect) * this.zoom)
      return { yaw: 0, pitch: 0, rotation: this.rotation, distance, aspect }
    }
    const morph = ease(this.options.morph)
    // Fit both endpoints and intermediate shapes, including portrait viewports.
    const halfWidth = EQUAL_EARTH_HALF_WIDTH * (1 - morph) + morph
    const halfHeight = EQUAL_EARTH_HALF_HEIGHT * (1 - morph) + morph
    const margin = 1.06 * (1 - morph) + morph
    const fit = (Math.max(halfHeight, halfWidth / aspect) * margin) / Math.tan(Math.PI / 8) + 1.4 * morph
    const gap = (fit - morph) / this.zoom
    const clearance = this.solarFocus === 'earth' ? (9000 / EARTH_AXIS) * this.meshRelief : 0.035
    return {
      yaw: 0,
      pitch: 0,
      rotation: this.rotation,
      center: this.center,
      distance: morph + clearance + gap,
      aspect,
      near: Math.max(0.000001, Math.min(0.05, gap * 0.08)),
    }
  }

  private schedule() {
    this.canvas.dataset.idle = 'false'
    if (this.frame || this.rendering || this.lost || this.destroyed) return
    this.frame = requestAnimationFrame(this.renderFrame)
  }

  private invalidate(annotations = true) {
    this.dirty = true
    this.settlePass = -1
    this.annotationsDirty ||= annotations
    this.displayDirty = true
    if (this.lockedLoupe) this.lockedLoupe.dirty = true
    this.schedule()
  }

  private invalidateDisplay() {
    this.displayDirty = true
    this.schedule()
  }
  private invalidateOverlay() {
    this.overlayDirty = true
    this.schedule()
  }

  private renderFrame = async () => {
    this.frame = 0
    if (this.lost || this.destroyed || this.rendering) return
    // Keep the scene state and redraw when the preview becomes visible.
    if (!this.canvas.clientWidth || !this.canvas.clientHeight) return
    this.rendering = true
    try {
      this.applyPendingMove()
      if (this.hasPendingDraw()) {
        const redraw = this.dirty,
          annotations = this.annotationsDirty,
          display = this.displayDirty
        this.dirty = false
        this.annotationsDirty = false
        this.displayDirty = false
        this.overlayDirty = false
        this.render(redraw, annotations, display)
      }
    } catch (error) {
      this.tilesFading = false
      if (!this.destroyed && !this.lost) this.onError(error instanceof Error ? error : new Error(String(error)))
    } finally {
      this.rendering = false
      this.schedulePendingFrame()
    }
  }

  private hasPendingDraw() {
    return this.dirty || this.annotationsDirty || this.displayDirty || this.overlayDirty
  }

  private schedulePendingFrame() {
    const keepFading = this.tilesFading && this.phase !== 'prepare'
    const flying = this.solar?.camera.flying
    // Input events schedule work. Keep flights ticking even if a frame was skipped or errored.
    if (this.hasPendingDraw() || flying || keepFading) {
      if (flying || keepFading) this.dirty = true
      this.schedule()
    }
  }

  private render(redraw = true, annotations = true, display = true) {
    if (this.destroyed || this.lost || this.phase === 'prepare') return false
    const device = this.device
    const frame = this.planFrame(redraw, annotations, display)
    this.prepareEarthDraw(device, frame)
    const encoder = device.createCommandEncoder({ label: 'Surface frame' })
    const pipelines = this.pipelines!
    if (frame.redraw) this.encodeScene(encoder, frame, pipelines)
    this.encodeAnnotations(encoder, frame, pipelines)
    const rect = this.canvas.getBoundingClientRect()
    const locked = frame.view.flying ? null : this.lockedLoupe
    const loupeOverlay = this.renderLoupe(encoder, frame, rect, locked)
    const built = this.finishFrame(encoder, frame, rect, loupeOverlay)
    device.queue.submit([encoder.finish()])
    this.updateFrameTiles(frame, rect, locked, loupeOverlay)
    this.recordFrameCamera(frame)
    this.scheduleRefinement(frame, built.motion)
    this.writeDrawTelemetry(frame, built)
    this.writeDisplayTelemetry(frame, built, loupeOverlay)
    if (frame.view.sceneFrame)
      this.publishSolarFrame(frame.view.solar!, frame.view.sceneFrame, frame.hero, frame.redraw)
    this.completeFrame(frame)
    return true
  }

  private planFrame(redraw: boolean, annotations: boolean, display: boolean) {
    const hero = this.heroStage
    const size = this.configureFrame(hero)
    if (size.resized) redraw = annotations = display = true
    const hdr = this.options.hdr
    const camera = this.camera()
    const style = this.style
    const view = this.updateFrameView(camera, hero, redraw)
    const clientHeight = Math.max(1, this.canvas.clientHeight)
    const { sceneFrame, solar } = view
    const renderEarth = !sceneFrame || solar!.drawEarth(sceneFrame, clientHeight)
    if (this.needsEarthCoverage()) annotations = true
    const resolution = this.planResolution(size, view, redraw)
    const earth = this.planEarthGeometry(sceneFrame, solar, clientHeight)
    const interaction = this.planInteraction(hero, view, resolution)
    if (this.needsFrameAnnotations(redraw, resolution, interaction)) annotations = true
    const { earthMorph } = earth
    const metresPerPixel = (2 * Math.tan(FOV / 2) * (view.camera.distance - earthMorph) * EARTH_AXIS) / clientHeight
    const detail = contourDetail(metresPerPixel)
    const tileRevision = (this.earthTiles?.revision ?? 0) + (solar?.tileRevision ?? 0)
    const heroBackdropEligible = this.canEncodeHeroBackdrop(hero, view, resolution)
    const canUseHeroBackdrop =
      heroBackdropEligible &&
      redraw &&
      this.canReuseHeroBackdrop(hero!, sceneFrame!, resolution, hdr, tileRevision, solar)
    const { peakLoupeAnimating, peakCmChanged } = this.updatePeakLoupe(view.frameTime)
    if (peakCmChanged) redraw = display = true
    const tileFade = view.flying && solar ? solar.camera.flightTileFade(view.frameTime) : 1
    const surfaceUniformBase = this.surfaceUniformBase(view, earth, style, hdr, tileFade)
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
      surfaceUniformBase,
      drawSystemOrbits: Boolean(sceneFrame && this.solarFocus === 'system'),
      redraw,
      annotations,
      display,
    }
  }

  private needsEarthCoverage() {
    return this.options.dataBoundary && this.solarFocus === 'earth' && !this.post.hasCurrentCoverage
  }

  private needsFrameAnnotations(redraw: boolean, resolution: FrameResolution, interaction: FrameInteraction) {
    const { skipAnnotations, hasSelectedMarker, hover, earthBoundary } = interaction
    if (skipAnnotations) return false
    if (redraw && !this.post.hasAnnotations(resolution.useLowRes)) return true
    return this.annotationsStale && Boolean(hasSelectedMarker || hover || earthBoundary)
  }

  private canEncodeHeroBackdrop(hero: HeroStage | undefined, view: FrameView, resolution: FrameResolution) {
    return Boolean(hero && view.sceneFrame && !view.motion && !resolution.tile && !resolution.useLowRes)
  }

  private configureFrame(hero: HeroStage | undefined) {
    const canvas = this.canvas
    const displayRatio = hero || this.peakLoupe ? 1 : Math.min(window.devicePixelRatio || 1, 2)
    const progressive = !hero && displayRatio > 1.25
    const maxDim = this.device.limits.maxTextureDimension2D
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
    const resized = this.post.configure(baseWidth, baseHeight, width, height, ratio)
    if (resized) {
      this.annotationsStale = true
      this.settlePass = -1
      this.cameraHistory = undefined
      this.lastStandaloneCamera = undefined
    }
    return { baseWidth, baseHeight, width, height, ratio, progressive, resized }
  }

  private updateFrameView(camera: Camera, hero: HeroStage | undefined, redraw: boolean) {
    const solar = this.solar
    const frameTime = performance.now()
    const heroTimeSeconds = hero ? (frameTime - this.heroStartedAt) / 1000 : 0
    const sceneFrame = hero
      ? hero.frame(camera.aspect, heroTimeSeconds)
      : solar?.camera.update(solar.bodies, this.solarFocus, camera, frameTime)
    const flying = hero ? false : (solar?.camera.flying ?? false)
    this.updateTileFades(solar, frameTime, flying)
    const stableCamera = sceneFrame
    const prior = this.cameraHistory
    const cameraMoved = !hero && redraw && this.frameCameraMoved(camera, stableCamera, prior)
    const motion =
      !hero && stableCamera && redraw && !this.reducedMotion.matches && prior?.flying === flying
        ? motionBlurUniforms(prior.camera, stableCamera, frameTime - prior.time, 1, !flying)
        : undefined
    const arrival = hero ? undefined : solar?.camera.takeArrival()
    if (arrival) {
      this.rotation = arrival
      this.center = [0, 0, 0]
      camera = this.camera()
    }
    this.applyPendingSolarProjection(solar)
    return { camera, solar, frameTime, heroTimeSeconds, sceneFrame, flying, prior, cameraMoved, motion }
  }

  private updateTileFades(solar: SolarScene | undefined, frameTime: number, flying: boolean) {
    const earthFading =
      !flying && this.solarFocus === 'earth' && this.earthTiles ? this.earthTiles.updateFades(frameTime) : false
    const planetFading = !flying && solar ? solar.updatePlanetTileFades(frameTime) : false
    this.tilesFading = earthFading || planetFading
  }

  private frameCameraMoved(
    camera: Camera,
    sceneFrame: SolarFrame | undefined,
    prior: SurfaceRenderer['cameraHistory'],
  ) {
    if (sceneFrame) return Boolean(prior && cameraChanged(prior.camera, sceneFrame))
    const previous = this.lastStandaloneCamera
    return Boolean(
      previous &&
        (Math.abs(camera.distance - previous.distance) > 1e-7 ||
          this.rotation.some((v, i) => Math.abs(v - previous.rotation[i]) > 1e-9) ||
          this.center.some((v, i) => Math.abs(v - previous.center[i]) > 1e-9)),
    )
  }

  private applyPendingSolarProjection(solar: SolarScene | undefined) {
    if (this.pendingSolarProjection && solar && !solar.camera.transitioning) {
      const projection = this.pendingSolarProjection
      this.pendingSolarProjection = undefined
      queueMicrotask(() => {
        if (!this.destroyed && this.solarFocus === 'earth') this.setProjection(projection)
      })
    }
  }

  private isDragging() {
    return this.pointers.size > 0 && Boolean(this.gesture?.moved)
  }

  private planResolution(size: FrameDimensions, view: FrameView, redraw: boolean) {
    const { progressive, baseWidth, baseHeight, width, height, ratio } = size
    const { motion, cameraMoved, flying } = view
    const dragging = this.isDragging()
    const needsPreview = progressive && redraw && !this.post.hasValidDisplay
    const inMotion = Boolean(motion) || cameraMoved || dragging || flying || this.tilesFading
    const renderPreview = inMotion || needsPreview
    const activeSettlePass = progressive && redraw && !renderPreview ? Math.max(0, this.settlePass) : -1
    const useLowRes = redraw ? progressive && renderPreview : this.post.isLowResActive
    const tile = activeSettlePass >= 0 ? settleTile(width, height, activeSettlePass) : undefined
    const renderWidth = useLowRes ? baseWidth : width
    const renderHeight = useLowRes ? baseHeight : height
    const renderRatio = useLowRes ? 1 : ratio
    return { dragging, activeSettlePass, useLowRes, tile, renderWidth, renderHeight, renderRatio }
  }

  private planEarthGeometry(sceneFrame: SolarFrame | undefined, solar: SolarScene | undefined, clientHeight: number) {
    const o = this.options
    const earthMorph = ease(o.morph)
    // Smoothly taper 3D mesh relief to zero before the small-planet analytical switch so
    // neither the rendered silhouette nor annotations pop when crossing the size threshold.
    const earthRadiusCss = sceneFrame ? solar!.bodyRadiusCss(sceneFrame, 'earth', clientHeight) : 1000
    const reliefT = Math.max(0, Math.min(1, (earthRadiusCss - 38) / 27))
    const activeMeshRelief = this.meshRelief * (reliefT * reliefT * (3 - 2 * reliefT))
    this.displayedMeshRelief = activeMeshRelief
    // Single CPU decision for small-planet mode shared by draw order and pipeline selection.
    const earthSmall = Boolean(
      sceneFrame && earthMorph >= 0.999 && solar!.isSmallBody(sceneFrame, 'earth', clientHeight),
    )
    const marsSmall = Boolean(sceneFrame && solar!.isSmallBody(sceneFrame, 'mars', clientHeight))
    return { earthMorph, activeMeshRelief, earthSmall, marsSmall }
  }

  private planInteraction(hero: HeroStage | undefined, view: FrameView, resolution: FrameResolution) {
    const { flying } = view
    const { dragging, activeSettlePass } = resolution
    const o = this.options
    const cursor =
      !hero && this.cursor && document.elementFromPoint(this.cursor.x, this.cursor.y) === this.canvas
        ? this.cursor
        : null
    const hover = this.pickFrameHover(cursor, dragging, flying)
    const earthBoundary = !hero && o.dataBoundary && this.solarFocus === 'earth'
    const hasSelectedMarker = !hero && Boolean(this.selected || this.sourcePoints.moon || this.sourcePoints.mars)
    const skipAnnotations =
      Boolean(hero) || activeSettlePass > 0 || ((flying || dragging) && !hasSelectedMarker && !hover && !o.dataBoundary)
    return { cursor, hover, earthBoundary, hasSelectedMarker, skipAnnotations }
  }

  private pickFrameHover(cursor: SurfaceRenderer['cursor'], dragging: boolean, flying: boolean) {
    if (!cursor || dragging || flying) return null
    return this.solarFocus === 'earth'
      ? this.pickAt(cursor.x, cursor.y)
      : (this.pickSourceAt(cursor.x, cursor.y) ?? null)
  }

  private canReuseHeroBackdrop(
    hero: HeroStage,
    sceneFrame: SolarFrame,
    resolution: FrameResolution,
    hdr: boolean,
    tileRevision: number,
    solar: SolarScene | undefined,
  ) {
    const { renderWidth, renderHeight } = resolution
    const backdrop = this.heroBackdrop
    if (this.tilesFading || !this.post.hasValidHeroBackdrop || !backdrop) return false
    return Boolean(
      backdrop.width === renderWidth &&
        backdrop.height === renderHeight &&
        backdrop.hdr === hdr &&
        backdrop.bodies === hero.bodies &&
        backdrop.earthReady === this.earthReady &&
        backdrop.terrainReady === this.terrainGpuReady &&
        backdrop.solarTerrainCount === (solar?.terrainReadyCount ?? 0) &&
        backdrop.tileRevision === tileRevision &&
        backdrop.scoreRevision === this.scoreRevision &&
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

  private updatePeakLoupe(frameTime: number) {
    let peakLoupeAnimating = false
    let peakCmChanged = false
    if (this.peakLoupe && this.peakLoupeState) {
      const s = this.peakLoupeState
      if (this.reducedMotion.matches) {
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

  private surfaceUniformBase(
    view: FrameView,
    earth: RenderFrameEarth,
    s: SurfaceRenderer['style'],
    hdr: boolean,
    tileFade: number,
  ): SurfaceUniformBase {
    const { camera, sceneFrame, solar } = view
    const { earthMorph, activeMeshRelief } = earth
    const o = this.options
    const peakLonShift = this.peakLoupe && this.peakLoupeState ? wrap01(this.peakLoupeState.cm / (2 * Math.PI)) : 0
    const earthSun = sceneFrame ? solar!.sunlight('earth') : this.sun.direction
    const earthEye = sceneFrame ? solar!.earthEye(sceneFrame) : cameraBasis(camera).eye
    return {
      anchors: s.anchors,
      cutoff: s.cutoff,
      contrast: s.contrast,
      topRange: s.topRange,
      emission: o.emission * s.emissionScale,
      contextFloor: o.contextFloor,
      contextOpacity: o.contextOpacity,
      minimumScore: o.minimumScore,
      highlightOpacity: o.opacity,
      morph: earthMorph,
      relief: o.relief,
      bestScore: s.best,
      scoreMipCount,
      landContourInterval: o.contourInterval,
      depthContourInterval: o.depthInterval,
      contourOpacity: o.contourOpacity,
      hdr,
      autoPalette: s.kind === 'auto',
      showGrid: o.grid,
      preservePeaks: o.peaks,
      showImagery: o.imagery,
      terrainReady: this.terrainGpuReady,
      nativeDepth: Boolean(sceneFrame),
      earthReady: this.earthReady,
      earthTilesReady: this.earthTiles?.ready ? tileFade : 0,
      poleHeights: this.poleHeights,
      meshRelief: activeMeshRelief,
      lonShift: peakLonShift,
      sunDirection: earthSun,
      eyePos: earthEye,
    } as const
  }

  private prepareEarthDraw(device: GPUDevice, frame: RenderFrame) {
    const { redraw, annotations, canUseHeroBackdrop, surfaceUniformBase, detail, renderEarth } = frame
    const { skipAnnotations } = frame.interaction
    if ((!redraw || canUseHeroBackdrop) && (!annotations || skipAnnotations)) return
    const { sceneFrame, solar, camera } = frame.view
    const { renderWidth, renderHeight, renderRatio } = frame.resolution
    const { earthSmall } = frame.earth
    const baseMatrix = sceneFrame ? solar!.earthMatrix(sceneFrame) : cameraMatrix(camera)
    writeSurfaceUniforms(this.uniformValues, {
      ...surfaceUniformBase,
      matrix: baseMatrix,
      pixelRatio: renderRatio,
      contourDetail: detail,
      smallView: sceneFrame ? solar!.bodySmallView(sceneFrame, 'earth', renderWidth, renderHeight) : undefined,
    })
    device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformValues)
    if (renderEarth && !earthSmall) {
      this.earthPatchCount = this.earthQuadtree.selectPatches(
        this.patchInstances,
        baseMatrix,
        surfaceUniformBase.eyePos,
        renderWidth,
        renderHeight,
        surfaceUniformBase.morph,
        surfaceUniformBase.meshRelief,
      )
      if (this.earthPatchCount > 0) {
        device.queue.writeBuffer(
          this.patchInstanceBuffer,
          0,
          this.patchInstances,
          0,
          this.earthPatchCount * EARTH_INSTANCE_FLOATS,
        )
      }
    }
  }

  private drawMesh(
    pass: GPURenderPassEncoder,
    pipeline: GPURenderPipeline,
    bindings: GPUBindGroup,
    instanceBuffer = this.patchInstanceBuffer,
    instanceCount = this.earthPatchCount,
  ) {
    if (instanceCount <= 0) return
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindings)
    pass.setVertexBuffer(0, this.vertexBuffer)
    pass.setVertexBuffer(1, instanceBuffer)
    pass.setIndexBuffer(this.indexBuffer, 'uint16')
    pass.drawIndexed(sharedPatchMesh.indexCount, instanceCount)
  }

  private drawEarthSurface(pass: GPURenderPassEncoder, earthSmall: boolean, pipelines: SurfacePipelines) {
    if (earthSmall) {
      pass.setPipeline(pipelines.surfaceSmall.get())
      pass.setBindGroup(0, this.bindings)
      pass.draw(6)
    } else {
      this.drawMesh(pass, pipelines.surface, this.bindings)
    }
  }

  private encodeScene(encoder: GPUCommandEncoder, frame: RenderFrame, pipelines: SurfacePipelines) {
    const { hero, canUseHeroBackdrop } = frame
    const { sceneFrame, solar, heroTimeSeconds } = frame.view
    const { renderWidth, renderHeight, renderRatio } = frame.resolution
    const overlayFrame = canUseHeroBackdrop && this.heroBackdrop ? this.heroBackdrop.frame : sceneFrame
    if (overlayFrame && hero?.prepareOverlay) {
      hero.prepareOverlay(encoder, overlayFrame, renderWidth, renderHeight, renderRatio, heroTimeSeconds)
    }
    if (hero && sceneFrame && frame.heroBackdropEligible) {
      if (!canUseHeroBackdrop) this.encodeHeroBackdrop(encoder, frame, hero, solar!, sceneFrame, pipelines)
      const overlayPass = this.post.beginHeroOverlay(encoder, canUseHeroBackdrop)
      if (hero.drawOverlay) {
        const drawFrame = canUseHeroBackdrop ? this.heroBackdrop!.frame : sceneFrame
        hero.drawOverlay(overlayPass, drawFrame, renderWidth, renderHeight, renderRatio, heroTimeSeconds)
      }
      overlayPass.end()
    } else {
      this.encodeSurfacePass(encoder, frame, pipelines)
    }
  }

  private encodeHeroBackdrop(
    encoder: GPUCommandEncoder,
    frame: RenderFrame,
    hero: HeroStage,
    solar: SolarScene,
    sceneFrame: SolarFrame,
    pipelines: SurfacePipelines,
  ) {
    const { hdr, renderEarth, clientHeight, tileRevision } = frame
    const { renderWidth, renderHeight, renderRatio } = frame.resolution
    const { earthMorph, earthSmall, marsSmall } = frame.earth
    const backdropPass = this.post.beginHeroBackdrop(encoder, hdr)
    solar.draw(
      backdropPass,
      sceneFrame,
      renderWidth,
      renderHeight,
      clientHeight,
      hdr,
      renderRatio,
      false,
      undefined,
      renderEarth ? () => this.drawEarthSurface(backdropPass, earthSmall, pipelines) : undefined,
    )
    if (renderEarth && earthMorph > 0.001)
      solar.drawEarthAtmosphere(backdropPass, sceneFrame, earthMorph, clientHeight, earthSmall)
    solar.drawMarsAtmosphere(backdropPass, sceneFrame, clientHeight, marsSmall)
    solar.drawHalo(backdropPass)
    backdropPass.end()
    this.heroBackdrop = {
      frame: sceneFrame,
      width: renderWidth,
      height: renderHeight,
      hdr,
      bodies: hero.bodies,
      earthReady: this.earthReady,
      terrainReady: this.terrainGpuReady,
      solarTerrainCount: solar.terrainReadyCount,
      tileRevision,
      scoreRevision: this.scoreRevision,
    }
  }

  private encodeSurfacePass(encoder: GPUCommandEncoder, frame: RenderFrame, pipelines: SurfacePipelines) {
    const { hero, hdr, renderEarth, clientHeight, drawSystemOrbits, tileFade } = frame
    const { sceneFrame, solar, motion, heroTimeSeconds } = frame.view
    const { renderWidth, renderHeight, renderRatio, tile, useLowRes } = frame.resolution
    const { earthSmall } = frame.earth
    const pass = this.post.begin(encoder, hdr, Boolean(motion) || drawSystemOrbits, useLowRes, tile)
    if (sceneFrame) {
      const overview = this.solarFocus === 'system'
      const flightTarget = this.solarFocus !== 'system' && solar!.camera.flying ? this.solarFocus : undefined
      solar!.draw(
        pass,
        sceneFrame,
        renderWidth,
        renderHeight,
        clientHeight,
        hdr,
        renderRatio,
        overview,
        flightTarget,
        renderEarth ? () => this.drawEarthSurface(pass, earthSmall, pipelines) : undefined,
        tileFade,
      )
    } else if (renderEarth) {
      this.drawEarthSurface(pass, false, pipelines)
    }
    if (sceneFrame) this.drawSolarAtmospheres(pass, solar!, sceneFrame, frame)
    if (sceneFrame && hero?.drawOverlay)
      hero.drawOverlay(pass, sceneFrame, renderWidth, renderHeight, renderRatio, heroTimeSeconds)
    pass.end()
  }

  private drawSolarAtmospheres(
    pass: GPURenderPassEncoder,
    solar: SolarScene,
    sceneFrame: SolarFrame,
    frame: RenderFrame,
  ) {
    const { earthMorph, earthSmall, marsSmall } = frame.earth
    if (!frame.view.motion) {
      if (frame.renderEarth && earthMorph > 0.001)
        solar.drawEarthAtmosphere(pass, sceneFrame, earthMorph, frame.clientHeight, earthSmall)
      solar.drawMarsAtmosphere(pass, sceneFrame, frame.clientHeight, marsSmall)
    }
    solar.drawHalo(pass)
  }

  private encodeAnnotations(encoder: GPUCommandEncoder, frame: RenderFrame, pipelines: SurfacePipelines) {
    const { annotations, renderEarth, clientHeight } = frame
    const { skipAnnotations, earthBoundary } = frame.interaction
    const { activeSettlePass, useLowRes, renderWidth, renderHeight, renderRatio } = frame.resolution
    const { earthSmall } = frame.earth
    const { sceneFrame, solar } = frame.view
    if (!annotations) return
    if (skipAnnotations) {
      if (activeSettlePass <= 0) this.annotationsStale = true
      return
    }
    const pass = this.post.beginAnnotations(encoder, earthBoundary, useLowRes)
    if (renderEarth) this.drawEarthAnnotations(pass, earthSmall, earthBoundary, pipelines)
    if (sceneFrame) {
      const overview = this.solarFocus === 'system'
      const flightTarget = this.solarFocus !== 'system' && solar!.camera.flying ? this.solarFocus : undefined
      solar!.drawAnnotations(
        pass,
        sceneFrame,
        clientHeight,
        renderWidth,
        renderHeight,
        overview,
        flightTarget,
        earthBoundary,
        renderRatio,
      )
    }
    pass.end()
    this.annotationsStale = false
  }

  private drawEarthAnnotations(
    pass: GPURenderPassEncoder,
    earthSmall: boolean,
    earthBoundary: boolean,
    pipelines: SurfacePipelines,
  ) {
    if (earthSmall) {
      const pipeline = earthBoundary ? pipelines.coverageSmall.get() : pipelines.annotationSmall.get()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, this.bindings)
      pass.draw(6)
    } else {
      const pipeline = earthBoundary ? pipelines.coverage.get() : pipelines.annotation.get()
      this.drawMesh(pass, pipeline, this.bindings)
    }
  }

  private finishFrame(
    encoder: GPUCommandEncoder,
    frame: RenderFrame,
    rect: DOMRect,
    loupeOverlay: LoupeOverlay | null,
  ) {
    const { hero, hdr, renderEarth, clientHeight, redraw, display, annotations, drawSystemOrbits } = frame
    const { sceneFrame, solar, motion, heroTimeSeconds } = frame.view
    const { cursor, hover, earthBoundary } = frame.interaction
    const { width, height, ratio } = frame.size
    const { useLowRes, tile, renderRatio } = frame.resolution
    const { earthMorph, earthSmall, marsSmall } = frame.earth
    const o = this.options
    const cursorScreen: [number, number] | null =
      cursor && !loupeOverlay && !this.peakLoupe
        ? [
            ((cursor.x - rect.left) * width) / Math.max(1, rect.width),
            ((cursor.y - rect.top) * height) / Math.max(1, rect.height),
          ]
        : null
    const spaceCursor: [number, number] | null = hover ? null : cursorScreen
    const hoverScreen: [number, number] | null = hover ? cursorScreen : null
    const hoverBody =
      this.solarFocus === 'earth' ? 0 : this.solarFocus === 'moon' ? 1 : this.solarFocus === 'mars' ? 2 : -1
    const markers = this.frameMarkers(frame, hoverBody, loupeOverlay)
    return this.post.finish(
      encoder,
      this.context.getCurrentTexture().createView(),
      {
        hdr,
        exposure: o.exposure,
        glow: o.bloom,
        ratio,
        dataBoundary: o.dataBoundary && this.solarFocus === 'earth',
        cursor: spaceCursor,
        hoverScreen,
        hoverBody,
        markers,
        loupe: loupeOverlay,
        motion,
        lowRes: useLowRes,
        tile,
        prepareOrbits: drawSystemOrbits
          ? (enc, depthView, w, h) => solar!.prepareOrbits(enc, depthView, w, h, sceneFrame!, renderRatio)
          : undefined,
        postMotionAtmospheres:
          sceneFrame && motion
            ? (enc, msaaView, sceneView, motionView, depthView) =>
                solar!.drawPostMotionAtmospheres(
                  enc,
                  msaaView,
                  sceneView,
                  motionView,
                  depthView,
                  sceneFrame,
                  renderEarth,
                  earthMorph,
                  clientHeight,
                  earthSmall,
                  marsSmall,
                )
            : undefined,
        postScene:
          sceneFrame && hero?.postScene
            ? (enc, sceneView, w, h) => hero.postScene!(enc, sceneView, w, h, heroTimeSeconds)
            : undefined,
      },
      redraw,
      display || (annotations && earthBoundary),
    )
  }

  private frameMarkers(frame: RenderFrame, hoverBody: number, loupeOverlay: LoupeOverlay | null): PostMarkers {
    const { clientHeight, metresPerPixel } = frame
    const { sceneFrame, solar } = frame.view
    const { hover } = frame.interaction
    const { earthMorph } = frame.earth
    const o = this.options
    const earthMetrics =
      sceneFrame && o.morph === 1
        ? solar!.bodyMarkerMetrics(sceneFrame, 'earth', clientHeight)
        : { scale: metresPerPixel / EARTH_AXIS, alpha: 1 }
    const moonMetrics = sceneFrame ? solar!.bodyMarkerMetrics(sceneFrame, 'moon', clientHeight) : { scale: 1, alpha: 0 }
    const marsMetrics = sceneFrame ? solar!.bodyMarkerMetrics(sceneFrame, 'mars', clientHeight) : { scale: 1, alpha: 0 }
    const hoverScale =
      hoverBody === 0
        ? earthMetrics.scale
        : hoverBody === 1
          ? moonMetrics.scale
          : hoverBody === 2
            ? marsMetrics.scale
            : metresPerPixel / EARTH_AXIS
    const moonPoint = this.sourcePoints.moon
    const marsPoint = this.sourcePoints.mars
    return {
      hover: this.frameMarker(hover, hoverScale, Number(Boolean(hover && !loupeOverlay))),
      earthMorph,
      selEarth: this.frameMarker(this.selected, earthMetrics.scale, this.selected ? earthMetrics.alpha : 0),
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

  private updateFrameTiles(
    frame: RenderFrame,
    rect: DOMRect,
    locked: SurfaceRenderer['lockedLoupe'],
    loupeOverlay: LoupeOverlay | null,
  ) {
    const { hero, redraw, renderEarth, clientHeight, metresPerPixel } = frame
    const { camera, solar, sceneFrame, flying } = frame.view
    const { ratio } = frame.size
    const { hover } = frame.interaction
    const o = this.options
    if (hero && sceneFrame && solar?.terrainReady && redraw) {
      solar.updatePlanetTiles(sceneFrame, 'mars', clientHeight, ratio, null)
      return
    }
    if (flying || (!redraw && !loupeOverlay)) return
    if (renderEarth && this.solarFocus === 'earth' && this.earthTiles?.attached) {
      const loupePoint = this.loupeTilePoint(loupeOverlay, rect, locked, hover, true)
      this.earthTiles.updateView(camera, ease(o.morph), metresPerPixel / ratio, loupePoint)
    } else if (sceneFrame && (this.solarFocus === 'moon' || this.solarFocus === 'mars')) {
      const loupePoint = this.loupeTilePoint(loupeOverlay, rect, locked, hover, false)
      solar!.updatePlanetTiles(sceneFrame, this.solarFocus, clientHeight, ratio, loupePoint)
    }
  }

  private loupeTilePoint(
    loupeOverlay: LoupeOverlay | null,
    rect: DOMRect,
    locked: SurfaceRenderer['lockedLoupe'],
    hover: FrameInteraction['hover'],
    earth: boolean,
  ) {
    if (!loupeOverlay) return null
    const pick = locked
      ? earth
        ? this.pickAt(rect.left + locked.rx, rect.top + locked.ry)
        : this.pickSourceAt(rect.left + locked.rx, rect.top + locked.ry)
      : hover
    return pick
      ? { lon: (pick.longitude * Math.PI) / 180, lat: (pick.latitude * Math.PI) / 180, zoom: loupeOverlay.zoom }
      : null
  }

  private recordFrameCamera(frame: RenderFrame) {
    const { redraw } = frame
    const { sceneFrame: stableCamera, frameTime, flying, camera, prior } = frame.view
    if (redraw || !prior) this.cameraHistory = stableCamera && { camera: stableCamera, time: frameTime, flying }
    if (redraw && !stableCamera) {
      this.lastStandaloneCamera = {
        distance: camera.distance,
        rotation: [...this.rotation] as Rotation,
        center: [...this.center] as [number, number, number],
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
          this.settlePass = 0
          this.dirty = true
          this.schedule()
        }
      } else if (tile && tile.index < tile.count - 1) {
        this.settlePass = tile.index + 1
        this.dirty = true
        this.schedule()
      } else if (tile && tile.index === tile.count - 1) {
        this.settlePass = -1
      }
    } else if (motion && !flying) {
      this.invalidateDisplay()
    }
  }

  private writeDrawTelemetry(frame: RenderFrame, built: FrameBuilds) {
    const canvas = this.canvas
    const { detail, redraw, annotations, hero, renderEarth } = frame
    const { width, height } = frame.size
    const { sceneFrame, solar, flying } = frame.view
    const { skipAnnotations } = frame.interaction
    canvas.dataset.contourDetail = detail.map(value => value.toFixed(3)).join(',')
    canvas.dataset.samples = '4'
    if (sceneFrame) this.writeMotionTelemetry(built.motion, flying)
    canvas.dataset.renderSize = `${width} × ${height}`
    if (annotations && !skipAnnotations)
      canvas.dataset.annotationDraws = String(Number(canvas.dataset.annotationDraws || 0) + 1)
    if (redraw) {
      canvas.dataset.sceneDraws = String(Number(canvas.dataset.sceneDraws || 0) + 1)
      if (solar) this.writeFrameSource(solar, hero, renderEarth)
    }
  }

  private writeMotionTelemetry(motion: boolean, flying: boolean) {
    const canvas = this.canvas
    canvas.dataset.cameraBlur = String(motion)
    canvas.dataset.flightBlur = String(motion && flying)
    if (motion) {
      canvas.dataset.cameraBlurBuilds = String(Number(canvas.dataset.cameraBlurBuilds || 0) + 1)
      if (flying) canvas.dataset.flightBlurBuilds = String(Number(canvas.dataset.flightBlurBuilds || 0) + 1)
    }
  }

  private writeFrameSource(solar: SolarScene, hero: HeroStage | undefined, renderEarth: boolean) {
    const canvas = this.canvas
    const needsSolarTerrain = Boolean(hero) || this.solarFocus === 'moon' || this.solarFocus === 'mars'
    const settled =
      renderEarth &&
      (!this.options.imagery || this.earthReady) &&
      this.terrain &&
      solar.skySettled &&
      (!needsSolarTerrain || solar.terrainReady) &&
      (!hero || Boolean(this.computed))
    canvas.dataset.frameSource = settled ? canvas.dataset.source || 'surface' : ''
    // Defer Moon & Mars terrain/8K albedo loading until Earth has settled its first frame
    // so startup CPU cores and GPU queue fences stay dedicated to Earth + scoring.
    if (settled && !solar.terrainReady) solar.loadTerrain()
  }

  private writeDisplayTelemetry(frame: RenderFrame, built: FrameBuilds, loupeOverlay: LoupeOverlay | null) {
    const canvas = this.canvas
    const { solar } = frame.view
    const { cursor, hover } = frame.interaction
    if (built.bloom) canvas.dataset.bloomBuilds = String(Number(canvas.dataset.bloomBuilds || 0) + 1)
    if (built.composition) canvas.dataset.displayBuilds = String(Number(canvas.dataset.displayBuilds || 0) + 1)
    canvas.dataset.idle = String(!this.hasPendingDraw() && this.settlePass < 0)
    this.writeCursorTelemetry(loupeOverlay, cursor, hover)
    canvas.dataset.earthTiles = this.earthTiles?.ready
      ? `${this.earthTiles.residentCount}/${this.earthTiles.indexedCount}`
      : ''
    canvas.dataset.planetTiles = solar ? solar.planetTileStatus() : ''
    canvas.dataset.ready = String(Boolean(this.distribution))
    canvas.dataset.draws = String(Number(canvas.dataset.draws || 0) + 1)
  }

  private writeCursorTelemetry(
    loupeOverlay: LoupeOverlay | null,
    cursor: SurfaceRenderer['cursor'],
    hover: FrameInteraction['hover'],
  ) {
    const canvas = this.canvas
    canvas.dataset.cursor = this.peakLoupe
      ? 'hidden'
      : loupeOverlay
        ? loupeOverlay.locked
          ? 'loupe-locked'
          : 'loupe'
        : cursor
          ? hover
            ? 'surface'
            : 'space'
          : 'hidden'
    canvas.dataset.loupeZoom = loupeOverlay ? loupeOverlay.zoom.toFixed(2) : ''
  }

  private publishSolarFrame(solar: SolarScene, sceneFrame: SolarFrame, hero: HeroStage | undefined, redraw: boolean) {
    const canvas = this.canvas
    canvas.dataset.solarFocus = this.solarFocus
    canvas.dataset.cameraFlight = String(solar.camera.flying)
    canvas.dataset.cameraKm = sceneFrame.eye.map(value => value.toFixed(3)).join(',')
    canvas.dataset.solarTerrain = String(solar.terrainReady)
    const showLabels = this.solarFocus === 'system' && !solar.camera.flying
    if ((showLabels && redraw) || (!showLabels && this.hasSolarLabels)) {
      canvas.dispatchEvent(new CustomEvent('solarlabels', { detail: showLabels ? solar.labels(sceneFrame) : [] }))
      this.hasSolarLabels = showLabels
    }
    if (
      solar.camera.flying ||
      (hero?.animate && this.phase === 'live' && !this.heroPaused && !this.reducedMotion.matches && !document.hidden)
    )
      this.invalidate(false)
  }

  private completeFrame(frame: RenderFrame) {
    const canvas = this.canvas
    const { peakLoupeAnimating, peakCmChanged } = frame
    if (peakLoupeAnimating && this.phase === 'live' && !this.heroPaused && !document.hidden) {
      if (peakCmChanged) this.invalidate(false)
      else this.invalidateOverlay()
    }
    canvas.dispatchEvent(new Event('renderstatus'))
    if (this.frameWaiters.size) {
      for (const resolve of this.frameWaiters) resolve()
      this.frameWaiters.clear()
    }
  }

  private renderLoupe(
    encoder: GPUCommandEncoder,
    frame: RenderFrame,
    rect: DOMRect,
    locked: SurfaceRenderer['lockedLoupe'],
  ): LoupeOverlay | null {
    if (this.peakLoupe) return this.renderPeakLoupe(encoder, frame, rect)
    const { cursor } = frame.interaction
    if (!locked && !this.canScanLoupe(frame)) return null
    const { width, height } = frame.size
    const loupeRadiusCss = locked ? locked.radiusCss : 76
    const loupeZoom = locked ? locked.zoom : this.effectiveLoupeZoom()
    const centerClientX = locked ? rect.left + locked.rx : cursor!.x
    const centerClientY = locked ? rect.top + locked.ry : cursor!.y
    let loupeMatrix = locked?.matrix ?? null
    if (!locked || locked.dirty || frame.redraw) {
      loupeMatrix = this.encodeOpticalLoupe(
        encoder,
        frame,
        rect,
        loupeRadiusCss,
        loupeZoom,
        centerClientX,
        centerClientY,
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
      this.shiftDown &&
      Boolean(frame.interaction.cursor) &&
      Boolean(frame.interaction.hover) &&
      !frame.view.flying &&
      !this.gesture?.moved &&
      this.pointers.size <= 1
    )
  }

  private renderPeakLoupe(encoder: GPUCommandEncoder, frame: RenderFrame, rect: DOMRect): LoupeOverlay | null {
    const { camera, flying } = frame.view
    const { width, height } = frame.size
    const s = this.peakLoupeState
    if (!s || !this.computed || flying || this.solarFocus !== 'earth') return null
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
    const pass = this.post.beginLoupe(encoder, frame.hdr)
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
    const { surfaceUniformBase, metresPerPixel } = frame
    writeSurfaceUniforms(this.loupeUniformValues, {
      ...surfaceUniformBase,
      matrix,
      pixelRatio: ratio,
      contourDetail: contourDetail(metresPerPixel / zoom),
    })
    this.device.queue.writeBuffer(this.loupeUniform, 0, this.loupeUniformValues)
    const loupePatches = this.earthQuadtree.selectPatches(
      this.loupePatchInstances,
      matrix,
      surfaceUniformBase.eyePos,
      LOUPE_TEXTURE_SIZE,
      LOUPE_TEXTURE_SIZE,
      ease(this.options.morph),
      this.displayedMeshRelief,
    )
    if (loupePatches > 0) {
      this.device.queue.writeBuffer(
        this.loupePatchInstanceBuffer,
        0,
        this.loupePatchInstances,
        0,
        loupePatches * EARTH_INSTANCE_FLOATS,
      )
    }
    this.drawMesh(pass, this.pipelines!.surface, this.loupeBindings, this.loupePatchInstanceBuffer, loupePatches)
  }

  private loupeBaseMatrix(camera: Camera, sceneFrame: SolarFrame | undefined, solar: SolarScene | undefined) {
    if (this.solarFocus === 'earth') return sceneFrame ? solar!.earthMatrix(sceneFrame) : cameraMatrix(camera)
    if (sceneFrame && (this.solarFocus === 'moon' || this.solarFocus === 'mars'))
      return solar!.sourceMatrix(sceneFrame, this.solarFocus)
    return null
  }

  private encodeOpticalLoupe(
    encoder: GPUCommandEncoder,
    frame: RenderFrame,
    rect: DOMRect,
    radiusCss: number,
    zoom: number,
    centerClientX: number,
    centerClientY: number,
  ) {
    const { camera, sceneFrame } = frame.view
    const solar = this.solar
    const baseMatrix = this.loupeBaseMatrix(camera, sceneFrame, solar)
    if (!baseMatrix) return null
    const [nx, ny] = this.pointerCoordinates(centerClientX, centerClientY)
    const sx = (Math.max(1, rect.width) / (2 * radiusCss)) * zoom
    const sy = (Math.max(1, rect.height) / (2 * radiusCss)) * zoom
    const matrix = zoomProjectionMatrix(baseMatrix, nx, ny, sx, sy)
    const ratio = LOUPE_TEXTURE_SIZE / (2 * radiusCss)
    const pass = this.post.beginLoupe(encoder, frame.hdr)
    if (this.solarFocus === 'earth') {
      this.drawLoupeEarth(pass, frame, matrix, ratio, zoom)
      if (sceneFrame) {
        solar!.drawLoupeSky(pass, sceneFrame, nx, ny, 1 / sx, 1 / sy)
        if (this.options.morph > 0.001) solar!.drawLoupeEarthAtmosphere(pass, sceneFrame, ease(this.options.morph))
      }
    } else if (sceneFrame && (this.solarFocus === 'moon' || this.solarFocus === 'mars')) {
      const bodyMetrics = solar!.bodyMarkerMetrics(sceneFrame, this.solarFocus, frame.clientHeight)
      const bodyMpp = (bodyMetrics.scale * solar!.bodies[this.solarFocus].radius * 1000) / zoom
      solar!.drawLoupe(pass, this.solarFocus, sceneFrame, matrix, bodyMpp, frame.hdr, ratio)
      solar!.drawLoupeSky(pass, sceneFrame, nx, ny, 1 / sx, 1 / sy)
      if (this.solarFocus === 'mars') solar!.drawLoupeMarsAtmosphere(pass, sceneFrame)
    } else if (sceneFrame) {
      solar!.drawLoupeSky(pass, sceneFrame, nx, ny, 1 / sx, 1 / sy)
    }
    pass.end()
    return matrix
  }

  private selectedLoupeOffset(view: FrameView, matrix: Float32Array | null, radius: number): [number, number] | null {
    if (!matrix) return null
    if (this.solarFocus === 'earth') {
      if (!this.selected) return null
      const eye = cameraBasis(view.camera).eye
      return this.projectLoupeSelection(this.selected.position, eye, matrix, radius, this.options.morph < 1)
    }
    if (this.solarFocus !== 'moon' && this.solarFocus !== 'mars') return null
    const selected = this.sourcePoints[this.solarFocus]
    if (!selected || !view.sceneFrame) return null
    const solar = this.solar!
    const pos = solar.sourcePosition(this.solarFocus, selected)
    const eye = solar.sourceEye(view.sceneFrame, this.solarFocus)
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

  private effectiveLoupeZoom() {
    return this.loupeZoom ?? Math.max(2.2, Math.min(5.5, 5.5 / Math.pow(Math.max(1, this.zoom), 0.16)))
  }

  private isInsideLockedLoupe(clientX: number, clientY: number, margin = 0) {
    const locked = this.lockedLoupe
    if (!locked) return false
    const rect = this.canvas.getBoundingClientRect()
    return Math.hypot(clientX - (rect.left + locked.rx), clientY - (rect.top + locked.ry)) <= locked.radiusCss + margin
  }

  private loupeWorldPoint(clientX: number, clientY: number): [number, number] {
    const locked = this.lockedLoupe
    if (!locked) return [clientX, clientY]
    const rect = this.canvas.getBoundingClientRect()
    const cx = rect.left + locked.rx,
      cy = rect.top + locked.ry
    if (Math.hypot(clientX - cx, clientY - cy) > locked.radiusCss + 4) return [clientX, clientY]
    return [cx + (clientX - cx) / locked.zoom, cy + (clientY - cy) / locked.zoom]
  }

  private shiftKey = (event: KeyboardEvent) => {
    if (event.key === 'Escape' && this.lockedLoupe) {
      this.lockedLoupe = null
      this.invalidateOverlay()
      return
    }
    const next = event.shiftKey
    if (next === this.shiftDown) return
    this.shiftDown = next
    if (this.cursor) this.invalidateOverlay()
  }

  private trackCursor(event: PointerEvent) {
    this.shiftDown = event.shiftKey
    if (event.pointerType === 'touch') this.cursor = null
    else if (this.cursor) {
      this.cursor.x = event.clientX
      this.cursor.y = event.clientY
    } else this.cursor = { x: event.clientX, y: event.clientY }
    if (this.lockedLoupe && this.pointers.size === 0 && !this.isInsideLockedLoupe(event.clientX, event.clientY, 10)) {
      this.lockedLoupe = null
    }
    this.invalidateOverlay()
  }

  private pointerLeave = () => {
    this.cursor = null
    this.invalidateOverlay()
  }

  private pointerBlur = () => {
    this.cameraHistory = undefined
    this.shiftDown = false
    this.lockedLoupe = null
    this.cursor = null
    this.pendingMove = null
    this.grab = null
    this.gesture = null
    for (const id of this.pointers.keys()) if (this.canvas.hasPointerCapture(id)) this.canvas.releasePointerCapture(id)
    this.pointers.clear()
    this.invalidateOverlay()
  }

  private pointerCoordinates(x: number, y: number): [number, number] {
    const rect = this.canvas.getBoundingClientRect()
    return [((x - rect.left) / rect.width) * 2 - 1, 1 - ((y - rect.top) / rect.height) * 2]
  }

  private getPicker() {
    const picker = (this.picker ??= new SurfacePicker(getSharedMesh()))
    picker.setSurface(
      ease(this.options.morph),
      this.terrain ? { heightAt: this.terrainHeight, exaggeration: this.displayedMeshRelief } : undefined,
    )
    return picker
  }

  private pickAt(x: number, y: number) {
    if (this.solar?.camera.flying || this.solarFocus !== 'earth') return null
    const picker = this.getPicker()
    const [nx, ny] = this.pointerCoordinates(x, y)
    const camera = this.camera()
    const result = picker.pick(nx, ny, camera)
    const frame = this.solar?.camera.frame
    if (result && frame) {
      const eye = cameraBasis(camera).eye
      const distance =
        (Math.hypot(result.position[0] - eye[0], result.position[1] - eye[1], result.position[2] - eye[2]) *
          EARTH_AXIS) /
        1000
      if (!this.solar!.visiblePoint(frame, nx, ny, 'earth', distance)) return null
    }
    return result
  }

  private clampPlaneCenter(center: Vec3): Vec3 {
    return [
      Math.max(-EQUAL_EARTH_HALF_WIDTH, Math.min(EQUAL_EARTH_HALF_WIDTH, center[0])),
      Math.max(-EQUAL_EARTH_HALF_HEIGHT, Math.min(EQUAL_EARTH_HALF_HEIGHT, center[1])),
      0,
    ]
  }

  private regrab() {
    const pointer = this.pointers.size === 1 ? [...this.pointers.values()][0] : null
    const camera = this.camera()
    let position: Vec3 | null = null
    if (pointer && this.options.morph < 1) {
      position = this.pickAt(pointer.x, pointer.y)?.position ?? null
      if (!position) {
        const [nx, ny] = this.pointerCoordinates(pointer.x, pointer.y)
        const { right, up, back, eye } = cameraBasis(camera)
        const t = Math.tan(FOV / 2)
        const dir = back.map((value, i) => -value + right[i] * nx * t * camera.aspect + up[i] * ny * t) as Vec3
        if (Math.abs(dir[2]) > 1e-6) {
          const hitT = -eye[2] / dir[2]
          if (hitT > 0) position = [eye[0] + dir[0] * hitT, eye[1] + dir[1] * hitT, 0]
        }
      }
    }
    this.grab = pointer ? { ...pointer, camera, position } : null
  }

  private pointerDown = (event: PointerEvent) => {
    if (this.solar?.camera.flying) return
    if (event.button === 2 && (this.solarFocus === 'moon' || this.solarFocus === 'mars')) return
    this.trackCursor(event)
    this.applyPendingMove()
    this.canvas.focus()
    this.canvas.setPointerCapture(event.pointerId)
    this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
    this.regrab()
    if (this.pointers.size === 1) this.gesture = { startX: event.clientX, startY: event.clientY, moved: false }
    else if (this.gesture) this.gesture.moved = true
    this.invalidateOverlay()
  }

  private pointerMove = (event: PointerEvent) => {
    this.trackCursor(event)
    const previous = this.pointers.get(event.pointerId)
    if (!previous) return
    if (this.gesture && Math.hypot(event.clientX - this.gesture.startX, event.clientY - this.gesture.startY) > 4) {
      this.gesture.moved = true
      if (this.lockedLoupe) this.lockedLoupe = null
    }
    if (this.pointers.size > 1) {
      if (this.lockedLoupe) this.lockedLoupe = null
      const other = [...this.pointers.entries()].find(([id]) => id !== event.pointerId)![1]
      const old = Math.hypot(previous.x - other.x, previous.y - other.y)
      const next = Math.hypot(event.clientX - other.x, event.clientY - other.y)
      if (old > 0) this.setZoom((this.zoom * next) / old)
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
    } else if ((!this.lockedLoupe && !this.shiftDown) || this.gesture?.moved) {
      // Mouse reports can greatly outnumber display frames. Keep the newest
      // position; solve the exact anchor once, immediately before drawing it.
      if (!this.pendingMove) this.pendingMove = { id: event.pointerId, x: event.clientX, y: event.clientY }
      else {
        this.pendingMove.x = event.clientX
        this.pendingMove.y = event.clientY
      }
    }
    this.invalidate()
  }

  private applyPendingMove() {
    const pending = this.pendingMove
    if (!pending) return
    this.pendingMove = null
    const previous = this.pointers.get(pending.id)
    if (!previous) return
    // Solve against mouse-down, not the previous frame. Returning to a cursor
    // position restores the same orientation regardless of the intervening path.
    const camera = this.grab?.camera ?? this.camera()
    if (this.options.morph < 1) {
      if (this.grab?.position) {
        const [nx, ny] = this.pointerCoordinates(pending.x, pending.y)
        this.center = this.clampPlaneCenter(grabCenter(camera, this.grab.position, nx, ny))
      }
    } else {
      this.rotation = dragGlobeRotation(
        camera,
        this.rotation,
        pending.x - (this.grab?.x ?? previous.x),
        pending.y - (this.grab?.y ?? previous.y),
        this.canvas.clientHeight,
        this.options.morph,
      )
    }
    this.pointers.set(pending.id, { x: pending.x, y: pending.y })
  }

  pickSourceAt(clientX: number, clientY: number) {
    const body = this.solarFocus
    if (body === 'earth' || body === 'system' || this.solar?.camera.flying) return
    const frame = this.solar?.camera.frame
    if (!frame) return
    const [px, py] = this.loupeWorldPoint(clientX, clientY)
    const [nx, ny] = this.pointerCoordinates(px, py)
    const point = this.solar?.pickSource(frame, body, nx, ny, Math.max(1, this.canvas.clientHeight))
    if (point) return { body, ...point }
  }

  private pointerUp = (event: PointerEvent) => {
    this.trackCursor(event)
    this.applyPendingMove()
    if (!this.pointers.has(event.pointerId)) return
    if (this.pointers.size === 1 && this.gesture && !this.gesture.moved) {
      if (this.tryLockLoupe(event)) {
        this.releasePointer(event.pointerId)
        return
      }
      const [px, py] = this.loupeWorldPoint(event.clientX, event.clientY)
      if (this.solarFocus === 'earth') {
        this.selected = this.pickAt(px, py)
        if (this.selected && this.terrain)
          this.selected.elevation = elevationAt(
            this.terrain,
            (this.selected.longitude * Math.PI) / 180,
            (this.selected.latitude * Math.PI) / 180,
          )
        this.reportPickedScore(this.selected)
      } else {
        const point = this.pickSourceAt(event.clientX, event.clientY)
        if (point) this.solarSettings?.onSourcePick(point.body, point)
      }
      if ((window.devicePixelRatio || 1) > 1.25 && this.post.isLowResActive) this.invalidate(false)
      else this.invalidateOverlay()
    }
    const wasDrag = Boolean(this.gesture?.moved)
    this.releasePointer(event.pointerId)
    if (wasDrag) this.invalidate(true)
  }

  private tryLockLoupe(event: PointerEvent) {
    if (event.button === 0 && !this.lockedLoupe && this.shiftDown && !this.solar?.camera.flying) {
      const hit =
        this.solarFocus === 'earth'
          ? this.pickAt(event.clientX, event.clientY)
          : this.pickSourceAt(event.clientX, event.clientY)
      if (hit) {
        const rect = this.canvas.getBoundingClientRect()
        this.lockedLoupe = {
          rx: event.clientX - rect.left,
          ry: event.clientY - rect.top,
          radiusCss: 76,
          zoom: this.effectiveLoupeZoom(),
          dirty: true,
        }
        this.invalidateOverlay()
        return true
      }
    }
    return false
  }

  private releasePointer(id: number) {
    this.pointers.delete(id)
    this.regrab()
    if (this.canvas.hasPointerCapture(id)) this.canvas.releasePointerCapture(id)
    if (!this.pointers.size) this.gesture = null
  }

  private reportPickedScore(selection: Selection | null) {
    if (!selection || !this.computed) this.onPick(selection, null)
    else void this.reportComputedPick(selection, this.computed)
  }

  private async reportComputedPick(selection: Selection, source: ComputedSource) {
    const device = this.computeDevice
    if (!device) return
    const address = source.layout.addressAt(selection.longitude, selection.latitude)
    const current = () => this.selected === selection && this.computed === source && this.computeDevice === device
    try {
      const code = address
        ? await readComputedScore(
            device,
            this.scoreMap!,
            this.bankSize,
            Math.floor(address.address / SIZE ** 2),
            address.x,
            address.y,
          )
        : MISSING
      if (current()) this.onPick(selection, code === MISSING ? null : code / 65534)
    } catch (error) {
      if (current()) this.onError(error instanceof Error ? error : new Error(String(error)))
    }
  }

  private pointerCancel = (event: PointerEvent) => {
    this.cursor = null
    this.invalidate()
    this.applyPendingMove()
    this.pointers.delete(event.pointerId)
    this.regrab()
    if (this.gesture) this.gesture.moved = true
    if (!this.pointers.size) this.gesture = null
  }

  private wheel = (event: WheelEvent) => {
    this.applyPendingMove()
    event.preventDefault()
    if (this.solar?.camera.flying) return
    const deltaScale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? this.canvas.clientHeight : 1
    if (event.shiftKey || this.isInsideLockedLoupe(event.clientX, event.clientY, 4)) {
      const raw = Math.abs(event.deltaY) >= Math.abs(event.deltaX) ? event.deltaY : event.deltaX
      const current = this.lockedLoupe?.zoom ?? this.effectiveLoupeZoom()
      const next = Math.max(1.5, Math.min(24, current * Math.exp(-raw * deltaScale * 0.0018)))
      this.loupeZoom = next
      if (this.lockedLoupe) {
        this.lockedLoupe.zoom = next
        this.lockedLoupe.dirty = true
      }
      this.invalidateOverlay()
      return
    }
    if (this.lockedLoupe) this.lockedLoupe = null
    const delta = event.deltaY * deltaScale
    this.setZoom(this.zoom * Math.exp(-delta * 0.001))
    this.regrab()
    this.invalidate()
  }

  private keyDown = (event: KeyboardEvent) => {
    if (this.solar?.camera.flying) return
    this.applyPendingMove()
    const panStep = 0.3 / Math.max(0.25, this.zoom)
    if (this.options.morph < 1) {
      if (event.key === 'ArrowLeft') this.center = this.clampPlaneCenter([this.center[0] - panStep, this.center[1], 0])
      else if (event.key === 'ArrowRight')
        this.center = this.clampPlaneCenter([this.center[0] + panStep, this.center[1], 0])
      else if (event.key === 'ArrowUp')
        this.center = this.clampPlaneCenter([this.center[0], this.center[1] + panStep, 0])
      else if (event.key === 'ArrowDown')
        this.center = this.clampPlaneCenter([this.center[0], this.center[1] - panStep, 0])
      else if (!this.handleCameraShortcut(event.key)) return
    } else if (event.key === 'ArrowLeft') this.rotation = orbitRotation(this.rotation, 0.12, 0)
    else if (event.key === 'ArrowRight') this.rotation = orbitRotation(this.rotation, -0.12, 0)
    else if (event.key === 'ArrowUp') this.rotation = orbitRotation(this.rotation, 0, 0.12)
    else if (event.key === 'ArrowDown') this.rotation = orbitRotation(this.rotation, 0, -0.12)
    else if (!this.handleCameraShortcut(event.key)) return
    this.regrab()
    event.preventDefault()
    this.invalidate()
  }

  private handleCameraShortcut(key: string) {
    if (key === '+' || key === '=') this.setZoom(this.zoom * 1.12)
    else if (key === '-') this.setZoom(this.zoom / 1.12)
    else if (key === 'Home') this.resetCamera()
    else return false
    return true
  }

  private setZoom(value: number) {
    this.zoom =
      this.solarFocus === 'system' ? Math.max(0.04, Math.min(22, value)) : Math.max(0.4, Math.min(1000, value))
  }

  private releaseGpuResources() {
    this.cameraHistory = undefined
    this.lockedLoupe = null
    this.peakLoupeState = null
    if (this.hasSolarLabels) this.canvas.dispatchEvent(new CustomEvent('solarlabels', { detail: [] }))
    this.hasSolarLabels = false
    this.solar?.destroy()
    this.solar = undefined
    if (this.earthOwned) this.earthTexture?.destroy()
    if (this.terrainOwned) this.terrainTexture?.destroy()
    if (this.terrainNormalsOwned) this.terrainNormalsTexture?.destroy()
    this.unsubscribeEarthTiles?.()
    this.unsubscribeEarthTiles = undefined
    this.earthTiles = undefined
    this.earthOwned = this.terrainOwned = this.terrainNormalsOwned = false
    this.earthReady = false
    this.terrainGpuReady = false
    this.releaseScoreMaps()
    this.uniformBuffer?.destroy()
    this.loupeUniform?.destroy()
    this.patchInstanceBuffer?.destroy()
    this.loupePatchInstanceBuffer?.destroy()
    this.heroBackdrop = null
    this.tilesFading = false
    this.post?.destroy()
    this.pipelines = null
  }

  private releaseScoreMaps() {
    const uniqueScoreMaps = new Set<ScoreTextures>()
    if (this.scoreMap) uniqueScoreMaps.add(this.scoreMap)
    if (this.spareScoreMap) uniqueScoreMaps.add(this.spareScoreMap)
    for (const slot of this.scoreSlots.values()) uniqueScoreMaps.add(slot.textures)
    for (const map of uniqueScoreMaps) destroyScoreTextures(map)
    this.scoreSlots.clear()
    this.activeScoreSlot = null
    this.scoreMap = null
    this.spareScoreMap = null
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.canvas.dispatchEvent(new Event('computedevicechange'))
    this.terrainRequest.abort()
    this.pendingComputed?.abort()
    this.computed = null
    this.preparedTerrain = null
    cancelAnimationFrame(this.frame)
    this.observer.disconnect()
    this.canvas.removeEventListener('pointerdown', this.pointerDown)
    this.canvas.removeEventListener('pointermove', this.pointerMove)
    this.canvas.removeEventListener('pointerleave', this.pointerLeave)
    this.canvas.removeEventListener('pointerup', this.pointerUp)
    this.canvas.removeEventListener('pointercancel', this.pointerCancel)
    this.canvas.removeEventListener('wheel', this.wheel)
    this.canvas.removeEventListener('keydown', this.keyDown)
    window.removeEventListener('keydown', this.shiftKey)
    window.removeEventListener('keyup', this.shiftKey)
    window.removeEventListener('blur', this.pointerBlur)
    document.removeEventListener('visibilitychange', this.onVisibilityChange)
    this.canvas.classList.remove('custom-cursor')
    this.releaseGpuResources()
    this.context.unconfigure()
    this.deviceErrors?.abort()
    this.deviceLease?.release()
  }
}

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

function viewRotation(longitude: number, latitude: number) {
  return orbitRotation(orbitRotation([0, 0, 0, 1], -longitude, 0), 0, latitude)
}
