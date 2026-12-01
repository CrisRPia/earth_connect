import { HIGHLIGHT_FULL, HIGHLIGHT_START } from './score-style.ts'
import {
  createDeviceCache,
  getCachedResource,
  loadSrgbMipmappedTexture,
  shaderModule,
  uploadPackedMipTexture,
} from './gpu.ts'
import { getSharedPatchMesh } from './patchMeshGpu.ts'
import { getPipelineCompileQueue, type DeferredPipeline } from './pipeline-queue.ts'
import { surfaceShader } from './surface-shader.ts'
import { EARTH_INSTANCE_FLOATS, EarthQuadtree } from './quadtreeLod.ts'
import { SIZE, worldTiles } from './world-grid.ts'
import { elevationPyramid, packRg32FloatLevels, type Terrain } from './terrain.ts'
import { buildRg32FloatTerrainTextureGpu } from './terrain-gpu-mips.ts'
import { type PreparedTerrain } from './terrain-loader.ts'
import { EARTH_TILE_BASE_COLS, EARTH_TILE_BASE_ROWS, EarthTileCache } from './earth-tiles.ts'
import { VIRTUAL_TILE_GUTTER, VIRTUAL_TILE_INNER, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

export type SurfacePipelines = {
  layout: GPUBindGroupLayout
  surface: GPURenderPipeline
  surfaceSmall?: DeferredPipeline
  annotation: DeferredPipeline
  annotationSmall?: DeferredPipeline
}
type DeviceSurfaceCache = {
  controller: AbortController
  pipelines: Map<string, Promise<SurfacePipelines>>
  earthTiles?: EarthTileCache
  terrains: WeakMap<Terrain, Promise<GPUTexture>>
  earthTextures: Map<string, Promise<GPUTexture>>
  createdTextures: GPUTexture[]
}

export const tileCount = worldTiles().length
const earthQuadtrees = new WeakMap<Terrain, EarthQuadtree>()
export function getEarthQuadtree(terrain: Terrain): EarthQuadtree {
  let tree = earthQuadtrees.get(terrain)
  if (!tree) {
    tree = EarthQuadtree.fromTerrain(terrain)
    earthQuadtrees.set(terrain, tree)
  }
  return tree
}
export const getSurfaceCache = createDeviceCache<DeviceSurfaceCache>(device => {
  const cache: DeviceSurfaceCache = {
    controller: new AbortController(),
    pipelines: new Map(),
    terrains: new WeakMap(),
    earthTextures: new Map(),
    createdTextures: [],
  }
  void device.lost.then(() => {
    cache.controller.abort()
    cache.earthTiles?.destroy()
    for (const texture of cache.createdTextures) texture.destroy()
    cache.createdTextures.length = 0
  })
  return cache
})

// Unified 8192x4096 Sentinel-2 L0 + Blue Marble ocean orbital Earth texture baked to match
// surface.wgsl's calibrateS2() curve so orbit -> 61 m uses a single dataset, season, and palette.
export const EARTH_SENTINEL2_ORBITAL_URL =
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

export function loadSharedEarthTexture(
  device: GPUDevice,
  url: string,
  signal: AbortSignal,
  maxWidth?: number,
): Promise<GPUTexture> {
  signal.throwIfAborted()
  const cache = getSurfaceCache(device)
  const key = maxWidth ? `${url}@${maxWidth}` : url
  return getCachedResource(cache.earthTextures, key, () => buildEarthTexture(device, cache, url, maxWidth), signal)
}

export function loadSharedTerrainTexture(
  device: GPUDevice,
  terrain: Terrain,
  prepared: PreparedTerrain<'rg32float'> | null,
  signal: AbortSignal,
): Promise<GPUTexture> {
  signal.throwIfAborted()
  const cache = getSurfaceCache(device)
  return getCachedResource(
    cache.terrains,
    terrain,
    async () => {
      const uploadSignal = cache.controller.signal
      const texture =
        !prepared?.levels && (terrain.stride ?? 4) === 4
          ? await buildRg32FloatTerrainTextureGpu(device, terrain, uploadSignal)
          : await uploadPackedMipTexture(
              device,
              'Numeric elevation and coast distance',
              'rg32float',
              prepared?.levels ?? packRg32FloatLevels(elevationPyramid(terrain)),
              uploadSignal,
            )
      cache.createdTextures.push(texture)
      // Drop the CPU mip pyramid once the GPU upload succeeds.
      if (prepared) prepared.levels = null
      return texture
    },
    signal,
  )
}

export function getSurfacePipelines(
  device: GPUDevice,
  banks: number,
  bankSize: number,
  filterable: boolean,
  reverseDepth: boolean,
  enableEarthTiles = true,
): Promise<SurfacePipelines> {
  const cache = getSurfaceCache(device)
  const key = `${banks}:${bankSize}:${filterable}:${reverseDepth}:${enableEarthTiles}`
  return getCachedResource(cache.pipelines, key, () =>
    compileSurfacePipelines(device, banks, bankSize, filterable, reverseDepth, enableEarthTiles),
  )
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
    vertexEntry: string,
    constants?: Record<string, number>,
    sampleCount = 4,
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
      depthWriteEnabled: true,
      depthCompare: reverseDepth ? 'greater' : 'less',
    },
    multisample: { count: sampleCount },
  })
  const smallPipeline = (
    label: string,
    entryPoint: string,
    targets: GPUColorTargetState[],
    constants?: Record<string, number>,
    sampleCount = 4,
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
    multisample: { count: sampleCount },
  })
  return { pipeline, smallPipeline }
}

async function compileSurfacePipelines(
  device: GPUDevice,
  banks: number,
  bankSize: number,
  filterable: boolean,
  reverseDepth: boolean,
  enableEarthTiles: boolean,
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
    ENABLE_EARTH_TILES: Number(enableEarthTiles),
  }
  const { pipeline, smallPipeline } = surfacePipelineDescriptors(layout, module, reverseDepth)
  const surface = await device.createRenderPipelineAsync(
    pipeline(
      '4x MSAA Earth surface',
      'surfaceFragment',
      [{ format: 'rgba16float' }],
      'surfaceVertex',
      surfaceConstants,
    ),
  )
  const compileQueue = getPipelineCompileQueue(device)
  return {
    layout: bindLayout,
    surface,
    annotation: compileQueue.register(20, () =>
      pipeline(
        'Geographic annotations',
        'annotationFragment',
        [{ format: 'rgba16float' }],
        'annotationVertex',
        undefined,
        1,
      ),
    ),
    surfaceSmall: reverseDepth
      ? compileQueue.register(40, () =>
          smallPipeline(
            '4x MSAA Earth small per-sample ellipsoid',
            'smallSurfaceFragment',
            [{ format: 'rgba16float' }],
            surfaceConstants,
          ),
        )
      : undefined,
    annotationSmall: reverseDepth
      ? compileQueue.register(60, () =>
          smallPipeline(
            'Earth small annotations',
            'smallAnnotationFragment',
            [{ format: 'rgba16float' }],
            undefined,
            1,
          ),
        )
      : undefined,
  }
}

export const getSharedMeshGpu = createDeviceCache(device => ({
  ...getSharedPatchMesh(device),
  geographicSampler: device.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'clamp-to-edge',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 4,
  }),
}))
