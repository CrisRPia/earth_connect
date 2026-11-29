import { HIGHLIGHT_FULL, HIGHLIGHT_START } from './score-style.ts'
import { loadSrgbMipmappedTexture, raceAbort, shaderModule, uploadBuffer, writeTextureChunkedAsync } from './gpu.ts'
import { getPipelineCompileQueue, type DeferredPipeline } from './pipeline-queue.ts'
import { surfaceShader } from './surface-shader.ts'
import { createMesh } from './geometry.ts'
import { createPatchMesh, EARTH_INSTANCE_FLOATS, EarthQuadtree } from './quadtreeLod.ts'
import { SIZE, worldTiles } from './world-grid.ts'
import { elevationPyramid, packRg32FloatLevels, type Terrain } from './terrain.ts'
import { buildRg32FloatTerrainTextureGpu } from './terrain-gpu-mips.ts'
import { type PreparedTerrain } from './terrain-loader.ts'
import { EARTH_TILE_BASE_COLS, EARTH_TILE_BASE_ROWS, EarthTileCache } from './earth-tiles.ts'
import { VIRTUAL_TILE_GUTTER, VIRTUAL_TILE_INNER, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

export type SurfacePipelines = {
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

export const tileCount = worldTiles().length
let sharedMesh: ReturnType<typeof createMesh> | null = null
export function getSharedMesh() {
  return (sharedMesh ??= createMesh())
}
export const sharedPatchMesh = createPatchMesh()
const earthQuadtrees = new WeakMap<Terrain, EarthQuadtree>()
export function getEarthQuadtree(terrain: Terrain): EarthQuadtree {
  let tree = earthQuadtrees.get(terrain)
  if (!tree) {
    tree = EarthQuadtree.fromTerrain(terrain)
    earthQuadtrees.set(terrain, tree)
  }
  return tree
}
const surfaceCache = new WeakMap<GPUDevice, DeviceSurfaceCache>()

export function getSurfaceCache(device: GPUDevice): DeviceSurfaceCache {
  let entry = surfaceCache.get(device)
  if (!entry) {
    const controller = new AbortController()
    const createdTextures: GPUTexture[] = []
    const cache: DeviceSurfaceCache = {
      controller,
      pipelines: new Map(),
      terrains: new WeakMap(),
      earthTextures: new Map(),
      createdTextures,
    }
    entry = cache
    surfaceCache.set(device, cache)
    void device.lost.then(() => {
      controller.abort()
      cache.mesh?.vertexBuffer.destroy()
      cache.mesh?.indexBuffer.destroy()
      cache.earthTiles?.destroy()
      for (const texture of createdTextures) texture.destroy()
      createdTextures.length = 0
      surfaceCache.delete(device)
    })
  }
  return entry
}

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

export function loadSharedTerrainTexture(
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
            { texture, mipLevel: index, width: level.width, height: level.height, bytesPerPixel: 8 },
            level.data,
            { signal: cache.controller.signal },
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

export function getSurfacePipelines(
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
    vertexEntry: string,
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
      depthWriteEnabled: true,
      depthCompare: reverseDepth ? 'greater' : 'less',
    },
    multisample: { count: 4 },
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
      'surfaceVertex',
      surfaceConstants,
    ),
  )
  const compileQueue = getPipelineCompileQueue(device)
  return {
    layout: bindLayout,
    surface,
    annotation: compileQueue.register(20, () =>
      pipeline('Geographic annotations', 'annotationFragment', [{ format: 'rgba16float' }], 'annotationVertex'),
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
        'annotationVertex',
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

export function getSharedMeshGpu(device: GPUDevice): SharedMeshGpu {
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
