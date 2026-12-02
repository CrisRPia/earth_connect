import type { Vec3 } from '../shader-test/geometry.ts'
import {
  createDeviceCache,
  createSolidTexture,
  getCachedResource,
  loadSrgbMipmappedTexture,
  uploadPackedMipTexture,
} from '../shader-test/gpu.ts'
import { getSharedPatchMesh } from '../shader-test/patchMeshGpu.ts'
import { PlanetCubeQuadtree } from '../shader-test/quadtreeLod.ts'
import { elevationPyramid, packRg8Levels, type Terrain } from '../shader-test/terrain.ts'
import { buildRg8UnormTerrainTextureGpu } from '../shader-test/terrain-gpu-mips.ts'
import { loadPreparedTerrain, type PreparedTerrain } from '../shader-test/terrain-loader.ts'
import type { TerrainLoader } from './earthWorkspaceResources.ts'
import {
  buildPlanetPickingMesh,
  samplePlanetPosition,
  type PlanetPickingMesh,
  type TerrainBody,
} from './planetTerrainMesh.ts'
import type { PlanetTileCache } from './planetTiles.ts'
import { bodyRadius } from './solarSystem.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'

export type SharedBodyTerrain = {
  radius: number
  getMesh: () => PlanetPickingMesh
  positionAt: (longitude: number, latitude: number) => Vec3
  quadtree: PlanetCubeQuadtree
  patchMesh: ReturnType<typeof getSharedPatchMesh>
  heights: GPUTexture
  sampler: GPUSampler
}

type DevicePlanetCache = {
  controller: AbortController
  albedoSampler?: GPUSampler
  fallbackAlbedo?: GPUTexture
  planetTiles?: PlanetTileCache
  bodies: WeakMap<Terrain, Promise<SharedBodyTerrain>>
  albedos: Map<string, Promise<GPUTexture>>
  created: SharedBodyTerrain[]
  createdAlbedos: Set<GPUTexture>
}

export const getPlanetCache = createDeviceCache<DevicePlanetCache>(device => {
  const entry: DevicePlanetCache = {
    controller: new AbortController(),
    bodies: new WeakMap(),
    albedos: new Map(),
    created: [],
    createdAlbedos: new Set(),
  }
  void device.lost.then(() => {
    entry.controller.abort()
    entry.fallbackAlbedo?.destroy()
    entry.planetTiles?.destroy()
    for (const item of entry.created) item.heights.destroy()
    for (const texture of entry.createdAlbedos) texture.destroy()
    entry.created.length = 0
    entry.createdAlbedos.clear()
  })
  return entry
})

function getFallbackAlbedo(device: GPUDevice) {
  const cache = getPlanetCache(device)
  return (cache.fallbackAlbedo ??= createSolidTexture(
    device,
    'Planetary albedo fallback',
    'rgba8unorm-srgb',
    new Uint8Array([255, 255, 255, 0]),
  ))
}

async function buildBodyAlbedo(
  device: GPUDevice,
  cache: DevicePlanetCache,
  body: TerrainBody,
  url: string,
  maxWidth: number | undefined,
): Promise<GPUTexture> {
  const texture = await loadSrgbMipmappedTexture(device, url, cache.controller.signal, {
    label: `${body} global albedo`,
    mipLabel: `Build ${body} albedo mipmaps`,
    downloadErrorMessage: `${body} albedo download failed.`,
    maxWidth,
    addressModeU: 'repeat',
  })
  cache.createdAlbedos.add(texture)
  return texture
}

function loadSharedBodyAlbedo(
  device: GPUDevice,
  body: TerrainBody,
  url: string,
  signal: AbortSignal,
  maxWidth?: number,
): Promise<GPUTexture> {
  signal.throwIfAborted()
  const cache = getPlanetCache(device)
  const key = maxWidth ? `${url}@${maxWidth}` : url
  return getCachedResource(cache.albedos, key, () => buildBodyAlbedo(device, cache, body, url, maxWidth), signal)
}

async function getSharedBodyTerrain(
  device: GPUDevice,
  body: TerrainBody,
  prepared: PreparedTerrain<'rg8unorm'>,
  reloadSource: (signal: AbortSignal) => Promise<PreparedTerrain<'rg8unorm'>>,
  signal: AbortSignal,
): Promise<SharedBodyTerrain> {
  signal.throwIfAborted()
  const cache = getPlanetCache(device)
  // Always key by the original prepared.terrain identity so recovery re-decoding on a replacement
  // device is deduplicated across concurrent and subsequent scenes.
  const cacheKey = prepared.terrain
  return getCachedResource(
    cache.bodies,
    cacheKey,
    async () => {
      const source = cacheKey.pixels.byteLength ? prepared : await reloadSource(cache.controller.signal)
      const { terrain } = source
      const radius = bodyRadius(body)
      const quadtree = PlanetCubeQuadtree.fromTerrain(terrain, radius)
      const patchMesh = getSharedPatchMesh(device)
      const { signal: uploadSignal } = cache.controller
      const label = `${body} numeric terrain grid`
      const heights =
        !source.levels && (terrain.stride ?? 4) === 2 && terrain.polarSmoothed
          ? await buildRg8UnormTerrainTextureGpu(device, terrain, label, uploadSignal)
          : await uploadPackedMipTexture(
              device,
              label,
              'rg8unorm',
              source.levels ?? packRg8Levels(elevationPyramid(terrain, true)),
              uploadSignal,
            )
      const sampler = device.createSampler({
        addressModeU: 'repeat',
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
      })
      let mesh: PlanetPickingMesh | undefined
      const getMesh = () => {
        if (!mesh) {
          mesh = buildPlanetPickingMesh(body, terrain)
          if (terrain.pixels.byteLength) terrain.pixels = new Uint8ClampedArray(0)
        }
        return mesh
      }
      const positionAt = (longitude: number, latitude: number): Vec3 =>
        mesh ? mesh.positionAt(longitude, latitude) : samplePlanetPosition(body, terrain, longitude, latitude)
      const shared: SharedBodyTerrain = {
        radius,
        getMesh,
        positionAt,
        quadtree,
        heights,
        patchMesh,
        sampler,
      }
      cache.created.push(shared)
      // Packed mip levels are no longer needed once resident on the GPU; schedule idle conversion
      // so raw 16 MiB elevation grids are released even in non-picking scenes (e.g. landing hero).
      source.levels = null
      if (typeof requestIdleCallback === 'function' && terrain.pixels.byteLength) {
        const idleId = requestIdleCallback(
          () => {
            if (!uploadSignal.aborted) getMesh()
          },
          { timeout: 2000 },
        )
        uploadSignal.addEventListener('abort', () => cancelIdleCallback(idleId), { once: true })
      }
      return shared
    },
    signal,
  )
}

type PlanetAssetSource = {
  device: GPUDevice
  signal: AbortSignal
  assetUrl: WorkspaceAssets['url']
  loadTerrain?: TerrainLoader
  albedoMaxWidths?: Partial<Record<TerrainBody, number>>
}

export async function loadPlanetAssets(body: TerrainBody, source: PlanetAssetSource) {
  const { device, signal, assetUrl, loadTerrain, albedoMaxWidths } = source
  const terrainPath = `textures/${body}-terrain.bin`
  const terrainPromise = loadTerrain
    ? loadTerrain(terrainPath, 'rg8unorm', s => assetUrl(terrainPath, s), signal)
    : assetUrl(terrainPath, signal).then(url => loadPreparedTerrain(url, 'rg8unorm', signal))
  const maxWidth = albedoMaxWidths?.[body]
  const albedoPromise = assetUrl(`textures/${body}-albedo.avif`, signal)
    .then(avifUrl => loadSharedBodyAlbedo(device, body, avifUrl, signal, maxWidth))
    .catch(() => {
      if (signal.aborted) throw signal.reason
      return getFallbackAlbedo(device)
    })
  const [prepared, albedo] = await Promise.all([terrainPromise, albedoPromise])
  signal.throwIfAborted()
  const reloadSource = async (reloadSignal: AbortSignal) =>
    loadPreparedTerrain(await assetUrl(terrainPath, reloadSignal), 'rg8unorm', reloadSignal)
  return { shared: await getSharedBodyTerrain(device, body, prepared, reloadSource, signal), albedo }
}
