import type { Vec3 } from '../shader-test/geometry.ts'
import { loadSrgbMipmappedTexture, raceAbort, uploadBuffer, writeTextureChunkedAsync } from '../shader-test/gpu.ts'
import { createPatchMesh, PlanetCubeQuadtree } from '../shader-test/quadtreeLod.ts'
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
import type { PlanetPipelines } from './planetTerrainPipelines.ts'
import type { PlanetTileCache } from './planetTiles.ts'
import { bodyRadius } from './solarSystem.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'

export const sharedPatchMesh = createPatchMesh()

export type SharedBodyTerrain = {
  radius: number
  getMesh: () => PlanetPickingMesh
  positionAt: (longitude: number, latitude: number) => Vec3
  quadtree: PlanetCubeQuadtree
  patchVertices: GPUBuffer
  patchIndices: GPUBuffer
  heights: GPUTexture
  sampler: GPUSampler
}

type DevicePlanetCache = {
  controller: AbortController
  pipelines?: Promise<PlanetPipelines>
  patchVertices?: GPUBuffer
  patchIndices?: GPUBuffer
  albedoSampler?: GPUSampler
  fallbackAlbedo?: GPUTexture
  planetTiles?: PlanetTileCache
  bodies: WeakMap<Terrain, Promise<SharedBodyTerrain>>
  albedos: Map<string, Promise<GPUTexture>>
  created: SharedBodyTerrain[]
  createdAlbedos: Set<GPUTexture>
}

const planetCache = new WeakMap<GPUDevice, DevicePlanetCache>()

export function getPlanetCache(device: GPUDevice): DevicePlanetCache {
  const existing = planetCache.get(device)
  if (existing) return existing
  const entry: DevicePlanetCache = {
    controller: new AbortController(),
    bodies: new WeakMap(),
    albedos: new Map(),
    created: [],
    createdAlbedos: new Set(),
  }
  planetCache.set(device, entry)
  void device.lost.then(() => {
    entry.controller.abort()
    entry.patchVertices?.destroy()
    entry.patchIndices?.destroy()
    entry.fallbackAlbedo?.destroy()
    entry.planetTiles?.destroy()
    for (const item of entry.created) item.heights.destroy()
    for (const texture of entry.createdAlbedos) texture.destroy()
    entry.created.length = 0
    entry.createdAlbedos.clear()
    planetCache.delete(device)
  })
  return entry
}

function getFallbackAlbedo(device: GPUDevice): GPUTexture {
  const cache = getPlanetCache(device)
  if (!cache.fallbackAlbedo) {
    const texture = device.createTexture({
      label: 'Planetary albedo fallback',
      size: [1, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    device.queue.writeTexture({ texture }, new Uint8Array([255, 255, 255, 0]), {}, [1, 1])
    cache.fallbackAlbedo = texture
  }
  return cache.fallbackAlbedo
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
  let pending = cache.albedos.get(key)
  if (!pending) {
    pending = buildBodyAlbedo(device, cache, body, url, maxWidth)
    cache.albedos.set(key, pending)
    void pending.catch(() => {
      if (cache.albedos.get(key) === pending) cache.albedos.delete(key)
    })
  }
  return raceAbort(pending, signal)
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
  let pending = cache.bodies.get(cacheKey)
  if (!pending) {
    pending = (async () => {
      const source = cacheKey.pixels.byteLength ? prepared : await reloadSource(cache.controller.signal)
      const { terrain } = source
      const radius = bodyRadius(body)
      const quadtree = PlanetCubeQuadtree.fromTerrain(terrain, radius)
      let heights: GPUTexture
      const { signal: uploadSignal } = cache.controller
      if (!source.levels && (terrain.stride ?? 4) === 2 && terrain.polarSmoothed) {
        heights = await buildRg8UnormTerrainTextureGpu(
          device,
          terrain,
          `${body} numeric terrain grid`,
          cache.controller.signal,
        )
      } else {
        const levels = source.levels ?? packRg8Levels(elevationPyramid(terrain, true))
        heights = device.createTexture({
          label: `${body} numeric terrain grid`,
          size: [terrain.width, terrain.height],
          mipLevelCount: levels.length,
          format: 'rg8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        })
        try {
          for (const [mipLevel, { data, width, height }] of levels.entries()) {
            await writeTextureChunkedAsync(
              device.queue,
              { texture: heights, mipLevel, width, height, bytesPerPixel: 2 },
              data,
              { signal: uploadSignal },
            )
          }
        } catch (error) {
          heights.destroy()
          throw error
        }
      }
      const patchVertices = (cache.patchVertices ??= uploadBuffer(
        device,
        'Planetary quadtree patch vertices',
        sharedPatchMesh.vertices,
        GPUBufferUsage.VERTEX,
      ))
      const patchIndices = (cache.patchIndices ??= uploadBuffer(
        device,
        'Planetary quadtree patch indices',
        sharedPatchMesh.indices,
        GPUBufferUsage.INDEX,
      ))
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
        patchVertices,
        patchIndices,
        sampler,
      }
      cache.created.push(shared)
      // Packed mip levels are no longer needed once resident on the GPU; raw pixels stay until
      // the lazy CPU picking mesh is built on first pick.
      source.levels = null
      return shared
    })()
    cache.bodies.set(cacheKey, pending)
    void pending.catch(() => {
      if (cache.bodies.get(cacheKey) === pending) cache.bodies.delete(cacheKey)
    })
  }
  return raceAbort(pending, signal)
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
  const albedoPromise = assetUrl(`textures/${body}-albedo.webp`, signal)
    .then(webpUrl => loadSharedBodyAlbedo(device, body, webpUrl, signal, maxWidth))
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
