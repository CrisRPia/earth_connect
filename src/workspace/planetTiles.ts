import { Bc7TileEncoder } from '../shader-test/bc7-gpu.ts'
import { HeightToNormalEncoder } from '../shader-test/ecv3.ts'
import {
  ECV3_CDN_BASE,
  ECV3_TILE_MIPS,
  Ecv3TileCacheBase,
  uploadEcv3TileLayer,
  type Ecv3BodyState,
  type Ecv3TileLoupe,
} from '../shader-test/ecv3-tile-cache.ts'
import type { Ecv3ViewCamera } from '../shader-test/ecv3TileScheduler.ts'
import { intersectUnitSphere, VIRTUAL_TILE_SIZE, type TileVec3 } from '../shader-test/virtual-tiles.ts'
import { PLANET_TERRAIN_SETTINGS } from './planetTerrainMesh.ts'
import { bodyRadius } from './solarSystem.ts'

export type PlanetTileBody = 'moon' | 'mars'

export type PlanetTileView = {
  eye: TileVec3
  right: TileVec3
  up: TileVec3
  back: TileVec3
  aspect: number
  physicalMetresPerPixel: number
  loupe?: Ecv3TileLoupe | null
}

export const PLANET_TILE_PAIRS = 48
const PLANET_TILE_PAIRS_BC7 = 96

export function planetTilePairCapacity(device: GPUDevice): number {
  return device.features.has('texture-compression-bc') ? PLANET_TILE_PAIRS_BC7 : PLANET_TILE_PAIRS
}

const PLANET_TILE_PACKS = 48 // 12 latitude bands x 4 90° quarters
export const PLANET_TILE_BASE_COLS = 24
export const PLANET_TILE_BASE_ROWS = 12
const LEVEL_COUNT = 5 // L0 (24x12) .. L4 (384x192)

export class PlanetTileCache extends Ecv3TileCacheBase<PlanetTileBody> {
  readonly pairCapacity: number
  private bc7Encoder: Bc7TileEncoder | null = null
  private readonly viewCamera: Ecv3ViewCamera = {
    eye: [0, 0, 0],
    right: [1, 0, 0],
    up: [0, 1, 0],
    back: [0, 0, 1],
    aspect: 1,
    intersect: intersectUnitSphere,
    morph: 1,
    planetary: true,
  }
  poolTexture: GPUTexture

  constructor(device: GPUDevice) {
    const pairCapacity = planetTilePairCapacity(device)
    super(device, {
      bodies: ['moon', 'mars'],
      baseCols: PLANET_TILE_BASE_COLS,
      baseRows: PLANET_TILE_BASE_ROWS,
      levelCount: LEVEL_COUNT,
      packCount: PLANET_TILE_PACKS,
      slotCapacity: pairCapacity,
      fadeStride: PLANET_TILE_PAIRS_BC7,
      labelPrefix: 'Planetary',
    })
    this.pairCapacity = pairCapacity
    // Tiny placeholders until the user actually zooms into Moon or Mars (0 VRAM on Earth).
    this.poolTexture = device.createTexture({
      label: 'Planetary tile pool placeholder',
      size: [1, 1, 2],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    device.queue.writeTexture(
      { texture: this.poolTexture },
      new Uint8Array([128, 128, 128, 255, 128, 128, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1, 2],
    )
  }

  pageTexture(body: PlanetTileBody) {
    return this.bodies[body].pageTexture
  }
  ready(body: PlanetTileBody) {
    return this.poolAllocated && this.bodies[body].indexed
  }
  hasIndex(body: PlanetTileBody) {
    return this.bodies[body].indexed
  }
  residentCount(body: PlanetTileBody) {
    const state = this.bodies[body]
    return state.residentAlbedo.size + state.residentNormal.size
  }
  indexedCount(body: PlanetTileBody) {
    return this.bodies[body].index.size
  }

  protected hasPack(_body: PlanetTileBody, packId: number): boolean {
    return packId >= 0 && packId < PLANET_TILE_PACKS
  }

  protected packIdForTile(level: number, tx: number, ty: number): number {
    const band = ty >>> level
    const qCols = 6 << level
    const quarter = Math.min(3, Math.floor(tx / qCols))
    return band * 4 + quarter
  }

  protected packUrl(body: PlanetTileBody, packId: number): string {
    return `${ECV3_CDN_BASE}/ecv3/${body}/${body}-ecv3-p${String(packId).padStart(2, '0')}.ecv3?v=q92h`
  }

  protected demParams(body: PlanetTileBody) {
    return { relief: PLANET_TERRAIN_SETTINGS[body].relief, radiusMeters: bodyRadius(body) * 1000 }
  }

  protected maxPaintLevel(state: Ecv3BodyState): number {
    return Math.min(LEVEL_COUNT - 1, state.viewMaxLevel + 1)
  }

  protected ensureGpuPool() {
    if (this.poolAllocated || this.destroyed) return
    this.poolAllocated = true
    const device = this.device
    const oldTextures = [this.poolTexture, ...this.allocatePageTextures()]
    this.poolTexture = device.createTexture({
      label: this.useBc7
        ? 'Planetary ECV3 albedo + normal virtual tile cache (BC7)'
        : 'Planetary ECV3 albedo + normal virtual tile cache',
      size: [VIRTUAL_TILE_SIZE, VIRTUAL_TILE_SIZE, this.pairCapacity * 2],
      mipLevelCount: ECV3_TILE_MIPS,
      format: this.useBc7 ? 'bc7-rgba-unorm' : 'rgba8unorm',
      usage: this.useBc7
        ? GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
        : GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    })
    if (this.useBc7) {
      this.bc7Encoder = new Bc7TileEncoder(device, VIRTUAL_TILE_SIZE, ECV3_TILE_MIPS, 'rgba8unorm')
    }
    this.heightEncoder = new HeightToNormalEncoder(device, VIRTUAL_TILE_SIZE)
    this.notifyTexturesChanged()
    this.retireOldTextures(oldTextures)
  }

  protected uploadAlbedoSlot(slotIndex: number, bitmap: ImageBitmap) {
    uploadEcv3TileLayer(this.device, this.bc7Encoder, this.poolTexture, slotIndex, bitmap, {
      mipLabel: 'ECV3 albedo mipmaps',
      bc7Label: 'ECV3 albedo BC7 upload',
    })
  }

  protected uploadNormalSlot(slotIndex: number, encoder: GPUCommandEncoder, normalSrc: GPUTexture) {
    uploadEcv3TileLayer(this.device, this.bc7Encoder, this.poolTexture, slotIndex + this.pairCapacity, normalSrc, {
      mipLabel: 'ECV3 normal mipmaps',
      bc7Label: 'ECV3 normal BC7 upload',
      encoder,
    })
  }

  /**
   * Determine visible Moon or Mars tiles in body-local unit-sphere camera space,
   * lazily load visible 15°x90° ECV3 packs over HTTP, and stream decoupled
   * AVIF albedo + 10-bit height-derived normal tiles across L0..L4 with full-depth
   * settled zoom-cone prefetching.
   */
  updateView(body: PlanetTileBody, view: PlanetTileView, radiusMetres: number) {
    if (!this.packsAttached || this.destroyed) return
    const camera = this.viewCamera
    camera.eye = view.eye
    camera.right = view.right
    camera.up = view.up
    camera.back = view.back
    camera.aspect = view.aspect
    this.updateTileView(body, camera, radiusMetres, view.physicalMetresPerPixel, view.loupe)
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.destroyBase()
    this.bc7Encoder?.destroy()
    this.bc7Encoder = null
    this.poolTexture.destroy()
  }
}
