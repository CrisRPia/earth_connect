import { ECV3_CDN_BASE, Ecv3TileCacheBase, type Ecv3BodyState, type Ecv3TileLoupe } from './ecv3-tile-cache.ts'
import { cameraBasis, equalEarthInverse, type Camera } from './geometry.ts'
import { intersectUnitSphere, type TileVec3 } from './virtual-tiles.ts'

const EARTH_RADIUS_M = 6_371_008.8
const EARTH_TILE_PACKS = 512 // 16 latitude bands x 32 longitude blocks (11.25° x 11.25° squares)
// Exact 512-bit presence mask of all 384 Earth land packs on R2 (128 pure-ocean squares are omitted
// on R2 and skipped client-side so browsing oceans never fires 404 requests or console errors).
const EARTH_LAND_PACK_MASK = new Uint32Array([
  0x03ff7fc0, 0xffffffff, 0xffffffff, 0xffff8ff7, 0x3fffa7f0, 0x3fffc7e3, 0xdfffe7e7, 0xffdfcfc7, 0xff7f7f8f,
  0xfd3ebe0f, 0xfc1e1f5d, 0xfc46cf01, 0xc0593600, 0x5fb03e00, 0xffffffff, 0xffffffff,
])

function hasEarthLandPack(packId: number): boolean {
  if (packId < 0 || packId >= EARTH_TILE_PACKS) return false
  return ((EARTH_LAND_PACK_MASK[packId >>> 5] >>> (packId & 31)) & 1) === 1
}

const EARTH_TILE_SLOTS_BC7 = 160
const EARTH_TILE_SLOTS_RGBA = 64
export const EARTH_TILE_BASE_COLS = 32
export const EARTH_TILE_BASE_ROWS = 16
const LEVEL_COUNT = 6 // L0 (32x16) .. L5 (1024x512, ~61 m global land)
const EARTH_DEM_RELIEF = 2.6

export class EarthTileCache extends Ecv3TileCacheBase<'earth'> {
  constructor(device: GPUDevice) {
    const slotCapacity = device.features.has('texture-compression-bc') ? EARTH_TILE_SLOTS_BC7 : EARTH_TILE_SLOTS_RGBA
    super(device, {
      bodies: ['earth'],
      baseCols: EARTH_TILE_BASE_COLS,
      baseRows: EARTH_TILE_BASE_ROWS,
      levelCount: LEVEL_COUNT,
      packCount: EARTH_TILE_PACKS,
      slotCapacity,
      fadeStride: EARTH_TILE_SLOTS_BC7,
      labelPrefix: 'Earth',
      storage: 'separate',
    })
  }

  get normalPoolTexture(): GPUTexture {
    return this.gpuPool.normalPoolTexture
  }
  set normalPoolTexture(texture: GPUTexture) {
    this.gpuPool.normalPoolTexture = texture
  }

  get pageTexture(): GPUTexture {
    return this.bodies.earth.pageTexture
  }
  get ready() {
    return this.poolAllocated && this.residentCount > 0
  }
  get attached() {
    return this.packsAttached
  }
  get residentCount() {
    const s = this.bodies.earth
    return s.residentAlbedo.size + s.residentNormal.size
  }
  get indexedCount() {
    return this.bodies.earth.index.size
  }

  protected hasPack(_body: 'earth', packId: number): boolean {
    return hasEarthLandPack(packId)
  }

  protected packIdForTile(level: number, tx: number, ty: number): number {
    return (ty >>> level) * 32 + (tx >>> level)
  }

  protected packUrl(_body: 'earth', packId: number): string {
    return `${ECV3_CDN_BASE}/ecv3/earth/earth-ecv3-p${String(packId).padStart(3, '0')}.ecv3?v=e1h`
  }

  protected demParams() {
    return { relief: EARTH_DEM_RELIEF, radiusMeters: EARTH_RADIUS_M }
  }

  protected maxPaintLevel(state: Ecv3BodyState): number {
    return state.viewMaxLevel
  }

  /**
   * Determine which Earth ECV3 tiles (61 m Sentinel-2 RGB+Alpha + 60 m Copernicus 10-bit DEM)
   * intersect the current camera (and optional loupe), lazily load visible 11.25°×11.25° packs,
   * and stream tiles with orbital prewarming + settled full-depth zoom-cone prefetching.
   */
  updateView(camera: Camera, morph: number, metresPerPixel: number, loupe?: Ecv3TileLoupe | null, viewId?: unknown) {
    if (!this.packsAttached || this.destroyed) return
    const { right, up, back, eye } = cameraBasis(camera)
    this.updateTileView(
      'earth',
      {
        eye,
        right,
        up,
        back,
        aspect: camera.aspect,
        intersect: morph >= 0.5 ? intersectUnitSphere : intersectEarthPlane,
        morph,
        planetary: false,
      },
      EARTH_RADIUS_M,
      metresPerPixel,
      loupe,
      viewId,
    )
  }
}

function intersectEarthPlane(
  eye: TileVec3,
  right: TileVec3,
  up: TileVec3,
  back: TileVec3,
  sx: number,
  sy: number,
): { lon: number; lat: number; cosIncidence: number } | null {
  const rx = right[0] * sx + up[0] * sy - back[0]
  const ry = right[1] * sx + up[1] * sy - back[1]
  const rz = right[2] * sx + up[2] * sy - back[2]
  const invLen = 1 / Math.hypot(rx, ry, rz)
  const dx = rx * invLen,
    dy = ry * invLen,
    dz = rz * invLen
  // Flat Equal Earth plane at z = 0
  if (Math.abs(dz) < 1e-6) return null
  const t = -eye[2] / dz
  if (t <= 0) return null
  const hit = equalEarthInverse(eye[0] + dx * t, eye[1] + dy * t)
  return hit ? { lon: hit.lon, lat: hit.lat, cosIncidence: Math.abs(dz) } : null
}
