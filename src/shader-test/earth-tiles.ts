import { Bc7TileEncoder } from './bc7-gpu.ts'
import { HeightToNormalEncoder } from './ecv3.ts'
import {
  ECV3_CDN_BASE,
  ECV3_TILE_MIPS,
  Ecv3TileCacheBase,
  uploadEcv3TileLayer,
  type Ecv3BodyState,
  type Ecv3TileJob,
} from './ecv3-tile-cache.ts'
import { cameraBasis, equalEarthInverse, FOV, type Camera, type Vec3 } from './geometry.ts'
import { intersectUnitSphere, VIRTUAL_TILE_INNER, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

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
  private bc7SrgbEncoder: Bc7TileEncoder | null = null
  private bc7LinearEncoder: Bc7TileEncoder | null = null

  poolTexture: GPUTexture
  normalPoolTexture: GPUTexture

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
    })
    this.poolTexture = device.createTexture({
      label: 'Earth ECV3 albedo pool placeholder',
      size: [1, 1, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    device.queue.writeTexture({ texture: this.poolTexture }, new Uint8Array([18, 30, 42, 255]), {}, [1, 1, 1])
    this.normalPoolTexture = device.createTexture({
      label: 'Earth ECV3 normal pool placeholder',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    device.queue.writeTexture({ texture: this.normalPoolTexture }, new Uint8Array([128, 128, 255, 255]), {}, [1, 1, 1])
  }

  get pageTexture(): GPUTexture {
    return this.bodies.earth.pageTexture
  }
  get ready() {
    return this.poolAllocated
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

  protected ensureGpuPool() {
    if (this.poolAllocated || this.destroyed) return
    this.poolAllocated = true
    const device = this.device
    const oldTextures = [...this.allocatePageTextures(), this.poolTexture, this.normalPoolTexture]
    const poolUsage = this.useBc7
      ? GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
      : GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT
    this.poolTexture = device.createTexture({
      label: this.useBc7
        ? 'Earth ECV3 61m albedo virtual tile cache (BC7)'
        : 'Earth ECV3 61m albedo virtual tile cache',
      size: [VIRTUAL_TILE_SIZE, VIRTUAL_TILE_SIZE, this.slotCapacity],
      mipLevelCount: ECV3_TILE_MIPS,
      format: this.useBc7 ? 'bc7-rgba-unorm-srgb' : 'rgba8unorm-srgb',
      usage: poolUsage,
    })
    this.normalPoolTexture = device.createTexture({
      label: this.useBc7
        ? 'Earth ECV3 60m DEM normal virtual tile cache (BC7)'
        : 'Earth ECV3 60m DEM normal virtual tile cache',
      size: [VIRTUAL_TILE_SIZE, VIRTUAL_TILE_SIZE, this.slotCapacity],
      mipLevelCount: ECV3_TILE_MIPS,
      format: this.useBc7 ? 'bc7-rgba-unorm' : 'rgba8unorm',
      usage: poolUsage,
    })
    if (this.useBc7) {
      this.bc7SrgbEncoder = new Bc7TileEncoder(device, VIRTUAL_TILE_SIZE, ECV3_TILE_MIPS, 'rgba8unorm-srgb')
      this.bc7LinearEncoder = new Bc7TileEncoder(device, VIRTUAL_TILE_SIZE, ECV3_TILE_MIPS, 'rgba8unorm')
    }
    this.heightEncoder = new HeightToNormalEncoder(device, VIRTUAL_TILE_SIZE)
    this.notifyTexturesChanged()
    this.retireOldTextures(oldTextures)
  }

  protected uploadAlbedoSlot(slotIndex: number, bitmap: ImageBitmap) {
    uploadEcv3TileLayer(
      this.device,
      this.bc7SrgbEncoder,
      this.poolTexture,
      slotIndex,
      bitmap,
      'Earth ECV3 albedo mipmaps',
      'Earth ECV3 albedo BC7 upload',
    )
  }

  protected uploadNormalSlot(slotIndex: number, encoder: GPUCommandEncoder, normalSrc: GPUTexture) {
    uploadEcv3TileLayer(
      this.device,
      this.bc7LinearEncoder,
      this.normalPoolTexture,
      slotIndex,
      normalSrc,
      'Earth ECV3 normal mipmaps',
      'Earth ECV3 normal BC7 upload',
      encoder,
    )
  }

  /**
   * Determine which Earth ECV3 tiles (61 m Sentinel-2 RGB+Alpha + 60 m Copernicus 10-bit DEM)
   * intersect the current camera (and optional loupe), lazily load visible 11.25°×11.25° packs,
   * and stream tiles with orbital prewarming + settled full-depth zoom-cone prefetching.
   */
  updateView(
    camera: Camera,
    morph: number,
    metresPerPixel: number,
    loupe?: { lon: number; lat: number; zoom: number } | null,
  ) {
    if (!this.packsAttached || this.destroyed) return
    this.pausedForFlight = false
    const state = this.bodies.earth
    const l0TexelM = (2 * Math.PI * EARTH_RADIUS_M) / (EARTH_TILE_BASE_COLS * VIRTUAL_TILE_INNER) // ~2461 m/px
    const entryThreshold = l0TexelM * 2.75 // ~6770 m/px (matches shader tileMip 1.45 fade-in)
    const prewarmThreshold = l0TexelM * 3.8 // ~9350 m/px (warms L0 packs before fade-in)

    const { right, up, back, eye } = cameraBasis(camera)
    let panSpeed = 0
    let velX = 0
    let velY = 0
    let velZ = 0
    if (state.lastEye) {
      velX = eye[0] - state.lastEye[0]
      velY = eye[1] - state.lastEye[1]
      velZ = eye[2] - state.lastEye[2]
      panSpeed = Math.hypot(velX, velY, velZ)
    }
    const zoomRatio = Number.isFinite(state.lastMpp) && metresPerPixel > 0 ? state.lastMpp / metresPerPixel : 1
    const cameraMoved = state.lastEye === null || panSpeed > 1e-4 || Math.abs(zoomRatio - 1) > 0.015
    this.scheduleConePrefetch(cameraMoved)
    state.lastEye = [eye[0], eye[1], eye[2]]
    state.lastMpp = metresPerPixel

    const loupeMpp = loupe ? metresPerPixel / Math.max(1, loupe.zoom) : Infinity
    if (Math.min(metresPerPixel, loupeMpp) > prewarmThreshold) {
      this.pendingQueue.length = 0
      this.activeDemand.clear()
      this.pruneStaleReadyUploads()
      if (this.coneSettled) {
        const centerHit = intersectEarth(eye, right, up, back, 0, 0, morph)
        if (centerHit) this.prefetchZoomCone('earth', centerHit.lon, centerHit.lat, 0)
      }
      return
    }

    const tanHalf = Math.tan(FOV / 2)
    const frame = ++this.frameCounter
    const desiredAlbedo = new Map<number, Ecv3TileJob<'earth'>>()
    const desiredNormal = new Map<number, Ecv3TileJob<'earth'>>()
    let maxRequestedLevel = 0
    let onscreenTargetMissing = 0

    const isZoomingIn = zoomRatio > 1.02
    const isFastZooming = zoomRatio > 1.08 || zoomRatio < 0.92
    const zoomSuppressing = this.updateZoomSettle(performance.now(), isFastZooming)

    const requestPoint = (
      lon: number,
      lat: number,
      mpp: number,
      distSq: number,
      halo: number,
      prioBias = 0,
      maxLevelCap = LEVEL_COUNT - 1,
      includeParent = false,
      onscreen = false,
    ) => {
      if (mpp > prewarmThreshold) return
      const u = (((lon / (2 * Math.PI) + 0.5) % 1) + 1) % 1
      const v = Math.max(0, Math.min(0.999999, 0.5 - lat / Math.PI))
      const rawLevel = mpp > entryThreshold ? 0 : Math.ceil(Math.log2(l0TexelM / Math.max(mpp, 1)) + 0.55)
      const targetLevel = Math.max(0, Math.min(maxLevelCap, rawLevel))
      if (prioBias === 0 && targetLevel > maxRequestedLevel) maxRequestedLevel = targetLevel

      const levelSpecs: [number, number][] = [[0, -10]]
      if (targetLevel >= 1) levelSpecs.push([targetLevel, 0])
      if (includeParent && targetLevel >= 2) levelSpecs.push([targetLevel - 1, 6])

      for (const [level, levelBias] of levelSpecs) {
        const cols = EARTH_TILE_BASE_COLS << level
        const rows = EARTH_TILE_BASE_ROWS << level
        const cx = Math.floor(u * cols) % cols
        const cy = Math.max(0, Math.min(rows - 1, Math.floor(v * rows)))
        const radius = level === targetLevel ? halo : 0
        const isPrimary = onscreen && prioBias === 0 && (level === 0 || level === targetLevel)
        for (let dy = -radius; dy <= radius; dy++) {
          const ty = cy + dy
          if (ty < 0 || ty >= rows) continue
          for (let dx = -radius; dx <= radius; dx++) {
            const tx = (cx + dx + cols) % cols
            const basePrio = prioBias + levelBias + distSq + (dx * dx + dy * dy) * 0.35
            if (this.enqueueDesiredTile('earth', desiredAlbedo, desiredNormal, 0, level, tx, ty, basePrio, isPrimary)) {
              onscreenTargetMissing++
            }
            if (
              this.enqueueDesiredTile(
                'earth',
                desiredAlbedo,
                desiredNormal,
                1,
                level,
                tx,
                ty,
                basePrio + 0.4,
                isPrimary,
              )
            ) {
              onscreenTargetMissing++
            }
          }
        }
      }
    }

    if (metresPerPixel <= prewarmThreshold) {
      const prewarmOnly = metresPerPixel > entryThreshold
      const gridN = prewarmOnly ? 5 : 15
      const extent = prewarmOnly ? 0.65 : 1.24
      const offscreenRays: { lon: number; lat: number; effectiveMpp: number; prio: number }[] = []
      const onscreenRays: { lon: number; lat: number; effectiveMpp: number; prio: number }[] = []
      for (let gy = 0; gy < gridN; gy++) {
        const ndcY = ((gy / (gridN - 1)) * 2 - 1) * extent
        for (let gx = 0; gx < gridN; gx++) {
          const ndcX = ((gx / (gridN - 1)) * 2 - 1) * extent
          const hit = intersectEarth(eye, right, up, back, ndcX * tanHalf * camera.aspect, ndcY * tanHalf, morph)
          if (!hit) continue
          const effectiveMpp = metresPerPixel / Math.max(0.45, hit.cosIncidence)
          const isOffscreen = Math.abs(ndcX) > 1.02 || Math.abs(ndcY) > 1.02
          if (isOffscreen) {
            offscreenRays.push({ lon: hit.lon, lat: hit.lat, effectiveMpp, prio: ndcX * ndcX + ndcY * ndcY + 4.0 })
          } else {
            onscreenRays.push({ lon: hit.lon, lat: hit.lat, effectiveMpp, prio: ndcX * ndcX + ndcY * ndcY })
            requestPoint(
              hit.lon,
              hit.lat,
              effectiveMpp,
              ndcX * ndcX + ndcY * ndcY,
              0,
              prewarmOnly ? 80 : 0,
              prewarmOnly ? 0 : LEVEL_COUNT - 1,
              false,
              true,
            )
          }
        }
      }

      if (!prewarmOnly && !zoomSuppressing && onscreenTargetMissing === 0) {
        for (const r of onscreenRays) {
          requestPoint(r.lon, r.lat, r.effectiveMpp, r.prio, 0, 20, LEVEL_COUNT - 1, true, false)
        }
        for (const r of offscreenRays) {
          requestPoint(r.lon, r.lat, r.effectiveMpp, r.prio, 0, 40, LEVEL_COUNT - 1, false, false)
        }
        if (morph >= 0.5 && panSpeed > 0.0004) {
          const lookAhead = Math.min(18, 0.35 / Math.max(panSpeed, 0.001))
          const predEye: Vec3 = [eye[0] + velX * lookAhead, eye[1] + velY * lookAhead, eye[2] + velZ * lookAhead]
          const hit = intersectUnitSphere(predEye, right, up, back, 0, 0)
          if (hit) requestPoint(hit.lon, hit.lat, metresPerPixel, 0.25, 1, 90, LEVEL_COUNT - 1, false, false)
        }
        if (isZoomingIn || !cameraMoved) {
          const centerHit = intersectEarth(eye, right, up, back, 0, 0, morph)
          if (centerHit) {
            requestPoint(
              centerHit.lon,
              centerHit.lat,
              metresPerPixel * 0.48,
              0,
              0,
              isZoomingIn ? 75 : 115,
              LEVEL_COUNT - 1,
              false,
              false,
            )
            if (this.coneSettled && maxRequestedLevel < LEVEL_COUNT - 1) {
              this.prefetchZoomCone('earth', centerHit.lon, centerHit.lat, maxRequestedLevel + 1)
            }
          }
        }
      } else if (prewarmOnly && this.coneSettled && onscreenTargetMissing === 0) {
        const centerHit = intersectEarth(eye, right, up, back, 0, 0, morph)
        if (centerHit) this.prefetchZoomCone('earth', centerHit.lon, centerHit.lat, 1)
      }
    }

    if (loupe && loupeMpp <= entryThreshold) {
      requestPoint(loupe.lon, loupe.lat, loupeMpp, -2, 1, 0, LEVEL_COUNT - 1, false, true)
    }

    this.commitViewDemand('earth', desiredAlbedo, desiredNormal, maxRequestedLevel, zoomSuppressing, frame)
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.destroyBase()
    this.bc7SrgbEncoder?.destroy()
    this.bc7SrgbEncoder = null
    this.bc7LinearEncoder?.destroy()
    this.bc7LinearEncoder = null
    this.poolTexture.destroy()
    this.normalPoolTexture.destroy()
  }
}

function intersectEarth(
  eye: Vec3,
  right: Vec3,
  up: Vec3,
  back: Vec3,
  sx: number,
  sy: number,
  morph: number,
): { lon: number; lat: number; cosIncidence: number } | null {
  if (morph >= 0.5) return intersectUnitSphere(eye, right, up, back, sx, sy)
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
