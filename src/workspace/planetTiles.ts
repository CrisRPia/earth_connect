import { Bc7TileEncoder } from '../shader-test/bc7-gpu.ts'
import { ecv3TileKey, HeightToNormalEncoder } from '../shader-test/ecv3.ts'
import {
  ECV3_CDN_BASE,
  ECV3_TILE_MIPS,
  Ecv3TileCacheBase,
  uploadEcv3TileLayer,
  type Ecv3BodyState,
  type Ecv3TileJob,
} from '../shader-test/ecv3-tile-cache.ts'
import { FOV } from '../shader-test/geometry.ts'
import {
  intersectUnitSphere,
  VIRTUAL_TILE_INNER,
  VIRTUAL_TILE_SIZE,
  type TileVec3,
} from '../shader-test/virtual-tiles.ts'
import { PLANET_TERRAIN_SETTINGS } from './planetTerrainMesh.ts'
import { bodyRadius } from './solarSystem.ts'

export type PlanetTileBody = 'moon' | 'mars'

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
    uploadEcv3TileLayer(
      this.device,
      this.bc7Encoder,
      this.poolTexture,
      slotIndex,
      bitmap,
      'ECV3 albedo mipmaps',
      'ECV3 albedo BC7 upload',
    )
  }

  protected uploadNormalSlot(slotIndex: number, encoder: GPUCommandEncoder, normalSrc: GPUTexture) {
    uploadEcv3TileLayer(
      this.device,
      this.bc7Encoder,
      this.poolTexture,
      slotIndex + this.pairCapacity,
      normalSrc,
      'ECV3 normal mipmaps',
      'ECV3 normal BC7 upload',
      encoder,
    )
  }

  /**
   * Determine visible Moon or Mars tiles in body-local unit-sphere camera space,
   * lazily load visible 15°x90° ECV3 packs over HTTP, and stream decoupled
   * AVIF albedo + 10-bit height-derived normal tiles across L0..L4 with full-depth
   * settled zoom-cone prefetching.
   */
  updateView(
    body: PlanetTileBody,
    eyeUnit: TileVec3,
    right: TileVec3,
    up: TileVec3,
    back: TileVec3,
    aspect: number,
    radiusMetres: number,
    physicalMetresPerPixel: number,
    loupe?: { lon: number; lat: number; zoom: number } | null,
  ) {
    if (!this.packsAttached || this.destroyed) return
    this.pausedForFlight = false
    const state = this.bodies[body]

    // L0 = (2*pi*R)/(24*508) -> Moon: 895 m/px .. L4 56 m/px; Mars: 1747 m/px .. L4 109 m/px.
    const l0TexelM = (2 * Math.PI * radiusMetres) / (PLANET_TILE_BASE_COLS * VIRTUAL_TILE_INNER)
    const entryThreshold = l0TexelM * 2.4

    const prevEye = state.lastEye
    const prevMpp = state.lastMpp
    const dEyeX = prevEye ? eyeUnit[0] - prevEye[0] : 0
    const dEyeY = prevEye ? eyeUnit[1] - prevEye[1] : 0
    const dEyeZ = prevEye ? eyeUnit[2] - prevEye[2] : 0
    const panSpeed = Math.hypot(dEyeX, dEyeY, dEyeZ)
    const zoomRatio = Number.isFinite(prevMpp) && physicalMetresPerPixel > 0 ? prevMpp / physicalMetresPerPixel : 1
    const cameraMoved = prevEye === null || panSpeed > 1e-4 || Math.abs(zoomRatio - 1) > 0.015
    this.scheduleConePrefetch(cameraMoved)
    state.lastEye = [eyeUnit[0], eyeUnit[1], eyeUnit[2]]
    state.lastMpp = physicalMetresPerPixel

    const loupeMpp = loupe ? physicalMetresPerPixel / Math.max(1, loupe.zoom) : Infinity
    if (Math.min(physicalMetresPerPixel, loupeMpp) > entryThreshold) {
      this.pendingQueue.length = 0
      // Prewarm visible hemisphere pack indices AND L0 tiles while still at orbital globe distance.
      if (physicalMetresPerPixel <= entryThreshold * 5.0) {
        const tanHalf = Math.tan(FOV / 2)
        const prewarmJobs: Ecv3TileJob<PlanetTileBody>[] = []
        const seenPrewarm = new Set<number>()
        for (let gy = -2; gy <= 2; gy++) {
          for (let gx = -2; gx <= 2; gx++) {
            const hit = intersectUnitSphere(eyeUnit, right, up, back, gx * 0.35 * tanHalf * aspect, gy * 0.35 * tanHalf)
            if (!hit) continue
            const u = (((hit.lon / (2 * Math.PI) + 0.5) % 1) + 1) % 1
            const v = Math.max(0, Math.min(0.999999, 0.5 - hit.lat / Math.PI))
            const tx = Math.floor(u * PLANET_TILE_BASE_COLS) % PLANET_TILE_BASE_COLS
            const ty = Math.max(0, Math.min(PLANET_TILE_BASE_ROWS - 1, Math.floor(v * PLANET_TILE_BASE_ROWS)))
            const pid = this.packIdForTile(0, tx, ty)
            if (!state.packs[pid]) {
              this.ensurePackLoaded(body, pid)
              continue
            }
            const distSq = gx * gx + gy * gy
            for (const kind of [0, 1] as const) {
              const key = ecv3TileKey(kind, 0, tx, ty)
              if (seenPrewarm.has(key) || !state.index.has(key) || state.inFlight.has(key)) continue
              const resMap = kind === 0 ? state.residentAlbedo : state.residentNormal
              if (resMap.has(key)) continue
              seenPrewarm.add(key)
              prewarmJobs.push({ body, kind, key, level: 0, tx, ty, priority: distSq + kind * 0.1 })
            }
          }
        }
        if (prewarmJobs.length > 0) {
          prewarmJobs.sort((a, b) => a.priority - b.priority)
          const capped = prewarmJobs.slice(0, 16)
          this.activeDemand = new Set(capped.map(j => `${j.body}:${j.key}`))
          this.pruneStaleReadyUploads()
          this.pendingQueue = capped
          this.pumpQueue()
        } else {
          this.activeDemand.clear()
          this.pruneStaleReadyUploads()
        }
      } else {
        this.activeDemand.clear()
        this.pruneStaleReadyUploads()
      }
      if (this.coneSettled) {
        const centerHit = intersectUnitSphere(eyeUnit, right, up, back, 0, 0)
        if (centerHit) this.prefetchZoomCone(body, centerHit.lon, centerHit.lat, 0)
      }
      return
    }

    if (state.indexed) this.ensureGpuPool()

    const frame = ++this.frameCounter
    const desiredAlbedo = new Map<number, Ecv3TileJob<PlanetTileBody>>()
    const desiredNormal = new Map<number, Ecv3TileJob<PlanetTileBody>>()
    let maxSeenLevel = 0
    let onscreenTargetMissing = 0
    const isFastZooming = zoomRatio > 1.08 || zoomRatio < 0.92
    const zoomSuppressing = this.updateZoomSettle(performance.now(), isFastZooming)

    const requestKindTile = (
      kind: 0 | 1,
      level: number,
      tx: number,
      ty: number,
      distSq: number,
      offsetPenalty: number,
      levelBias: number,
      isOnscreenTarget = false,
    ) => {
      const priority = levelBias + distSq + offsetPenalty + kind * 0.08
      if (
        this.enqueueDesiredTile(body, desiredAlbedo, desiredNormal, kind, level, tx, ty, priority, isOnscreenTarget)
      ) {
        onscreenTargetMissing++
      }
    }

    const requestPoint = (
      lon: number,
      lat: number,
      mpp: number,
      distSq: number,
      halo: number,
      includeParent = false,
      onscreen = false,
    ) => {
      if (mpp > entryThreshold) return
      const u = (((lon / (2 * Math.PI) + 0.5) % 1) + 1) % 1
      const v = Math.max(0, Math.min(0.999999, 0.5 - lat / Math.PI))
      const targetLevel = Math.max(
        0,
        Math.min(LEVEL_COUNT - 1, Math.floor(Math.log2((l0TexelM * 1.55) / Math.max(1, mpp)))),
      )
      if (targetLevel > maxSeenLevel) maxSeenLevel = targetLevel

      const levelSpecs: [number, number][] = [[0, -10]]
      if (targetLevel >= 1) levelSpecs.push([targetLevel, 0])
      if (includeParent && targetLevel >= 2) levelSpecs.push([targetLevel - 1, 6])

      for (const [level, bias] of levelSpecs) {
        const cols = PLANET_TILE_BASE_COLS << level
        const rows = PLANET_TILE_BASE_ROWS << level
        const cx = Math.floor(u * cols) % cols
        const cy = Math.max(0, Math.min(rows - 1, Math.floor(v * rows)))
        const radius = level === targetLevel ? halo : 0
        const isPrimary = onscreen && (level === 0 || level === targetLevel)
        for (let dy = -radius; dy <= radius; dy++) {
          const ty = cy + dy
          if (ty < 0 || ty >= rows) continue
          for (let dx = -radius; dx <= radius; dx++) {
            const tx = (cx + dx + cols) % cols
            const pen = (dx * dx + dy * dy) * 0.25
            requestKindTile(0, level, tx, ty, distSq, pen, bias, isPrimary)
            requestKindTile(1, level, tx, ty, distSq, pen, bias, isPrimary)
          }
        }
      }
    }

    const onscreenRays: { lon: number; lat: number; effectiveMpp: number; prio: number }[] = []
    const offscreenRays: { lon: number; lat: number; effectiveMpp: number; prio: number }[] = []
    if (physicalMetresPerPixel <= entryThreshold) {
      const tanHalf = Math.tan(FOV / 2)
      const gridN = 15
      for (let gy = 0; gy < gridN; gy++) {
        const ndcY = ((gy / (gridN - 1)) * 2 - 1) * 1.28
        for (let gx = 0; gx < gridN; gx++) {
          const ndcX = ((gx / (gridN - 1)) * 2 - 1) * 1.28
          const hit = intersectUnitSphere(eyeUnit, right, up, back, ndcX * tanHalf * aspect, ndcY * tanHalf)
          if (!hit) continue
          const effectiveMpp = physicalMetresPerPixel / Math.max(0.55, hit.cosIncidence)
          const isOffscreen = Math.abs(ndcX) > 1.02 || Math.abs(ndcY) > 1.02
          if (isOffscreen) {
            offscreenRays.push({ lon: hit.lon, lat: hit.lat, effectiveMpp, prio: ndcX * ndcX + ndcY * ndcY + 4.0 })
          } else {
            onscreenRays.push({ lon: hit.lon, lat: hit.lat, effectiveMpp, prio: ndcX * ndcX + ndcY * ndcY })
            requestPoint(hit.lon, hit.lat, effectiveMpp, ndcX * ndcX + ndcY * ndcY, 0, false, true)
          }
        }
      }
    }

    if (loupe && loupeMpp <= entryThreshold) {
      requestPoint(loupe.lon, loupe.lat, loupeMpp, -2, 1, false, true)
    }

    // Secondary warming (strictly gated until every visible on-screen target tile is resident)
    if (physicalMetresPerPixel <= entryThreshold && !zoomSuppressing && onscreenTargetMissing === 0) {
      for (const r of onscreenRays) {
        requestPoint(r.lon, r.lat, r.effectiveMpp, r.prio + 2, 0, true, false)
      }
      for (const r of offscreenRays) {
        requestPoint(r.lon, r.lat, r.effectiveMpp, r.prio + 4, 0, false, false)
      }
      const tanHalf = Math.tan(FOV / 2)
      const requestCenterRing = (nextLevel: number, step: number, levelBias: number) => {
        const cols = PLANET_TILE_BASE_COLS << nextLevel
        const rows = PLANET_TILE_BASE_ROWS << nextLevel
        for (let gy = -1; gy <= 1; gy++) {
          for (let gx = -1; gx <= 1; gx++) {
            const hit = intersectUnitSphere(eyeUnit, right, up, back, gx * step * tanHalf * aspect, gy * step * tanHalf)
            if (!hit) continue
            const u = (((hit.lon / (2 * Math.PI) + 0.5) % 1) + 1) % 1
            const v = Math.max(0, Math.min(0.999999, 0.5 - hit.lat / Math.PI))
            const tx = Math.floor(u * cols) % cols
            const ty = Math.max(0, Math.min(rows - 1, Math.floor(v * rows)))
            requestKindTile(0, nextLevel, tx, ty, gx * gx + gy * gy, 0, levelBias)
            requestKindTile(1, nextLevel, tx, ty, gx * gx + gy * gy, 0, levelBias)
          }
        }
      }

      const isZoomingIn = Number.isFinite(prevMpp) && physicalMetresPerPixel < prevMpp * 0.985
      if (isZoomingIn && maxSeenLevel < LEVEL_COUNT - 1) {
        requestCenterRing(maxSeenLevel + 1, 0.35, 5)
      }

      const velR = dEyeX * right[0] + dEyeY * right[1] + dEyeZ * right[2]
      const velU = dEyeX * up[0] + dEyeY * up[1] + dEyeZ * up[2]
      const velMag = Math.hypot(velR, velU)
      if (velMag > 1e-4) {
        const dirX = velR / velMag
        const dirY = velU / velMag
        for (let i = -1; i <= 1; i++) {
          const ndcX = dirX * 1.45 - dirY * (i * 0.55)
          const ndcY = dirY * 1.45 + dirX * (i * 0.55)
          const hit = intersectUnitSphere(eyeUnit, right, up, back, ndcX * tanHalf * aspect, ndcY * tanHalf)
          if (!hit) continue
          const effectiveMpp = physicalMetresPerPixel / Math.max(0.55, hit.cosIncidence)
          requestPoint(hit.lon, hit.lat, effectiveMpp, 8 + i * i, 0, false, false)
        }
      }

      const hasMissingSecondary =
        Array.from(desiredAlbedo.keys()).some(k => !state.residentAlbedo.has(k)) ||
        Array.from(desiredNormal.keys()).some(k => !state.residentNormal.has(k))
      if (!hasMissingSecondary && maxSeenLevel < LEVEL_COUNT - 1) {
        const nextLevel = maxSeenLevel + 1
        requestCenterRing(nextLevel, 0.28, 12)
        if (this.coneSettled) {
          const centerHit = intersectUnitSphere(eyeUnit, right, up, back, 0, 0)
          if (centerHit) this.prefetchZoomCone(body, centerHit.lon, centerHit.lat, nextLevel)
        }
      }
    }

    this.commitViewDemand(body, desiredAlbedo, desiredNormal, maxSeenLevel, zoomSuppressing, frame)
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
