import { ECV3_PREFETCH_PRIORITY, ecv3TileKey, type Ecv3ChunkCache } from './ecv3.ts'
import type { Ecv3TileCacheConfig, Ecv3ViewCamera, Ecv3ViewDemand, Ecv3ViewMotion } from './ecv3TileTypes.ts'
import { FOV } from './geometry.ts'

const VIEW_TAN_HALF = Math.tan(FOV / 2)

type MotionPrefetchHooks<B extends string> = {
  hasPack: (body: B, packId: number) => boolean
  packIdForTile: (level: number, tx: number, ty: number) => number
  ensurePackLoaded: (body: B, packId: number) => void
}

type MotionPrefetchCtx<B extends string> = {
  config: Ecv3TileCacheConfig<B>
  demand: Ecv3ViewDemand<B>
  chunkCache: Ecv3ChunkCache
  hooks: MotionPrefetchHooks<B>
}

type WarmTarget = {
  lon: number
  lat: number
  level: number
  mode: 'ram' | 'edge'
  priority: number
}

function tileU(lon: number) {
  return (((lon / (2 * Math.PI) + 0.5) % 1) + 1) % 1
}

function tileV(lat: number) {
  return Math.max(0, Math.min(0.999999, 0.5 - lat / Math.PI))
}

function intersectNdc({ eye, right, up, back, aspect, intersect }: Ecv3ViewCamera, x: number, y: number) {
  return intersect(eye, right, up, back, x * VIEW_TAN_HALF * aspect, y * VIEW_TAN_HALF)
}

function levelForMpp(demand: Ecv3ViewDemand<string>, mpp: number, levelCount: number): number {
  const { camera, entryThreshold, l0TexelM } = demand
  const raw = camera.planetary
    ? Math.floor(Math.log2((l0TexelM * 1.55) / Math.max(1, mpp)))
    : mpp > entryThreshold
      ? 0
      : Math.ceil(Math.log2(l0TexelM / Math.max(mpp, 1)) + 0.55)
  return Math.max(0, Math.min(levelCount - 1, raw))
}

function warmTileAt<B extends string>(ctx: MotionPrefetchCtx<B>, target: WarmTarget) {
  const { config, demand, chunkCache, hooks } = ctx
  const { lon, lat, level, mode, priority } = target
  const cols = config.baseCols << level
  const rows = config.baseRows << level
  const tx = Math.floor(tileU(lon) * cols) % cols
  const ty = Math.max(0, Math.min(rows - 1, Math.floor(tileV(lat) * rows)))
  const packId = hooks.packIdForTile(level, tx, ty)
  if (!hooks.hasPack(demand.body, packId)) return
  const { state } = demand
  const pack = state.packs[packId]
  if (!pack) {
    hooks.ensurePackLoaded(demand.body, packId)
    return
  }
  const packKey = `${demand.body}:${pack.packId}`
  for (const kind of [0, 1] as const) {
    let lv = level
    let cx = tx
    let cy = ty
    let key = ecv3TileKey(kind, lv, cx, cy)
    while (lv > 0 && !state.index.has(key)) {
      lv--
      cx >>= 1
      cy >>= 1
      key = ecv3TileKey(kind, lv, cx, cy)
    }
    const resident = kind === 0 ? state.residentAlbedo : state.residentNormal
    if (resident.has(key) || state.inFlight.has(key)) continue
    const entry = state.index.get(key)
    if (!entry) continue
    if (mode === 'ram') {
      chunkCache.prefetchSlice(pack.handle, packKey, entry.offset, entry.length, priority + kind * 0.5)
    } else {
      chunkCache.warmEdgeSlice(pack.handle, packKey, entry.offset, entry.length)
    }
  }
}

function prefetchPanCorridor<B extends string>(ctx: MotionPrefetchCtx<B>, dirX: number, dirY: number) {
  const { config, demand } = ctx
  const { camera, mpp } = demand
  const minIncidence = camera.planetary ? 0.55 : 0.45
  // Near-ahead 3-ray fan -> browser RAM (zero GPU slots, low priority behind onscreen tiles).
  for (let i = -1; i <= 1; i++) {
    const hit = intersectNdc(camera, dirX * 1.25 - dirY * (i * 0.55), dirY * 1.25 + dirX * (i * 0.55))
    if (!hit) continue
    const level = levelForMpp(demand, mpp / Math.max(minIncidence, hit.cosIncidence), config.levelCount)
    warmTileAt(ctx, { lon: hit.lon, lat: hit.lat, level, mode: 'ram', priority: ECV3_PREFETCH_PRIORITY + i * i * 3 })
  }
  // Far-ahead 3-ray fan -> zero-downlink Worker edge-warm beacon + proactive pack index preload.
  for (let i = -1; i <= 1; i++) {
    const hit = intersectNdc(camera, dirX * 2.05 - dirY * (i * 0.7), dirY * 2.05 + dirX * (i * 0.7))
    if (!hit) continue
    const level = levelForMpp(demand, mpp / Math.max(minIncidence, hit.cosIncidence), config.levelCount)
    warmTileAt(ctx, { lon: hit.lon, lat: hit.lat, level, mode: 'edge', priority: ECV3_PREFETCH_PRIORITY + 20 })
  }
  const farCenter = intersectNdc(camera, dirX * 2.8, dirY * 2.8)
  if (farCenter) {
    const level = levelForMpp(demand, mpp / Math.max(minIncidence, farCenter.cosIncidence), config.levelCount)
    warmTileAt(ctx, { lon: farCenter.lon, lat: farCenter.lat, level, mode: 'edge', priority: ECV3_PREFETCH_PRIORITY })
  }
}

function prefetchZoomCorridor<B extends string>(ctx: MotionPrefetchCtx<B>, zoomingIn: boolean) {
  const { config, demand } = ctx
  const { camera, mpp } = demand
  const minIncidence = camera.planetary ? 0.55 : 0.45
  const offsets = [-0.24, 0.24]
  for (const oy of offsets) {
    for (const ox of offsets) {
      const hit = intersectNdc(camera, ox, oy)
      if (!hit) continue
      const baseLv = levelForMpp(demand, mpp / Math.max(minIncidence, hit.cosIncidence), config.levelCount)
      const nextLv = Math.min(config.levelCount - 1, baseLv + 1)
      if (nextLv > baseLv) {
        warmTileAt(ctx, {
          lon: hit.lon,
          lat: hit.lat,
          level: nextLv,
          mode: zoomingIn ? 'ram' : 'edge',
          priority: ECV3_PREFETCH_PRIORITY + 5,
        })
      }
      const deepLv = Math.min(config.levelCount - 1, baseLv + 2)
      if (zoomingIn && deepLv > nextLv) {
        warmTileAt(ctx, {
          lon: hit.lon,
          lat: hit.lat,
          level: deepLv,
          mode: 'edge',
          priority: ECV3_PREFETCH_PRIORITY + 15,
        })
      }
    }
  }
}

/**
 * Motion-vector RAM prefetching + zero-downlink CDN edge warming.
 * Runs even while visible tiles are still loading (`onscreenMissing > 0`), without touching GPU slots
 * or starving onscreen demand chunks.
 */
export function prefetchMotionCorridor<B extends string>(
  config: Ecv3TileCacheConfig<B>,
  demand: Ecv3ViewDemand<B>,
  motion: Ecv3ViewMotion,
  chunkCache: Ecv3ChunkCache,
  hooks: MotionPrefetchHooks<B>,
) {
  const ctx: MotionPrefetchCtx<B> = { config, demand, chunkCache, hooks }
  const { right, up } = demand.camera
  const velR = motion.dx * right[0] + motion.dy * right[1] + motion.dz * right[2]
  const velU = motion.dx * up[0] + motion.dy * up[1] + motion.dz * up[2]
  const speed = Math.hypot(velR, velU)
  if (speed > 1e-4) {
    prefetchPanCorridor(ctx, velR / speed, velU / speed)
  }
  const zoomingIn = motion.zoomRatio > 1.02
  if (zoomingIn || !motion.moved) {
    prefetchZoomCorridor(ctx, zoomingIn)
  }
}
