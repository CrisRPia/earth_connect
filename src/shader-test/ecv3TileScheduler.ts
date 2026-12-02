import { ECV3_PREFETCH_PRIORITY, ecv3TileKey, type Ecv3ChunkCache, type Ecv3Pack } from './ecv3.ts'
import { prefetchMotionCorridor } from './ecv3MotionPrefetch.ts'
import { DEFAULT_ECV3_VIEW_ID, Ecv3ViewRegistry, trackEcv3ViewMotion, type Ecv3ViewState } from './ecv3ViewRegistry.ts'
import {
  sameEcv3View,
  writeEcv3ViewSnapshot,
  type Ecv3BodyState,
  type Ecv3TileCacheConfig,
  type Ecv3TileJob,
  type Ecv3TileLoupe,
  type Ecv3TileSlot,
  type Ecv3TileTarget,
  type Ecv3ViewAdmission,
  type Ecv3ViewCamera,
  type Ecv3ViewDemand,
  type Ecv3ViewMotion,
  type Ecv3ViewRay,
  type Ecv3ViewSampling,
  type Ecv3ZoomCone,
} from './ecv3TileTypes.ts'
import { FOV } from './geometry.ts'
import { findLruSlot, intersectUnitSphere, VIRTUAL_TILE_INNER, type TileVec3 } from './virtual-tiles.ts'

export type { Ecv3TileLoupe, Ecv3ViewCamera }

const ZOOM_SETTLE_DELAY_MS = 90
const CONE_PREFETCH_IDLE_MS = 220
const VIEW_TAN_HALF = Math.tan(FOV / 2)

function createViewAxis(size: number, extent: number) {
  return Array.from({ length: size }, (_, i) => {
    const ndc = ((i / (size - 1)) * 2 - 1) * extent
    return { slope: ndc * VIEW_TAN_HALF, distSq: ndc * ndc, offscreen: Math.abs(ndc) > 1.02 }
  })
}

const EARTH_VIEW_AXIS = createViewAxis(15, 1.24)
const PLANET_VIEW_AXIS = createViewAxis(15, 1.28)
const EARTH_PREWARM_AXIS = createViewAxis(5, 0.65)

function tileU(lon: number) {
  return (((lon / (2 * Math.PI) + 0.5) % 1) + 1) % 1
}

function tileV(lat: number) {
  return Math.max(0, Math.min(0.999999, 0.5 - lat / Math.PI))
}

function intersectView({ eye, right, up, back, aspect, intersect }: Ecv3ViewCamera, x: number, y: number) {
  return intersect(eye, right, up, back, x * VIEW_TAN_HALF * aspect, y * VIEW_TAN_HALF)
}

function hasMissingTiles(desired: ReadonlyMap<number, unknown>, resident: ReadonlyMap<number, number>) {
  for (const key of desired.keys()) {
    if (!resident.has(key)) return true
  }
  return false
}

const VIEW_SAMPLES = {
  loupe: { halo: 1, priorityBias: 0, primary: true },
  visible: { halo: 0, priorityBias: 0, primary: true },
  orbital: { halo: 0, priorityBias: 80, primary: true, prewarm: true },
  earthParent: { halo: 0, priorityBias: 20, includeParent: true },
  planetParent: { halo: 0, priorityBias: 2, includeParent: true },
  earthOffscreen: { halo: 0, priorityBias: 40 },
  planetOffscreen: { halo: 0, priorityBias: 4 },
  earthPan: { halo: 1, priorityBias: 90 },
  earthZoom: { halo: 0, priorityBias: 75 },
  earthSettled: { halo: 0, priorityBias: 115 },
  planetPan: { halo: 0, priorityBias: 0 },
} satisfies Record<string, Ecv3ViewSampling>

type TileSlots<B extends string> = (Ecv3TileSlot<B> | null)[]
type SchedulerHooks<B extends string> = {
  hasPack: (body: B, packId: number) => boolean
  packIdForTile: (level: number, tx: number, ty: number) => number
  ensurePackLoaded: (body: B, packId: number) => void
  ensureGpuPool: () => void
  flushPageTables: () => void
  replaceViewQueue: (demand: Set<string>, queue: Ecv3TileJob<B>[]) => void
  clearViewQueue: () => void
  isInactive: () => boolean
  notifyTileReady: () => void
}

/** Selects, prefetches, and ranks view demand and tracks slot recency across bodies. */
export class Ecv3TileScheduler<B extends string> {
  private readonly config: Ecv3TileCacheConfig<B>
  private readonly bodies: Record<B, Ecv3BodyState>
  private readonly slots: readonly [TileSlots<B>, TileSlots<B>]
  private readonly chunkCache: Ecv3ChunkCache
  private readonly hooks: SchedulerHooks<B>
  private zoomSettleTimer: ReturnType<typeof setTimeout> | null = null
  private zoomSettleUntil = 0
  private conePrefetchTimer: ReturnType<typeof setTimeout> | null = null
  private coneSettled = false
  private lastConeCenterKey = ''
  private readonly views = new Ecv3ViewRegistry<B>()
  // Reuse selection inputs across rays and tile levels.
  private readonly point = { u: 0, v: 0, distSq: 0, priorityBias: 0 }
  private readonly tileTarget: Ecv3TileTarget = { level: 0, tx: 0, ty: 0, primary: false }
  frameCounter = 0

  constructor(
    config: Ecv3TileCacheConfig<B>,
    bodies: Record<B, Ecv3BodyState>,
    slots: readonly [TileSlots<B>, TileSlots<B>],
    chunkCache: Ecv3ChunkCache,
    hooks: SchedulerHooks<B>,
  ) {
    this.config = config
    this.bodies = bodies
    this.slots = slots
    this.chunkCache = chunkCache
    this.hooks = hooks
  }

  invalidateView() {
    this.views.invalidateAll()
  }

  releaseView(viewId: unknown) {
    if (this.views.remove(viewId)) this.flushMergedViews()
  }

  resetView() {
    this.cancelTimers()
    this.zoomSettleUntil = 0
    this.coneSettled = false
    this.lastConeCenterKey = ''
    this.views.clearAll()
    for (const body of this.config.bodies) this.bodies[body].lastEye = null
  }

  cancelTimers() {
    if (this.zoomSettleTimer !== null) {
      clearTimeout(this.zoomSettleTimer)
      this.zoomSettleTimer = null
    }
    if (this.conePrefetchTimer !== null) {
      clearTimeout(this.conePrefetchTimer)
      this.conePrefetchTimer = null
    }
  }

  updateView(
    body: B,
    camera: Ecv3ViewCamera,
    radiusMetres: number,
    mpp: number,
    loupe?: Ecv3TileLoupe | null,
    viewId: unknown = DEFAULT_ECV3_VIEW_ID,
  ) {
    const state = this.bodies[body]
    const now = performance.now()
    this.views.pruneStale(now, viewId)
    const view = this.views.get(viewId, now)
    const viewFlags = { indexRevision: state.indexRevision, coneSettled: this.coneSettled }
    if (!view.dirty && sameEcv3View(view.lastView, body, camera, mpp, loupe, viewFlags)) return
    view.dirty = false
    view.lastView = writeEcv3ViewSnapshot(view.lastView, body, camera, mpp, loupe, viewFlags)

    const motion = trackEcv3ViewMotion(view, state, camera.eye, mpp)
    this.scheduleConePrefetch(motion.moved)
    const l0TexelM = (2 * Math.PI * radiusMetres) / (this.config.baseCols * VIRTUAL_TILE_INNER)
    const entryThreshold = l0TexelM * (camera.planetary ? 2.4 : 2.75)
    const selectionThreshold = camera.planetary ? entryThreshold : l0TexelM * 3.8
    const loupeMpp = loupe ? mpp / Math.max(1, loupe.zoom) : Infinity
    if (Math.min(mpp, loupeMpp) > selectionThreshold) {
      this.prewarmOrbitalView(view, body, camera, mpp, entryThreshold)
      return
    }

    if (camera.planetary && state.indexed) this.hooks.ensureGpuPool()
    const frame = ++this.frameCounter
    const zoomSuppressing = this.updateZoomSettle(now, motion.zoomRatio > 1.08 || motion.zoomRatio < 0.92)
    const demand: Ecv3ViewDemand<B> = {
      body,
      camera,
      state,
      normalBias: camera.planetary ? 0.08 : 0.4,
      mpp,
      l0TexelM,
      entryThreshold,
      selectionThreshold,
      albedo: new Map(),
      normal: new Map(),
      onscreenMissing: 0,
      maxLevel: 0,
    }
    this.selectViewDemand(demand, motion, zoomSuppressing, loupe, loupeMpp)
    this.commitViewDemand(view, demand, zoomSuppressing, frame)
  }

  private selectViewDemand(
    demand: Ecv3ViewDemand<B>,
    motion: Ecv3ViewMotion,
    zoomSuppressing: boolean,
    loupe: Ecv3TileLoupe | null | undefined,
    loupeMpp: number,
  ) {
    const { body, camera, mpp, entryThreshold, selectionThreshold } = demand
    const activeLoupe = loupe && loupeMpp <= entryThreshold ? loupe : null
    const onscreen: Ecv3ViewRay[] = []
    const offscreen: Ecv3ViewRay[] = []
    const samplesView = mpp <= selectionThreshold
    if (samplesView) this.collectViewRays(demand, onscreen, offscreen, !zoomSuppressing)
    // On Moon and Mars the loupe also gates secondary warming. Earth processes it after warming.
    if (camera.planetary && activeLoupe) this.requestViewPoint(demand, activeLoupe, loupeMpp, -2, VIEW_SAMPLES.loupe)
    if (samplesView && demand.onscreenMissing === 0) {
      if (mpp > entryThreshold) this.prefetchSettledCenter(body, camera, 1)
      else if (!zoomSuppressing) this.warmSecondaryView(demand, motion, onscreen, offscreen)
    }
    if (samplesView && mpp <= entryThreshold) {
      prefetchMotionCorridor(this.config, demand, motion, this.chunkCache, this.hooks)
    }
    if (!camera.planetary && activeLoupe) this.requestViewPoint(demand, activeLoupe, loupeMpp, -2, VIEW_SAMPLES.loupe)
  }

  private prefetchSettledCenter(body: B, camera: Ecv3ViewCamera, level: number) {
    if (!this.coneSettled) return
    const center = intersectView(camera, 0, 0)
    if (center) this.prefetchZoomCone(body, center.lon, center.lat, level)
  }

  private prewarmOrbitalView(
    view: Ecv3ViewState<B>,
    body: B,
    camera: Ecv3ViewCamera,
    mpp: number,
    entryThreshold: number,
  ) {
    // Moon and Mars can warm the visible L0 packs and tiles from farther out than Earth.
    const orbital = camera.planetary && mpp <= entryThreshold * 5 ? this.collectOrbitalTiles(body, camera) : null
    view.body = body
    view.maxLevel = 0
    view.demand = orbital && orbital.demand.size > 0 ? orbital.demand : new Set()
    view.jobs = orbital && orbital.demand.size > 0 ? orbital.jobs : []
    this.flushMergedViews()
    this.prefetchSettledCenter(body, camera, 0)
  }

  private collectOrbitalTiles(body: B, camera: Ecv3ViewCamera) {
    const state = this.bodies[body]
    const candidates: Ecv3TileJob<B>[] = []
    const seen = new Set<number>()
    for (let gy = -2; gy <= 2; gy++) {
      for (let gx = -2; gx <= 2; gx++) {
        const hit = intersectView(camera, gx * 0.35, gy * 0.35)
        if (!hit) continue
        const tx = Math.floor(tileU(hit.lon) * this.config.baseCols) % this.config.baseCols
        const ty = Math.max(0, Math.min(this.config.baseRows - 1, Math.floor(tileV(hit.lat) * this.config.baseRows)))
        const packId = this.hooks.packIdForTile(0, tx, ty)
        if (!state.packs[packId]) {
          this.hooks.ensurePackLoaded(body, packId)
          continue
        }
        for (const kind of [0, 1] as const) {
          const key = ecv3TileKey(kind, 0, tx, ty)
          if (seen.has(key) || !state.index.has(key)) continue
          const resident = kind === 0 ? state.residentAlbedo : state.residentNormal
          if (resident.has(key)) continue
          seen.add(key)
          candidates.push({ body, kind, key, level: 0, tx, ty, priority: gx * gx + gy * gy + kind * 0.1 })
        }
      }
    }
    candidates.sort((a, b) => a.priority - b.priority)
    candidates.length = Math.min(candidates.length, 16)
    const demand = new Set<string>()
    const jobs: Ecv3TileJob<B>[] = []
    for (const job of candidates) {
      demand.add(`${job.body}:${job.key}`)
      if (!state.inFlight.has(job.key)) jobs.push(job)
    }
    return { demand, jobs }
  }

  private collectViewRays(
    demand: Ecv3ViewDemand<B>,
    onscreen: Ecv3ViewRay[],
    offscreen: Ecv3ViewRay[],
    retainRays: boolean,
  ) {
    const { camera, mpp, entryThreshold } = demand
    const prewarm = mpp > entryThreshold
    const { eye, right, up, back, aspect, intersect, planetary } = camera
    const axis = prewarm ? EARTH_PREWARM_AXIS : planetary ? PLANET_VIEW_AXIS : EARTH_VIEW_AXIS
    const minIncidence = planetary ? 0.55 : 0.45
    const sampling = prewarm ? VIEW_SAMPLES.orbital : VIEW_SAMPLES.visible
    let retainForWarming = retainRays && !prewarm
    for (const y of axis) {
      for (const x of axis) {
        const hit = intersect(eye, right, up, back, x.slope * aspect, y.slope)
        if (!hit) continue
        const effectiveMpp = mpp / Math.max(minIncidence, hit.cosIncidence)
        const priority = x.distSq + y.distSq
        if (x.offscreen || y.offscreen) {
          if (retainForWarming) offscreen.push({ lon: hit.lon, lat: hit.lat, effectiveMpp, priority: priority + 4 })
          continue
        }
        this.requestViewPoint(demand, hit, effectiveMpp, priority, sampling)
        // Once any primary tile is missing, this frame cannot use secondary rays.
        if (retainForWarming) {
          retainForWarming = demand.onscreenMissing === 0
          if (retainForWarming) onscreen.push({ lon: hit.lon, lat: hit.lat, effectiveMpp, priority })
        }
      }
    }
  }

  private requestViewPoint(
    demand: Ecv3ViewDemand<B>,
    { lon, lat }: { lon: number; lat: number },
    mpp: number,
    distSq: number,
    { halo, priorityBias, includeParent, primary: onscreen, prewarm }: Ecv3ViewSampling,
  ) {
    if (mpp > demand.selectionThreshold) return
    const { camera, entryThreshold, l0TexelM } = demand
    const rawLevel = camera.planetary
      ? Math.floor(Math.log2((l0TexelM * 1.55) / Math.max(1, mpp)))
      : mpp > entryThreshold
        ? 0
        : Math.ceil(Math.log2(l0TexelM / Math.max(mpp, 1)) + 0.55)
    const targetLevel = Math.max(0, Math.min(prewarm ? 0 : this.config.levelCount - 1, rawLevel))
    if ((camera.planetary || priorityBias === 0) && targetLevel > demand.maxLevel) demand.maxLevel = targetLevel

    this.point.u = tileU(lon)
    this.point.v = tileV(lat)
    this.point.distSq = distSq
    this.point.priorityBias = priorityBias
    const primary = onscreen === true && priorityBias === 0
    this.requestViewLevel(demand, 0, targetLevel === 0 ? halo : 0, -10, primary)
    if (targetLevel >= 1) this.requestViewLevel(demand, targetLevel, halo, 0, primary)
    if (includeParent && targetLevel >= 2) this.requestViewLevel(demand, targetLevel - 1, 0, 6, false)
  }

  private requestViewLevel(
    demand: Ecv3ViewDemand<B>,
    level: number,
    radius: number,
    levelBias: number,
    primary: boolean,
  ) {
    const { u, v, distSq, priorityBias } = this.point
    const cols = this.config.baseCols << level
    const rows = this.config.baseRows << level
    const cx = Math.floor(u * cols) % cols
    const cy = Math.max(0, Math.min(rows - 1, Math.floor(v * rows)))
    const planetary = demand.camera.planetary
    const penaltyScale = planetary ? 0.25 : 0.35
    const basePriority = planetary ? levelBias + (distSq + priorityBias) : priorityBias + levelBias + distSq
    if (radius === 0) {
      this.requestViewTilePair(demand, level, cx, cy, basePriority, primary)
      return
    }
    for (let dy = -radius; dy <= radius; dy++) {
      const ty = cy + dy
      if (ty < 0 || ty >= rows) continue
      for (let dx = -radius; dx <= radius; dx++) {
        const tx = (cx + dx + cols) % cols
        const priority = basePriority + (dx * dx + dy * dy) * penaltyScale
        this.requestViewTilePair(demand, level, tx, ty, priority, primary)
      }
    }
  }

  private requestViewTilePair(
    demand: Ecv3ViewDemand<B>,
    level: number,
    tx: number,
    ty: number,
    priority: number,
    primary: boolean,
  ) {
    const target = this.tileTarget
    target.level = level
    target.tx = tx
    target.ty = ty
    target.primary = primary
    if (this.enqueueDesiredTile(demand, target, 0, priority)) demand.onscreenMissing++
    if (this.enqueueDesiredTile(demand, target, 1, priority + demand.normalBias)) demand.onscreenMissing++
  }

  private warmSecondaryView(
    demand: Ecv3ViewDemand<B>,
    motion: Ecv3ViewMotion,
    onscreen: Ecv3ViewRay[],
    offscreen: Ecv3ViewRay[],
  ) {
    const planetary = demand.camera.planetary
    const parentSampling = planetary ? VIEW_SAMPLES.planetParent : VIEW_SAMPLES.earthParent
    const offscreenSampling = planetary ? VIEW_SAMPLES.planetOffscreen : VIEW_SAMPLES.earthOffscreen
    for (const ray of onscreen) {
      this.requestViewPoint(demand, ray, ray.effectiveMpp, ray.priority, parentSampling)
    }
    for (const ray of offscreen) {
      this.requestViewPoint(demand, ray, ray.effectiveMpp, ray.priority, offscreenSampling)
    }
    if (planetary) this.warmPlanetaryView(demand, motion)
    else this.warmEarthView(demand, motion)
  }

  private warmEarthView(demand: Ecv3ViewDemand<B>, motion: Ecv3ViewMotion) {
    const { camera, mpp, body } = demand
    const { eye, right, up, back, morph } = camera
    const { panSpeed, dx, dy, dz, moved, zoomRatio } = motion
    if (morph >= 0.5 && panSpeed > 0.0004) {
      const lookAhead = Math.min(18, 0.35 / Math.max(panSpeed, 0.001))
      const predicted: TileVec3 = [eye[0] + dx * lookAhead, eye[1] + dy * lookAhead, eye[2] + dz * lookAhead]
      const hit = intersectUnitSphere(predicted, right, up, back, 0, 0)
      if (hit) this.requestViewPoint(demand, hit, mpp, 0.25, VIEW_SAMPLES.earthPan)
    }
    const zoomingIn = zoomRatio > 1.02
    if (!zoomingIn && moved) return
    const center = intersectView(camera, 0, 0)
    if (!center) return
    this.requestViewPoint(demand, center, mpp * 0.48, 0, zoomingIn ? VIEW_SAMPLES.earthZoom : VIEW_SAMPLES.earthSettled)
    if (this.coneSettled && demand.maxLevel < this.config.levelCount - 1) {
      this.prefetchZoomCone(body, center.lon, center.lat, demand.maxLevel + 1)
    }
  }

  private warmPlanetaryView(demand: Ecv3ViewDemand<B>, motion: Ecv3ViewMotion) {
    const { camera, mpp, body } = demand
    const { right, up } = camera
    const { dx, dy, dz, prevMpp } = motion
    if (Number.isFinite(prevMpp) && mpp < prevMpp * 0.985 && demand.maxLevel < this.config.levelCount - 1) {
      this.requestCenterRing(demand, demand.maxLevel + 1, 0.35, 5)
    }
    const velR = dx * right[0] + dy * right[1] + dz * right[2]
    const velU = dx * up[0] + dy * up[1] + dz * up[2]
    const speed = Math.hypot(velR, velU)
    if (speed > 1e-4) {
      const dirX = velR / speed
      const dirY = velU / speed
      for (let i = -1; i <= 1; i++) {
        const hit = intersectView(camera, dirX * 1.45 - dirY * (i * 0.55), dirY * 1.45 + dirX * (i * 0.55))
        if (!hit) continue
        const effectiveMpp = mpp / Math.max(0.55, hit.cosIncidence)
        this.requestViewPoint(demand, hit, effectiveMpp, 8 + i * i, VIEW_SAMPLES.planetPan)
      }
    }

    if (demand.maxLevel >= this.config.levelCount - 1) return
    const state = this.bodies[body]
    if (hasMissingTiles(demand.albedo, state.residentAlbedo) || hasMissingTiles(demand.normal, state.residentNormal))
      return
    const nextLevel = demand.maxLevel + 1
    this.requestCenterRing(demand, nextLevel, 0.28, 12)
    this.prefetchSettledCenter(body, camera, nextLevel)
  }

  private requestCenterRing(demand: Ecv3ViewDemand<B>, level: number, step: number, bias: number) {
    const cols = this.config.baseCols << level
    const rows = this.config.baseRows << level
    for (let gy = -1; gy <= 1; gy++) {
      for (let gx = -1; gx <= 1; gx++) {
        const hit = intersectView(demand.camera, gx * step, gy * step)
        if (!hit) continue
        const tx = Math.floor(tileU(hit.lon) * cols) % cols
        const ty = Math.max(0, Math.min(rows - 1, Math.floor(tileV(hit.lat) * rows)))
        this.requestViewTilePair(demand, level, tx, ty, bias + (gx * gx + gy * gy), false)
      }
    }
  }

  /**
   * Prefetch the entire center zoom cone (`startLevel .. maxLevel`) into the 32 MiB RAM chunk cache
   * once the user stops panning/rotating. Uses zero GPU pool slots and low-priority background streams.
   */
  private prefetchZoomCone(body: B, lon: number, lat: number, startLevel: number) {
    const u = tileU(lon)
    const v = tileV(lat)
    const maxLevel = this.config.levelCount - 1
    const centerKey = `${body}:${Math.floor(u * (this.config.baseCols << maxLevel))}:${Math.floor(v * (this.config.baseRows << maxLevel))}:${startLevel}`
    const pendingPacks = new Set<number>()
    const cone = { body, u, v, startLevel, prefetchLoaded: this.lastConeCenterKey !== centerKey, pendingPacks }
    for (let level = Math.max(0, startLevel); level <= maxLevel; level++) {
      this.prefetchConeLevel(cone, level)
    }
    if (pendingPacks.size === 0) this.lastConeCenterKey = centerKey
  }

  private prefetchConeLevel({ body, u, v, startLevel, prefetchLoaded, pendingPacks }: Ecv3ZoomCone<B>, level: number) {
    const state = this.bodies[body]
    const cols = this.config.baseCols << level
    const rows = this.config.baseRows << level
    const isDeepest = level === this.config.levelCount - 1
    const x0 = isDeepest ? Math.floor(u * cols) - 1 : Math.floor(u * cols - 0.5)
    const y0 = isDeepest ? Math.floor(v * rows) - 1 : Math.floor(v * rows - 0.5)
    const span = isDeepest ? 3 : 2
    const levelPriority = ECV3_PREFETCH_PRIORITY + (level - startLevel) * 10
    for (let dy = 0; dy < span; dy++) {
      const ty = y0 + dy
      if (ty < 0 || ty >= rows) continue
      for (let dx = 0; dx < span; dx++) {
        const tx = (x0 + dx + cols) % cols
        const packId = this.hooks.packIdForTile(level, tx, ty)
        if (!this.hooks.hasPack(body, packId)) continue
        const pack = state.packs[packId]
        if (!pack) {
          if (!pendingPacks.has(packId)) {
            pendingPacks.add(packId)
            this.hooks.ensurePackLoaded(body, packId)
          }
          continue
        }
        if (prefetchLoaded) {
          const priority = levelPriority + (dx === 1 && dy === 1 ? 0 : 2)
          this.prefetchConeTile(body, pack, level, tx, ty, priority)
        }
      }
    }
  }

  private prefetchConeTile(body: B, pack: Ecv3Pack, level: number, tx: number, ty: number, priority: number) {
    const { index } = this.bodies[body]
    const packKey = `${body}:${pack.packId}`
    for (const kind of [0, 1] as const) {
      let lv = level
      let cx = tx
      let cy = ty
      let key = ecv3TileKey(kind, lv, cx, cy)
      while (lv > 0 && !index.has(key)) {
        lv--
        cx >>>= 1
        cy >>>= 1
        key = ecv3TileKey(kind, lv, cx, cy)
      }
      const entry = index.get(key)
      if (entry) this.chunkCache.prefetchSlice(pack.handle, packKey, entry.offset, entry.length, priority + kind)
    }
  }

  private scheduleConePrefetch(cameraMoved: boolean) {
    if (cameraMoved) {
      this.coneSettled = false
      this.lastConeCenterKey = ''
      this.chunkCache.cancelLowPriority(ECV3_PREFETCH_PRIORITY)
      if (this.conePrefetchTimer !== null) clearTimeout(this.conePrefetchTimer)
    } else if (this.coneSettled || this.conePrefetchTimer !== null) {
      return
    }
    this.conePrefetchTimer = setTimeout(() => {
      this.conePrefetchTimer = null
      if (this.hooks.isInactive()) return
      this.coneSettled = true
      this.views.invalidateAll()
      this.hooks.notifyTileReady()
    }, CONE_PREFETCH_IDLE_MS)
  }

  private updateZoomSettle(now: number, isFastZooming: boolean): boolean {
    if (isFastZooming) {
      this.zoomSettleUntil = now + ZOOM_SETTLE_DELAY_MS
      if (this.zoomSettleTimer !== null) clearTimeout(this.zoomSettleTimer)
      this.zoomSettleTimer = setTimeout(() => {
        this.zoomSettleTimer = null
        this.zoomSettleUntil = 0
        this.views.invalidateAll()
        if (!this.hooks.isInactive()) this.hooks.notifyTileReady()
      }, ZOOM_SETTLE_DELAY_MS)
    }
    return isFastZooming || now < this.zoomSettleUntil
  }

  /**
   * Resolve a requested tile (walking up to finest non-pruned ancestor) and insert into `desired`.
   * Returns `true` if `primary` is true and the tile (or its pack) is not yet resident.
   */
  private enqueueDesiredTile(
    { body, state, albedo, normal }: Ecv3ViewDemand<B>,
    { level, tx, ty, primary }: Ecv3TileTarget,
    kind: 0 | 1,
    priority: number,
  ): boolean {
    const packId = this.hooks.packIdForTile(level, tx, ty)
    if (!state.packs[packId]) {
      if (!this.hooks.hasPack(body, packId) || state.failedPacks.has(packId)) return false
      this.hooks.ensurePackLoaded(body, packId)
      return primary
    }
    let lv = level
    let cx = tx
    let cy = ty
    let key = ecv3TileKey(kind, lv, cx, cy)
    while (lv > 0 && !state.index.has(key)) {
      lv--
      cx >>>= 1
      cy >>>= 1
      key = ecv3TileKey(kind, lv, cx, cy)
    }
    if (!state.index.has(key)) return false
    const resMap = kind === 0 ? state.residentAlbedo : state.residentNormal
    const missing = primary && !resMap.has(key)
    const desired = kind === 0 ? albedo : normal
    const prev = desired.get(key)
    if (!prev || priority < prev.priority) {
      desired.set(key, { body, kind, key, level: lv, tx: cx, ty: cy, priority })
    }
    return missing
  }

  private commitViewDemand(view: Ecv3ViewState<B>, demand: Ecv3ViewDemand<B>, zoomSuppressing: boolean, frame: number) {
    // Admit a stable, pool-capacity-bounded set per kind by screen priority so wide/4K
    // viewports never evict and reload visible tiles in an endless stationary loop.
    const nextDemand = new Set<string>()
    const nextQueue: Ecv3TileJob<B>[] = []
    const admission = { zoomSuppressing, frame, nextDemand, nextQueue }
    this.admitViewTiles(demand, 0, admission)
    this.admitViewTiles(demand, 1, admission)
    if (nextQueue.length > 0) nextQueue.sort((a, b) => a.priority - b.priority)
    view.body = demand.body
    view.maxLevel = demand.maxLevel
    view.demand = nextDemand
    view.jobs = nextQueue
    this.flushMergedViews()
  }

  private flushMergedViews() {
    const { maxLevels, demand, jobs } = this.views.merge(this.config.bodies)
    for (const body of this.config.bodies) {
      const state = this.bodies[body]
      const nextMax = maxLevels[body]
      if (state.viewMaxLevel !== nextMax) {
        if (nextMax > state.viewMaxLevel) this.chunkCache.cancelQueued()
        state.viewMaxLevel = nextMax
        this.hooks.flushPageTables()
      }
    }
    if (demand.size === 0 && jobs.length === 0) {
      this.hooks.clearViewQueue()
    } else {
      this.hooks.replaceViewQueue(demand, jobs)
    }
  }

  private admitViewTiles(
    { body, state, albedo, normal }: Ecv3ViewDemand<B>,
    kind: 0 | 1,
    { zoomSuppressing, frame, nextDemand, nextQueue }: Ecv3ViewAdmission<B>,
  ) {
    const desired = kind === 0 ? albedo : normal
    const resMap = kind === 0 ? state.residentAlbedo : state.residentNormal
    const slots = this.slots[kind]
    const ranked = Array.from(desired.values()).sort((a, b) => a.priority - b.priority)
    const admitted = Math.min(ranked.length, this.config.slotCapacity)
    const maxLevel = this.config.levelCount - 1
    for (let i = 0; i < admitted; i++) {
      const job = ranked[i]
      nextDemand.add(`${job.body}:${job.key}`)
      const slotIndex = resMap.get(job.key)
      if (slotIndex !== undefined) {
        const slot = slots[slotIndex]
        if (slot) slot.lastUsed = frame
        continue
      }
      if (state.inFlight.has(job.key)) continue
      // During rapid scroll-zooming (or within the 90 ms settle window), skip network misses
      // for transient intermediate levels unless already in RAM cache.
      if (zoomSuppressing && job.level > 0 && job.level < maxLevel) {
        const entry = state.index.get(job.key)
        if (!entry || !this.chunkCache.hasSlice(`${body}:${entry.packId}`, entry.offset, entry.length)) continue
      }
      nextQueue.push(job)
    }
  }

  selectSlot(kind: 0 | 1): number {
    return findLruSlot(this.slots[kind])
  }

  evictSlot(kind: 0 | 1, slotIndex: number) {
    const slots = this.slots[kind]
    const evicted = slots[slotIndex]
    if (evicted) {
      const evictedBody = this.bodies[evicted.body]
      const resMap = kind === 0 ? evictedBody.residentAlbedo : evictedBody.residentNormal
      resMap.delete(evicted.key)
      if (evicted.level <= evictedBody.pagePaintLevel) evictedBody.pageDirty[kind].add(evicted)
      evictedBody.indexRevision++
      slots[slotIndex] = null
    }
  }

  touchParentSlot({ body, kind, level, tx, ty }: Ecv3TileJob<B>) {
    if (level === 0) return
    const state = this.bodies[body]
    const resMap = kind === 0 ? state.residentAlbedo : state.residentNormal
    const slots = this.slots[kind]
    let lv = level - 1
    let cx = tx >>> 1
    let cy = ty >>> 1
    while (lv >= 0) {
      const idx = resMap.get(ecv3TileKey(kind, lv, cx, cy))
      if (idx !== undefined) {
        const slot = slots[idx]
        if (slot) slot.lastUsed = this.frameCounter
        return
      }
      lv--
      cx >>>= 1
      cy >>>= 1
    }
  }
}
