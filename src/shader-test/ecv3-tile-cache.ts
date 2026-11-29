import { type Bc7TileEncoder, warmBc7Pipeline } from './bc7-gpu.ts'
import {
  Av1Height10Decoder,
  ECV3_PREFETCH_PRIORITY,
  Ecv3ChunkCache,
  ecv3TileKey,
  HeightToNormalEncoder,
  loadEcv3PackIndex,
  reassembleEcv3AvifBlob,
  unpackEcv3HeightBounds,
  warmHeightPipelines,
  type DecodedHeight10,
  type Ecv3Pack,
  type Ecv3TileEntry,
} from './ecv3.ts'
import { FOV } from './geometry.ts'
import { generateMipmaps } from './gpu.ts'
import {
  createTileSampler,
  findLruSlot,
  intersectUnitSphere,
  paintTilePageTable,
  TILE_PAGE_EMPTY,
  toPackHandle,
  VIRTUAL_TILE_INNER,
  VIRTUAL_TILE_SIZE,
  type TileVec3,
} from './virtual-tiles.ts'

export const ECV3_CDN_BASE = 'https://earth-connect-assets.pages.dev'
export const ECV3_TILE_MIPS = 5 // 512 -> 256 -> 128 -> 64 -> 32
const MAX_CONCURRENT_ECV3_DECODES = 24
const MAX_CONCURRENT_NETWORK_JOBS = 14
const MAX_UPLOADS_PER_FRAME = 6
const MAX_READY_UPLOADS = 16
const TILE_FADE_MS = 180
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

export type Ecv3TileLoupe = { lon: number; lat: number; zoom: number }

type Ecv3RayHit = { lon: number; lat: number; cosIncidence: number }
type Ecv3ViewCamera = {
  eye: TileVec3
  right: TileVec3
  up: TileVec3
  back: TileVec3
  aspect: number
  intersect: (
    eye: TileVec3,
    right: TileVec3,
    up: TileVec3,
    back: TileVec3,
    sx: number,
    sy: number,
    morph: number,
  ) => Ecv3RayHit | null
  morph: number
  planetary: boolean
}

type Ecv3ViewMotion = {
  dx: number
  dy: number
  dz: number
  panSpeed: number
  zoomRatio: number
  moved: boolean
  prevMpp: number
}
type Ecv3ViewRay = { lon: number; lat: number; effectiveMpp: number; priority: number }
type Ecv3ViewDemand<B extends string> = {
  body: B
  camera: Ecv3ViewCamera
  mpp: number
  l0TexelM: number
  entryThreshold: number
  selectionThreshold: number
  albedo: Map<number, Ecv3TileJob<B>>
  normal: Map<number, Ecv3TileJob<B>>
  onscreenMissing: number
  maxLevel: number
}

function tileU(lon: number) {
  return (((lon / (2 * Math.PI) + 0.5) % 1) + 1) % 1
}

function tileV(lat: number) {
  return Math.max(0, Math.min(0.999999, 0.5 - lat / Math.PI))
}

function intersectView({ eye, right, up, back, aspect, intersect, morph }: Ecv3ViewCamera, x: number, y: number) {
  return intersect(eye, right, up, back, x * VIEW_TAN_HALF * aspect, y * VIEW_TAN_HALF, morph)
}

function hasMissingTiles(desired: ReadonlyMap<number, unknown>, resident: ReadonlyMap<number, number>) {
  for (const key of desired.keys()) {
    if (!resident.has(key)) return true
  }
  return false
}

export type Ecv3TileSlot<B extends string> = {
  body: B
  kind: 0 | 1
  key: number
  level: number
  tx: number
  ty: number
  lastUsed: number
  readyAt: number
}

export type Ecv3TileJob<B extends string> = {
  body: B
  kind: 0 | 1
  key: number
  level: number
  tx: number
  ty: number
  priority: number
}

type ReadyUpload<B extends string> = {
  job: Ecv3TileJob<B>
  entry: Ecv3TileEntry
  bitmap?: ImageBitmap
  decoded10?: DecodedHeight10
}

export type Ecv3BodyState = {
  packs: (Ecv3Pack | null)[]
  loadingPacks: Set<number>
  failedPacks: Set<number>
  index: Map<number, Ecv3TileEntry>
  residentAlbedo: Map<number, number>
  residentNormal: Map<number, number>
  inFlight: Set<number>
  pageData: Uint8Array<ArrayBuffer>
  pageAlbedoView: Uint8Array<ArrayBuffer>
  pageNormalView: Uint8Array<ArrayBuffer>
  pageTexture: GPUTexture
  albedoPageDirty: boolean
  normalPageDirty: boolean
  viewMaxLevel: number
  indexed: boolean
  lastEye: [number, number, number] | null
  lastMpp: number
}

export type Ecv3TileCacheConfig<B extends string> = {
  bodies: readonly B[]
  baseCols: number
  baseRows: number
  levelCount: number
  packCount: number
  slotCapacity: number
  fadeStride: number
  labelPrefix: string
}

/** Upload an ImageBitmap or GPUTexture tile into an array layer with mipmaps and optional BC7 transcode. */
export function uploadEcv3TileLayer(
  device: GPUDevice,
  bc7Encoder: Bc7TileEncoder | null,
  poolTexture: GPUTexture,
  layerIndex: number,
  source: ImageBitmap | GPUTexture,
  mipLabel: string,
  bc7Label: string,
  existingEncoder?: GPUCommandEncoder,
) {
  const isBitmap = !(source instanceof GPUTexture)
  if (bc7Encoder) {
    if (isBitmap) {
      device.queue.copyExternalImageToTexture({ source }, { texture: bc7Encoder.scratch }, [
        VIRTUAL_TILE_SIZE,
        VIRTUAL_TILE_SIZE,
      ])
    }
    const encoder = existingEncoder ?? device.createCommandEncoder({ label: bc7Label })
    if (!isBitmap) {
      encoder.copyTextureToTexture({ texture: source }, { texture: bc7Encoder.scratch }, [
        VIRTUAL_TILE_SIZE,
        VIRTUAL_TILE_SIZE,
      ])
    }
    generateMipmaps(device, bc7Encoder.scratch, { mipLevelCount: ECV3_TILE_MIPS, label: mipLabel, encoder })
    bc7Encoder.encodeIntoArrayLayer(encoder, poolTexture, layerIndex)
    if (!existingEncoder) device.queue.submit([encoder.finish()])
  } else if (isBitmap) {
    device.queue.copyExternalImageToTexture({ source }, { texture: poolTexture, origin: [0, 0, layerIndex] }, [
      VIRTUAL_TILE_SIZE,
      VIRTUAL_TILE_SIZE,
    ])
    generateMipmaps(device, poolTexture, { layers: [layerIndex], mipLevelCount: ECV3_TILE_MIPS, label: mipLabel })
  } else {
    const encoder = existingEncoder ?? device.createCommandEncoder({ label: mipLabel })
    encoder.copyTextureToTexture({ texture: source }, { texture: poolTexture, origin: [0, 0, layerIndex] }, [
      VIRTUAL_TILE_SIZE,
      VIRTUAL_TILE_SIZE,
    ])
    generateMipmaps(device, poolTexture, {
      layers: [layerIndex],
      mipLevelCount: ECV3_TILE_MIPS,
      label: mipLabel,
      encoder,
    })
    if (!existingEncoder) device.queue.submit([encoder.finish()])
  }
}

/**
 * Shared ECV3 virtual tile streaming engine for Earth and planetary (Moon/Mars) caches:
 * lazy regional pack index loading, 64 KiB aligned chunk caching, settled full-depth zoom-cone
 * prefetching, WebCodecs 10-bit AV1 DEM -> GPU normal derivation, smooth per-slot crossfades,
 * paced rAF uploads, and coalesced stacked rgba8uint page-table flushes.
 */
export abstract class Ecv3TileCacheBase<B extends string> {
  protected readonly device: GPUDevice
  protected readonly useBc7: boolean
  protected readonly baseCols: number
  protected readonly baseRows: number
  protected readonly levelCount: number
  protected readonly pageW: number
  protected readonly pageH: number
  protected readonly slotCapacity: number
  protected readonly fadeStride: number
  protected readonly bodyIds: readonly B[]
  protected readonly bodies: Record<B, Ecv3BodyState>
  protected readonly controller = new AbortController()
  protected readonly albedoSlots: (Ecv3TileSlot<B> | null)[]
  protected readonly normalSlots: (Ecv3TileSlot<B> | null)[]
  protected heightEncoder: HeightToNormalEncoder | null = null
  protected readonly height10Decoder = new Av1Height10Decoder(VIRTUAL_TILE_SIZE, 4)
  protected readonly chunkCache = new Ecv3ChunkCache()
  protected readonly slotFadeValues: Float32Array<ArrayBuffer>
  protected hasActiveFades = false
  protected activeDemand = new Set<string>()
  protected pendingQueue: Ecv3TileJob<B>[] = []
  private readyUploads: ReadyUpload<B>[] = []
  private flushFrame = 0
  private zoomSettleTimer: ReturnType<typeof setTimeout> | null = null
  private zoomSettleUntil = 0
  private conePrefetchTimer: ReturnType<typeof setTimeout> | null = null
  protected coneSettled = false
  private lastConeCenterKey = ''
  private activeDecodes = 0
  private activeNetworkJobs = 0
  protected frameCounter = 0
  protected _revision = 0
  protected pausedForFlight = false
  protected destroyed = false
  protected poolAllocated = false
  protected packsAttached = false
  private readonly tileListeners = new Set<() => void>()
  private readonly textureListeners = new Set<() => void>()

  readonly slotFadeBuffer: GPUBuffer
  readonly sampler: GPUSampler

  protected constructor(device: GPUDevice, cfg: Ecv3TileCacheConfig<B>) {
    this.device = device
    this.useBc7 = device.features.has('texture-compression-bc')
    if (this.useBc7) warmBc7Pipeline(device)
    warmHeightPipelines(device)
    this.baseCols = cfg.baseCols
    this.baseRows = cfg.baseRows
    this.levelCount = cfg.levelCount
    this.pageW = cfg.baseCols << (cfg.levelCount - 1)
    this.pageH = cfg.baseRows << (cfg.levelCount - 1)
    this.slotCapacity = cfg.slotCapacity
    this.fadeStride = cfg.fadeStride
    this.bodyIds = cfg.bodies
    this.albedoSlots = Array(cfg.slotCapacity).fill(null)
    this.normalSlots = Array(cfg.slotCapacity).fill(null)
    this.slotFadeValues = new Float32Array(cfg.fadeStride * 2)
    this.slotFadeValues.fill(1)
    this.slotFadeBuffer = device.createBuffer({
      label: `${cfg.labelPrefix} ECV3 per-slot fade weights`,
      size: this.slotFadeValues.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.slotFadeBuffer, 0, this.slotFadeValues)
    this.sampler = createTileSampler(device, `${cfg.labelPrefix} ECV3 virtual tile sampler`)

    const halfBytes = this.pageW * this.pageH * 4
    const bodies = {} as Record<B, Ecv3BodyState>
    for (const body of cfg.bodies) {
      const pageData = new Uint8Array(halfBytes * 2)
      pageData.fill(TILE_PAGE_EMPTY)
      const pageTexture = device.createTexture({
        label: `${body} ECV3 tile page placeholder`,
        size: [1, 2],
        format: 'rgba8uint',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      })
      device.queue.writeTexture(
        { texture: pageTexture },
        new Uint8Array([255, 0, 255, 0, 255, 0, 255, 0]),
        { bytesPerRow: 4 },
        [1, 2],
      )
      bodies[body] = {
        packs: Array(cfg.packCount).fill(null),
        loadingPacks: new Set(),
        failedPacks: new Set(),
        index: new Map(),
        residentAlbedo: new Map(),
        residentNormal: new Map(),
        inFlight: new Set(),
        pageData,
        pageAlbedoView: pageData.subarray(0, halfBytes),
        pageNormalView: pageData.subarray(halfBytes, halfBytes * 2),
        pageTexture,
        albedoPageDirty: false,
        normalPageDirty: false,
        viewMaxLevel: cfg.levelCount - 1,
        indexed: false,
        lastEye: null,
        lastMpp: Infinity,
      }
    }
    this.bodies = bodies
  }

  protected abstract hasPack(body: B, packId: number): boolean
  protected abstract packIdForTile(level: number, tx: number, ty: number): number
  protected abstract packUrl(body: B, packId: number): string
  protected abstract ensureGpuPool(): void
  protected abstract uploadAlbedoSlot(slotIndex: number, bitmap: ImageBitmap): void
  protected abstract uploadNormalSlot(slotIndex: number, encoder: GPUCommandEncoder, normalSrc: GPUTexture): void
  protected abstract demParams(body: B): { relief: number; radiusMeters: number }
  protected abstract maxPaintLevel(state: Ecv3BodyState): number

  get revision() {
    return this._revision
  }

  subscribe(onTileReady: () => void, onTexturesChanged: () => void) {
    this.tileListeners.add(onTileReady)
    this.textureListeners.add(onTexturesChanged)
    return () => {
      this.tileListeners.delete(onTileReady)
      this.textureListeners.delete(onTexturesChanged)
    }
  }

  protected notifyTileReady() {
    for (const listener of this.tileListeners) listener()
  }

  protected notifyTexturesChanged() {
    for (const listener of this.textureListeners) listener()
  }

  attachPacks() {
    if (this.packsAttached || this.destroyed) return
    this.packsAttached = true
  }

  /** Pause queued and in-flight tile decodes/uploads while flying so camera flights stay stutter-free. */
  pauseForFlight() {
    this.pausedForFlight = true
    this.pendingQueue.length = 0
    this.activeDemand.clear()
    this.clearReadyUploads()
    this.chunkCache.cancelQueued()
    if (this.zoomSettleTimer !== null) {
      clearTimeout(this.zoomSettleTimer)
      this.zoomSettleTimer = null
    }
    this.zoomSettleUntil = 0
    if (this.conePrefetchTimer !== null) {
      clearTimeout(this.conePrefetchTimer)
      this.conePrefetchTimer = null
    }
    this.coneSettled = false
    this.lastConeCenterKey = ''
    for (const body of this.bodyIds) {
      this.bodies[body].lastEye = null
    }
  }

  protected clearReadyUploads() {
    for (const item of this.readyUploads) {
      item.bitmap?.close()
      this.bodies[item.job.body].inFlight.delete(item.job.key)
    }
    this.readyUploads.length = 0
  }

  protected pruneStaleReadyUploads() {
    if (this.readyUploads.length === 0) return
    let write = 0
    for (let i = 0; i < this.readyUploads.length; i++) {
      const item = this.readyUploads[i]
      if (this.activeDemand.has(`${item.job.body}:${item.job.key}`)) {
        this.readyUploads[write++] = item
      } else {
        item.bitmap?.close()
        this.bodies[item.job.body].inFlight.delete(item.job.key)
      }
    }
    this.readyUploads.length = write
  }

  /** Advance per-slot smooth fade-in weights; returns true while any tile is still crossfading. */
  updateFades(now: number): boolean {
    if (!this.hasActiveFades || this.destroyed) return false
    let anyFading = false
    for (let i = 0; i < this.slotCapacity; i++) {
      const a = this.albedoSlots[i]
      if (a) {
        const r = Math.max(0, Math.min(1, (now - a.readyAt) / TILE_FADE_MS))
        this.slotFadeValues[i] = r * r * (3 - 2 * r)
        if (r < 1) anyFading = true
      } else {
        this.slotFadeValues[i] = 1
      }
      const n = this.normalSlots[i]
      if (n) {
        const r = Math.max(0, Math.min(1, (now - n.readyAt) / TILE_FADE_MS))
        this.slotFadeValues[this.fadeStride + i] = r * r * (3 - 2 * r)
        if (r < 1) anyFading = true
      } else {
        this.slotFadeValues[this.fadeStride + i] = 1
      }
    }
    this.device.queue.writeBuffer(this.slotFadeBuffer, 0, this.slotFadeValues)
    this.hasActiveFades = anyFading
    this._revision++
    return anyFading
  }

  protected allocatePageTextures(): GPUTexture[] {
    const oldTextures: GPUTexture[] = []
    for (const body of this.bodyIds) {
      const state = this.bodies[body]
      oldTextures.push(state.pageTexture)
      state.pageTexture = this.device.createTexture({
        label: `${body} ECV3 virtual tile page table`,
        size: [this.pageW, this.pageH * 2],
        format: 'rgba8uint',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      })
      state.pageData.fill(TILE_PAGE_EMPTY)
      this.device.queue.writeTexture({ texture: state.pageTexture }, state.pageData, { bytesPerRow: this.pageW * 4 }, [
        this.pageW,
        this.pageH * 2,
      ])
    }
    return oldTextures
  }

  protected retireOldTextures(oldTextures: GPUTexture[]) {
    void this.device.queue
      .onSubmittedWorkDone()
      .then(() => {
        for (const tex of oldTextures) tex.destroy()
      })
      .catch(() => undefined)
  }

  protected ensurePackLoaded(body: B, packId: number) {
    const state = this.bodies[body]
    if (
      this.destroyed ||
      !this.hasPack(body, packId) ||
      state.packs[packId] ||
      state.loadingPacks.has(packId) ||
      state.failedPacks.has(packId)
    ) {
      return
    }
    state.loadingPacks.add(packId)
    void this.loadPackIndex(body, packId, this.controller.signal)
  }

  private async loadPackIndex(body: B, packId: number, signal: AbortSignal) {
    const state = this.bodies[body]
    try {
      const handle = toPackHandle(this.packUrl(body, packId))
      const loaded = await loadEcv3PackIndex(handle, packId, signal)
      if (!loaded || signal.aborted || this.destroyed) {
        state.loadingPacks.delete(packId)
        if (!signal.aborted && !this.destroyed) state.failedPacks.add(packId)
        return
      }
      state.packs[packId] = loaded.pack
      if (loaded.chunk0) this.chunkCache.seedChunk(`${body}:${packId}`, 0, loaded.chunk0)
      state.loadingPacks.delete(packId)
      for (const [key, entry] of loaded.entries) state.index.set(key, entry)
      if (!state.indexed && state.index.size > 0) state.indexed = true
      if (state.index.size > 0) this.notifyTileReady()
    } catch (error) {
      state.loadingPacks.delete(packId)
      if (!signal.aborted && !this.destroyed && error instanceof Error && error.message.includes('(404)')) {
        state.failedPacks.add(packId)
      }
    }
  }

  protected updateTileView(
    body: B,
    camera: Ecv3ViewCamera,
    radiusMetres: number,
    mpp: number,
    loupe?: Ecv3TileLoupe | null,
  ) {
    this.pausedForFlight = false
    const state = this.bodies[body]
    const motion = this.trackViewMotion(state, camera.eye, mpp)
    const l0TexelM = (2 * Math.PI * radiusMetres) / (this.baseCols * VIRTUAL_TILE_INNER)
    const entryThreshold = l0TexelM * (camera.planetary ? 2.4 : 2.75)
    const selectionThreshold = camera.planetary ? entryThreshold : l0TexelM * 3.8
    const loupeMpp = loupe ? mpp / Math.max(1, loupe.zoom) : Infinity
    if (Math.min(mpp, loupeMpp) > selectionThreshold) {
      this.prewarmOrbitalView(body, camera, mpp, entryThreshold)
      return
    }

    if (camera.planetary && state.indexed) this.ensureGpuPool()
    const frame = ++this.frameCounter
    const zoomSuppressing = this.updateZoomSettle(performance.now(), motion.zoomRatio > 1.08 || motion.zoomRatio < 0.92)
    const demand: Ecv3ViewDemand<B> = {
      body,
      camera,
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
    this.commitViewDemand(body, demand.albedo, demand.normal, demand.maxLevel, zoomSuppressing, frame)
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
    if (camera.planetary && activeLoupe) {
      this.requestViewPoint(demand, activeLoupe.lon, activeLoupe.lat, loupeMpp, -2, 1, 0, false, true)
    }
    if (samplesView && demand.onscreenMissing === 0) {
      if (mpp > entryThreshold) this.prefetchSettledCenter(body, camera, 1)
      else if (!zoomSuppressing) this.warmSecondaryView(demand, motion, onscreen, offscreen)
    }
    if (!camera.planetary && activeLoupe) {
      this.requestViewPoint(demand, activeLoupe.lon, activeLoupe.lat, loupeMpp, -2, 1, 0, false, true)
    }
  }

  private trackViewMotion(state: Ecv3BodyState, eye: TileVec3, mpp: number): Ecv3ViewMotion {
    const prevEye = state.lastEye
    const prevMpp = state.lastMpp
    const dx = prevEye ? eye[0] - prevEye[0] : 0
    const dy = prevEye ? eye[1] - prevEye[1] : 0
    const dz = prevEye ? eye[2] - prevEye[2] : 0
    const panSpeed = Math.hypot(dx, dy, dz)
    const zoomRatio = Number.isFinite(prevMpp) && mpp > 0 ? prevMpp / mpp : 1
    const moved = prevEye === null || panSpeed > 1e-4 || Math.abs(zoomRatio - 1) > 0.015
    this.scheduleConePrefetch(moved)
    state.lastEye = [eye[0], eye[1], eye[2]]
    state.lastMpp = mpp
    return { dx, dy, dz, panSpeed, zoomRatio, moved, prevMpp }
  }

  private prefetchSettledCenter(body: B, camera: Ecv3ViewCamera, level: number) {
    if (!this.coneSettled) return
    const center = intersectView(camera, 0, 0)
    if (center) this.prefetchZoomCone(body, center.lon, center.lat, level)
  }

  private prewarmOrbitalView(body: B, camera: Ecv3ViewCamera, mpp: number, entryThreshold: number) {
    this.pendingQueue.length = 0
    // Moon and Mars can warm the visible L0 packs and tiles from farther out than Earth.
    const jobs = camera.planetary && mpp <= entryThreshold * 5 ? this.collectOrbitalTiles(body, camera) : null
    if (jobs?.length) {
      jobs.sort((a, b) => a.priority - b.priority)
      jobs.length = Math.min(jobs.length, 16)
      this.replaceViewQueue(new Set(jobs.map(job => `${job.body}:${job.key}`)), jobs)
    } else {
      this.activeDemand.clear()
      this.pruneStaleReadyUploads()
    }
    this.prefetchSettledCenter(body, camera, 0)
  }

  private collectOrbitalTiles(body: B, camera: Ecv3ViewCamera) {
    const state = this.bodies[body]
    const jobs: Ecv3TileJob<B>[] = []
    const seen = new Set<number>()
    for (let gy = -2; gy <= 2; gy++) {
      for (let gx = -2; gx <= 2; gx++) {
        const hit = intersectView(camera, gx * 0.35, gy * 0.35)
        if (!hit) continue
        const tx = Math.floor(tileU(hit.lon) * this.baseCols) % this.baseCols
        const ty = Math.max(0, Math.min(this.baseRows - 1, Math.floor(tileV(hit.lat) * this.baseRows)))
        const packId = this.packIdForTile(0, tx, ty)
        if (!state.packs[packId]) {
          this.ensurePackLoaded(body, packId)
          continue
        }
        for (const kind of [0, 1] as const) {
          const key = ecv3TileKey(kind, 0, tx, ty)
          if (seen.has(key) || !state.index.has(key) || state.inFlight.has(key)) continue
          const resident = kind === 0 ? state.residentAlbedo : state.residentNormal
          if (resident.has(key)) continue
          seen.add(key)
          jobs.push({ body, kind, key, level: 0, tx, ty, priority: gx * gx + gy * gy + kind * 0.1 })
        }
      }
    }
    return jobs
  }

  private collectViewRays(
    demand: Ecv3ViewDemand<B>,
    onscreen: Ecv3ViewRay[],
    offscreen: Ecv3ViewRay[],
    retainRays: boolean,
  ) {
    const { camera, mpp, entryThreshold } = demand
    const prewarm = mpp > entryThreshold
    const { eye, right, up, back, aspect, morph, intersect, planetary } = camera
    const axis = prewarm ? EARTH_PREWARM_AXIS : planetary ? PLANET_VIEW_AXIS : EARTH_VIEW_AXIS
    const minIncidence = planetary ? 0.55 : 0.45
    let retainForWarming = retainRays && !prewarm
    for (const y of axis) {
      for (const x of axis) {
        const hit = intersect(eye, right, up, back, x.slope * aspect, y.slope, morph)
        if (!hit) continue
        const effectiveMpp = mpp / Math.max(minIncidence, hit.cosIncidence)
        const priority = x.distSq + y.distSq
        if (x.offscreen || y.offscreen) {
          if (retainForWarming) offscreen.push({ lon: hit.lon, lat: hit.lat, effectiveMpp, priority: priority + 4 })
          continue
        }
        this.requestViewPoint(
          demand,
          hit.lon,
          hit.lat,
          effectiveMpp,
          priority,
          0,
          prewarm ? 80 : 0,
          false,
          true,
          prewarm,
        )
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
    lon: number,
    lat: number,
    mpp: number,
    distSq: number,
    halo: number,
    priorityBias: number,
    includeParent: boolean,
    onscreen: boolean,
    prewarm = false,
  ) {
    if (mpp > demand.selectionThreshold) return
    const { camera, entryThreshold, l0TexelM } = demand
    const rawLevel = camera.planetary
      ? Math.floor(Math.log2((l0TexelM * 1.55) / Math.max(1, mpp)))
      : mpp > entryThreshold
        ? 0
        : Math.ceil(Math.log2(l0TexelM / Math.max(mpp, 1)) + 0.55)
    const targetLevel = Math.max(0, Math.min(prewarm ? 0 : this.levelCount - 1, rawLevel))
    if ((camera.planetary || priorityBias === 0) && targetLevel > demand.maxLevel) demand.maxLevel = targetLevel

    const u = tileU(lon)
    const v = tileV(lat)
    const primary = onscreen && priorityBias === 0
    this.requestViewLevel(demand, u, v, 0, targetLevel === 0 ? halo : 0, distSq, priorityBias, -10, primary)
    if (targetLevel >= 1) this.requestViewLevel(demand, u, v, targetLevel, halo, distSq, priorityBias, 0, primary)
    if (includeParent && targetLevel >= 2)
      this.requestViewLevel(demand, u, v, targetLevel - 1, 0, distSq, priorityBias, 6, false)
  }

  private requestViewLevel(
    demand: Ecv3ViewDemand<B>,
    u: number,
    v: number,
    level: number,
    radius: number,
    distSq: number,
    priorityBias: number,
    levelBias: number,
    primary: boolean,
  ) {
    const cols = this.baseCols << level
    const rows = this.baseRows << level
    const cx = Math.floor(u * cols) % cols
    const cy = Math.max(0, Math.min(rows - 1, Math.floor(v * rows)))
    const planetary = demand.camera.planetary
    const penaltyScale = planetary ? 0.25 : 0.35
    const normalBias = planetary ? 0.08 : 0.4
    const basePriority = planetary ? levelBias + (distSq + priorityBias) : priorityBias + levelBias + distSq
    if (radius === 0) {
      this.requestViewTilePair(demand, level, cx, cy, basePriority, normalBias, primary)
      return
    }
    for (let dy = -radius; dy <= radius; dy++) {
      const ty = cy + dy
      if (ty < 0 || ty >= rows) continue
      for (let dx = -radius; dx <= radius; dx++) {
        const tx = (cx + dx + cols) % cols
        const priority = basePriority + (dx * dx + dy * dy) * penaltyScale
        this.requestViewTilePair(demand, level, tx, ty, priority, normalBias, primary)
      }
    }
  }

  private requestViewTilePair(
    demand: Ecv3ViewDemand<B>,
    level: number,
    tx: number,
    ty: number,
    priority: number,
    normalBias: number,
    primary: boolean,
  ) {
    const { body, albedo, normal } = demand
    if (this.enqueueDesiredTile(body, albedo, normal, 0, level, tx, ty, priority, primary)) demand.onscreenMissing++
    if (this.enqueueDesiredTile(body, albedo, normal, 1, level, tx, ty, priority + normalBias, primary))
      demand.onscreenMissing++
  }

  private warmSecondaryView(
    demand: Ecv3ViewDemand<B>,
    motion: Ecv3ViewMotion,
    onscreen: Ecv3ViewRay[],
    offscreen: Ecv3ViewRay[],
  ) {
    const planetary = demand.camera.planetary
    for (const ray of onscreen) {
      this.requestViewPoint(
        demand,
        ray.lon,
        ray.lat,
        ray.effectiveMpp,
        ray.priority,
        0,
        planetary ? 2 : 20,
        true,
        false,
      )
    }
    for (const ray of offscreen) {
      this.requestViewPoint(
        demand,
        ray.lon,
        ray.lat,
        ray.effectiveMpp,
        ray.priority,
        0,
        planetary ? 4 : 40,
        false,
        false,
      )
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
      if (hit) this.requestViewPoint(demand, hit.lon, hit.lat, mpp, 0.25, 1, 90, false, false)
    }
    const zoomingIn = zoomRatio > 1.02
    if (!zoomingIn && moved) return
    const center = intersectView(camera, 0, 0)
    if (!center) return
    this.requestViewPoint(demand, center.lon, center.lat, mpp * 0.48, 0, 0, zoomingIn ? 75 : 115, false, false)
    if (this.coneSettled && demand.maxLevel < this.levelCount - 1) {
      this.prefetchZoomCone(body, center.lon, center.lat, demand.maxLevel + 1)
    }
  }

  private warmPlanetaryView(demand: Ecv3ViewDemand<B>, motion: Ecv3ViewMotion) {
    const { camera, mpp, body } = demand
    const { right, up } = camera
    const { dx, dy, dz, prevMpp } = motion
    if (Number.isFinite(prevMpp) && mpp < prevMpp * 0.985 && demand.maxLevel < this.levelCount - 1) {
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
        this.requestViewPoint(demand, hit.lon, hit.lat, effectiveMpp, 8 + i * i, 0, 0, false, false)
      }
    }

    if (demand.maxLevel >= this.levelCount - 1) return
    const state = this.bodies[body]
    if (hasMissingTiles(demand.albedo, state.residentAlbedo) || hasMissingTiles(demand.normal, state.residentNormal))
      return
    const nextLevel = demand.maxLevel + 1
    this.requestCenterRing(demand, nextLevel, 0.28, 12)
    this.prefetchSettledCenter(body, camera, nextLevel)
  }

  private requestCenterRing(demand: Ecv3ViewDemand<B>, level: number, step: number, bias: number) {
    const cols = this.baseCols << level
    const rows = this.baseRows << level
    for (let gy = -1; gy <= 1; gy++) {
      for (let gx = -1; gx <= 1; gx++) {
        const hit = intersectView(demand.camera, gx * step, gy * step)
        if (!hit) continue
        const tx = Math.floor(tileU(hit.lon) * cols) % cols
        const ty = Math.max(0, Math.min(rows - 1, Math.floor(tileV(hit.lat) * rows)))
        this.requestViewTilePair(demand, level, tx, ty, bias + (gx * gx + gy * gy), 0.08, false)
      }
    }
  }

  /**
   * Prefetch the entire center zoom cone (`startLevel .. maxLevel`) into the 32 MiB RAM chunk cache
   * once the user stops panning/rotating. Uses zero GPU pool slots and low-priority background streams.
   */
  protected prefetchZoomCone(body: B, lon: number, lat: number, startLevel: number) {
    const state = this.bodies[body]
    const u = tileU(lon)
    const v = tileV(lat)
    const maxLevel = this.levelCount - 1
    const centerKey = `${body}:${Math.floor(u * (this.baseCols << maxLevel))}:${Math.floor(v * (this.baseRows << maxLevel))}:${startLevel}`
    const packSet = new Set<number>()
    const prefetchLoaded = this.lastConeCenterKey !== centerKey

    for (let level = Math.max(0, startLevel); level <= maxLevel; level++) {
      this.prefetchConeLevel(body, state, u, v, level, startLevel, prefetchLoaded, packSet)
    }
    if (packSet.size === 0) this.lastConeCenterKey = centerKey
  }

  private prefetchConeLevel(
    body: B,
    state: Ecv3BodyState,
    u: number,
    v: number,
    level: number,
    startLevel: number,
    prefetchLoaded: boolean,
    pendingPacks: Set<number>,
  ) {
    const cols = this.baseCols << level
    const rows = this.baseRows << level
    const isDeepest = level === this.levelCount - 1
    const x0 = isDeepest ? Math.floor(u * cols) - 1 : Math.floor(u * cols - 0.5)
    const y0 = isDeepest ? Math.floor(v * rows) - 1 : Math.floor(v * rows - 0.5)
    const span = isDeepest ? 3 : 2
    const levelPriority = ECV3_PREFETCH_PRIORITY + (level - startLevel) * 10
    for (let dy = 0; dy < span; dy++) {
      const ty = y0 + dy
      if (ty < 0 || ty >= rows) continue
      for (let dx = 0; dx < span; dx++) {
        const tx = (x0 + dx + cols) % cols
        const packId = this.packIdForTile(level, tx, ty)
        if (!this.hasPack(body, packId)) continue
        const pack = state.packs[packId]
        if (!pack) {
          if (!pendingPacks.has(packId)) {
            pendingPacks.add(packId)
            this.ensurePackLoaded(body, packId)
          }
          continue
        }
        if (prefetchLoaded) {
          const priority = levelPriority + (dx === 1 && dy === 1 ? 0 : 2)
          this.prefetchConeTile(state, pack, `${body}:${packId}`, level, tx, ty, priority)
        }
      }
    }
  }

  private prefetchConeTile(
    state: Ecv3BodyState,
    pack: Ecv3Pack,
    packKey: string,
    level: number,
    tx: number,
    ty: number,
    priority: number,
  ) {
    for (const kind of [0, 1] as const) {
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
      const entry = state.index.get(key)
      if (entry) this.chunkCache.prefetchSlice(pack.handle, packKey, entry.offset, entry.length, priority + kind)
    }
  }

  protected scheduleConePrefetch(cameraMoved: boolean) {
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
      if (this.destroyed || this.pausedForFlight) return
      this.coneSettled = true
      this.notifyTileReady()
    }, CONE_PREFETCH_IDLE_MS)
  }

  protected updateZoomSettle(now: number, isFastZooming: boolean): boolean {
    if (isFastZooming) {
      this.zoomSettleUntil = now + ZOOM_SETTLE_DELAY_MS
      if (this.zoomSettleTimer !== null) clearTimeout(this.zoomSettleTimer)
      this.zoomSettleTimer = setTimeout(() => {
        this.zoomSettleTimer = null
        if (!this.destroyed && !this.pausedForFlight) this.notifyTileReady()
      }, ZOOM_SETTLE_DELAY_MS)
    }
    return isFastZooming || now < this.zoomSettleUntil
  }

  /**
   * Resolve a requested tile (walking up to finest non-pruned ancestor) and insert into `desired`.
   * Returns `true` if `isOnscreenTarget` is true and the tile (or its pack) is not yet resident.
   */
  protected enqueueDesiredTile(
    body: B,
    desiredAlbedo: Map<number, Ecv3TileJob<B>>,
    desiredNormal: Map<number, Ecv3TileJob<B>>,
    kind: 0 | 1,
    level: number,
    tx: number,
    ty: number,
    priority: number,
    isOnscreenTarget: boolean,
  ): boolean {
    const state = this.bodies[body]
    const packId = this.packIdForTile(level, tx, ty)
    if (!state.packs[packId]) {
      if (!this.hasPack(body, packId) || state.failedPacks.has(packId)) return false
      this.ensurePackLoaded(body, packId)
      return isOnscreenTarget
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
    const missing = isOnscreenTarget && !resMap.has(key)
    const desired = kind === 0 ? desiredAlbedo : desiredNormal
    const prev = desired.get(key)
    if (!prev || priority < prev.priority) {
      desired.set(key, { body, kind, key, level: lv, tx: cx, ty: cy, priority })
    }
    return missing
  }

  protected commitViewDemand(
    body: B,
    desiredAlbedo: Map<number, Ecv3TileJob<B>>,
    desiredNormal: Map<number, Ecv3TileJob<B>>,
    maxSeenLevel: number,
    zoomSuppressing: boolean,
    frame: number,
  ) {
    const state = this.bodies[body]
    if (state.viewMaxLevel !== maxSeenLevel) {
      if (maxSeenLevel > state.viewMaxLevel) this.chunkCache.cancelQueued()
      state.viewMaxLevel = maxSeenLevel
      state.albedoPageDirty = true
      state.normalPageDirty = true
    }
    if (state.albedoPageDirty || state.normalPageDirty) this.flushPageTables()

    // Admit a stable, pool-capacity-bounded set per kind by screen priority so wide/4K
    // viewports never evict and reload visible tiles in an endless stationary loop.
    const nextDemand = new Set<string>()
    const nextQueue: Ecv3TileJob<B>[] = []
    this.admitViewTiles(body, desiredAlbedo, state, 0, zoomSuppressing, frame, nextDemand, nextQueue)
    this.admitViewTiles(body, desiredNormal, state, 1, zoomSuppressing, frame, nextDemand, nextQueue)
    if (nextQueue.length > 0) nextQueue.sort((a, b) => a.priority - b.priority)
    this.replaceViewQueue(nextDemand, nextQueue)
  }

  private admitViewTiles(
    body: B,
    desired: Map<number, Ecv3TileJob<B>>,
    state: Ecv3BodyState,
    kind: 0 | 1,
    zoomSuppressing: boolean,
    frame: number,
    nextDemand: Set<string>,
    nextQueue: Ecv3TileJob<B>[],
  ) {
    const resMap = kind === 0 ? state.residentAlbedo : state.residentNormal
    const slots = kind === 0 ? this.albedoSlots : this.normalSlots
    const ranked = Array.from(desired.values()).sort((a, b) => a.priority - b.priority)
    const admitted = Math.min(ranked.length, this.slotCapacity)
    const maxLevel = this.levelCount - 1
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

  private replaceViewQueue(demand: Set<string>, queue: Ecv3TileJob<B>[]) {
    this.activeDemand = demand
    this.pruneStaleReadyUploads()
    if (queue.length === 0) {
      this.pendingQueue.length = 0
      return
    }
    this.pendingQueue = queue
    this.pumpQueue()
  }

  protected pumpQueue() {
    for (
      let i = 0;
      i < this.pendingQueue.length &&
      this.activeDecodes < MAX_CONCURRENT_ECV3_DECODES &&
      this.readyUploads.length < MAX_READY_UPLOADS &&
      !this.destroyed;
    ) {
      const job = this.pendingQueue[i]
      const state = this.bodies[job.body]
      const resMap = job.kind === 0 ? state.residentAlbedo : state.residentNormal
      if (resMap.has(job.key) || state.inFlight.has(job.key)) {
        this.pendingQueue.splice(i, 1)
        continue
      }
      const entry = state.index.get(job.key)
      if (!entry) {
        this.pendingQueue.splice(i, 1)
        continue
      }
      const pack = state.packs[entry.packId]
      if (!pack || !pack.templates.has(entry.tplId)) {
        this.pendingQueue.splice(i, 1)
        continue
      }
      const isRamHit = this.chunkCache.hasSlice(`${job.body}:${entry.packId}`, entry.offset, entry.length)
      if (!isRamHit && this.activeNetworkJobs >= MAX_CONCURRENT_NETWORK_JOBS) {
        i++
        continue
      }
      this.pendingQueue.splice(i, 1)
      state.inFlight.add(job.key)
      this.activeDecodes++
      if (!isRamHit) this.activeNetworkJobs++
      void this.decodeAndUpload(job, entry, pack, !isRamHit)
    }
  }

  private allocateSlot(kind: 0 | 1): number {
    const slots = kind === 0 ? this.albedoSlots : this.normalSlots
    const slotIndex = findLruSlot(slots)
    const evicted = slots[slotIndex]
    if (evicted) {
      const evictedBody = this.bodies[evicted.body]
      const resMap = kind === 0 ? evictedBody.residentAlbedo : evictedBody.residentNormal
      resMap.delete(evicted.key)
      if (kind === 0) evictedBody.albedoPageDirty = true
      else evictedBody.normalPageDirty = true
      slots[slotIndex] = null
    }
    return slotIndex
  }

  private async decodeAndUpload(job: Ecv3TileJob<B>, entry: Ecv3TileEntry, pack: Ecv3Pack, holdsNetworkSlot: boolean) {
    const { signal } = this.controller
    const state = this.bodies[job.body]
    let bitmap: ImageBitmap | undefined
    let transferredToUpload = false
    let networkSlotHeld = holdsNetworkSlot
    const releaseNetworkSlot = () => {
      if (!networkSlotHeld) return
      networkSlotHeld = false
      this.activeNetworkJobs--
      this.pumpQueue()
    }
    try {
      const tpl = pack.templates.get(entry.tplId)
      if (!tpl) return
      const obuBytes = await this.chunkCache.readSlice(
        pack.handle,
        `${job.body}:${entry.packId}`,
        entry.offset,
        entry.length,
        signal,
        job.priority,
      )
      releaseNetworkSlot()
      if (signal.aborted || this.destroyed || this.pausedForFlight) return
      let decoded10: DecodedHeight10 | null = null
      if (job.kind === 1) {
        decoded10 = await this.height10Decoder.decode(obuBytes, signal)
        if (signal.aborted || this.destroyed || this.pausedForFlight) return
      }
      if (!decoded10) {
        const avifBlob = reassembleEcv3AvifBlob(tpl, obuBytes)
        bitmap = await createImageBitmap(avifBlob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
        if (signal.aborted || this.destroyed || this.pausedForFlight) return
      }

      this.readyUploads.push({ job, entry, bitmap, decoded10: decoded10 ?? undefined })
      bitmap = undefined
      transferredToUpload = true
      this.scheduleFlush()
    } catch {
      // Transient aborts/decode errors degrade gracefully to coarser levels or base textures.
    } finally {
      bitmap?.close()
      if (networkSlotHeld) {
        networkSlotHeld = false
        this.activeNetworkJobs--
      }
      if (!transferredToUpload) state.inFlight.delete(job.key)
      this.activeDecodes--
      this.pumpQueue()
    }
  }

  private touchParentSlot(body: B, kind: 0 | 1, level: number, tx: number, ty: number) {
    const state = this.bodies[body]
    const resMap = kind === 0 ? state.residentAlbedo : state.residentNormal
    const slots = kind === 0 ? this.albedoSlots : this.normalSlots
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

  private uploadDecodedTile(item: ReadyUpload<B>, now: number) {
    const { job, entry, bitmap, decoded10 } = item
    const state = this.bodies[job.body]
    try {
      if (!this.activeDemand.has(`${job.body}:${job.key}`)) return
      this.ensureGpuPool()
      if (job.kind === 0) {
        if (!bitmap) return
        if (job.level > 0) this.touchParentSlot(job.body, 0, job.level, job.tx, job.ty)
        const slotIndex = this.allocateSlot(0)
        this.uploadAlbedoSlot(slotIndex, bitmap)
        this.albedoSlots[slotIndex] = {
          body: job.body,
          kind: 0,
          key: job.key,
          level: job.level,
          tx: job.tx,
          ty: job.ty,
          lastUsed: this.frameCounter,
          readyAt: now,
        }
        state.residentAlbedo.set(job.key, slotIndex)
        this.slotFadeValues[slotIndex] = 0
        this.hasActiveFades = true
        state.albedoPageDirty = true
      } else {
        if (!this.heightEncoder || (!decoded10 && !bitmap)) return
        if (job.level > 0) this.touchParentSlot(job.body, 1, job.level, job.tx, job.ty)
        const { spanM } = unpackEcv3HeightBounds(entry.aux)
        const { relief, radiusMeters } = this.demParams(job.body)
        const cols = this.baseCols << job.level
        const rows = this.baseRows << job.level
        const slotIndex = this.allocateSlot(1)
        const encoder = this.device.createCommandEncoder({ label: 'ECV3 height->normal upload' })
        if (decoded10) {
          this.heightEncoder.encodeFromHeight10(encoder, decoded10, spanM, relief, radiusMeters, cols, rows, job.ty)
        } else {
          this.heightEncoder.encodeFromBitmap(encoder, bitmap!, spanM, relief, radiusMeters, cols, rows, job.ty)
        }
        this.uploadNormalSlot(slotIndex, encoder, this.heightEncoder.outputTexture)
        this.device.queue.submit([encoder.finish()])
        this.normalSlots[slotIndex] = {
          body: job.body,
          kind: 1,
          key: job.key,
          level: job.level,
          tx: job.tx,
          ty: job.ty,
          lastUsed: this.frameCounter,
          readyAt: now,
        }
        state.residentNormal.set(job.key, slotIndex)
        this.slotFadeValues[this.fadeStride + slotIndex] = 0
        this.hasActiveFades = true
        state.normalPageDirty = true
      }
    } catch {
      // Transient upload error degrades gracefully to coarser levels or base textures.
    } finally {
      bitmap?.close()
      state.inFlight.delete(job.key)
    }
  }

  /** Pace GPU tile uploads (<=6/frame) and coalesce dirty page-table halves to once per rAF. */
  private scheduleFlush() {
    if (this.flushFrame || this.destroyed) return
    this.flushFrame = requestAnimationFrame(() => {
      this.flushFrame = 0
      if (this.destroyed) return
      if (this.pausedForFlight) {
        this.clearReadyUploads()
        return
      }
      if (this.readyUploads.length > 0) {
        if (this.readyUploads.length > MAX_UPLOADS_PER_FRAME) {
          this.readyUploads.sort((a, b) => a.job.priority - b.job.priority)
        }
        const count = Math.min(MAX_UPLOADS_PER_FRAME, this.readyUploads.length)
        const now = performance.now()
        for (let i = 0; i < count; i++) {
          this.uploadDecodedTile(this.readyUploads.shift()!, now)
        }
      }
      if (this.poolAllocated && this.flushPageTables()) {
        this.notifyTileReady()
      }
      this.pumpQueue()
      if (this.readyUploads.length > 0) this.scheduleFlush()
    })
  }

  protected flushPageTables(): boolean {
    if (!this.poolAllocated || this.destroyed) return false
    const rowBytes = this.pageW * 4
    let wrote = false
    for (const body of this.bodyIds) {
      const state = this.bodies[body]
      if (!state.albedoPageDirty && !state.normalPageDirty) continue
      const cap = this.maxPaintLevel(state)
      const matches = (slot: Ecv3TileSlot<B>) => slot.body === body && slot.level <= cap
      if (state.albedoPageDirty && state.normalPageDirty) {
        state.albedoPageDirty = false
        state.normalPageDirty = false
        paintTilePageTable(state.pageAlbedoView, this.pageW, this.levelCount, this.albedoSlots, matches)
        paintTilePageTable(state.pageNormalView, this.pageW, this.levelCount, this.normalSlots, matches)
        this.device.queue.writeTexture({ texture: state.pageTexture }, state.pageData, { bytesPerRow: rowBytes }, [
          this.pageW,
          this.pageH * 2,
        ])
        wrote = true
      } else if (state.albedoPageDirty) {
        state.albedoPageDirty = false
        paintTilePageTable(state.pageAlbedoView, this.pageW, this.levelCount, this.albedoSlots, matches)
        this.device.queue.writeTexture(
          { texture: state.pageTexture, origin: [0, 0, 0] },
          state.pageAlbedoView,
          { bytesPerRow: rowBytes },
          [this.pageW, this.pageH],
        )
        wrote = true
      } else if (state.normalPageDirty) {
        state.normalPageDirty = false
        paintTilePageTable(state.pageNormalView, this.pageW, this.levelCount, this.normalSlots, matches)
        this.device.queue.writeTexture(
          { texture: state.pageTexture, origin: [0, this.pageH, 0] },
          state.pageNormalView,
          { bytesPerRow: rowBytes },
          [this.pageW, this.pageH],
        )
        wrote = true
      }
    }
    if (wrote) this._revision++
    return wrote
  }

  protected destroyBase() {
    if (this.flushFrame) {
      cancelAnimationFrame(this.flushFrame)
      this.flushFrame = 0
    }
    if (this.zoomSettleTimer !== null) {
      clearTimeout(this.zoomSettleTimer)
      this.zoomSettleTimer = null
    }
    if (this.conePrefetchTimer !== null) {
      clearTimeout(this.conePrefetchTimer)
      this.conePrefetchTimer = null
    }
    this.clearReadyUploads()
    this.controller.abort()
    this.chunkCache.clear()
    this.height10Decoder.destroy()
    this.heightEncoder?.destroy()
    this.heightEncoder = null
    this.pendingQueue.length = 0
    this.activeDemand.clear()
    this.tileListeners.clear()
    this.textureListeners.clear()
    for (const body of this.bodyIds) {
      const state = this.bodies[body]
      state.residentAlbedo.clear()
      state.residentNormal.clear()
      state.inFlight.clear()
      state.index.clear()
      state.pageTexture.destroy()
    }
    this.slotFadeBuffer.destroy()
  }
}
