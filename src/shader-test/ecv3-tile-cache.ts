import {
  Av1Height10Decoder,
  decodeEcv3Albedo,
  decodeEcv3Bitmap,
  Ecv3ChunkCache,
  isEcv3GrayscaleAlbedo,
  loadEcv3PackIndex,
  unpackEcv3HeightBounds,
  type DecodedHeight10,
  type Ecv3Pack,
  type Ecv3TileEntry,
  type Ecv3Template,
} from './ecv3.ts'
import { Av1OpaqueAlbedoDecoder, type Ecv3DecodeRequest } from './ecv3Decoders.ts'
import { recordEcv3BackoffRetry, recordEcv3PackIndex, recordEcv3TileResult } from './ecv3NetProfiler.ts'
import { Ecv3TileGpuPool } from './ecv3TileGpuPool.ts'
import { Ecv3TileScheduler, type Ecv3TileLoupe, type Ecv3ViewCamera } from './ecv3TileScheduler.ts'
import type { Ecv3BodyState, Ecv3TileCacheConfig, Ecv3TileJob, Ecv3TileSlot } from './ecv3TileTypes.ts'
import { getGpuWorkScheduler, type GpuWorkBatch, type GpuWorkScheduler } from './gpuWorkScheduler.ts'
import { createTileSampler, toPackHandle, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

export type { Ecv3TileLoupe } from './ecv3TileScheduler.ts'
export type { Ecv3BodyState } from './ecv3TileTypes.ts'

export const ECV3_CDN_BASE = 'https://earth-connect-assets.pages.dev'
const MAX_CONCURRENT_ECV3_DECODES = 4
const MAX_CONCURRENT_NETWORK_JOBS = 20
const MAX_READY_UPLOADS = 24

type DecodedAlbedo = {
  kind: 'albedo'
  image: ImageBitmap | VideoFrame
  grayscale: boolean
  fallback?: () => Promise<ImageBitmap>
}
type DecodedHeight = { kind: 'height'; image: DecodedHeight10 | ImageBitmap }
type DecodedTile = DecodedAlbedo | DecodedHeight

type ReadyUpload<B extends string> = { job: Ecv3TileJob<B>; entry: Ecv3TileEntry; tile: DecodedTile }
type QueuedDecode<B extends string> = {
  job: Ecv3TileJob<B>
  entry: Ecv3TileEntry
  tpl: Ecv3Template
  obuBytes: Uint8Array
  ramHit: boolean
  netMs: number
}

const FAILURE_RETRY_DELAYS_MS = [1500, 3000, 6000] as const

function closeTile({ image }: DecodedTile) {
  if ('close' in image) image.close()
}

/**
 * Shared ECV3 virtual tile streaming engine for Earth and planetary (Moon/Mars) caches:
 * lazy regional pack index loading, 64 KiB aligned chunk caching, settled full-depth zoom-cone
 * prefetching, WebCodecs 10-bit AV1 DEM -> GPU normal derivation, smooth per-slot crossfades,
 * paced rAF uploads, and coalesced stacked rgba8uint page-table flushes.
 */
export abstract class Ecv3TileCacheBase<B extends string> {
  protected readonly baseCols: number
  protected readonly baseRows: number
  protected readonly bodyIds: readonly B[]
  protected readonly bodies: Record<B, Ecv3BodyState>
  protected readonly controller = new AbortController()
  protected readonly gpuPool: Ecv3TileGpuPool<B>
  private readonly scheduler: Ecv3TileScheduler<B>
  protected readonly albedoSlots: (Ecv3TileSlot<B> | null)[]
  protected readonly normalSlots: (Ecv3TileSlot<B> | null)[]
  private readonly albedoDecoder = new Av1OpaqueAlbedoDecoder()
  private useVideoAlbedo: boolean
  protected readonly height10Decoder = new Av1Height10Decoder(VIRTUAL_TILE_SIZE)
  protected readonly chunkCache = new Ecv3ChunkCache()
  private readonly heightNormalParams = { spanM: 0, relief: 0, radiusMeters: 0, cols: 0, rows: 0, ty: 0 }
  protected activeDemand = new Set<string>()
  protected pendingQueue: Ecv3TileJob<B>[] = []
  private pendingDecodes: QueuedDecode<B>[] = []
  private readyUploads: ReadyUpload<B>[] = []
  private readonly workScheduler: GpuWorkScheduler
  private readonly unregisterWork: () => void
  private activeDecodes = 0
  private activeNetworkJobs = 0
  protected _revision = 0
  protected pausedForFlight = false
  protected destroyed = false
  protected packsAttached = false
  private retryTimer: ReturnType<typeof setTimeout> | null = null
  private retryStep = 0
  private readonly tileListeners = new Set<() => void>()
  private readonly textureListeners = new Set<() => void>()

  readonly slotFadeBuffer: GPUBuffer
  readonly sampler: GPUSampler

  protected constructor(device: GPUDevice, cfg: Ecv3TileCacheConfig<B>) {
    // Software WebGPU adapters can reject or lose the device during VideoFrame copies.
    this.useVideoAlbedo = !device.adapterInfo?.isFallbackAdapter
    this.baseCols = cfg.baseCols
    this.baseRows = cfg.baseRows
    this.bodyIds = cfg.bodies
    this.albedoSlots = Array(cfg.slotCapacity).fill(null)
    this.normalSlots = Array(cfg.slotCapacity).fill(null)
    this.gpuPool = new Ecv3TileGpuPool(device, cfg, this.albedoSlots, this.normalSlots, state =>
      this.maxPaintLevel(state),
    )
    this.slotFadeBuffer = this.gpuPool.slotFadeBuffer
    this.sampler = createTileSampler(device, `${cfg.labelPrefix} ECV3 virtual tile sampler`)

    const bodies = {} as Record<B, Ecv3BodyState>
    for (const body of cfg.bodies) {
      bodies[body] = {
        packs: Array(cfg.packCount).fill(null),
        loadingPacks: new Set(),
        failedPacks: new Set(),
        index: new Map(),
        residentAlbedo: new Map(),
        residentNormal: new Map(),
        inFlight: new Set(),
        ...this.gpuPool.createPageTable(body),
        viewMaxLevel: cfg.levelCount - 1,
        indexed: false,
        indexRevision: 0,
        lastEye: null,
        lastMpp: Infinity,
      }
    }
    this.bodies = bodies
    this.workScheduler = getGpuWorkScheduler(device)
    this.unregisterWork = this.workScheduler.register({
      hasWork: () => !this.destroyed && !this.pausedForFlight && this.readyUploads.length > 0,
      runUnit: batch => this.drainNextReadyUpload(batch),
      onBatchComplete: () => this.finishUploadBatch(),
    })
    this.scheduler = new Ecv3TileScheduler(cfg, bodies, [this.albedoSlots, this.normalSlots], this.chunkCache, {
      hasPack: (body, packId) => this.hasPack(body, packId),
      packIdForTile: (level, tx, ty) => this.packIdForTile(level, tx, ty),
      ensurePackLoaded: (body, packId) => this.ensurePackLoaded(body, packId),
      ensureGpuPool: () => this.ensureGpuPool(),
      flushPageTables: () => this.flushPageTables(),
      replaceViewQueue: (demand, queue) => this.replaceViewQueue(demand, queue),
      clearViewQueue: () => {
        this.pendingQueue.length = 0
        this.activeDemand.clear()
        this.pruneStaleReadyUploads()
      },
      isInactive: () => this.destroyed || this.pausedForFlight,
      notifyTileReady: () => this.notifyTileReady(),
    })
  }

  protected abstract hasPack(body: B, packId: number): boolean
  protected acceptsTile?: (body: B, packId: number, key: number) => boolean
  protected abstract packIdForTile(level: number, tx: number, ty: number): number
  protected abstract packUrl(body: B, packId: number): string
  protected abstract demParams(body: B): { relief: number; radiusMeters: number }
  protected abstract maxPaintLevel(state: Ecv3BodyState): number

  get poolTexture(): GPUTexture {
    return this.gpuPool.poolTexture
  }
  set poolTexture(texture: GPUTexture) {
    this.gpuPool.poolTexture = texture
  }

  protected get poolAllocated() {
    return this.gpuPool.allocated
  }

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

  attachPacks() {
    if (this.packsAttached || this.destroyed) return
    this.packsAttached = true
  }

  /** Preallocate the physical GPU tile pool and page tables during loading to avoid first-zoom hitches. */
  preallocateGpuPool() {
    this.ensureGpuPool()
  }

  /** Pause queued and in-flight tile decodes/uploads while flying so camera flights stay stutter-free. */
  pauseForFlight() {
    this.pausedForFlight = true
    this.clearFailureRetry()
    this.pendingQueue.length = 0
    this.activeDemand.clear()
    this.clearReadyUploads()
    this.chunkCache.cancelQueued()
    this.scheduler.resetView()
  }

  private clearFailureRetry() {
    if (this.retryTimer !== null) {
      clearTimeout(this.retryTimer)
      this.retryTimer = null
    }
  }

  private scheduleFailureRetry() {
    if (
      this.destroyed ||
      this.pausedForFlight ||
      this.retryTimer !== null ||
      this.retryStep >= FAILURE_RETRY_DELAYS_MS.length
    ) {
      return
    }
    const delay = FAILURE_RETRY_DELAYS_MS[this.retryStep++]
    recordEcv3BackoffRetry()
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null
      if (this.destroyed || this.pausedForFlight) return
      this.scheduler.invalidateView()
      this.notifyTileReady()
    }, delay)
  }

  protected clearReadyUploads() {
    for (const item of this.pendingDecodes) {
      this.bodies[item.job.body].inFlight.delete(item.job.key)
    }
    this.pendingDecodes.length = 0
    for (const item of this.readyUploads) {
      closeTile(item.tile)
      this.bodies[item.job.body].inFlight.delete(item.job.key)
    }
    this.readyUploads.length = 0
  }

  private pruneDemandQueue<T extends { job: Ecv3TileJob<B> }>(queue: T[], onDrop: (item: T) => void) {
    let write = 0
    for (let i = 0; i < queue.length; i++) {
      const item = queue[i]
      if (this.activeDemand.has(`${item.job.body}:${item.job.key}`)) {
        queue[write++] = item
      } else {
        this.bodies[item.job.body].inFlight.delete(item.job.key)
        onDrop(item)
      }
    }
    queue.length = write
  }

  protected pruneStaleReadyUploads() {
    this.pruneDemandQueue(this.pendingDecodes, item =>
      recordEcv3TileResult({ outcome: 'aborted', ramHit: item.ramHit, netMs: item.netMs, decodeMs: 0 }),
    )
    this.pruneDemandQueue(this.readyUploads, item => closeTile(item.tile))
  }

  /** Advance per-slot smooth fade-in weights; returns true while any tile is still crossfading. */
  updateFades(now: number): boolean {
    if (!this.gpuPool.hasActiveFades || this.destroyed) return false
    const anyFading = this.gpuPool.updateFades(now)
    this._revision++
    return anyFading
  }

  private ensureGpuPool() {
    if (this.destroyed) return
    this.gpuPool.ensureAllocated(this.bodies, this.workScheduler.batchCapacity, () => {
      for (const listener of this.textureListeners) listener()
    })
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
    const startedMs = performance.now()
    try {
      const handle = toPackHandle(this.packUrl(body, packId))
      const loaded = await loadEcv3PackIndex(handle, packId, signal)
      if (!loaded || signal.aborted || this.destroyed) {
        state.loadingPacks.delete(packId)
        if (!signal.aborted && !this.destroyed) {
          state.failedPacks.add(packId)
          recordEcv3PackIndex(false, performance.now() - startedMs)
        }
        return
      }
      state.packs[packId] = loaded.pack
      if (loaded.chunk0) this.chunkCache.seedChunk(`${body}:${packId}`, 0, loaded.chunk0)
      state.loadingPacks.delete(packId)
      for (const [key, entry] of loaded.entries) {
        if (!this.acceptsTile || this.acceptsTile(body, packId, key)) state.index.set(key, entry)
      }
      if (!state.indexed && state.index.size > 0) state.indexed = true
      state.indexRevision++
      this.retryStep = 0
      recordEcv3PackIndex(true, performance.now() - startedMs)
      if (state.index.size > 0) this.notifyTileReady()
    } catch (error) {
      state.loadingPacks.delete(packId)
      if (!signal.aborted && !this.destroyed) {
        recordEcv3PackIndex(false, performance.now() - startedMs)
        if (error instanceof Error && error.message.includes('(404)')) {
          state.failedPacks.add(packId)
        } else {
          this.scheduleFailureRetry()
        }
      }
    }
  }

  releaseView(viewId: unknown) {
    this.scheduler.releaseView(viewId)
  }

  protected updateTileView(
    body: B,
    camera: Ecv3ViewCamera,
    radiusMetres: number,
    mpp: number,
    loupe?: Ecv3TileLoupe | null,
    viewId?: unknown,
  ) {
    this.pausedForFlight = false
    this.scheduler.updateView(body, camera, radiusMetres, mpp, loupe, viewId)
  }

  private replaceViewQueue(demand: Set<string>, queue: Ecv3TileJob<B>[]) {
    if (demand.size !== this.activeDemand.size || Array.from(demand).some(key => !this.activeDemand.has(key))) {
      this.retryStep = 0
    }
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
      (this.activeDecodes + this.pendingDecodes.length < MAX_CONCURRENT_ECV3_DECODES ||
        this.activeNetworkJobs < MAX_CONCURRENT_NETWORK_JOBS) &&
      this.readyUploads.length + this.pendingDecodes.length < MAX_READY_UPLOADS &&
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
      if (isRamHit && this.activeDecodes + this.pendingDecodes.length >= MAX_CONCURRENT_ECV3_DECODES) {
        i++
        continue
      }
      if (!isRamHit && this.activeNetworkJobs >= MAX_CONCURRENT_NETWORK_JOBS) {
        i++
        continue
      }
      this.pendingQueue.splice(i, 1)
      state.inFlight.add(job.key)
      if (!isRamHit) this.activeNetworkJobs++
      void this.fetchTileBytes(job, entry, pack, !isRamHit)
    }
  }

  private async fetchTileBytes(job: Ecv3TileJob<B>, entry: Ecv3TileEntry, pack: Ecv3Pack, holdsNetworkSlot: boolean) {
    const { signal } = this.controller
    const state = this.bodies[job.body]
    let queuedForDecode = false
    let networkSlotHeld = holdsNetworkSlot
    const releaseNetworkSlot = () => {
      if (!networkSlotHeld) return
      networkSlotHeld = false
      this.activeNetworkJobs--
      this.pumpQueue()
    }
    const startedMs = performance.now()
    const ramHit = !holdsNetworkSlot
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
      const netMs = performance.now() - startedMs
      releaseNetworkSlot()
      if (signal.aborted || !this.wantsTile(job)) {
        recordEcv3TileResult({ outcome: 'aborted', ramHit, netMs, decodeMs: 0 })
        return
      }
      this.pendingDecodes.push({ job, entry, tpl, obuBytes, ramHit, netMs })
      queuedForDecode = true
      this.pumpDecodes()
    } catch {
      const elapsedMs = performance.now() - startedMs
      const stillWanted = !signal.aborted && this.wantsTile(job)
      recordEcv3TileResult({ outcome: stillWanted ? 'err' : 'aborted', ramHit, netMs: elapsedMs, decodeMs: 0 })
      // Transient fetch errors degrade to coarser ancestors and auto-retry while stationary.
      if (stillWanted) this.scheduleFailureRetry()
    } finally {
      if (networkSlotHeld) this.activeNetworkJobs--
      if (!queuedForDecode) {
        state.inFlight.delete(job.key)
        this.pumpQueue()
      }
    }
  }

  private pumpDecodes() {
    if (this.destroyed || this.pausedForFlight) return
    if (this.pendingDecodes.length > 1) {
      this.pendingDecodes.sort((a, b) => a.job.priority - b.job.priority)
    }
    while (
      this.activeDecodes < MAX_CONCURRENT_ECV3_DECODES &&
      this.readyUploads.length < MAX_READY_UPLOADS &&
      this.pendingDecodes.length > 0 &&
      !this.destroyed
    ) {
      const item = this.pendingDecodes.shift()
      if (!item) break
      if (!this.wantsTile(item.job)) {
        this.bodies[item.job.body].inFlight.delete(item.job.key)
        recordEcv3TileResult({ outcome: 'aborted', ramHit: item.ramHit, netMs: item.netMs, decodeMs: 0 })
        continue
      }
      this.activeDecodes++
      void this.runDecode(item)
    }
  }

  private async runDecode({ job, entry, tpl, obuBytes, ramHit, netMs }: QueuedDecode<B>) {
    const { signal } = this.controller
    const state = this.bodies[job.body]
    let tile: DecodedTile | null = null
    let transferredToUpload = false
    const decodeStartMs = performance.now()
    try {
      const isStale = () => signal.aborted || !this.wantsTile(job)
      if (isStale()) {
        recordEcv3TileResult({ outcome: 'aborted', ramHit, netMs, decodeMs: 0 })
        return
      }
      const request = { signal, priority: job.priority, isStale }
      tile =
        job.kind === 0
          ? await this.decodeAlbedo(tpl, obuBytes, request)
          : await this.decodeHeight(tpl, obuBytes, request)
      const decodeMs = performance.now() - decodeStartMs
      if (!tile || isStale()) {
        recordEcv3TileResult({ outcome: isStale() ? 'aborted' : 'err', ramHit, netMs, decodeMs })
        return
      }
      this.readyUploads.push({ job, entry, tile })
      transferredToUpload = true
      this.retryStep = 0
      recordEcv3TileResult({ outcome: 'ok', ramHit, netMs, decodeMs })
      this.workScheduler.requestDrain()
    } catch {
      const decodeMs = performance.now() - decodeStartMs
      const stillWanted = !signal.aborted && this.wantsTile(job)
      recordEcv3TileResult({ outcome: stillWanted ? 'err' : 'aborted', ramHit, netMs, decodeMs })
      if (stillWanted) this.scheduleFailureRetry()
    } finally {
      if (tile && !transferredToUpload) closeTile(tile)
      this.activeDecodes--
      if (!transferredToUpload) state.inFlight.delete(job.key)
      this.pumpDecodes()
      this.pumpQueue()
    }
  }

  private wantsTile(job: Ecv3TileJob<B>) {
    return !this.destroyed && !this.pausedForFlight && this.activeDemand.has(`${job.body}:${job.key}`)
  }

  private async decodeAlbedo(
    tpl: Ecv3Template,
    bytes: Uint8Array,
    request: Ecv3DecodeRequest,
  ): Promise<DecodedAlbedo | null> {
    const albedo = await decodeEcv3Albedo(tpl, bytes, this.useVideoAlbedo ? this.albedoDecoder : null, request)
    if (!albedo) return null
    const grayscale = isEcv3GrayscaleAlbedo(tpl)
    return 'frame' in albedo
      ? { kind: 'albedo', image: albedo.frame, grayscale, fallback: () => decodeEcv3Bitmap(tpl, bytes) }
      : { kind: 'albedo', image: albedo.bitmap, grayscale }
  }

  private async decodeHeight(
    tpl: Ecv3Template,
    bytes: Uint8Array,
    { signal, priority, isStale }: Ecv3DecodeRequest,
  ): Promise<DecodedHeight | null> {
    const decoded = await this.height10Decoder.decode(bytes, signal, priority, isStale)
    if (isStale()) return null
    return { kind: 'height', image: decoded ?? (await decodeEcv3Bitmap(tpl, bytes)) }
  }

  private uploadDecodedTile(item: ReadyUpload<B>, now: number, batch: GpuWorkBatch): boolean {
    const { job, tile } = item
    const { kind, key, level, tx, ty } = job
    const state = this.bodies[job.body]
    let ownsTile = true
    let retrying = false
    try {
      if (!this.wantsTile(job)) return false
      this.ensureGpuPool()
      if (!this.wantsTile(job)) return false
      this.scheduler.touchParentSlot(job)
      const slotIndex = this.scheduler.selectSlot(kind)
      if (tile.kind === 'albedo') {
        ownsTile = false
        if (!this.uploadAlbedo(batch, slotIndex, tile)) {
          if (tile.fallback) {
            retrying = true
            void this.retryAlbedoBitmap(item, tile, tile.fallback)
          }
          return false
        }
      } else {
        this.uploadHeight(batch, slotIndex, item, tile)
      }
      this.scheduler.evictSlot(kind, slotIndex)
      const slots = kind === 0 ? this.albedoSlots : this.normalSlots
      const resident = kind === 0 ? state.residentAlbedo : state.residentNormal
      slots[slotIndex] = {
        body: job.body,
        kind,
        key,
        level,
        tx,
        ty,
        lastUsed: this.scheduler.frameCounter,
        readyAt: now,
      }
      resident.set(key, slotIndex)
      this.gpuPool.beginFade(kind, slotIndex)
      if (level <= state.pagePaintLevel) state.pageDirty[kind].add(job)
      state.indexRevision++
      return true
    } catch {
      // Transient upload error degrades gracefully to coarser levels or base textures.
      return false
    } finally {
      if (ownsTile) closeTile(tile)
      if (!retrying) state.inFlight.delete(key)
    }
  }

  private uploadAlbedo(batch: GpuWorkBatch, slotIndex: number, tile: DecodedAlbedo) {
    if (!this.useVideoAlbedo && tile.fallback) {
      tile.image.close()
      return false
    }
    if (this.gpuPool.uploadAlbedoSlot(batch, slotIndex, tile.image, tile.grayscale)) return true
    if (tile.fallback) {
      this.useVideoAlbedo = false
      this.albedoDecoder.destroy()
    }
    return false
  }

  private async retryAlbedoBitmap(
    { job, entry }: ReadyUpload<B>,
    { grayscale }: DecodedAlbedo,
    decode: () => Promise<ImageBitmap>,
  ) {
    this.activeDecodes++
    let transferred = false
    try {
      if (!this.wantsTile(job)) return
      const image = await decode()
      if (!this.wantsTile(job)) {
        image.close()
        return
      }
      this.readyUploads.push({ job, entry, tile: { kind: 'albedo', image, grayscale } })
      transferred = true
      this.workScheduler.requestDrain()
    } catch {
      // A rejected fallback leaves the coarser mapping in place.
    } finally {
      if (!transferred) this.bodies[job.body].inFlight.delete(job.key)
      this.activeDecodes--
      this.pumpDecodes()
      this.pumpQueue()
    }
  }

  private uploadHeight(batch: GpuWorkBatch, slotIndex: number, { job, entry }: ReadyUpload<B>, tile: DecodedHeight) {
    const { spanM } = unpackEcv3HeightBounds(entry.aux)
    const { relief, radiusMeters } = this.demParams(job.body)
    const params = this.heightNormalParams
    params.spanM = spanM
    params.relief = relief
    params.radiusMeters = radiusMeters
    params.cols = this.baseCols << job.level
    params.rows = this.baseRows << job.level
    params.ty = job.ty
    this.gpuPool.uploadNormalSlot(batch, slotIndex, tile.image, params)
  }

  /** Upload the highest-priority valid decoded tile via the shared per-device GPU work scheduler. */
  private drainNextReadyUpload(batch: GpuWorkBatch): boolean {
    if (this.destroyed || this.pausedForFlight) {
      this.clearReadyUploads()
      return false
    }
    if (this.readyUploads.length > 1) {
      this.readyUploads.sort((a, b) => a.job.priority - b.job.priority)
    }
    const now = performance.now()
    while (this.readyUploads.length > 0) {
      const item = this.readyUploads.shift()
      if (!item) return false
      if (this.uploadDecodedTile(item, now, batch)) return true
    }
    return false
  }

  private finishUploadBatch() {
    if (this.destroyed) return
    if (this.poolAllocated && this.flushPageTables()) {
      this.notifyTileReady()
    }
    this.pumpDecodes()
    this.pumpQueue()
    if (this.readyUploads.length > 0) this.workScheduler.requestDrain()
  }

  protected flushPageTables(): boolean {
    if (!this.poolAllocated || this.destroyed) return false
    const wrote = this.gpuPool.flushPageTables(this.bodies)
    if (wrote) this._revision++
    return wrote
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.clearFailureRetry()
    this.unregisterWork()
    this.scheduler.cancelTimers()
    this.clearReadyUploads()
    this.controller.abort()
    this.chunkCache.clear()
    this.height10Decoder.destroy()
    this.albedoDecoder.destroy()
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
    }
    this.gpuPool.destroy(this.bodies)
  }
}
