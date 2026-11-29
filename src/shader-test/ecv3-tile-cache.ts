import { warmBc7Pipeline } from './bc7-gpu.ts'
import {
  Av1Height10Decoder,
  Ecv3ChunkCache,
  HeightToNormalEncoder,
  loadEcv3PackIndex,
  reassembleEcv3AvifBlob,
  unpackEcv3HeightBounds,
  warmHeightPipelines,
  type DecodedHeight10,
  type Ecv3Pack,
  type Ecv3TileEntry,
} from './ecv3.ts'
import { Ecv3TileGpuPool } from './ecv3TileGpuPool.ts'
import { Ecv3TileScheduler, type Ecv3TileLoupe, type Ecv3ViewCamera } from './ecv3TileScheduler.ts'
import type { Ecv3BodyState, Ecv3TileCacheConfig, Ecv3TileJob, Ecv3TileSlot } from './ecv3TileTypes.ts'
import { createTileSampler, toPackHandle, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

export { ECV3_TILE_MIPS, uploadEcv3TileLayer } from './ecv3TileGpuPool.ts'
export type { Ecv3TileLoupe } from './ecv3TileScheduler.ts'
export type { Ecv3BodyState, Ecv3TileCacheConfig, Ecv3TileJob, Ecv3TileSlot } from './ecv3TileTypes.ts'

export const ECV3_CDN_BASE = 'https://earth-connect-assets.pages.dev'
const MAX_CONCURRENT_ECV3_DECODES = 24
const MAX_CONCURRENT_NETWORK_JOBS = 14
const MAX_UPLOADS_PER_FRAME = 6
const MAX_READY_UPLOADS = 16

type ReadyUpload<B extends string> = {
  job: Ecv3TileJob<B>
  entry: Ecv3TileEntry
  bitmap?: ImageBitmap
  decoded10?: DecodedHeight10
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
  protected readonly slotCapacity: number
  protected readonly bodyIds: readonly B[]
  protected readonly bodies: Record<B, Ecv3BodyState>
  protected readonly controller = new AbortController()
  private readonly gpuPool: Ecv3TileGpuPool<B>
  private readonly scheduler: Ecv3TileScheduler<B>
  protected readonly albedoSlots: (Ecv3TileSlot<B> | null)[]
  protected readonly normalSlots: (Ecv3TileSlot<B> | null)[]
  protected heightEncoder: HeightToNormalEncoder | null = null
  protected readonly height10Decoder = new Av1Height10Decoder(VIRTUAL_TILE_SIZE, 4)
  protected readonly chunkCache = new Ecv3ChunkCache()
  private readonly heightNormalParams = { spanM: 0, relief: 0, radiusMeters: 0, cols: 0, rows: 0, ty: 0 }
  protected activeDemand = new Set<string>()
  protected pendingQueue: Ecv3TileJob<B>[] = []
  private readyUploads: ReadyUpload<B>[] = []
  private flushFrame = 0
  private activeDecodes = 0
  private activeNetworkJobs = 0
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
    this.slotCapacity = cfg.slotCapacity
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
        lastEye: null,
        lastMpp: Infinity,
      }
    }
    this.bodies = bodies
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
    this.scheduler.resetView()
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
    if (!this.gpuPool.hasActiveFades || this.destroyed) return false
    const anyFading = this.gpuPool.updateFades(now)
    this._revision++
    return anyFading
  }

  protected allocatePageTextures(): GPUTexture[] {
    return this.gpuPool.allocatePageTextures(this.bodies)
  }

  protected retireOldTextures(oldTextures: GPUTexture[]) {
    this.gpuPool.retireOldTextures(oldTextures)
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
    this.scheduler.updateView(body, camera, radiusMetres, mpp, loupe)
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

  private uploadDecodedTile(item: ReadyUpload<B>, now: number) {
    const { job, entry, bitmap, decoded10 } = item
    const state = this.bodies[job.body]
    try {
      if (!this.activeDemand.has(`${job.body}:${job.key}`)) return
      this.ensureGpuPool()
      if (job.kind === 0) {
        if (!bitmap) return
        this.scheduler.touchParentSlot(job)
        const slotIndex = this.scheduler.allocateSlot(0)
        this.uploadAlbedoSlot(slotIndex, bitmap)
        this.albedoSlots[slotIndex] = {
          body: job.body,
          kind: 0,
          key: job.key,
          level: job.level,
          tx: job.tx,
          ty: job.ty,
          lastUsed: this.scheduler.frameCounter,
          readyAt: now,
        }
        state.residentAlbedo.set(job.key, slotIndex)
        this.gpuPool.beginFade(0, slotIndex)
        state.albedoPageDirty = true
      } else {
        if (!this.heightEncoder || (!decoded10 && !bitmap)) return
        this.scheduler.touchParentSlot(job)
        const { spanM } = unpackEcv3HeightBounds(entry.aux)
        const { relief, radiusMeters } = this.demParams(job.body)
        const params = this.heightNormalParams
        params.spanM = spanM
        params.relief = relief
        params.radiusMeters = radiusMeters
        params.cols = this.baseCols << job.level
        params.rows = this.baseRows << job.level
        params.ty = job.ty
        const slotIndex = this.scheduler.allocateSlot(1)
        const encoder = this.device.createCommandEncoder({ label: 'ECV3 height->normal upload' })
        if (decoded10) {
          this.heightEncoder.encodeFromHeight10(encoder, decoded10, params)
        } else if (bitmap) {
          this.heightEncoder.encodeFromBitmap(encoder, bitmap, params)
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
          lastUsed: this.scheduler.frameCounter,
          readyAt: now,
        }
        state.residentNormal.set(job.key, slotIndex)
        this.gpuPool.beginFade(1, slotIndex)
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
          const item = this.readyUploads.shift()
          if (!item) break
          this.uploadDecodedTile(item, now)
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
    const wrote = this.gpuPool.flushPageTables(this.bodies)
    if (wrote) this._revision++
    return wrote
  }

  protected destroyBase() {
    if (this.flushFrame) {
      cancelAnimationFrame(this.flushFrame)
      this.flushFrame = 0
    }
    this.scheduler.cancelTimers()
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
