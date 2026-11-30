import { Bc7TileEncoder, warmBc7Pipeline } from './bc7-gpu.ts'
import {
  HeightToNormalEncoder,
  warmHeightPipelines,
  type DecodedHeight10,
  type HeightNormalParams,
} from './ecv3Decoders.ts'
import type { Ecv3BodyState, Ecv3TileCacheConfig, Ecv3TileSlot } from './ecv3TileTypes.ts'
import { generateTileMipmaps, tileMipView, warmTileMipPipeline } from './gpu.ts'
import type { GpuWorkBatch } from './gpuWorkScheduler.ts'
import {
  paintTilePageTable,
  TILE_PAGE_EMPTY,
  TilePageDirty,
  tilePageRowStride,
  VIRTUAL_TILE_SIZE,
  type TilePageRect,
} from './virtual-tiles.ts'

const ECV3_TILE_MIPS = 5 // 512 -> 256 -> 128 -> 64 -> 32
const TILE_FADE_MS = 180
const TILE_SIZE = [VIRTUAL_TILE_SIZE, VIRTUAL_TILE_SIZE] as const
const NORMAL_PIXEL = [128, 128, 255, 255]

/** Shared physical tile storage, page tables, and per-slot fade weights. */
export class Ecv3TileGpuPool<B extends string> {
  readonly pageW: number
  readonly pageH: number
  readonly slotFadeBuffer: GPUBuffer
  private readonly device: GPUDevice
  private readonly config: Ecv3TileCacheConfig<B>
  private readonly albedoSlots: readonly (Ecv3TileSlot<B> | null)[]
  private readonly normalSlots: readonly (Ecv3TileSlot<B> | null)[]
  private readonly maxPaintLevel: (state: Ecv3BodyState) => number
  private pageStaging = new Uint8Array(0)
  private readonly slotFadeValues: Float32Array<ArrayBuffer>
  private readonly useBc7: boolean
  private readonly separate: boolean
  private normalTexture: GPUTexture | null
  private tileStaging: GPUTexture | null = null
  private bc7: Bc7TileEncoder | null = null
  private heightEncoder: HeightToNormalEncoder | null = null
  poolTexture: GPUTexture
  allocated = false
  hasActiveFades = false

  constructor(
    device: GPUDevice,
    config: Ecv3TileCacheConfig<B>,
    albedoSlots: readonly (Ecv3TileSlot<B> | null)[],
    normalSlots: readonly (Ecv3TileSlot<B> | null)[],
    maxPaintLevel: (state: Ecv3BodyState) => number,
  ) {
    this.device = device
    this.config = config
    this.albedoSlots = albedoSlots
    this.normalSlots = normalSlots
    this.maxPaintLevel = maxPaintLevel
    this.useBc7 = device.features.has('texture-compression-bc')
    this.separate = config.storage === 'separate'
    if (this.useBc7) {
      warmBc7Pipeline(device)
      if (!this.separate) warmBc7Pipeline(device, true)
    }
    warmHeightPipelines(device)
    warmTileMipPipeline(device, false)
    if (this.separate) warmTileMipPipeline(device, true)
    this.pageW = config.baseCols << (config.levelCount - 1)
    this.pageH = config.baseRows << (config.levelCount - 1)
    this.slotFadeValues = new Float32Array(config.fadeStride * 2)
    this.slotFadeValues.fill(1)
    this.slotFadeBuffer = device.createBuffer({
      label: `${config.labelPrefix} ECV3 per-slot fade weights`,
      size: this.slotFadeValues.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.slotFadeBuffer, 0, this.slotFadeValues)
    this.poolTexture = this.separate
      ? this.createPlaceholder('albedo', 'rgba8unorm-srgb', [18, 30, 42, 255])
      : this.createPlaceholder('albedo + normal', 'rgba8unorm', [128, 128, 128, 255, ...NORMAL_PIXEL])
    this.normalTexture = this.separate ? this.createPlaceholder('normal', 'rgba8unorm', NORMAL_PIXEL) : null
  }

  get normalPoolTexture(): GPUTexture {
    return this.normalTexture ?? this.poolTexture
  }
  set normalPoolTexture(texture: GPUTexture) {
    this.normalTexture = texture
  }

  private createPlaceholder(kind: string, format: GPUTextureFormat, pixels: number[]) {
    const size = [1, 1, pixels.length / 4]
    const texture = this.device.createTexture({
      label: `${this.config.labelPrefix} ECV3 ${kind} pool placeholder`,
      size,
      format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
    this.device.queue.writeTexture({ texture }, new Uint8Array(pixels), { bytesPerRow: 4, rowsPerImage: 1 }, size)
    return texture
  }

  private createPoolTexture(kind: string, layers: number, srgb: boolean) {
    const format = this.useBc7 ? 'bc7-rgba-unorm' : 'rgba8unorm'
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
    return this.device.createTexture({
      label: `${this.config.labelPrefix} ECV3 ${kind} virtual tile cache${this.useBc7 ? ' (BC7)' : ''}`,
      size: [...TILE_SIZE, layers],
      mipLevelCount: ECV3_TILE_MIPS,
      format: srgb ? `${format}-srgb` : format,
      usage: !this.useBc7 && !srgb ? usage | GPUTextureUsage.STORAGE_BINDING : usage,
    })
  }

  ensureAllocated(bodies: Record<B, Ecv3BodyState>, batchCapacity: number, onTexturesChanged: () => void) {
    if (this.allocated) return
    const { slotCapacity, bodies: bodyIds } = this.config
    const oldTextures = [this.poolTexture]
    if (this.normalTexture) oldTextures.push(this.normalTexture)
    const created: { destroy(): void }[] = []
    const track = <T extends { destroy(): void }>(resource: T): T => {
      created.push(resource)
      return resource
    }
    try {
      const albedo = track(
        this.separate
          ? this.createPoolTexture('albedo', slotCapacity, true)
          : this.createPoolTexture('albedo + normal', slotCapacity * 2, false),
      )
      const normal = this.separate ? track(this.createPoolTexture('normal', slotCapacity, false)) : null
      const bc7 = this.useBc7 ? track(new Bc7TileEncoder(this.device, VIRTUAL_TILE_SIZE, ECV3_TILE_MIPS)) : null
      const height = track(new HeightToNormalEncoder(this.device, batchCapacity))
      // Albedo copies queued by the CPU need a distinct layer per tile. GPU-generated
      // normals can reuse layer 0 because each is consumed in command order.
      const staging = track(
        this.device.createTexture({
          label: `${this.config.labelPrefix} ECV3 batch tile staging`,
          size: [...TILE_SIZE, batchCapacity + Number(this.useBc7)],
          format: 'rgba8unorm',
          mipLevelCount: ECV3_TILE_MIPS,
          usage:
            GPUTextureUsage.COPY_SRC |
            GPUTextureUsage.COPY_DST |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.STORAGE_BINDING,
        }),
      )
      const size = [this.pageW, this.pageH * 2]
      const pages = bodyIds.map(body => {
        const texture = track(this.createPageTexture(`${body} ECV3 virtual tile page table`, size))
        this.device.queue.writeTexture({ texture }, bodies[body].pageData, { bytesPerRow: this.pageW * 4 }, size)
        return texture
      })
      for (const [i, body] of bodyIds.entries()) {
        oldTextures.push(bodies[body].pageTexture)
        bodies[body].pageTexture = pages[i]
      }
      this.poolTexture = albedo
      this.normalTexture = normal
      this.bc7 = bc7
      this.tileStaging = staging
      this.heightEncoder = height
      this.allocated = true
    } catch (error) {
      for (const resource of created) resource.destroy()
      throw error
    }
    try {
      onTexturesChanged()
    } finally {
      const retire = () => {
        for (const texture of oldTextures) texture.destroy()
      }
      void this.device.queue.onSubmittedWorkDone().then(retire, retire)
    }
  }

  uploadAlbedoSlot(batch: GpuWorkBatch, slotIndex: number, source: ImageBitmap | VideoFrame, grayscale: boolean) {
    const texture = this.tileStaging
    const layer = batch.unitIndex + Number(this.useBc7)
    try {
      if (!texture) return false
      this.device.queue.copyExternalImageToTexture(
        { source },
        { texture, origin: [0, 0, layer], colorSpace: 'srgb', premultipliedAlpha: false },
        TILE_SIZE,
      )
    } catch {
      // Some adapters reject a decoded VideoFrame as an external image.
      return false
    } finally {
      source.close()
    }
    const encoder = batch.getEncoder()
    generateTileMipmaps(this.device, encoder, texture, layer, this.separate)
    if (this.bc7) {
      this.bc7.encodeIntoArrayLayer(
        encoder,
        { texture, layer },
        { texture: this.poolTexture, layer: slotIndex },
        grayscale,
      )
    } else {
      for (let mip = 0; mip < ECV3_TILE_MIPS; mip++) {
        const size = VIRTUAL_TILE_SIZE >> mip
        encoder.copyTextureToTexture(
          { texture, mipLevel: mip, origin: [0, 0, layer] },
          { texture: this.poolTexture, mipLevel: mip, origin: [0, 0, slotIndex] },
          [size, size],
        )
      }
    }
    return true
  }

  uploadNormalSlot(
    batch: GpuWorkBatch,
    slotIndex: number,
    source: DecodedHeight10 | ImageBitmap,
    params: HeightNormalParams,
  ) {
    const height = this.heightEncoder
    const pool = this.normalPoolTexture
    const poolLayer = this.separate ? slotIndex : slotIndex + this.config.slotCapacity
    const texture = this.bc7 ? this.tileStaging : pool
    if (!height || !texture) throw new Error('ECV3 height staging is unavailable')
    const layer = this.bc7 ? 0 : poolLayer
    const encoder = batch.getEncoder()
    height.encode(encoder, source, params, batch.unitIndex, tileMipView(texture, layer))
    generateTileMipmaps(this.device, encoder, texture, layer, false)
    this.bc7?.encodeIntoArrayLayer(encoder, { texture, layer }, { texture: pool, layer: poolLayer })
  }

  destroy(bodies: Record<B, Ecv3BodyState>) {
    this.heightEncoder?.destroy()
    this.heightEncoder = null
    this.bc7?.destroy()
    this.bc7 = null
    this.tileStaging?.destroy()
    this.tileStaging = null
    this.poolTexture.destroy()
    this.normalTexture?.destroy()
    for (const body of this.config.bodies) bodies[body].pageTexture.destroy()
    this.slotFadeBuffer.destroy()
  }

  private createPageTexture(label: string, size: number[]) {
    return this.device.createTexture({
      label,
      size,
      format: 'rgba8uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
  }

  createPageTable(body: B) {
    const halfBytes = this.pageW * this.pageH * 4
    const pageData = new Uint8Array(halfBytes * 2)
    pageData.fill(TILE_PAGE_EMPTY)
    const pageTexture = this.createPageTexture(`${body} ECV3 tile page placeholder`, [1, 2])
    this.device.queue.writeTexture(
      { texture: pageTexture },
      new Uint8Array([255, 0, 255, 0, 255, 0, 255, 0]),
      { bytesPerRow: 4 },
      [1, 2],
    )
    return {
      pageTexture,
      pageData,
      pageAlbedoView: pageData.subarray(0, halfBytes),
      pageNormalView: pageData.subarray(halfBytes, halfBytes * 2),
      pageDirty: [
        new TilePageDirty(this.config.levelCount, halfBytes),
        new TilePageDirty(this.config.levelCount, halfBytes),
      ] as const,
      pagePaintLevel: this.config.levelCount - 1,
    }
  }

  beginFade(kind: 0 | 1, slotIndex: number) {
    this.slotFadeValues[kind * this.config.fadeStride + slotIndex] = 0
    this.hasActiveFades = true
  }

  /** Advance per-slot smooth fade-in weights; returns true while any tile is still crossfading. */
  updateFades(now: number): boolean {
    const { slotCapacity, fadeStride } = this.config
    let anyFading = false
    for (let i = 0; i < slotCapacity; i++) {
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
        this.slotFadeValues[fadeStride + i] = r * r * (3 - 2 * r)
        if (r < 1) anyFading = true
      } else {
        this.slotFadeValues[fadeStride + i] = 1
      }
    }
    this.device.queue.writeBuffer(this.slotFadeBuffer, 0, this.slotFadeValues)
    this.hasActiveFades = anyFading
    return anyFading
  }

  flushPageTables(bodies: Record<B, Ecv3BodyState>): boolean {
    let wrote = false
    for (const body of this.config.bodies) {
      const state = bodies[body]
      const cap = this.maxPaintLevel(state)
      wrote = this.flushPageHalf(body, state, 0, cap) || wrote
      wrote = this.flushPageHalf(body, state, 1, cap) || wrote
      state.pagePaintLevel = cap
    }
    return wrote
  }

  private flushPageHalf(body: B, state: Ecv3BodyState, kind: 0 | 1, cap: number) {
    const dirty = state.pageDirty[kind]
    const slots = kind === 0 ? this.albedoSlots : this.normalSlots
    const data = kind === 0 ? state.pageAlbedoView : state.pageNormalView
    if (cap !== state.pagePaintLevel) {
      const min = Math.min(cap, state.pagePaintLevel)
      const max = Math.max(cap, state.pagePaintLevel)
      for (const slot of slots) {
        if (slot?.body === body && slot.level > min && slot.level <= max) dirty.add(slot)
      }
    }
    const matches = (slot: Ecv3TileSlot<B>) => slot.body === body && slot.level <= cap
    let wrote = false
    for (const rect of dirty.regions(this.pageW, this.pageH)) {
      paintTilePageTable(data, this.pageW, this.config.levelCount, slots, matches, rect)
      this.uploadPageRect(state.pageTexture, data, rect, kind * this.pageH)
      wrote = true
    }
    dirty.clear()
    return wrote
  }

  private uploadPageRect(texture: GPUTexture, data: Uint8Array<ArrayBuffer>, rect: TilePageRect, yOffset: number) {
    const { x, y, width, height } = rect
    const rowBytes = width * 4
    const bytesPerRow = tilePageRowStride(width)
    const pageRowBytes = this.pageW * 4
    const start = y * pageRowBytes + x * 4
    const extent = [width, height]
    const dest = { texture, origin: [x, y + yOffset, 0] }
    if (height === 1 || (width === this.pageW && bytesPerRow === rowBytes)) {
      const bytes = data.subarray(start, start + rowBytes * height)
      this.device.queue.writeTexture(dest, bytes, { bytesPerRow }, extent)
      return
    }
    const size = (height - 1) * bytesPerRow + rowBytes
    if (this.pageStaging.length < size) this.pageStaging = new Uint8Array(size)
    for (let row = 0; row < height; row++) {
      const source = start + row * pageRowBytes
      this.pageStaging.set(data.subarray(source, source + rowBytes), row * bytesPerRow)
    }
    this.device.queue.writeTexture(dest, this.pageStaging.subarray(0, size), { bytesPerRow }, extent)
  }
}
