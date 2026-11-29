import { Bc7TileEncoder, warmBc7Pipeline } from './bc7-gpu.ts'
import {
  HeightToNormalEncoder,
  warmHeightPipelines,
  type DecodedHeight10,
  type HeightNormalParams,
} from './ecv3Decoders.ts'
import type { Ecv3BodyState, Ecv3TileCacheConfig, Ecv3TileSlot } from './ecv3TileTypes.ts'
import { generateMipmaps } from './gpu.ts'
import { paintTilePageTable, TILE_PAGE_EMPTY, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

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
  private readonly slotFadeValues: Float32Array<ArrayBuffer>
  private readonly useBc7: boolean
  private readonly separate: boolean
  private normalTexture: GPUTexture | null
  private bc7SrgbEncoder: Bc7TileEncoder | null = null
  private bc7LinearEncoder: Bc7TileEncoder | null = null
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
    if (this.useBc7) warmBc7Pipeline(device)
    warmHeightPipelines(device)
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
      usage: this.useBc7 ? usage : usage | GPUTextureUsage.RENDER_ATTACHMENT,
    })
  }

  ensureAllocated(bodies: Record<B, Ecv3BodyState>, onTexturesChanged: () => void) {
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
      const linear = this.useBc7
        ? track(new Bc7TileEncoder(this.device, VIRTUAL_TILE_SIZE, ECV3_TILE_MIPS, 'rgba8unorm'))
        : null
      const srgb =
        this.useBc7 && this.separate
          ? track(new Bc7TileEncoder(this.device, VIRTUAL_TILE_SIZE, ECV3_TILE_MIPS, 'rgba8unorm-srgb'))
          : null
      const height = track(new HeightToNormalEncoder(this.device, VIRTUAL_TILE_SIZE))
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
      this.bc7LinearEncoder = linear
      this.bc7SrgbEncoder = srgb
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

  uploadAlbedoSlot(slotIndex: number, bitmap: ImageBitmap) {
    const bc7 = this.bc7SrgbEncoder ?? this.bc7LinearEncoder
    const texture = bc7?.scratch ?? this.poolTexture
    const layer = bc7 ? 0 : slotIndex
    const label = `${this.config.labelPrefix} ECV3 albedo`
    this.device.queue.copyExternalImageToTexture({ source: bitmap }, { texture, origin: [0, 0, layer] }, TILE_SIZE)
    const encoder = this.device.createCommandEncoder({ label: bc7 ? `${label} BC7 upload` : `${label} mipmaps` })
    generateMipmaps(this.device, texture, { layers: [layer], mipLevelCount: ECV3_TILE_MIPS, encoder })
    bc7?.encodeIntoArrayLayer(encoder, this.poolTexture, slotIndex)
    this.device.queue.submit([encoder.finish()])
  }

  uploadNormalSlot(slotIndex: number, source: DecodedHeight10 | ImageBitmap, params: HeightNormalParams) {
    const height = this.heightEncoder
    if (!height) return
    const encoder = this.device.createCommandEncoder({ label: 'ECV3 height->normal upload' })
    if ('yPlane' in source) height.encodeFromHeight10(encoder, source, params)
    else height.encodeFromBitmap(encoder, source, params)

    const layerIndex = this.separate ? slotIndex : slotIndex + this.config.slotCapacity
    const pool = this.normalPoolTexture
    const bc7 = this.bc7LinearEncoder
    const texture = bc7?.scratch ?? pool
    const layer = bc7 ? 0 : layerIndex
    encoder.copyTextureToTexture({ texture: height.outputTexture }, { texture, origin: [0, 0, layer] }, TILE_SIZE)
    generateMipmaps(this.device, texture, { layers: [layer], mipLevelCount: ECV3_TILE_MIPS, encoder })
    bc7?.encodeIntoArrayLayer(encoder, pool, layerIndex)
    this.device.queue.submit([encoder.finish()])
  }

  destroy(bodies: Record<B, Ecv3BodyState>) {
    this.heightEncoder?.destroy()
    this.heightEncoder = null
    this.bc7SrgbEncoder?.destroy()
    this.bc7SrgbEncoder = null
    this.bc7LinearEncoder?.destroy()
    this.bc7LinearEncoder = null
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
      albedoPageDirty: false,
      normalPageDirty: false,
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
    const rowBytes = this.pageW * 4
    let wrote = false
    for (const body of this.config.bodies) {
      const state = bodies[body]
      if (!state.albedoPageDirty && !state.normalPageDirty) continue
      const cap = this.maxPaintLevel(state)
      const matches = (slot: Ecv3TileSlot<B>) => slot.body === body && slot.level <= cap
      if (state.albedoPageDirty && state.normalPageDirty) {
        state.albedoPageDirty = false
        state.normalPageDirty = false
        paintTilePageTable(state.pageAlbedoView, this.pageW, this.config.levelCount, this.albedoSlots, matches)
        paintTilePageTable(state.pageNormalView, this.pageW, this.config.levelCount, this.normalSlots, matches)
        this.device.queue.writeTexture({ texture: state.pageTexture }, state.pageData, { bytesPerRow: rowBytes }, [
          this.pageW,
          this.pageH * 2,
        ])
        wrote = true
      } else if (state.albedoPageDirty) {
        state.albedoPageDirty = false
        paintTilePageTable(state.pageAlbedoView, this.pageW, this.config.levelCount, this.albedoSlots, matches)
        this.device.queue.writeTexture(
          { texture: state.pageTexture, origin: [0, 0, 0] },
          state.pageAlbedoView,
          { bytesPerRow: rowBytes },
          [this.pageW, this.pageH],
        )
        wrote = true
      } else if (state.normalPageDirty) {
        state.normalPageDirty = false
        paintTilePageTable(state.pageNormalView, this.pageW, this.config.levelCount, this.normalSlots, matches)
        this.device.queue.writeTexture(
          { texture: state.pageTexture, origin: [0, this.pageH, 0] },
          state.pageNormalView,
          { bytesPerRow: rowBytes },
          [this.pageW, this.pageH],
        )
        wrote = true
      }
    }
    return wrote
  }
}
