import type { Bc7TileEncoder } from './bc7-gpu.ts'
import type { Ecv3BodyState, Ecv3TileCacheConfig, Ecv3TileSlot } from './ecv3TileTypes.ts'
import { generateMipmaps } from './gpu.ts'
import { paintTilePageTable, TILE_PAGE_EMPTY, VIRTUAL_TILE_SIZE } from './virtual-tiles.ts'

export const ECV3_TILE_MIPS = 5 // 512 -> 256 -> 128 -> 64 -> 32
const TILE_FADE_MS = 180

/** Upload an ImageBitmap or GPUTexture tile into an array layer with mipmaps and optional BC7 transcode. */
export function uploadEcv3TileLayer(
  device: GPUDevice,
  bc7Encoder: Bc7TileEncoder | null,
  poolTexture: GPUTexture,
  layerIndex: number,
  source: ImageBitmap | GPUTexture,
  { mipLabel, bc7Label, encoder: existingEncoder }: { mipLabel: string; bc7Label: string; encoder?: GPUCommandEncoder },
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

/** Shared GPU page tables and per-slot fade buffer for the Earth and planetary tile pools. */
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
  }

  createPageTable(body: B) {
    const halfBytes = this.pageW * this.pageH * 4
    const pageData = new Uint8Array(halfBytes * 2)
    pageData.fill(TILE_PAGE_EMPTY)
    const pageTexture = this.device.createTexture({
      label: `${body} ECV3 tile page placeholder`,
      size: [1, 2],
      format: 'rgba8uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    })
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

  allocatePageTextures(bodies: Record<B, Ecv3BodyState>): GPUTexture[] {
    const oldTextures: GPUTexture[] = []
    for (const body of this.config.bodies) {
      const state = bodies[body]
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

  retireOldTextures(oldTextures: GPUTexture[]) {
    void this.device.queue
      .onSubmittedWorkDone()
      .then(() => {
        for (const tex of oldTextures) tex.destroy()
      })
      .catch(() => undefined)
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
