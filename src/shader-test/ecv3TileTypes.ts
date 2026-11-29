import type { Ecv3Pack, Ecv3TileEntry } from './ecv3.ts'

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
  storage: 'separate' | 'combined'
}
