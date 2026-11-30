export type PackHandle =
  | { kind: 'blob'; blob: Blob }
  | { kind: 'url'; url: string; fullBlob?: Blob; fullBlobPending?: Promise<Blob> }

export type TileVec3 = readonly [number, number, number]

export const VIRTUAL_TILE_SIZE = 512
export const VIRTUAL_TILE_INNER = 508
export const VIRTUAL_TILE_GUTTER = 2
export const TILE_PAGE_EMPTY = 255

const PAGE_FINEST_SLOT_OFFSET = 0
const PAGE_FINEST_LEVEL_OFFSET = 1
const PAGE_FALLBACK_SLOT_OFFSET = 2
const PAGE_FALLBACK_LEVEL_OFFSET = 3

export function toPackHandle(resource: Blob | string): PackHandle {
  return typeof resource === 'string' ? { kind: 'url', url: resource } : { kind: 'blob', blob: resource }
}

async function sliceHandleBlob(blob: Blob, start: number, length: number, signal: AbortSignal): Promise<ArrayBuffer> {
  const buf = await blob.slice(start, start + length).arrayBuffer()
  signal.throwIfAborted()
  return buf
}

export async function readPackRange(
  handle: PackHandle,
  start: number,
  length: number,
  signal: AbortSignal,
): Promise<ArrayBuffer> {
  if (handle.kind === 'blob') return sliceHandleBlob(handle.blob, start, length, signal)
  if (handle.fullBlob) return sliceHandleBlob(handle.fullBlob, start, length, signal)
  if (handle.fullBlobPending) {
    const blob = await handle.fullBlobPending
    signal.throwIfAborted()
    return sliceHandleBlob(blob, start, length, signal)
  }
  const response = await fetch(handle.url, {
    signal,
    headers: { Range: `bytes=${start}-${start + length - 1}` },
  })
  if (!response.ok) throw new Error(`Tile range fetch failed (${response.status}).`)
  // If a server ignored Range and returned the full file (HTTP 200), cache it as a Blob
  // so subsequent range reads slice locally without re-downloading the entire pack.
  if (response.status === 200) {
    const pending = (handle.fullBlobPending ??= response.blob().then(
      blob => {
        handle.fullBlob = blob
        handle.fullBlobPending = undefined
        return blob
      },
      error => {
        handle.fullBlobPending = undefined
        throw error
      },
    ))
    const blob = await pending
    signal.throwIfAborted()
    return sliceHandleBlob(blob, start, length, signal)
  }
  const buf = await response.arrayBuffer()
  signal.throwIfAborted()
  return buf
}

export function createTileSampler(device: GPUDevice, label: string): GPUSampler {
  return device.createSampler({
    label,
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 16,
  })
}

type TilePagePosition = { level: number; tx: number; ty: number }
export type TilePageRect = { x: number; y: number; width: number; height: number }

function tilePageRect({ level, tx, ty }: TilePagePosition, levelCount: number): TilePageRect {
  const span = 1 << (levelCount - 1 - level)
  return { x: tx * span, y: ty * span, width: span, height: span }
}

function containsPageRect(outer: TilePageRect, inner: TilePageRect) {
  return (
    outer.x <= inner.x &&
    outer.y <= inner.y &&
    outer.x + outer.width >= inner.x + inner.width &&
    outer.y + outer.height >= inner.y + inner.height
  )
}

export function tilePageRowStride(width: number) {
  return Math.ceil((width * 4) / 256) * 256
}

export class TilePageDirty {
  private readonly rects: TilePageRect[] = []
  private full = false

  private readonly levelCount: number
  private readonly halfBytes: number

  constructor(levelCount: number, halfBytes: number) {
    this.levelCount = levelCount
    this.halfBytes = halfBytes
  }

  add(tile: TilePagePosition) {
    if (this.full) return
    const rect = tilePageRect(tile, this.levelCount)
    // Aligned quadtree footprints are either disjoint or nested.
    if (this.rects.some(existing => containsPageRect(existing, rect))) return
    for (let i = this.rects.length - 1; i >= 0; i--) {
      if (containsPageRect(rect, this.rects[i])) this.rects.splice(i, 1)
    }
    this.rects.push(rect)
    const stagedBytes = this.rects.reduce(
      (sum, r) => sum + tilePageRowStride(r.width) * (r.height - 1) + r.width * 4,
      0,
    )
    if (this.rects.length > 32 || stagedBytes >= this.halfBytes / 4) {
      this.full = true
      this.rects.length = 0
    }
  }

  regions(width: number, height: number): readonly TilePageRect[] {
    return this.full ? [{ x: 0, y: 0, width, height }] : this.rects
  }

  clear() {
    this.rects.length = 0
    this.full = false
  }
}

export function paintTilePageTable<S extends TilePagePosition>(
  data: Uint8Array,
  pageWidth: number,
  levelCount: number,
  slots: readonly (S | null)[],
  matches: (slot: S) => boolean = () => true,
  region: TilePageRect = { x: 0, y: 0, width: pageWidth, height: data.length / (pageWidth * 4) },
) {
  const rowBytes = pageWidth * 4
  for (let y = region.y; y < region.y + region.height; y++) {
    const row = y * rowBytes + region.x * 4
    data.fill(TILE_PAGE_EMPTY, row, row + region.width * 4)
  }
  // Paint coarser levels first so (r,g) holds finest resident tile and (b,a) holds coarser fallback.
  for (let level = 0; level < levelCount; level++) {
    for (let slotIndex = 0; slotIndex < slots.length; slotIndex++) {
      const slot = slots[slotIndex]
      if (!slot || slot.level !== level || !matches(slot)) continue
      const rect = clipTilePageRect(tilePageRect(slot, levelCount), region)
      if (rect) paintTileSpan(data, rowBytes, rect, slotIndex, level)
    }
  }
}

function clipTilePageRect(a: TilePageRect, b: TilePageRect): TilePageRect | null {
  const x = Math.max(a.x, b.x)
  const y = Math.max(a.y, b.y)
  const width = Math.min(a.x + a.width, b.x + b.width) - x
  const height = Math.min(a.y + a.height, b.y + b.height) - y
  return width > 0 && height > 0 ? { x, y, width, height } : null
}

function paintTileSpan(data: Uint8Array, rowBytes: number, rect: TilePageRect, slotIndex: number, level: number) {
  for (let dy = 0; dy < rect.height; dy++) {
    const rowOff = (rect.y + dy) * rowBytes + rect.x * 4
    for (let dx = 0; dx < rect.width; dx++) {
      const idx = rowOff + dx * 4
      if (data[idx + PAGE_FINEST_SLOT_OFFSET] < TILE_PAGE_EMPTY) {
        data[idx + PAGE_FALLBACK_SLOT_OFFSET] = data[idx + PAGE_FINEST_SLOT_OFFSET]
        data[idx + PAGE_FALLBACK_LEVEL_OFFSET] = data[idx + PAGE_FINEST_LEVEL_OFFSET]
      }
      data[idx + PAGE_FINEST_SLOT_OFFSET] = slotIndex
      data[idx + PAGE_FINEST_LEVEL_OFFSET] = level
    }
  }
}

export function findLruSlot(slots: readonly ({ lastUsed: number } | null)[]): number {
  let oldestSlot = 0
  let oldestFrame = Infinity
  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i]
    if (!slot) return i
    if (slot.lastUsed < oldestFrame) {
      oldestFrame = slot.lastUsed
      oldestSlot = i
    }
  }
  return oldestSlot
}

export function intersectUnitSphere(
  eye: TileVec3,
  right: TileVec3,
  up: TileVec3,
  back: TileVec3,
  sx: number,
  sy: number,
): { lon: number; lat: number; cosIncidence: number } | null {
  const rx = right[0] * sx + up[0] * sy - back[0]
  const ry = right[1] * sx + up[1] * sy - back[1]
  const rz = right[2] * sx + up[2] * sy - back[2]
  const invLen = 1 / Math.hypot(rx, ry, rz)
  const dx = rx * invLen,
    dy = ry * invLen,
    dz = rz * invLen

  const b = eye[0] * dx + eye[1] * dy + eye[2] * dz
  const c = eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2] - 1
  const disc = b * b - c
  if (disc < 0) return null
  const t = -b - Math.sqrt(disc)
  if (t <= 0) return null
  const px = eye[0] + dx * t
  const py = eye[1] + dy * t
  const pz = eye[2] + dz * t
  const lon = Math.atan2(px, pz)
  const lat = Math.asin(Math.max(-1, Math.min(1, py)))
  const cosIncidence = Math.max(0, -(px * dx + py * dy + pz * dz))
  return { lon, lat, cosIncidence }
}
