import { BinaryReader } from './binaryReader.ts'
import type { Av1OpaqueAlbedoDecoder, Ecv3DecodeRequest } from './ecv3Decoders.ts'
import { recordEcv3ChunkWait } from './ecv3NetProfiler.ts'
import {
  Ecv3EdgeWarmer,
  ecv3ChunkRangeUrl,
  ecv3WarmChunksUrl,
  readEcv3PackRange,
  type Ecv3RangeFetchOptions,
} from './ecv3RangeFetch.ts'
import type { PackHandle } from './virtual-tiles.ts'

export { Av1Height10Decoder, HeightToNormalEncoder, warmHeightPipelines, type DecodedHeight10 } from './ecv3Decoders.ts'
export { Ecv3EdgeWarmer, ecv3ChunkRangeUrl, ecv3WarmChunksUrl, readEcv3PackRange, type Ecv3RangeFetchOptions }

export const ECV3_MAGIC = 0x33564345 // 'ECV3' little-endian
export const ECV3_VERSION = 3

const ECV3_TPL_GRAY8 = 0
const ECV3_TPL_RGB8 = 1
export const ECV3_TPL_HEIGHT10 = 3

export type Ecv3Template = {
  id: number
  bytes: Uint8Array<ArrayBuffer>
  ilocOff: number
  mdatOff: number
}

export type Ecv3TileEntry = {
  packId: number
  offset: number
  length: number
  tplId: number
  grainAmp: number
  quality: number
  flags: number
  aux: number
}

export type Ecv3Pack = {
  handle: PackHandle
  bodyId: number
  packId: number
  tileSize: number
  gutter: number
  baseCols: number
  baseRows: number
  levelCount: number
  templates: Map<number, Ecv3Template>
}

export function ecv3TileKey(kind: 0 | 1, level: number, tx: number, ty: number): number {
  return (((kind & 0xff) << 24) | ((level & 0xf) << 20) | ((ty & 0x3ff) << 10) | (tx & 0x3ff)) >>> 0
}

export function decodeEcv3Key(key: number): { kind: 0 | 1; level: number; tx: number; ty: number } {
  return {
    kind: ((key >>> 24) & 0xff) === 1 ? 1 : 0,
    level: (key >>> 20) & 0xf,
    ty: (key >>> 10) & 0x3ff,
    tx: key & 0x3ff,
  }
}

export function decodeFloat16(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1
  const exp = (bits >>> 10) & 0x1f
  const frac = bits & 0x03ff
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024)
  if (exp === 31) return frac === 0 ? sign * Infinity : Number.NaN
  return sign * 2 ** (exp - 15) * (1 + frac / 1024)
}

export function unpackEcv3HeightBounds(aux: number): { loM: number; spanM: number } {
  const loM = decodeFloat16(aux & 0xffff)
  const spanM = Math.max(1, decodeFloat16((aux >>> 16) & 0xffff))
  return { loM, spanM }
}

/**
 * Reassemble a full, browser-decodable AVIF file from an ECV3 shared ISOBMFF header
 * template and a raw stripped AV1 OBU payload.
 */
export function reassembleEcv3AvifBlob(tpl: Ecv3Template, obuBytes: Uint8Array): Blob {
  const hdrLen = tpl.bytes.byteLength
  if (hdrLen === 0) {
    if (obuBytes.buffer instanceof ArrayBuffer) {
      return new Blob([obuBytes as Uint8Array<ArrayBuffer>], { type: 'image/avif' })
    }
    const copy = new Uint8Array(obuBytes.byteLength)
    copy.set(obuBytes)
    return new Blob([copy], { type: 'image/avif' })
  }
  const obuLen = obuBytes.byteLength
  const out = new Uint8Array(hdrLen + obuLen)
  out.set(tpl.bytes, 0)
  const view = new DataView(out.buffer)
  view.setUint32(tpl.ilocOff, obuLen, false)
  view.setUint32(tpl.mdatOff, obuLen + 8, false)
  out.set(obuBytes, hdrLen)
  return new Blob([out], { type: 'image/avif' })
}

export function isEcv3GrayscaleAlbedo(tpl: Ecv3Template): boolean {
  return tpl.id === ECV3_TPL_GRAY8
}

function findAvifBox(bytes: DataView, type: number, start: number, end: number): number {
  for (let pos = start; pos + 8 <= end; ) {
    const size = bytes.getUint32(pos)
    if (size < 8 || pos + size > end) break
    if (bytes.getUint32(pos + 4) === type) return pos
    pos += size
  }
  return -1
}

export function isEcv3OpaqueAv1(tpl: Ecv3Template): boolean {
  if (tpl.mdatOff < 0 || tpl.mdatOff > tpl.bytes.length) return false
  if (tpl.id !== ECV3_TPL_GRAY8 && tpl.id !== ECV3_TPL_RGB8) return false
  const bytes = new DataView(tpl.bytes.buffer, tpl.bytes.byteOffset, tpl.bytes.byteLength)
  const meta = findAvifBox(bytes, 0x6d657461, 0, tpl.mdatOff) // meta
  if (meta < 0) return false
  const iprp = findAvifBox(bytes, 0x69707270, meta + 12, meta + bytes.getUint32(meta)) // iprp
  if (iprp < 0) return false
  const ipco = findAvifBox(bytes, 0x6970636f, iprp + 8, iprp + bytes.getUint32(iprp)) // ipco
  if (ipco < 0) return false
  const end = ipco + bytes.getUint32(ipco)
  const colr = findAvifBox(bytes, 0x636f6c72, ipco + 8, end) // colr
  if (colr < 0 || bytes.getUint32(colr) !== 19) return false
  // The packers' Pillow AVIF encoder tags sRGB (BT.709 primaries), BT.601 matrix and full range.
  // Preserve the AVIF color interpretation, including falling back for custom profiles.
  return (
    bytes.getUint32(colr + 8) === 0x6e636c78 &&
    bytes.getUint16(colr + 12) === 1 &&
    bytes.getUint16(colr + 14) === 13 &&
    bytes.getUint16(colr + 16) === 6 &&
    bytes.getUint8(colr + 18) === 0x80 &&
    findAvifBox(bytes, 0x61757843, ipco + 8, end) < 0
  ) // auxC
}

export function decodeEcv3Bitmap(tpl: Ecv3Template, bytes: Uint8Array): Promise<ImageBitmap> {
  return createImageBitmap(reassembleEcv3AvifBlob(tpl, bytes), {
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
  })
}

export async function decodeEcv3Albedo(
  tpl: Ecv3Template,
  bytes: Uint8Array,
  decoder: Av1OpaqueAlbedoDecoder | null,
  request: Ecv3DecodeRequest,
): Promise<{ frame: VideoFrame } | { bitmap: ImageBitmap } | null> {
  if (decoder && isEcv3OpaqueAv1(tpl)) {
    const frame = await decoder.decode(bytes, request)
    if (frame) {
      if (!request.signal.aborted && !request.isStale()) return { frame }
      frame.close()
    }
  }
  if (request.signal.aborted || request.isStale()) return null
  const bitmap = await decodeEcv3Bitmap(tpl, bytes)
  if (!request.signal.aborted && !request.isStale()) return { bitmap }
  bitmap.close()
  return null
}

const INITIAL_HEADER_PROBE_BYTES = 65536

function readEcv3Templates(reader: BinaryReader, count: number) {
  const templates = new Map<number, Ecv3Template>()
  for (let i = 0; i < count; i++) {
    if (!reader.has(8)) return null
    const id = reader.u16()
    const length = reader.u16()
    const ilocOff = reader.u16()
    const mdatOff = reader.u16()
    if (!reader.has(length)) return null
    const bytes = reader.copyBytes(length)
    reader.align(4)
    templates.set(id, { id, bytes, ilocOff, mdatOff })
  }
  return templates
}

function combineEcv3Index(probe: BinaryReader, tail: ArrayBuffer, indexBytes: number) {
  const combined = new Uint8Array(indexBytes)
  const firstPart = Math.max(0, probe.remaining)
  if (firstPart > 0) combined.set(probe.subarray(firstPart))
  combined.set(new Uint8Array(tail), firstPart)
  return new BinaryReader(combined)
}

function readEcv3IndexEntries(reader: BinaryReader, packId: number, tileCount: number) {
  const entries = new Map<number, Ecv3TileEntry>()
  for (let i = 0; i < tileCount; i++) {
    const key = reader.u32()
    const offset = reader.u32()
    const length = reader.u32()
    const meta = reader.u32()
    const aux = reader.u32()
    if (length === 0) continue
    entries.set(key, {
      packId,
      offset,
      length,
      tplId: (meta >>> 24) & 0xff,
      grainAmp: ((meta >>> 16) & 0xff) / 10,
      quality: (meta >>> 8) & 0xff,
      flags: meta & 0xff,
      aux,
    })
  }
  return entries
}

/**
 * Load an ECV3 pack header, shared AVIF templates, and 20-byte tile index table
 * in 1 HTTP request (2 if the index exceeds 64 KiB).
 */
export async function loadEcv3PackIndex(
  handle: PackHandle,
  expectedPackId: number,
  signal: AbortSignal,
): Promise<{ pack: Ecv3Pack; entries: Map<number, Ecv3TileEntry>; chunk0?: Uint8Array<ArrayBuffer> } | null> {
  const probeBuf = await readEcv3PackRange(handle, 0, INITIAL_HEADER_PROBE_BYTES, signal)
  if (signal.aborted || probeBuf.byteLength < 32) return null
  const probe = new BinaryReader(probeBuf)
  if (probe.u32() !== ECV3_MAGIC || probe.u32() !== ECV3_VERSION) return null

  const bodyId = probe.u16()
  const packId = probe.u16()
  const tileSize = probe.u16()
  const gutter = probe.u16()
  const baseCols = probe.u16()
  const baseRows = probe.u16()
  const levelCount = probe.u16()
  const tplCount = probe.u16()
  const tileCount = probe.u32()
  if (packId !== expectedPackId || tileCount === 0 || tileCount > 65536 || tplCount > 16) return null

  probe.skip(4)
  const templates = readEcv3Templates(probe, tplCount)
  if (!templates) return null
  const indexBytes = tileCount * 20
  let table = probe
  if (!probe.has(indexBytes)) {
    const tailLength = indexBytes - probe.remaining
    const tail = await readEcv3PackRange(handle, probeBuf.byteLength, tailLength, signal)
    if (signal.aborted || tail.byteLength < tailLength) return null
    table = combineEcv3Index(probe, tail, indexBytes)
  }

  return {
    pack: { handle, bodyId, packId, tileSize, gutter, baseCols, baseRows, levelCount, templates },
    entries: readEcv3IndexEntries(table, packId, tileCount),
    chunk0: probeBuf.byteLength <= ECV3_CHUNK_BYTES ? (probe.bytes as Uint8Array<ArrayBuffer>) : undefined,
  }
}

export const ECV3_CHUNK_SHIFT = 16 // 64 KiB aligned HTTP Range chunks (matches header probe, cuts row-major over-fetch ~2.5-3x)
export const ECV3_CHUNK_BYTES = 1 << ECV3_CHUNK_SHIFT
const ECV3_CHUNK_CACHE_MAX = 512 // 32 MiB bounded LRU in-RAM chunk cache
const DEFAULT_MAX_CONCURRENT_FETCHES = 24
const DEFAULT_MAX_CONCURRENT_PREFETCHES = 3
export const ECV3_PREFETCH_PRIORITY = 200

type ChunkWaiter = {
  signal: AbortSignal
  resolve: (data: Uint8Array<ArrayBuffer>) => void
  reject: (err: unknown) => void
  cleanup: () => void
}

type QueuedChunk = {
  key: string
  handle: PackHandle
  chunkIndex: number
  priority: number
  seq: number
  enqueuedAtMs: number
  prefetch: boolean
  waiters: Set<ChunkWaiter>
}

export type ChunkRangeReader = (
  handle: PackHandle,
  start: number,
  length: number,
  signal: AbortSignal,
  opts?: Ecv3RangeFetchOptions,
) => Promise<ArrayBuffer>

/**
 * Priority-gated 64 KiB aligned Range chunk cache for ECV3 packs.
 *
 * - Shares identical 64 KiB aligned edge-cache keys on Cloudflare CDN across users while avoiding
 *   the 6-8x row-major over-fetch of larger chunks.
 * - Caps concurrent network fetches (`maxConcurrentFetches`, default 6) in strict priority order so
 *   on-screen center tiles never starve behind offscreen margin or predictive prefetch chunks.
 * - RAM cache hits (`hasSlice` / `cache.get`) return synchronously without consuming a fetch slot.
 */
export class Ecv3ChunkCache {
  private readonly maxConcurrentFetches: number
  private readonly maxConcurrentPrefetches: number
  private readonly maxCachedChunks: number
  private readonly readRange: ChunkRangeReader
  private readonly cache = new Map<string, Uint8Array<ArrayBuffer>>()
  private readonly inflight = new Map<string, Promise<Uint8Array<ArrayBuffer>>>()
  private readonly queued = new Map<string, QueuedChunk>()
  private readonly edgeWarmer = new Ecv3EdgeWarmer()
  private controller = new AbortController()
  private generation = 0
  private activeFetches = 0
  private activePrefetches = 0
  private seq = 0

  constructor({
    maxConcurrentFetches = DEFAULT_MAX_CONCURRENT_FETCHES,
    maxConcurrentPrefetches = DEFAULT_MAX_CONCURRENT_PREFETCHES,
    maxCachedChunks = ECV3_CHUNK_CACHE_MAX,
    readRange = readEcv3PackRange,
  }: {
    maxConcurrentFetches?: number
    maxConcurrentPrefetches?: number
    maxCachedChunks?: number
    readRange?: ChunkRangeReader
  } = {}) {
    this.maxConcurrentFetches = Math.max(1, maxConcurrentFetches)
    this.maxConcurrentPrefetches = Math.max(1, Math.min(this.maxConcurrentFetches, maxConcurrentPrefetches))
    this.maxCachedChunks = Math.max(1, maxCachedChunks)
    this.readRange = readRange
  }

  private touch(key: string, data: Uint8Array<ArrayBuffer>) {
    this.cache.delete(key)
    this.cache.set(key, data)
    while (this.cache.size > this.maxCachedChunks) {
      const oldest = this.cache.keys().next().value
      if (oldest === undefined) break
      this.cache.delete(oldest)
    }
  }

  /** Seed an already-fetched aligned chunk (e.g. chunk 0 from `loadEcv3PackIndex`) into RAM cache. */
  seedChunk(packKey: string, chunkIndex: number, bytes: Uint8Array<ArrayBuffer>) {
    const key = `${packKey}:${chunkIndex}`
    if (!this.cache.has(key)) this.touch(key, bytes)
  }

  /** True if every 64 KiB chunk covering `[offset, offset + length)` is already resident in RAM. */
  hasSlice(packKey: string, offset: number, length: number): boolean {
    if (length <= 0) return true
    const firstChunk = Math.floor(offset / ECV3_CHUNK_BYTES)
    const lastChunk = Math.floor((offset + length - 1) / ECV3_CHUNK_BYTES)
    for (let c = firstChunk; c <= lastChunk; c++) {
      if (!this.cache.has(`${packKey}:${c}`)) return false
    }
    return true
  }

  private attachInflight(
    promise: Promise<Uint8Array<ArrayBuffer>>,
    signal: AbortSignal,
  ): Promise<Uint8Array<ArrayBuffer>> {
    if (signal.aborted) return Promise.reject(signal.reason)
    return new Promise<Uint8Array<ArrayBuffer>>((resolve, reject) => {
      const onAbort = () => reject(signal.reason)
      signal.addEventListener('abort', onAbort, { once: true })
      promise.then(
        val => {
          signal.removeEventListener('abort', onAbort)
          resolve(val)
        },
        err => {
          signal.removeEventListener('abort', onAbort)
          reject(err)
        },
      )
    })
  }

  private pumpFetches() {
    while (this.activeFetches < this.maxConcurrentFetches && this.queued.size > 0) {
      let best: QueuedChunk | undefined
      for (const entry of this.queued.values()) {
        if (entry.waiters.size === 0 && !entry.prefetch) {
          this.queued.delete(entry.key)
          continue
        }
        const isPrefetchOnly = entry.waiters.size === 0 && entry.prefetch
        const prefetchLoadCap = Math.max(8, this.maxConcurrentFetches >> 1)
        if (
          isPrefetchOnly &&
          (this.activePrefetches >= this.maxConcurrentPrefetches || this.activeFetches >= prefetchLoadCap)
        ) {
          continue
        }
        if (!best || entry.priority < best.priority || (entry.priority === best.priority && entry.seq < best.seq)) {
          best = entry
        }
      }
      if (!best) return
      this.queued.delete(best.key)
      const isPrefetchOnly = best.waiters.size === 0 && best.prefetch
      if (!isPrefetchOnly) recordEcv3ChunkWait(performance.now() - best.enqueuedAtMs)
      this.activeFetches++
      if (isPrefetchOnly) this.activePrefetches++
      const { key, handle, chunkIndex, waiters } = best
      const gen = this.generation
      const start = chunkIndex * ECV3_CHUNK_BYTES
      const fetchOpts: Ecv3RangeFetchOptions = { hedge: !isPrefetchOnly, retry: !isPrefetchOnly }
      const promise = this.readRange(handle, start, ECV3_CHUNK_BYTES, this.controller.signal, fetchOpts).then(
        buf => {
          const bytes = new Uint8Array(buf)
          if (this.inflight.get(key) === promise) this.inflight.delete(key)
          if (gen === this.generation) this.touch(key, bytes)
          return bytes
        },
        err => {
          if (this.inflight.get(key) === promise) this.inflight.delete(key)
          throw err
        },
      )
      this.inflight.set(key, promise)
      promise
        .then(
          bytes => {
            for (const w of waiters) {
              w.cleanup()
              if (!w.signal.aborted) w.resolve(bytes)
            }
            waiters.clear()
          },
          err => {
            for (const w of waiters) {
              w.cleanup()
              if (!w.signal.aborted) w.reject(err)
            }
            waiters.clear()
          },
        )
        .finally(() => {
          this.activeFetches--
          if (isPrefetchOnly) this.activePrefetches--
          this.pumpFetches()
        })
    }
  }

  private getChunk(
    handle: PackHandle,
    packKey: string,
    chunkIndex: number,
    signal: AbortSignal,
    priority: number,
  ): Promise<Uint8Array<ArrayBuffer>> {
    if (signal.aborted) return Promise.reject(signal.reason)
    const key = `${packKey}:${chunkIndex}`
    const hit = this.cache.get(key)
    if (hit) {
      this.touch(key, hit)
      return Promise.resolve(hit)
    }
    const active = this.inflight.get(key)
    if (active) return this.attachInflight(active, signal)

    let entry = this.queued.get(key)
    if (entry) {
      if (priority < entry.priority) entry.priority = priority
      entry.prefetch = false
    } else {
      entry = {
        key,
        handle,
        chunkIndex,
        priority,
        seq: this.seq++,
        enqueuedAtMs: performance.now(),
        prefetch: false,
        waiters: new Set(),
      }
      this.queued.set(key, entry)
    }
    const queuedEntry = entry
    const result = new Promise<Uint8Array<ArrayBuffer>>((resolve, reject) => {
      const onAbort = () => {
        queuedEntry.waiters.delete(waiter)
        if (queuedEntry.waiters.size === 0 && !queuedEntry.prefetch && this.queued.get(key) === queuedEntry) {
          this.queued.delete(key)
        }
        reject(signal.reason)
      }
      const waiter: ChunkWaiter = {
        signal,
        resolve,
        reject,
        cleanup: () => signal.removeEventListener('abort', onAbort),
      }
      queuedEntry.waiters.add(waiter)
      signal.addEventListener('abort', onAbort, { once: true })
    })
    this.pumpFetches()
    return result
  }

  /**
   * Warm the 64 KiB chunks covering `[offset, offset + length)` into RAM (and browser immutable cache)
   * in the background at low priority, without allocating GPU tile slots or blocking foreground reads.
   */
  prefetchSlice(
    handle: PackHandle,
    packKey: string,
    offset: number,
    length: number,
    priority = ECV3_PREFETCH_PRIORITY,
  ) {
    if (length <= 0 || handle.kind === 'blob' || handle.fullBlob) return
    const firstChunk = Math.floor(offset / ECV3_CHUNK_BYTES)
    const lastChunk = Math.floor((offset + length - 1) / ECV3_CHUNK_BYTES)
    let added = false
    for (let c = firstChunk; c <= lastChunk; c++) {
      const key = `${packKey}:${c}`
      const hit = this.cache.get(key)
      if (hit) {
        this.touch(key, hit)
        continue
      }
      if (this.inflight.has(key)) continue
      const existing = this.queued.get(key)
      if (existing) {
        if (priority < existing.priority) existing.priority = priority
        continue
      }
      this.queued.set(key, {
        key,
        handle,
        chunkIndex: c,
        priority,
        seq: this.seq++,
        enqueuedAtMs: performance.now(),
        prefetch: true,
        waiters: new Set(),
      })
      added = true
    }
    if (added) this.pumpFetches()
  }

  /** Ask the CDN worker to warm `[offset, offset + length)` into the local PoP cache without downloading bytes. */
  warmEdgeSlice(handle: PackHandle, packKey: string, offset: number, length: number) {
    if (length <= 0) return
    const firstChunk = Math.floor(offset / ECV3_CHUNK_BYTES)
    const lastChunk = Math.floor((offset + length - 1) / ECV3_CHUNK_BYTES)
    this.edgeWarmer.enqueue(
      handle,
      packKey,
      firstChunk,
      lastChunk,
      key => this.cache.has(key) || this.inflight.has(key),
    )
  }

  /** Drop queued low-priority background prefetch chunks (e.g. when the user starts panning/rotating). */
  cancelLowPriority(minPriority = ECV3_PREFETCH_PRIORITY) {
    if (this.queued.size === 0) return
    for (const [key, entry] of this.queued) {
      if (entry.waiters.size === 0 && entry.prefetch && entry.priority >= minPriority) {
        this.queued.delete(key)
      }
    }
  }

  async readSlice(
    handle: PackHandle,
    packKey: string,
    offset: number,
    length: number,
    signal: AbortSignal,
    priority = 0,
  ): Promise<Uint8Array<ArrayBuffer>> {
    if (length <= 0) return new Uint8Array(0)
    if (handle.kind === 'blob' || handle.fullBlob) {
      const buf = await this.readRange(handle, offset, length, signal)
      if (buf.byteLength !== length) {
        throw new Error(`Truncated ECV3 tile slice (${buf.byteLength} < ${length}).`)
      }
      return new Uint8Array(buf)
    }
    const firstChunk = Math.floor(offset / ECV3_CHUNK_BYTES)
    const lastChunk = Math.floor((offset + length - 1) / ECV3_CHUNK_BYTES)
    if (firstChunk === lastChunk) {
      const chunk = await this.getChunk(handle, packKey, firstChunk, signal, priority)
      const localOff = offset - firstChunk * ECV3_CHUNK_BYTES
      if (localOff < 0 || localOff + length > chunk.byteLength) {
        throw new Error(`Truncated ECV3 chunk (${chunk.byteLength} < ${localOff + length}).`)
      }
      return chunk.subarray(localOff, localOff + length)
    }
    const chunks = await Promise.all(
      Array.from({ length: lastChunk - firstChunk + 1 }, (_, i) =>
        this.getChunk(handle, packKey, firstChunk + i, signal, priority),
      ),
    )
    const out = new Uint8Array(length)
    let written = 0
    for (let i = 0; i < chunks.length; i++) {
      const chunkStart = (firstChunk + i) * ECV3_CHUNK_BYTES
      const sliceStart = Math.max(0, offset - chunkStart)
      const sliceEnd = Math.min(chunks[i].byteLength, offset + length - chunkStart)
      if (sliceEnd <= sliceStart) continue
      const part = chunks[i].subarray(sliceStart, sliceEnd)
      out.set(part, written)
      written += part.byteLength
    }
    if (written !== length) {
      throw new Error(`Truncated ECV3 multi-chunk slice (${written} < ${length}).`)
    }
    return out
  }

  /** Drop queued (not-yet-dispatched) network fetches without aborting already in-flight chunks. */
  cancelQueued() {
    if (this.queued.size === 0) return
    const err = new DOMException('Chunk fetch cancelled', 'AbortError')
    for (const entry of this.queued.values()) {
      for (const w of entry.waiters) {
        w.cleanup()
        if (!w.signal.aborted) w.reject(err)
      }
      entry.waiters.clear()
    }
    this.queued.clear()
  }

  clear() {
    this.generation++
    this.edgeWarmer.destroy()
    this.cancelQueued()
    this.controller.abort()
    this.controller = new AbortController()
    this.cache.clear()
    this.inflight.clear()
  }
}
