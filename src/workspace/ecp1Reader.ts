/**
 * Browser reader for ECP1 planetary 1 km packs (moon-1km.ecp1 / mars-1km.ecp1).
 *
 * - Reuses earth_connect's Av1Height10Decoder (WebCodecs av01.0.04M.10) with
 *   createImageBitmap(reassembledAvifBlob) fallback.
 * - Uses browser-native DecompressionStream('deflate-raw') for NoData masks and
 *   valid-only scalar layers.
 * - Supports both ArrayBuffer (offline/test) and query-range HTTP sources (`?r=start-length`)
 *   against Cloudflare R2 with lock-free immutable caching and zero CORS preflights.
 */

export const ECP1_MAGIC = 0x31504345 // 'ECP1' little-endian
export const ECP1_VERSION = 1

const HEADER_BYTES = 40
const INITIAL_PROBE_BYTES = 65536
const INDEX_ENTRY_BYTES = 28

const FLAG_HAS_MASK = 1 << 0
const FLAG_LOG_ENCODED = 1 << 1
const FLAG_CONSTANT = 1 << 2
const FLAG_MASK_REF = 1 << 3
const FLAG_VALID_SCALAR = 1 << 4

const STATUS_AVAILABLE = 1
const STATUS_NO_DATA = 2
const STATUS_OUTSIDE_COVERAGE = 3

const PLANET_RADII_M = { moon: 1_737_400, mars: 3_396_190 } as const

export type Ecp1Body = 'moon' | 'mars'

export type Ecp1Projection =
  | { kind: 'geographic' }
  | { kind: 'polar'; north: boolean }
  | { kind: 'orthographic'; longitude: number; latitude: number }
  | { kind: 'plate_carree' }

export type Ecp1LayerMeta = Readonly<{
  variable_id: string
  source_id: string
  label: string
  unit: string
  notes: string
  quality_flags: readonly string[]
  source_url: string
  projection: Ecp1Projection
  extent: readonly [number, number, number, number]
  width: number
  height: number
  cols: number
  rows: number
  pixel_spacing: number
  pixel_spacing_unit: string
  valid_range: readonly [number, number] | null
}>

export type Ecp1TileEntry = Readonly<{
  layerId: number
  tx: number
  ty: number
  flags: number
  offset: number
  obuLen: number
  maskLen: number
  lo: number
  hi: number
}>

export type Ecp1DecodedAv1 = Readonly<{
  yPlane: Uint8Array
  bytesPerRow: number
  maxVal: number
}>

export type Ecp1Av1Decoder = (
  obuBytes: Uint8Array,
  tileSize: number,
  signal?: AbortSignal,
) => Promise<Ecp1DecodedAv1 | null>

export type Ecp1ByteSource = {
  readRange(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>
}

export type Ecp1Measurement = Readonly<{
  variableId: string
  sourceId: string
  unit: string
  status: number
  qualityFlags: readonly string[]
  decoded: number | null
}>

export type Ecp1SampleResult = Readonly<{
  body: Ecp1Body
  latitude: number
  longitude: number
  measurements: readonly Ecp1Measurement[]
  partial: boolean
  cached: boolean
}>

type DecodedTile = { values: Float32Array; valid: Uint8Array | null }

export function bufferByteSource(buffer: ArrayBuffer): Ecp1ByteSource {
  const bytes = new Uint8Array(buffer)
  return {
    async readRange(offset, length) {
      return bytes.subarray(offset, Math.min(bytes.byteLength, offset + length))
    },
  }
}

export function blobByteSource(blob: Blob): Ecp1ByteSource {
  return {
    async readRange(offset, length, signal) {
      signal?.throwIfAborted()
      const end = Math.min(blob.size, offset + length)
      const slice = await blob.slice(offset, end).arrayBuffer()
      signal?.throwIfAborted()
      return new Uint8Array(slice)
    },
  }
}

export function ecp1QueryRangeUrl(url: string, offset: number, length: number): string {
  const sep = url.includes('?') ? '&' : '?'
  return `${url}${sep}r=${offset}-${length}`
}

async function fetchRangeOnce(url: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> {
  const target = ecp1QueryRangeUrl(url, offset, length)
  const res = await fetch(target, { signal })
  if (!res.ok) throw new Error(`ECP1 range fetch failed (${res.status}) for ${url}`)
  return new Uint8Array(await res.arrayBuffer())
}

export function httpQueryRangeByteSource(url: string): Ecp1ByteSource {
  return {
    async readRange(offset, length, signal) {
      signal?.throwIfAborted()
      try {
        return await fetchRangeOnce(url, offset, length, signal)
      } catch (err) {
        if (signal?.aborted) throw err
        return fetchRangeOnce(url, offset, length, signal)
      }
    },
  }
}

async function inflateRaw(compressed: Uint8Array): Promise<Uint8Array> {
  const copy = new Uint8Array(compressed.byteLength)
  copy.set(compressed)
  const stream = new Blob([copy]).stream().pipeThrough(new DecompressionStream('deflate-raw'))
  return new Uint8Array(await new Response(stream).arrayBuffer())
}

function reassembleAvifBlob(tpl: Uint8Array, ilocOff: number, mdatOff: number, obu: Uint8Array): Blob {
  const out = new Uint8Array(tpl.byteLength + obu.byteLength)
  out.set(tpl, 0)
  const view = new DataView(out.buffer)
  view.setUint32(ilocOff, obu.byteLength, false)
  view.setUint32(mdatOff, obu.byteLength + 8, false)
  out.set(obu, tpl.byteLength)
  return new Blob([out], { type: 'image/avif' })
}

async function decodeViaImageBitmap(
  tpl: Uint8Array,
  ilocOff: number,
  mdatOff: number,
  obu: Uint8Array,
  tileSize: number,
): Promise<Float32Array> {
  const blob = reassembleAvifBlob(tpl, ilocOff, mdatOff, obu)
  const bitmap = await createImageBitmap(blob)
  try {
    const canvas = new OffscreenCanvas(tileSize, tileSize)
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('2D canvas unavailable for ECP1 AVIF fallback')
    ctx.drawImage(bitmap, 0, 0)
    const rgba = ctx.getImageData(0, 0, tileSize, tileSize).data
    const norm = new Float32Array(tileSize * tileSize)
    for (let i = 0; i < norm.length; i++) norm[i] = rgba[i * 4] / 255
    return norm
  } finally {
    bitmap.close()
  }
}

function tileKey(layerId: number, tx: number, ty: number): number {
  return ((layerId & 0x3ff) << 20) | ((ty & 0x3ff) << 10) | (tx & 0x3ff)
}

function isMaskBitSet(valid: Uint8Array | null, index: number): boolean {
  return !valid || ((valid[index >>> 3] >>> (index & 7)) & 1) === 1
}

function projectToLayer(layer: Ecp1LayerMeta, lon: number, lat: number): [number, number] | null {
  const p = layer.projection
  const ext = layer.extent
  const R = PLANET_RADII_M.moon
  if (p.kind === 'geographic') {
    const x = ext[0] >= 0 && lon < 0 ? lon + 360 : lon
    return [x, lat]
  }
  const lr = (lon * Math.PI) / 180
  const pr = (lat * Math.PI) / 180
  if (p.kind === 'polar') {
    const sign = p.north ? 1 : -1
    if (sign * lat < 0) return null
    const rho = 2 * R * Math.tan(Math.PI / 4 - (sign * pr) / 2)
    return [rho * Math.sin(lr), -sign * rho * Math.cos(lr)]
  }
  if (p.kind === 'orthographic') {
    const lon0 = (p.longitude * Math.PI) / 180
    const lat0 = (p.latitude * Math.PI) / 180
    const dl = lr - lon0
    if (Math.sin(lat0) * Math.sin(pr) + Math.cos(lat0) * Math.cos(pr) * Math.cos(dl) < 0) return null
    return [
      R * Math.cos(pr) * Math.sin(dl),
      R * (Math.cos(lat0) * Math.sin(pr) - Math.sin(lat0) * Math.cos(pr) * Math.cos(dl)),
    ]
  }
  return [R * lr, R * pr]
}

async function decodeValidScalarTile(
  obu: Uint8Array,
  valid: Uint8Array | null,
  lo: number,
  span: number,
  values: Float32Array,
) {
  const raw = await inflateRaw(obu)
  const rv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
  const steps = rv.getUint16(0, true)
  values.fill(Number.NaN)
  let pos = 2
  if (steps === 0) {
    for (let i = 0; i < values.length; i++) {
      if (isMaskBitSet(valid, i)) {
        values[i] = rv.getFloat32(pos, true)
        pos += 4
      }
    }
    return
  }
  const inv = span / steps
  if (steps <= 255) {
    for (let i = 0; i < values.length; i++) {
      if (isMaskBitSet(valid, i)) values[i] = lo + raw[pos++] * inv
    }
    return
  }
  for (let i = 0; i < values.length; i++) {
    if (isMaskBitSet(valid, i)) {
      values[i] = lo + rv.getUint16(pos, true) * inv
      pos += 2
    }
  }
}

function parseEntries(dirBytes: Uint8Array, tileCount: number): Ecp1TileEntry[] {
  const dv = new DataView(dirBytes.buffer, dirBytes.byteOffset, dirBytes.byteLength)
  const entries: Ecp1TileEntry[] = new Array(tileCount)
  for (let i = 0; i < tileCount; i++) {
    const off = i * INDEX_ENTRY_BYTES
    entries[i] = {
      layerId: dv.getUint16(off, true),
      tx: dv.getUint16(off + 2, true),
      ty: dv.getUint16(off + 4, true),
      flags: dv.getUint16(off + 6, true),
      offset: dv.getUint32(off + 8, true),
      obuLen: dv.getUint32(off + 12, true),
      maskLen: dv.getUint32(off + 16, true),
      lo: dv.getFloat32(off + 20, true),
      hi: dv.getFloat32(off + 24, true),
    }
  }
  return entries
}

function terrainQualityFlags(complete: boolean): readonly string[] {
  return complete
    ? ['kilometre_terrain_estimate', 'point_samples_not_cell_averages']
    : ['kilometre_terrain_estimate', 'point_samples_not_cell_averages', 'incomplete_terrain_window']
}

function computeTerrainWindowStats(
  body: Ecp1Body,
  sourceId: string,
  heights: readonly (number | null)[],
): Ecp1Measurement[] {
  const validTotal = heights.reduce<number>((acc, v) => acc + (v !== null ? 1 : 0), 0)
  const center = heights[220]
  const ring = [
    heights[198],
    heights[199],
    heights[200],
    heights[219],
    heights[221],
    heights[240],
    heights[241],
    heights[242],
  ]
  let slope: number | null = null
  if (center !== null && ring.every(v => v !== null)) {
    const h = ring as number[]
    const east = (h[2] + 2 * h[4] + h[7] - h[0] - 2 * h[3] - h[5]) / 8000
    const south = (h[5] + 2 * h[6] + h[7] - h[0] - 2 * h[1] - h[2]) / 8000
    slope = (Math.atan(Math.hypot(east, south)) * 180) / Math.PI
  }
  const out: Ecp1Measurement[] = [
    {
      variableId: `${body}.slope_1km`,
      sourceId,
      unit: 'degree',
      status: slope !== null ? STATUS_AVAILABLE : STATUS_NO_DATA,
      qualityFlags: terrainQualityFlags(validTotal === 441),
      decoded: slope,
    },
  ]
  for (const width of [5, 21] as const) {
    const start = 10 - (width >>> 1)
    let minV = Infinity
    let maxV = -Infinity
    let sum = 0
    let count = 0
    for (let r = start; r < start + width; r++) {
      for (let c = start; c < start + width; c++) {
        const v = heights[r * 21 + c]
        if (v === null) continue
        if (v < minV) minV = v
        if (v > maxV) maxV = v
        sum += v
        count++
      }
    }
    const enough = center !== null && count * 10 >= width * width * 9
    const flags = terrainQualityFlags(count === width * width)
    out.push(
      {
        variableId: `${body}.relief_${width}km`,
        sourceId,
        unit: 'm',
        status: enough ? STATUS_AVAILABLE : STATUS_NO_DATA,
        qualityFlags: flags,
        decoded: enough ? maxV - minV : null,
      },
      {
        variableId: `${body}.tpi_${width}km`,
        sourceId,
        unit: 'm',
        status: enough ? STATUS_AVAILABLE : STATUS_NO_DATA,
        qualityFlags: flags,
        decoded: enough ? center - sum / count : null,
      },
    )
  }
  return out
}

type PackReaderInit = {
  body: Ecp1Body
  tileSize: number
  layers: readonly Ecp1LayerMeta[]
  source: Ecp1ByteSource
  tpl: Uint8Array
  ilocOff: number
  mdatOff: number
  entries: readonly Ecp1TileEntry[]
  av1Decoder?: Ecp1Av1Decoder
  maxDecodedTiles: number
}

export class Ecp1PackReader {
  readonly body: Ecp1Body
  readonly tileSize: number
  readonly layers: readonly Ecp1LayerMeta[]
  private readonly source: Ecp1ByteSource
  private readonly av1Decoder?: Ecp1Av1Decoder
  private readonly tpl: Uint8Array
  private readonly ilocOff: number
  private readonly mdatOff: number
  private readonly entries: readonly Ecp1TileEntry[]
  private readonly index = new Map<number, Ecp1TileEntry>()
  private readonly decodedCache = new Map<number, DecodedTile>()
  private readonly inflightTiles = new Map<number, Promise<DecodedTile>>()
  private readonly maskCache = new Map<number, Uint8Array>()
  private readonly maxDecodedTiles: number

  private constructor(init: PackReaderInit) {
    this.body = init.body
    this.tileSize = init.tileSize
    this.layers = init.layers
    this.source = init.source
    this.tpl = init.tpl
    this.ilocOff = init.ilocOff
    this.mdatOff = init.mdatOff
    this.entries = init.entries
    this.av1Decoder = init.av1Decoder
    this.maxDecodedTiles = init.maxDecodedTiles
    for (const e of init.entries) this.index.set(tileKey(e.layerId, e.tx, e.ty), e)
  }

  static async open(
    source: Ecp1ByteSource,
    options: { av1Decoder?: Ecp1Av1Decoder; maxDecodedTiles?: number; signal?: AbortSignal } = {},
  ): Promise<Ecp1PackReader> {
    const probe = await source.readRange(0, INITIAL_PROBE_BYTES, options.signal)
    if (probe.byteLength < HEADER_BYTES) throw new Error('Truncated ECP1 pack header.')
    const hv = new DataView(probe.buffer, probe.byteOffset, HEADER_BYTES)
    const magic = hv.getUint32(0, true)
    const version = hv.getUint32(4, true)
    if (magic !== ECP1_MAGIC || version !== ECP1_VERSION) {
      throw new Error(`Invalid ECP1 pack header (magic=0x${magic.toString(16)}, version=${version})`)
    }
    const bodyId = hv.getUint16(8, true)
    const body: Ecp1Body =
      bodyId === 1
        ? 'moon'
        : bodyId === 2
          ? 'mars'
          : (() => {
              throw new Error(`Unknown ECP1 body ${bodyId}`)
            })()
    const tileSize = hv.getUint16(10, true)
    const tileCount = hv.getUint32(16, true)
    const metaOffset = hv.getUint32(20, true)
    const metaLen = hv.getUint32(24, true)
    const tplOffset = hv.getUint32(28, true)
    const tplLen = hv.getUint16(32, true)
    const ilocOff = hv.getUint16(34, true)
    const mdatOff = hv.getUint16(36, true)

    const metaEnd = metaOffset + metaLen
    let dirBytes: Uint8Array
    if (probe.byteLength >= metaEnd) {
      dirBytes = probe.subarray(HEADER_BYTES, metaEnd)
    } else {
      const tail = await source.readRange(probe.byteLength, metaEnd - probe.byteLength, options.signal)
      const combined = new Uint8Array(metaEnd - HEADER_BYTES)
      const headPart = probe.subarray(HEADER_BYTES)
      combined.set(headPart, 0)
      combined.set(tail, headPart.byteLength)
      dirBytes = combined
    }

    const entries = parseEntries(dirBytes, tileCount)
    const tplStart = tplOffset - HEADER_BYTES
    const tpl = dirBytes.slice(tplStart, tplStart + tplLen)
    const metaStart = metaOffset - HEADER_BYTES
    const meta = JSON.parse(new TextDecoder().decode(dirBytes.subarray(metaStart, metaStart + metaLen))) as {
      layers: Ecp1LayerMeta[]
    }

    return new Ecp1PackReader({
      body,
      tileSize,
      layers: meta.layers,
      source,
      tpl,
      ilocOff,
      mdatOff,
      entries,
      av1Decoder: options.av1Decoder,
      maxDecodedTiles: options.maxDecodedTiles ?? 64,
    })
  }

  private async resolveMask(
    entry: Ecp1TileEntry,
    inlineCompressed: Uint8Array | null,
    signal?: AbortSignal,
  ): Promise<Uint8Array | null> {
    if ((entry.flags & FLAG_HAS_MASK) === 0) return null
    if (entry.flags & FLAG_MASK_REF) {
      const refIdx = entry.maskLen
      const cached = this.maskCache.get(refIdx)
      if (cached) return cached
      const ref = this.entries[refIdx]
      if (!ref || (ref.flags & FLAG_MASK_REF) !== 0) {
        throw new Error(`Invalid ECP1 FLAG_MASK_REF target index ${refIdx}`)
      }
      const refMaskCompressed = await this.source.readRange(ref.offset + ref.obuLen, ref.maskLen, signal)
      const decoded = await inflateRaw(refMaskCompressed)
      this.maskCache.set(refIdx, decoded)
      return decoded
    }
    return inflateRaw(inlineCompressed ?? new Uint8Array(0))
  }

  private async decodeAv1Values(obu: Uint8Array, lo: number, span: number, values: Float32Array, signal?: AbortSignal) {
    const decoded10 = this.av1Decoder ? await this.av1Decoder(obu, this.tileSize, signal) : null
    if (decoded10) {
      const view = new DataView(decoded10.yPlane.buffer, decoded10.yPlane.byteOffset, decoded10.yPlane.byteLength)
      const inv = 1 / Math.max(1, decoded10.maxVal)
      for (let y = 0; y < this.tileSize; y++) {
        const rowOff = y * decoded10.bytesPerRow
        const dstOff = y * this.tileSize
        for (let x = 0; x < this.tileSize; x++) {
          values[dstOff + x] = lo + view.getUint16(rowOff + x * 2, true) * inv * span
        }
      }
      return
    }
    const norm = await decodeViaImageBitmap(this.tpl, this.ilocOff, this.mdatOff, obu, this.tileSize)
    for (let i = 0; i < values.length; i++) values[i] = lo + norm[i] * span
  }

  private async decodeTileUncached(entry: Ecp1TileEntry, signal?: AbortSignal): Promise<DecodedTile> {
    const inlineMaskLen = entry.flags & FLAG_MASK_REF ? 0 : entry.maskLen
    const totalLen = entry.obuLen + inlineMaskLen
    const payload = totalLen > 0 ? await this.source.readRange(entry.offset, totalLen, signal) : new Uint8Array(0)
    const obu = payload.subarray(0, entry.obuLen)
    const maskCompressed = inlineMaskLen > 0 ? payload.subarray(entry.obuLen, totalLen) : null

    const valid = await this.resolveMask(entry, maskCompressed, signal)
    const values = new Float32Array(this.tileSize * this.tileSize)
    const span = entry.hi - entry.lo

    if (entry.flags & FLAG_CONSTANT) {
      values.fill(entry.lo)
    } else if (entry.flags & FLAG_VALID_SCALAR) {
      await decodeValidScalarTile(obu, valid, entry.lo, span, values)
    } else {
      await this.decodeAv1Values(obu, entry.lo, span, values, signal)
    }

    if (entry.flags & FLAG_LOG_ENCODED) {
      for (let i = 0; i < values.length; i++) {
        if (isMaskBitSet(valid, i)) values[i] = Math.exp(values[i])
      }
    }
    return { values, valid }
  }

  private async decodeTile(entry: Ecp1TileEntry, signal?: AbortSignal): Promise<DecodedTile> {
    const key = tileKey(entry.layerId, entry.tx, entry.ty)
    const cached = this.decodedCache.get(key)
    if (cached) {
      this.decodedCache.delete(key)
      this.decodedCache.set(key, cached)
      return cached
    }
    let inflight = this.inflightTiles.get(key)
    if (!inflight) {
      inflight = this.decodeTileUncached(entry, signal).then(
        result => {
          this.inflightTiles.delete(key)
          this.decodedCache.set(key, result)
          if (this.decodedCache.size > this.maxDecodedTiles) {
            const oldest = this.decodedCache.keys().next().value
            if (oldest !== undefined) this.decodedCache.delete(oldest)
          }
          return result
        },
        err => {
          this.inflightTiles.delete(key)
          throw err
        },
      )
      this.inflightTiles.set(key, inflight)
    }
    return inflight
  }

  private async sampleLayer(
    layerId: number,
    lon: number,
    lat: number,
    signal?: AbortSignal,
  ): Promise<{ status: number; value: number | null }> {
    const layer = this.layers[layerId]
    const xy = projectToLayer(layer, lon, lat)
    if (!xy) return { status: STATUS_OUTSIDE_COVERAGE, value: null }
    const [x, y] = xy
    const ext = layer.extent
    const tol = layer.projection.kind === 'geographic' ? 0.0001 : 0.01
    if (x < ext[0] - tol || x > ext[2] + tol || y < ext[1] - tol || y > ext[3] + tol) {
      return { status: STATUS_OUTSIDE_COVERAGE, value: null }
    }
    const pxPerX = layer.width / (ext[2] - ext[0])
    const pxPerY = layer.height / (ext[3] - ext[1])
    const px = Math.max(0, Math.min(layer.width - 1, Math.floor((x - ext[0]) * pxPerX)))
    const py = Math.max(0, Math.min(layer.height - 1, Math.floor((ext[3] - y) * pxPerY)))
    const tx = Math.floor(px / this.tileSize)
    const ty = Math.floor(py / this.tileSize)
    const entry = this.index.get(tileKey(layerId, tx, ty))
    if (!entry) return { status: STATUS_NO_DATA, value: null }

    const tile = await this.decodeTile(entry, signal)
    const idx = (py - ty * this.tileSize) * this.tileSize + (px - tx * this.tileSize)
    if (!isMaskBitSet(tile.valid, idx)) return { status: STATUS_NO_DATA, value: null }
    const value = tile.values[idx]
    if (!Number.isFinite(value)) return { status: STATUS_NO_DATA, value: null }
    if (layer.valid_range && (value < layer.valid_range[0] || value > layer.valid_range[1])) {
      return { status: STATUS_NO_DATA, value: null }
    }
    return { status: STATUS_AVAILABLE, value }
  }

  private async deriveTerrainWindow(
    elevLid: number,
    lon: number,
    lat: number,
    signal?: AbortSignal,
  ): Promise<Ecp1Measurement[]> {
    const R = PLANET_RADII_M[this.body]
    const lr = (lon * Math.PI) / 180
    const pr = (lat * Math.PI) / 180
    const heights: (number | null)[] = new Array(441)
    let idx = 0
    for (let row = -10; row <= 10; row++) {
      for (let col = -10; col <= 10; col++) {
        const east = col * 1000
        const north = -row * 1000
        const dist = Math.hypot(east, north)
        let plon = lon
        let plat = lat
        if (dist > 0) {
          const ang = dist / R
          const step = Math.sin(ang) / dist
          const x =
            Math.cos(pr) * Math.cos(lr) * Math.cos(ang) +
            (-east * Math.sin(lr) - north * Math.sin(pr) * Math.cos(lr)) * step
          const y =
            Math.cos(pr) * Math.sin(lr) * Math.cos(ang) +
            (east * Math.cos(lr) - north * Math.sin(pr) * Math.sin(lr)) * step
          const z = Math.sin(pr) * Math.cos(ang) + north * Math.cos(pr) * step
          plat = (Math.atan2(z, Math.hypot(x, y)) * 180) / Math.PI
          plon = (((((Math.atan2(y, x) * 180) / Math.PI + 180) % 360) + 360) % 360) - 180
        }
        const { status, value } = await this.sampleLayer(elevLid, plon, plat, signal)
        heights[idx++] = status === STATUS_AVAILABLE ? value : null
      }
    }
    return computeTerrainWindowStats(this.body, this.layers[elevLid].source_id, heights)
  }

  async samplePoint(latitude: number, longitude: number, signal?: AbortSignal): Promise<Ecp1SampleResult> {
    const lat = latitude === 0 ? 0 : latitude
    const lon = Math.abs(lat) === 90 ? 0 : longitude === 180 ? -180 : longitude === 0 ? 0 : longitude

    const sampled = await Promise.all(
      this.layers.map(async (layer, lid): Promise<Ecp1Measurement> => {
        const { status, value } = await this.sampleLayer(lid, lon, lat, signal)
        return {
          variableId: layer.variable_id,
          sourceId: layer.source_id,
          unit: layer.unit,
          status,
          qualityFlags: layer.quality_flags,
          decoded: value,
        }
      }),
    )

    const measurements: Ecp1Measurement[] = [...sampled]
    const elevLid = this.layers.findIndex(l => l.variable_id.endsWith('.elevation'))
    if (elevLid >= 0) {
      measurements.push(...(await this.deriveTerrainWindow(elevLid, lon, lat, signal)))
    }

    const minId = this.body === 'moon' ? 'moon.surface_min' : 'mars.modeled_surface_temperature_min'
    const maxId = this.body === 'moon' ? 'moon.surface_max' : 'mars.modeled_surface_temperature_max'
    const lo = measurements.find(m => m.variableId === minId && m.status === STATUS_AVAILABLE)?.decoded ?? null
    const hi = measurements.find(m => m.variableId === maxId && m.status === STATUS_AVAILABLE)?.decoded ?? null
    const validRange = lo !== null && hi !== null && hi >= lo
    measurements.push({
      variableId: `${this.body}.surface_temperature_range`,
      sourceId: 'derived_temperature_range',
      unit: 'K_difference',
      status: validRange ? STATUS_AVAILABLE : STATUS_NO_DATA,
      qualityFlags: ['derived_from_matching_source_extrema', 'cross_body_comparison_requires_review'],
      decoded: validRange ? hi - lo : null,
    })

    const partial = measurements.some(m => m.qualityFlags.includes('incomplete_terrain_window'))
    return { body: this.body, latitude: lat, longitude: lon, measurements, partial, cached: true }
  }
}
