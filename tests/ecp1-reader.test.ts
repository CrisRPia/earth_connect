import assert from 'node:assert/strict'
import { test } from 'node:test'
import { deflateRawSync } from 'node:zlib'
import { freezePlanetaryShaderPoint } from '../src/earth-score/planetShaderSchema.ts'
import {
  blobByteSource,
  bufferByteSource,
  ECP1_MAGIC,
  ECP1_VERSION,
  Ecp1PackReader,
  ecp1QueryRangeUrl,
  type Ecp1Av1Decoder,
  type Ecp1LayerMeta,
} from '../src/workspace/ecp1Reader.ts'

function buildSyntheticEcp1Pack({
  bodyId,
  tileSize,
  layers,
  tiles,
}: {
  bodyId: 1 | 2
  tileSize: number
  layers: Ecp1LayerMeta[]
  tiles: {
    layerId: number
    tx: number
    ty: number
    flags: number
    obu: Uint8Array
    mask?: Uint8Array
    maskRef?: number
    lo: number
    hi: number
  }[]
}): ArrayBuffer {
  const HEADER_BYTES = 40
  const INDEX_ENTRY_BYTES = 28
  const tpl = new Uint8Array(16)
  const metaBytes = new TextEncoder().encode(JSON.stringify({ layers }))

  const indexOffset = HEADER_BYTES
  const tplOffset = indexOffset + tiles.length * INDEX_ENTRY_BYTES
  const metaOffset = tplOffset + tpl.byteLength
  let payloadCursor = (metaOffset + metaBytes.byteLength + 3) & ~3

  const entries: {
    layerId: number
    tx: number
    ty: number
    flags: number
    offset: number
    obuLen: number
    maskLen: number
    lo: number
    hi: number
    obu: Uint8Array
    mask: Uint8Array
  }[] = []
  for (const t of tiles) {
    const mask = t.mask ?? new Uint8Array(0)
    const offset = payloadCursor
    const maskLen = t.maskRef !== undefined ? t.maskRef : mask.byteLength
    entries.push({
      layerId: t.layerId,
      tx: t.tx,
      ty: t.ty,
      flags: t.flags,
      offset,
      obuLen: t.obu.byteLength,
      maskLen,
      lo: t.lo,
      hi: t.hi,
      obu: t.obu,
      mask,
    })
    payloadCursor = (payloadCursor + t.obu.byteLength + mask.byteLength + 3) & ~3
  }

  const out = new Uint8Array(payloadCursor)
  const view = new DataView(out.buffer)
  view.setUint32(0, ECP1_MAGIC, true)
  view.setUint32(4, ECP1_VERSION, true)
  view.setUint16(8, bodyId, true)
  view.setUint16(10, tileSize, true)
  view.setUint16(12, layers.length, true)
  view.setUint32(16, entries.length, true)
  view.setUint32(20, metaOffset, true)
  view.setUint32(24, metaBytes.byteLength, true)
  view.setUint32(28, tplOffset, true)
  view.setUint16(32, tpl.byteLength, true)
  view.setUint16(34, 0, true)
  view.setUint16(36, 0, true)

  for (let i = 0; i < entries.length; i++) {
    const e = entries[i]
    const off = indexOffset + i * INDEX_ENTRY_BYTES
    view.setUint16(off, e.layerId, true)
    view.setUint16(off + 2, e.tx, true)
    view.setUint16(off + 4, e.ty, true)
    view.setUint16(off + 6, e.flags, true)
    view.setUint32(off + 8, e.offset, true)
    view.setUint32(off + 12, e.obuLen, true)
    view.setUint32(off + 16, e.maskLen, true)
    view.setFloat32(off + 20, e.lo, true)
    view.setFloat32(off + 24, e.hi, true)
    out.set(e.obu, e.offset)
    if (e.mask.byteLength > 0) out.set(e.mask, e.offset + e.obuLen)
  }

  out.set(tpl, tplOffset)
  out.set(metaBytes, metaOffset)
  return out.buffer
}

test('Ecp1PackReader decodes constant, valid-scalar, mask-ref, AV1, and derived terrain into PlanetaryShaderPoint', async () => {
  const tileSize = 16
  const baseLayer = (variableId: string, unit: string): Ecp1LayerMeta => ({
    variable_id: variableId,
    source_id: 'synthetic',
    label: variableId,
    unit,
    notes: '',
    quality_flags: [],
    source_url: '',
    projection: { kind: 'geographic' },
    extent: [-180, -90, 180, 90],
    width: tileSize,
    height: tileSize,
    cols: 1,
    rows: 1,
    pixel_spacing: 1,
    pixel_spacing_unit: 'deg',
    valid_range: null,
  })

  // Layer 0: elevation (AV1 10-bit mocked ramp)
  // Layer 1: surface_min (constant 100 K)
  // Layer 2: surface_max (constant 350 K)
  // Layer 3: feo (FLAG_HAS_MASK | FLAG_VALID_SCALAR with exact 0.0 and valid pixels)
  // Layer 4: tio2 (FLAG_HAS_MASK | FLAG_MASK_REF -> shares mask from tile 3, constant 4.5 wt%)
  const layers = [
    baseLayer('moon.elevation', 'm'),
    baseLayer('moon.surface_min', 'K'),
    baseLayer('moon.surface_max', 'K'),
    baseLayer('moon.feo', 'wt_percent_FeO'),
    baseLayer('moon.titanium', 'wt_percent_Ti'),
  ]

  const count = tileSize * tileSize
  const maskBits = new Uint8Array(Math.ceil(count / 8))
  maskBits.fill(0xff)
  // Clear pixel 0 to test NoData masking.
  maskBits[0] &= ~1
  const maskDeflated = new Uint8Array(deflateRawSync(maskBits))

  // Valid-only u8 scalar payload (steps=100, all valid pixels = 50 -> midpoint = 10.0)
  const validCount = count - 1
  const scalarRaw = new Uint8Array(2 + validCount)
  new DataView(scalarRaw.buffer).setUint16(0, 100, true)
  scalarRaw.fill(50, 2)
  const scalarDeflated = new Uint8Array(deflateRawSync(scalarRaw))

  const buf = buildSyntheticEcp1Pack({
    bodyId: 1,
    tileSize,
    layers,
    tiles: [
      { layerId: 0, tx: 0, ty: 0, flags: 0, obu: new Uint8Array([0xaa, 0xbb]), lo: -2000, hi: 2000 },
      { layerId: 1, tx: 0, ty: 0, flags: 1 << 2, obu: new Uint8Array(0), lo: 100, hi: 100 },
      { layerId: 2, tx: 0, ty: 0, flags: 1 << 2, obu: new Uint8Array(0), lo: 350, hi: 350 },
      {
        layerId: 3,
        tx: 0,
        ty: 0,
        flags: (1 << 0) | (1 << 4),
        obu: scalarDeflated,
        mask: maskDeflated,
        lo: 0,
        hi: 20,
      },
      {
        layerId: 4,
        tx: 0,
        ty: 0,
        flags: (1 << 0) | (1 << 2) | (1 << 3),
        obu: new Uint8Array(0),
        maskRef: 3,
        lo: 4.5,
        hi: 4.5,
      },
    ],
  })

  const mockAv1: Ecp1Av1Decoder = async (_obu, size) => {
    const plane = new Uint8Array(size * size * 2)
    const dv = new DataView(plane.buffer)
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        // Horizontal ramp 0..1023 -> -2000..+2000 m
        const val = Math.round((x / (size - 1)) * 1023)
        dv.setUint16((y * size + x) * 2, val, true)
      }
    }
    return { yPlane: plane, bytesPerRow: size * 2, maxVal: 1023 }
  }

  const reader = await Ecp1PackReader.open(bufferByteSource(buf), { av1Decoder: mockAv1 })
  assert.equal(reader.body, 'moon')
  assert.equal(reader.layers.length, 5)

  const sample = await reader.samplePoint(0, 0)
  assert.equal(sample.partial, false)
  const byId = new Map(sample.measurements.map(m => [m.variableId, m]))
  assert.equal(byId.get('moon.surface_min')?.decoded, 100)
  assert.equal(byId.get('moon.surface_max')?.decoded, 350)
  assert.equal(byId.get('moon.surface_temperature_range')?.decoded, 250)
  assert.equal(byId.get('moon.feo')?.decoded, 10)
  assert.equal(byId.get('moon.titanium')?.decoded, 4.5)
  assert.equal(byId.get('moon.slope_1km')?.status, 1)
  assert.equal(byId.get('moon.relief_21km')?.status, 1)
  assert.equal(byId.get('moon.tpi_5km')?.status, 1)

  // Verify exact compatibility with earth-score's PlanetaryShaderPoint packer.
  const frozen = freezePlanetaryShaderPoint(sample)
  assert.match(frozen, /MoonPoint\(/)
  assert.match(frozen, /100\.0, \/\/ min_k/)
  assert.match(frozen, /350\.0, \/\/ max_k/)
  assert.match(frozen, /250\.0, \/\/ range_k/)
  assert.match(frozen, /10\.0, \/\/ feo_wt_percent/)
  assert.match(frozen, /4\.5, \/\/ titanium_wt_percent/)

  // Verify Blob-backed local reader matches ArrayBuffer reader bit-for-bit.
  const blobReader = await Ecp1PackReader.open(blobByteSource(new Blob([buf])), { av1Decoder: mockAv1 })
  const blobSample = await blobReader.samplePoint(0, 0)
  assert.deepEqual(blobSample.measurements, sample.measurements)

  // Verify query-range URL helper preserves existing query params.
  assert.equal(
    ecp1QueryRangeUrl('https://earth-connect-assets.pages.dev/ecp1/moon-1km.ecp1?v=ecp1v1', 40, 1024),
    'https://earth-connect-assets.pages.dev/ecp1/moon-1km.ecp1?v=ecp1v1&r=40-1024',
  )
})

test('CDN worker serves ecp1/ range requests with CORS and exact caching without ECV3 slab reads', async () => {
  const { default: worker } = await import('../cdn/public/_worker.js')
  const cacheStore = new Map<string, Response>()
  const g = globalThis as unknown as { caches?: unknown }
  const origCaches = g.caches
  g.caches = {
    default: {
      match: async (req: Request) => cacheStore.get(req.url)?.clone(),
      put: async (req: Request, res: Response) => {
        cacheStore.set(req.url, res)
      },
    },
  }
  const bytes = new Uint8Array(150_000)
  for (let i = 0; i < bytes.length; i++) bytes[i] = (i * 7) & 255
  const seenRanges: { offset: number; length?: number }[] = []
  const bucket = {
    head: async (key: string) => (key === 'ecp1/moon-1km.ecp1' ? { size: bytes.length, httpEtag: '"ecp1"' } : null),
    get: async (key: string, opts?: { range?: { offset: number; length?: number } }) => {
      if (key !== 'ecp1/moon-1km.ecp1') return null
      const off = opts?.range?.offset ?? 0
      const len =
        opts?.range?.length !== undefined ? Math.min(opts.range.length, bytes.length - off) : bytes.length - off
      seenRanges.push({ offset: off, length: len })
      const slice = bytes.subarray(off, off + len)
      return {
        size: bytes.length,
        httpEtag: '"ecp1"',
        range: { offset: off, length: len },
        body: new ReadableStream({
          start(c) {
            c.enqueue(slice)
            c.close()
          },
        }),
      }
    },
  }
  const pending: Promise<unknown>[] = []
  const ctx = { waitUntil: (p: Promise<unknown>) => pending.push(p) }
  try {
    const res = await worker.fetch(
      new Request('https://earth-connect-assets.pages.dev/ecp1/moon-1km.ecp1?v=ecp1v1&r=65536-65536'),
      { EARTH_ASSETS: bucket },
      ctx,
    )
    assert.equal(res.status, 200)
    assert.equal(res.headers.get('Access-Control-Allow-Origin'), '*')
    assert.equal(res.headers.get('Cache-Status'), 'EarthConnect; fwd=miss')
    assert.equal((await res.arrayBuffer()).byteLength, 65536)
    await Promise.all(pending)
    // Exact range only — no 256 KiB ECV3 slab expansion.
    assert.deepEqual(seenRanges, [{ offset: 65536, length: 65536 }])
    assert.equal(cacheStore.size, 1)
  } finally {
    g.caches = origCaches
  }
})
