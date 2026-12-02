const versionedKey =
  /^(?:(?:assets\/(?:data|textures|compute-data\/planetary)|compute-data\/world)\/[a-zA-Z0-9_-]+-[a-f0-9]{64}\.[a-zA-Z0-9]+|releases\/[a-f0-9]{64}\.json)$/
const ecv3Key = /^ecv3\/(?:earth|moon|mars)\/[a-z0-9_-]+\.ecv3$/
const ecp1Key = /^ecp1\/(?:moon|mars)-[a-z0-9_-]+\.ecp1$/
const validVersionParam = /^[a-zA-Z0-9_-]{1,32}$/
const maxCacheableChunkBytes = 4 * 1024 * 1024
const ecv3ChunkBytes = 65536
const ecv3SlabChunks = 4
const ecv3Chunk0WarmChunks = 16
const ecv3MaxWarmChunks = 16
const ecv3MaxWarmSpanChunks = 32
const ecv3WarmGapChunks = 2
const ecv3MaxWarmReads = 4
const readMethods = 'GET, HEAD, OPTIONS'
const cors = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Expose-Headers': 'ETag, Content-Range, Content-Length, Accept-Ranges, Cache-Status',
}

function parseByteRange(header) {
  if (!header) return null
  const match = /^bytes=(\d+)-(\d*)$/.exec(header.trim())
  if (!match) return 'invalid'
  const offset = Number(match[1])
  const end = match[2] ? Number(match[2]) : undefined
  if (!Number.isSafeInteger(offset) || (end !== undefined && (!Number.isSafeInteger(end) || end < offset))) {
    return 'invalid'
  }
  return end !== undefined ? { offset, length: end - offset + 1 } : { offset }
}

function parseQueryRange(param) {
  if (param === null) return null
  const match = /^(\d+)-(\d+)$/.exec(param.trim())
  if (!match) return 'invalid'
  const offset = Number(match[1])
  const length = Number(match[2])
  if (!Number.isSafeInteger(offset) || !(length > 0 && length <= maxCacheableChunkBytes)) return 'invalid'
  return { offset, length }
}

function parseWarmChunks(param) {
  if (param === null) return null
  const trimmed = param.trim()
  if (!/^\d+(?:,\d+){0,15}$/.test(trimmed)) return 'invalid'
  const unique = new Set()
  for (const part of trimmed.split(',')) {
    const idx = Number(part)
    if (!Number.isSafeInteger(idx) || idx < 0 || idx > 65535) return 'invalid'
    unique.add(idx)
    if (unique.size > ecv3MaxWarmChunks) break
  }
  return Array.from(unique).sort((a, b) => a - b)
}

function message(request, status, text, headers = {}) {
  return new Response(request.method === 'HEAD' ? null : text, {
    status,
    headers: { ...cors, 'Cache-Control': 'no-store', ...headers },
  })
}

function matchesEtag(request, etag) {
  return request.headers
    .get('If-None-Match')
    ?.split(',')
    .some(value => {
      const candidate = value.trim()
      return candidate === '*' || candidate.replace(/^W\//, '') === etag
    })
}

function sendObject(request, headers, body) {
  if (matchesEtag(request, headers.get('ETag'))) {
    headers.delete('Content-Length')
    return new Response(null, { status: 304, headers })
  }
  return new Response(request.method === 'HEAD' ? null : body, { headers })
}

function ecv3Headers(object, cacheControl, length = object.size, offset) {
  const headers = new Headers({
    ...cors,
    'Content-Type': 'application/octet-stream',
    ETag: object.httpEtag,
    'Accept-Ranges': 'bytes',
    'Content-Length': String(length),
    'Cache-Control': cacheControl,
  })
  if (offset !== undefined) headers.set('Content-Range', `bytes ${offset}-${offset + length - 1}/${object.size}`)
  return headers
}

function unsatisfiableRange(request, size) {
  return message(request, 416, 'Range not satisfiable', { 'Content-Range': `bytes */${size}` })
}

function storageUnavailable(request) {
  return message(request, 503, 'Upstream storage unavailable', { 'Retry-After': '1' })
}

function isInvalidRangeError(err) {
  return /\bInvalidRange\b|not satisfiable|\b10039\b/i.test(String(err?.message ?? err))
}

async function readR2WithRetry(read) {
  try {
    return await read()
  } catch (err) {
    if (isInvalidRangeError(err)) throw err
    return await read()
  }
}

function ecv3RangeResponse(body, headers, viaQuery) {
  if (viaQuery) headers.delete('Content-Range')
  return new Response(body, { status: viaQuery ? 200 : 206, headers })
}

async function handleEcv3Head(request, bucket, key, cacheControl, range, viaQuery) {
  const head = await readR2WithRetry(() => bucket.head(key))
  if (!head) return message(request, 404, 'Asset not found')
  if (!range) return sendObject(request, ecv3Headers(head, cacheControl), null)
  const { offset } = range
  if (offset >= head.size) return unsatisfiableRange(request, head.size)
  const available = head.size - offset
  const length = Math.min(range.length ?? available, available)
  return ecv3RangeResponse(null, ecv3Headers(head, cacheControl, length, offset), viaQuery)
}

function ecv3RangeCacheKey(url, { offset, length }) {
  const version = url.searchParams.get('v') ?? ''
  if (length === undefined || length > maxCacheableChunkBytes || (version !== '' && !validVersionParam.test(version))) {
    return null
  }
  const cacheUrl = new URL(url)
  cacheUrl.search = `?v=${encodeURIComponent(version)}&r=${offset}-${length}`
  return new Request(cacheUrl)
}

async function readObjectBytes(object) {
  return new Uint8Array(await new Response(object.body).arrayBuffer())
}

async function putAlignedSlabIntoCache(url, object, cacheControl, slabOffset, slabBytes) {
  const writes = []
  for (let rel = 0; rel < slabBytes.byteLength; rel += ecv3ChunkBytes) {
    const chunkOffset = slabOffset + rel
    const slice = slabBytes.subarray(rel, Math.min(rel + ecv3ChunkBytes, slabBytes.byteLength))
    const ck = ecv3RangeCacheKey(url, { offset: chunkOffset, length: ecv3ChunkBytes })
    if (!ck) continue
    const headers = ecv3Headers(object, cacheControl, slice.byteLength, chunkOffset)
    writes.push(caches.default.put(ck, new Response(slice, { status: 200, headers })).catch(() => {}))
  }
  await Promise.all(writes)
}

async function warmChunksFromOffset(url, bucket, key, cacheControl, startOffset, chunkCount) {
  const length = chunkCount * ecv3ChunkBytes
  const object = await readR2WithRetry(() => bucket.get(key, { range: { offset: startOffset, length } }))
  if (!object || !object.body) return
  if (startOffset >= object.size) {
    await object.body.cancel().catch(() => {})
    return
  }
  const bytes = await readObjectBytes(object)
  await putAlignedSlabIntoCache(url, object, cacheControl, startOffset, bytes)
}

async function warmChunk0Followup(url, bucket, key, cacheControl, objectSize) {
  if (objectSize <= ecv3ChunkBytes) return
  const key1 = ecv3RangeCacheKey(url, { offset: ecv3ChunkBytes, length: ecv3ChunkBytes })
  if (key1) {
    const hit1 = await caches.default.match(key1).catch(() => undefined)
    if (hit1) {
      if (hit1.body) await hit1.body.cancel().catch(() => {})
      return
    }
  }
  const remainingChunks = Math.ceil((objectSize - ecv3ChunkBytes) / ecv3ChunkBytes)
  const count = Math.min(ecv3Chunk0WarmChunks, remainingChunks)
  if (count > 0) await warmChunksFromOffset(url, bucket, key, cacheControl, ecv3ChunkBytes, count)
}

function coalesceWarmSpans(indices) {
  const spans = []
  let totalChunks = 0
  for (const idx of indices) {
    const prev = spans[spans.length - 1]
    if (prev && idx <= prev.start + prev.count + ecv3WarmGapChunks) {
      const nextCount = idx - prev.start + 1
      const delta = nextCount - prev.count
      if (totalChunks + delta <= ecv3MaxWarmSpanChunks) {
        prev.count = nextCount
        totalChunks += delta
        continue
      }
    }
    if (spans.length >= ecv3MaxWarmReads || totalChunks + 1 > ecv3MaxWarmSpanChunks) break
    spans.push({ start: idx, count: 1 })
    totalChunks += 1
  }
  return spans
}

async function warmChunkIndices(url, bucket, key, cacheControl, chunks) {
  const checks = await Promise.all(
    chunks.map(async idx => {
      const ck = ecv3RangeCacheKey(url, { offset: idx * ecv3ChunkBytes, length: ecv3ChunkBytes })
      if (!ck) return null
      const hit = await caches.default.match(ck).catch(() => undefined)
      if (hit) {
        if (hit.body) await hit.body.cancel().catch(() => {})
        return null
      }
      return idx
    }),
  )
  const missing = checks.filter(idx => idx !== null)
  if (missing.length === 0) return
  const spans = coalesceWarmSpans(missing)
  await Promise.all(
    spans.map(span =>
      warmChunksFromOffset(url, bucket, key, cacheControl, span.start * ecv3ChunkBytes, span.count).catch(() => {}),
    ),
  )
}

async function fetchEcv3RangeObject(request, bucket, key, range, requestedOffset) {
  try {
    const object = await readR2WithRetry(() => bucket.get(key, { range }))
    if (!object) return { error: message(request, 404, 'Asset not found') }
    return { object }
  } catch {
    const head = await readR2WithRetry(() => bucket.head(key))
    if (!head) return { error: message(request, 404, 'Asset not found') }
    if (requestedOffset >= head.size) return { error: unsatisfiableRange(request, head.size) }
    return { error: storageUnavailable(request) }
  }
}

async function handleEcv3SlabMiss(request, bucket, key, url, context, { range, viaQuery, cacheControl }) {
  const slabBytes = ecv3SlabChunks * ecv3ChunkBytes
  const slabOffset = Math.floor(range.offset / slabBytes) * slabBytes
  const { object, error } = await fetchEcv3RangeObject(
    request,
    bucket,
    key,
    { offset: slabOffset, length: slabBytes },
    range.offset,
  )
  if (error) return error
  if (range.offset >= object.size) {
    if (object.body) context.waitUntil(object.body.cancel().catch(() => {}))
    return unsatisfiableRange(request, object.size)
  }
  const bytes = await readObjectBytes(object)
  const rel = range.offset - slabOffset
  if (rel < 0 || rel >= bytes.byteLength) return unsatisfiableRange(request, object.size)
  const slice = bytes.subarray(rel, Math.min(rel + ecv3ChunkBytes, bytes.byteLength))
  const headers = ecv3Headers(object, cacheControl, slice.byteLength, range.offset)
  headers.set('Cache-Status', 'EarthConnect; fwd=miss')
  context.waitUntil(putAlignedSlabIntoCache(url, object, cacheControl, slabOffset, bytes).catch(() => {}))
  return ecv3RangeResponse(slice, headers, viaQuery)
}

async function matchCachedRange(cacheKey, cacheControl, viaQuery) {
  if (!cacheKey) return null
  const cached = await caches.default.match(cacheKey).catch(() => undefined)
  if (!cached) return null
  const headers = new Headers(cached.headers)
  headers.set('Cache-Control', cacheControl)
  headers.set('Cache-Status', 'EarthConnect; hit')
  return ecv3RangeResponse(cached.body, headers, viaQuery)
}

async function handleEcv3Range(
  request,
  bucket,
  key,
  url,
  context,
  { range, viaQuery, cacheControl, cacheKey, allowSlab },
) {
  const hit = await matchCachedRange(cacheKey, cacheControl, viaQuery)
  if (hit) return hit
  const isAlignedChunk =
    allowSlab && cacheKey !== null && range.length === ecv3ChunkBytes && range.offset % ecv3ChunkBytes === 0
  if (isAlignedChunk && range.offset > 0) {
    return handleEcv3SlabMiss(request, bucket, key, url, context, { range, viaQuery, cacheControl })
  }
  const { object, error } = await fetchEcv3RangeObject(request, bucket, key, range, range.offset)
  if (error) return error
  const offset = object.range?.offset ?? 0
  const length = object.range?.length ?? Math.max(0, object.size - offset)
  if (offset >= object.size || length <= 0) {
    if (object.body) context.waitUntil(object.body.cancel().catch(() => {}))
    return unsatisfiableRange(request, object.size)
  }
  const headers = ecv3Headers(object, cacheControl, length, offset)
  if (!cacheKey) return ecv3RangeResponse(object.body, headers, viaQuery)

  const [clientStream, cacheStream] = object.body.tee()
  context.waitUntil(caches.default.put(cacheKey, new Response(cacheStream, { status: 200, headers })).catch(() => {}))
  if (isAlignedChunk && offset === 0) {
    context.waitUntil(warmChunk0Followup(url, bucket, key, cacheControl, object.size).catch(() => {}))
  }
  headers.set('Cache-Status', 'EarthConnect; fwd=miss')
  return ecv3RangeResponse(clientStream, headers, viaQuery)
}

async function handleEcv3Full(request, bucket, key, cacheControl) {
  const object = await readR2WithRetry(() => bucket.get(key))
  if (!object) return message(request, 404, 'Asset not found')
  return sendObject(request, ecv3Headers(object, cacheControl), object.body)
}

function handleEcv3(request, bucket, key, url, context, allowSlab) {
  const cacheControl = url.searchParams.has('v') ? 'public, max-age=31536000, immutable' : 'public, max-age=3600'
  const warmParam = allowSlab ? url.searchParams.get('warm') : null
  if (warmParam !== null) {
    if (request.method !== 'GET') return message(request, 405, 'Method not allowed', { Allow: 'GET, OPTIONS' })
    const chunks = parseWarmChunks(warmParam)
    if (chunks === 'invalid') return message(request, 400, 'Invalid warm chunks')
    context.waitUntil(warmChunkIndices(url, bucket, key, cacheControl, chunks).catch(() => {}))
    return new Response(null, { status: 204, headers: { ...cors, 'Cache-Control': 'no-store' } })
  }
  const rangeHeader = request.headers.get('Range')
  const queryRange = url.searchParams.get('r')
  // A distinct URL and 200 response avoid Chromium's per-URL cache writer lock
  // on 206 Partial Content and avoid a CORS preflight.
  const viaQuery = !rangeHeader && queryRange !== null
  const range = viaQuery ? parseQueryRange(queryRange) : parseByteRange(rangeHeader)
  if (range === 'invalid') return message(request, 416, 'Invalid range')
  if (request.method === 'HEAD') return handleEcv3Head(request, bucket, key, cacheControl, range, viaQuery)
  if (!range) return handleEcv3Full(request, bucket, key, cacheControl)
  return handleEcv3Range(request, bucket, key, url, context, {
    range,
    viaQuery,
    cacheControl,
    cacheKey: ecv3RangeCacheKey(url, range),
    allowSlab,
  })
}

async function readAssetObject(request, bucket, key) {
  if (request.method === 'HEAD') return readR2WithRetry(() => bucket.head(key))
  if (request.headers.has('If-None-Match')) {
    const head = await readR2WithRetry(() => bucket.head(key))
    if (!head || matchesEtag(request, head.httpEtag)) return head
  }
  return readR2WithRetry(() => bucket.get(key))
}

async function handleAsset(request, bucket, key, url, immutable, context) {
  const headOnly = request.method === 'HEAD'
  // Object identity is determined by its path. Queries cannot fragment the cache.
  url.search = ''
  const cacheKey = new Request(url)
  if (immutable) {
    const cached = await caches.default.match(cacheKey).catch(() => undefined)
    if (cached) {
      const headers = new Headers(cached.headers)
      headers.set('Cache-Status', 'EarthConnect; hit')
      if (cached.body && (request.method === 'HEAD' || matchesEtag(request, headers.get('ETag')))) {
        context.waitUntil(cached.body.cancel().catch(() => {}))
      }
      return sendObject(request, headers, cached.body)
    }
  }

  const object = await readAssetObject(request, bucket, key)
  if (!object) return message(request, 404, 'Asset not found')

  const headers = new Headers(cors)
  object.writeHttpMetadata(headers)
  headers.set('ETag', object.httpEtag)
  headers.set('Content-Length', String(object.size))
  headers.set('Cache-Control', immutable ? 'public, max-age=31536000, immutable' : 'public, max-age=0, must-revalidate')
  if (immutable) headers.set('Cache-Status', 'EarthConnect; fwd=miss')

  const response = sendObject(request, headers, object.body)
  if (response.status === 304 && object.body) {
    context.waitUntil(object.body.cancel().catch(() => {}))
  }
  if (immutable && !headOnly && response.status === 200) {
    context.waitUntil(caches.default.put(cacheKey, response.clone()).catch(() => {}))
  }
  return response
}

export default {
  async fetch(request, env, context) {
    if (request.method === 'OPTIONS') {
      return new Response(null, {
        status: 204,
        headers: {
          ...cors,
          'Access-Control-Allow-Methods': readMethods,
          'Access-Control-Allow-Headers': 'If-None-Match, Range',
          'Access-Control-Max-Age': '86400',
        },
      })
    }
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return message(request, 405, 'Method not allowed', { Allow: readMethods })
    }

    const url = new URL(request.url)
    const key = url.pathname.slice(1)
    const isEcv3 = ecv3Key.test(key)
    const isEcp1 = ecp1Key.test(key)
    const immutable = versionedKey.test(key)
    const isManifest = key === 'manifest.json' || key === 'manifest-v2.json'
    if (!isManifest && !immutable && !isEcv3 && !isEcp1) {
      return message(request, 404, 'Asset not found')
    }

    const bucket = env.EARTH_ASSETS
    try {
      if (isEcv3 || isEcp1) return await handleEcv3(request, bucket, key, url, context, isEcv3)
      return await handleAsset(request, bucket, key, url, immutable, context)
    } catch {
      return storageUnavailable(request)
    }
  },
}
