import type { DBSchema, IDBPDatabase } from 'idb'
import * as v from 'valibot'
import { settleBestEffort } from '../bestEffort.ts'
import { raceAbort } from '../earth-score/abort.ts'
import { openWorkspaceDatabase } from './openWorkspaceDatabase.ts'
import { workspaceAssets, type WorkspaceAssets } from './workspaceAssets.ts'

const manifestUrl = 'https://earth-connect-assets.pages.dev/manifest-v2.json'
const scorePath = 'compute-data/world/manifest.json'
const world = 'compute-data/world/'
const renderPaths = [
  'textures/earth-terrain.bin',
  'textures/moon-terrain.bin',
  'textures/mars-terrain.bin',
  'textures/nasa-deep-star-map.avif',
]
const legacyTilePaths = [
  ...Array.from({ length: 8 }, (_, index) => `textures/earth-tiles-${index}.bin`),
  ...Array.from({ length: 4 }, (_, index) => `textures/moon-tiles-${index}.bin`),
  ...Array.from({ length: 4 }, (_, index) => `textures/mars-tiles-${index}.bin`),
]
const optionalRenderPaths = new Set(['textures/moon-albedo.avif', 'textures/mars-albedo.avif'])
const planetaryPackPaths = new Set(['compute-data/planetary/moon-1km.ecp1', 'compute-data/planetary/mars-1km.ecp1'])
// Legacy CDN releases still list removed basins, pre-baked BC7 textures, superseded August Blue
// Marble (replaced by the unified Sentinel-2 8K orbital texture), WebP base maps (replaced by
// AVIF), and ECVT1 zoom tile packs (replaced by HTTP-streamed ECV3 packs on R2). Ignoring them
// lets pruneCache() reclaim dead blobs.
const ignoredPaths = new Set([
  'data/surface-basins.bin',
  'textures/earth-blue-marble.jpg',
  'textures/nasa-deep-star-map.webp',
  'textures/moon-albedo.webp',
  'textures/mars-albedo.webp',
  'textures/nasa-deep-star-map.bc7',
  'textures/mars-albedo-4096.bc7',
  'textures/moon-albedo-512.bc7',
  ...legacyTilePaths,
])
const hashPattern = /^[a-f0-9]{64}$/
type Asset = { key: string; bytes: number; sha256: string; contentType: string }
type Release = { etag: string | null; files: Record<string, Asset>; bytes: number }
export type DownloadProgress = { downloaded: number; total: number; fallback: boolean }

const objectSchema = v.custom<Record<string, unknown>>(value => Boolean(value) && typeof value === 'object')
const releaseSchema = v.object({
  format: v.literal('earth-connect-assets-v1'),
  assets: objectSchema,
  scoreManifest: v.optional(v.unknown()),
  runtimeFileCount: v.optional(v.unknown()),
  runtimeBytes: v.optional(v.unknown()),
})
const assetBytes = v.pipe(v.number(), v.safeInteger(), v.minValue(1))
const assetHash = v.pipe(v.string(), v.regex(hashPattern))
const scoreAssetSchema = v.object({ key: v.string(), sha256: assetHash, bytes: assetBytes })
const assetMetadataSchema = v.object({
  key: v.optional(v.unknown()),
  sha256: assetHash,
  bytes: assetBytes,
  contentType: v.string(),
})

function parseReleaseAsset(path: string, value: unknown, ignored: boolean): Asset {
  if (
    !ignored &&
    !renderPaths.includes(path) &&
    !optionalRenderPaths.has(path) &&
    !planetaryPackPaths.has(path) &&
    path !== scorePath &&
    !/^compute-data\/world\/chunk-\d+\.zst$/.test(path)
  ) {
    throw new Error(`Unexpected Earth data file ${path}.`)
  }
  if (!v.is(assetMetadataSchema, value)) throw new Error(`Invalid Earth data metadata for ${path}.`)
  const { sha256, bytes, contentType } = value
  const dot = path.lastIndexOf('.')
  const prefix = path.startsWith(world) ? '' : 'assets/'
  const key = `${prefix}${path.slice(0, dot)}-${sha256}${path.slice(dot)}`
  if (value.key !== key) throw new Error(`Invalid Earth data URL for ${path}.`)
  return { key, bytes, sha256, contentType }
}

function parseRelease(value: unknown, etag: string | null): Release {
  if (!v.is(objectSchema, value)) throw new Error('Invalid Earth data release.')
  if (
    !v.is(releaseSchema, value) ||
    !renderPaths.every(path => Object.hasOwn(value.assets, path)) ||
    !Object.hasOwn(value.assets, scorePath)
  ) {
    throw new Error('The Earth data release is missing required files.')
  }
  const { assets, scoreManifest, runtimeFileCount, runtimeBytes } = value
  const files: Record<string, Asset> = Object.create(null)
  const entries = Object.entries(assets)
  let bytes = 0
  let manifestBytes = 0
  for (const [path, item] of entries) {
    const ignored = ignoredPaths.has(path)
    const asset = parseReleaseAsset(path, item, ignored)
    manifestBytes += asset.bytes
    if (!ignored) {
      files[path] = asset
      bytes += asset.bytes
    }
  }
  const score = files[scorePath]
  if (
    !v.is(scoreAssetSchema, scoreManifest) ||
    scoreManifest.key !== score.key ||
    scoreManifest.sha256 !== score.sha256 ||
    scoreManifest.bytes !== score.bytes
  ) {
    throw new Error('The Earth scoring manifest does not match the release.')
  }
  if (entries.length !== runtimeFileCount || manifestBytes !== runtimeBytes || !Number.isSafeInteger(manifestBytes)) {
    throw new Error('The Earth data release has inconsistent file totals.')
  }
  return { etag, files, bytes }
}

interface ReleaseDatabase extends DBSchema {
  files: { key: string; value: Blob }
  releases: { key: string; value: Release }
}

type ReleaseCache = IDBPDatabase<ReleaseDatabase>
type CacheStore = 'files' | 'releases'

function openCache() {
  return openWorkspaceDatabase<ReleaseDatabase>('earth-connect-release-data', db => {
    db.createObjectStore('files')
    db.createObjectStore('releases')
  })
}

async function readCache<Store extends CacheStore>(db: ReleaseCache | undefined, store: Store, key: string) {
  try {
    if (!db) return undefined
    const tx = db.transaction(store)
    const [value] = await Promise.all([tx.store.get(key), tx.done])
    return value
  } catch {
    return undefined
  }
}

async function writeCache<Store extends CacheStore>(
  db: ReleaseCache | undefined,
  store: Store,
  key: string,
  value: ReleaseDatabase[Store]['value'],
) {
  try {
    if (!db) return false
    await db.put(store, value, key)
    return true
  } catch {
    return false
  }
}

async function pruneCache(db: ReleaseCache, release: Release) {
  const keep = new Set(Object.values(release.files).map(asset => asset.sha256))
  try {
    const tx = db.transaction('files', 'readwrite')
    async function prune() {
      for (let cursor = await tx.store.openKeyCursor(); cursor; cursor = await cursor.continue()) {
        if (!keep.has(String(cursor.key))) await tx.store.delete(cursor.key)
      }
    }
    await Promise.all([prune(), tx.done])
  } catch {
    // Cache maintenance is best-effort.
  }
}

async function commitRelease(cache: ReleaseCache | undefined, release: Release, exclusive: boolean) {
  if (!cache || !(await writeCache(cache, 'releases', manifestUrl, release))) return false
  if (exclusive) await pruneCache(cache, release)
  return true
}

async function downloadBytes(asset: Asset, signal: AbortSignal, count: (bytes: number) => void) {
  const lifetime = AbortSignal.any([signal, AbortSignal.timeout(300_000)])
  const response = await fetch(new URL(asset.key, manifestUrl), {
    signal: lifetime,
    cache: 'no-store',
    credentials: 'omit',
  })
  if (!response.ok || !response.body) throw new Error(`${asset.key} returned HTTP ${response.status}.`)
  const bytes = new Uint8Array(asset.bytes)
  const reader = response.body.getReader()
  let received = 0
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      if (received + value.byteLength > bytes.length) throw new Error(`Unexpected size for ${asset.key}.`)
      bytes.set(value, received)
      received += value.byteLength
      count(value.byteLength)
    }
    if (received !== asset.bytes) throw new Error(`Incomplete download for ${asset.key}.`)
  } finally {
    await settleBestEffort(reader.cancel())
    reader.releaseLock()
  }
  lifetime.throwIfAborted()
  return bytes
}

async function verifyAsset(asset: Asset, bytes: Uint8Array<ArrayBuffer>, signal: AbortSignal) {
  signal.throwIfAborted()
  const digest = await crypto.subtle.digest('SHA-256', bytes)
  const hex = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('')
  if (hex !== asset.sha256) throw new Error(`Integrity check failed for ${asset.key}.`)
  signal.throwIfAborted()
  return new Blob([bytes], { type: asset.contentType })
}

function worldChunkIndex(release: Release) {
  const chunks = new Map<string, Asset>()
  for (const [path, asset] of Object.entries(release.files)) {
    if (path.startsWith(world) && path !== scorePath) chunks.set(asset.key, asset)
  }
  return chunks
}

async function validateScoreManifest(blob: Blob, worldFiles: ReadonlyMap<string, Asset>) {
  const score = await new Response(blob).json()
  const remaining = new Map(worldFiles)
  if (
    !Array.isArray(score?.chunks) ||
    score.chunks.length !== remaining.size ||
    score.chunks.length === 0 ||
    !score.chunks.every((chunk: { file?: unknown; compressedBytes?: unknown } | null) => {
      if (typeof chunk?.file !== 'string') return false
      const path = world + chunk.file
      const asset = remaining.get(path)
      if (!asset || asset.bytes !== chunk.compressedBytes) return false
      remaining.delete(path)
      return true
    })
  ) {
    throw new Error('The Earth scoring release is missing world chunks.')
  }
}

function releaseSource(release: Release, lifetime: AbortSignal) {
  const slots = new Map<string, { blob?: Blob; pending?: Promise<Blob>; resolve?: (blob: Blob) => void }>()
  const worldFiles = worldChunkIndex(release)
  for (const [path, asset] of Object.entries(release.files)) {
    if (ignoredPaths.has(path)) continue
    let resolve!: (blob: Blob) => void
    const pending = new Promise<Blob>(ready => {
      resolve = ready
    })
    const slot = { pending, resolve }
    slots.set(path, slot)
    if (worldFiles.has(asset.key)) slots.set(asset.key, slot)
  }
  const localDevUrlCache = import.meta.env.DEV ? new Map<string, Promise<string | undefined>>() : undefined
  const resolveLocalDevTextureUrl = (path: string, signal: AbortSignal) => {
    if (!localDevUrlCache || !path.startsWith('textures/')) return Promise.resolve(undefined)
    let pending = localDevUrlCache.get(path)
    if (!pending) {
      const url = `${import.meta.env.BASE_URL}${path}`
      pending = settleBestEffort(
        fetch(url, { method: 'HEAD', cache: 'no-store' }).then(res => (res.ok ? url : undefined)),
      )
      localDevUrlCache.set(path, pending)
    }
    return raceAbort(pending, signal)
  }
  const assets = workspaceAssets(
    async (path, signal) => {
      lifetime.throwIfAborted()
      const combined = AbortSignal.any([signal, lifetime])
      if (localDevUrlCache && path.startsWith('textures/')) {
        const direct = await resolveLocalDevTextureUrl(path, combined)
        if (direct) {
          const res = await fetch(direct, { signal: combined, cache: 'no-store' })
          if (res.ok) return await res.blob()
        }
      }
      const slot = slots.get(path)
      if (slot?.blob) return slot.blob
      if (!slot?.pending) throw new Error(`Workspace data is missing ${path}.`)
      return raceAbort(slot.pending, combined)
    },
    localDevUrlCache
      ? (path, signal) => resolveLocalDevTextureUrl(path, AbortSignal.any([signal, lifetime]))
      : undefined,
  )
  lifetime.addEventListener(
    'abort',
    () => {
      assets.dispose()
      slots.clear()
    },
    { once: true },
  )
  return {
    assets,
    async publish(path: string, blob: Blob) {
      if (path === scorePath) await validateScoreManifest(blob, worldFiles)
      lifetime.throwIfAborted()
      const slot = slots.get(path)
      if (!slot) throw new Error(`Workspace data is missing ${path}.`)
      slot.blob = blob
      slot.resolve?.(blob)
      slot.pending = undefined
      slot.resolve = undefined
    },
    replaceBlob(path: string, blob: Blob) {
      const slot = slots.get(path)
      if (slot && slot.blob) slot.blob = blob
    },
  }
}

type ReleaseOptions = {
  refresh?: boolean
  onAssets?: (assets: WorkspaceAssets) => void
}

type ReleaseInspection = Awaited<ReturnType<typeof inspectReleaseCache>>

async function inspectReleaseCache(cache: ReleaseCache | undefined, release: Release) {
  const entries = orderedPaths(release.files).map(path => [path, release.files[path]] as const)
  const existing = new Map<string, Blob>()
  if (cache) {
    try {
      const tx = cache.transaction('files')
      await Promise.all([
        ...entries.map(async ([path, asset]) => {
          const blob = await tx.store.get(asset.sha256)
          if (blob instanceof Blob && blob.size === asset.bytes) existing.set(path, blob)
        }),
        tx.done,
      ])
    } catch {
      // Keep any blobs that were read before the transaction failed.
    }
  }
  return { existing, missing: entries.filter(([path]) => !existing.has(path)) }
}

function publishCached(source: ReturnType<typeof releaseSource>, existing: ReadonlyMap<string, Blob>) {
  return Promise.all(Array.from(existing, ([path, blob]) => source.publish(path, blob)))
}

const downloadConcurrency = 8
const verificationBacklog = 6
const writeBacklog = 8

function orderedPaths(files: Record<string, Asset>) {
  // Prioritize the score manifest and terrain/imagery needed immediately.
  // High-resolution zoom tile packs (earth/moon/mars-tiles-*.bin) are fetched lazily
  // per octant/quadrant on demand when the user zooms in, saving ~175 MB upfront.
  const priority = [
    scorePath,
    'textures/nasa-deep-star-map.avif',
    'textures/earth-terrain.bin',
    'textures/moon-albedo.avif',
    'textures/mars-albedo.avif',
    'textures/moon-terrain.bin',
    'textures/mars-terrain.bin',
  ].filter(path => Object.hasOwn(files, path))
  const chunks = Object.keys(files).filter(
    path => !priority.includes(path) && !ignoredPaths.has(path) && !planetaryPackPaths.has(path),
  )
  const planetary = Object.keys(files).filter(path => planetaryPackPaths.has(path))
  return [...priority, ...chunks, ...planetary]
}

function stripIgnoredFiles(release: Release): { release: Release; changed: boolean } {
  let changed = false
  const files: Record<string, Asset> = Object.create(null)
  let bytes = 0
  for (const [path, asset] of Object.entries(release.files)) {
    if (ignoredPaths.has(path)) {
      changed = true
      continue
    }
    files[path] = asset
    bytes += asset.bytes
  }
  return changed ? { release: { etag: release.etag, files, bytes }, changed: true } : { release, changed: false }
}

function sameRelease(a: Release | undefined, b: Release | undefined): boolean {
  if (!a || !b) return a === b
  if (a.etag && b.etag) return a.etag === b.etag
  const aKeys = Object.keys(a.files)
  const bKeys = Object.keys(b.files)
  if (aKeys.length !== bKeys.length) return false
  return aKeys.every(path => {
    const af = a.files[path]
    const bf = b.files[path]
    return Boolean(bf) && af.sha256 === bf.sha256 && af.bytes === bf.bytes && af.key === bf.key
  })
}

function fetchReleaseManifest(signal: AbortSignal, saved?: Release) {
  return fetch(manifestUrl, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(12_000)]),
    cache: 'no-store',
    credentials: 'omit',
    headers: saved?.etag ? { 'If-None-Match': saved.etag } : undefined,
  })
}

async function revalidateInBackground(saved: Release) {
  const controller = new AbortController()
  const { signal } = controller
  try {
    const response = await fetchReleaseManifest(signal, saved)
    if (response.status === 304 || !response.ok) return
    const next = parseRelease(await response.json(), response.headers.get('ETag'))
    if (sameRelease(next, saved)) return
    const update = async (exclusive: boolean) => {
      const cache = await openCache()
      if (!cache) return
      try {
        // Re-check under the release lock so a slower tab never overwrites a newer release.
        const active = await readCache(cache, 'releases', manifestUrl)
        if (!sameRelease(active, saved)) return

        const { existing, missing } = await inspectReleaseCache(cache, next)
        let scoreBlob = existing.get(scorePath)
        let cursor = 0
        let persisted = true
        const workers = Array.from({ length: Math.min(4, missing.length) }, async () => {
          while (!signal.aborted && cursor < missing.length) {
            const [path, asset] = missing[cursor++]
            const bytes = await downloadBytes(asset, signal, () => {})
            const blob = await verifyAsset(asset, bytes, signal)
            if (path === scorePath) scoreBlob = blob
            if (!(await writeCache(cache, 'files', asset.sha256, blob))) persisted = false
          }
        })
        try {
          await Promise.all(workers)
        } catch (error) {
          controller.abort()
          await Promise.allSettled(workers)
          throw error
        }
        if (!scoreBlob) throw new Error('The Earth scoring release is missing its score manifest.')
        await validateScoreManifest(scoreBlob, worldChunkIndex(next))
        if (persisted) await commitRelease(cache, next, exclusive)
      } finally {
        cache.close()
      }
    }
    if (navigator.locks) {
      await navigator.locks.request('earth-connect-release-data', () => update(true))
    } else {
      await update(false)
    }
  } catch {
    // Background revalidation is best-effort; the active saved release stays usable.
  }
}

async function trySavedRelease(
  saved: Release,
  { existing, missing }: ReleaseInspection,
  signal: AbortSignal,
  progress: (state: DownloadProgress) => void,
  onAssets: ReleaseOptions['onAssets'],
) {
  // A complete saved release opens from disk without waiting for revalidation.
  signal.throwIfAborted()
  if (missing.length) return
  const source = releaseSource(saved, signal)
  onAssets?.(source.assets)
  progress({ downloaded: 0, total: 0, fallback: false })
  try {
    await publishCached(source, existing)
    signal.throwIfAborted()
    void revalidateInBackground(saved)
    return { assets: source.assets, saved: true, downloadedBytes: 0 }
  } catch {
    signal.throwIfAborted()
    return undefined
  }
}

async function fetchCurrentRelease(signal: AbortSignal, saved?: Release) {
  try {
    const response = await fetchReleaseManifest(signal, saved)
    if (response.status === 304 && saved) return { release: saved, fallback: false }
    if (!response.ok) throw new Error(`The Earth data manifest returned HTTP ${response.status}.`)
    return { release: parseRelease(await response.json(), response.headers.get('ETag')), fallback: false }
  } catch (error) {
    signal.throwIfAborted()
    if (!saved) throw error
    return { release: saved, fallback: true }
  }
}

type PrepareAssetsOptions = {
  cache: ReleaseCache | undefined
  saved: Release | undefined
  signal: AbortSignal
  progress: (state: DownloadProgress) => void
  onAssets: ReleaseOptions['onAssets']
  exclusive: boolean
  cachedOnly: boolean
  reloading?: boolean
  inspection?: ReleaseInspection
}

async function prepareReleaseAssets(
  current: Release,
  { cache, saved, signal, progress, onAssets, exclusive, cachedOnly, reloading, inspection }: PrepareAssetsOptions,
) {
  const controller = new AbortController()
  const transfer = AbortSignal.any([signal, controller.signal])
  const source = releaseSource(current, transfer)
  const verifications = new Set<Promise<void>>()
  const writes = new Set<Promise<void>>()
  let persisted = true
  onAssets?.(source.assets)
  async function persist(path: string, asset: Asset, blob: Blob) {
    // Bound completed files waiting on IndexedDB without blocking
    // consumers that already received a verified copy.
    while (writes.size >= writeBacklog) await Promise.race(writes)
    transfer.throwIfAborted()
    const write = writeCache(cache, 'files', asset.sha256, blob)
      .then(async stored => {
        if (!stored) {
          persisted = false
          return
        }
        // Replace the RAM-backed Blob with the disk-backed IndexedDB Blob so
        // Chromium's browser process can release downloaded bytes immediately.
        const diskBlob = await readCache(cache, 'files', asset.sha256)
        if (diskBlob instanceof Blob && diskBlob.size === asset.bytes) {
          source.replaceBlob(path, diskBlob)
        }
      })
      .finally(() => writes.delete(write))
    writes.add(write)
  }
  try {
    const { existing, missing } = inspection ?? (await inspectReleaseCache(reloading ? undefined : cache, current))
    transfer.throwIfAborted()
    await publishCached(source, existing)
    transfer.throwIfAborted()
    if (cachedOnly && missing.length)
      throw new Error('The saved Earth data is incomplete. Connect to the internet and retry.')
    const total = missing.reduce((sum, [, asset]) => sum + asset.bytes, 0)
    let downloaded = 0
    progress({ downloaded, total, fallback: cachedOnly })
    let next = 0
    async function worker() {
      while (next < missing.length) {
        transfer.throwIfAborted()
        const [path, asset] = missing[next++]
        const bytes = await downloadBytes(asset, transfer, count => {
          downloaded += count
          progress({ downloaded, total, fallback: cachedOnly })
        })
        // Refill the network slot while verification proceeds. Once the
        // small verification backlog is full, pause until it drains.
        while (verifications.size >= verificationBacklog) await Promise.race(verifications)
        transfer.throwIfAborted()
        const verification = verifyAsset(asset, bytes, transfer)
          .then(async blob => {
            await source.publish(path, blob)
            await persist(path, asset, blob)
          })
          .catch(error => controller.abort(error))
          .finally(() => verifications.delete(verification))
        verifications.add(verification)
      }
    }
    const jobs = Array.from({ length: Math.min(downloadConcurrency, missing.length) }, worker)
    try {
      await Promise.all(jobs)
    } catch (error) {
      controller.abort(error)
      await Promise.allSettled(jobs)
      throw error
    }
    await Promise.all(verifications)
    await Promise.all(writes)
    transfer.throwIfAborted()
    if (persisted && current !== saved) {
      persisted = await commitRelease(cache, current, exclusive)
    }
    transfer.throwIfAborted()
    return { assets: source.assets, saved: persisted, downloadedBytes: total }
  } catch (error) {
    controller.abort(error)
    await Promise.allSettled(verifications)
    await Promise.allSettled(writes)
    throw error
  }
}

async function prepareRelease(
  signal: AbortSignal,
  progress: (state: DownloadProgress) => void,
  exclusive: boolean,
  { refresh, onAssets }: ReleaseOptions,
) {
  const cache = await openCache()
  try {
    signal.throwIfAborted()
    // Leave the previous release on disk until a forced download is committed.
    const rawSaved = refresh ? undefined : await readCache(cache, 'releases', manifestUrl)
    const cleanedSaved = rawSaved ? stripIgnoredFiles(rawSaved) : undefined
    const saved = cleanedSaved?.release
    let inspection: ReleaseInspection | undefined
    if (saved) {
      if (cleanedSaved.changed && exclusive) await commitRelease(cache, saved, exclusive)
      inspection = await inspectReleaseCache(cache, saved)
      const ready = await trySavedRelease(saved, inspection, signal, progress, onAssets)
      if (ready) return ready
    }

    const { release, fallback } = await fetchCurrentRelease(signal, saved)
    const options = { cache, saved, signal, progress, onAssets, exclusive }
    try {
      return await prepareReleaseAssets(release, {
        ...options,
        cachedOnly: fallback,
        reloading: refresh,
        inspection: release === saved ? inspection : undefined,
      })
    } catch (error) {
      signal.throwIfAborted()
      if (!saved || saved === release) throw error
      try {
        return await prepareReleaseAssets(saved, { ...options, cachedOnly: true })
      } catch {
        signal.throwIfAborted()
        throw error
      }
    }
  } finally {
    cache?.close()
  }
}

export async function loadWorkspaceRelease(
  signal: AbortSignal,
  progress: (state: DownloadProgress) => void,
  options: ReleaseOptions = {},
) {
  signal.throwIfAborted()
  let entered = false
  try {
    if (navigator.locks) {
      return await navigator.locks.request('earth-connect-release-data', { signal }, () => {
        entered = true
        return prepareRelease(signal, progress, true, options)
      })
    }
  } catch (error) {
    signal.throwIfAborted()
    if (entered) throw error
    // Some origins expose the API but deny access to a lock.
  }
  return prepareRelease(signal, progress, false, options)
}
