import type { DBSchema, IDBPDatabase } from 'idb'
import { ignoreRejection, settleBestEffort } from '../bestEffort.ts'
import type { PlanetaryShaderMeasurement } from '../earth-score/planetShaderSchema.ts'
import type { BodyId } from '../explorerData.ts'
import { openWorkspaceDatabase } from './openWorkspaceDatabase.ts'

export type CachedPlanetarySample = Readonly<{
  measurements: readonly PlanetaryShaderMeasurement[]
  partial: boolean
  cached: boolean
}>

export type PlanetaryCoordinates = { body: BodyId; latitude: number; longitude: number }
type LoadPoint = (
  body: BodyId,
  latitude: number,
  longitude: number,
  signal: AbortSignal,
) => Promise<CachedPlanetarySample>

export type PersistedPointRecord = {
  key: string
  sample: CachedPlanetarySample
  bytes: number
  score: number
  lastUsed: number
}

export type PlanetaryPointStorage = {
  loadAll(): Promise<PersistedPointRecord[]>
  put(record: PersistedPointRecord): Promise<void>
  delete(key: string): Promise<void>
}

export type PlanetaryPointCacheOptions = {
  maxBytes?: number
  storage?: PlanetaryPointStorage | null
}

const DEFAULT_MAX_BYTES = 1_048_576 // 1 MiB
const HALF_LIFE_MS = 7 * 24 * 60 * 60 * 1000 // 7 days
const DB_NAME = 'earth-connect-planetary-points'
const STORE_NAME = 'points'
const partialLifetime = 8000
// Retain a pending point briefly across the editor's debounce. Cancel its
// consumer immediately and cancel the request itself if no new run needs it.
const reuseWindow = 800

export function coordinatesValid(latitude: number, longitude: number) {
  return (
    Number.isFinite(latitude) && Math.abs(latitude) <= 90 && Number.isFinite(longitude) && Math.abs(longitude) <= 180
  )
}

export function canonicalPoint({ body, latitude, longitude }: PlanetaryCoordinates): PlanetaryCoordinates {
  latitude = Math.fround(latitude) || 0
  longitude = Math.fround(longitude) || 0
  return { body, latitude, longitude: Math.abs(latitude) === 90 ? 0 : longitude === 180 ? -180 : longitude }
}

export function pointKey({ body, latitude, longitude }: PlanetaryCoordinates) {
  return `${body}/${latitude}/${longitude}`
}

export function formatPointCall({ body, latitude, longitude }: PlanetaryCoordinates) {
  const literal = (value: number) => {
    const text = value.toString()
    return /[.e]/.test(text) ? text : `${text}.0`
  }
  return `${body}_point(${literal(latitude)}, ${literal(longitude)})`
}

function compactSample(sample: CachedPlanetarySample): CachedPlanetarySample {
  return {
    partial: sample.partial,
    cached: true,
    measurements: sample.measurements.map(
      (item): PlanetaryShaderMeasurement => ({
        variableId: item.variableId,
        unit: item.unit,
        status: item.status,
        qualityFlags: [...item.qualityFlags],
        decoded: item.decoded,
      }),
    ),
  }
}

function estimateBytes(key: string, sample: CachedPlanetarySample): number {
  try {
    return new TextEncoder().encode(JSON.stringify({ key, sample })).byteLength
  } catch {
    return key.length * 2 + sample.measurements.length * 160
  }
}

function decayedScore(score: number, lastUsed: number, now: number) {
  const age = Math.max(0, now - lastUsed)
  return age === 0 ? score : score * Math.pow(0.5, age / HALF_LIFE_MS)
}

interface PointDatabase extends DBSchema {
  points: { key: string; value: PersistedPointRecord }
}

function createIndexedDbStorage(): PlanetaryPointStorage | null {
  try {
    if (typeof indexedDB === 'undefined') return null
  } catch {
    return null
  }
  let dbPromise: Promise<IDBPDatabase<PointDatabase> | undefined> | undefined
  function openDb() {
    if (!dbPromise) {
      const pending = openWorkspaceDatabase<PointDatabase>(
        DB_NAME,
        db => {
          if (!db.objectStoreNames.contains(STORE_NAME)) db.createObjectStore(STORE_NAME, { keyPath: 'key' })
        },
        {
          blocking: () => {
            if (dbPromise === pending) dbPromise = undefined
          },
          terminated: () => {
            if (dbPromise === pending) dbPromise = undefined
          },
        },
      ).then(db => {
        if (!db && dbPromise === pending) dbPromise = undefined
        return db
      })
      dbPromise = pending
    }
    return dbPromise
  }
  return {
    async loadAll() {
      try {
        const db = await openDb()
        if (!db) return []
        const tx = db.transaction(STORE_NAME)
        const [records] = await Promise.all([tx.store.getAll(), tx.done])
        return Array.isArray(records) ? records : []
      } catch {
        return []
      }
    },
    async put(record) {
      const db = await openDb()
      if (db) await settleBestEffort(db.put(STORE_NAME, record))
    },
    async delete(key) {
      const db = await openDb()
      if (db) await settleBestEffort(db.delete(STORE_NAME, key))
    },
  }
}

type Pending = {
  request: Promise<CachedPlanetarySample>
  controller: AbortController
  consumers: number
  abortTimer?: ReturnType<typeof setTimeout>
}

type CacheEntry = {
  key: string
  sample: CachedPlanetarySample
  expires: number
  bytes: number
  score: number
  lastUsed: number
  persistent: boolean
}

function restoreEntry(record: PersistedPointRecord, now: number): CacheEntry | undefined {
  if (!record || typeof record.key !== 'string' || !record.sample || !Array.isArray(record.sample.measurements)) {
    return undefined
  }
  const { key, sample } = record
  const bytes = typeof record.bytes === 'number' && record.bytes > 0 ? record.bytes : estimateBytes(key, sample)
  const score = typeof record.score === 'number' && Number.isFinite(record.score) && record.score > 0 ? record.score : 1
  const lastUsed = typeof record.lastUsed === 'number' && Number.isFinite(record.lastUsed) ? record.lastUsed : now
  return { key, sample, expires: Infinity, bytes, score, lastUsed, persistent: true }
}

function createCompletedCache(maxBytes: number, storage: PlanetaryPointStorage | null) {
  const completed = new Map<string, CacheEntry>()
  let totalBytes = 0

  function remove(entry: CacheEntry) {
    completed.delete(entry.key)
    totalBytes -= entry.bytes
  }

  function evictIfNeeded(now: number, keepKey?: string) {
    while (totalBytes > maxBytes && completed.size > 1) {
      let victim: CacheEntry | undefined
      let lowest = Infinity
      for (const entry of completed.values()) {
        if (entry.key === keepKey) continue
        const value = decayedScore(entry.score, entry.lastUsed, now)
        if (value < lowest || (value === lowest && victim && entry.lastUsed < victim.lastUsed)) {
          lowest = value
          victim = entry
        }
      }
      if (!victim) break
      remove(victim)
      if (victim.persistent) ignoreRejection(storage?.delete(victim.key))
    }
  }

  function persist({ key, sample, bytes, score, lastUsed, persistent }: CacheEntry) {
    if (persistent) ignoreRejection(storage?.put({ key, sample, bytes, score, lastUsed }))
  }

  return {
    hydrate(records: PersistedPointRecord[]) {
      const now = Date.now()
      for (const record of records) {
        const entry = restoreEntry(record, now)
        if (!entry || completed.has(entry.key)) continue
        completed.set(entry.key, entry)
        totalBytes += entry.bytes
      }
      // Evict across all hydrated records without protecting the last enumerated key.
      evictIfNeeded(now)
    },
    get(key: string, now: number) {
      const entry = completed.get(key)
      if (!entry) return undefined
      if (entry.expires <= now) {
        remove(entry)
        return undefined
      }
      entry.score = decayedScore(entry.score, entry.lastUsed, now) + 1
      entry.lastUsed = now
      persist(entry)
      return entry.sample
    },
    insert(key: string, sample: CachedPlanetarySample, now: number) {
      const refresh = sample.partial || !sample.measurements.some(item => typeof item.decoded === 'number')
      const storedSample = refresh ? sample : compactSample(sample)
      const entry: CacheEntry = {
        key,
        sample: storedSample,
        expires: refresh ? now + partialLifetime : Infinity,
        bytes: estimateBytes(key, storedSample),
        score: 1,
        lastUsed: now,
        persistent: !refresh,
      }
      const existing = completed.get(key)
      if (existing) totalBytes -= existing.bytes
      completed.set(key, entry)
      totalBytes += entry.bytes
      evictIfNeeded(now, key)
      persist(entry)
    },
  }
}

async function consumePoint(active: Pending, signal: AbortSignal, onUnused: () => void) {
  clearTimeout(active.abortTimer)
  active.consumers++
  let abort: () => void = () => {}
  try {
    return await new Promise<CachedPlanetarySample>((resolve, reject) => {
      abort = () => reject(signal.reason)
      signal.addEventListener('abort', abort, { once: true })
      if (signal.aborted) abort()
      void active.request.then(resolve, reject)
    })
  } finally {
    signal.removeEventListener('abort', abort)
    if (--active.consumers === 0) onUnused()
  }
}

export function createPlanetaryPointCache(
  load: LoadPoint,
  lifetime: AbortSignal,
  options: PlanetaryPointCacheOptions = {},
) {
  const storage = options.storage === undefined ? createIndexedDbStorage() : options.storage
  const completed = createCompletedCache(options.maxBytes ?? DEFAULT_MAX_BYTES, storage)
  const pending = new Map<string, Pending>()

  let hydration = storage
    ? settleBestEffort(storage.loadAll().then(completed.hydrate)).finally(() => {
        hydration = undefined
      })
    : undefined

  function startPoint(key: string, point: PlanetaryCoordinates): Pending {
    const controller = new AbortController()
    const requestSignal = AbortSignal.any([controller.signal, lifetime])
    const request = load(point.body, point.latitude, point.longitude, requestSignal)
      .then(sample => {
        requestSignal.throwIfAborted()
        completed.insert(key, sample, Date.now())
        return sample
      })
      .finally(() => {
        const active = pending.get(key)
        if (active?.controller === controller) {
          clearTimeout(active.abortTimer)
          pending.delete(key)
        }
      })
    const entry = { request, controller, consumers: 0 }
    pending.set(key, entry)
    return entry
  }

  return async (reference: PlanetaryCoordinates, signal: AbortSignal): Promise<CachedPlanetarySample> => {
    signal.throwIfAborted()
    lifetime.throwIfAborted()
    if (!coordinatesValid(reference.latitude, reference.longitude)) {
      throw new Error('Enter latitude from −90° to 90° and longitude from −180° to 180°.')
    }
    if (hydration) {
      await hydration
      signal.throwIfAborted()
      lifetime.throwIfAborted()
    }
    const point = canonicalPoint(reference)
    const key = pointKey(point)
    const cached = completed.get(key, Date.now())
    if (cached) return cached

    const active = pending.get(key) ?? startPoint(key, point)
    return consumePoint(active, signal, () => {
      if (pending.get(key) !== active) return
      active.abortTimer = setTimeout(() => {
        pending.delete(key)
        active.controller.abort()
      }, reuseWindow)
    })
  }
}
