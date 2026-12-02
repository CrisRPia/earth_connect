import { raceAbort } from '../earth-score/abort.ts'
import { canonicalPoint } from '../earth-score/planetaryCoordinates.ts'
import type { PlanetaryShaderMeasurement } from '../earth-score/planetShaderSchema.ts'
import type { BodyId } from '../explorerData.ts'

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

export type PlanetaryPointCacheOptions = {
  maxEntries?: number
}

const DEFAULT_MAX_ENTRIES = 256
const LEGACY_DB_NAME = 'earth-connect-planetary-points'
const partialLifetime = 8000
// Retain a pending point briefly across the editor's debounce. Cancel its
// consumer immediately and cancel the request itself if no new run needs it.
const reuseWindow = 800

let legacyDbCleaned = false

function cleanupLegacyPointDb() {
  if (legacyDbCleaned || typeof indexedDB === 'undefined') return
  legacyDbCleaned = true
  try {
    indexedDB.deleteDatabase(LEGACY_DB_NAME)
  } catch {
    // Best-effort cleanup of superseded point cache DB.
  }
}

export function coordinatesValid(latitude: number, longitude: number) {
  return (
    Number.isFinite(latitude) && Math.abs(latitude) <= 90 && Number.isFinite(longitude) && Math.abs(longitude) <= 180
  )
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

type Pending = {
  request: Promise<CachedPlanetarySample>
  controller: AbortController
  consumers: number
  abortTimer?: ReturnType<typeof setTimeout>
}

type CacheEntry = {
  sample: CachedPlanetarySample
  expires: number
}

async function consumePoint(active: Pending, signal: AbortSignal, onUnused: () => void) {
  clearTimeout(active.abortTimer)
  active.consumers++
  try {
    return await raceAbort(active.request, signal)
  } finally {
    if (--active.consumers === 0) onUnused()
  }
}

export function createPlanetaryPointCache(
  load: LoadPoint,
  lifetime: AbortSignal,
  options: PlanetaryPointCacheOptions = {},
) {
  cleanupLegacyPointDb()
  const maxEntries = Math.max(1, options.maxEntries ?? DEFAULT_MAX_ENTRIES)
  const completed = new Map<string, CacheEntry>()
  const pending = new Map<string, Pending>()

  function getCached(key: string, now: number) {
    const entry = completed.get(key)
    if (!entry) return undefined
    if (entry.expires <= now) {
      completed.delete(key)
      return undefined
    }
    // Refresh insertion order for LRU eviction.
    completed.delete(key)
    completed.set(key, entry)
    return entry.sample
  }

  function insertCached(key: string, sample: CachedPlanetarySample, now: number) {
    const refresh = sample.partial || !sample.measurements.some(item => typeof item.decoded === 'number')
    completed.delete(key)
    completed.set(key, { sample, expires: refresh ? now + partialLifetime : Infinity })
    while (completed.size > maxEntries) {
      const oldest = completed.keys().next().value
      if (oldest === undefined) break
      completed.delete(oldest)
    }
  }

  function startPoint(key: string, point: PlanetaryCoordinates): Pending {
    const controller = new AbortController()
    const requestSignal = AbortSignal.any([controller.signal, lifetime])
    const request = load(point.body, point.latitude, point.longitude, requestSignal)
      .then(sample => {
        requestSignal.throwIfAborted()
        insertCached(key, sample, Date.now())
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
    const point = canonicalPoint(reference)
    const key = pointKey(point)
    const cached = getCached(key, Date.now())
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
