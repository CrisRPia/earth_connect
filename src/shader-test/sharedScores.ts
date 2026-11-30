import { raceAbort } from '../earth-score/abort.ts'
import type { ScoreTextures } from './computed-scores.ts'
import { createDeviceCache } from './gpuCache.ts'
import type { ScoreDistribution } from './score-style.ts'
import type { ComputedSource } from './surfaceTypes.ts'

function destroyTextures(textures: ScoreTextures) {
  textures.lookup.destroy()
  for (const bank of textures.banks) bank.destroy()
}

export type SharedScoreData = {
  readonly textures: ScoreTextures
  readonly computed: ComputedSource
  readonly distribution: ScoreDistribution
  readonly entries: number
  readonly bytes: number
}

export type SharedScoreLease = {
  readonly device: GPUDevice
  readonly data: SharedScoreData
  release: () => void
}

export function ownComputedScore(device: GPUDevice, data: SharedScoreData): SharedScoreLease {
  let released = false
  return {
    device,
    data,
    release() {
      if (released) return
      released = true
      destroyTextures(data.textures)
    },
  }
}

type SharedScoreEntry = {
  readonly key: string
  readonly controller: AbortController
  readonly ready: Promise<SharedScoreData>
  refs: number
  data?: SharedScoreData
  disposed: boolean
}

type DeviceSharedScoreCache = {
  entries: Map<string, SharedScoreEntry>
  lost: boolean
}

const getDeviceSharedScores = createDeviceCache<DeviceSharedScoreCache>(device => {
  const cache: DeviceSharedScoreCache = { entries: new Map(), lost: false }
  void device.lost?.then(() => {
    cache.lost = true
    for (const entry of cache.entries.values()) {
      entry.disposed = true
      entry.controller.abort()
    }
    cache.entries.clear()
  })
  return cache
})

function disposeEntry(cache: DeviceSharedScoreCache, entry: SharedScoreEntry) {
  if (entry.disposed) return
  entry.disposed = true
  if (cache.entries.get(entry.key) === entry) cache.entries.delete(entry.key)
  entry.controller.abort()
  if (entry.data) {
    destroyTextures(entry.data.textures)
    entry.data = undefined
  }
}

function createSharedEntry(
  cache: DeviceSharedScoreCache,
  cacheKey: string,
  compute: (signal: AbortSignal) => Promise<SharedScoreData>,
): SharedScoreEntry {
  const controller = new AbortController()
  const entry: SharedScoreEntry = {
    key: cacheKey,
    controller,
    ready: new Promise<SharedScoreData>(() => undefined),
    refs: 0,
    disposed: false,
  }
  const ready = compute(controller.signal).then(
    data => {
      if (entry.disposed || cache.lost || entry.refs <= 0) {
        destroyTextures(data.textures)
        if (cache.entries.get(cacheKey) === entry) cache.entries.delete(cacheKey)
        throw new DOMException('Shared score computation was cancelled.', 'AbortError')
      }
      entry.data = data
      return data
    },
    error => {
      entry.disposed = true
      if (cache.entries.get(cacheKey) === entry) cache.entries.delete(cacheKey)
      throw error
    },
  )
  ;(entry as { ready: Promise<SharedScoreData> }).ready = ready
  void ready.catch(() => undefined)
  cache.entries.set(cacheKey, entry)
  return entry
}

export async function acquireSharedComputedScore({
  device,
  key,
  bankSize,
  bankCount,
  signal,
  compute,
}: {
  device: GPUDevice
  key: string
  bankSize: number
  bankCount: number
  signal?: AbortSignal
  compute: (signal: AbortSignal) => Promise<SharedScoreData>
}): Promise<SharedScoreLease> {
  signal?.throwIfAborted()
  const cache = getDeviceSharedScores(device)
  if (cache.lost) throw new Error('The WebGPU device is no longer available.')
  const cacheKey = `${bankSize}:${bankCount}:${key}`
  let entry = cache.entries.get(cacheKey)
  if (!entry || entry.disposed) entry = createSharedEntry(cache, cacheKey, compute)

  entry.refs++
  let released = false
  const release = () => {
    if (released) return
    released = true
    entry.refs--
    if (entry.refs <= 0) disposeEntry(cache, entry)
  }

  try {
    const data = await raceAbort(entry.ready, signal)
    return { device, data, release }
  } catch (error) {
    release()
    throw error
  }
}
