import { settleBestEffort } from '../bestEffort.ts'
import { raceAbort } from '../earth-score/abort.ts'
import {
  loadEarthScore,
  type EarthScoreOptions,
  type PackedEarthScore,
  type PlanetaryShaderData,
} from '../earth-score/index.ts'
import { canonicalPoint } from '../earth-score/planetaryCoordinates.ts'
import { createSamplePoint } from '../earthIndexApi.ts'
import { prepareFusedComputedScores } from '../shader-test/computed-scores.ts'
import { ScoreDistribution } from '../shader-test/score-style.ts'
import { acquireSharedComputedScore, ownComputedScore, type SharedScoreLease } from '../shader-test/sharedScores.ts'
import { createSurfaceDevicePool } from '../shader-test/surface-device.ts'
import type { TerrainPackFormat } from '../shader-test/terrain.ts'
import { loadPreparedTerrain, type PreparedTerrain } from '../shader-test/terrain-loader.ts'
import {
  coordinatesValid,
  createPlanetaryPointCache,
  pointKey,
  type PlanetaryCoordinates,
} from './planetaryPointCache.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'

type World = {
  loading: Promise<PackedEarthScore>
  publish: <T>(task: () => Promise<T>) => Promise<T>
}

async function acquireWorldScore(
  device: GPUDevice,
  world: World,
  shaderSource: string,
  config: { bankSize: number; bankCount: number },
  signal?: AbortSignal,
  points?: PlanetaryShaderData,
): Promise<SharedScoreLease> {
  async function compute(computeSignal?: AbortSignal) {
    const earth = await raceAbort(world.loading, computeSignal)
    return world.publish(async () => {
      computeSignal?.throwIfAborted()
      const { textures, histogram, bestAddress, bytes } = await prepareFusedComputedScores(
        device,
        earth,
        shaderSource,
        config,
        { signal: computeSignal, points },
      )
      return {
        textures,
        computed: { layout: earth.layout, bestAddress },
        distribution: new ScoreDistribution(histogram),
        entries: earth.layout.rows,
        bytes,
      }
    })
  }

  // Live samples can change independently of the submitted source.
  if (points) return ownComputedScore(device, await compute(signal))
  return acquireSharedComputedScore({
    device,
    key: shaderSource,
    ...config,
    signal,
    compute,
  })
}

export type TerrainLoader = <F extends TerrainPackFormat>(
  path: string,
  format: F,
  getUrl: (signal: AbortSignal) => Promise<string>,
  signal: AbortSignal,
) => Promise<PreparedTerrain<F>>

export function createEarthWorkspaceResources(
  acquireDevice = createSurfaceDevicePool(),
  lifetime?: AbortSignal,
  assets?: WorkspaceAssets,
) {
  const worlds = new WeakMap<GPUDevice, { world: World; users: number; release: () => void }>()
  const terrains = new Map<string, Promise<PreparedTerrain<TerrainPackFormat>>>()
  const pointLifetime = lifetime ?? new AbortController().signal
  const readPoint = createPlanetaryPointCache(createSamplePoint(assets), pointLifetime)

  function prefetchPoints(points: readonly PlanetaryCoordinates[]) {
    const unique = new Map<string, PlanetaryCoordinates>()
    for (const raw of points) {
      if (!coordinatesValid(raw.latitude, raw.longitude)) continue
      const point = canonicalPoint(raw)
      const key = pointKey(point)
      if (!unique.has(key)) unique.set(key, point)
    }
    if (!unique.size) return
    const items = [...unique.values()]
    let next = 0
    for (let worker = 0; worker < Math.min(4, items.length); worker++) {
      void (async () => {
        while (next < items.length && !pointLifetime.aborted) {
          const point = items[next++]
          await settleBestEffort(readPoint(point, pointLifetime))
        }
      })()
    }
  }

  const acquireTerrain: TerrainLoader = <F extends TerrainPackFormat>(
    path: string,
    format: F,
    getUrl: (signal: AbortSignal) => Promise<string>,
    signal: AbortSignal,
  ): Promise<PreparedTerrain<F>> => {
    signal.throwIfAborted()
    const key = `${format}:${path}`
    let pending = terrains.get(key) as Promise<PreparedTerrain<F>> | undefined
    if (!pending) {
      // Bind shared terrain downloads to the resource owner's lifetime while keeping
      // individual consumer cancellation independent via raceAbort below.
      pending = getUrl(pointLifetime).then(url => loadPreparedTerrain(url, format, pointLifetime))
      terrains.set(key, pending)
      void pending.catch(() => {
        if (terrains.get(key) === pending) terrains.delete(key)
      })
    }
    return raceAbort(pending, signal)
  }

  return {
    acquireDevice,
    acquireTerrain,
    readPoint,
    prefetchPoints,
    acquireWorld(device: GPUDevice, options: Omit<EarthScoreOptions, 'signal'>) {
      let entry = worlds.get(device)
      if (!entry) {
        let publication: Promise<unknown> = Promise.resolve()
        const controller = new AbortController()
        const world: World = {
          loading: loadEarthScore(device, { ...options, signal: controller.signal }),
          publish(task) {
            // Serialize score publications for this dataset.
            const next = publication.then(task)
            publication = settleBestEffort(next)
            return next
          },
        }
        const created = {
          world,
          users: 0,
          release() {
            if (worlds.get(device) === created) worlds.delete(device)
            controller.abort()
          },
        }
        entry = created
        worlds.set(device, created)
        void world.loading.then(
          earth => {
            if (controller.signal.aborted) earth.destroy()
            else controller.signal.addEventListener('abort', () => earth.destroy(), { once: true })
          },
          () => {
            if (worlds.get(device) === created) worlds.delete(device)
          },
        )
      }
      const active = entry
      active.users++
      let released = false
      return {
        ...active.world,
        device,
        acquireScore(
          shaderSource: string,
          config: { bankSize: number; bankCount: number },
          signal?: AbortSignal,
          points?: PlanetaryShaderData,
        ): Promise<SharedScoreLease> {
          return acquireWorldScore(device, active.world, shaderSource, config, signal, points)
        },
        release() {
          if (released) return
          released = true
          if (!--active.users) active.release()
        },
      }
    },
  }
}

export type EarthWorkspaceResources = ReturnType<typeof createEarthWorkspaceResources>
