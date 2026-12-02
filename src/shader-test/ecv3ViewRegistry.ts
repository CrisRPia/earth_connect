import type { Ecv3BodyState, Ecv3TileJob, Ecv3ViewMotion, Ecv3ViewSnapshot } from './ecv3TileTypes.ts'
import type { TileVec3 } from './virtual-tiles.ts'

export const DEFAULT_ECV3_VIEW_ID = Symbol('default-ecv3-view')
const VIEW_STALE_MS = 30_000

export function trackEcv3ViewMotion<B extends string>(
  view: Ecv3ViewState<B>,
  state: Ecv3BodyState,
  eye: TileVec3,
  mpp: number,
): Ecv3ViewMotion {
  const prevEye = view.lastEye
  const prevMpp = view.lastMpp
  const dx = prevEye ? eye[0] - prevEye[0] : 0
  const dy = prevEye ? eye[1] - prevEye[1] : 0
  const dz = prevEye ? eye[2] - prevEye[2] : 0
  const panSpeed = Math.hypot(dx, dy, dz)
  const zoomRatio = Number.isFinite(prevMpp) && mpp > 0 ? prevMpp / mpp : 1
  const moved = prevEye === null || panSpeed > 1e-4 || Math.abs(zoomRatio - 1) > 0.015
  view.lastEye = [eye[0], eye[1], eye[2]]
  view.lastMpp = mpp
  state.lastEye = view.lastEye
  state.lastMpp = mpp
  return { dx, dy, dz, panSpeed, zoomRatio, moved, prevMpp }
}

export type Ecv3ViewState<B extends string> = {
  lastView: Ecv3ViewSnapshot<B> | null
  dirty: boolean
  lastEye: [number, number, number] | null
  lastMpp: number
  body: B | null
  maxLevel: number
  demand: Set<string>
  jobs: Ecv3TileJob<B>[]
  lastSeenMs: number
}

export type MergedEcv3Views<B extends string> = {
  maxLevels: Record<B, number>
  demand: Set<string>
  jobs: Ecv3TileJob<B>[]
}

/**
 * Tracks independent per-viewport ECV3 view snapshots, motion state, and tile demand
 * so multiple open preview panes share one GPU tile pool without clobbering or aborting
 * each other's active tile requests.
 */
export class Ecv3ViewRegistry<B extends string> {
  private readonly views = new Map<unknown, Ecv3ViewState<B>>()

  get size() {
    return this.views.size
  }

  get(viewId: unknown, now: number): Ecv3ViewState<B> {
    let view = this.views.get(viewId)
    if (!view) {
      view = {
        lastView: null,
        dirty: true,
        lastEye: null,
        lastMpp: Infinity,
        body: null,
        maxLevel: 0,
        demand: new Set(),
        jobs: [],
        lastSeenMs: now,
      }
      this.views.set(viewId, view)
    } else {
      view.lastSeenMs = now
    }
    return view
  }

  invalidateAll() {
    for (const view of this.views.values()) view.dirty = true
  }

  clearAll() {
    this.views.clear()
  }

  remove(viewId: unknown): boolean {
    return this.views.delete(viewId)
  }

  pruneStale(now: number, keepViewId?: unknown) {
    if (this.views.size <= 1) return
    for (const [id, view] of this.views) {
      if (id !== keepViewId && now - view.lastSeenMs > VIEW_STALE_MS) {
        this.views.delete(id)
      }
    }
  }

  merge(bodies: readonly B[]): MergedEcv3Views<B> {
    const maxLevels = Object.create(null) as Record<B, number>
    for (const body of bodies) maxLevels[body] = 0

    if (this.views.size === 0) {
      return { maxLevels, demand: new Set(), jobs: [] }
    }

    if (this.views.size === 1) {
      const only = this.views.values().next().value as Ecv3ViewState<B>
      if (only.body) maxLevels[only.body] = only.maxLevel
      return { maxLevels, demand: only.demand, jobs: only.jobs }
    }

    const demand = new Set<string>()
    const jobByKey = new Map<string, Ecv3TileJob<B>>()
    for (const view of this.views.values()) {
      if (view.body && view.maxLevel > maxLevels[view.body]) {
        maxLevels[view.body] = view.maxLevel
      }
      for (const key of view.demand) demand.add(key)
      for (const job of view.jobs) {
        const fullKey = `${job.body}:${job.key}`
        const prev = jobByKey.get(fullKey)
        if (!prev || job.priority < prev.priority) jobByKey.set(fullKey, job)
      }
    }
    const jobs = Array.from(jobByKey.values())
    if (jobs.length > 1) jobs.sort((a, b) => a.priority - b.priority)
    return { maxLevels, demand, jobs }
  }
}
