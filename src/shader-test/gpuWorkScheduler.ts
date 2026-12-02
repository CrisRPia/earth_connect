import {
  acquireGpuFrameGuard,
  GUARDED_GPU_SLICE_BUDGET_MS,
  isGpuFrameGuarded,
  subscribeGpuFrameGuard,
  waitForGpuFrameYield,
} from '../earth-score/gpuFrameGuard.ts'
import { createDeviceCache } from './gpuCache.ts'

export { acquireGpuFrameGuard, GUARDED_GPU_SLICE_BUDGET_MS, isGpuFrameGuarded, waitForGpuFrameYield }

export type GpuJobPriority = 'interactive' | 'streaming' | 'boot'

const PRIORITY_ORDER: readonly GpuJobPriority[] = ['interactive', 'streaming', 'boot']

export type GpuWorkBatch = {
  /** A distinct staging index from 0 to batchCapacity - 1 for each successful unit. */
  readonly unitIndex: number
  getEncoder: () => GPUCommandEncoder
}

export type GpuBackgroundProducer = {
  /** Return true when at least one background GPU unit is ready to submit. */
  hasWork: () => boolean
  /** Record or submit one background GPU work unit and report whether it succeeded. */
  runUnit: (batch: GpuWorkBatch) => boolean
  /** Optional hook called once after a drained batch completes (e.g. coalesce page-table flushes). */
  onBatchComplete?: () => void
  /** Optional hook called once the submitted batch's GPU fence resolves (or rejects). */
  onBatchFence?: (error?: unknown) => void
}

export type GpuSlicedJob = {
  /** Relative scheduling priority (`interactive` > `streaming` > `boot`). Defaults to `'boot'`. */
  priority?: GpuJobPriority
  /** Number of discrete units (`0 .. count - 1`) to schedule. */
  count: number
  /** Abort signal checked before each unit and while waiting for GPU completion. */
  signal?: AbortSignal
  /**
   * Encode unit `index` into `batch.getEncoder()`.
   * Return `false` if the unit was skipped and did not consume GPU work.
   */
  run: (index: number, batch: GpuWorkBatch) => boolean | void
  /** Optional callback invoked after each submitted batch that included this job. */
  onBatchComplete?: () => void
  /** Wait for the GPU queue fence after the final unit is submitted. Defaults to `true`. */
  awaitFinalFence?: boolean
}

type SchedulerOptions = {
  now?: () => number
  scheduleIdle?: (fn: () => void) => () => void
  scheduleGuarded?: (fn: () => void) => () => void
  initialUnits?: number
  maxActiveUnits?: number
  maxIdleUnits?: number
  initialGuardedUnits?: number
  maxGuardedUnits?: number
  guardedSliceBudgetMs?: number
  idleWindowMs?: number
}

type DrainMode = 'post-frame' | 'guarded' | 'idle'

const DEFAULT_INITIAL_UNITS = 1
const DEFAULT_MAX_ACTIVE_UNITS = 3
const DEFAULT_MAX_IDLE_UNITS = 4
const DEFAULT_INITIAL_GUARDED_UNITS = 2
const DEFAULT_MAX_GUARDED_UNITS = 4
const DEFAULT_IDLE_WINDOW_MS = 250
const POST_FRAME_RAMP_MS = 10
const POST_FRAME_BACKOFF_MS = 13.5

function defaultScheduleIdle(fn: () => void): () => void {
  if (typeof requestAnimationFrame === 'function' && typeof cancelAnimationFrame === 'function') {
    const id = requestAnimationFrame(fn)
    return () => cancelAnimationFrame(id)
  }
  const id = setTimeout(fn, 16)
  return () => clearTimeout(id)
}

function defaultScheduleGuarded(fn: () => void): () => void {
  const id = setTimeout(fn, 0)
  return () => clearTimeout(id)
}

function abortReason(signal?: AbortSignal): unknown {
  return signal?.reason ?? new DOMException('Aborted', 'AbortError')
}

/**
 * Per-GPUDevice cooperative GPU work scheduler with priority tiers, AIMD fence backpressure,
 * and cross-device frame-guard pacing.
 *
 * Critical swapchain frames submit first and call `notifyFrameSubmitted()`. Background
 * producers (ECV3 tile uploads, sliced BC7 transcodes, etc.) drain strictly after the render
 * frame (or on a paced frame boundary while a global frame guard such as ConstellationLogo is
 * active) and never stack a second batch while the previous batch's GPU fence is in flight.
 */
export class GpuWorkScheduler {
  private readonly device: GPUDevice
  private readonly now: () => number
  private readonly scheduleIdleFn: (fn: () => void) => () => void
  private readonly scheduleGuardedFn: (fn: () => void) => () => void
  private readonly maxActiveUnits: number
  private readonly maxIdleUnits: number
  private readonly maxGuardedUnits: number
  private readonly guardedSliceBudgetMs: number
  private readonly idleWindowMs: number

  private readonly producerBuckets = new Map<GpuJobPriority, Set<GpuBackgroundProducer>>(
    PRIORITY_ORDER.map(priority => [priority, new Set()]),
  )
  private readonly producerCursors = new Map<GpuJobPriority, number>(PRIORITY_ORDER.map(priority => [priority, 0]))
  private readonly activeJobRejectors = new Set<(error: Error) => void>()
  private readonly unsubscribeGuard: () => void

  private activeBatchUnits: number
  private guardedBatchUnits: number
  private frameMoving = false
  private lastFrameSubmitAt = -Infinity
  private backgroundInFlight = false
  private overrunDuringBatch = false
  private postFrameQueued = false
  private cancelIdle: (() => void) | null = null
  private disposed = false

  constructor(device: GPUDevice, options: SchedulerOptions = {}) {
    this.device = device
    this.now = options.now ?? (() => performance.now())
    this.scheduleIdleFn = options.scheduleIdle ?? defaultScheduleIdle
    this.scheduleGuardedFn = options.scheduleGuarded ?? options.scheduleIdle ?? defaultScheduleGuarded
    this.maxActiveUnits = Math.max(
      1,
      options.maxActiveUnits ?? Math.max(DEFAULT_MAX_ACTIVE_UNITS, options.initialUnits ?? 0),
    )
    this.maxIdleUnits = Math.max(1, options.maxIdleUnits ?? DEFAULT_MAX_IDLE_UNITS)
    this.maxGuardedUnits = Math.max(
      1,
      Math.min(this.maxActiveUnits, options.maxGuardedUnits ?? DEFAULT_MAX_GUARDED_UNITS),
    )
    this.guardedSliceBudgetMs = Math.max(1, options.guardedSliceBudgetMs ?? GUARDED_GPU_SLICE_BUDGET_MS)
    this.idleWindowMs = options.idleWindowMs ?? DEFAULT_IDLE_WINDOW_MS
    this.activeBatchUnits = Math.max(1, Math.min(this.maxActiveUnits, options.initialUnits ?? DEFAULT_INITIAL_UNITS))
    this.guardedBatchUnits = Math.max(
      1,
      Math.min(this.maxGuardedUnits, options.initialGuardedUnits ?? DEFAULT_INITIAL_GUARDED_UNITS),
    )
    this.unsubscribeGuard = subscribeGpuFrameGuard(guarded => this.onFrameGuardChanged(guarded))
    void device.lost?.then(() => this.dispose())
  }

  get batchCapacity() {
    return Math.max(this.maxActiveUnits, this.maxIdleUnits)
  }

  get currentBatchUnits() {
    return this.activeBatchUnits
  }

  get currentGuardedBatchUnits() {
    return this.guardedBatchUnits
  }

  /** True while a global frame guard (e.g. loading splash) or recent main-device frame is active. */
  isFrameActive(now = this.now()): boolean {
    return isGpuFrameGuarded() || now - this.lastFrameSubmitAt < this.idleWindowMs
  }

  /** Return a guarded slice budget when a foreground animation is active, else `unconstrainedMs`. */
  sliceBudgetMs(unconstrainedMs: number, now = this.now()): number {
    return this.isFrameActive(now) ? Math.min(unconstrainedMs, this.guardedSliceBudgetMs) : unconstrainedMs
  }

  /** Yield one animation frame between variable-cost GPU bursts when a foreground frame is active. */
  yieldBetweenSlices(signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) return Promise.reject(abortReason(signal))
    if (!this.isFrameActive()) return Promise.resolve()
    return waitForGpuFrameYield(signal)
  }

  register(producer: GpuBackgroundProducer, options?: { priority?: GpuJobPriority }): () => void {
    if (this.disposed) return () => undefined
    const priority = options?.priority ?? 'streaming'
    const bucket = this.producerBuckets.get(priority)
    if (!bucket) return () => undefined
    bucket.add(producer)
    return () => {
      bucket.delete(producer)
      if (!this.hasPendingWork()) this.clearIdleTimer()
    }
  }

  /**
   * Run a finite sliced GPU job through this device's cooperative scheduler.
   * Automatically shares command encoders, respects priority tiers, adapts batch sizes
   * under active render loops or global frame guards, and aborts cleanly between slices.
   */
  runUnits(job: GpuSlicedJob): Promise<void> {
    if (job.signal?.aborted) return Promise.reject(abortReason(job.signal))
    if (this.disposed) return Promise.reject(new Error('GPU work scheduler was disposed.'))
    if (job.count <= 0) return Promise.resolve()

    const awaitFence = job.awaitFinalFence !== false
    return new Promise<void>((resolve, reject) => {
      let nextIndex = 0
      let settled = false
      let awaitingFinalFence = false
      let unregister: () => void = () => undefined

      const cleanup = () => {
        unregister()
        job.signal?.removeEventListener('abort', onAbort)
        this.activeJobRejectors.delete(fail)
      }
      const succeed = () => {
        if (settled) return
        settled = true
        cleanup()
        resolve()
      }
      const fail = (error: unknown) => {
        if (settled) return
        settled = true
        cleanup()
        reject(error)
      }
      const onAbort = () => fail(abortReason(job.signal))

      job.signal?.addEventListener('abort', onAbort, { once: true })
      this.activeJobRejectors.add(fail)

      const producer: GpuBackgroundProducer = {
        hasWork: () => !settled && nextIndex < job.count,
        runUnit: batch => {
          if (settled) return false
          if (job.signal?.aborted) {
            onAbort()
            return false
          }
          const index = nextIndex++
          try {
            const submitted = job.run(index, batch) !== false
            if (nextIndex >= job.count) {
              unregister()
              if (awaitFence) awaitingFinalFence = true
            }
            return submitted
          } catch (error) {
            fail(error)
            return false
          }
        },
        onBatchComplete: () => {
          if (settled) return
          job.onBatchComplete?.()
          if (nextIndex >= job.count && !awaitFence) succeed()
        },
        onBatchFence: error => {
          if (!awaitingFinalFence || settled) return
          if (error) fail(error)
          else succeed()
        },
      }

      unregister = this.register(producer, { priority: job.priority ?? 'boot' })
      this.requestDrain()
    })
  }

  /** Signal that a background producer has queued work ready to submit. */
  requestDrain() {
    if (this.disposed || !this.hasPendingWork()) return
    if (this.backgroundInFlight || this.postFrameQueued) return
    this.scheduleIdleDrain()
  }

  /**
   * Call immediately after submitting a critical render frame to `device.queue`.
   * Drains background work strictly after the render frame, using GPU queue-fence
   * completion to adapt batch size without being distorted by vsync/IPC latency.
   */
  notifyFrameSubmitted(submittedAt = this.now(), moving = false) {
    if (this.disposed) return
    this.lastFrameSubmitAt = submittedAt
    this.frameMoving = moving
    this.clearIdleTimer()
    if (this.backgroundInFlight) {
      // Previous upload batch is still on the GPU when the next critical frame arrived:
      // give this frame the entire GPU and back off batch size once per in-flight batch.
      if (!this.overrunDuringBatch) {
        this.overrunDuringBatch = true
        this.activeBatchUnits = Math.max(1, Math.floor(this.activeBatchUnits / 2))
      }
      return
    }
    if (!this.hasPendingWork() || this.postFrameQueued) return
    this.postFrameQueued = true
    queueMicrotask(() => {
      this.postFrameQueued = false
      if (!this.disposed) this.drain('post-frame')
    })
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    this.unsubscribeGuard()
    this.clearIdleTimer()
    for (const bucket of this.producerBuckets.values()) bucket.clear()
    const error = new Error('GPU work scheduler was disposed.')
    for (const rejectJob of [...this.activeJobRejectors]) rejectJob(error)
    this.activeJobRejectors.clear()
  }

  private onFrameGuardChanged(guarded: boolean) {
    if (guarded || this.disposed) return
    if (this.backgroundInFlight || this.postFrameQueued || !this.hasPendingWork()) return
    if (this.now() - this.lastFrameSubmitAt < this.idleWindowMs) return
    this.clearIdleTimer()
    this.postFrameQueued = true
    queueMicrotask(() => {
      this.postFrameQueued = false
      if (!this.disposed && !isGpuFrameGuarded()) this.drain('idle')
    })
  }

  private clearIdleTimer() {
    if (!this.cancelIdle) return
    this.cancelIdle()
    this.cancelIdle = null
  }

  private scheduleIdleDrain() {
    if (this.cancelIdle || this.disposed) return
    const schedule = isGpuFrameGuarded() ? this.scheduleGuardedFn : this.scheduleIdleFn
    this.cancelIdle = schedule(() => {
      this.cancelIdle = null
      if (this.disposed || this.backgroundInFlight || !this.hasPendingWork()) return
      if (isGpuFrameGuarded()) {
        this.drain('guarded')
        return
      }
      const idle = this.now() - this.lastFrameSubmitAt >= this.idleWindowMs
      this.drain(idle ? 'idle' : 'post-frame')
    })
  }

  private hasPendingWork() {
    for (const priority of PRIORITY_ORDER) {
      const bucket = this.producerBuckets.get(priority)
      if (!bucket) continue
      for (const producer of bucket) {
        if (producer.hasWork()) return true
      }
    }
    return false
  }

  private budgetForMode(mode: DrainMode): number {
    if (mode === 'idle') return this.maxIdleUnits
    if (mode === 'guarded') return this.guardedBatchUnits
    const base = isGpuFrameGuarded() ? Math.min(this.activeBatchUnits, this.guardedBatchUnits) : this.activeBatchUnits
    return this.frameMoving ? 1 : base
  }

  private drain(mode: DrainMode) {
    if (this.disposed || this.backgroundInFlight || !this.hasPendingWork()) return
    const submittedAt = this.now()
    const { submitted, touched, commands } = this.encodeBatch(this.budgetForMode(mode))
    if (commands) this.device.queue.submit([commands])
    for (const producer of touched) producer.onBatchComplete?.()

    if (submitted === 0) {
      for (const producer of touched) producer.onBatchFence?.()
      if (this.hasPendingWork()) this.scheduleIdleDrain()
      return
    }
    this.awaitBatchFence(mode, submittedAt, touched)
  }

  private encodeBatch(maxUnits: number) {
    const touched = new Set<GpuBackgroundProducer>()
    let submitted = 0
    let encoder: GPUCommandEncoder | undefined
    const getEncoder = () => (encoder ??= this.device.createCommandEncoder({ label: 'Background GPU upload batch' }))
    while (submitted < maxUnits) {
      if (!this.runNextProducerUnit(touched, { unitIndex: submitted, getEncoder })) break
      submitted++
    }
    return { submitted, touched, commands: submitted > 0 ? encoder?.finish() : undefined }
  }

  private runNextProducerUnit(touched: Set<GpuBackgroundProducer>, batch: GpuWorkBatch) {
    for (const priority of PRIORITY_ORDER) {
      const bucket = this.producerBuckets.get(priority)
      if (!bucket || bucket.size === 0) continue
      const list = Array.from(bucket)
      const cursor = this.producerCursors.get(priority) ?? 0
      for (let tried = 0; tried < list.length; tried++) {
        const idx = (cursor + tried) % list.length
        const producer = list[idx]
        if (!producer.hasWork()) continue
        this.producerCursors.set(priority, (idx + 1) % list.length)
        const didSubmit = producer.runUnit(batch)
        touched.add(producer)
        if (didSubmit) return true
      }
    }
    return false
  }

  private awaitBatchFence(mode: DrainMode, submittedAt: number, touched: Set<GpuBackgroundProducer>) {
    const fence = this.device.queue.onSubmittedWorkDone?.()
    if (!fence) {
      this.adaptBatchBudget(mode, submittedAt, false)
      for (const producer of touched) producer.onBatchFence?.()
      if (this.hasPendingWork()) this.scheduleIdleDrain()
      return
    }
    this.backgroundInFlight = true
    this.overrunDuringBatch = false
    void fence.then(
      () => this.onBatchFenceDone(mode, submittedAt, touched),
      error => this.onBatchFenceDone(mode, submittedAt, touched, error),
    )
  }

  private adaptBatchBudget(mode: DrainMode, submittedAt: number, hadOverrun: boolean) {
    const elapsed = Math.max(0, this.now() - submittedAt)
    if (mode === 'post-frame' && !hadOverrun) {
      if (elapsed > POST_FRAME_BACKOFF_MS) {
        this.activeBatchUnits = Math.max(1, this.activeBatchUnits - 1)
      } else if (elapsed <= POST_FRAME_RAMP_MS) {
        this.activeBatchUnits = Math.min(this.maxActiveUnits, this.activeBatchUnits + 1)
      }
    } else if (mode === 'guarded') {
      if (elapsed > this.guardedSliceBudgetMs * 1.5 || hadOverrun) {
        this.guardedBatchUnits = Math.max(1, Math.floor(this.guardedBatchUnits / 2))
      } else if (elapsed <= this.guardedSliceBudgetMs) {
        this.guardedBatchUnits = Math.min(this.maxGuardedUnits, this.guardedBatchUnits + 1)
      }
    }
  }

  private onBatchFenceDone(mode: DrainMode, submittedAt: number, touched: Set<GpuBackgroundProducer>, error?: unknown) {
    const hadOverrun = this.overrunDuringBatch
    this.backgroundInFlight = false
    this.overrunDuringBatch = false
    if (this.disposed) return
    this.adaptBatchBudget(mode, submittedAt, hadOverrun)
    for (const producer of touched) producer.onBatchFence?.(error)
    if (this.hasPendingWork()) this.scheduleIdleDrain()
  }
}

export const getGpuWorkScheduler = createDeviceCache(device => new GpuWorkScheduler(device))
