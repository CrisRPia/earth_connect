import { createDeviceCache } from './gpuCache.ts'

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
}

type SchedulerOptions = {
  now?: () => number
  scheduleIdle?: (fn: () => void) => () => void
  initialUnits?: number
  maxActiveUnits?: number
  maxIdleUnits?: number
  idleWindowMs?: number
}

const DEFAULT_INITIAL_UNITS = 6
const DEFAULT_MAX_ACTIVE_UNITS = 12
const DEFAULT_MAX_IDLE_UNITS = 16
const DEFAULT_IDLE_WINDOW_MS = 48

function defaultScheduleIdle(fn: () => void): () => void {
  if (typeof requestAnimationFrame === 'function' && typeof cancelAnimationFrame === 'function') {
    const id = requestAnimationFrame(fn)
    return () => cancelAnimationFrame(id)
  }
  const id = setTimeout(fn, 16)
  return () => clearTimeout(id)
}

/**
 * Per-GPUDevice two-priority GPU work scheduler with AIMD fence backpressure.
 *
 * Critical swapchain frames submit first and call `notifyFrameSubmitted()`. Background
 * producers (such as ECV3 tile BC7/normal uploads) drain strictly after the render frame
 * in a microtask and never stack a second batch while the previous batch's GPU fence is
 * still in flight. When prior batches clear before the next frame, batch size ramps up
 * toward `maxActiveUnits` (full streaming throughput); if a frame arrives while a batch is
 * still executing on the GPU, that frame gets 100% of the queue and batch size halves.
 */
export class GpuWorkScheduler {
  private readonly device: GPUDevice
  private readonly now: () => number
  private readonly scheduleIdleFn: (fn: () => void) => () => void
  private readonly maxActiveUnits: number
  private readonly maxIdleUnits: number
  private readonly idleWindowMs: number

  private readonly producers = new Set<GpuBackgroundProducer>()
  private producerCursor = 0
  private activeBatchUnits: number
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
    this.maxActiveUnits = Math.max(1, options.maxActiveUnits ?? DEFAULT_MAX_ACTIVE_UNITS)
    this.maxIdleUnits = Math.max(1, options.maxIdleUnits ?? DEFAULT_MAX_IDLE_UNITS)
    this.idleWindowMs = options.idleWindowMs ?? DEFAULT_IDLE_WINDOW_MS
    this.activeBatchUnits = Math.max(1, Math.min(this.maxActiveUnits, options.initialUnits ?? DEFAULT_INITIAL_UNITS))
    void device.lost?.then(() => this.dispose())
  }

  get batchCapacity() {
    return Math.max(this.maxActiveUnits, this.maxIdleUnits)
  }

  get currentBatchUnits() {
    return this.activeBatchUnits
  }

  register(producer: GpuBackgroundProducer): () => void {
    if (this.disposed) return () => undefined
    this.producers.add(producer)
    return () => {
      this.producers.delete(producer)
      if (!this.hasPendingWork()) this.clearIdleTimer()
    }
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
  notifyFrameSubmitted(submittedAt = this.now()) {
    if (this.disposed) return
    this.lastFrameSubmitAt = submittedAt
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
    this.clearIdleTimer()
    this.producers.clear()
  }

  private clearIdleTimer() {
    if (!this.cancelIdle) return
    this.cancelIdle()
    this.cancelIdle = null
  }

  private scheduleIdleDrain() {
    if (this.cancelIdle || this.disposed) return
    this.cancelIdle = this.scheduleIdleFn(() => {
      this.cancelIdle = null
      if (this.disposed || this.backgroundInFlight || !this.hasPendingWork()) return
      const idle = this.now() - this.lastFrameSubmitAt >= this.idleWindowMs
      this.drain(idle ? 'idle' : 'post-frame')
    })
  }

  private hasPendingWork() {
    for (const producer of this.producers) {
      if (producer.hasWork()) return true
    }
    return false
  }

  private drain(mode: 'post-frame' | 'idle') {
    if (this.disposed || this.backgroundInFlight || !this.hasPendingWork()) return
    const maxUnits = mode === 'idle' ? this.maxIdleUnits : this.activeBatchUnits
    const { submitted, touched, commands } = this.runUnits(maxUnits)
    if (commands) this.device.queue.submit([commands])
    for (const producer of touched) producer.onBatchComplete?.()

    if (submitted === 0) {
      if (this.hasPendingWork()) this.scheduleIdleDrain()
      return
    }
    this.awaitBatchFence(mode)
  }

  private runUnits(maxUnits: number) {
    const list = Array.from(this.producers)
    const touched = new Set<GpuBackgroundProducer>()
    let submitted = 0
    let encoder: GPUCommandEncoder | undefined
    const getEncoder = () => (encoder ??= this.device.createCommandEncoder({ label: 'Background GPU upload batch' }))
    while (submitted < maxUnits && list.length > 0) {
      if (!this.runNextProducerUnit(list, touched, { unitIndex: submitted, getEncoder })) break
      submitted++
    }
    return { submitted, touched, commands: submitted > 0 ? encoder?.finish() : undefined }
  }

  private runNextProducerUnit(list: GpuBackgroundProducer[], touched: Set<GpuBackgroundProducer>, batch: GpuWorkBatch) {
    for (let tried = 0; tried < list.length; tried++) {
      const idx = (this.producerCursor + tried) % list.length
      const producer = list[idx]
      if (!producer.hasWork()) continue
      this.producerCursor = (idx + 1) % list.length
      const didSubmit = producer.runUnit(batch)
      touched.add(producer)
      if (didSubmit) return true
    }
    return false
  }

  private awaitBatchFence(mode: 'post-frame' | 'idle') {
    const fence = this.device.queue.onSubmittedWorkDone?.()
    if (!fence) {
      if (mode === 'post-frame') {
        this.activeBatchUnits = Math.min(this.maxActiveUnits, this.activeBatchUnits + 1)
      }
      if (this.hasPendingWork()) this.scheduleIdleDrain()
      return
    }
    this.backgroundInFlight = true
    this.overrunDuringBatch = false
    void fence.then(
      () => this.onBatchFenceDone(mode),
      () => this.onBatchFenceDone(mode),
    )
  }

  private onBatchFenceDone(mode: 'post-frame' | 'idle') {
    const hadOverrun = this.overrunDuringBatch
    this.backgroundInFlight = false
    this.overrunDuringBatch = false
    if (this.disposed) return
    if (mode === 'post-frame' && !hadOverrun) {
      this.activeBatchUnits = Math.min(this.maxActiveUnits, this.activeBatchUnits + 1)
    }
    if (this.hasPendingWork()) this.scheduleIdleDrain()
  }
}

export const getGpuWorkScheduler = createDeviceCache(device => new GpuWorkScheduler(device))
