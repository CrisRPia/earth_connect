export type DeferredHandle<P> = {
  /** Return the compiled pipeline if ready; otherwise compile synchronously once. */
  get: () => P
  /** Return the compiled pipeline if ready without stalling; promotes it to the priority queue if pending. */
  peek: () => P | undefined
  /** Move a pending shader to the back of the urgent priority queue (drained before the normal queue). */
  promote: () => void
  /** True once the pipeline has finished compiling. */
  readonly ready: boolean
  /** True if async compilation failed or the queue was disposed before completion. */
  readonly failed: boolean
  /** Failure reason when `failed` is true. */
  readonly error: unknown
}

export type DeferredPipeline = DeferredHandle<GPURenderPipeline>
export type DeferredComputePipeline = DeferredHandle<GPUComputePipeline>

type PipelineKindMap = {
  render: { desc: GPURenderPipelineDescriptor; pipeline: GPURenderPipeline }
  compute: { desc: GPUComputePipelineDescriptor; pipeline: GPUComputePipeline }
}

type TypedEntry<K extends keyof PipelineKindMap> = {
  kind: K
  order: number
  seq: number
  build: () => PipelineKindMap[K]['desc']
  descriptor?: PipelineKindMap[K]['desc']
  pipeline?: PipelineKindMap[K]['pipeline']
  error?: unknown
  state: 'normal' | 'priority' | 'compiling' | 'ready' | 'failed'
}

type QueueEntry = TypedEntry<'render'> | TypedEntry<'compute'>

const DEFAULT_CONCURRENCY = 2

/**
 * Per-GPUDevice eager shader compilation queue with priority promotion.
 *
 * Critical first-frame pipelines compile directly at startup; all secondary pipelines register here
 * in a sensible default interaction order (`order`, lower compiles first). They compile eagerly in
 * the background via `create*PipelineAsync` with bounded concurrency so startup stays fast and
 * every shader finishes compiling shortly after load. Requesting/promoting a not-yet-compiled shader
 * moves it to the back of `priorityQueue`, which is always drained ahead of `normalQueue`.
 */
export class PipelineCompileQueue {
  private readonly device: GPUDevice
  private readonly maxConcurrent: number
  private readonly yieldTurn: (fn: () => void) => void
  private readonly priorityQueue: QueueEntry[] = []
  private readonly normalQueue: QueueEntry[] = []
  private active = 0
  private seq = 0
  private scheduled = false
  private disposed = false

  constructor(
    device: GPUDevice,
    {
      maxConcurrent = DEFAULT_CONCURRENCY,
      yieldTurn = fn => {
        setTimeout(fn, 0)
      },
    }: { maxConcurrent?: number; yieldTurn?: (fn: () => void) => void } = {},
  ) {
    this.device = device
    this.maxConcurrent = Math.max(1, maxConcurrent)
    this.yieldTurn = yieldTurn
    void device.lost?.then(() => this.dispose())
  }

  register(order: number, build: () => GPURenderPipelineDescriptor): DeferredPipeline {
    return this.enqueue('render', order, build, desc => this.device.createRenderPipeline(desc))
  }

  registerCompute(order: number, build: () => GPUComputePipelineDescriptor): DeferredComputePipeline {
    return this.enqueue('compute', order, build, desc => this.device.createComputePipeline(desc))
  }

  private enqueue<K extends keyof PipelineKindMap>(
    kind: K,
    order: number,
    build: () => PipelineKindMap[K]['desc'],
    createSync: (desc: PipelineKindMap[K]['desc']) => PipelineKindMap[K]['pipeline'],
  ): DeferredHandle<PipelineKindMap[K]['pipeline']> {
    const entry: TypedEntry<K> = {
      kind,
      order,
      seq: this.seq++,
      build,
      state: this.disposed ? 'failed' : 'normal',
      error: this.disposed ? new Error('PipelineCompileQueue has been disposed.') : undefined,
    }
    if (!this.disposed) {
      this.insertNormal(entry as QueueEntry)
      this.schedulePump()
    }

    const promote = () => this.promoteEntry(entry as QueueEntry)

    return {
      get: () => {
        if (entry.pipeline) return entry.pipeline
        if (this.disposed) throw entry.error ?? new Error('PipelineCompileQueue has been disposed.')
        this.dequeueWaiting(entry as QueueEntry)
        const pipeline = createSync((entry.descriptor ??= entry.build()))
        entry.pipeline = pipeline
        entry.error = undefined
        entry.state = 'ready'
        return pipeline
      },
      peek: () => {
        if (entry.pipeline) return entry.pipeline
        promote()
        return undefined
      },
      promote,
      get ready() {
        return entry.pipeline !== undefined
      },
      get failed() {
        return entry.state === 'failed'
      },
      get error() {
        return entry.error
      },
    }
  }

  private promoteEntry(entry: QueueEntry) {
    if (this.disposed || entry.state !== 'normal') return
    const idx = this.normalQueue.indexOf(entry)
    if (idx >= 0) this.normalQueue.splice(idx, 1)
    entry.state = 'priority'
    this.priorityQueue.push(entry)
    this.schedulePump()
  }

  private dequeueWaiting(entry: QueueEntry) {
    const queue = entry.state === 'normal' ? this.normalQueue : entry.state === 'priority' ? this.priorityQueue : null
    if (!queue) return
    const idx = queue.indexOf(entry)
    if (idx >= 0) queue.splice(idx, 1)
  }

  private insertNormal(entry: QueueEntry) {
    let i = this.normalQueue.length
    while (
      i > 0 &&
      (this.normalQueue[i - 1].order > entry.order ||
        (this.normalQueue[i - 1].order === entry.order && this.normalQueue[i - 1].seq > entry.seq))
    ) {
      i--
    }
    this.normalQueue.splice(i, 0, entry)
  }

  private schedulePump() {
    if (this.disposed || this.scheduled || this.active >= this.maxConcurrent) return
    if (!this.priorityQueue.length && !this.normalQueue.length) return
    this.scheduled = true
    this.yieldTurn(() => {
      this.scheduled = false
      this.pump()
    })
  }

  private popNext(): QueueEntry | undefined {
    return this.priorityQueue.length > 0 ? this.priorityQueue.shift() : this.normalQueue.shift()
  }

  private pump() {
    if (this.disposed) return
    while (this.active < this.maxConcurrent) {
      const entry = this.popNext()
      if (!entry) return
      if (entry.state === 'ready' || entry.pipeline) continue
      entry.state = 'compiling'
      this.active++
      let compilePromise: Promise<GPURenderPipeline | GPUComputePipeline>
      try {
        compilePromise =
          entry.kind === 'render'
            ? this.device.createRenderPipelineAsync((entry.descriptor ??= entry.build()))
            : this.device.createComputePipelineAsync((entry.descriptor ??= entry.build()))
      } catch (err) {
        entry.error = err
        entry.state = 'failed'
        this.active--
        continue
      }
      void compilePromise
        .then(
          pipeline => {
            if (this.disposed) return
            if (!entry.pipeline) entry.pipeline = pipeline as never
            entry.error = undefined
            entry.state = 'ready'
          },
          err => {
            if (this.disposed) return
            if (!entry.pipeline) {
              entry.error = err
              entry.state = 'failed'
            }
          },
        )
        .finally(() => {
          this.active--
          this.schedulePump()
        })
    }
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    this.priorityQueue.length = 0
    this.normalQueue.length = 0
  }
}

const deviceQueues = new WeakMap<GPUDevice, PipelineCompileQueue>()

export function getPipelineCompileQueue(device: GPUDevice): PipelineCompileQueue {
  let queue = deviceQueues.get(device)
  if (!queue) {
    queue = new PipelineCompileQueue(device)
    deviceQueues.set(device, queue)
  }
  return queue
}
