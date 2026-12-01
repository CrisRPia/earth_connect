/**
 * Cross-device cooperative GPU frame guard.
 *
 * WebGPU v1 has no queue priority or async compute queues, and multiple `GPUDevice`
 * instances in the same browser share one GPU process and physical hardware. When a
 * foreground animation (such as the ConstellationLogo loading splash on its own worker
 * device) holds a frame guard, background GPU workloads cap each fenced submission to
 * a frame-friendly slice budget so the foreground worker's tiny draw calls interleave
 * cleanly between GPU fences without stalling for an extra vblank.
 */

export const GUARDED_GPU_SLICE_BUDGET_MS = 14

type GuardListener = (guarded: boolean) => void

let activeGuards = 0
const listeners = new Set<GuardListener>()

function notify(guarded: boolean) {
  for (const listener of [...listeners]) {
    listener(guarded)
  }
}

/**
 * Mark a foreground GPU animation as active until the returned release callback is called.
 * Safe to nest across multiple callers and safe to call the release function more than once.
 */
export function acquireGpuFrameGuard(): () => void {
  let released = false
  if (++activeGuards === 1) notify(true)
  return () => {
    if (released) return
    released = true
    activeGuards = Math.max(0, activeGuards - 1)
    if (activeGuards === 0) notify(false)
  }
}

export function isGpuFrameGuarded(): boolean {
  return activeGuards > 0
}

export function subscribeGpuFrameGuard(listener: GuardListener): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/**
 * Yield a single macrotask turn (never a full 16.6 ms rAF sleep) after a GPU fence
 * completes so input events, worker messages, and foreground frame submits interleave
 * without starving background throughput.
 */
export function waitForGpuFrameYield(signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(signal.reason ?? new DOMException('Aborted', 'AbortError'))
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(id)
      reject(signal?.reason ?? new DOMException('Aborted', 'AbortError'))
    }
    const id = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, 0)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}
