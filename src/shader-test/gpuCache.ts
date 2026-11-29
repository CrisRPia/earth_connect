export function createDeviceCache<T>(factory: (device: GPUDevice) => T) {
  const entries = new WeakMap<GPUDevice, { value: T }>()
  return (device: GPUDevice): T => {
    const existing = entries.get(device)
    if (existing) return existing.value
    const value = factory(device)
    entries.set(device, { value })
    return value
  }
}

type ResourceCache<K, T> = {
  get(key: K): Promise<T> | undefined
  set(key: K, value: Promise<T>): unknown
  delete(key: K): boolean
}

// Aborting a caller's wait leaves the shared work available to other callers.
export function getCachedResource<K, T>(
  cache: ResourceCache<K, T>,
  key: K,
  create: () => Promise<T>,
  signal?: AbortSignal,
) {
  signal?.throwIfAborted()
  const cached = cache.get(key)
  if (cached) return raceAbort(cached, signal)
  const pending = create()
  cache.set(key, pending)
  void pending.catch(() => {
    if (cache.get(key) === pending) cache.delete(key)
  })
  return raceAbort(pending, signal)
}

export function createAsyncDeviceCache<T>(factory: (device: GPUDevice) => Promise<T>) {
  const entries = new WeakMap<GPUDevice, Promise<T>>()
  return (device: GPUDevice) => getCachedResource(entries, device, () => factory(device))
}

export function raceAbort<T>(work: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return work
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason)
    if (signal.aborted) abort()
    else signal.addEventListener('abort', abort, { once: true })
    void work.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort))
  })
}
