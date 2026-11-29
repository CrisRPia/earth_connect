export function raceAbort<T>(work: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return work
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason)
    if (signal.aborted) abort()
    else signal.addEventListener('abort', abort, { once: true })
    // Observe the work even if the caller has already aborted.
    void work.then(resolve, reject).then(() => signal.removeEventListener('abort', abort))
  })
}
