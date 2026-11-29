function ignoreFailure(): undefined {
  return undefined
}

export function ignoreRejection(promise: PromiseLike<unknown> | undefined | null): void {
  if (promise != null) void Promise.resolve(promise).catch(ignoreFailure)
}

export function settleBestEffort<T>(promise: Promise<T>): Promise<T | undefined> {
  return promise.catch(ignoreFailure)
}

export function runBestEffort(fn: () => void): void {
  try {
    fn()
  } catch {
    return
  }
}
