import { type Ecv3CacheHit, recordEcv3ChunkAttempt } from './ecv3NetProfiler.ts'
import { type PackHandle, readPackRange } from './virtual-tiles.ts'

const ECV3_HEDGE_DELAY_MS = 1400
const ECV3_TTFB_TIMEOUT_MS = 6000
const ECV3_RETRY_TTFB_TIMEOUT_MS = 5000
const ECV3_RETRY_JITTER_MIN_MS = 100
const ECV3_RETRY_JITTER_SPAN_MS = 150
const ECV3_MAX_CONCURRENT_HEDGES = 4

const SUPERSEDED_REASON = new Error('ECV3 range attempt superseded by faster racer.')
let activeHedges = 0

export type Ecv3RangeFetchOptions = {
  ttfbTimeoutMs?: number
  retryTtfbTimeoutMs?: number
  retryDelayMs?: number
  hedgeDelayMs?: number
  hedge?: boolean
  retry?: boolean
}

type AttemptHeadersOk = {
  ok: true
  response: Response
  ctrl: AbortController
  ttfbMs: number
  retried: boolean
  hedged: boolean
}

type AttemptHeadersFail = {
  ok: false
  retryable: boolean
  superseded: boolean
  error: unknown
}

type AttemptHeadersResult = AttemptHeadersOk | AttemptHeadersFail

/**
 * Append `?r=start-length` for our ECV3 CDN worker so each 64 KiB chunk has a unique URL:
 * - Eliminates Chromium's per-URL HTTP disk-cache writer lock that serializes concurrent `Range:` requests
 *   to the same pack file.
 * - Eliminates CORS `OPTIONS` preflight round-trips (no custom `Range` request header).
 * - Enables lock-free `HTTP 200 OK` + `immutable` browser disk caching while sharing the exact same
 *   Cloudflare edge cache entry as `Range:` requests.
 */
export function ecv3ChunkRangeUrl(url: string, start: number, length: number): string {
  const sep = url.includes('?') ? '&' : '?'
  return `${url}${sep}r=${start}-${length}`
}

function isRetryableRangeStatus(status: number) {
  return status === 429 || status >= 500
}

function waitAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0 || signal.aborted) return signal.aborted ? Promise.reject(signal.reason) : Promise.resolve()
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer)
      reject(signal.reason)
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

function parseCacheHit(response: Response): Ecv3CacheHit {
  const header = response.headers?.get('cache-status')
  if (!header) return 'unknown'
  if (/\bhit\b/i.test(header)) return 'hit'
  if (/\bmiss\b/i.test(header)) return 'miss'
  return 'unknown'
}

async function fetchAttemptHeaders(
  url: string,
  parentSignal: AbortSignal,
  ctrl: AbortController,
  ttfbTimeoutMs: number,
  meta: { retried: boolean; hedged: boolean; bypassDiskCache?: boolean },
): Promise<AttemptHeadersResult> {
  if (parentSignal.aborted) {
    return { ok: false, retryable: false, superseded: false, error: parentSignal.reason }
  }
  let timedOut = false
  const onParentAbort = () => ctrl.abort(parentSignal.reason)
  parentSignal.addEventListener('abort', onParentAbort, { once: true })
  const timer = setTimeout(() => {
    timedOut = true
    ctrl.abort(new Error(`Tile range TTFB timeout (${ttfbTimeoutMs}ms).`))
  }, ttfbTimeoutMs)
  const startMs = performance.now()
  try {
    const init: RequestInit = meta.bypassDiskCache
      ? { signal: ctrl.signal, cache: 'no-store' }
      : { signal: ctrl.signal }
    const response = await fetch(url, init)
    clearTimeout(timer)
    const ttfbMs = performance.now() - startMs
    if (!response.ok) {
      recordEcv3ChunkAttempt({
        outcome: 'http',
        retried: meta.retried,
        hedged: meta.hedged,
        ttfbMs,
        status: response.status,
      })
      return {
        ok: false,
        retryable: isRetryableRangeStatus(response.status),
        superseded: false,
        error: new Error(`Tile range fetch failed (${response.status}).`),
      }
    }
    return { ok: true, response, ctrl, ttfbMs, retried: meta.retried, hedged: meta.hedged }
  } catch (err) {
    const elapsedMs = performance.now() - startMs
    if (ctrl.signal.reason === SUPERSEDED_REASON) {
      recordEcv3ChunkAttempt({ outcome: 'superseded', retried: meta.retried, hedged: meta.hedged, ttfbMs: elapsedMs })
      return { ok: false, retryable: false, superseded: true, error: SUPERSEDED_REASON }
    }
    if (parentSignal.aborted) {
      recordEcv3ChunkAttempt({ outcome: 'aborted', retried: meta.retried, hedged: meta.hedged, ttfbMs: elapsedMs })
      return { ok: false, retryable: false, superseded: false, error: parentSignal.reason }
    }
    if (timedOut) {
      recordEcv3ChunkAttempt({ outcome: 'timeout', retried: meta.retried, hedged: meta.hedged, ttfbMs: elapsedMs })
      return {
        ok: false,
        retryable: true,
        superseded: false,
        error: new Error(`Tile range TTFB timeout (${ttfbTimeoutMs}ms).`, { cause: err }),
      }
    }
    recordEcv3ChunkAttempt({ outcome: 'network', retried: meta.retried, hedged: meta.hedged, ttfbMs: elapsedMs })
    return { ok: false, retryable: true, superseded: false, error: err }
  } finally {
    clearTimeout(timer)
    parentSignal.removeEventListener('abort', onParentAbort)
  }
}

async function readAttemptBody(winner: AttemptHeadersOk, parentSignal: AbortSignal): Promise<ArrayBuffer> {
  const onParentAbort = () => winner.ctrl.abort(parentSignal.reason)
  parentSignal.addEventListener('abort', onParentAbort, { once: true })
  const bodyStartMs = performance.now()
  try {
    parentSignal.throwIfAborted()
    const buffer = await winner.response.arrayBuffer()
    parentSignal.throwIfAborted()
    recordEcv3ChunkAttempt({
      outcome: 'ok',
      retried: winner.retried,
      hedged: winner.hedged,
      ttfbMs: winner.ttfbMs,
      bodyMs: performance.now() - bodyStartMs,
      status: winner.response.status,
      cache: parseCacheHit(winner.response),
    })
    return buffer
  } catch (err) {
    const outcome = parentSignal.aborted ? 'aborted' : 'network'
    recordEcv3ChunkAttempt({
      outcome,
      retried: winner.retried,
      hedged: winner.hedged,
      ttfbMs: winner.ttfbMs,
    })
    throw parentSignal.aborted ? parentSignal.reason : err
  } finally {
    parentSignal.removeEventListener('abort', onParentAbort)
  }
}

function racePrimaryAndHedge(
  url: string,
  signal: AbortSignal,
  ttfbTimeoutMs: number,
  retryTtfbTimeoutMs: number,
  hedgeDelayMs: number,
  allowHedge: boolean,
): Promise<{ result: AttemptHeadersResult; hedged: boolean }> {
  return new Promise(resolve => {
    const primaryCtrl = new AbortController()
    let hedgeCtrl: AbortController | null = null
    let settled = false
    let hedged = false
    let pending = 1
    let lastFail: AttemptHeadersFail | null = null
    let hedgeTimer: ReturnType<typeof setTimeout> | null = null

    const finish = (result: AttemptHeadersResult, loser: AbortController | null) => {
      if (settled) return
      settled = true
      if (hedgeTimer !== null) clearTimeout(hedgeTimer)
      if (loser && !loser.signal.aborted) loser.abort(SUPERSEDED_REASON)
      resolve({ result, hedged })
    }

    const onResult = (res: AttemptHeadersResult, isHedge: boolean) => {
      if (settled) return
      if (res.ok) {
        finish(res, isHedge ? primaryCtrl : hedgeCtrl)
        return
      }
      pending--
      if (!res.superseded) lastFail = res
      if (signal.aborted || (!isHedge && !res.retryable)) {
        finish(res, isHedge ? primaryCtrl : hedgeCtrl)
        return
      }
      if (pending === 0) {
        finish(lastFail ?? res, null)
      }
    }

    if (allowHedge && hedgeDelayMs > 0 && hedgeDelayMs < ttfbTimeoutMs) {
      hedgeTimer = setTimeout(() => {
        hedgeTimer = null
        if (settled || signal.aborted || activeHedges >= ECV3_MAX_CONCURRENT_HEDGES) return
        hedged = true
        pending++
        activeHedges++
        hedgeCtrl = new AbortController()
        void fetchAttemptHeaders(url, signal, hedgeCtrl, retryTtfbTimeoutMs, {
          retried: true,
          hedged: true,
          bypassDiskCache: true,
        }).then(res => {
          activeHedges--
          onResult(res, true)
        })
      }, hedgeDelayMs)
    }

    void fetchAttemptHeaders(url, signal, primaryCtrl, ttfbTimeoutMs, {
      retried: false,
      hedged: false,
    }).then(res => onResult(res, false))
  })
}

async function fetchEcv3RangeWithHedgeAndRetry(
  url: string,
  signal: AbortSignal,
  opts?: Ecv3RangeFetchOptions,
): Promise<ArrayBuffer> {
  signal.throwIfAborted()
  const ttfbTimeoutMs = opts?.ttfbTimeoutMs ?? ECV3_TTFB_TIMEOUT_MS
  const retryTtfbTimeoutMs = opts?.retryTtfbTimeoutMs ?? ECV3_RETRY_TTFB_TIMEOUT_MS
  const hedgeDelayMs = opts?.hedgeDelayMs ?? ECV3_HEDGE_DELAY_MS
  const allowHedge = opts?.hedge !== false
  const allowRetry = opts?.retry !== false

  const first = await racePrimaryAndHedge(url, signal, ttfbTimeoutMs, retryTtfbTimeoutMs, hedgeDelayMs, allowHedge)
  if (first.result.ok) return readAttemptBody(first.result, signal)
  if (signal.aborted || !allowRetry || first.hedged || !first.result.retryable) throw first.result.error

  const delayMs = opts?.retryDelayMs ?? ECV3_RETRY_JITTER_MIN_MS + Math.random() * ECV3_RETRY_JITTER_SPAN_MS
  await waitAbortable(delayMs, signal)
  const retryCtrl = new AbortController()
  const retryRes = await fetchAttemptHeaders(url, signal, retryCtrl, retryTtfbTimeoutMs, {
    retried: true,
    hedged: false,
  })
  if (retryRes.ok) return readAttemptBody(retryRes, signal)
  throw retryRes.error
}

export async function readEcv3PackRange(
  handle: PackHandle,
  start: number,
  length: number,
  signal: AbortSignal,
  opts?: Ecv3RangeFetchOptions,
): Promise<ArrayBuffer> {
  if (handle.kind === 'url' && !handle.fullBlob && !handle.fullBlobPending && handle.url.includes('/ecv3/')) {
    return fetchEcv3RangeWithHedgeAndRetry(ecv3ChunkRangeUrl(handle.url, start, length), signal, opts)
  }
  return readPackRange(handle, start, length, signal)
}
