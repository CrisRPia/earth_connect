const DEFAULT_FLUSH_INTERVAL_MS = 2000
const STORAGE_KEY = 'earthConnect.ecv3Profile'

function readInitialEnabled(): boolean {
  const loc = typeof globalThis.location !== 'undefined' ? globalThis.location : undefined
  if (loc?.search) {
    const param = new URLSearchParams(loc.search).get('ecv3Profile')
    if (param === '1' || param === 'true') return true
    if (param === '0' || param === 'false') return false
  }
  try {
    const stored = globalThis.localStorage?.getItem(STORAGE_KEY)
    if (stored === '1') return true
    if (stored === '0') return false
  } catch {
    // Ignore restricted storage environments.
  }
  return (import.meta as { env?: { DEV?: boolean } }).env?.DEV === true
}

let profilerEnabled = readInitialEnabled()
let flushIntervalMs = DEFAULT_FLUSH_INTERVAL_MS

export function isEcv3NetProfilerEnabled(): boolean {
  return profilerEnabled
}

export function setEcv3NetProfilerEnabled(enabled: boolean, intervalMs?: number) {
  profilerEnabled = enabled
  if (intervalMs !== undefined && Number.isFinite(intervalMs) && intervalMs >= 250) {
    flushIntervalMs = intervalMs
  }
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, enabled ? '1' : '0')
  } catch {
    // Ignore restricted storage environments.
  }
}

function installConsoleToggle() {
  const g = globalThis as { earthEcv3Profile?: (arg?: boolean | number) => string }
  if (typeof g !== 'object' || g.earthEcv3Profile) return
  g.earthEcv3Profile = (arg?: boolean | number) => {
    if (typeof arg === 'number') setEcv3NetProfilerEnabled(true, arg)
    else if (typeof arg === 'boolean') setEcv3NetProfilerEnabled(arg)
    else setEcv3NetProfilerEnabled(!profilerEnabled)
    return `ECV3 tile profiler ${profilerEnabled ? `enabled (flushing every ${flushIntervalMs} ms)` : 'disabled'}`
  }
}

installConsoleToggle()

export type Ecv3ChunkOutcome = 'ok' | 'timeout' | 'http' | 'network' | 'aborted' | 'superseded'
export type Ecv3CacheHit = 'hit' | 'miss' | 'unknown'

export type Ecv3ChunkAttemptRecord = {
  outcome: Ecv3ChunkOutcome
  retried: boolean
  hedged?: boolean
  ttfbMs: number
  bodyMs?: number
  status?: number
  cache?: Ecv3CacheHit
}

export type Ecv3TileRecord = {
  outcome: 'ok' | 'err' | 'aborted'
  ramHit: boolean
  netMs: number
  decodeMs: number
}

export type Ecv3ProfileSnapshot = {
  windowMs: number
  chunkOk: number
  chunkRetried: number
  chunkRecovered: number
  chunkHedges?: number
  chunkHedgeWins?: number
  chunkTimeouts: number
  chunkAborted: number
  chunkErrors: number
  errorCounts: ReadonlyMap<string, number>
  ttfbOkMs: readonly number[]
  ttfbHitMs: readonly number[]
  ttfbMissMs: readonly number[]
  bodyMs: readonly number[]
  queueWaitMs: readonly number[]
  tileOk: number
  tileRamHits: number
  tileErrors: number
  tileAborted: number
  tileTotalMs: readonly number[]
  tileNetMs: readonly number[]
  tileDecodeMs: readonly number[]
  packOk: number
  packErrors: number
  packMs: readonly number[]
  backoffCount: number
  edgeWarmBeacons?: number
  edgeWarmChunks?: number
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))]
}

function summarize(values: readonly number[]) {
  if (values.length === 0) return { avg: 0, p50: 0, p95: 0, max: 0 }
  const sorted = [...values].sort((a, b) => a - b)
  let sum = 0
  for (const v of sorted) sum += v
  return {
    avg: sum / sorted.length,
    p50: percentile(sorted, 0.5),
    p95: percentile(sorted, 0.95),
    max: sorted[sorted.length - 1],
  }
}

function fmtMs(ms: number): string {
  return `${Math.round(ms)}`.padStart(4)
}

function formatMetricRow(label: string, values: readonly number[], suffix = ''): string | null {
  if (values.length === 0) return null
  const s = summarize(values)
  const count = String(values.length).padStart(3)
  return `  ${label.padEnd(18)} n=${count}  avg ${fmtMs(s.avg)}ms  p50 ${fmtMs(s.p50)}ms  p95 ${fmtMs(s.p95)}ms  max ${fmtMs(s.max)}ms${suffix}`
}

export function formatEcv3ProfileReport(snap: Ecv3ProfileSnapshot): string {
  const sec = (snap.windowMs / 1000).toFixed(1)
  const totalChunks = snap.chunkOk + snap.chunkTimeouts + snap.chunkErrors + snap.chunkAborted
  const chunkParts = [`${snap.chunkOk} ok`]
  if ((snap.chunkHedges ?? 0) > 0) chunkParts.push(`${snap.chunkHedges} hedge (${snap.chunkHedgeWins ?? 0} won)`)
  if (snap.chunkRetried > 0) chunkParts.push(`${snap.chunkRetried} retry (${snap.chunkRecovered} ok)`)
  if (snap.chunkTimeouts > 0) chunkParts.push(`${snap.chunkTimeouts} ttfb-timeout`)
  if (snap.chunkErrors > 0) chunkParts.push(`${snap.chunkErrors} err`)
  if (snap.chunkAborted > 0) chunkParts.push(`${snap.chunkAborted} abort`)

  const totalTiles = snap.tileOk + snap.tileErrors + snap.tileAborted
  const headerParts = [`${totalChunks} chunk attempts (${chunkParts.join(', ')})`]
  if (totalTiles > 0) {
    const tileSub = [`${snap.tileOk} ok`, `${snap.tileRamHits} ram-hit`]
    if (snap.tileErrors > 0) tileSub.push(`${snap.tileErrors} err`)
    if (snap.tileAborted > 0) tileSub.push(`${snap.tileAborted} abort`)
    headerParts.push(`${totalTiles} tiles (${tileSub.join(', ')})`)
  }
  if (snap.packOk + snap.packErrors > 0) {
    headerParts.push(`${snap.packOk}/${snap.packOk + snap.packErrors} pack-idx`)
  }
  if ((snap.edgeWarmBeacons ?? 0) > 0) {
    headerParts.push(`edge-warm ${snap.edgeWarmChunks ?? 0}ch (${snap.edgeWarmBeacons} req)`)
  }
  if (snap.backoffCount > 0) headerParts.push(`${snap.backoffCount} backoff`)

  const lines = [`[Earth Connect ECV3] ${sec}s | ${headerParts.join(' | ')}`]
  const addRow = (row: string | null) => {
    if (row) lines.push(row)
  }
  addRow(formatMetricRow('TTFB (all ok)', snap.ttfbOkMs))
  addRow(formatMetricRow('TTFB (cdn hit)', snap.ttfbHitMs))
  addRow(formatMetricRow('TTFB (cdn miss)', snap.ttfbMissMs))
  addRow(formatMetricRow('Body download', snap.bodyMs))
  addRow(formatMetricRow('Chunk queue wait', snap.queueWaitMs))
  if (snap.tileTotalMs.length > 0) {
    const netAvg = Math.round(summarize(snap.tileNetMs).avg)
    const decAvg = Math.round(summarize(snap.tileDecodeMs).avg)
    addRow(formatMetricRow('Tile end-to-end', snap.tileTotalMs, `  (net avg ${netAvg}ms, dec ${decAvg}ms)`))
  }
  addRow(formatMetricRow('Pack index load', snap.packMs))
  if (snap.errorCounts.size > 0) {
    const breakdown = Array.from(snap.errorCounts.entries())
      .sort((a, b) => b[1] - a[1])
      .map(([kind, count]) => `${count} ${kind}`)
      .join(', ')
    lines.push(`  Failures: ${breakdown}`)
  }
  return lines.join('\n')
}

type MutableWindow = {
  startMs: number
  events: number
  chunkOk: number
  chunkRetried: number
  chunkRecovered: number
  chunkHedges: number
  chunkHedgeWins: number
  chunkTimeouts: number
  chunkAborted: number
  chunkErrors: number
  errorCounts: Map<string, number>
  ttfbOkMs: number[]
  ttfbHitMs: number[]
  ttfbMissMs: number[]
  bodyMs: number[]
  queueWaitMs: number[]
  tileOk: number
  tileRamHits: number
  tileErrors: number
  tileAborted: number
  tileTotalMs: number[]
  tileNetMs: number[]
  tileDecodeMs: number[]
  packOk: number
  packErrors: number
  packMs: number[]
  backoffCount: number
  edgeWarmBeacons: number
  edgeWarmChunks: number
}

function createWindow(): MutableWindow {
  return {
    startMs: 0,
    events: 0,
    chunkOk: 0,
    chunkRetried: 0,
    chunkRecovered: 0,
    chunkHedges: 0,
    chunkHedgeWins: 0,
    chunkTimeouts: 0,
    chunkAborted: 0,
    chunkErrors: 0,
    errorCounts: new Map(),
    ttfbOkMs: [],
    ttfbHitMs: [],
    ttfbMissMs: [],
    bodyMs: [],
    queueWaitMs: [],
    tileOk: 0,
    tileRamHits: 0,
    tileErrors: 0,
    tileAborted: 0,
    tileTotalMs: [],
    tileNetMs: [],
    tileDecodeMs: [],
    packOk: 0,
    packErrors: 0,
    packMs: [],
    backoffCount: 0,
    edgeWarmBeacons: 0,
    edgeWarmChunks: 0,
  }
}

let currentWindow = createWindow()
let flushTimer: ReturnType<typeof setTimeout> | null = null

function touchWindow(): MutableWindow | null {
  if (!profilerEnabled) return null
  if (currentWindow.startMs === 0) currentWindow.startMs = performance.now()
  currentWindow.events++
  if (flushTimer === null) {
    flushTimer = setTimeout(() => {
      flushTimer = null
      flushEcv3NetProfile()
    }, flushIntervalMs)
  }
  return currentWindow
}

function bumpError(win: MutableWindow, label: string) {
  win.errorCounts.set(label, (win.errorCounts.get(label) ?? 0) + 1)
}

export function flushEcv3NetProfile() {
  if (currentWindow.events === 0) {
    currentWindow.startMs = 0
    return
  }
  const win = currentWindow
  currentWindow = createWindow()
  const windowMs = Math.max(1, performance.now() - win.startMs)
  console.log(formatEcv3ProfileReport({ ...win, windowMs }))
}

export function recordEcv3ChunkAttempt(rec: Ecv3ChunkAttemptRecord) {
  const win = touchWindow()
  if (!win) return
  if (rec.hedged) win.chunkHedges++
  else if (rec.retried) win.chunkRetried++
  if (rec.outcome === 'ok') {
    win.chunkOk++
    if (rec.hedged) win.chunkHedgeWins++
    else if (rec.retried) win.chunkRecovered++
    win.ttfbOkMs.push(rec.ttfbMs)
    if (rec.cache === 'hit') win.ttfbHitMs.push(rec.ttfbMs)
    else if (rec.cache === 'miss') win.ttfbMissMs.push(rec.ttfbMs)
    if (rec.bodyMs !== undefined) win.bodyMs.push(rec.bodyMs)
  } else if (rec.outcome === 'superseded') {
    return
  } else if (rec.outcome === 'timeout') {
    win.chunkTimeouts++
    bumpError(win, `ttfb-timeout(${Math.round(rec.ttfbMs)}ms)`)
  } else if (rec.outcome === 'aborted') {
    win.chunkAborted++
  } else if (rec.outcome === 'http') {
    win.chunkErrors++
    bumpError(win, `http-${rec.status ?? 'err'}`)
  } else {
    win.chunkErrors++
    bumpError(win, 'net-err')
  }
}

export function recordEcv3ChunkWait(waitMs: number) {
  const win = touchWindow()
  if (!win) return
  win.queueWaitMs.push(waitMs)
}

export function recordEcv3TileResult(rec: Ecv3TileRecord) {
  const win = touchWindow()
  if (!win) return
  if (rec.outcome === 'ok') {
    win.tileOk++
    if (rec.ramHit) win.tileRamHits++
    win.tileTotalMs.push(rec.netMs + rec.decodeMs)
    if (!rec.ramHit) win.tileNetMs.push(rec.netMs)
    win.tileDecodeMs.push(rec.decodeMs)
  } else if (rec.outcome === 'aborted') {
    win.tileAborted++
  } else {
    win.tileErrors++
  }
}

export function recordEcv3PackIndex(ok: boolean, durationMs: number) {
  const win = touchWindow()
  if (!win) return
  if (ok) {
    win.packOk++
    win.packMs.push(durationMs)
  } else {
    win.packErrors++
    bumpError(win, 'pack-idx-err')
  }
}

export function recordEcv3BackoffRetry() {
  const win = touchWindow()
  if (!win) return
  win.backoffCount++
}

export function recordEcv3EdgeWarm(chunkCount: number) {
  const win = touchWindow()
  if (!win || chunkCount <= 0) return
  win.edgeWarmBeacons++
  win.edgeWarmChunks += chunkCount
}
