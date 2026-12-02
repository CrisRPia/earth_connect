import { createDeviceCache } from './gpuCache.ts'

const RING_SLOTS = 8
const MAX_PASSES_PER_ENCODER = 24
const QUERIES_PER_SLOT = MAX_PASSES_PER_ENCODER * 2
const BUFFER_BYTES = QUERIES_PER_SLOT * BigUint64Array.BYTES_PER_ELEMENT
const DEFAULT_FLUSH_INTERVAL_MS = 2000
const STALE_SLOT_MS = 1000
const STORAGE_KEY = 'earthConnect.gpuProfile'

type PassRecord = {
  label: string
  start: number
  end: number
  background: boolean
  cpuMs: number
}

type RingSlot = {
  querySet: GPUQuerySet
  resolveBuffer: GPUBuffer
  readbackBuffer: GPUBuffer
  state: 'free' | 'recording' | 'finished' | 'mapping'
  acquiredAtMs: number
}

type EncodedBatch = {
  readonly slot: RingSlot | null
  readonly records: PassRecord[]
  readonly background: boolean
  readonly cpuStartMs: number
}

type AggregatedPass = {
  label: string
  background: boolean
  count: number
  cpuSamples: number[]
  gpuSamples: number[]
  gpuTotalMs: number
  cpuTotalMs: number
}

function normalizePassLabel(label: string): string {
  return label.replace(/ strip \d+$/, ' strip')
}

function readInitialEnabled(): boolean {
  const loc = typeof globalThis.location !== 'undefined' ? globalThis.location : undefined
  if (loc?.search) {
    const param = new URLSearchParams(loc.search).get('gpuProfile')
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

export function isGpuPassProfilerEnabled(): boolean {
  return profilerEnabled
}

export function setGpuPassProfilerEnabled(enabled: boolean, intervalMs?: number) {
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
  const g = globalThis as { earthGpuProfile?: (arg?: boolean | number) => string }
  if (typeof g !== 'object' || g.earthGpuProfile) return
  g.earthGpuProfile = (arg?: boolean | number) => {
    if (typeof arg === 'number') {
      setGpuPassProfilerEnabled(true, arg)
    } else if (typeof arg === 'boolean') {
      setGpuPassProfilerEnabled(arg)
    } else {
      setGpuPassProfilerEnabled(!profilerEnabled)
    }
    return `GPU pass profiler ${profilerEnabled ? `enabled (flushing every ${flushIntervalMs} ms)` : 'disabled'}`
  }
}

installConsoleToggle()

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))]
}

function stats(values: readonly number[]) {
  if (values.length === 0) return { mean: 0, p50: 0, p95: 0, max: 0, sum: 0 }
  const sorted = [...values].sort((a, b) => a - b)
  const sum = values.reduce((acc, v) => acc + v, 0)
  return {
    mean: sum / values.length,
    p50: percentile(sorted, 0.5),
    p95: percentile(sorted, 0.95),
    max: sorted[sorted.length - 1],
    sum,
  }
}

function formatMs(ms: number, width = 5): string {
  return ms.toFixed(2).padStart(width)
}

export function formatPassProfileReport(input: {
  windowMs: number
  frameCount: number
  rafDeltas: readonly number[]
  cpuMs: readonly number[]
  fenceMs: readonly number[]
  frameGpuMs: readonly number[]
  passes: readonly AggregatedPass[]
  hasTimestamps: boolean
  timestampsNonZero: boolean
}): string {
  const { windowMs, frameCount, rafDeltas, cpuMs, fenceMs, frameGpuMs, passes, hasTimestamps } = input
  const raf = stats(rafDeltas)
  const slowFrames = rafDeltas.filter(delta => delta > 24).length
  const cpu = stats(cpuMs)
  const fence = stats(fenceMs)
  const gpu = stats(frameGpuMs)
  const fps = raf.mean > 0 ? 1000 / raf.mean : 0
  const useHw = hasTimestamps && input.timestampsNonZero
  const gpuHeader = useHw
    ? `GPU avg ${gpu.mean.toFixed(2)}ms p50 ${gpu.p50.toFixed(2)}ms p95 ${gpu.p95.toFixed(2)}ms`
    : `GPU fence p50 ${fence.p50.toFixed(1)}ms p95 ${fence.p95.toFixed(1)}ms`
  const slowTag = slowFrames > 0 ? `, ${slowFrames} slow` : ''
  const header = `[Earth Connect GPU] ${frameCount} frames in ${(windowMs / 1000).toFixed(1)}s (${fps.toFixed(1)} fps${slowTag}) | rAF p50 ${raf.p50.toFixed(1)}ms p95 ${raf.p95.toFixed(1)}ms | CPU ${cpu.mean.toFixed(2)}ms | ${gpuHeader}`

  if (passes.length === 0) return header

  const sortMetric = (p: AggregatedPass) => (useHw ? p.gpuTotalMs : p.count * 1000 + p.cpuTotalMs)
  const fgPasses = passes.filter(p => !p.background).sort((a, b) => sortMetric(b) - sortMetric(a))
  const bgPasses = passes.filter(p => p.background).sort((a, b) => sortMetric(b) - sortMetric(a))
  const fgTotal = fgPasses.reduce((acc, p) => acc + p.gpuTotalMs, 0)
  const all = [...fgPasses, ...bgPasses]
  const nameWidth = Math.max(24, ...all.map(p => (p.background ? p.label.length + 5 : p.label.length)))

  const lines = [header]
  if (!useHw) {
    lines.push('  (hardware timestamps unavailable — showing per-pass counts & CPU encode; GPU fence is total frame)')
  }
  for (const pass of all) {
    const displayName = (pass.background ? `[bg] ${pass.label}` : pass.label).padEnd(nameWidth)
    const count = `n=${String(Math.max(pass.count, pass.gpuSamples.length)).padStart(3)}`
    if (useHw && pass.gpuSamples.length > 0) {
      const s = stats(pass.gpuSamples)
      const share =
        !pass.background && fgTotal > 0 ? `  (${`${Math.round((pass.gpuTotalMs / fgTotal) * 100)}%`.padStart(3)})` : ''
      lines.push(
        `  ${displayName}  ${count}  gpu avg ${formatMs(s.mean)}ms  p50 ${formatMs(s.p50)}ms  p95 ${formatMs(s.p95)}ms${share}`,
      )
    } else {
      const c = stats(pass.cpuSamples)
      lines.push(`  ${displayName}  ${count}  encode avg ${formatMs(c.mean)}ms  p95 ${formatMs(c.p95)}ms`)
    }
  }
  return lines.join('\n')
}

/**
 * Automatic per-GPUDevice hardware pass profiler.
 *
 * Hooks `device.createCommandEncoder` and `device.queue.submit` once at device creation so
 * every render and compute pass anywhere in the app is profiled automatically by its WebGPU
 * label without any per-feature instrumentation. When disabled, `createCommandEncoder` is a
 * single boolean fast path with zero allocations.
 */
class DeviceGpuPassProfiler {
  private readonly device: GPUDevice
  private readonly hasTimestamps: boolean
  private readonly ring: RingSlot[] = []
  private readonly pendingBuffers = new WeakMap<GPUCommandBuffer, EncodedBatch>()
  private disposed = false
  private sawNonZeroTimestamp = false

  private windowStartMs = 0
  private lastFrameAtMs = 0
  private frameCount = 0
  private rafDeltas: number[] = []
  private cpuMs: number[] = []
  private fenceMs: number[] = []
  private frameGpuMs: number[] = []
  private passes = new Map<string, AggregatedPass>()
  private flushTimer: ReturnType<typeof setTimeout> | null = null

  constructor(device: GPUDevice) {
    this.device = device
    this.hasTimestamps = Boolean(device.features?.has('timestamp-query'))
    this.hookDevice()
    void device.lost?.then(() => this.dispose())
  }

  private hookDevice() {
    const origCreateEncoder = this.device.createCommandEncoder.bind(this.device)
    this.device.createCommandEncoder = (desc?: GPUCommandEncoderDescriptor) => {
      const encoder = origCreateEncoder(desc)
      if (!profilerEnabled || this.disposed) return encoder
      this.instrumentEncoder(encoder, desc?.label || '')
      return encoder
    }

    const origSubmit = this.device.queue.submit.bind(this.device.queue)
    this.device.queue.submit = (commandBuffers: Iterable<GPUCommandBuffer>) => {
      if (!profilerEnabled || this.disposed) {
        origSubmit(commandBuffers)
        return
      }
      const list = Array.isArray(commandBuffers) ? commandBuffers : Array.from(commandBuffers)
      origSubmit(list)
      for (const buffer of list) {
        const batch = this.pendingBuffers.get(buffer)
        if (!batch) continue
        this.pendingBuffers.delete(buffer)
        this.afterSubmit(batch)
      }
    }
  }

  private ensureRing() {
    if (!this.hasTimestamps || this.ring.length > 0 || this.disposed) return
    for (let i = 0; i < RING_SLOTS; i++) {
      this.ring.push({
        querySet: this.device.createQuerySet({
          label: `GPU profiler timestamps ${i}`,
          type: 'timestamp',
          count: QUERIES_PER_SLOT,
        }),
        resolveBuffer: this.device.createBuffer({
          label: `GPU profiler resolve ${i}`,
          size: BUFFER_BYTES,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        }),
        readbackBuffer: this.device.createBuffer({
          label: `GPU profiler readback ${i}`,
          size: BUFFER_BYTES,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
        state: 'free',
        acquiredAtMs: 0,
      })
    }
  }

  private acquireSlot(): RingSlot | null {
    if (!this.hasTimestamps || this.disposed) return null
    this.ensureRing()
    const now = performance.now()
    for (const entry of this.ring) {
      if ((entry.state === 'recording' || entry.state === 'finished') && now - entry.acquiredAtMs > STALE_SLOT_MS) {
        entry.state = 'free'
      }
    }
    const slot = this.ring.find(entry => entry.state === 'free')
    if (!slot) return null
    slot.state = 'recording'
    slot.acquiredAtMs = now
    return slot
  }

  private instrumentEncoder(encoder: GPUCommandEncoder, encoderLabel: string) {
    const slot = this.acquireSlot()
    const records: PassRecord[] = []
    const background = encoderLabel !== 'Surface frame'
    const cpuStartMs = performance.now()
    let cursor = 0

    const wrapPass = <P extends { end: () => void }>(pass: P, record: PassRecord, t0: number): P => {
      const origEnd = pass.end.bind(pass)
      pass.end = () => {
        origEnd()
        record.cpuMs = performance.now() - t0
      }
      return pass
    }

    const origRender = encoder.beginRenderPass.bind(encoder)
    encoder.beginRenderPass = (desc: GPURenderPassDescriptor) => {
      const t0 = performance.now()
      const label = normalizePassLabel(desc.label || encoderLabel || 'Render pass')
      if (slot && !desc.timestampWrites && cursor + 2 <= QUERIES_PER_SLOT) {
        const record: PassRecord = { label, start: cursor, end: cursor + 1, background, cpuMs: 0 }
        cursor += 2
        records.push(record)
        return wrapPass(
          origRender({
            ...desc,
            timestampWrites: {
              querySet: slot.querySet,
              beginningOfPassWriteIndex: record.start,
              endOfPassWriteIndex: record.end,
            },
          }),
          record,
          t0,
        )
      }
      const record: PassRecord = { label, start: -1, end: -1, background, cpuMs: 0 }
      records.push(record)
      return wrapPass(origRender(desc), record, t0)
    }

    const origCompute = encoder.beginComputePass.bind(encoder)
    encoder.beginComputePass = (desc?: GPUComputePassDescriptor) => {
      const t0 = performance.now()
      const label = normalizePassLabel(desc?.label || encoderLabel || 'Compute pass')
      if (slot && !desc?.timestampWrites && cursor + 2 <= QUERIES_PER_SLOT) {
        const record: PassRecord = { label, start: cursor, end: cursor + 1, background, cpuMs: 0 }
        cursor += 2
        records.push(record)
        return wrapPass(
          origCompute({
            ...desc,
            timestampWrites: {
              querySet: slot.querySet,
              beginningOfPassWriteIndex: record.start,
              endOfPassWriteIndex: record.end,
            },
          }),
          record,
          t0,
        )
      }
      const record: PassRecord = { label, start: -1, end: -1, background, cpuMs: 0 }
      records.push(record)
      return wrapPass(origCompute(desc), record, t0)
    }

    const origFinish = encoder.finish.bind(encoder)
    encoder.finish = (desc?: GPUCommandBufferDescriptor) => {
      if (slot) {
        if (cursor > 0 && !this.disposed) {
          encoder.resolveQuerySet(slot.querySet, 0, cursor, slot.resolveBuffer, 0)
          encoder.copyBufferToBuffer(slot.resolveBuffer, 0, slot.readbackBuffer, 0, cursor * 8)
          slot.state = 'finished'
        } else {
          slot.state = 'free'
        }
      }
      const buffer = origFinish(desc)
      if (records.length > 0 && !this.disposed) {
        this.pendingBuffers.set(buffer, { slot: cursor > 0 ? slot : null, records, background, cpuStartMs })
      }
      return buffer
    }
  }

  private afterSubmit(batch: EncodedBatch) {
    const now = performance.now()
    if (this.windowStartMs === 0) this.windowStartMs = now
    for (const rec of batch.records) {
      const agg = this.getOrCreatePass(rec.label, rec.background)
      agg.count++
      agg.cpuSamples.push(rec.cpuMs)
      agg.cpuTotalMs += rec.cpuMs
    }
    if (!batch.background) {
      this.frameCount++
      if (this.lastFrameAtMs > 0) {
        const delta = now - this.lastFrameAtMs
        // Ignore on-demand idle pauses (>= 150 ms) while capturing 1-8 missed 60 Hz frames.
        if (delta < 150) this.rafDeltas.push(delta)
      }
      this.lastFrameAtMs = now
      this.cpuMs.push(now - batch.cpuStartMs)
      if (!this.sawNonZeroTimestamp) {
        const fence = this.device.queue.onSubmittedWorkDone?.()
        if (fence) {
          void fence.then(
            () => {
              if (!this.disposed) this.fenceMs.push(performance.now() - now)
            },
            () => undefined,
          )
        }
      }
    }
    this.scheduleFlush()

    const { slot, records, background } = batch
    const queryCount = records.reduce((max, rec) => (rec.end >= 0 ? Math.max(max, rec.end + 1) : max), 0)
    if (!slot || slot.state !== 'finished' || queryCount === 0) return
    slot.state = 'mapping'
    const byteLength = queryCount * BigUint64Array.BYTES_PER_ELEMENT
    void slot.readbackBuffer.mapAsync(GPUMapMode.READ, 0, byteLength).then(
      () => {
        if (this.disposed) return
        try {
          const range = slot.readbackBuffer.getMappedRange(0, byteLength)
          this.ingestTimestamps(new BigUint64Array(range), records, background)
        } finally {
          if (slot.readbackBuffer.mapState === 'mapped') slot.readbackBuffer.unmap()
          slot.state = 'free'
        }
      },
      () => {
        slot.state = 'free'
      },
    )
  }

  private getOrCreatePass(label: string, background: boolean): AggregatedPass {
    const key = `${background ? 'bg:' : 'fg:'}${label}`
    let agg = this.passes.get(key)
    if (!agg) {
      agg = { label, background, count: 0, cpuSamples: [], gpuSamples: [], gpuTotalMs: 0, cpuTotalMs: 0 }
      this.passes.set(key, agg)
    }
    return agg
  }

  private ingestTimestamps(timestamps: BigUint64Array, records: readonly PassRecord[], background: boolean) {
    let frameSumMs = 0
    let anyTimed = false
    for (const rec of records) {
      if (rec.start < 0 || rec.end < 0) continue
      const startNs = timestamps[rec.start]
      const endNs = timestamps[rec.end]
      if (startNs > 0n || endNs > 0n) this.sawNonZeroTimestamp = true
      if (endNs < startNs) continue
      const dtMs = Number(endNs - startNs) / 1e6
      if (dtMs > 10_000) continue
      anyTimed = true
      if (!background) frameSumMs += dtMs
      const agg = this.getOrCreatePass(rec.label, background)
      agg.gpuSamples.push(dtMs)
      agg.gpuTotalMs += dtMs
    }
    if (!background && anyTimed) this.frameGpuMs.push(frameSumMs)
  }

  private scheduleFlush() {
    if (this.flushTimer !== null || this.disposed) return
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null
      this.flush()
    }, flushIntervalMs)
  }

  flush() {
    if (this.disposed) return
    if (this.frameCount === 0 && this.passes.size === 0) {
      this.windowStartMs = 0
      return
    }
    const now = performance.now()
    const windowMs = Math.max(1, now - this.windowStartMs)
    console.log(
      formatPassProfileReport({
        windowMs,
        frameCount: this.frameCount,
        rafDeltas: this.rafDeltas,
        cpuMs: this.cpuMs,
        fenceMs: this.fenceMs,
        frameGpuMs: this.frameGpuMs,
        passes: Array.from(this.passes.values()),
        hasTimestamps: this.hasTimestamps,
        timestampsNonZero: this.sawNonZeroTimestamp,
      }),
    )
    this.windowStartMs = 0
    this.frameCount = 0
    this.rafDeltas = []
    this.cpuMs = []
    this.fenceMs = []
    this.frameGpuMs = []
    this.passes.clear()
  }

  noteIdle() {
    this.lastFrameAtMs = 0
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    if (this.flushTimer !== null) {
      clearTimeout(this.flushTimer)
      this.flushTimer = null
    }
    for (const slot of this.ring.splice(0)) {
      slot.querySet.destroy()
      slot.resolveBuffer.destroy()
      slot.readbackBuffer.destroy()
    }
  }
}

const getDeviceProfiler = createDeviceCache(device => new DeviceGpuPassProfiler(device))

export function installGpuPassProfiler(device: GPUDevice) {
  getDeviceProfiler(device)
}

export function notifyGpuProfilerIdle(device: GPUDevice) {
  if (!profilerEnabled) return
  getDeviceProfiler(device).noteIdle()
}
