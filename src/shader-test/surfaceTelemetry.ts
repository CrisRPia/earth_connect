export type CanvasTelemetryKey =
  | 'adapter'
  | 'ready'
  | 'frameSource'
  | 'source'
  | 'sunTime'
  | 'sunLatitude'
  | 'sunLongitude'
  | 'backend'
  | 'hdr'
  | 'terrainPrecision'
  | 'terrainFiltering'
  | 'terrainReady'
  | 'earthReady'
  | 'idle'
  | 'contourDetail'
  | 'samples'
  | 'renderSize'
  | 'annotationDraws'
  | 'sceneDraws'
  | 'cameraBlur'
  | 'flightBlur'
  | 'cameraBlurBuilds'
  | 'flightBlurBuilds'
  | 'bloomBuilds'
  | 'displayBuilds'
  | 'earthTiles'
  | 'planetTiles'
  | 'draws'
  | 'cursor'
  | 'loupeZoom'
  | 'solarFocus'
  | 'cameraFlight'
  | 'cameraKm'
  | 'solarTerrain'
  | 'cells'
  | 'entries'
  | 'scoreBytes'
  | 'gpuScoreBytes'
  | 'bestScore'
  | 'scoreName'
  | 'scoreDescription'

export class CanvasTelemetry {
  private readonly dataset: DOMStringMap
  private readonly counters = new Map<CanvasTelemetryKey, { raw: string; count: number }>()

  constructor(canvas: HTMLCanvasElement) {
    this.dataset = canvas.dataset
  }

  set(key: CanvasTelemetryKey, value: string): void {
    if (this.dataset[key] === value) return
    this.dataset[key] = value
    this.counters.delete(key)
  }

  setBoolean(key: CanvasTelemetryKey, value: boolean): void {
    this.set(key, String(value))
  }

  delete(key: CanvasTelemetryKey): void {
    if (this.dataset[key] !== undefined) delete this.dataset[key]
    this.counters.delete(key)
  }

  get(key: CanvasTelemetryKey): string | undefined {
    return this.dataset[key]
  }

  increment(key: CanvasTelemetryKey): number {
    const raw = this.dataset[key]
    const cached = this.counters.get(key)
    const base = cached && raw === cached.raw ? cached.count : Number(raw || 0)
    const next = base + 1
    const value = String(next)
    this.dataset[key] = value
    this.counters.set(key, { raw: value, count: next })
    return next
  }
}
