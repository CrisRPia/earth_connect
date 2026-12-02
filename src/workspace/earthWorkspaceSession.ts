import { raceAbort } from '../earth-score/abort.ts'
import { canonicalPoint } from '../earth-score/planetaryCoordinates.ts'
import {
  freezePlanetaryShaderPoint,
  type PlanetaryShaderData,
  type PlanetaryShaderSample,
} from '../earth-score/index.ts'
import { ScoreShaderError } from '../earth-score/custom-shader.ts'
import { friendlyApiError } from '../earthIndexApi.ts'
import type { BodyId } from '../explorerData.ts'
import { SurfaceRenderer } from '../shader-test/renderer.ts'
import { scoreManifestUrl, type WorkspaceAssets } from './workspaceAssets.ts'
import type { SolarFocus } from './solarCamera.ts'
import { SolarScene } from './solarScene.ts'
import { coordinatesValid, pointKey } from './planetaryPointCache.ts'
import { createEarthWorkspaceResources, type EarthWorkspaceResources } from './earthWorkspaceResources.ts'
import type { PlanetaryCall } from './planetaryShaderAnalysis.ts'
import { endStartupSpan, startStartupSpan } from './startupTiming.ts'

export type Reference = { body: BodyId; latitude: number; longitude: number }
type Inspection = { latitude: number; longitude: number; score: number | null; elevation: number | null }
type Job = { source: string }
type World = ReturnType<EarthWorkspaceResources['acquireWorld']>
export type Commands = {
  place: (reference: Reference) => void
  pickSourceAt: (clientX: number, clientY: number) => Reference | undefined
  freezePoint: (reference: Reference, signal: AbortSignal) => Promise<{ code: string; partial: boolean }>
  retry: () => void
  setProjection: (projection: 'globe' | 'plane') => void
  focus: (body: SolarFocus) => void
  runShader: (source: string) => void
  cancelShader: () => void
}
export type WorkspaceState = {
  busy: boolean
  status: string
  error: string
  inspection: Inspection | null
  ready: boolean
  frameSource?: string
  surfaceFailed: boolean
  worldSettled: boolean
  mapName: string
  shaderActive: boolean
  shaderPartial: boolean
  shaderDiagnostics: ScoreShaderError['diagnostics']
  shaderSource: string | null
}

const coordinate = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 })
function referenceName({ body, latitude, longitude }: Reference) {
  return `${body === 'moon' ? 'Moon' : 'Mars'} · ${coordinate.format(latitude)}°, ${coordinate.format(longitude)}°`
}
function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

const analyzeShader = import.meta.env.VITE_WORKSPACE_STANDALONE
  ? undefined
  : async (source: string, signal: AbortSignal) => {
      const { analyzePlanetaryShader, PlanetaryAnalysisError } = await import('./planetaryShaderAnalysis.ts')
      signal.throwIfAborted()
      try {
        return await analyzePlanetaryShader(source, signal)
      } catch (error) {
        if (error instanceof PlanetaryAnalysisError) throw new ScoreShaderError(error.diagnostics)
        throw error
      }
    }

class PointFetchError extends ScoreShaderError {}

function pointDiagnostic(call: PlanetaryCall, message: string) {
  return { line: call.line, column: call.column, length: call.length, severity: 'error' as const, message }
}

export class EarthWorkspaceSession implements Commands {
  private readonly lifecycle = new AbortController()
  private readonly shared: EarthWorkspaceResources
  private renderer?: SurfaceRenderer
  private creating = false
  private surfaceFailed = false
  private world?: World
  private current?: { controller: AbortController; job: Job }
  private failed?: Job
  private resume?: Job
  private shownJob?: Job
  private wasRendered = false
  private completedFrame?: string
  private pendingFrame?: string
  private displayedMap = ''
  private projection: 'globe' | 'plane' = 'globe'
  private focusBody: SolarFocus = 'earth'
  private readonly sourcePoints = new Map<BodyId, Reference>()

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly assets: WorkspaceAssets,
    resources: EarthWorkspaceResources | undefined,
    private readonly initialView: { latitude: number; longitude: number },
    private readonly onUpdate: (changes: Partial<WorkspaceState>) => void,
    private readonly reportSourcePick: (body: BodyId, point: Pick<Reference, 'latitude' | 'longitude'>) => void,
  ) {
    this.shared = resources ?? createEarthWorkspaceResources(undefined, this.lifecycle.signal, assets)
  }

  start() {
    this.canvas.addEventListener('renderstatus', this.rendered)
    this.canvas.addEventListener('computedevicechange', this.deviceChanged)
    void this.startRenderer()
  }

  dispose() {
    this.canvas.removeEventListener('renderstatus', this.rendered)
    this.canvas.removeEventListener('computedevicechange', this.deviceChanged)
    this.lifecycle.abort()
    this.current?.controller.abort()
    this.releaseWorld()
    this.renderer?.destroy()
  }

  private update(changes: Partial<WorkspaceState>) {
    if (!this.lifecycle.signal.aborted) this.onUpdate(changes)
  }

  private reportFailure(message: string) {
    this.update({ error: message, status: '' })
  }

  place(reference: Reference) {
    const { body, latitude, longitude } = reference
    if (!coordinatesValid(latitude, longitude)) return
    this.sourcePoints.set(body, reference)
    this.renderer?.setSourcePoint(body, reference)
  }

  private async resolveShaderPoints(
    calls: readonly PlanetaryCall[],
    signal: AbortSignal,
  ): Promise<PlanetaryShaderData | undefined> {
    if (!calls.length) return
    const slots = new Map<string, number>()
    const unique: PlanetaryCall[] = []
    for (const call of calls) {
      const key = pointKey(canonicalPoint(call))
      if (!slots.has(key)) {
        slots.set(key, unique.length)
        unique.push(call)
      }
    }
    this.update({
      status: `Resolving ${unique.length === 1 ? '1 planetary point' : `${unique.length} planetary points`}…`,
    })
    const batch = new AbortController()
    const batchSignal = AbortSignal.any([signal, batch.signal])
    const samples: PlanetaryShaderSample[] = []
    let next = 0
    try {
      await Promise.all(
        Array.from({ length: Math.min(4, unique.length) }, async () => {
          while (next < unique.length) {
            batchSignal.throwIfAborted()
            const index = next++
            const call = unique[index]
            const point = canonicalPoint(call)
            try {
              const sample = await this.shared.readPoint(point, batchSignal)
              samples[index] = { ...point, measurements: sample.measurements, partial: sample.partial }
            } catch (error) {
              batchSignal.throwIfAborted()
              throw new PointFetchError([pointDiagnostic(call, `${referenceName(point)}: ${friendlyApiError(error)}`)])
            }
          }
        }),
      )
      return {
        samples,
        calls: calls.map(call => {
          const slot = slots.get(pointKey(canonicalPoint(call)))
          if (slot === undefined) throw new Error('Could not find the planetary point sample for this call.')
          return { body: call.body, offset: call.offset, length: call.endOffset - call.offset, slot }
        }),
      }
    } finally {
      batch.abort()
    }
  }

  private releaseWorld() {
    const previous = this.world
    this.world = undefined
    previous?.release()
  }

  private prepareWorld(device: GPUDevice) {
    if (this.world?.device === device) return this.world
    this.releaseWorld()
    const entry = this.shared.acquireWorld(device, {
      manifestUrl: scoreManifestUrl,
      readAsset: this.assets.readAsset,
    })
    this.world = entry
    this.update({ worldSettled: false, ...(!this.current && { status: 'Loading Earth data for live scoring…' }) })
    void entry.loading.then(
      () => {
        if (this.world === entry) this.update({ worldSettled: true, ...(!this.current && { status: '' }) })
      },
      error => {
        if (this.world !== entry || this.lifecycle.signal.aborted) return
        this.releaseWorld()
        this.update({ worldSettled: true })
        if (!this.current) this.reportFailure(`Could not load the Earth dataset. ${errorMessage(error)}`)
      },
    )
    return entry
  }

  private readonly mapStatus = () => {
    const mapName = this.canvas.dataset.scoreName ?? ''
    if (this.displayedMap === mapName) return
    this.displayedMap = mapName
    this.update({ mapName })
  }

  private readonly rendered = () => {
    if (!this.wasRendered) {
      this.wasRendered = true
      this.update({ ready: true })
    }
    const source = this.canvas.dataset.frameSource
    const size = this.canvas.dataset.renderSize
    const { clientWidth, clientHeight } = this.canvas
    const device = this.renderer?.computeDevice
    if (!source || !device) return
    const frame = `${source}/${size}`
    if (frame === this.completedFrame || frame === this.pendingFrame) return
    this.pendingFrame = frame
    void device.queue
      .onSubmittedWorkDone()
      .then(
        () => {
          if (
            this.renderer?.computeDevice !== device ||
            this.pendingFrame !== frame ||
            this.canvas.dataset.frameSource !== source ||
            this.canvas.dataset.renderSize !== size ||
            this.canvas.clientWidth !== clientWidth ||
            this.canvas.clientHeight !== clientHeight
          )
            return
          this.completedFrame = frame
          this.update({ frameSource: source })
        },
        error => {
          if (this.renderer?.computeDevice === device) {
            this.reportFailure(errorMessage(error))
            this.update({ surfaceFailed: true })
          }
        },
      )
      .finally(() => {
        if (this.pendingFrame === frame) this.pendingFrame = undefined
      })
  }

  private readonly deviceChanged = () => {
    if (!this.renderer || this.lifecycle.signal.aborted) return
    const device = this.renderer.computeDevice
    if (!device) {
      this.resume = this.current?.job ?? this.resume ?? this.shownJob
      this.current?.controller.abort()
      this.current = undefined
      this.releaseWorld()
      this.wasRendered = false
      this.completedFrame = this.pendingFrame = undefined
      this.displayedMap = ''
      this.update({
        ready: false,
        frameSource: undefined,
        surfaceFailed: false,
        worldSettled: false,
        mapName: '',
        busy: Boolean(this.resume),
        status: 'Recovering the Earth surface…',
        error: '',
      })
      return
    }
    this.prepareWorld(device)
    this.mapStatus()
    if (this.resume) {
      const job = this.resume
      this.resume = undefined
      void this.run(job)
    }
  }

  private async startRenderer() {
    if (this.creating) return
    this.creating = true
    this.surfaceFailed = false
    try {
      this.renderer?.destroy()
      this.renderer = undefined
      delete this.canvas.dataset.scoreName
      delete this.canvas.dataset.source
      delete this.canvas.dataset.frameSource
      const instance = await SurfaceRenderer.create(
        this.canvas,
        (selection, score) => {
          const inspection = selection && {
            latitude: selection.latitude,
            longitude: selection.longitude,
            elevation: selection.elevation ?? null,
            score,
          }
          this.update({ inspection })
        },
        error => {
          this.reportFailure(error.message)
          this.update({ surfaceFailed: true })
          if (!this.renderer?.computeDevice) this.update({ busy: false })
        },
        this.mapStatus,
        {
          signal: this.lifecycle.signal,
          acquireDevice: this.shared.acquireDevice,
          solar: {
            createScene: SolarScene.create,
            assetUrl: this.assets.url,
            loadTerrain: this.shared.acquireTerrain,
            onSourcePick: (body, point) => this.reportSourcePick(body, point),
          },
          assets: this.assets.url,
          loadTerrain: this.shared.acquireTerrain,
          onDevice: device => this.prepareWorld(device),
          initialView: this.initialView,
        },
      )
      if (this.lifecycle.signal.aborted) {
        instance.destroy()
        return
      }
      this.renderer = instance
      instance.focusSolarBody(this.focusBody)
      instance.setProjection(this.projection)
      for (const [body, point] of this.sourcePoints) instance.setSourcePoint(body, point)
      this.deviceChanged()
    } catch (error) {
      this.releaseWorld()
      if (!this.lifecycle.signal.aborted) {
        this.surfaceFailed = true
        console.error('Could not initialize WebGPU surface:', error)
        this.reportFailure(errorMessage(error))
        this.update({ busy: false, surfaceFailed: true })
      }
    } finally {
      this.creating = false
    }
  }

  private async run(job: Job) {
    this.current?.controller.abort()
    const controller = new AbortController()
    const { signal } = controller
    const attempt = { controller, job }
    const instance = this.renderer
    const device = instance?.computeDevice
    this.update({ shaderSource: job.source, shaderDiagnostics: [] })
    if (!instance || !device) {
      this.resume = job
      if (!this.surfaceFailed) this.update({ busy: true, error: '', status: 'Waiting for WebGPU…' })
      return
    }
    this.resume = undefined
    this.current = attempt
    this.failed = undefined
    this.update({ busy: true, error: '' })
    const entry = this.prepareWorld(device)
    try {
      const calls = (await analyzeShader?.(job.source, signal)) ?? []
      signal.throwIfAborted()
      const points = await this.resolveShaderPoints(calls, signal)
      signal.throwIfAborted()
      await raceAbort(entry.loading, signal).catch(error => {
        signal.throwIfAborted()
        throw new Error(`Could not load the Earth dataset. ${errorMessage(error)}`)
      })
      signal.throwIfAborted()
      const config = instance.scoreBankConfig
      if (!config) throw new Error('WebGPU is still initializing. Try again shortly.')
      startStartupSpan('first-score', 'prepare')
      this.update({ status: 'Scoring the Earth grid…' })
      const lease = await entry.acquireScore(job.source, config, signal, points)
      if (signal.aborted) {
        lease.release()
        signal.throwIfAborted()
      }
      instance.setSharedComputedScores(lease, {
        name: 'WGSL score map',
        description: 'Earth cells scored with the WGSL query.',
      })
      this.mapStatus()
      endStartupSpan('first-score')
      this.shownJob = job
      this.update({
        shaderActive: true,
        shaderPartial: Boolean(points?.samples.some(point => point.partial)),
        status: '',
      })
    } catch (error) {
      if (!signal.aborted) {
        const shaderDiagnostics: ScoreShaderError['diagnostics'] =
          error instanceof ScoreShaderError
            ? error.diagnostics
            : [{ line: 0, column: 0, length: 0, severity: 'error', message: errorMessage(error) }]
        if (error instanceof PointFetchError) {
          this.failed = job
          this.reportFailure('Could not resolve a planetary point in the query.')
        }
        this.update({ shaderDiagnostics, status: '' })
      }
    } finally {
      if (this.current === attempt) {
        this.current = undefined
        this.update({ busy: false })
      }
      controller.abort()
    }
  }

  async freezePoint(reference: Reference, signal: AbortSignal) {
    const sample = await this.shared.readPoint(reference, signal).catch(error => {
      signal.throwIfAborted()
      throw new Error(friendlyApiError(error))
    })
    signal.throwIfAborted()
    return {
      code: freezePlanetaryShaderPoint({
        ...canonicalPoint(reference),
        measurements: sample.measurements,
        partial: sample.partial,
      }),
      partial: sample.partial,
    }
  }

  focus(body: SolarFocus) {
    this.focusBody = body
    if (body !== 'earth') this.projection = 'globe'
    this.renderer?.focusSolarBody(body)
  }

  setProjection(value: 'globe' | 'plane') {
    this.projection = value
    this.renderer?.setProjection(value)
  }

  pickSourceAt(x: number, y: number) {
    return this.renderer?.pickSourceAt(x, y)
  }
  runShader(source: string) {
    void this.run({ source })
  }

  cancelShader() {
    if (this.failed) {
      this.failed = undefined
      this.update({ error: '' })
    }
    if (this.resume) {
      this.resume = undefined
      this.update({ busy: false, status: '' })
    }
    if (this.current) {
      this.current.controller.abort()
      this.current = undefined
      this.update({ busy: false, status: '' })
    }
  }

  retry() {
    if (!this.renderer?.computeDevice) {
      this.resume ??= this.failed ?? this.shownJob
      this.wasRendered = false
      this.completedFrame = this.pendingFrame = undefined
      this.update({
        ready: false,
        frameSource: undefined,
        surfaceFailed: false,
        worldSettled: false,
        mapName: '',
        error: '',
        status: 'Preparing the Earth surface…',
      })
      void this.startRenderer()
    } else if (this.failed) {
      void this.run(this.failed)
    } else {
      this.update({ error: '' })
      this.renderer.retrySolarTerrain()
      this.prepareWorld(this.renderer.computeDevice)
    }
  }
}
