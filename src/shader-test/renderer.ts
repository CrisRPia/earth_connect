import { type Selection } from './geometry.ts'
import type { EarthScore } from '../earth-score/index.ts'
import type { SolarBodies, SolarFocus, SourceBody } from '../workspace/solarCamera.ts'
import type { SolarScene, SourcePoint } from '../workspace/solarScene.ts'
import type { Options, ScoreDescription, RenderPhase, RendererSettings, SurfaceCallbacks } from './surfaceTypes.ts'
import { SurfaceState } from './surfaceState.ts'
import { viewRotation } from './surfaceView.ts'

export type { HeroStage, RenderPhase } from './surfaceTypes.ts'

export class SurfaceRenderer {
  private readonly state: SurfaceState
  readonly options: Options

  private constructor(canvas: HTMLCanvasElement, callbacks: SurfaceCallbacks, settings: RendererSettings) {
    this.state = new SurfaceState(canvas, callbacks, settings)
    this.options = this.state.options
  }

  static async create(
    canvas: HTMLCanvasElement,
    onPick: (selection: Selection | null, score: number | null) => void,
    onError: (error: Error) => void,
    onStatus: (status: string) => void,
    settings: RendererSettings = {},
  ) {
    const { signal, initialView } = settings
    signal?.throwIfAborted()
    const renderer = new SurfaceRenderer(canvas, { onPick, onError, onStatus }, settings)
    if (initialView)
      renderer.state.rotation = viewRotation(
        (initialView.longitude * Math.PI) / 180,
        (initialView.latitude * Math.PI) / 180,
      )
    const cancel = () => renderer.destroy()
    signal?.addEventListener('abort', cancel, { once: true })
    try {
      await renderer.state.resources.initialize()
      signal?.throwIfAborted()
      return renderer
    } catch (error) {
      renderer.destroy()
      throw error
    } finally {
      signal?.removeEventListener('abort', cancel)
    }
  }

  get matchingScoreCount() {
    return this.state.scores.matchingScoreCount
  }

  get computeDevice(): GPUDevice | null {
    return this.state.resources.computeDevice
  }

  get solarScene(): SolarScene | undefined {
    return this.state.resources.solarScene
  }

  get bestScoreLocation(): { latitude: number; longitude: number; score: number } | null {
    return this.state.scores.bestScoreLocation
  }

  setHeroBodies(bodies: SolarBodies) {
    this.state.frameLoop.setHeroBodies(bodies)
  }

  setPaused(paused: boolean) {
    this.state.frameLoop.setPaused(paused)
  }

  setPhase(phase: RenderPhase) {
    this.state.frameLoop.setPhase(phase)
  }

  waitForTerrainReady(signal?: AbortSignal): Promise<void> {
    return this.state.resources.waitForTerrainReady(signal)
  }

  settleFrame(signal?: AbortSignal): Promise<void> {
    return this.state.frameLoop.settleFrame(signal)
  }

  invalidateHeroFrame() {
    this.state.frameLoop.invalidateHeroFrame()
  }

  cacheComputedScores(
    slot: string,
    earth: EarthScore,
    score: ScoreDescription,
    signal?: AbortSignal,
  ): Promise<{ latitude: number; longitude: number; score: number } | null> {
    return this.state.scores.cacheComputedScores(slot, earth, score, signal)
  }

  activateScoreSlot(slot: string): boolean {
    return this.state.scores.activateScoreSlot(slot)
  }

  setComputedScores(earth: EarthScore, score: ScoreDescription, signal?: AbortSignal) {
    return this.state.scores.setComputedScores(earth, score, signal)
  }

  update(options: Partial<Options>) {
    this.state.view.update(options)
  }

  resetCamera() {
    this.state.view.resetCamera()
  }

  focusSolarBody(focus: SolarFocus) {
    this.state.view.focusSolarBody(focus)
  }

  setSourcePoint(body: SourceBody, point: SourcePoint) {
    this.state.picking.setSourcePoint(body, point)
  }

  retrySolarTerrain() {
    this.state.resources.retrySolarTerrain()
  }

  setProjection(projection: 'globe' | 'plane') {
    this.state.view.setProjection(projection)
  }

  focusBest() {
    this.state.scores.focusBest()
  }

  pickSourceAt(clientX: number, clientY: number) {
    return this.state.picking.pickSourceAt(clientX, clientY)
  }

  destroy() {
    this.state.resources.destroy()
  }
}
