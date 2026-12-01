import { SurfaceRenderer } from '../shader-test/renderer.ts'
import { type BootGraph, createBootGraph } from '../workspace/bootGraph.ts'
import type { EarthWorkspaceResources } from '../workspace/earthWorkspaceResources.ts'
import type { SolarBodies, SolarFrame } from '../workspace/solarCamera.ts'
import { SolarScene } from '../workspace/solarScene.ts'
import { scoreManifestUrl, type WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import {
  applyBlackHoleHoverWake,
  BlackHoleLensPass,
  computeBlackHoleGeometry,
  computeExitBlackHoleGeometry,
  computeLensedBoxMatrix3d,
  createBlackHoleCueState,
  updateBlackHoleCueState,
} from './blackHoleLens.ts'
import { type BridgeHeroState, isHeroPaused } from './bridgeHeroScroll.ts'
import { BridgeOverlay, type BridgeOverlayFrame } from './bridgeOverlay.ts'
import {
  BRIDGE_SITES,
  bridgeEndpoints,
  type BridgeSource,
  buildBridgeBodies,
  buildBridgeFrame,
  type Coordinates,
  HERO_BRIDGE_SCORE_SHADER,
  HERO_MOON_SCORE_SHADER,
  projectSkyBox,
} from './bridgeScene.ts'
import {
  ConstellationTitleOverlay,
  StardustCtaOverlay,
  type TitleFrame,
  type TitleStageRect,
} from './constellationTitle.ts'

type HeroVista = { earthTarget: Coordinates; bodies: SolarBodies; scoreReady: boolean }

// Keep EarthScore compute buffers warm briefly after hero reveal so clicking
// Explore reuses them immediately instead of re-decoding all 36 Zstd chunks,
// while still reclaiming ~500 MB VRAM for visitors who stay on the landing page.
const HERO_WORLD_WARM_TTL_MS = 45_000

function layoutOffsetInSticky(el: HTMLElement | null, root: HTMLElement | null) {
  if (!el || !root) return null
  let left = 0
  let top = 0
  let node: HTMLElement | null = el
  while (node && node !== root) {
    left += node.offsetLeft
    top += node.offsetTop
    node = node.offsetParent as HTMLElement | null
  }
  return { left, top, width: el.offsetWidth, height: el.offsetHeight }
}

type HeroOverlayBundle = {
  bridge: BridgeOverlay
  title: ConstellationTitleOverlay
  cta: StardustCtaOverlay
  lens: BlackHoleLensPass
}

async function createOverlays(device: GPUDevice, devSignal: AbortSignal): Promise<HeroOverlayBundle> {
  const results = await Promise.allSettled([
    BridgeOverlay.create(device),
    ConstellationTitleOverlay.create(device),
    StardustCtaOverlay.create(device),
    BlackHoleLensPass.create(device),
  ])
  const bridge = results[0].status === 'fulfilled' ? results[0].value : undefined
  const title = results[1].status === 'fulfilled' ? results[1].value : undefined
  const cta = results[2].status === 'fulfilled' ? results[2].value : undefined
  const lens = results[3].status === 'fulfilled' ? results[3].value : undefined
  if (bridge && title && cta && lens && !devSignal.aborted) return { bridge, title, cta, lens }

  bridge?.destroy()
  title?.destroy()
  cta?.destroy()
  lens?.destroy()
  const firstRejected = results.find(r => r.status === 'rejected')
  if (firstRejected) throw firstRejected.reason
  devSignal.throwIfAborted()
  throw new Error('Hero overlays unavailable')
}

type HeroLayout = {
  stickyRef: { current: HTMLElement | null }
  exitStickyRef: { current: HTMLElement | null }
  titleStageRef: { current: HTMLElement | null }
  ctaStageRef: { current: HTMLElement | null }
  exitCtaStageRef: { current: HTMLElement | null }
}

type HeroSceneCallbacks = {
  onReady: () => void
  setError: (error: string) => void
}

type HeroSceneOptions = HeroSceneCallbacks & {
  canvas: HTMLCanvasElement
  layout: HeroLayout
  state: BridgeHeroState
  assets: WorkspaceAssets
  resources: EarthWorkspaceResources
}

type ExistingRenderer = { instance: SurfaceRenderer; device: GPUDevice }
type WorldLease = ReturnType<EarthWorkspaceResources['acquireWorld']>
type HeroWorld = { lease: WorldLease; earth: Awaited<WorldLease['loading']> }
type HeroBootResources = {
  device?: ReturnType<EarthWorkspaceResources['acquireDevice']>
  world?: WorldLease
  overlays?: HeroOverlayBundle
}

class BridgeHeroScene {
  private readonly controller = new AbortController()
  private readonly signal = this.controller.signal
  private readonly reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
  private readonly pointerTarget = { x: 0, y: 0 }
  private readonly pointerSmooth = { x: 0, y: 0 }
  private cueHover = 0
  private lastCueTime = -1
  private readonly cueState = createBlackHoleCueState()
  private readonly layoutObserver = new ResizeObserver(() => this.syncRestLayout())

  private currentAspect: number
  private readonly vistas: Record<BridgeSource, HeroVista>
  private frameSource: BridgeSource = 'mars'
  private frameProgress = 0
  private renderer: SurfaceRenderer | undefined
  private overlay: BridgeOverlay | undefined
  private titleOverlay: ConstellationTitleOverlay | undefined
  private ctaOverlay: StardustCtaOverlay | undefined
  private blackHoleLens: BlackHoleLensPass | undefined
  private world: ReturnType<EarthWorkspaceResources['acquireWorld']> | undefined
  private worldReleaseTimer: number | undefined
  private notifiedReady = false
  private deviceController: AbortController | null = null
  private restTitleBox: ReturnType<typeof layoutOffsetInSticky> = null
  private restCtaBox: ReturnType<typeof layoutOffsetInSticky> = null
  private restExitCtaBox: ReturnType<typeof layoutOffsetInSticky> = null
  private readonly titleFrame: TitleFrame = {
    canvasRect: { left: 0, top: 0, width: 0, height: 0 },
    width: 0,
    height: 0,
    ratio: 1,
    timeSeconds: 0,
    reducedMotion: false,
  }
  private readonly titleStageRect: TitleStageRect = { leftPx: 0, topPx: 0, widthPx: 0, heightPx: 0 }
  private readonly bridgeFrame: BridgeOverlayFrame = {
    width: 0,
    height: 0,
    ratio: 1,
    timeSeconds: 0,
    reducedMotion: false,
  }

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly layout: HeroLayout,
    private readonly state: BridgeHeroState,
    private readonly assets: WorkspaceAssets,
    private readonly resources: EarthWorkspaceResources,
    private readonly callbacks: HeroSceneCallbacks,
  ) {
    this.currentAspect = Math.max(0.55, canvas.clientWidth / Math.max(1, canvas.clientHeight))
    const makeVista = (source: BridgeSource, earthTarget: Coordinates): HeroVista => ({
      earthTarget,
      bodies: buildBridgeBodies(this.currentAspect, source, earthTarget),
      scoreReady: false,
    })
    this.vistas = {
      mars: makeVista('mars', { latitude: -26.28, longitude: 15.55 }),
      moon: makeVista('moon', { latitude: 32.93, longitude: -114.67 }),
    }
    this.syncRestLayout()
  }

  start() {
    const { signal, canvas, layoutObserver } = this
    window.addEventListener('pointermove', this.onPointerMove, { passive: true, signal })
    window.addEventListener('pointerleave', this.onPointerLeave, { signal })
    for (const ref of Object.values(this.layout)) {
      if (ref.current) layoutObserver.observe(ref.current)
    }
    window.addEventListener('resize', this.syncRestLayout, { passive: true, signal })
    canvas.addEventListener('computedevicechange', this.onComputeDeviceChange, { signal })
    void this.bootHeroScene()
  }

  destroy() {
    this.controller.abort()
    this.layoutObserver.disconnect()
    this.releaseHeroDeviceResources()
    this.state.renderer = null
    this.renderer?.destroy()
  }

  private signalReady() {
    if (this.notifiedReady || this.signal.aborted) return
    this.notifiedReady = true
    this.callbacks.onReady()
  }

  private readonly onPointerMove = (event: PointerEvent) => {
    this.titleOverlay?.setPointer(event.clientX, event.clientY)
    this.ctaOverlay?.setPointer(event.clientX, event.clientY)
    if (this.reducedMotion.matches) return
    const width = Math.max(1, window.innerWidth)
    const height = Math.max(1, window.innerHeight)
    this.pointerTarget.x = (event.clientX / width) * 2 - 1
    this.pointerTarget.y = 1 - (event.clientY / height) * 2
  }
  private readonly onPointerLeave = () => {
    this.titleOverlay?.setPointer(null, null)
    this.ctaOverlay?.setPointer(null, null)
    this.state.cueHovered = false
    this.pointerTarget.x = 0
    this.pointerTarget.y = 0
  }

  private readonly syncRestLayout = () => {
    this.restTitleBox = layoutOffsetInSticky(this.layout.titleStageRef.current, this.layout.stickyRef.current)
    this.restCtaBox = layoutOffsetInSticky(this.layout.ctaStageRef.current, this.layout.stickyRef.current)
    this.restExitCtaBox = layoutOffsetInSticky(this.layout.exitCtaStageRef.current, this.layout.exitStickyRef.current)
    this.titleFrame.canvasRect = this.canvas.getBoundingClientRect()
  }

  private releaseHeroDeviceResources() {
    window.clearTimeout(this.worldReleaseTimer)
    this.worldReleaseTimer = undefined
    this.deviceController?.abort()
    this.deviceController = null
    this.state.ctaOverlay = null
    this.blackHoleLens?.destroy()
    this.blackHoleLens = undefined
    this.ctaOverlay?.destroy()
    this.ctaOverlay = undefined
    this.titleOverlay?.destroy()
    this.titleOverlay = undefined
    this.overlay?.destroy()
    this.overlay = undefined
    this.world?.release()
    this.world = undefined
    this.vistas.mars.scoreReady = false
    this.vistas.moon.scoreReady = false
  }

  private createHeroRenderer(devSignal: AbortSignal) {
    return SurfaceRenderer.create(
      this.canvas,
      () => undefined,
      err => {
        if (!this.signal.aborted) {
          this.callbacks.setError(err.message)
          this.signalReady()
        }
      },
      () => undefined,
      {
        signal: devSignal,
        acquireDevice: this.resources.acquireDevice,
        assets: this.assets.url,
        loadTerrain: this.resources.acquireTerrain,
        initialPhase: 'prepare',
        solar: {
          createScene: SolarScene.create,
          assetUrl: this.assets.url,
          loadTerrain: this.resources.acquireTerrain,
          onSourcePick: () => undefined,
        },
        hero: {
          bodies: this.vistas.mars.bodies,
          animate: true,
          options: {
            hdr: true,
            exposure: 1.06,
            bloom: 0.42,
            emission: 1.85,
            opacity: 0.84,
            contextFloor: 0.08,
            contextOpacity: 0.24,
            contourOpacity: 0.16,
            relief: 22,
            imagery: false,
          },
          frame: (aspect, timeSeconds) => this.buildFrame(aspect, timeSeconds),
          prepareOverlay: (encoder, frame, width, height, ratio, timeSeconds) =>
            this.prepareOverlay(encoder, frame, width, height, ratio, timeSeconds),
          drawOverlay: (pass, frame, width, height, ratio, timeSeconds) =>
            this.drawOverlay(pass, frame, width, height, ratio, timeSeconds),
          postScene: (encoder, sceneView, width, height, timeSeconds) =>
            this.postScene(encoder, sceneView, width, height, timeSeconds),
        },
      },
    )
  }

  private buildFrame(aspect: number, timeSeconds: number) {
    const { scrollProgress, exitProgress } = this.state
    const source = exitProgress > 0.001 ? 'moon' : 'mars'
    const sourceChanged = source !== this.frameSource
    this.frameSource = source
    this.frameProgress = source === 'moon' ? exitProgress : scrollProgress

    const aspectChanged = Math.abs(aspect - this.currentAspect) > 0.004
    if (aspectChanged) {
      this.currentAspect = aspect
      for (const body of ['mars', 'moon'] as const) {
        const vista = this.vistas[body]
        vista.bodies = buildBridgeBodies(aspect, body, vista.earthTarget)
      }
    }
    const solar = this.renderer?.solarScene
    if (solar && (sourceChanged || aspectChanged)) solar.bodies = this.vistas[source].bodies
    if (sourceChanged) this.renderer?.activateScoreSlot(source)

    this.pointerSmooth.x += (this.pointerTarget.x - this.pointerSmooth.x) * 0.06
    this.pointerSmooth.y += (this.pointerTarget.y - this.pointerSmooth.y) * 0.06
    const dt = this.lastCueTime < 0 ? 1 / 60 : Math.min(0.05, Math.max(0.001, timeSeconds - this.lastCueTime))
    this.lastCueTime = timeSeconds
    const targetHover = this.state.cueHovered ? 1 : 0
    const rate = targetHover > this.cueHover ? 5.2 : 3.8
    this.cueHover += (targetHover - this.cueHover) * (this.reducedMotion.matches ? 1 : 1 - Math.exp(-dt * rate))
    return buildBridgeFrame(
      aspect,
      timeSeconds,
      this.pointerSmooth,
      this.reducedMotion.matches,
      source,
      this.frameProgress,
    )
  }

  private cueVisibility() {
    return this.frameSource === 'moon'
      ? Math.max(0, Math.min(1, (this.frameProgress - 0.88) / 0.1))
      : Math.max(0, Math.min(1, 1 - this.frameProgress / 0.1))
  }

  private lensGeometry(width: number, height: number) {
    const inExit = this.frameSource === 'moon'
    const geometry = inExit ? computeExitBlackHoleGeometry : computeBlackHoleGeometry
    const geom = geometry(this.frameProgress, width / Math.max(1, height))
    return applyBlackHoleHoverWake(geom, this.cueHover * this.cueVisibility(), inExit, this.reducedMotion.matches)
  }

  private prepareOverlay(
    encoder: GPUCommandEncoder,
    frame: SolarFrame,
    width: number,
    height: number,
    ratio: number,
    timeSeconds: number,
  ) {
    const titleFrame = this.titleFrame
    const { canvasRect } = titleFrame
    if (canvasRect.width <= 1 || canvasRect.height <= 1) return
    const inExit = this.frameSource === 'moon'
    if (!inExit && this.frameProgress >= 0.96) return
    const scaleX = width / canvasRect.width
    const scaleY = height / canvasRect.height
    titleFrame.width = width
    titleFrame.height = height
    titleFrame.ratio = ratio
    titleFrame.timeSeconds = timeSeconds
    titleFrame.reducedMotion = this.reducedMotion.matches
    titleFrame.blackHole = this.lensGeometry(width, height)
    const ctaInkInset = { left: 6 / 378, top: 6 / 62, right: 372 / 378, bottom: 55 / 62 }
    const prepareSkyOverlay = (
      target: ConstellationTitleOverlay | StardustCtaOverlay | undefined,
      restBox: { left: number; top: number; width: number; height: number } | null,
      domEl: HTMLElement | null,
      warpDomWithLens: boolean,
    ) => {
      if (!target || !restBox) return
      const skyBox = projectSkyBox(restBox, canvasRect.width, canvasRect.height, frame)
      if (!skyBox) return
      if (domEl) {
        const lensedMatrix =
          warpDomWithLens && titleFrame.blackHole
            ? computeLensedBoxMatrix3d(
                restBox,
                skyBox,
                canvasRect.width,
                canvasRect.height,
                titleFrame.blackHole,
                ctaInkInset,
              )
            : null
        domEl.style.transform = lensedMatrix ?? `translate3d(${skyBox.dx.toFixed(2)}px, ${skyBox.dy.toFixed(2)}px, 0)`
      }
      const stageRect = this.titleStageRect
      stageRect.leftPx = skyBox.left * scaleX
      stageRect.topPx = skyBox.top * scaleY
      stageRect.widthPx = skyBox.width * scaleX
      stageRect.heightPx = skyBox.height * scaleY
      target.prepare(encoder, stageRect, titleFrame)
    }
    if (inExit) {
      prepareSkyOverlay(this.ctaOverlay, this.restExitCtaBox, this.layout.exitCtaStageRef.current, true)
    } else {
      prepareSkyOverlay(this.titleOverlay, this.restTitleBox, this.layout.titleStageRef.current, false)
      prepareSkyOverlay(this.ctaOverlay, this.restCtaBox, this.layout.ctaStageRef.current, true)
    }
  }

  private drawOverlay(
    pass: GPURenderPassEncoder,
    frame: SolarFrame,
    width: number,
    height: number,
    ratio: number,
    timeSeconds: number,
  ) {
    const inExit = this.frameSource === 'moon'
    if (!inExit && this.frameProgress >= 0.96) return
    const source = this.frameSource
    const vista = this.vistas[source]
    if (this.overlay && vista.scoreReady) {
      const displaced = this.renderer?.solarScene?.sourcePosition(source, BRIDGE_SITES[source])
      const endpoints = bridgeEndpoints(vista.bodies, source, vista.earthTarget, displaced)
      const overlayFrame = this.bridgeFrame
      overlayFrame.width = width
      overlayFrame.height = height
      overlayFrame.ratio = ratio
      overlayFrame.timeSeconds = timeSeconds
      overlayFrame.reducedMotion = this.reducedMotion.matches
      overlayFrame.mirror = inExit
      this.overlay.draw(pass, frame, endpoints, overlayFrame)
    }
    if (!inExit) this.titleOverlay?.draw(pass)
    this.ctaOverlay?.draw(pass)
  }

  private postScene(
    encoder: GPUCommandEncoder,
    sceneView: GPUTextureView,
    width: number,
    height: number,
    timeSeconds: number,
  ) {
    if (!this.blackHoleLens) return null
    const geom = this.lensGeometry(width, height)
    const cueOpacity = this.cueVisibility()
    const cue = updateBlackHoleCueState(
      this.cueState,
      this.frameSource === 'moon',
      cueOpacity,
      this.cueHover * cueOpacity,
      this.titleFrame.ratio || window.devicePixelRatio || 1,
      this.reducedMotion.matches,
    )
    return this.blackHoleLens.apply(encoder, sceneView, { width, height, timeSeconds, geom, cue })
  }

  private registerCriticalTasks(boot: BootGraph, attempt: HeroBootResources, existing?: ExistingRenderer) {
    const isInitial = !existing
    boot.task('hero-device', {
      recordTiming: false,
      run: async () => {
        if (existing) return existing.device
        attempt.device = this.resources.acquireDevice()
        const { device } = await attempt.device.ready
        return device
      },
    })

    boot.task('hero-renderer', {
      recordTiming: isInitial,
      run: async ({ signal: s }) => {
        if (existing) return existing.instance
        const instance = await this.createHeroRenderer(s)
        if (s.aborted) {
          instance.destroy()
          s.throwIfAborted()
        }
        this.renderer = instance
        this.state.renderer = instance
        instance.setPaused(isHeroPaused(this.state))
        return instance
      },
    })

    boot.task('hero-overlays', {
      after: ['hero-device'],
      recordTiming: isInitial,
      run: async ({ get, signal: s }) => {
        const bundle = await createOverlays(get<GPUDevice>('hero-device'), s)
        attempt.overlays = bundle
        return bundle
      },
    })

    boot.task('hero-world', {
      after: ['hero-device'],
      recordTiming: false,
      run: async ({ get }) => {
        const dev = get<GPUDevice>('hero-device')
        const lease = this.resources.acquireWorld(dev, {
          manifestUrl: scoreManifestUrl,
          readAsset: this.assets.readAsset,
        })
        attempt.world = lease
        this.world = lease
        const earth = await lease.loading
        return { lease, earth }
      },
    })
  }

  private registerScoreTasks(boot: BootGraph, isInitial: boolean) {
    boot.task('hero-score', {
      after: ['hero-renderer', 'hero-world'],
      recordTiming: isInitial,
      run: async ({ get, signal: s }) => {
        const instance = get<SurfaceRenderer>('hero-renderer')
        const { lease } = get<HeroWorld>('hero-world')
        const config = instance.scoreBankConfig
        if (!config) throw new Error('WebGPU is still initializing. Try again shortly.')
        const scoreLease = await lease.acquireScore(HERO_BRIDGE_SCORE_SHADER, config, s)
        if (s.aborted) {
          scoreLease.release()
          s.throwIfAborted()
        }
        instance.cacheSharedComputedScores('mars', scoreLease, {
          name: 'Jezero Crater analogue',
          description: 'Arid basin floors enclosed by rugged regional relief',
        })
        instance.activateScoreSlot('mars')
      },
    })

    // Precompute the bottom Moon -> Earth Apollo 11 analogue behind the loading screen while
    // planetary assets and Atlas imagery settle, so scrolling never competes with EarthScore compute.
    boot.task('hero-exit-score', {
      after: ['hero-score'],
      recordTiming: false,
      run: async ({ get, signal: s }) => {
        const instance = get<SurfaceRenderer>('hero-renderer')
        const { lease } = get<HeroWorld>('hero-world')
        const config = instance.scoreBankConfig
        if (!config) return
        try {
          const scoreLease = await lease.acquireScore(HERO_MOON_SCORE_SHADER, config, s)
          if (s.aborted) {
            scoreLease.release()
            return
          }
          const bestMoon = instance.cacheSharedComputedScores('moon', scoreLease, {
            name: 'Tranquility Base analogue',
            description: 'Flat exposed plains matching the Apollo 11 landing ellipse',
          })
          if (bestMoon && !s.aborted) this.updateVistaLocation('moon', bestMoon)
          this.vistas.moon.scoreReady = true
          if (this.state.exitProgress > 0.001) {
            instance.setHeroBodies(this.vistas.moon.bodies)
            instance.activateScoreSlot('moon')
          }
        } catch (error) {
          if (s.aborted) throw error
          console.warn('Could not precompute exit score:', error)
        }
      },
    })
  }

  private registerSceneTasks(boot: BootGraph, isInitial: boolean) {
    boot.task('hero-terrain', {
      after: ['hero-renderer'],
      recordTiming: false,
      run: ({ get, signal: s }) => get<SurfaceRenderer>('hero-renderer').waitForTerrainReady(s),
    })

    boot.task('hero-sky', {
      after: ['hero-renderer'],
      recordTiming: isInitial,
      run: ({ get, signal: s }) => get<SurfaceRenderer>('hero-renderer').solarScene?.whenSkySettled(s),
    })

    boot.task('hero-planets', {
      after: ['hero-renderer'],
      recordTiming: isInitial,
      run: ({ get, signal: s }) => get<SurfaceRenderer>('hero-renderer').solarScene?.whenTerrainSettled(s),
    })
  }

  private publishOverlays(bundle: HeroOverlayBundle) {
    this.overlay = bundle.bridge
    this.titleOverlay = bundle.title
    this.ctaOverlay = bundle.cta
    this.blackHoleLens = bundle.lens
    this.state.ctaOverlay = bundle.cta
  }

  private publishBestLocation(instance: SurfaceRenderer) {
    const best = instance.bestScoreLocation
    if (best) {
      this.updateVistaLocation('mars', best)
      if (this.state.exitProgress <= 0.001) instance.setHeroBodies(this.vistas.mars.bodies)
    }
    this.vistas.mars.scoreReady = true
  }

  private updateVistaLocation(source: BridgeSource, { latitude, longitude }: Coordinates) {
    const vista = this.vistas[source]
    vista.earthTarget = { latitude, longitude }
    vista.bodies = buildBridgeBodies(this.currentAspect, source, vista.earthTarget)
  }

  private retainWorld(retainedWorld: WorldLease) {
    window.clearTimeout(this.worldReleaseTimer)
    this.worldReleaseTimer = window.setTimeout(() => {
      this.worldReleaseTimer = undefined
      if (this.world === retainedWorld) {
        this.world = undefined
        retainedWorld.release()
      }
    }, HERO_WORLD_WARM_TTL_MS)
  }

  // Run independent GPU startup tasks in parallel, then fence the first frame before reveal.
  private async bootHeroScene(existing?: ExistingRenderer) {
    this.releaseHeroDeviceResources()
    const localController = new AbortController()
    this.deviceController = localController
    const devSignal = AbortSignal.any([this.signal, localController.signal])
    const boot = createBootGraph(devSignal, 'prepare')
    const isInitial = !existing
    const attempt: HeroBootResources = {}

    try {
      existing?.instance.setPhase('prepare')
      this.registerCriticalTasks(boot, attempt, existing)
      this.registerScoreTasks(boot, isInitial)
      this.registerSceneTasks(boot, isInitial)
      await boot.ready('critical')
      devSignal.throwIfAborted()

      const instance = boot.get<SurfaceRenderer>('hero-renderer')
      this.publishOverlays(boot.get<HeroOverlayBundle>('hero-overlays'))
      attempt.overlays = undefined
      this.publishBestLocation(instance)

      await boot.task('hero-settle', {
        phase: 'settle',
        recordTiming: isInitial,
        run: ({ signal }) => instance.settleFrame(signal),
      })
      devSignal.throwIfAborted()

      if (attempt.world) {
        this.retainWorld(attempt.world)
        attempt.world = undefined
      }
      instance.setPhase('live')
      this.signalReady()
      boot.startBackground()
    } catch (cause) {
      this.releaseBootResources(attempt)
      if (!devSignal.aborted) {
        console.error('Could not initialize hero scene:', cause)
        this.callbacks.setError(cause instanceof Error ? cause.message : String(cause))
        this.renderer?.setPhase('live')
        this.signalReady()
      }
    } finally {
      attempt.device?.release()
    }
  }

  private releaseBootResources(attempt: HeroBootResources) {
    if (attempt.overlays) {
      attempt.overlays.bridge.destroy()
      attempt.overlays.title.destroy()
      attempt.overlays.cta.destroy()
      attempt.overlays.lens.destroy()
    }
    if (attempt.world) {
      attempt.world.release()
      if (this.world === attempt.world) this.world = undefined
      attempt.world = undefined
    }
  }

  private readonly onComputeDeviceChange = () => {
    if (this.signal.aborted || !this.renderer) return
    const nextDevice = this.renderer.computeDevice
    if (!nextDevice) {
      this.releaseHeroDeviceResources()
      return
    }
    void this.bootHeroScene({ instance: this.renderer, device: nextDevice })
  }
}

export function bindBridgeHeroScene({ canvas, layout, state, assets, resources, onReady, setError }: HeroSceneOptions) {
  const scene = new BridgeHeroScene(canvas, layout, state, assets, resources, { onReady, setError })
  scene.start()
  return () => scene.destroy()
}
