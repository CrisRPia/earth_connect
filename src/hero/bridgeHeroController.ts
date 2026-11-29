import { SurfaceRenderer } from '../shader-test/renderer.ts'
import { type BootGraph, createBootGraph } from '../workspace/bootGraph.ts'
import type { EarthWorkspaceResources } from '../workspace/earthWorkspaceResources.ts'
import type { SolarBodies, SolarFrame } from '../workspace/solarCamera.ts'
import { SolarScene } from '../workspace/solarScene.ts'
import { scoreManifestUrl, type WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { BlackHoleLensPass, computeBlackHoleGeometry, computeExitBlackHoleGeometry } from './blackHoleLens.ts'
import type { BridgeHeroState } from './bridgeHeroScroll.ts'
import { BridgeOverlay } from './bridgeOverlay.ts'
import {
  bridgeEndpoints,
  buildBridgeBodies,
  buildBridgeFrame,
  buildExitMoonBodies,
  buildExitMoonFrame,
  HERO_BRIDGE_SCORE_SHADER,
  HERO_MARS_SITE,
  HERO_MOON_SCORE_SHADER,
  HERO_MOON_SITE,
  moonBridgeEndpoints,
  projectSkyBox,
} from './bridgeScene.ts'
import { ConstellationTitleOverlay, StardustCtaOverlay } from './constellationTitle.ts'

type Coordinates = { latitude: number; longitude: number }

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
  const firstRejected = results.find(r => r.status === 'rejected')
  if (firstRejected && firstRejected.status === 'rejected') {
    bridge?.destroy()
    title?.destroy()
    cta?.destroy()
    lens?.destroy()
    throw firstRejected.reason
  }
  if (devSignal.aborted) {
    bridge?.destroy()
    title?.destroy()
    cta?.destroy()
    lens?.destroy()
    devSignal.throwIfAborted()
  }
  return { bridge: bridge!, title: title!, cta: cta!, lens: lens! }
}

type HeroLayout = {
  stickyRef: { current: HTMLElement | null }
  exitStickyRef: { current: HTMLElement | null }
  titleStageRef: { current: HTMLElement | null }
  ctaStageRef: { current: HTMLElement | null }
  exitCtaStageRef: { current: HTMLElement | null }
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
  private readonly layoutObserver = new ResizeObserver(() => this.syncRestLayout())

  private earthTarget: Coordinates = { latitude: -26.28, longitude: 15.55 }
  private moonEarthTarget: Coordinates = { latitude: 32.93, longitude: -114.67 }
  private currentAspect: number
  private currentBodies: SolarBodies
  private currentExitBodies: SolarBodies
  private showingExit = false
  private renderer: SurfaceRenderer | undefined
  private overlay: BridgeOverlay | undefined
  private titleOverlay: ConstellationTitleOverlay | undefined
  private ctaOverlay: StardustCtaOverlay | undefined
  private blackHoleLens: BlackHoleLensPass | undefined
  private world: ReturnType<EarthWorkspaceResources['acquireWorld']> | undefined
  private worldReleaseTimer: number | undefined
  private notifiedReady = false
  private scoreReady = false
  private moonScoreReady = false
  private deviceController: AbortController | null = null
  private restTitleBox: ReturnType<typeof layoutOffsetInSticky> = null
  private restCtaBox: ReturnType<typeof layoutOffsetInSticky> = null
  private restExitCtaBox: ReturnType<typeof layoutOffsetInSticky> = null
  private cachedCanvasRect!: DOMRect

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly layout: HeroLayout,
    private readonly state: BridgeHeroState,
    private readonly assets: WorkspaceAssets,
    private readonly resources: EarthWorkspaceResources,
    private readonly onReady: () => void,
    private readonly setError: (error: string) => void,
  ) {
    this.currentAspect = Math.max(0.55, canvas.clientWidth / Math.max(1, canvas.clientHeight))
    this.currentBodies = buildBridgeBodies(this.currentAspect, this.earthTarget)
    this.currentExitBodies = buildExitMoonBodies(this.currentAspect, this.moonEarthTarget)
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
    this.state.rendererRef.current = null
    this.renderer?.destroy()
  }

  private signalReady() {
    if (this.notifiedReady || this.signal.aborted) return
    this.notifiedReady = true
    this.onReady()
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
    this.pointerTarget.x = 0
    this.pointerTarget.y = 0
  }

  private readonly syncRestLayout = () => {
    this.restTitleBox = layoutOffsetInSticky(this.layout.titleStageRef.current, this.layout.stickyRef.current)
    this.restCtaBox = layoutOffsetInSticky(this.layout.ctaStageRef.current, this.layout.stickyRef.current)
    this.restExitCtaBox = layoutOffsetInSticky(this.layout.exitCtaStageRef.current, this.layout.exitStickyRef.current)
    this.cachedCanvasRect = this.canvas.getBoundingClientRect()
  }

  private releaseHeroDeviceResources() {
    window.clearTimeout(this.worldReleaseTimer)
    this.worldReleaseTimer = undefined
    this.deviceController?.abort()
    this.deviceController = null
    this.state.ctaOverlayRef.current = null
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
    this.scoreReady = false
    this.moonScoreReady = false
  }

  private createHeroRenderer(devSignal: AbortSignal) {
    return SurfaceRenderer.create(
      this.canvas,
      () => undefined,
      err => {
        if (!this.signal.aborted) {
          this.setError(err.message)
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
          bodies: this.currentBodies,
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
    const inExit = this.state.exitProgressRef.current > 0.001
    if (Math.abs(aspect - this.currentAspect) > 0.004) {
      this.currentAspect = aspect
      this.currentBodies = buildBridgeBodies(aspect, this.earthTarget)
      this.currentExitBodies = buildExitMoonBodies(aspect, this.moonEarthTarget)
      const solar = this.renderer?.solarScene
      if (solar) solar.bodies = inExit ? this.currentExitBodies : this.currentBodies
    }
    if (inExit !== this.showingExit) {
      this.showingExit = inExit
      const solar = this.renderer?.solarScene
      if (solar) solar.bodies = inExit ? this.currentExitBodies : this.currentBodies
      this.renderer?.activateScoreSlot(inExit ? 'moon' : 'mars')
    }
    this.pointerSmooth.x += (this.pointerTarget.x - this.pointerSmooth.x) * 0.06
    this.pointerSmooth.y += (this.pointerTarget.y - this.pointerSmooth.y) * 0.06
    if (inExit) {
      return buildExitMoonFrame(
        aspect,
        timeSeconds,
        this.pointerSmooth,
        this.reducedMotion.matches,
        this.state.exitProgressRef.current,
      )
    }
    return buildBridgeFrame(
      aspect,
      timeSeconds,
      this.pointerSmooth,
      this.reducedMotion.matches,
      this.state.scrollProgressRef.current,
    )
  }

  private prepareOverlay(
    encoder: GPUCommandEncoder,
    frame: SolarFrame,
    width: number,
    height: number,
    ratio: number,
    timeSeconds: number,
  ) {
    const canvasRect = this.cachedCanvasRect
    if (canvasRect.width <= 1 || canvasRect.height <= 1) return
    const inExit = this.state.exitProgressRef.current > 0.001
    if (this.state.scrollProgressRef.current >= 0.96 && !inExit) return
    const scaleX = width / canvasRect.width
    const scaleY = height / canvasRect.height
    const lensGeom = inExit
      ? computeExitBlackHoleGeometry(this.state.exitProgressRef.current, width / Math.max(1, height))
      : computeBlackHoleGeometry(this.state.scrollProgressRef.current, width / Math.max(1, height))
    const prepareSkyOverlay = (
      target: ConstellationTitleOverlay | StardustCtaOverlay | undefined,
      restBox: { left: number; top: number; width: number; height: number } | null,
      domEl: HTMLElement | null,
    ) => {
      if (!target || !restBox) return
      const skyBox = projectSkyBox(restBox, canvasRect.width, canvasRect.height, frame)
      if (!skyBox) return
      if (domEl) domEl.style.transform = `translate3d(${skyBox.dx.toFixed(2)}px, ${skyBox.dy.toFixed(2)}px, 0)`
      target.prepare(
        encoder,
        {
          leftPx: skyBox.left * scaleX,
          topPx: skyBox.top * scaleY,
          widthPx: skyBox.width * scaleX,
          heightPx: skyBox.height * scaleY,
        },
        canvasRect,
        width,
        height,
        ratio,
        timeSeconds,
        this.reducedMotion.matches,
        1,
        lensGeom,
      )
    }
    if (inExit) {
      prepareSkyOverlay(this.ctaOverlay, this.restExitCtaBox, this.layout.exitCtaStageRef.current)
    } else {
      prepareSkyOverlay(this.titleOverlay, this.restTitleBox, this.layout.titleStageRef.current)
      prepareSkyOverlay(this.ctaOverlay, this.restCtaBox, this.layout.ctaStageRef.current)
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
    const inExit = this.state.exitProgressRef.current > 0.001
    if (this.state.scrollProgressRef.current >= 0.96 && !inExit) return
    if (inExit) {
      if (this.overlay && this.moonScoreReady) {
        const moonLocal = this.renderer?.solarScene?.sourcePosition('moon', HERO_MOON_SITE)
        const endpoints = moonBridgeEndpoints(this.currentExitBodies, this.moonEarthTarget, moonLocal)
        this.overlay.draw(
          pass,
          frame,
          endpoints,
          width,
          height,
          ratio,
          timeSeconds,
          this.reducedMotion.matches,
          1,
          true,
        )
      }
      this.ctaOverlay?.draw(pass)
      return
    }
    if (this.overlay && this.scoreReady) {
      const marsLocal = this.renderer?.solarScene?.sourcePosition('mars', HERO_MARS_SITE)
      const endpoints = bridgeEndpoints(this.currentBodies, this.earthTarget, marsLocal)
      this.overlay.draw(pass, frame, endpoints, width, height, ratio, timeSeconds, this.reducedMotion.matches, 1)
    }
    this.titleOverlay?.draw(pass)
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
    const aspect = width / Math.max(1, height)
    if (this.state.exitProgressRef.current > 0.001) {
      const exitGeom = computeExitBlackHoleGeometry(this.state.exitProgressRef.current, aspect)
      return this.blackHoleLens.apply(encoder, sceneView, width, height, timeSeconds, exitGeom)
    }
    const geom = computeBlackHoleGeometry(this.state.scrollProgressRef.current, aspect)
    return this.blackHoleLens.apply(encoder, sceneView, width, height, timeSeconds, geom)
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
        this.state.rendererRef.current = instance
        instance.setPaused(
          this.state.leavingRef.current || this.state.openingRef.current || this.state.scrollPausedRef.current,
        )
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
        const { lease, earth } = get<HeroWorld>('hero-world')
        await lease.publish(async () => {
          s.throwIfAborted()
          await earth.dispatchShader(HERO_BRIDGE_SCORE_SHADER, s)
          s.throwIfAborted()
          await instance.cacheComputedScores(
            'mars',
            earth,
            {
              name: 'Jezero Crater analogue',
              description: 'Arid basin floors enclosed by rugged regional relief',
            },
            s,
          )
          instance.activateScoreSlot('mars')
        })
      },
    })

    // Compute the bottom Moon -> Earth Apollo 11 analogue in the background right after hero reveal
    // while the EarthScore compute buffers are still warm, adding zero startup latency.
    boot.task('hero-exit-score', {
      tier: 'background',
      after: ['hero-score'],
      recordTiming: false,
      run: async ({ get, signal: s }) => {
        const instance = get<SurfaceRenderer>('hero-renderer')
        const { lease, earth } = get<HeroWorld>('hero-world')
        await lease.publish(async () => {
          s.throwIfAborted()
          await earth.dispatchShader(HERO_MOON_SCORE_SHADER, s)
          s.throwIfAborted()
          const bestMoon = await instance.cacheComputedScores(
            'moon',
            earth,
            {
              name: 'Tranquility Base analogue',
              description: 'Flat exposed plains matching the Apollo 11 landing ellipse',
            },
            s,
          )
          if (bestMoon && !s.aborted) {
            this.moonEarthTarget = { latitude: bestMoon.latitude, longitude: bestMoon.longitude }
            this.currentExitBodies = buildExitMoonBodies(this.currentAspect, this.moonEarthTarget)
          }
        })
        if (s.aborted) return
        this.moonScoreReady = true
        if (this.state.exitProgressRef.current > 0.001) {
          instance.setHeroBodies(this.currentExitBodies)
          instance.activateScoreSlot('moon')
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
    this.state.ctaOverlayRef.current = bundle.cta
  }

  private publishBestLocation(instance: SurfaceRenderer) {
    const best = instance.bestScoreLocation
    if (best) {
      this.earthTarget = { latitude: best.latitude, longitude: best.longitude }
      this.currentBodies = buildBridgeBodies(this.currentAspect, this.earthTarget)
      if (this.state.exitProgressRef.current <= 0.001) instance.setHeroBodies(this.currentBodies)
    }
    this.scoreReady = true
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
        this.setError(cause instanceof Error ? cause.message : String(cause))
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

export function bindBridgeHeroScene(
  canvas: HTMLCanvasElement,
  layout: HeroLayout,
  state: BridgeHeroState,
  assets: WorkspaceAssets,
  resources: EarthWorkspaceResources,
  onReady: () => void,
  setError: (error: string) => void,
) {
  const scene = new BridgeHeroScene(canvas, layout, state, assets, resources, onReady, setError)
  scene.start()
  return () => scene.destroy()
}
