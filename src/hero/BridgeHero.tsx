import { useEffect, useRef, useState } from 'react'
import { SurfaceRenderer } from '../shader-test/renderer.ts'
import { createBootGraph } from '../workspace/bootGraph.ts'
import type { EarthWorkspaceResources } from '../workspace/earthWorkspaceResources.ts'
import type { SolarBodies } from '../workspace/solarCamera.ts'
import { SolarScene } from '../workspace/solarScene.ts'
import { scoreManifestUrl, type WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { BlackHoleLensPass, computeBlackHoleGeometry, computeExitBlackHoleGeometry } from './blackHoleLens.ts'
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
import { HeroTitle } from './HeroTitle.tsx'
import { LandingEditorial } from './LandingEditorial.tsx'
import './style.css'

type Coordinates = { latitude: number; longitude: number }

const HERO_SCROLL_CUE_MS = 1950
// Keep EarthScore compute buffers warm briefly after hero reveal so clicking
// Explore reuses them immediately instead of re-decoding all 36 Zstd chunks,
// while still reclaiming ~500 MB VRAM for visitors who stay on the landing page.
const HERO_WORLD_WARM_TTL_MS = 45_000

export function BridgeHero({
  assets,
  resources,
  leaving,
  opening = false,
  onPrefetchWorkspace,
  onOpenWorkspace,
  onReady,
}: {
  assets: WorkspaceAssets
  resources: EarthWorkspaceResources
  leaving: boolean
  opening?: boolean
  onPrefetchWorkspace?: () => void
  onOpenWorkspace: () => void
  onReady: () => void
}) {
  const scrollerRef = useRef<HTMLElement>(null)
  const trackRef = useRef<HTMLDivElement>(null)
  const exitTrackRef = useRef<HTMLDivElement>(null)
  const exitStickyRef = useRef<HTMLDivElement>(null)
  const stickyRef = useRef<HTMLDivElement>(null)
  const siteShellRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const titleStageRef = useRef<HTMLDivElement>(null)
  const ctaStageRef = useRef<HTMLAnchorElement>(null)
  const exitCtaStageRef = useRef<HTMLAnchorElement>(null)
  const scrollCueRef = useRef<HTMLButtonElement>(null)
  const exitScrollCueRef = useRef<HTMLButtonElement>(null)
  const cancelScrollAnimRef = useRef<(() => void) | null>(null)
  const rendererRef = useRef<SurfaceRenderer | null>(null)
  const ctaOverlayRef = useRef<StardustCtaOverlay | null>(null)
  const scrollProgressRef = useRef(0)
  const exitProgressRef = useRef(0)
  const scrollPausedRef = useRef(false)
  const leavingRef = useRef(leaving)
  const openingRef = useRef(opening)
  const onReadyRef = useRef(onReady)
  const [error, setError] = useState('')

  useEffect(() => {
    leavingRef.current = leaving
    openingRef.current = opening
    rendererRef.current?.setPaused(leaving || opening || scrollPausedRef.current)
  }, [leaving, opening])

  useEffect(() => {
    onReadyRef.current = onReady
  }, [onReady])

  useEffect(() => {
    const scroller = scrollerRef.current
    const track = trackRef.current
    const exitTrack = exitTrackRef.current
    const sticky = stickyRef.current
    const siteShell = siteShellRef.current
    if (!scroller || !track || !exitTrack || !sticky || !siteShell) return

    const syncScroll = () => {
      // Measure the sticky hero viewport and actual CSS runway so DOM clip and GPU lens stay aligned.
      const vh = Math.max(1, sticky.clientHeight)
      const vw = Math.max(1, sticky.clientWidth)
      const runway = Math.max(1, track.offsetHeight - sticky.offsetHeight)
      const progress = Math.max(0, Math.min(1, scroller.scrollTop / runway))
      const prevProgress = scrollProgressRef.current
      scrollProgressRef.current = progress

      const siteRect = siteShell.getBoundingClientRect()
      const exitStartBottom = vh * 1.12
      const exitEndBottom = Math.min(-vh * 0.5, vh - exitTrack.offsetHeight + 4)
      const exitProgress =
        progress >= 0.96
          ? Math.max(0, Math.min(1, (exitStartBottom - siteRect.bottom) / Math.max(1, exitStartBottom - exitEndBottom)))
          : 0
      const prevExit = exitProgressRef.current
      exitProgressRef.current = exitProgress

      const geom = computeBlackHoleGeometry(progress, vw / vh)
      const cxPx = geom.cx * vw
      const cyPx = geom.cy * vh
      // Match blackHole.wgsl's aspect-scaled distance metric exactly, including outside the aspect clamp.
      const rxPx = (geom.rh / geom.aspect) * vw
      const ryPx = geom.rh * vh

      if (exitProgress > 0.001) {
        const exitGeom = computeExitBlackHoleGeometry(exitProgress, vw / vh)
        const exCxPx = exitGeom.cx * vw
        const exCyPx = exitGeom.cy * vh
        const exRxPx = (exitGeom.rh / exitGeom.aspect) * vw
        const exRyPx = exitGeom.rh * vh
        const innerRx = Math.max(0, exRxPx - 4)
        const innerRy = Math.max(0, exRyPx - 4)
        const localCyPx = exCyPx - siteRect.top
        siteShell.style.clipPath = `ellipse(${innerRx.toFixed(1)}px ${innerRy.toFixed(1)}px at ${exCxPx.toFixed(1)}px ${localCyPx.toFixed(1)}px)`
        siteShell.style.opacity = '1'
        const interactive = exitProgress < 0.72
        siteShell.style.pointerEvents = interactive ? 'auto' : 'none'
        siteShell.inert = !interactive
      } else {
        // Clip the dark site interior to the exact WebGPU event horizon until it swallows the screen.
        if (progress >= 0.96) {
          siteShell.style.clipPath = 'none'
          siteShell.style.opacity = '1'
          siteShell.style.pointerEvents = 'auto'
          siteShell.inert = false
        } else if (progress <= 0.08) {
          siteShell.style.clipPath = `ellipse(0px 0px at ${cxPx.toFixed(1)}px ${cyPx.toFixed(1)}px)`
          siteShell.style.opacity = '0'
          siteShell.style.pointerEvents = 'none'
          siteShell.inert = true
        } else {
          // Slightly inset from the photon ring so DOM content stays cleanly inside the pitch-black shadow.
          const innerRx = Math.max(0, rxPx - 6)
          const innerRy = Math.max(0, ryPx - 6)
          const localCyPx = cyPx - siteRect.top
          siteShell.style.clipPath = `ellipse(${innerRx.toFixed(1)}px ${innerRy.toFixed(1)}px at ${cxPx.toFixed(1)}px ${localCyPx.toFixed(1)}px)`
          siteShell.style.opacity = String(Math.min(1, (progress - 0.14) / 0.35))
          const interactive = progress > 0.55
          siteShell.style.pointerEvents = interactive ? 'auto' : 'none'
          siteShell.inert = !interactive
        }
      }

      // Keep WebGPU title & CTA at full luminosity so the black hole event horizon physically
      // lenses and swallows them (just like Earth & Mars). Fade only non-lensed DOM micro-labels
      // (Bayer Greek letters) early so they don't float unwarped over the rising photon ring.
      const domLabelOpacity = Math.max(0, Math.min(1, 1 - (progress - 0.06) / 0.18))
      sticky.style.setProperty('--hero-bayer-opacity', domLabelOpacity.toFixed(3))
      const scrollCueOpacity = Math.max(0, Math.min(1, 1 - progress / 0.1))
      sticky.style.setProperty('--hero-scroll-cue-opacity', scrollCueOpacity.toFixed(3))
      if (scrollCueRef.current) {
        const cueHidden = progress > 0.06
        scrollCueRef.current.style.pointerEvents = cueHidden ? 'none' : 'auto'
        scrollCueRef.current.tabIndex = cueHidden ? -1 : 0
        scrollCueRef.current.ariaHidden = cueHidden ? 'true' : null
      }
      if (ctaStageRef.current) {
        const ctaHidden = progress > 0.36
        ctaStageRef.current.style.pointerEvents = ctaHidden ? 'none' : 'auto'
        ctaStageRef.current.tabIndex = ctaHidden ? -1 : 0
        ctaStageRef.current.ariaHidden = ctaHidden ? 'true' : null
      }
      if (exitCtaStageRef.current) {
        const exitCtaHidden = exitProgress < 0.62
        exitCtaStageRef.current.style.pointerEvents = exitCtaHidden ? 'none' : 'auto'
        exitCtaStageRef.current.tabIndex = exitCtaHidden ? -1 : 0
        exitCtaStageRef.current.ariaHidden = exitCtaHidden ? 'true' : null
      }
      if (progress > 0.36 && exitProgress < 0.62) {
        ctaOverlayRef.current?.setHovered(false)
        ctaOverlayRef.current?.setPressed(false)
      }
      if (exitStickyRef.current) {
        const exitCueOpacity = Math.max(0, Math.min(1, (exitProgress - 0.88) / 0.1))
        exitStickyRef.current.style.setProperty('--exit-scroll-cue-opacity', exitCueOpacity.toFixed(3))
      }
      if (exitScrollCueRef.current) {
        const exitCueHidden = exitProgress < 0.9
        exitScrollCueRef.current.style.pointerEvents = exitCueHidden ? 'none' : 'auto'
        exitScrollCueRef.current.tabIndex = exitCueHidden ? -1 : 0
        exitScrollCueRef.current.ariaHidden = exitCueHidden ? 'true' : null
      }

      // Pause the hero WebGPU renderer when reading inside the pitch-black event horizon (0% GPU),
      // and wake it seamlessly for the hero entry and the bottom starry-sky exit.
      const shouldPause = progress >= 0.99 && exitProgress <= 0.001
      const pauseChanged = scrollPausedRef.current !== shouldPause
      if (pauseChanged) {
        scrollPausedRef.current = shouldPause
        rendererRef.current?.setPaused(leavingRef.current || openingRef.current || shouldPause)
      }
      if (
        (Math.abs(progress - prevProgress) > 1e-4 || Math.abs(exitProgress - prevExit) > 1e-4) &&
        !leavingRef.current &&
        !openingRef.current &&
        (!shouldPause || pauseChanged)
      ) {
        rendererRef.current?.invalidateHeroFrame()
      }
    }

    syncScroll()
    scroller.addEventListener('scroll', syncScroll, { passive: true })
    window.addEventListener('resize', syncScroll, { passive: true })
    return () => {
      cancelScrollAnimRef.current?.()
      scroller.removeEventListener('scroll', syncScroll)
      window.removeEventListener('resize', syncScroll)
    }
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const controller = new AbortController()
    const { signal } = controller
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
    const pointerTarget = { x: 0, y: 0 }
    const pointerSmooth = { x: 0, y: 0 }

    let earthTarget: Coordinates = { latitude: -26.28, longitude: 15.55 }
    let moonEarthTarget: Coordinates = { latitude: 32.93, longitude: -114.67 }
    let currentAspect = Math.max(0.55, canvas.clientWidth / Math.max(1, canvas.clientHeight))
    let currentBodies: SolarBodies = buildBridgeBodies(currentAspect, earthTarget)
    let currentExitBodies: SolarBodies = buildExitMoonBodies(currentAspect, moonEarthTarget)
    let showingExit = false
    let renderer: SurfaceRenderer | undefined
    let overlay: BridgeOverlay | undefined
    let titleOverlay: ConstellationTitleOverlay | undefined
    let ctaOverlay: StardustCtaOverlay | undefined
    let blackHoleLens: BlackHoleLensPass | undefined
    let world: ReturnType<EarthWorkspaceResources['acquireWorld']> | undefined
    let worldReleaseTimer: number | undefined
    let notifiedReady = false
    let scoreReady = false
    let moonScoreReady = false
    let deviceController: AbortController | null = null

    const signalReady = () => {
      if (notifiedReady || signal.aborted) return
      notifiedReady = true
      onReadyRef.current()
    }

    const onPointerMove = (event: PointerEvent) => {
      titleOverlay?.setPointer(event.clientX, event.clientY)
      ctaOverlay?.setPointer(event.clientX, event.clientY)
      if (reducedMotion.matches) return
      const width = Math.max(1, window.innerWidth)
      const height = Math.max(1, window.innerHeight)
      pointerTarget.x = (event.clientX / width) * 2 - 1
      pointerTarget.y = 1 - (event.clientY / height) * 2
    }
    const onPointerLeave = () => {
      titleOverlay?.setPointer(null, null)
      ctaOverlay?.setPointer(null, null)
      pointerTarget.x = 0
      pointerTarget.y = 0
    }
    window.addEventListener('pointermove', onPointerMove, { passive: true, signal })
    window.addEventListener('pointerleave', onPointerLeave, { signal })

    const layoutOffsetInSticky = (el: HTMLElement | null, root: HTMLElement | null) => {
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

    let restTitleBox = layoutOffsetInSticky(titleStageRef.current, stickyRef.current)
    let restCtaBox = layoutOffsetInSticky(ctaStageRef.current, stickyRef.current)
    let restExitCtaBox = layoutOffsetInSticky(exitCtaStageRef.current, exitStickyRef.current)
    let cachedCanvasRect = canvas.getBoundingClientRect()
    const syncRestLayout = () => {
      restTitleBox = layoutOffsetInSticky(titleStageRef.current, stickyRef.current)
      restCtaBox = layoutOffsetInSticky(ctaStageRef.current, stickyRef.current)
      restExitCtaBox = layoutOffsetInSticky(exitCtaStageRef.current, exitStickyRef.current)
      cachedCanvasRect = canvas.getBoundingClientRect()
    }
    const layoutObserver = new ResizeObserver(syncRestLayout)
    if (stickyRef.current) layoutObserver.observe(stickyRef.current)
    if (titleStageRef.current) layoutObserver.observe(titleStageRef.current)
    if (ctaStageRef.current) layoutObserver.observe(ctaStageRef.current)
    if (exitStickyRef.current) layoutObserver.observe(exitStickyRef.current)
    if (exitCtaStageRef.current) layoutObserver.observe(exitCtaStageRef.current)
    window.addEventListener('resize', syncRestLayout, { passive: true, signal })

    const releaseHeroDeviceResources = () => {
      window.clearTimeout(worldReleaseTimer)
      worldReleaseTimer = undefined
      deviceController?.abort()
      deviceController = null
      ctaOverlayRef.current = null
      blackHoleLens?.destroy()
      blackHoleLens = undefined
      ctaOverlay?.destroy()
      ctaOverlay = undefined
      titleOverlay?.destroy()
      titleOverlay = undefined
      overlay?.destroy()
      overlay = undefined
      world?.release()
      world = undefined
      scoreReady = false
      moonScoreReady = false
    }

    type HeroOverlayBundle = {
      bridge: BridgeOverlay
      title: ConstellationTitleOverlay
      cta: StardustCtaOverlay
      lens: BlackHoleLensPass
    }

    const createOverlays = async (device: GPUDevice, devSignal: AbortSignal): Promise<HeroOverlayBundle> => {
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

    const createHeroRenderer = (devSignal: AbortSignal) =>
      SurfaceRenderer.create(
        canvas,
        () => undefined,
        err => {
          if (!signal.aborted) {
            setError(err.message)
            signalReady()
          }
        },
        () => undefined,
        {
          signal: devSignal,
          acquireDevice: resources.acquireDevice,
          assets: assets.url,
          loadTerrain: resources.acquireTerrain,
          initialPhase: 'prepare',
          solar: {
            createScene: SolarScene.create,
            assetUrl: assets.url,
            loadTerrain: resources.acquireTerrain,
            onSourcePick: () => undefined,
          },
          hero: {
            bodies: currentBodies,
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
            frame: (aspect, timeSeconds) => {
              const inExit = exitProgressRef.current > 0.001
              if (Math.abs(aspect - currentAspect) > 0.004) {
                currentAspect = aspect
                currentBodies = buildBridgeBodies(aspect, earthTarget)
                currentExitBodies = buildExitMoonBodies(aspect, moonEarthTarget)
                const solar = renderer?.solarScene
                if (solar) solar.bodies = inExit ? currentExitBodies : currentBodies
              }
              if (inExit !== showingExit) {
                showingExit = inExit
                const solar = renderer?.solarScene
                if (solar) solar.bodies = inExit ? currentExitBodies : currentBodies
                renderer?.activateScoreSlot(inExit ? 'moon' : 'mars')
              }
              pointerSmooth.x += (pointerTarget.x - pointerSmooth.x) * 0.06
              pointerSmooth.y += (pointerTarget.y - pointerSmooth.y) * 0.06
              if (inExit) {
                return buildExitMoonFrame(
                  aspect,
                  timeSeconds,
                  pointerSmooth,
                  reducedMotion.matches,
                  exitProgressRef.current,
                )
              }
              return buildBridgeFrame(
                aspect,
                timeSeconds,
                pointerSmooth,
                reducedMotion.matches,
                scrollProgressRef.current,
              )
            },
            prepareOverlay: (encoder, frame, width, height, ratio, timeSeconds) => {
              const canvasRect = cachedCanvasRect
              if (canvasRect.width <= 1 || canvasRect.height <= 1) return
              const inExit = exitProgressRef.current > 0.001
              if (scrollProgressRef.current >= 0.96 && !inExit) return
              const scaleX = width / canvasRect.width
              const scaleY = height / canvasRect.height
              const lensGeom = inExit
                ? computeExitBlackHoleGeometry(exitProgressRef.current, width / Math.max(1, height))
                : computeBlackHoleGeometry(scrollProgressRef.current, width / Math.max(1, height))
              const prepareSkyOverlay = (
                target: ConstellationTitleOverlay | StardustCtaOverlay | undefined,
                restBox: { left: number; top: number; width: number; height: number } | null,
                domEl: HTMLElement | null,
              ) => {
                if (!target || !restBox) return
                const skyBox = projectSkyBox(restBox, canvasRect.width, canvasRect.height, frame)
                if (!skyBox) return
                if (domEl)
                  domEl.style.transform = `translate3d(${skyBox.dx.toFixed(2)}px, ${skyBox.dy.toFixed(2)}px, 0)`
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
                  reducedMotion.matches,
                  1,
                  lensGeom,
                )
              }
              if (inExit) {
                prepareSkyOverlay(ctaOverlay, restExitCtaBox, exitCtaStageRef.current)
              } else {
                prepareSkyOverlay(titleOverlay, restTitleBox, titleStageRef.current)
                prepareSkyOverlay(ctaOverlay, restCtaBox, ctaStageRef.current)
              }
            },
            drawOverlay: (pass, frame, width, height, ratio, timeSeconds) => {
              const inExit = exitProgressRef.current > 0.001
              if (scrollProgressRef.current >= 0.96 && !inExit) return
              if (inExit) {
                if (overlay && moonScoreReady) {
                  const moonLocal = renderer?.solarScene?.sourcePosition('moon', HERO_MOON_SITE)
                  const endpoints = moonBridgeEndpoints(currentExitBodies, moonEarthTarget, moonLocal)
                  overlay.draw(
                    pass,
                    frame,
                    endpoints,
                    width,
                    height,
                    ratio,
                    timeSeconds,
                    reducedMotion.matches,
                    1,
                    true,
                  )
                }
                ctaOverlay?.draw(pass)
                return
              }
              if (overlay && scoreReady) {
                const marsLocal = renderer?.solarScene?.sourcePosition('mars', HERO_MARS_SITE)
                const endpoints = bridgeEndpoints(currentBodies, earthTarget, marsLocal)
                overlay.draw(pass, frame, endpoints, width, height, ratio, timeSeconds, reducedMotion.matches, 1)
              }
              titleOverlay?.draw(pass)
              ctaOverlay?.draw(pass)
            },
            postScene: (encoder, sceneView, width, height, timeSeconds) => {
              if (!blackHoleLens) return null
              const aspect = width / Math.max(1, height)
              if (exitProgressRef.current > 0.001) {
                const exitGeom = computeExitBlackHoleGeometry(exitProgressRef.current, aspect)
                return blackHoleLens.apply(encoder, sceneView, width, height, timeSeconds, exitGeom)
              }
              const geom = computeBlackHoleGeometry(scrollProgressRef.current, aspect)
              return blackHoleLens.apply(encoder, sceneView, width, height, timeSeconds, geom)
            },
          },
        },
      )

    /**
     * Declarative hero boot DAG (`prepare` -> `settle` -> `live`):
     * - Runs renderer creation, hero overlays, world loading, score dispatch,
     *   sky map, and planetary terrain maximally in parallel while `SurfaceRenderer`
     *   stays in `prepare` (zero hidden swapchain draws).
     * - Once all critical tasks finish, renders one complete GPU-fenced frame,
     *   releases the ~530 MB compute buffers, switches to `live`, and signals ready.
     */
    const bootHeroScene = async (existing?: { instance: SurfaceRenderer; device: GPUDevice }) => {
      releaseHeroDeviceResources()
      const localController = new AbortController()
      deviceController = localController
      const devSignal = AbortSignal.any([signal, localController.signal])
      const boot = createBootGraph(devSignal, 'prepare')
      const isInitial = !existing
      let bootDeviceLease: ReturnType<EarthWorkspaceResources['acquireDevice']> | undefined
      let localWorld: ReturnType<EarthWorkspaceResources['acquireWorld']> | undefined
      let createdOverlays: HeroOverlayBundle | undefined

      try {
        existing?.instance.setPhase('prepare')

        boot.task('hero-device', {
          recordTiming: false,
          run: async () => {
            if (existing) return existing.device
            bootDeviceLease = resources.acquireDevice()
            const { device } = await bootDeviceLease.ready
            return device
          },
        })

        boot.task('hero-renderer', {
          recordTiming: isInitial,
          run: async ({ signal: s }) => {
            if (existing) return existing.instance
            const instance = await createHeroRenderer(s)
            if (s.aborted) {
              instance.destroy()
              s.throwIfAborted()
            }
            renderer = instance
            rendererRef.current = instance
            instance.setPaused(leavingRef.current || openingRef.current || scrollPausedRef.current)
            return instance
          },
        })

        boot.task('hero-overlays', {
          after: ['hero-device'],
          recordTiming: isInitial,
          run: async ({ get, signal: s }) => {
            const bundle = await createOverlays(get<GPUDevice>('hero-device'), s)
            createdOverlays = bundle
            return bundle
          },
        })

        boot.task('hero-world', {
          after: ['hero-device'],
          recordTiming: false,
          run: async ({ get }) => {
            const dev = get<GPUDevice>('hero-device')
            localWorld = resources.acquireWorld(dev, {
              manifestUrl: scoreManifestUrl,
              readAsset: assets.readAsset,
            })
            world = localWorld
            const earth = await localWorld.loading
            return { lease: localWorld, earth }
          },
        })

        boot.task('hero-score', {
          after: ['hero-renderer', 'hero-world'],
          recordTiming: isInitial,
          run: async ({ get, signal: s }) => {
            const instance = get<SurfaceRenderer>('hero-renderer')
            const { lease, earth } = get<{
              lease: ReturnType<EarthWorkspaceResources['acquireWorld']>
              earth: Awaited<ReturnType<EarthWorkspaceResources['acquireWorld']>['loading']>
            }>('hero-world')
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
            const { lease, earth } = get<{
              lease: ReturnType<EarthWorkspaceResources['acquireWorld']>
              earth: Awaited<ReturnType<EarthWorkspaceResources['acquireWorld']>['loading']>
            }>('hero-world')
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
                moonEarthTarget = { latitude: bestMoon.latitude, longitude: bestMoon.longitude }
                currentExitBodies = buildExitMoonBodies(currentAspect, moonEarthTarget)
              }
            })
            if (s.aborted) return
            moonScoreReady = true
            if (exitProgressRef.current > 0.001) {
              instance.setHeroBodies(currentExitBodies)
              instance.activateScoreSlot('moon')
            }
          },
        })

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

        await boot.ready('critical')
        devSignal.throwIfAborted()

        const instance = boot.get<SurfaceRenderer>('hero-renderer')
        const bundle = boot.get<HeroOverlayBundle>('hero-overlays')
        overlay = bundle.bridge
        titleOverlay = bundle.title
        ctaOverlay = bundle.cta
        blackHoleLens = bundle.lens
        ctaOverlayRef.current = bundle.cta
        createdOverlays = undefined

        const best = instance.bestScoreLocation
        if (best) {
          earthTarget = { latitude: best.latitude, longitude: best.longitude }
          currentBodies = buildBridgeBodies(currentAspect, earthTarget)
          if (exitProgressRef.current <= 0.001) instance.setHeroBodies(currentBodies)
        }
        scoreReady = true

        // Render exactly one settled frame and wait for its GPU fence before revealing.
        await boot.task('hero-settle', {
          phase: 'settle',
          recordTiming: isInitial,
          run: ({ signal: s }) => instance.settleFrame(s),
        })
        devSignal.throwIfAborted()

        if (localWorld) {
          const retainedWorld = localWorld
          localWorld = undefined
          window.clearTimeout(worldReleaseTimer)
          worldReleaseTimer = window.setTimeout(() => {
            worldReleaseTimer = undefined
            if (world === retainedWorld) {
              world = undefined
              retainedWorld.release()
            }
          }, HERO_WORLD_WARM_TTL_MS)
        }

        instance.setPhase('live')
        signalReady()
        boot.startBackground()
      } catch (cause) {
        if (createdOverlays) {
          createdOverlays.bridge.destroy()
          createdOverlays.title.destroy()
          createdOverlays.cta.destroy()
          createdOverlays.lens.destroy()
        }
        if (localWorld) {
          localWorld.release()
          if (world === localWorld) world = undefined
          localWorld = undefined
        }
        if (!devSignal.aborted) {
          console.error('Could not initialize hero scene:', cause)
          setError(cause instanceof Error ? cause.message : String(cause))
          renderer?.setPhase('live')
          signalReady()
        }
      } finally {
        bootDeviceLease?.release()
      }
    }

    const onComputeDeviceChange = () => {
      if (signal.aborted || !renderer) return
      const nextDevice = renderer.computeDevice
      if (!nextDevice) {
        releaseHeroDeviceResources()
        return
      }
      void bootHeroScene({ instance: renderer, device: nextDevice })
    }
    canvas.addEventListener('computedevicechange', onComputeDeviceChange, { signal })

    void bootHeroScene()

    return () => {
      controller.abort()
      layoutObserver.disconnect()
      releaseHeroDeviceResources()
      rendererRef.current = null
      renderer?.destroy()
    }
  }, [assets, resources])

  const smoothScrollTo = (targetTop: number, durationMs = HERO_SCROLL_CUE_MS) => {
    const scroller = scrollerRef.current
    if (!scroller) return
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (reduced) {
      scroller.scrollTop = targetTop
      return
    }
    cancelScrollAnimRef.current?.()
    const startTop = scroller.scrollTop
    const delta = targetTop - startTop
    if (Math.abs(delta) < 1) return
    const startMs = performance.now()
    let rafId = 0
    const cancel = () => {
      if (rafId) {
        cancelAnimationFrame(rafId)
        rafId = 0
      }
      scroller.removeEventListener('wheel', cancel)
      scroller.removeEventListener('touchstart', cancel)
      window.removeEventListener('keydown', cancel)
      if (cancelScrollAnimRef.current === cancel) cancelScrollAnimRef.current = null
    }
    cancelScrollAnimRef.current = cancel
    scroller.addEventListener('wheel', cancel, { passive: true, once: true })
    scroller.addEventListener('touchstart', cancel, { passive: true, once: true })
    window.addEventListener('keydown', cancel, { once: true })
    const step = (now: number) => {
      const t = Math.min(1, (now - startMs) / durationMs)
      // Smooth cubic ease-in-out so the black hole swells gently, sweeps cleanly across the planets, and settles softly.
      const eased = t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2
      scroller.scrollTop = startTop + delta * eased
      if (t < 1) {
        rafId = requestAnimationFrame(step)
      } else {
        cancel()
      }
    }
    rafId = requestAnimationFrame(step)
  }

  return (
    <section
      ref={scrollerRef}
      className="bridge-hero"
      aria-label="Earth Connect overview"
      data-leaving={leaving ? '' : undefined}
      inert={leaving || opening}
    >
      <canvas
        ref={canvasRef}
        className="bridge-hero-canvas"
        role="img"
        aria-label="Mars in the foreground at twilight linked by an illuminated arc across space to its glowing terrain analogue on Earth, above a gravitational lensing horizon."
      />
      <div ref={trackRef} className="bridge-hero-scroll-track">
        <div ref={stickyRef} className="bridge-hero-sticky">
          <HeroTitle
            stageRef={titleStageRef}
            boundsRef={canvasRef}
            ctaRef={ctaStageRef}
            onCtaHoverChange={hovered => {
              if (hovered) onPrefetchWorkspace?.()
              ctaOverlayRef.current?.setHovered(hovered)
              rendererRef.current?.invalidateHeroFrame()
            }}
            onCtaFocusChange={focused => {
              if (focused) onPrefetchWorkspace?.()
              ctaOverlayRef.current?.setFocused(focused)
              rendererRef.current?.invalidateHeroFrame()
            }}
            onCtaPressChange={pressed => {
              ctaOverlayRef.current?.setPressed(pressed)
              rendererRef.current?.invalidateHeroFrame()
            }}
            canActivateCta={(x, y) => !opening && (ctaOverlayRef.current?.hitTestClient(x, y) ?? true)}
            ctaBusy={opening}
            onOpenWorkspace={onOpenWorkspace}
          />
          <button
            ref={scrollCueRef}
            type="button"
            className="bridge-hero-scroll-cue"
            aria-label="Scroll down into Earth Connect"
            onClick={() => {
              const track = trackRef.current
              const sticky = stickyRef.current
              if (!track || !sticky) return
              smoothScrollTo(Math.max(0, Math.round(track.offsetHeight - sticky.offsetHeight)))
            }}
          >
            <svg viewBox="0 0 28 14" width="28" height="14" aria-hidden="true">
              <path
                d="M4.5 3.5L14 11L23.5 3.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.35"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </button>
          {error && (
            <p className="bridge-hero-error" role="alert">
              {error}
            </p>
          )}
        </div>
      </div>

      {/* Site content emerging inside the pitch-black event horizon as the user scrolls down */}
      <main ref={siteShellRef} className="bridge-site-shell">
        <LandingEditorial
          scrollerRef={scrollerRef}
          assets={assets}
          resources={resources}
          onOpenWorkspace={onOpenWorkspace}
        />
      </main>

      {/* Bottom mirror vista: black hole crests at top as Moon -> Earth and Explore emerge */}
      <div ref={exitTrackRef} className="bridge-exit-scroll-track">
        <div ref={exitStickyRef} className="bridge-exit-sticky">
          <button
            ref={exitScrollCueRef}
            type="button"
            className="bridge-exit-scroll-cue"
            aria-label="Scroll back to top"
            onClick={() => smoothScrollTo(0, 2200)}
          >
            <svg viewBox="0 0 28 14" width="28" height="14" aria-hidden="true">
              <path
                d="M4.5 10.5L14 3L23.5 10.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.35"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </button>
          <a
            ref={exitCtaStageRef}
            className="bridge-exit-cta"
            href="/find"
            aria-label="Explore workspace"
            aria-busy={opening || undefined}
            aria-disabled={opening || undefined}
            onPointerEnter={() => {
              onPrefetchWorkspace?.()
              ctaOverlayRef.current?.setHovered(true)
              rendererRef.current?.invalidateHeroFrame()
            }}
            onPointerLeave={() => {
              ctaOverlayRef.current?.setHovered(false)
              ctaOverlayRef.current?.setPressed(false)
              rendererRef.current?.invalidateHeroFrame()
            }}
            onPointerDown={() => {
              if (!opening) {
                ctaOverlayRef.current?.setPressed(true)
                rendererRef.current?.invalidateHeroFrame()
              }
            }}
            onPointerUp={() => {
              ctaOverlayRef.current?.setPressed(false)
              rendererRef.current?.invalidateHeroFrame()
            }}
            onFocus={() => {
              onPrefetchWorkspace?.()
              ctaOverlayRef.current?.setFocused(true)
              rendererRef.current?.invalidateHeroFrame()
            }}
            onBlur={() => {
              ctaOverlayRef.current?.setFocused(false)
              ctaOverlayRef.current?.setPressed(false)
              rendererRef.current?.invalidateHeroFrame()
            }}
            onClick={event => {
              if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return
              event.preventDefault()
              if (opening) return
              if (event.detail > 0 && !(ctaOverlayRef.current?.hitTestClient(event.clientX, event.clientY) ?? true))
                return
              event.currentTarget.blur()
              onOpenWorkspace()
            }}
          >
            <span className="bridge-hero-cta-a11y">Explore</span>
          </a>
        </div>
      </div>
    </section>
  )
}
