import { useEffect, useRef, useState } from 'react'
import type { SurfaceRenderer } from '../shader-test/renderer.ts'
import type { EarthWorkspaceResources } from '../workspace/earthWorkspaceResources.ts'
import type { WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { bindBridgeHeroScene } from './bridgeHeroController.ts'
import { bindBridgeHeroScroll, smoothScrollTo } from './bridgeHeroScroll.ts'
import type { StardustCtaOverlay } from './constellationTitle.ts'
import { HeroTitle } from './HeroTitle.tsx'
import { LandingEditorial } from './LandingEditorial.tsx'
import './style.css'

type BridgeHeroProps = {
  assets: WorkspaceAssets
  resources: EarthWorkspaceResources
  leaving: boolean
  opening?: boolean
  onPrefetchWorkspace?: () => void
  onOpenWorkspace: () => void
  onReady: () => void
}

function useBridgeHero({
  assets,
  resources,
  leaving,
  opening,
  onReady,
}: Pick<BridgeHeroProps, 'assets' | 'resources' | 'leaving' | 'onReady'> & { opening: boolean }) {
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
    return bindBridgeHeroScroll(
      { scroller, track, exitTrack, sticky, siteShell },
      { exitStickyRef, scrollCueRef, exitScrollCueRef, ctaStageRef, exitCtaStageRef },
      { rendererRef, ctaOverlayRef, scrollProgressRef, exitProgressRef, scrollPausedRef, leavingRef, openingRef },
      cancelScrollAnimRef,
    )
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    return bindBridgeHeroScene({
      canvas,
      layout: { stickyRef, exitStickyRef, titleStageRef, ctaStageRef, exitCtaStageRef },
      state: {
        rendererRef,
        ctaOverlayRef,
        scrollProgressRef,
        exitProgressRef,
        scrollPausedRef,
        leavingRef,
        openingRef,
      },
      assets,
      resources,
      onReady: () => onReadyRef.current(),
      setError,
    })
  }, [assets, resources])

  return {
    scrollerRef,
    trackRef,
    exitTrackRef,
    exitStickyRef,
    stickyRef,
    siteShellRef,
    canvasRef,
    titleStageRef,
    ctaStageRef,
    exitCtaStageRef,
    scrollCueRef,
    exitScrollCueRef,
    cancelScrollAnimRef,
    rendererRef,
    ctaOverlayRef,
    error,
  }
}

type HeroControls = Pick<BridgeHeroProps, 'onPrefetchWorkspace' | 'onOpenWorkspace'> & {
  opening: boolean
  hero: ReturnType<typeof useBridgeHero>
}

function BridgeHeroEntry({ hero, opening, onPrefetchWorkspace, onOpenWorkspace }: HeroControls) {
  const {
    trackRef,
    stickyRef,
    titleStageRef,
    canvasRef,
    ctaStageRef,
    scrollCueRef,
    scrollerRef,
    cancelScrollAnimRef,
    ctaOverlayRef,
    rendererRef,
    error,
  } = hero
  return (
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
            smoothScrollTo(
              scrollerRef.current,
              cancelScrollAnimRef,
              Math.max(0, Math.round(track.offsetHeight - sticky.offsetHeight)),
            )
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
  )
}

function BridgeHeroExit({ hero, opening, onPrefetchWorkspace, onOpenWorkspace }: HeroControls) {
  const {
    exitTrackRef,
    exitStickyRef,
    exitScrollCueRef,
    exitCtaStageRef,
    scrollerRef,
    cancelScrollAnimRef,
    ctaOverlayRef,
    rendererRef,
  } = hero
  return (
    <div ref={exitTrackRef} className="bridge-exit-scroll-track">
      <div ref={exitStickyRef} className="bridge-exit-sticky">
        <button
          ref={exitScrollCueRef}
          type="button"
          className="bridge-exit-scroll-cue"
          aria-label="Scroll back to top"
          onClick={() => smoothScrollTo(scrollerRef.current, cancelScrollAnimRef, 0, 2200)}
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
  )
}

export function BridgeHero({
  assets,
  resources,
  leaving,
  opening = false,
  onPrefetchWorkspace,
  onOpenWorkspace,
  onReady,
}: BridgeHeroProps) {
  const hero = useBridgeHero({ assets, resources, leaving, opening, onReady })
  const { scrollerRef, canvasRef, siteShellRef } = hero
  const controls = { hero, opening, onPrefetchWorkspace, onOpenWorkspace }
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
      <BridgeHeroEntry {...controls} />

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
      <BridgeHeroExit {...controls} />
    </section>
  )
}
