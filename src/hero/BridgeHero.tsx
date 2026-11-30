import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'
import type { EarthWorkspaceResources } from '../workspace/earthWorkspaceResources.ts'
import type { WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { bindBridgeHeroScene } from './bridgeHeroController.ts'
import { bindBridgeHeroScroll, type BridgeHeroState, isHeroPaused, smoothScrollTo } from './bridgeHeroScroll.ts'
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

function useHeroReadinessGate(onReady: () => void) {
  const onReadyRef = useRef(onReady)
  const gateRef = useRef({ hero: false, atlas: false, reported: false, timer: undefined as number | undefined })

  useEffect(() => {
    onReadyRef.current = onReady
  }, [onReady])

  const tryReportReady = useCallback(() => {
    const gate = gateRef.current
    if (gate.reported || !gate.hero || !gate.atlas) return
    window.clearTimeout(gate.timer)
    gate.timer = undefined
    gate.reported = true
    onReadyRef.current()
  }, [])

  const markHeroReady = useCallback(() => {
    const gate = gateRef.current
    gate.hero = true
    if (!gate.atlas && gate.timer === undefined) {
      gate.timer = window.setTimeout(() => {
        gate.atlas = true
        tryReportReady()
      }, 10_000)
    }
    tryReportReady()
  }, [tryReportReady])

  const markAtlasReady = useCallback(() => {
    gateRef.current.atlas = true
    tryReportReady()
  }, [tryReportReady])

  useEffect(() => {
    const gate = gateRef.current
    return () => {
      window.clearTimeout(gate.timer)
      gate.timer = undefined
    }
  }, [])

  return { markHeroReady, markAtlasReady }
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
  const stateRef = useRef<BridgeHeroState>({
    renderer: null,
    ctaOverlay: null,
    scrollProgress: 0,
    exitProgress: 0,
    scrollPaused: false,
    leaving,
    opening,
  })
  const { markHeroReady, markAtlasReady } = useHeroReadinessGate(onReady)
  const [error, setError] = useState('')

  useEffect(() => {
    const state = stateRef.current
    state.leaving = leaving
    state.opening = opening
    state.renderer?.setPaused(isHeroPaused(state))
  }, [leaving, opening])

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
      stateRef.current,
      cancelScrollAnimRef,
    )
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    return bindBridgeHeroScene({
      canvas,
      layout: { stickyRef, exitStickyRef, titleStageRef, ctaStageRef, exitCtaStageRef },
      state: stateRef.current,
      assets,
      resources,
      onReady: markHeroReady,
      setError,
    })
  }, [assets, resources, markHeroReady])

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
    stateRef,
    error,
    markAtlasReady,
  }
}

type HeroControls = Pick<BridgeHeroProps, 'onPrefetchWorkspace' | 'onOpenWorkspace'> & {
  opening: boolean
  hero: ReturnType<typeof useBridgeHero>
}

type Placement = 'entry' | 'exit'

function ExploreLink({
  placement,
  stageRef,
  hero: { stateRef },
  opening,
  onPrefetchWorkspace,
  onOpenWorkspace,
}: HeroControls & { stageRef: RefObject<HTMLAnchorElement | null>; placement: Placement }) {
  const updateInteraction = (kind: 'hover' | 'focus' | 'press', active: boolean) => {
    if (active && kind !== 'press') onPrefetchWorkspace?.()
    const { ctaOverlay, renderer } = stateRef.current
    if (kind === 'hover') ctaOverlay?.setHovered(active)
    if (kind === 'focus') ctaOverlay?.setFocused(active)
    if (kind === 'press' || !active) ctaOverlay?.setPressed(active)
    renderer?.invalidateHeroFrame()
  }

  return (
    <a
      ref={stageRef}
      className={`bridge-hero-cta bridge-hero-cta--${placement}`}
      href="/find"
      aria-label="Explore workspace"
      aria-busy={opening || undefined}
      aria-disabled={opening || undefined}
      onPointerEnter={() => updateInteraction('hover', true)}
      onPointerLeave={() => updateInteraction('hover', false)}
      onPointerDown={() => {
        if (!opening) updateInteraction('press', true)
      }}
      onPointerUp={() => updateInteraction('press', false)}
      onFocus={() => updateInteraction('focus', true)}
      onBlur={() => updateInteraction('focus', false)}
      onClick={event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return
        event.preventDefault()
        if (opening) return
        const { ctaOverlay } = stateRef.current
        // Keyboard activation skips the black-hole lens hit test.
        if (event.detail > 0 && ctaOverlay && !ctaOverlay.hitTestClient(event.clientX, event.clientY)) return
        event.currentTarget.blur()
        onOpenWorkspace()
      }}
    >
      <span className="bridge-hero-cta-a11y">Explore</span>
    </a>
  )
}

function ScrollCue({
  placement,
  buttonRef,
  label,
  destination,
  duration,
  hero: { scrollerRef, cancelScrollAnimRef },
}: {
  placement: Placement
  buttonRef: RefObject<HTMLButtonElement | null>
  label: string
  destination: () => number | undefined
  duration: number
  hero: HeroControls['hero']
}) {
  return (
    <button
      ref={buttonRef}
      type="button"
      className={`bridge-hero-scroll-cue bridge-hero-scroll-cue--${placement}`}
      aria-label={label}
      onClick={() => {
        const top = destination()
        if (top !== undefined) smoothScrollTo(scrollerRef.current, cancelScrollAnimRef, top, duration)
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
  )
}

function BridgeHeroEntry(controls: HeroControls) {
  const { hero } = controls
  const { trackRef, stickyRef, titleStageRef, canvasRef, ctaStageRef, scrollCueRef, error } = hero
  return (
    <div ref={trackRef} className="bridge-hero-scroll-track">
      <div ref={stickyRef} className="bridge-hero-sticky">
        <HeroTitle stageRef={titleStageRef} boundsRef={canvasRef} />
        <ExploreLink {...controls} stageRef={ctaStageRef} placement="entry" />
        <ScrollCue
          hero={hero}
          buttonRef={scrollCueRef}
          placement="entry"
          label="Scroll down into Earth Connect"
          duration={1950}
          destination={() => {
            const track = trackRef.current
            const sticky = stickyRef.current
            if (track && sticky) return Math.max(0, Math.round(track.offsetHeight - sticky.offsetHeight))
          }}
        />
        {error && (
          <p className="bridge-hero-error" role="alert">
            {error}
          </p>
        )}
      </div>
    </div>
  )
}

function BridgeHeroExit(controls: HeroControls) {
  const { hero } = controls
  const { exitTrackRef, exitStickyRef, exitScrollCueRef, exitCtaStageRef } = hero
  return (
    <div ref={exitTrackRef} className="bridge-exit-scroll-track">
      <div ref={exitStickyRef} className="bridge-exit-sticky">
        <ScrollCue
          hero={hero}
          buttonRef={exitScrollCueRef}
          placement="exit"
          label="Scroll back to top"
          duration={2200}
          destination={() => 0}
        />
        <ExploreLink {...controls} stageRef={exitCtaStageRef} placement="exit" />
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
          onAtlasReady={hero.markAtlasReady}
        />
      </main>

      {/* Bottom mirror vista: black hole crests at top as Moon -> Earth and Explore emerge */}
      <BridgeHeroExit {...controls} />
    </section>
  )
}
