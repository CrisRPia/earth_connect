import type { SurfaceRenderer } from '../shader-test/renderer.ts'
import { computeBlackHoleGeometry, computeExitBlackHoleGeometry } from './blackHoleLens.ts'
import type { StardustCtaOverlay } from './stardustCtaOverlay.ts'

export type BridgeHeroState = {
  renderer: SurfaceRenderer | null
  ctaOverlay: StardustCtaOverlay | null
  cueHovered: boolean
  scrollProgress: number
  exitProgress: number
  scrollPaused: boolean
  leaving: boolean
  opening: boolean
}

export function isHeroPaused(state: BridgeHeroState, scrollPaused = state.scrollPaused) {
  return state.leaving || state.opening || scrollPaused
}

function syncSiteClip(
  siteShell: HTMLElement,
  siteTop: number,
  vw: number,
  vh: number,
  progress: number,
  exitProgress: number,
) {
  if (exitProgress > 0.001) {
    const geom = computeExitBlackHoleGeometry(exitProgress, vw / vh)
    const cx = geom.cx * vw
    const localCy = geom.cy * vh - siteTop
    const rx = Math.max(0, (geom.rh / geom.aspect) * vw - 4)
    const ry = Math.max(0, geom.rh * vh - 4)
    setSiteClip(
      siteShell,
      `ellipse(${rx.toFixed(1)}px ${ry.toFixed(1)}px at ${cx.toFixed(1)}px ${localCy.toFixed(1)}px)`,
      '1',
      exitProgress < 0.72,
    )
    return
  }

  if (progress >= 0.96) {
    setSiteClip(siteShell, 'none', '1', true)
    return
  }

  const geom = computeBlackHoleGeometry(progress, vw / vh)
  const cx = geom.cx * vw
  const cy = geom.cy * vh
  if (progress <= 0.08) {
    setSiteClip(siteShell, `ellipse(0px 0px at ${cx.toFixed(1)}px ${cy.toFixed(1)}px)`, '0', false)
    return
  }

  // Match the shader's aspect-scaled distance metric and inset slightly from the photon ring.
  const rx = Math.max(0, (geom.rh / geom.aspect) * vw - 6)
  const ry = Math.max(0, geom.rh * vh - 6)
  const localCy = cy - siteTop
  setSiteClip(
    siteShell,
    `ellipse(${rx.toFixed(1)}px ${ry.toFixed(1)}px at ${cx.toFixed(1)}px ${localCy.toFixed(1)}px)`,
    String(Math.min(1, (progress - 0.14) / 0.35)),
    progress > 0.55,
  )
}

function setSiteClip(site: HTMLElement, clip: string, opacity: string, interactive: boolean) {
  site.style.clipPath = clip
  site.style.opacity = opacity
  site.style.pointerEvents = interactive ? 'auto' : 'none'
  site.inert = !interactive
}

function setControlHidden(control: HTMLElement | null, hidden: boolean) {
  if (!control) return
  control.style.pointerEvents = hidden ? 'none' : 'auto'
  control.tabIndex = hidden ? -1 : 0
  control.ariaHidden = hidden ? 'true' : null
}

type ScrollControls = {
  exitStickyRef: { current: HTMLDivElement | null }
  scrollCueRef: { current: HTMLButtonElement | null }
  exitScrollCueRef: { current: HTMLButtonElement | null }
  ctaStageRef: { current: HTMLAnchorElement | null }
  exitCtaStageRef: { current: HTMLAnchorElement | null }
}

function syncScrollControls(
  sticky: HTMLElement,
  controls: ScrollControls,
  state: BridgeHeroState,
  progress: number,
  exitProgress: number,
) {
  // Keep WebGPU title & CTA at full luminosity so the black hole event horizon physically
  // lenses and swallows them (just like Earth & Mars). Fade only non-lensed DOM micro-labels
  // (Bayer Greek letters) early so they don't float unwarped over the rising photon ring.
  const domLabelOpacity = Math.max(0, Math.min(1, 1 - (progress - 0.06) / 0.18))
  sticky.style.setProperty('--hero-bayer-opacity', domLabelOpacity.toFixed(3))
  const scrollCueOpacity = Math.max(0, Math.min(1, 1 - progress / 0.1))
  sticky.style.setProperty('--bridge-scroll-cue-opacity', scrollCueOpacity.toFixed(3))
  setControlHidden(controls.scrollCueRef.current, progress > 0.06)
  setControlHidden(controls.ctaStageRef.current, progress > 0.36)
  setControlHidden(controls.exitCtaStageRef.current, exitProgress < 0.62)
  if (progress > 0.06 && exitProgress < 0.9) state.cueHovered = false
  if (progress > 0.36 && exitProgress < 0.62) {
    state.ctaOverlay?.setHovered(false)
    state.ctaOverlay?.setPressed(false)
  }
  if (controls.exitStickyRef.current) {
    const exitCueOpacity = Math.max(0, Math.min(1, (exitProgress - 0.88) / 0.1))
    controls.exitStickyRef.current.style.setProperty('--bridge-scroll-cue-opacity', exitCueOpacity.toFixed(3))
  }
  setControlHidden(controls.exitScrollCueRef.current, exitProgress < 0.9)
}

function syncScrollRendering(
  state: BridgeHeroState,
  progress: number,
  exitProgress: number,
  prevProgress: number,
  prevExit: number,
) {
  // Pause the hero WebGPU renderer when reading inside the pitch-black event horizon (0% GPU),
  // and wake it seamlessly for the hero entry and the bottom starry-sky exit.
  const shouldPause = progress >= 0.99 && exitProgress <= 0.001
  const pauseChanged = state.scrollPaused !== shouldPause
  if (pauseChanged) {
    state.scrollPaused = shouldPause
    state.renderer?.setPaused(isHeroPaused(state))
  }
  if (
    (Math.abs(progress - prevProgress) > 1e-4 || Math.abs(exitProgress - prevExit) > 1e-4) &&
    !isHeroPaused(state, shouldPause && !pauseChanged)
  ) {
    state.renderer?.invalidateHeroFrame()
  }
}

type ScrollElements = {
  scroller: HTMLElement
  track: HTMLElement
  exitTrack: HTMLElement
  sticky: HTMLElement
  siteShell: HTMLElement
}

type ScrollAnimationRef = { current: (() => void) | null }

export function bindBridgeHeroScroll(
  elements: ScrollElements,
  controls: ScrollControls,
  state: BridgeHeroState,
  cancelScrollAnimRef: ScrollAnimationRef,
) {
  const { scroller, track, exitTrack, sticky, siteShell } = elements
  const layout = {
    vh: 1,
    vw: 1,
    runway: 1,
    exitTrackHeight: 1,
    siteTopAtZero: 0,
    siteHeight: 0,
  }

  const applyCueArc = (cue: HTMLButtonElement | null, radiusPx: number, capHeightPx: number, vw: number) => {
    if (!cue) return
    const clampedCap = Math.max(1, capHeightPx)
    const verticalOffset = Math.max(0, radiusPx - clampedCap)
    const chord = Math.sqrt(Math.max(1, radiusPx * radiusPx - verticalOffset * verticalOffset))
    const widthPx = Math.min(vw, chord * 2)
    cue.style.setProperty('--cue-r', `${radiusPx.toFixed(2)}px`)
    cue.style.setProperty('--cue-h', `${clampedCap.toFixed(2)}px`)
    cue.style.setProperty('--cue-w', `${widthPx.toFixed(2)}px`)
  }

  const syncCueGeometry = (vw: number, vh: number, progress: number, exitProgress: number) => {
    if (progress <= 0.12) {
      const geom = computeBlackHoleGeometry(progress, vw / vh)
      applyCueArc(controls.scrollCueRef.current, geom.rh * vh, (1 - (geom.cy - geom.rh)) * vh, vw)
    }
    if (exitProgress >= 0.84) {
      const geom = computeExitBlackHoleGeometry(exitProgress, vw / vh)
      applyCueArc(controls.exitScrollCueRef.current, geom.rh * vh, (geom.cy + geom.rh) * vh, vw)
    }
  }

  const measureLayout = () => {
    const scrollerTop = scroller.getBoundingClientRect().top
    const siteRect = siteShell.getBoundingClientRect()
    const scrollTop = scroller.scrollTop
    layout.vh = Math.max(1, sticky.clientHeight)
    layout.vw = Math.max(1, sticky.clientWidth)
    layout.runway = Math.max(1, track.offsetHeight - sticky.offsetHeight)
    layout.exitTrackHeight = exitTrack.offsetHeight
    layout.siteTopAtZero = siteRect.top - scrollerTop + scrollTop
    layout.siteHeight = siteRect.height
  }

  const syncScroll = () => {
    const { vh, vw, runway, exitTrackHeight, siteTopAtZero, siteHeight } = layout
    const scrollTop = scroller.scrollTop
    const progress = Math.max(0, Math.min(1, scrollTop / runway))
    const prevProgress = state.scrollProgress
    state.scrollProgress = progress

    const siteTop = siteTopAtZero - scrollTop
    const siteBottom = siteTop + siteHeight
    const exitStartBottom = vh
    const exitEndBottom = Math.min(-vh * 0.5, vh - exitTrackHeight + 4)
    const exitProgress =
      progress >= 0.96
        ? Math.max(0, Math.min(1, (exitStartBottom - siteBottom) / Math.max(1, exitStartBottom - exitEndBottom)))
        : 0
    const prevExit = state.exitProgress
    state.exitProgress = exitProgress

    syncCueGeometry(vw, vh, progress, exitProgress)
    syncSiteClip(siteShell, siteTop, vw, vh, progress, exitProgress)
    syncScrollControls(sticky, controls, state, progress, exitProgress)
    syncScrollRendering(state, progress, exitProgress, prevProgress, prevExit)
  }

  const onLayoutChange = () => {
    measureLayout()
    syncScroll()
  }

  const resizeObserver = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(onLayoutChange) : undefined
  if (resizeObserver) {
    resizeObserver.observe(scroller)
    resizeObserver.observe(track)
    resizeObserver.observe(exitTrack)
    resizeObserver.observe(sticky)
    resizeObserver.observe(siteShell)
  }

  onLayoutChange()
  scroller.addEventListener('scroll', syncScroll, { passive: true })
  window.addEventListener('resize', onLayoutChange, { passive: true })
  return () => {
    cancelScrollAnimRef.current?.()
    resizeObserver?.disconnect()
    scroller.removeEventListener('scroll', syncScroll)
    window.removeEventListener('resize', onLayoutChange)
  }
}

export function smoothScrollTo(
  scroller: HTMLElement | null,
  cancelScrollAnimRef: ScrollAnimationRef,
  targetTop: number,
  durationMs: number,
) {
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
