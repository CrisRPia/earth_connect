import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { ConstellationLogo } from '../hero/ConstellationLogo.tsx'
import { WEBGPU_UNAVAILABLE_MESSAGE } from '../shader-test/surface-device.ts'
import { endStartupSpan, reportStartupTiming, startStartupSpan } from './startupTiming.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'
import { type DownloadProgress, loadWorkspaceRelease } from './workspaceRelease.ts'
import './WorkspaceStartup.css'

const decimal = new Intl.NumberFormat(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 })
const mb = (bytes: number) => decimal.format(bytes / 1_000_000)
// Hold route-transition overlay long enough after the constellation logo finishes
// fading in (~360ms) so fast transitions never flash and cut away abruptly.
const MIN_TRANSITION_LOGO_HOLD_MS = 550
// Cap how long warm-cache startup waits for ConstellationLogo's first painted frame
// before launching heavy main-device WebGPU initialization.
const MAX_LOGO_FIRST_PAINT_WAIT_MS = 250

type StartupProps = {
  open(assets: WorkspaceAssets, onReady: (ready?: boolean) => void, signal: AbortSignal): Promise<ReactNode>
  embedded?: () => WorkspaceAssets
  loadInitialRelease?: typeof loadWorkspaceRelease
}
type OpenView = (assets: WorkspaceAssets, signal: AbortSignal) => Promise<void>

function useTransitionReveal() {
  const logoReadyAtRef = useRef(0)
  const pendingTransitionRevealRef = useRef<(() => void) | null>(null)
  const revealDelayTimerRef = useRef<number | undefined>(undefined)

  const scheduleTransitionReveal = useCallback((run: () => void) => {
    window.clearTimeout(revealDelayTimerRef.current)
    revealDelayTimerRef.current = undefined
    const shownAt = logoReadyAtRef.current
    if (shownAt === 0) {
      pendingTransitionRevealRef.current = run
      return
    }
    const remaining = Math.max(0, MIN_TRANSITION_LOGO_HOLD_MS - (performance.now() - shownAt))
    if (remaining > 0) {
      revealDelayTimerRef.current = window.setTimeout(() => {
        revealDelayTimerRef.current = undefined
        run()
      }, remaining)
    } else {
      run()
    }
  }, [])

  const markLogoReady = useCallback(() => {
    if (logoReadyAtRef.current === 0) logoReadyAtRef.current = performance.now()
    const pending = pendingTransitionRevealRef.current
    if (pending) {
      pendingTransitionRevealRef.current = null
      scheduleTransitionReveal(pending)
    }
  }, [scheduleTransitionReveal])

  const resetLogoTime = useCallback(() => {
    logoReadyAtRef.current = 0
  }, [])
  const cancelReveal = useCallback(() => {
    pendingTransitionRevealRef.current = null
    window.clearTimeout(revealDelayTimerRef.current)
    revealDelayTimerRef.current = undefined
  }, [])

  return { scheduleTransitionReveal, markLogoReady, resetLogoTime, cancelReveal }
}

function useLogoFirstPaint() {
  const logoReadyRef = useRef(false)
  const logoWaitersRef = useRef<Set<() => void>>(new Set())

  const notifyLogoFirstPaint = useCallback(() => {
    logoReadyRef.current = true
    for (const notify of [...logoWaitersRef.current]) notify()
    logoWaitersRef.current.clear()
  }, [])

  const resetLogoFirstPaint = useCallback(() => {
    logoReadyRef.current = false
  }, [])

  const waitForLogoFirstPaint = useCallback((signal: AbortSignal): Promise<void> => {
    if (logoReadyRef.current || signal.aborted) return Promise.resolve()
    return new Promise<void>(resolve => {
      const done = () => {
        window.clearTimeout(timer)
        logoWaitersRef.current.delete(done)
        signal.removeEventListener('abort', done)
        resolve()
      }
      const timer = window.setTimeout(done, MAX_LOGO_FIRST_PAINT_WAIT_MS)
      logoWaitersRef.current.add(done)
      signal.addEventListener('abort', done, { once: true })
    })
  }, [])

  return { notifyLogoFirstPaint, resetLogoFirstPaint, waitForLogoFirstPaint }
}

function useStartupView(open: StartupProps['open'], setError: (error: string) => void) {
  const [workspace, setWorkspace] = useState<{ id: number; view: ReactNode }>()
  const [ready, setReady] = useState(false)
  const [transitioning, setTransitioning] = useState(false)
  const [logoCycle, setLogoCycle] = useState(0)
  const [logoReady, setLogoReady] = useState(false)
  const [logoDismissed, setLogoDismissed] = useState(false)
  const nextView = useRef(0)
  const readyToken = useRef(0)
  const isTransitioningRef = useRef(false)
  const { notifyLogoFirstPaint, resetLogoFirstPaint, waitForLogoFirstPaint } = useLogoFirstPaint()
  const { scheduleTransitionReveal, markLogoReady, resetLogoTime, cancelReveal } = useTransitionReveal()

  const openView = useCallback(
    async (assets: WorkspaceAssets, signal: AbortSignal) => {
      const id = ++nextView.current
      const isCurrent = () => id === nextView.current && !signal.aborted
      isTransitioningRef.current = false
      resetLogoTime()
      cancelReveal()
      setReady(false)
      setTransitioning(false)
      setWorkspace(undefined)
      setError('')
      let initialReported = false
      signal.addEventListener('abort', () => cancelReveal(), { once: true })
      const onReady = (isReady = true) => {
        if (!isCurrent()) return
        const token = ++readyToken.current
        cancelReveal()
        if (!isReady) {
          isTransitioningRef.current = true
          resetLogoFirstPaint()
          resetLogoTime()
          setTransitioning(true)
          setReady(false)
          setLogoReady(false)
          setLogoDismissed(false)
          setLogoCycle(value => value + 1)
          return
        }
        const finishReveal = () => {
          // Leave a full paint opportunity for Monaco, the preview controls and
          // the already completed WebGPU canvas before removing the overlay.
          if (!initialReported) startStartupSpan('reveal', 'settle')
          requestAnimationFrame(() =>
            requestAnimationFrame(() => {
              if (!isCurrent() || token !== readyToken.current) return
              if (!initialReported) {
                initialReported = true
                endStartupSpan('reveal')
                reportStartupTiming()
              }
              isTransitioningRef.current = false
              setTransitioning(false)
              setReady(true)
            }),
          )
        }
        if (isTransitioningRef.current) {
          scheduleTransitionReveal(() => {
            if (isCurrent() && token === readyToken.current) finishReveal()
          })
        } else {
          finishReveal()
        }
      }
      try {
        const view = await open(assets, onReady, signal)
        if (isCurrent()) setWorkspace({ id, view })
      } catch (cause) {
        if (isCurrent()) setError(cause instanceof Error ? cause.message : String(cause))
      }
    },
    [open, setError, resetLogoFirstPaint, resetLogoTime, cancelReveal, scheduleTransitionReveal],
  )

  const handleLogoReady = useCallback(() => {
    notifyLogoFirstPaint()
    setLogoReady(true)
    markLogoReady()
  }, [notifyLogoFirstPaint, markLogoReady])

  const clearView = useCallback(() => {
    nextView.current++
    setWorkspace(undefined)
  }, [])

  function resetView() {
    clearView()
    readyToken.current++
    resetLogoFirstPaint()
    setReady(false)
    setTransitioning(false)
    setLogoReady(false)
    setLogoDismissed(false)
    setLogoCycle(value => value + 1)
  }

  return {
    workspace,
    openView,
    clearView,
    resetView,
    ready,
    transitioning,
    logoCycle,
    logoReady,
    logoDismissed,
    setLogoDismissed,
    handleLogoReady,
    waitForLogoFirstPaint,
  }
}

function throttleDownloadProgress(signal: AbortSignal, setProgress: (progress: DownloadProgress) => void) {
  let lastProgressFlush = 0
  let pendingProgress: DownloadProgress | undefined
  let progressTimer: number | undefined
  const flushProgress = (state: DownloadProgress) => {
    pendingProgress = undefined
    lastProgressFlush = performance.now()
    if (!signal.aborted) setProgress(state)
  }
  const onProgress = (state: DownloadProgress) => {
    if (signal.aborted) return
    const now = performance.now()
    const isEdge = state.downloaded === 0 || (state.total > 0 && state.downloaded >= state.total) || state.fallback
    if (isEdge || now - lastProgressFlush >= 50) {
      window.clearTimeout(progressTimer)
      progressTimer = undefined
      flushProgress(state)
    } else {
      pendingProgress = state
      if (progressTimer === undefined) {
        progressTimer = window.setTimeout(() => {
          progressTimer = undefined
          if (pendingProgress) flushProgress(pendingProgress)
        }, 50)
      }
    }
  }
  signal.addEventListener('abort', () => window.clearTimeout(progressTimer), { once: true })
  return onProgress
}

function useStartupRelease(
  embedded: StartupProps['embedded'],
  loadInitialRelease: StartupProps['loadInitialRelease'],
  openView: OpenView,
  clearView: () => void,
  setError: (error: string) => void,
  waitForLogoFirstPaint: (signal: AbortSignal) => Promise<void>,
) {
  const [attempt, setAttempt] = useState(0)
  const [progress, setProgress] = useState<DownloadProgress>()
  const [unsaved, setUnsaved] = useState(false)
  const [opening, setOpening] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    const refresh = new URLSearchParams(window.location.search).get('refreshCache') === '1'
    async function start() {
      if (!navigator.gpu) {
        setError(WEBGPU_UNAVAILABLE_MESSAGE)
        return
      }
      // Let the browser paint the archive splash before decoding embedded files.
      if (embedded) {
        await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
        signal.throwIfAborted()
        setOpening(true)
        const assets = embedded()
        signal.addEventListener('abort', assets.dispose, { once: true })
        await openView(assets, signal)
        return
      }
      const load = attempt === 0 && loadInitialRelease ? loadInitialRelease : loadWorkspaceRelease
      const onProgress = throttleDownloadProgress(signal, setProgress)
      const release = await load(signal, onProgress, {
        refresh,
        onAssets: assets => {
          if (signal.aborted) return
          void waitForLogoFirstPaint(signal).then(() => {
            if (!signal.aborted) void openView(assets, signal)
          })
        },
      })
      signal.throwIfAborted()
      if (release.saved) {
        setOpening(true)
      } else {
        setUnsaved(true)
      }
    }
    void start().catch(cause => {
      if (signal.aborted) return
      clearView()
      setError(cause instanceof Error ? cause.message : String(cause))
    })
    return () => controller.abort()
  }, [attempt, embedded, loadInitialRelease, openView, clearView, setError, waitForLogoFirstPaint])

  function retryRelease() {
    setProgress(undefined)
    setUnsaved(false)
    setOpening(false)
    setAttempt(value => value + 1)
  }

  return { progress, unsaved, opening, setOpening, retryRelease }
}

function useSlowStartup(opening: boolean, finalizing: boolean, revealed: boolean, error: string, unsaved: boolean) {
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    if ((!opening && !finalizing) || revealed || error || unsaved) return
    let timeout: number | undefined
    function watchVisibleStartup() {
      window.clearTimeout(timeout)
      if (!document.hidden) timeout = window.setTimeout(() => setSlow(true), 120_000)
    }
    watchVisibleStartup()
    document.addEventListener('visibilitychange', watchVisibleStartup)
    return () => {
      window.clearTimeout(timeout)
      document.removeEventListener('visibilitychange', watchVisibleStartup)
    }
  }, [opening, finalizing, revealed, error, unsaved])

  return { slow, setSlow }
}

type StartupStatus = {
  progress?: DownloadProgress
  error: string
  transitioning: boolean
  opening: boolean
  unsaved: boolean
  embedded: boolean
  finalizing: boolean
  slow: boolean
}

function startupMessage({
  progress,
  error,
  transitioning,
  opening,
  unsaved,
  embedded,
  finalizing,
  slow,
}: StartupStatus) {
  if (error) return 'Could not open Earth Connect.'
  if (slow) return 'Earth Connect is taking longer to open.'
  if (transitioning) return 'Opening Earth Connect…'
  if (opening) {
    if (embedded) return 'Opening embedded data…'
    return unsaved || progress?.total ? 'Opening Earth Connect…' : 'Opening saved data…'
  }
  if (unsaved) return 'Your browser could not save the Earth data.'
  if (embedded) return 'Opening embedded data…'
  if (finalizing) return 'Verifying and saving Earth data…'
  if (progress?.total) return `${mb(progress.downloaded)} / ${mb(progress.total)} MB downloaded`
  if (progress) return 'Opening saved data…'
  return 'Checking Earth data…'
}

function StartupDownload({ status }: { status: StartupStatus }) {
  const { progress, error, transitioning, opening, unsaved } = status
  const transferring = !!progress?.total && !opening && !unsaved && !error
  return (
    <>
      {!error && !transitioning && (!unsaved || opening) && (
        <progress
          aria-label="Earth data download"
          max={progress?.total || 1}
          value={progress ? (progress.total ? progress.downloaded : 1) : undefined}
        />
      )}
      <p role={error || (unsaved && !opening) ? 'alert' : 'status'} aria-live={transferring ? 'off' : 'polite'}>
        {startupMessage(status)}
      </p>
    </>
  )
}

function StartupActions({
  error,
  slow,
  canContinue,
  onRetry,
  onContinue,
}: {
  error: string
  slow: boolean
  canContinue: boolean
  onRetry: () => void
  onContinue: () => void
}) {
  if (error) {
    return (
      <>
        <p className="workspace-startup-error">{error}</p>
        <button type="button" onClick={onRetry}>
          Retry
        </button>
      </>
    )
  }
  return (
    <>
      {slow && (
        <button type="button" onClick={() => window.location.reload()}>
          Retry
        </button>
      )}
      {canContinue && (
        <button type="button" onClick={onContinue}>
          Continue without saving
        </button>
      )}
    </>
  )
}

export function WorkspaceStartup({ open, embedded, loadInitialRelease }: StartupProps) {
  const [error, setError] = useState('')
  const {
    workspace,
    openView,
    clearView,
    resetView,
    ready,
    transitioning,
    logoCycle,
    logoReady,
    logoDismissed,
    setLogoDismissed,
    handleLogoReady,
    waitForLogoFirstPaint,
  } = useStartupView(open, setError)
  const { progress, unsaved, opening, setOpening, retryRelease } = useStartupRelease(
    embedded,
    loadInitialRelease,
    openView,
    clearView,
    setError,
    waitForLogoFirstPaint,
  )
  const revealed = opening && ready && !error
  const finalizing = !!progress?.total && progress.downloaded === progress.total
  useEffect(() => {
    if (logoReady || revealed || error) return
    const safety = window.setTimeout(handleLogoReady, 2000)
    return () => window.clearTimeout(safety)
  }, [logoReady, revealed, error, handleLogoReady])
  useEffect(() => {
    if (!revealed) return
    const timer = window.setTimeout(() => setLogoDismissed(true), 280)
    return () => window.clearTimeout(timer)
  }, [revealed, setLogoDismissed])

  const { slow, setSlow } = useSlowStartup(opening, finalizing, revealed, error, unsaved)

  function retry() {
    resetView()
    setSlow(false)
    setError('')
    retryRelease()
  }

  // Keep the logo mounted while the overlay fades out, then release its GPU resources.
  const logoMounted = !revealed || !logoDismissed
  return (
    <>
      {workspace && (
        <div className="workspace-content" key={workspace.id} inert={!revealed}>
          {workspace.view}
        </div>
      )}
      <main
        className="workspace-startup"
        aria-label="Earth Connect startup"
        inert={revealed}
        data-transitioning={transitioning || undefined}
        data-revealed={revealed || undefined}
        data-offline={progress?.fallback || undefined}
      >
        <div className="workspace-startup-content" data-ready={logoReady || Boolean(error) || undefined}>
          {logoMounted && <ConstellationLogo key={logoCycle} onReady={handleLogoReady} />}
          <StartupDownload
            status={{ progress, error, transitioning, opening, unsaved, embedded: Boolean(embedded), finalizing, slow }}
          />
          <StartupActions
            error={error}
            slow={slow}
            canContinue={unsaved && !opening}
            onRetry={retry}
            onContinue={() => setOpening(true)}
          />
        </div>
      </main>
    </>
  )
}
