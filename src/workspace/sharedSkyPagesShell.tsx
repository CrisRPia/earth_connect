import { useCallback, useEffect, useRef, useState } from 'react'
import { BridgeHero } from '../hero/BridgeHero.tsx'
import type { EarthWorkspaceResources } from './earthWorkspaceResources.ts'
import type { ShaderProject } from './shaderProject.ts'
import {
  loadSavedProject,
  loadWorkspaceModule,
  prefetchWorkspaceAssets,
  routeFromLocation,
  type AppRoute,
  type SharedSkyWorkspaceComponent,
} from './sharedSkyPagesNavigation.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'

function WorkspaceLoadError({
  message,
  onRetry,
  onBack,
}: {
  message: string
  onRetry: () => void
  onBack: () => void
}) {
  return (
    <div
      role="alert"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 100,
        display: 'grid',
        placeItems: 'center',
        background: '#05070c',
        color: '#e6edf5',
        padding: '24px',
      }}
    >
      <div style={{ maxWidth: 420, textAlign: 'center', display: 'grid', gap: 12 }}>
        <p style={{ margin: 0 }}>Could not open the workspace: {message}</p>
        <div style={{ display: 'flex', gap: 10, justifyContent: 'center' }}>
          <button type="button" onClick={onRetry}>
            Retry
          </button>
          <button type="button" onClick={onBack}>
            Back
          </button>
        </div>
      </div>
    </div>
  )
}

function usePagesWorkspace(
  route: AppRoute,
  heroReady: boolean,
  initialWorkspaceComponent: SharedSkyWorkspaceComponent | null,
  initialProject: ShaderProject | null,
  workspaceLoadAttempt: number,
  setWorkspaceLoadError: (error: string | null) => void,
) {
  const [workspaceComponent, setWorkspaceComponent] = useState<SharedSkyWorkspaceComponent | null>(
    () => initialWorkspaceComponent,
  )
  const [project, setProject] = useState<ShaderProject | null>(() => initialProject)

  // Load workspace bundle + saved WGSL project on demand when navigating into /find.
  useEffect(() => {
    if (route !== 'workspace' || (workspaceComponent && project)) return
    let cancelled = false
    void Promise.all([
      workspaceComponent ? Promise.resolve({ default: workspaceComponent }) : loadWorkspaceModule(),
      project ? Promise.resolve(project) : loadSavedProject(),
    ])
      .then(([mod, loadedProject]) => {
        if (cancelled) return
        setWorkspaceLoadError(null)
        setWorkspaceComponent(() => mod.default)
        setProject(loadedProject)
      })
      .catch(error => {
        if (cancelled) return
        setWorkspaceLoadError(error instanceof Error ? error.message : 'Could not load the workspace.')
      })
    return () => {
      cancelled = true
    }
  }, [route, workspaceComponent, project, workspaceLoadAttempt, setWorkspaceLoadError])

  // Silently warm the workspace bundle after the hero has revealed and settled,
  // so clicking Explore doesn't wait to download & parse Monaco from scratch.
  useEffect(() => {
    if (!heroReady || route !== 'hero' || workspaceComponent) return
    let idleId: number | undefined
    const timer = window.setTimeout(() => {
      const ric = (window as { requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number })
        .requestIdleCallback
      if (typeof ric === 'function') {
        idleId = ric(() => prefetchWorkspaceAssets(), { timeout: 2000 })
      } else {
        prefetchWorkspaceAssets()
      }
    }, 1000)
    return () => {
      window.clearTimeout(timer)
      if (idleId !== undefined) {
        ;(window as { cancelIdleCallback?: (id: number) => void }).cancelIdleCallback?.(idleId)
      }
    }
  }, [heroReady, route, workspaceComponent])

  return { workspaceComponent, project, setProject }
}

function useRouteSnapshot(route: AppRoute, heroMounted: boolean) {
  const routeRef = useRef(route)
  const heroMountedRef = useRef(heroMounted)
  useEffect(() => {
    routeRef.current = route
    heroMountedRef.current = heroMounted
  }, [route, heroMounted])
  return { routeRef, heroMountedRef }
}

function useActiveRouteReady(activeRouteReady: boolean, onReadyChange: (ready: boolean) => void) {
  const lastReportedReady = useRef<boolean | null>(null)
  // Keep the loading screen up whenever the active view hasn't finished rendering its first complete frame.
  useEffect(() => {
    if (lastReportedReady.current === null && !activeRouteReady) return
    if (lastReportedReady.current === activeRouteReady) return
    lastReportedReady.current = activeRouteReady
    onReadyChange(activeRouteReady)
  }, [activeRouteReady, onReadyChange])
  return lastReportedReady
}

export function EarthConnectShell({
  initialWorkspaceComponent,
  assets,
  resources,
  initialProject,
  onReadyChange,
}: {
  initialWorkspaceComponent: SharedSkyWorkspaceComponent | null
  assets: WorkspaceAssets
  resources: EarthWorkspaceResources
  initialProject: ShaderProject | null
  onReadyChange: (ready: boolean) => void
}) {
  const [route, setRoute] = useState<AppRoute>(routeFromLocation)
  const [heroMounted, setHeroMounted] = useState(route === 'hero')
  const [workspaceReady, setWorkspaceReady] = useState(false)
  const [workspaceLoadError, setWorkspaceLoadError] = useState<string | null>(null)
  const [workspaceLoadAttempt, setWorkspaceLoadAttempt] = useState(0)
  const [heroReady, setHeroReady] = useState(false)
  const { routeRef, heroMountedRef } = useRouteSnapshot(route, heroMounted)
  const activeRouteReady = route === 'hero' ? heroReady : workspaceReady || Boolean(workspaceLoadError)
  const lastReportedReady = useActiveRouteReady(activeRouteReady, onReadyChange)

  const {
    workspaceComponent: Workspace,
    project,
    setProject,
  } = usePagesWorkspace(
    route,
    heroReady,
    initialWorkspaceComponent,
    initialProject,
    workspaceLoadAttempt,
    setWorkspaceLoadError,
  )

  const openWorkspace = useCallback(() => {
    if (route === 'workspace' && !workspaceLoadError) return
    if (routeFromLocation() !== 'workspace') window.history.pushState(null, '', '/find')
    setWorkspaceLoadError(null)
    setWorkspaceReady(false)
    setRoute('workspace')
    if (workspaceLoadError) setWorkspaceLoadAttempt(n => n + 1)
  }, [route, workspaceLoadError])

  useEffect(() => {
    const onPopState = () => {
      const next = routeFromLocation()
      setRoute(next)
      setWorkspaceReady(false)
      if (heroMountedRef.current) return
      lastReportedReady.current = false
      onReadyChange(false)
      if (next === 'hero') {
        // Cover in the same render batch as the hero remount.
        setHeroReady(false)
        setHeroMounted(true)
      }
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [onReadyChange, lastReportedReady, heroMountedRef])

  const handleWorkspaceReady = useCallback(() => {
    setWorkspaceReady(true)
    if (routeRef.current === 'workspace' && heroMountedRef.current) {
      setHeroMounted(false)
      setHeroReady(false)
    }
  }, [routeRef, heroMountedRef])
  const handleHeroReady = useCallback(() => setHeroReady(true), [])

  const openingWorkspace = route === 'workspace' && !workspaceReady && !workspaceLoadError
  return (
    <>
      {route === 'workspace' && Workspace && project && (
        <div>
          <Workspace
            assets={assets}
            resources={resources}
            initialProject={project}
            onProjectChange={setProject}
            onReady={handleWorkspaceReady}
          />
        </div>
      )}
      {route === 'workspace' && workspaceLoadError && (
        <WorkspaceLoadError
          message={workspaceLoadError}
          onRetry={() => {
            setWorkspaceLoadError(null)
            setWorkspaceLoadAttempt(n => n + 1)
          }}
          onBack={() => {
            setWorkspaceLoadError(null)
            window.history.pushState(null, '', '/')
            setRoute('hero')
            setHeroMounted(true)
          }}
        />
      )}
      {heroMounted && (
        <BridgeHero
          assets={assets}
          resources={resources}
          leaving={false}
          opening={openingWorkspace}
          onPrefetchWorkspace={prefetchWorkspaceAssets}
          onOpenWorkspace={openWorkspace}
          onReady={handleHeroReady}
        />
      )}
    </>
  )
}
