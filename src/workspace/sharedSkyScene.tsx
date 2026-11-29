import { useEffect, useId, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactNode } from 'react'
import type { BodyId } from '../explorerData'
import earthCamera from '../assets/earth-camera.webp'
import marsCamera from '../assets/mars-camera.webp'
import moonCamera from '../assets/moon-camera.webp'
import type { WorkspaceAssets } from './workspaceAssets.ts'
import type { WgslDiagnostic } from './WgslEditor'
import type { EarthWorkspaceResources } from './earthWorkspaceResources'
import { formatPointCall, type PlanetaryCoordinates } from './planetaryPointCache.ts'
import { findShaderLocation, type assembleShaderProject } from './shaderProject'
import { useEarthWorkspace } from './useEarthWorkspace'

type World = 'earth' | BodyId
type Projection = 'globe' | 'plane'
type Point = { latitude: number; longitude: number }

const worlds = ['earth', 'moon', 'mars'] as const
const worldName = { earth: 'Earth', moon: 'Moon', mars: 'Mars' }
const worldImage = { earth: earthCamera, moon: moonCamera, mars: marsCamera }
const formatPoint = ({ latitude, longitude }: Point) =>
  `${Math.abs(latitude).toFixed(3)}° ${latitude < 0 ? 'S' : 'N'}, ${Math.abs(longitude).toFixed(3)}° ${longitude < 0 ? 'W' : 'E'}`

type PointActions = { x: number; y: number; trigger: HTMLElement }
type PointCopyKind = 'coordinates' | 'expression' | 'sample'
type CopyPoint = (reference: PlanetaryCoordinates, signal: AbortSignal) => Promise<{ code: string; partial: boolean }>

function usePointCopy(body: BodyId, point: Point | undefined, onCopy: CopyPoint) {
  const copying = useRef<AbortController>(null)
  const [copyStatus, setCopyStatus] = useState('')
  const [copyFallback, setCopyFallback] = useState('')
  const fallback = useRef<HTMLTextAreaElement>(null)
  useEffect(() => () => copying.current?.abort(), [])
  useEffect(() => {
    if (copyFallback) fallback.current?.focus()
  }, [copyFallback])

  async function copy(kind: PointCopyKind) {
    if (!point) return
    const reference = { body, ...point }
    copying.current?.abort()
    const controller = new AbortController()
    copying.current = controller
    setCopyFallback('')
    let code = kind === 'expression' ? formatPointCall(reference) : `${point.latitude}, ${point.longitude}`
    let partial = false
    if (kind === 'sample') {
      setCopyStatus('Sampling point…')
      try {
        ;({ code, partial } = await onCopy(reference, controller.signal))
      } catch (error) {
        if (!controller.signal.aborted) setCopyStatus(error instanceof Error ? error.message : String(error))
        return
      }
    }
    if (controller.signal.aborted) return
    try {
      await navigator.clipboard.writeText(code)
      if (!controller.signal.aborted)
        setCopyStatus(partial ? 'Copied available values. Coverage is partial.' : 'Copied.')
    } catch {
      if (controller.signal.aborted) return
      setCopyFallback(code)
      setCopyStatus(
        partial
          ? 'Copy the available values below. Coverage is partial.'
          : 'Clipboard unavailable. Copy the text below.',
      )
    }
  }

  function dismissCopy() {
    setCopyFallback('')
    setCopyStatus('')
  }

  return { copy, copyStatus, copyFallback, fallback, dismissCopy }
}

function PointActionMenu({
  menuId,
  actions,
  onActions,
  reference,
  onInsert,
  copy,
}: {
  menuId: string
  actions: PointActions | null
  onActions: (actions: PointActions | null) => void
  reference: PlanetaryCoordinates
  onInsert?: (text: string) => void
  copy: (kind: PointCopyKind) => Promise<void>
}) {
  const menu = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const popup = menu.current
    if (!popup || !actions) return
    popup.showPopover()
    const { width, height } = popup.getBoundingClientRect()
    popup.style.left = `${Math.max(4, Math.min(actions.x, window.innerWidth - width - 4))}px`
    popup.style.top = `${Math.max(4, Math.min(actions.y, window.innerHeight - height - 4))}px`
    popup.querySelector('button')?.focus()
  }, [actions])

  function closeMenu(restoreFocus = true) {
    menu.current?.hidePopover()
    if (restoreFocus) actions?.trigger.focus()
    onActions(null)
  }

  return (
    <div
      id={menuId}
      ref={menu}
      popover="auto"
      className="sky-point-menu"
      role="menu"
      aria-label="Point actions"
      onToggle={event => {
        if ((event.nativeEvent as ToggleEvent).newState === 'closed') onActions(null)
      }}
      onKeyDown={event => {
        if (event.key === 'Escape') {
          event.preventDefault()
          closeMenu()
          return
        }
        if (event.key === 'Tab') {
          closeMenu()
          return
        }
        const keys = ['ArrowDown', 'ArrowUp', 'Home', 'End']
        if (!keys.includes(event.key)) return
        event.preventDefault()
        const items = Array.from(event.currentTarget.querySelectorAll('button'))
        const current = items.findIndex(item => item === document.activeElement)
        const next =
          event.key === 'Home'
            ? 0
            : event.key === 'End'
              ? items.length - 1
              : (current + (event.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length
        items[next]?.focus()
      }}
    >
      <button
        type="button"
        role="menuitem"
        tabIndex={-1}
        onClick={() => {
          closeMenu()
          void copy('expression')
        }}
      >
        Copy as WGSL expression
      </button>
      {onInsert && (
        <button
          type="button"
          role="menuitem"
          tabIndex={-1}
          onClick={() => {
            closeMenu(false)
            onInsert(formatPointCall(reference))
          }}
        >
          Insert WGSL expression
        </button>
      )}
      <button
        type="button"
        role="menuitem"
        tabIndex={-1}
        onClick={() => {
          closeMenu()
          void copy('sample')
        }}
      >
        Copy sampled WGSL values
      </button>
    </div>
  )
}

function PointPicker({
  body,
  point,
  onInsert,
  onCopy,
  actions,
  onActions,
}: {
  body: BodyId
  point?: Point
  onInsert?: (text: string) => void
  onCopy: CopyPoint
  actions: PointActions | null
  onActions: (actions: PointActions | null) => void
}) {
  const menuId = useId()
  const { copy, copyStatus, copyFallback, fallback, dismissCopy } = usePointCopy(body, point, onCopy)

  function openAtButton(event: ReactMouseEvent<HTMLButtonElement>) {
    const { left, top } = event.currentTarget.getBoundingClientRect()
    event.preventDefault()
    onActions({ x: left, y: top, trigger: event.currentTarget })
  }

  if (!point) return <span>Pick a point on {worldName[body]}.</span>
  const text = `${worldName[body]} · ${formatPoint(point)}`

  return (
    <div className="sky-point-picker">
      <button
        type="button"
        title="Copy coordinates"
        aria-label={`Copy coordinates for ${text}`}
        onClick={() => void copy('coordinates')}
        onContextMenu={openAtButton}
      >
        {text}
      </button>
      <button
        type="button"
        title="Point actions"
        aria-label={`${worldName[body]} point actions`}
        aria-haspopup="menu"
        aria-expanded={actions !== null}
        aria-controls={menuId}
        onClick={openAtButton}
      >
        ⋯
      </button>
      <PointActionMenu
        menuId={menuId}
        actions={actions}
        onActions={onActions}
        reference={{ body, ...point }}
        onInsert={onInsert}
        copy={copy}
      />
      {copyStatus && (
        <span className="sky-point-feedback" role="status">
          {copyStatus}
        </span>
      )}
      {copyFallback && (
        <div className="sky-point-fallback">
          <textarea
            ref={fallback}
            readOnly
            aria-label="Text to copy"
            value={copyFallback}
            onFocus={event => event.target.select()}
          />
          <button type="button" onClick={dismissCopy}>
            Dismiss
          </button>
        </div>
      )}
    </div>
  )
}

export type SceneRun = { id: number; source: string }
type SceneShader = ReturnType<typeof assembleShaderProject>
type SkySceneProps = {
  onReady: () => void
  initialView?: { latitude: number; longitude: number }
  footer?: boolean
  assets: WorkspaceAssets
  resources?: EarthWorkspaceResources
  fileId?: string
  assembled: SceneShader
  run?: SceneRun
  onDiagnostics?: (diagnostics: WgslDiagnostic[] | undefined) => void
  onInsert?: (text: string) => void
}

type SceneEngine = ReturnType<typeof useEarthWorkspace>

function useSceneShader(engine: SceneEngine, { assembled, run, onReady, onDiagnostics, fileId }: SkySceneProps) {
  const pendingPreview = useRef<number>(undefined)
  const previousProgram = useRef<{ source?: string }>(undefined)
  const previousRun = useRef<number | undefined>(undefined)
  const queuedProgram = useRef<{ source: string; delay: number }>(undefined)
  const diagnostics = engine.shaderDiagnostics
  const failed = engine.shaderSource === assembled.source && diagnostics.find(item => item.severity === 'error')
  const { runShader, cancelShader } = engine
  const computed = engine.frameSource === 'computed' && engine.shaderActive
  const populated = computed || (Boolean(engine.frameSource) && Boolean(failed))
  useEffect(() => {
    if ((populated && engine.worldSettled) || engine.surfaceFailed) onReady()
  }, [populated, engine.worldSettled, engine.surfaceFailed, onReady])

  useEffect(() => {
    if (engine.shaderSource !== assembled.source) {
      onDiagnostics?.(undefined)
      return
    }
    onDiagnostics?.(
      diagnostics.map(diagnostic => {
        const location = findShaderLocation(assembled.segments, diagnostic.line)
        return { ...diagnostic, fileId: location?.fileId ?? fileId, line: location?.line ?? diagnostic.line }
      }),
    )
  }, [engine.shaderSource, assembled, diagnostics, fileId, onDiagnostics])

  const sourceCode = assembled.source
  useEffect(() => {
    const forced = run && previousRun.current !== run.id
    const previous = previousProgram.current
    if (forced || previous?.source !== sourceCode) {
      cancelShader()
      previousProgram.current = { source: sourceCode }
      previousRun.current = run?.id
      queuedProgram.current = forced
        ? { source: run.source, delay: 0 }
        : sourceCode !== undefined
          ? { source: sourceCode, delay: previous ? 75 : 0 }
          : undefined
    }
    const pending = queuedProgram.current
    if (!pending) return
    pendingPreview.current = window.setTimeout(() => {
      queuedProgram.current = undefined
      runShader(pending.source)
    }, pending.delay)
    return () => window.clearTimeout(pendingPreview.current)
  }, [sourceCode, run, runShader, cancelShader])

  return failed || undefined
}

type SceneStatus = {
  progress: string | false
  partial: boolean
  shaderError?: string
  error: string
  retry: () => void
}

function sceneStatus(earth: boolean, engine: SceneEngine, shaderError?: string): SceneStatus {
  const progress = (engine.busy || (earth && !engine.ready && !engine.error)) && engine.status
  const partial = earth && engine.shaderActive && engine.shaderPartial
  return { progress, partial, shaderError, error: engine.error, retry: engine.retry }
}

function inspectionReading(inspection: NonNullable<SceneEngine['inspection']>, shaderActive: boolean) {
  const scoreLabel = shaderActive ? 'score' : 'similarity'
  const inspectionScore =
    inspection.score == null
      ? shaderActive
        ? 'Score unavailable'
        : 'Similarity unavailable'
      : `${(100 * inspection.score).toFixed(1)}% ${scoreLabel}`
  const inspectionElevation =
    inspection.elevation == null ? undefined : `${Math.round(inspection.elevation).toLocaleString()} m`
  return { inspectionScore, inspectionElevation }
}

function WorldNavigation({ body, focus }: { body: World; focus: (body: World) => void }) {
  return (
    <nav className="sky-nav" aria-label="Center camera">
      {worlds.map(world => (
        <button
          type="button"
          key={world}
          aria-label={worldName[world]}
          title={worldName[world]}
          aria-pressed={body === world}
          onClick={() => focus(world)}
        >
          <img src={worldImage[world]} alt="" width="40" height="40" />
        </button>
      ))}
    </nav>
  )
}

function SceneMapStatus({ progress, partial, shaderError, error, retry }: SceneStatus) {
  return (
    <section className="sky-status" aria-label="Map status">
      <div className="sky-status-live" role="status">
        {partial && <p className="sky-progress">Planetary point coverage is partial.</p>}
        {progress && <p className="sky-progress">{progress}</p>}
      </div>
      {shaderError !== undefined && !error && (
        <div className="sky-error">
          <p role="alert">{shaderError}</p>
        </div>
      )}
      {error && (
        <div className="sky-error">
          <p role="alert">{error}</p>
          <button type="button" onClick={retry}>
            Retry
          </button>
        </div>
      )}
    </section>
  )
}

function SceneEarthTools({
  projection,
  project,
  engine,
}: {
  projection: Projection
  project: (projection: Projection) => void
  engine: SceneEngine
}) {
  return (
    <div className="sky-earth-tools">
      <div className="sky-projection sky-glass" role="group" aria-label="Earth projection">
        <button type="button" aria-pressed={projection === 'globe'} onClick={() => project('globe')}>
          Globe
        </button>
        <button type="button" aria-pressed={projection === 'plane'} onClick={() => project('plane')}>
          Flat map
        </button>
      </div>
      {engine.mapName && (
        <aside
          className="sky-legend sky-glass"
          aria-label={engine.shaderActive ? 'Relative score' : 'Relative similarity'}
        >
          <strong>{engine.shaderActive ? 'Relative score' : 'Relative similarity'}</strong>
          <i aria-hidden="true" />
          <div>
            <span>Lower</span>
            <span>Higher</span>
          </div>
        </aside>
      )}
    </div>
  )
}

function SceneInspection({
  inspection,
  shaderActive,
  footer,
}: {
  inspection: NonNullable<SceneEngine['inspection']>
  shaderActive: boolean
  footer?: boolean
}) {
  const { inspectionScore, inspectionElevation } = inspectionReading(inspection, shaderActive)
  if (footer) {
    return (
      <div className="sky-preview-reading">
        <span>{formatPoint(inspection)}</span>
        <span>{inspectionScore}</span>
        {inspectionElevation && <span title="Elevation">{inspectionElevation}</span>}
      </div>
    )
  }
  return (
    <div className="sky-inspection sky-glass">
      <strong>{formatPoint(inspection)}</strong>
      <div>
        <span>{inspectionScore}</span>
        {inspectionElevation && <span>{inspectionElevation}</span>}
      </div>
    </div>
  )
}

function ScenePreviewFooter({
  pointPicker,
  earth,
  engine,
  projection,
  project,
  status: { progress, partial, shaderError, error, retry },
}: {
  pointPicker: ReactNode
  earth: boolean
  engine: SceneEngine
  projection: Projection
  project: (projection: Projection) => void
  status: SceneStatus
}) {
  const showEarthTools = earth && engine.ready
  const toggleProjection = projection === 'globe' ? 'plane' : 'globe'
  return (
    <footer className="sky-preview-footer" aria-label="Preview controls and status">
      {pointPicker}
      {showEarthTools && (
        <button
          type="button"
          title={projection === 'globe' ? 'Switch to flat map' : 'Switch to globe'}
          onClick={() => project(toggleProjection)}
        >
          {projection === 'globe' ? 'Globe' : 'Flat map'}
        </button>
      )}
      {showEarthTools && engine.mapName && (
        <div className="sky-preview-legend">
          <span>{engine.shaderActive ? 'Relative score' : 'Relative similarity'}</span>
          <span
            className="sky-preview-ramp"
            role="img"
            aria-label="Lower scores in dark purple to higher scores in pale yellow"
          >
            <span aria-hidden="true">Lower</span>
            <i />
            <span aria-hidden="true">Higher</span>
          </span>
        </div>
      )}
      {earth && engine.inspection && (
        <SceneInspection inspection={engine.inspection} shaderActive={engine.shaderActive} footer />
      )}
      {progress && <span role="status">{progress}</span>}
      {partial && (
        <span className="sky-preview-warning" role="status">
          Planetary point coverage is partial.
        </span>
      )}
      {(error || shaderError !== undefined) && (
        <div className="sky-preview-error">
          <span role="alert">{error || shaderError}</span>
          {error && (
            <button type="button" onClick={retry}>
              Retry
            </button>
          )}
        </div>
      )}
    </footer>
  )
}

export function SkyScene(props: SkySceneProps) {
  const { assets, resources, fileId, onInsert, footer, initialView } = props
  const canvas = useRef<HTMLCanvasElement>(null)
  const [pointActions, setPointActions] = useState<PointActions | null>(null)
  const [body, setBody] = useState<World>('earth')
  const [projection, setProjection] = useState<Projection>('globe')
  const [points, setPoints] = useState<Partial<Record<BodyId, Point>>>({})
  const engine = useEarthWorkspace(canvas, assets, pickPoint, resources, initialView)
  const failed = useSceneShader(engine, props)

  function project(next: Projection) {
    setProjection(next)
    engine.setProjection(next)
  }

  function focus(next: World) {
    setPointActions(null)
    if (next !== 'earth' && projection === 'plane') project('globe')
    setBody(next)
    engine.focus(next)
  }

  function stagePoint(source: BodyId, latitude: number, longitude: number) {
    setPoints(previous => ({ ...previous, [source]: { latitude, longitude } }))
    engine.place({ body: source, latitude, longitude })
    resources?.prefetchPoints([{ body: source, latitude, longitude }])
  }

  function pickPoint(source: BodyId, latitude: number, longitude: number) {
    if (body === source) stagePoint(source, latitude, longitude)
  }

  function openSurfaceActions(event: ReactMouseEvent<HTMLCanvasElement>) {
    const point = engine.pickSourceAt(event.clientX, event.clientY)
    if (!point || point.body !== body) return
    event.preventDefault()
    stagePoint(point.body, point.latitude, point.longitude)
    setPointActions({ x: event.clientX, y: event.clientY, trigger: event.currentTarget })
  }

  const earth = body === 'earth'
  const source = earth ? null : body
  const showStandaloneEarth = !footer && earth
  const status = sceneStatus(earth, engine, failed?.message)
  const point = source ? points[source] : undefined
  const pointPicker = source && (
    <PointPicker
      key={`${source}/${point?.latitude}/${point?.longitude}`}
      body={source}
      point={point}
      onInsert={onInsert}
      onCopy={engine.freezePoint}
      actions={pointActions}
      onActions={setPointActions}
    />
  )

  return (
    <div
      className="sky-map"
      data-focus={body}
      data-projection={projection}
      data-preview-file={fileId}
      data-with-footer={footer || undefined}
    >
      <div className="sky-preview-viewport">
        <canvas
          ref={canvas}
          className="sky-canvas"
          onContextMenu={openSurfaceActions}
          aria-label="Interactive solar system. Use arrow keys to move and plus or minus to zoom."
          tabIndex={0}
        />
        <div className="sky-map-overlay">
          <WorldNavigation body={body} focus={focus} />
          {!footer && <SceneMapStatus {...status} />}
        </div>
        {showStandaloneEarth && engine.ready && (
          <SceneEarthTools projection={projection} project={project} engine={engine} />
        )}
        {showStandaloneEarth && engine.inspection && (
          <SceneInspection inspection={engine.inspection} shaderActive={engine.shaderActive} />
        )}
        {!footer && source && <div className="sky-standalone-point-picker">{pointPicker}</div>}
      </div>

      {footer && (
        <ScenePreviewFooter
          pointPicker={pointPicker}
          earth={earth}
          engine={engine}
          projection={projection}
          project={project}
          status={status}
        />
      )}
    </div>
  )
}
