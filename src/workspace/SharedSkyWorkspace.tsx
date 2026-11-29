import type { WorkspaceAssets } from './workspaceAssets.ts'
import {
  Component,
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type ComponentProps,
  type Dispatch,
  type SetStateAction,
} from 'react'
import { createPortal } from 'react-dom'
import { ignoreRejection } from '../bestEffort.ts'
import { DEFAULT_SCORE_SHADER, SCORE_SHADER_PRELUDE } from '../earth-score/custom-shader.ts'
import type { WgslDiagnostic } from './WgslEditor'
import { helloWorldExample, helloWorldInitialView } from './helloWorldExample.ts'
import { createEarthWorkspaceResources, type EarthWorkspaceResources } from './earthWorkspaceResources'
import {
  assembleShaderProject,
  defaultShaderProject,
  defaultShaderSource,
  readShaderProject,
  resolveShaderFiles,
  saveShaderProject,
  selectShaderModule,
  shaderModuleId,
  type ShaderProject,
} from './shaderProject'
import { initialPreviewFileId } from './shaderLayout.ts'
import { endStartupSpan, startStartupSpan } from './startupTiming.ts'
import { SkyScene, type SceneRun } from './sharedSkyScene.tsx'
import './SharedSkyWorkspace.css'

const wgslEditorImport = import.meta.env.VITE_WORKSPACE_STANDALONE ? null : import('./WgslEditor')
const WgslEditor = wgslEditorImport ? lazy(() => wgslEditorImport) : null

class ShaderEditorBoundary extends Component<{ children: ReactNode; onError: () => void }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: Error) {
    console.error('Could not load the shader editor', error)
    this.props.onError()
  }

  render() {
    if (this.state.failed) {
      return <p role="status">The shader editor could not load. Reload the page to try again.</p>
    }
    return this.props.children
  }
}

const vimPreference = 'earth-connect-wgsl-vim'
function readVim() {
  try {
    return localStorage.getItem(vimPreference) === 'true'
  } catch {
    return false
  }
}

const introShader = assembleShaderProject([helloWorldExample])

function FilePreview({
  assets,
  file,
  files,
  resources,
  run,
  onDiagnostics,
  onInsert,
  footer,
  onPreviewReady,
}: {
  onPreviewReady: (fileId: string) => void
  footer?: boolean
  assets: WorkspaceAssets
  file: string
  files: ReturnType<typeof resolveShaderFiles>
  resources: EarthWorkspaceResources
  run?: SceneRun
  onDiagnostics: (fileId: string, diagnostics: WgslDiagnostic[] | undefined) => void
  onInsert: (fileId: string, text: string) => void
}) {
  const assembled = useMemo(() => assembleShaderProject(selectShaderModule(files, file)), [files, file])
  const diagnostics = useCallback(
    (value: WgslDiagnostic[] | undefined) => onDiagnostics(file, value),
    [file, onDiagnostics],
  )
  const insert = useCallback((text: string) => onInsert(file, text), [file, onInsert])
  const onReady = useCallback(() => onPreviewReady(file), [file, onPreviewReady])
  return (
    <SkyScene
      assets={assets}
      onReady={onReady}
      fileId={file}
      footer={footer}
      assembled={assembled}
      resources={resources}
      run={run}
      onDiagnostics={diagnostics}
      onInsert={insert}
      initialView={file === helloWorldExample.id ? helloWorldInitialView : undefined}
    />
  )
}

type WorkspaceProps = {
  assets: WorkspaceAssets
  resources?: EarthWorkspaceResources
  initialProject?: ShaderProject
  onProjectChange?: (project: ShaderProject) => void
  onReady: () => void
}

function StandaloneSkyWorkspace({ assets, onReady }: WorkspaceProps) {
  const sceneReady = useCallback(() => {
    onReady()
  }, [onReady])
  return (
    <main className="shared-sky">
      <SkyScene assets={assets} assembled={introShader} onReady={sceneReady} initialView={helloWorldInitialView} />
    </main>
  )
}

export default function SharedSkyWorkspace({
  assets,
  resources,
  initialProject,
  onProjectChange,
  onReady,
}: WorkspaceProps) {
  if (!WgslEditor) return <StandaloneSkyWorkspace assets={assets} onReady={onReady} />
  return (
    <ShaderWorkspace
      assets={assets}
      resources={resources}
      initialProject={initialProject}
      onProjectChange={onProjectChange}
      onReady={onReady}
    />
  )
}

function useShaderProjectFiles(initialProject?: ShaderProject, onProjectChange?: (project: ShaderProject) => void) {
  const [projectFiles, setProjectFiles] = useState<ShaderProject>(() => initialProject ?? defaultShaderProject())
  const currentProject = useRef(projectFiles)
  const projectLoaded = useRef(initialProject !== undefined)
  const persistedProject = useRef(projectFiles)
  const shaderFiles = useMemo(() => resolveShaderFiles(projectFiles, DEFAULT_SCORE_SHADER), [projectFiles])
  useEffect(() => {
    if (projectLoaded.current) return
    let cancelled = false
    void readShaderProject().then(loaded => {
      if (cancelled || projectLoaded.current) return
      projectLoaded.current = true
      persistedProject.current = loaded
      currentProject.current = loaded
      setProjectFiles(loaded)
      onProjectChange?.(loaded)
    })
    return () => {
      cancelled = true
    }
  }, [onProjectChange])
  useEffect(() => {
    if (!projectLoaded.current || projectFiles === persistedProject.current) return
    persistedProject.current = projectFiles
    void saveShaderProject(projectFiles)
  }, [projectFiles])
  function updateProject(next: ShaderProject) {
    projectLoaded.current = true
    currentProject.current = next
    setProjectFiles(next)
    onProjectChange?.(next)
  }

  function changeShader(id: string, source: string) {
    const project = currentProject.current
    const usesDefault =
      project.files.find(file => file.id === id)?.kind !== 'shader' &&
      shaderModuleId(id, project.files) === id &&
      source === defaultShaderSource(id, DEFAULT_SCORE_SHADER)
    updateProject({
      ...project,
      files: project.files.map(file => (file.id === id ? { ...file, source: usesDefault ? null : source } : file)),
    })
  }

  function showFile(id: string) {
    const project = currentProject.current
    const file = project.files.find(file => file.id === id)
    if (!file || (id === project.activeFileId && !file.closed)) return
    updateProject({
      activeFileId: id,
      files: project.files.map(file => (file.id === id && file.closed ? { ...file, closed: false } : file)),
    })
  }

  function addFile(kind: 'shader' | 'helper') {
    const { files } = currentProject.current
    let number = 1
    while (files.some(file => file.name.toLowerCase() === `shader-${number}.wgsl`)) number++
    const id = crypto.randomUUID()
    const source = kind === 'shader' ? DEFAULT_SCORE_SHADER : ''
    updateProject({ activeFileId: id, files: [...files, { id, name: `shader-${number}.wgsl`, source, kind }] })
  }

  function closeFile(id: string) {
    const project = currentProject.current
    const visible = project.files.filter(file => !file.closed)
    const index = visible.findIndex(file => file.id === id)
    if (index < 0) return false
    const replacement = visible[index + 1] ?? visible[index - 1]
    updateProject({
      activeFileId: project.activeFileId === id && replacement ? replacement.id : project.activeFileId,
      files: project.files.map(file => (file.id === id ? { ...file, closed: true } : file)),
    })
    return true
  }

  function renameFile(id: string, name: string) {
    const project = currentProject.current
    updateProject({ ...project, files: project.files.map(file => (file.id === id ? { ...file, name } : file)) })
  }

  return { projectFiles, shaderFiles, changeShader, showFile, addFile, closeFile, renameFile }
}

function useEditorVim() {
  const [vim, setVim] = useState(readVim)
  const toggleVim = useCallback(() => setVim(previous => !previous), [])
  useEffect(() => {
    try {
      localStorage.setItem(vimPreference, String(vim))
    } catch {
      /* Storage may be unavailable. */
    }
  }, [vim])

  return { vim, toggleVim }
}

function useShaderPreviewState() {
  const [insertion, setInsertion] = useState<{ id: number; fileId: string; text: string }>()
  const clearInsertion = useCallback(
    (id: number) => setInsertion(previous => (previous?.id === id ? undefined : previous)),
    [],
  )
  const sequence = useRef(0)
  const [shaderRuns, setShaderRuns] = useState<Record<string, SceneRun>>({})
  const [sceneDiagnostics, setSceneDiagnostics] = useState<Record<string, WgslDiagnostic[]>>({})
  const diagnostics = useMemo(() => Object.values(sceneDiagnostics).flat(), [sceneDiagnostics])

  function previewShader(fileId: string, source: string) {
    const run = { id: ++sequence.current, source }
    setShaderRuns(previous => ({ ...previous, [fileId]: run }))
  }

  const removePreviewState = useCallback((fileId: string) => {
    setShaderRuns(previous => Object.fromEntries(Object.entries(previous).filter(([id]) => id !== fileId)))
    setSceneDiagnostics(previous => {
      if (!previous[fileId]) return previous
      const next = { ...previous }
      delete next[fileId]
      return next
    })
  }, [])

  const updateDiagnostics = useCallback((fileId: string, diagnostics: WgslDiagnostic[] | undefined) => {
    setSceneDiagnostics(previous => {
      if (diagnostics?.length) return { ...previous, [fileId]: diagnostics }
      if (!previous[fileId]) return previous
      const next = { ...previous }
      delete next[fileId]
      return next
    })
  }, [])
  const insertPoint = useCallback((fileId: string, text: string) => {
    setInsertion({ id: ++sequence.current, fileId, text })
  }, [])

  return {
    insertion,
    clearInsertion,
    shaderRuns,
    diagnostics,
    previewShader,
    removePreviewState,
    updateDiagnostics,
    insertPoint,
  }
}

type SetState<T> = Dispatch<SetStateAction<T>>

function usePrewarmedHosts(
  initialPreview: string | undefined,
  setHosts: SetState<Map<string, HTMLElement>>,
  setOpenPreviews: SetState<readonly string[]>,
  setStartedPreviews: SetState<ReadonlySet<string>>,
) {
  const prewarmParking = useRef<HTMLDivElement>(null)
  const prewarmedHosts = useRef(new Map<string, HTMLElement>())

  // Pre-mount the initial preview canvas into an offscreen parking container
  // immediately so SurfaceRenderer, SolarScene, and the first WGSL score run in
  // parallel with Monaco workbench initialization, then move seamlessly into
  // the Monaco preview pane once it mounts.
  useLayoutEffect(() => {
    const parking = prewarmParking.current
    if (!initialPreview || !parking) return
    const host = document.createElement('div')
    host.className = 'sky-preview-host'
    parking.append(host)
    const map = prewarmedHosts.current
    map.set(initialPreview, host)
    setHosts(previous =>
      previous.get(initialPreview) === host ? previous : new Map(previous).set(initialPreview, host),
    )
    setOpenPreviews(previous => (previous.includes(initialPreview) ? previous : [...previous, initialPreview]))
    setStartedPreviews(previous => (previous.has(initialPreview) ? previous : new Set([...previous, initialPreview])))
    return () => {
      if (map.get(initialPreview) === host) {
        map.delete(initialPreview)
        host.remove()
        setHosts(previous => {
          if (previous.get(initialPreview) !== host) return previous
          const next = new Map(previous)
          next.delete(initialPreview)
          return next
        })
      }
    }
  }, [initialPreview, setHosts, setOpenPreviews, setStartedPreviews])

  const takePrewarmedHost = useCallback((fileId: string) => {
    const host = prewarmedHosts.current.get(fileId)
    if (host) prewarmedHosts.current.delete(fileId)
    return host
  }, [])

  const discardPrewarmedHosts = useCallback(() => {
    // Discard any prewarmed preview host that the restored layout didn't claim.
    if (prewarmedHosts.current.size) {
      const unclaimed = [...prewarmedHosts.current.entries()]
      prewarmedHosts.current.clear()
      for (const [, host] of unclaimed) host.remove()
      const ids = new Set(unclaimed.map(([id]) => id))
      setHosts(previous => {
        const next = new Map(previous)
        for (const id of ids) next.delete(id)
        return next
      })
      setOpenPreviews(previous => previous.filter(id => !ids.has(id)))
    }
  }, [setHosts, setOpenPreviews])

  return { prewarmParking, takePrewarmedHost, discardPrewarmedHosts }
}

function usePreviewHosts(initialPreview: string | undefined, removePreviewState: (id: string) => void) {
  const [hosts, setHosts] = useState(new Map<string, HTMLElement>())
  const [openPreviews, setOpenPreviews] = useState<readonly string[]>([])
  const [visiblePreviews, setVisiblePreviews] = useState<readonly string[]>([])
  const [startedPreviews, setStartedPreviews] = useState<ReadonlySet<string>>(() => new Set())
  const [readyPreviews, setReadyPreviews] = useState<ReadonlySet<string>>(() => new Set())
  const [layoutReady, setLayoutReady] = useState(false)
  const { prewarmParking, takePrewarmedHost, discardPrewarmedHosts } = usePrewarmedHosts(
    initialPreview,
    setHosts,
    setOpenPreviews,
    setStartedPreviews,
  )

  const onVisiblePreviews = useCallback((ids: readonly string[]) => {
    setVisiblePreviews(ids)
    setStartedPreviews(previous => new Set([...previous, ...ids]))
  }, [])
  const onPreviewReady = useCallback((id: string) => {
    setReadyPreviews(previous => (previous.has(id) ? previous : new Set([...previous, id])))
  }, [])
  const onLayoutReady = useCallback(() => {
    discardPrewarmedHosts()
    endStartupSpan('monaco')
    setLayoutReady(true)
  }, [discardPrewarmedHosts])

  const onPreviewHost = useCallback(
    (fileId: string, host?: HTMLElement) => {
      if (host) {
        host.classList.add('sky-preview-host')
        setHosts(previous => {
          if (previous.get(fileId) === host) return previous
          return new Map(previous).set(fileId, host)
        })
      } else {
        setHosts(previous => {
          if (!previous.has(fileId)) return previous
          const next = new Map(previous)
          next.delete(fileId)
          return next
        })
        setReadyPreviews(previous => new Set([...previous].filter(id => id !== fileId)))
        setStartedPreviews(previous => new Set([...previous].filter(id => id !== fileId)))
        removePreviewState(fileId)
      }
    },
    [removePreviewState],
  )

  return {
    hosts,
    openPreviews,
    setOpenPreviews,
    visiblePreviews,
    startedPreviews,
    readyPreviews,
    layoutReady,
    prewarmParking,
    takePrewarmedHost,
    onVisiblePreviews,
    onPreviewReady,
    onLayoutReady,
    onPreviewHost,
  }
}

function useWorkbenchReadiness(
  {
    layoutReady,
    visiblePreviews,
    readyPreviews,
    openPreviews,
  }: Pick<ReturnType<typeof usePreviewHosts>, 'layoutReady' | 'visiblePreviews' | 'readyPreviews' | 'openPreviews'>,
  workbenchFailed: boolean,
  onReady: () => void,
  activeFile: string,
  shaderFiles: ReturnType<typeof resolveShaderFiles>,
  resources: EarthWorkspaceResources,
) {
  const [fallbackReady, setFallbackReady] = useState(false)
  const [analyzerEnabled, setAnalyzerEnabled] = useState(false)
  const [analyzerReady, setAnalyzerReady] = useState(false)
  const onAnalyzerReady = useCallback(() => setAnalyzerReady(true), [])
  const onFallbackReady = useCallback(() => setFallbackReady(true), [])
  useEffect(() => {
    if (workbenchFailed ? fallbackReady : layoutReady && visiblePreviews.every(id => readyPreviews.has(id))) {
      onReady()
      let frame2 = 0
      const frame1 = requestAnimationFrame(() => {
        frame2 = requestAnimationFrame(() => setAnalyzerEnabled(true))
      })
      return () => {
        cancelAnimationFrame(frame1)
        cancelAnimationFrame(frame2)
      }
    }
  }, [workbenchFailed, fallbackReady, layoutReady, visiblePreviews, readyPreviews, onReady])
  useEffect(() => {
    if (!analyzerReady) return
    const controller = new AbortController()
    const { signal } = controller
    const priority = new Set<string>([activeFile, ...openPreviews])
    const ordered = [
      ...shaderFiles.filter(file => priority.has(file.id)),
      ...shaderFiles.filter(file => !file.closed && !priority.has(file.id)),
    ]
    ignoreRejection(
      import('./planetaryShaderAnalysis.ts').then(async ({ analyzePlanetaryShader, mentionsPlanetaryName }) => {
        for (const file of ordered) {
          if (signal.aborted) return
          const assembled = assembleShaderProject(selectShaderModule(shaderFiles, file.id)).source
          if (mentionsPlanetaryName(assembled) < 0) continue
          try {
            const calls = await analyzePlanetaryShader(assembled, signal)
            if (signal.aborted) return
            if (calls.length) resources.prefetchPoints(calls)
          } catch {
            // Ignore incomplete edits or analysis errors during background prefetch.
          }
        }
      }),
    )
    return () => controller.abort()
  }, [shaderFiles, activeFile, openPreviews, analyzerReady, resources])
  return { analyzerEnabled, onAnalyzerReady, onFallbackReady }
}

function ShaderWorkbench({
  onError,
  ...editor
}: Omit<ComponentProps<NonNullable<typeof WgslEditor>>, 'prelude' | 'label' | 'onStartError'> & {
  onError: () => void
}) {
  if (!WgslEditor) return null
  return (
    <section className="sky-workbench" aria-label="Earth score query">
      <div className="sky-wgsl-panel">
        <ShaderEditorBoundary onError={onError}>
          <Suspense fallback={null}>
            <WgslEditor {...editor} prelude={SCORE_SHADER_PRELUDE} label="Earth score WGSL" onStartError={onError} />
          </Suspense>
        </ShaderEditorBoundary>
      </div>
    </section>
  )
}

function ShaderWorkspace({
  assets,
  resources: sharedResources,
  initialProject,
  onProjectChange,
  onReady,
}: WorkspaceProps) {
  const [resources] = useState(() => sharedResources ?? createEarthWorkspaceResources())
  const [workbenchFailed, setWorkbenchFailed] = useState(false)
  const { projectFiles, shaderFiles, changeShader, showFile, addFile, closeFile, renameFile } = useShaderProjectFiles(
    initialProject,
    onProjectChange,
  )
  const { vim, toggleVim } = useEditorVim()
  const previews = useShaderPreviewState()
  const [initialPreview] = useState(() => {
    startStartupSpan('monaco', 'prepare')
    return initialPreviewFileId(projectFiles.files, projectFiles.activeFileId)
  })
  const activeFile = projectFiles.activeFileId
  const { prewarmParking, ...previewHosts } = usePreviewHosts(initialPreview, previews.removePreviewState)
  const { analyzerEnabled, onAnalyzerReady, onFallbackReady } = useWorkbenchReadiness(
    previewHosts,
    workbenchFailed,
    onReady,
    activeFile,
    shaderFiles,
    resources,
  )

  function renderPreview(fileId: string) {
    return (
      <FilePreview
        key={fileId}
        assets={assets}
        file={fileId}
        onPreviewReady={workbenchFailed ? onFallbackReady : previewHosts.onPreviewReady}
        footer={!workbenchFailed}
        files={shaderFiles}
        resources={resources}
        run={previews.shaderRuns[fileId]}
        onDiagnostics={previews.updateDiagnostics}
        onInsert={previews.insertPoint}
      />
    )
  }

  return (
    <main className="shared-sky" data-with-editor="" data-workbench-failed={workbenchFailed ? '' : undefined}>
      <div
        ref={prewarmParking}
        aria-hidden="true"
        style={{
          position: 'fixed',
          left: 0,
          top: 0,
          width: '60vw',
          height: '100vh',
          visibility: 'hidden',
          pointerEvents: 'none',
          zIndex: -1,
        }}
      />
      <ShaderWorkbench
        onPreviewHost={previewHosts.onPreviewHost}
        onPreviewOpenChange={previewHosts.setOpenPreviews}
        onVisiblePreviews={previewHosts.onVisiblePreviews}
        takePrewarmedHost={previewHosts.takePrewarmedHost}
        analyzerEnabled={analyzerEnabled}
        onAnalyzerReady={onAnalyzerReady}
        onLayoutReady={previewHosts.onLayoutReady}
        onError={() => setWorkbenchFailed(true)}
        files={shaderFiles}
        activeFileId={activeFile}
        onChange={changeShader}
        diagnostics={previews.diagnostics}
        onActiveFileChange={showFile}
        onCloseFile={closeFile}
        onNewFile={addFile}
        onRenameFile={renameFile}
        onReopenFile={showFile}
        onToggleVim={toggleVim}
        vim={vim}
        onRun={previews.previewShader}
        insertion={previews.insertion}
        onInserted={previews.clearInsertion}
      />
      {workbenchFailed
        ? renderPreview(activeFile)
        : previewHosts.openPreviews.map(fileId => {
            const host = previewHosts.hosts.get(fileId)
            if (host && previewHosts.startedPreviews.has(fileId))
              return createPortal(renderPreview(fileId), host, fileId)
            return null
          })}
    </main>
  )
}
