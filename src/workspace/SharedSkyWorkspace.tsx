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
} from 'react'
import { createPortal } from 'react-dom'
import { ignoreRejection } from '../bestEffort.ts'
import { DEFAULT_SCORE_SHADER, SCORE_SHADER_PRELUDE } from '../earth-score/custom-shader.ts'
import type { WgslDiagnostic } from './WgslEditor'
import { helloWorldExample, helloWorldInitialView } from './helloWorldExample.ts'
import type { EarthWorkspaceResources } from './earthWorkspaceResources'
import {
  createShaderProjectAutosave,
  defaultShaderSource,
  resolveShaderFiles,
  shaderModuleId,
  shaderModulePrograms,
  type ShaderProject,
} from './shaderProject'
import { initialPreviewFileId } from './shaderLayout.ts'
import { endStartupSpan, startStartupSpan } from './startupTiming.ts'
import { SkyScene, type SceneRun } from './sharedSkyScene.tsx'
import './SharedSkyWorkspace.css'

const WgslEditor = lazy(() => import('./WgslEditor'))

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

function FilePreview({
  assets,
  file,
  assembled,
  visible,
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
  assembled: ReturnType<ReturnType<typeof shaderModulePrograms>>
  visible: boolean
  resources: EarthWorkspaceResources
  run?: SceneRun
  onDiagnostics: (fileId: string, diagnostics: WgslDiagnostic[] | undefined) => void
  onInsert: (fileId: string, text: string) => void
}) {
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
      visible={visible}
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
  resources: EarthWorkspaceResources
  initialProject: ShaderProject
  onProjectChange: (project: ShaderProject) => void
  onReady: () => void
}

function editProjectSource(project: ShaderProject, id: string, source: string) {
  const file = project.files.find(file => file.id === id)
  if (!file) return project
  const usesDefault =
    file.kind !== 'shader' &&
    source === defaultShaderSource(id, DEFAULT_SCORE_SHADER) &&
    shaderModuleId(id, project.files) === id
  const nextSource = usesDefault ? null : source
  if (file.source === nextSource) return project
  return { ...project, files: project.files.map(entry => (entry === file ? { ...file, source: nextSource } : entry)) }
}

function useShaderProjectFiles(initialProject: ShaderProject, onProjectChange: WorkspaceProps['onProjectChange']) {
  const [{ project, editorFiles }, setSnapshot] = useState(() => ({
    project: initialProject,
    editorFiles: resolveShaderFiles(initialProject, DEFAULT_SCORE_SHADER),
  }))
  const [autosave] = useState(() => createShaderProjectAutosave())
  const currentProject = useRef(initialProject)
  const publishedProject = useRef(initialProject)
  const previewTimer = useRef<ReturnType<typeof setTimeout>>(undefined)
  const shaderFiles = useMemo(() => resolveShaderFiles(project, DEFAULT_SCORE_SHADER), [project])
  const publishProject = useCallback(
    (structureChanged = false) => {
      clearTimeout(previewTimer.current)
      const next = currentProject.current
      if (publishedProject.current === next) return
      publishedProject.current = next
      setSnapshot(previous => ({
        project: next,
        editorFiles: structureChanged ? resolveShaderFiles(next, DEFAULT_SCORE_SHADER) : previous.editorFiles,
      }))
      onProjectChange(next)
    },
    [onProjectChange],
  )

  const flushProject = useCallback(() => {
    publishProject()
    void autosave.flush()
  }, [autosave, publishProject])
  const readFileSource = useCallback((id: string) => {
    const file = currentProject.current.files.find(file => file.id === id)
    return file && (file.source ?? defaultShaderSource(id, DEFAULT_SCORE_SHADER))
  }, [])

  useEffect(() => {
    const onPageExit = () => void autosave.flushOnExit()
    window.addEventListener('pagehide', onPageExit)
    return () => {
      window.removeEventListener('pagehide', onPageExit)
      clearTimeout(previewTimer.current)
      if (publishedProject.current !== currentProject.current) onProjectChange(currentProject.current)
      onPageExit()
    }
  }, [autosave, onProjectChange])

  function updateProject(next: ShaderProject, structureChanged = true) {
    currentProject.current = next
    autosave.schedule(next)
    if (structureChanged) {
      publishProject(true)
      return
    }
    clearTimeout(previewTimer.current)
    previewTimer.current = setTimeout(publishProject, 120)
  }

  function changeShader(id: string, source: string) {
    const project = currentProject.current
    const next = editProjectSource(project, id, source)
    if (next !== project) updateProject(next, false)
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

  return {
    project,
    shaderFiles,
    editorFiles,
    publishProject,
    flushProject,
    readFileSource,
    changeShader,
    showFile,
    addFile,
    closeFile,
    renameFile,
  }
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

  function previewShader(fileId: string) {
    const run = { id: ++sequence.current }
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

function usePreviewHosts(initialPreview: string | undefined, removePreviewState: (id: string) => void) {
  const [hosts, setHosts] = useState<ReadonlyMap<string, HTMLElement>>(() => new Map())
  const [visiblePreviews, setVisiblePreviews] = useState<readonly string[]>([])
  const [startedPreviews, setStartedPreviews] = useState<ReadonlySet<string>>(() => new Set())
  const [readyPreviews, setReadyPreviews] = useState<ReadonlySet<string>>(() => new Set())
  const [layoutReady, setLayoutReady] = useState(false)
  const prewarmParking = useRef<HTMLDivElement>(null)
  const prewarmedHost = useRef<HTMLElement | undefined>(undefined)

  // Start the initial canvas while Monaco initializes, then move that host into the restored layout.
  useLayoutEffect(() => {
    const parking = prewarmParking.current
    if (!initialPreview || !parking) return
    const host = document.createElement('div')
    host.className = 'sky-preview-host'
    parking.append(host)
    prewarmedHost.current = host
    setHosts(new Map([[initialPreview, host]]))
    setStartedPreviews(new Set([initialPreview]))
    return () => {
      if (prewarmedHost.current === host) {
        prewarmedHost.current = undefined
        host.remove()
      }
    }
  }, [initialPreview])

  const takePrewarmedHost = useCallback(
    (fileId: string) => {
      if (fileId !== initialPreview) return
      const host = prewarmedHost.current
      prewarmedHost.current = undefined
      return host
    },
    [initialPreview],
  )
  const onVisiblePreviews = useCallback((ids: readonly string[]) => {
    setVisiblePreviews(ids)
    setStartedPreviews(previous => new Set([...previous, ...ids]))
  }, [])
  const onPreviewReady = useCallback((id: string) => {
    setReadyPreviews(previous => (previous.has(id) ? previous : new Set([...previous, id])))
  }, [])
  const clearClosedPreviews = useCallback(
    (closed: readonly string[]) => {
      if (!closed.length) return
      const stillOpen = (previous: ReadonlySet<string>) => new Set([...previous].filter(id => !closed.includes(id)))
      setReadyPreviews(stillOpen)
      setStartedPreviews(stillOpen)
      closed.forEach(removePreviewState)
    },
    [removePreviewState],
  )
  const onPreviewHosts = useCallback(
    (snapshot: ReadonlyMap<string, HTMLElement>, closed: readonly string[]) => {
      setHosts(snapshot)
      clearClosedPreviews(closed)
    },
    [clearClosedPreviews],
  )
  const onLayoutReady = useCallback(() => {
    const host = prewarmedHost.current
    prewarmedHost.current = undefined
    if (host && initialPreview) {
      host.remove()
      setHosts(previous => (previous.get(initialPreview) === host ? new Map() : previous))
      clearClosedPreviews([initialPreview])
    }
    endStartupSpan('monaco')
    setLayoutReady(true)
  }, [clearClosedPreviews, initialPreview])

  return {
    hosts,
    visiblePreviews,
    startedPreviews,
    readyPreviews,
    layoutReady,
    prewarmParking,
    takePrewarmedHost,
    onVisiblePreviews,
    onPreviewReady,
    onLayoutReady,
    onPreviewHosts,
  }
}

function useWorkbenchReadiness(
  {
    layoutReady,
    visiblePreviews,
    readyPreviews,
  }: Pick<ReturnType<typeof usePreviewHosts>, 'layoutReady' | 'visiblePreviews' | 'readyPreviews'>,
  workbenchFailed: boolean,
  onReady: () => void,
) {
  const [fallbackReady, setFallbackReady] = useState(false)
  const [analyzerEnabled, setAnalyzerEnabled] = useState(false)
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
  return { analyzerEnabled, onFallbackReady }
}

function usePlanetaryPrefetch(
  activeFile: string,
  shaderFiles: ReturnType<typeof resolveShaderFiles>,
  programFor: ReturnType<typeof shaderModulePrograms>,
  visiblePreviews: readonly string[],
  resources: EarthWorkspaceResources,
) {
  const [analyzerReady, setAnalyzerReady] = useState(false)
  const onAnalyzerReady = useCallback(() => setAnalyzerReady(true), [])
  const analyzed = useRef(new Map<string, string>())
  useEffect(() => {
    if (!analyzerReady) return
    const controller = new AbortController()
    const { signal } = controller
    const modules = new Set([activeFile, ...visiblePreviews].map(fileId => shaderModuleId(fileId, shaderFiles)))
    ignoreRejection(
      import('./planetaryShaderAnalysis.ts').then(async ({ analyzePlanetaryShader }) => {
        for (const moduleId of modules) {
          if (signal.aborted) return
          const { source } = programFor(moduleId)
          if (analyzed.current.get(moduleId) === source) continue
          try {
            const calls = await analyzePlanetaryShader(source, signal)
            if (signal.aborted) return
            analyzed.current.set(moduleId, source)
            if (calls.length) resources.prefetchPoints(calls)
          } catch {
            // Ignore incomplete edits or analysis errors during background prefetch.
          }
        }
      }),
    )
    return () => controller.abort()
  }, [shaderFiles, activeFile, visiblePreviews, programFor, analyzerReady, resources])
  return onAnalyzerReady
}

function ShaderWorkbench({
  onError,
  ...editor
}: Omit<ComponentProps<typeof WgslEditor>, 'prelude' | 'label' | 'onStartError'> & {
  onError: () => void
}) {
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

export default function SharedSkyWorkspace({
  assets,
  resources,
  initialProject,
  onProjectChange,
  onReady,
}: WorkspaceProps) {
  const [workbenchFailed, setWorkbenchFailed] = useState(false)
  const {
    project,
    shaderFiles,
    editorFiles,
    publishProject,
    flushProject,
    readFileSource,
    changeShader,
    showFile,
    addFile,
    closeFile,
    renameFile,
  } = useShaderProjectFiles(initialProject, onProjectChange)
  const programFor = useMemo(() => shaderModulePrograms(shaderFiles), [shaderFiles])
  const { vim, toggleVim } = useEditorVim()
  const previews = useShaderPreviewState()
  const [initialPreview] = useState(() => {
    startStartupSpan('monaco', 'prepare')
    return initialPreviewFileId(project.files, project.activeFileId)
  })
  const activeFile = project.activeFileId
  const { prewarmParking, ...previewHosts } = usePreviewHosts(initialPreview, previews.removePreviewState)
  const { analyzerEnabled, onFallbackReady } = useWorkbenchReadiness(previewHosts, workbenchFailed, onReady)
  const { onVisiblePreviews, visiblePreviews } = previewHosts
  const onAnalyzerReady = usePlanetaryPrefetch(activeFile, shaderFiles, programFor, visiblePreviews, resources)
  const updateVisiblePreviews = useCallback(
    (ids: readonly string[]) => {
      onVisiblePreviews(ids)
      if (ids.length) publishProject()
    },
    [onVisiblePreviews, publishProject],
  )

  function runPreview(fileId: string) {
    flushProject()
    previews.previewShader(fileId)
  }

  function renderPreview(fileId: string) {
    return (
      <FilePreview
        key={fileId}
        assets={assets}
        file={fileId}
        onPreviewReady={workbenchFailed ? onFallbackReady : previewHosts.onPreviewReady}
        footer={!workbenchFailed}
        assembled={programFor(fileId)}
        visible={workbenchFailed || visiblePreviews.includes(fileId)}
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
        onPreviewHosts={previewHosts.onPreviewHosts}
        onVisiblePreviews={updateVisiblePreviews}
        takePrewarmedHost={previewHosts.takePrewarmedHost}
        analyzerEnabled={analyzerEnabled}
        onAnalyzerReady={onAnalyzerReady}
        onLayoutReady={previewHosts.onLayoutReady}
        onError={() => setWorkbenchFailed(true)}
        modelFiles={editorFiles}
        readFileSource={readFileSource}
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
        onSave={flushProject}
        onRun={runPreview}
        insertion={previews.insertion}
        onInserted={previews.clearInsertion}
      />
      {workbenchFailed
        ? renderPreview(activeFile)
        : [...previewHosts.hosts].map(([fileId, host]) =>
            previewHosts.startedPreviews.has(fileId) ? createPortal(renderPreview(fileId), host, fileId) : null,
          )}
    </main>
  )
}
