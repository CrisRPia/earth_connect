import { useEffect, useLayoutEffect, useRef } from 'react'
import { WgslEditorSession, type WgslEditorProps } from './wgslEditorSession'
import './WgslEditor.css'

export type { WgslDiagnostic } from './wgslEditorSession'

export default function WgslEditor(props: WgslEditorProps) {
  const {
    modelFiles,
    activeFileId,
    diagnostics,
    insertion,
    prelude = '',
    label = 'WGSL score function',
    vim,
    analyzerEnabled = true,
  } = props
  const current = { ...props, prelude, label, analyzerEnabled }
  const panel = useRef<HTMLDivElement>(null)
  const container = useRef<HTMLDivElement>(null)
  const insertedId = useRef<number | undefined>(undefined)
  const instance = useRef<WgslEditorSession>(null)
  const latest = useRef(current)
  useLayoutEffect(() => {
    latest.current = current
  })

  useEffect(() => {
    const host = container.current
    const editorPanel = panel.current
    if (!host || !editorPanel) return
    const session = new WgslEditorSession(host, editorPanel, () => latest.current, insertedId)
    instance.current = session
    session.start()
    return () => {
      session.dispose()
      instance.current = null
    }
  }, [])

  useLayoutEffect(() => {
    void instance.current?.reconcile()
  }, [modelFiles, activeFileId, prelude])
  useEffect(() => {
    instance.current?.updateMarkers()
  }, [diagnostics])
  useEffect(() => {
    instance.current?.updateEditors()
  }, [vim, label, insertion])
  useEffect(() => {
    if (analyzerEnabled) instance.current?.maybeStartAnalyzer()
  }, [analyzerEnabled])

  return (
    <div ref={panel} className="wgsl-editor">
      <div ref={container} className="wgsl-monaco" />
    </div>
  )
}
