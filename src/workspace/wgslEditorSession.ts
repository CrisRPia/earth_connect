import * as monaco from 'monaco-editor'
import type { CodeEditorWidget } from '@codingame/monaco-vscode-api/vscode/vs/editor/browser/widget/codeEditor/codeEditorWidget'
import { OverlayWidgetPositionPreference } from '@codingame/monaco-vscode-api/vscode/vs/editor/browser/editorBrowser'
import { MenuId, MenuRegistry } from '@codingame/monaco-vscode-api/vscode/vs/platform/actions/common/actions'
import { CommandsRegistry } from '@codingame/monaco-vscode-api/vscode/vs/platform/commands/common/commands'
import { ContextKeyExpr } from '@codingame/monaco-vscode-api/vscode/vs/platform/contextkey/common/contextkey'
import {
  KeybindingWeight,
  KeybindingsRegistry,
} from '@codingame/monaco-vscode-api/vscode/vs/platform/keybinding/common/keybindingsRegistry'
import { registerShaderProjectActions } from './registerShaderProjectActions'
import { mountShaderWorkbench, type ShaderWorkbench } from './shaderWorkbench'
import { assembleShaderProject, selectShaderModule, type ShaderFile, type ShaderFileKind } from './shaderProject'
import { clearWgslMarkers, WgslEditorLanguage } from './wgslEditorLanguage'
import { wgslLanguageId as language } from './wgslTheme'

export type WgslDiagnostic = {
  message: string
  severity: 'error' | 'warning' | 'info'
  line: number
  column: number
  length?: number
  fileId?: string
}

export type WgslEditorProps = {
  onPreviewHost: (id: string, host: HTMLElement | undefined) => void
  onPreviewOpenChange: (ids: readonly string[]) => void
  onVisiblePreviews: (ids: readonly string[]) => void
  takePrewarmedHost?: (id: string) => HTMLElement | undefined
  onLayoutReady: () => void
  analyzerEnabled?: boolean
  onAnalyzerReady?: () => void
  onStartError?: () => void
  files: readonly ShaderFile[]
  activeFileId: string
  onActiveFileChange: (id: string) => void
  onCloseFile: (id: string) => boolean
  onNewFile: (kind: ShaderFileKind) => void
  onRenameFile: (id: string, name: string) => void
  onReopenFile: (id: string) => void
  onToggleVim: () => void
  onChange: (fileId: string, source: string) => void
  onRun: (fileId: string, source: string) => void
  vim: boolean
  insertion?: { id: number; fileId: string; text: string }
  onInserted?: (id: number) => void
  diagnostics?: readonly WgslDiagnostic[]
  prelude?: string
  label?: string
}

export type WgslEditorState = WgslEditorProps & Required<Pick<WgslEditorProps, 'prelude' | 'label' | 'analyzerEnabled'>>

type FileModel = {
  model: monaco.editor.ITextModel
  changes: monaco.IDisposable
  source: string
  pendingEchoes: string[]
}

function vimEditor(editor: monaco.editor.ICodeEditor) {
  const context = (editor as CodeEditorWidget).contextKeyService
  const createContextKey = context.createKey.bind(context)
  // Monaco Vim only needs one standalone-only helper from the editor.
  return new Proxy(editor, {
    get(target, property) {
      if (property === 'createContextKey') return createContextKey
      const value = Reflect.get(target, property)
      return typeof value === 'function' ? value.bind(target) : value
    },
  }) as Parameters<typeof import('monaco-vim').initVimMode>[0]
}

function startVim(editor: monaco.editor.ICodeEditor, host: HTMLDivElement, panel: HTMLDivElement) {
  let canceled = false
  let adapter: import('monaco-vim').VimAdapterInstance | undefined
  const status = document.createElement('div')
  status.className = 'wgsl-vim-status'
  status.setAttribute('aria-label', 'Vim command line')
  const statusWidget: monaco.editor.IOverlayWidget = {
    getId: () => 'earth-wgsl-vim',
    getDomNode: () => status,
    getPosition: () => ({ preference: OverlayWidgetPositionPreference.BOTTOM_RIGHT_CORNER }),
  }
  editor.addOverlayWidget(statusWidget)
  panel.dataset.vimMode = 'loading'
  void import('monaco-vim')
    .then(({ initVimMode }) => {
      if (canceled) return
      adapter = initVimMode(vimEditor(editor), status)
      panel.dataset.vimMode = 'active'
      editor.layoutOverlayWidget(statusWidget)
    })
    .catch(() => {
      if (canceled) return
      panel.dataset.vimMode = 'unavailable'
      status.textContent = 'Vim unavailable'
      editor.layoutOverlayWidget(statusWidget)
    })
  return () => {
    if (canceled) return
    canceled = true
    const focus = document.activeElement
    adapter?.dispose()
    if (focus instanceof HTMLElement && !host.contains(focus) && !status.contains(focus)) {
      focus.focus({ preventScroll: true })
    }
    editor.removeOverlayWidget(statusWidget)
    delete panel.dataset.vimMode
  }
}

function acceptModelSource(previous: FileModel, source: string) {
  if (previous.source === source) return
  // React can acknowledge an earlier keystroke after Monaco has already
  // applied the next one. Never reset the text or selection for that echo.
  previous.source = source
  const echo = previous.pendingEchoes.lastIndexOf(source)
  if (echo >= 0) {
    previous.pendingEchoes.splice(0, echo + 1)
    return
  }
  previous.pendingEchoes.length = 0
  if (previous.model.getValue() !== source) previous.model.setValue(source)
}

export class WgslEditorSession {
  private readonly controller = new AbortController()
  private readonly models = new Map<string, FileModel>()
  private readonly modelIds = new Map<monaco.editor.ITextModel, string>()
  private readonly previewHosts = new Map<string, HTMLElement>()
  private readonly editorBindings = new Map<monaco.editor.ICodeEditor, monaco.IDisposable>()
  private readonly resources: monaco.IDisposable[] = []
  private readonly languageService: WgslEditorLanguage
  private workbench: ShaderWorkbench | undefined
  private projectActions: Awaited<ReturnType<typeof registerShaderProjectActions>> | undefined
  private activeEditor: monaco.editor.ICodeEditor | undefined
  private focusingForInsertion: { id: number; fileId: string } | undefined
  private activeVimEditor: monaco.editor.ICodeEditor | undefined
  private activeVimModel: monaco.editor.ITextModel | null | undefined
  private stopVim: (() => void) | undefined
  private replacing = false
  private reconciling = false
  private needsReconcile = false
  private canReconcile = false
  private workbenchReady = false
  private analyzerStarted = false
  private syncedProject: { files: readonly ShaderFile[]; activeFileId: string } | undefined

  constructor(
    private readonly host: HTMLDivElement,
    private readonly panel: HTMLDivElement,
    private readonly getProps: () => WgslEditorState,
    private readonly insertedId: { current: number | undefined },
  ) {
    this.languageService = new WgslEditorLanguage(panel, getProps, this.modelIds, this.models, fileId =>
      this.assemble(fileId),
    )
  }

  start() {
    this.host.addEventListener('keydown', this.runFromPreview)
    void mountShaderWorkbench(this.host, this.workbenchCallbacks(), this.controller.signal)
      .then(bench => this.initializeWorkbench(bench))
      .catch(error => {
        if (this.controller.signal.aborted) return
        this.panel.dataset.languageService = 'unavailable'
        this.host.textContent = 'The shader editor could not start.'
        console.error('Could not start the shader editor', error)
        this.getProps().onStartError?.()
      })
  }

  private workbenchCallbacks(): Parameters<typeof mountShaderWorkbench>[1] {
    return {
      onSelect: id => {
        if (!this.controller.signal.aborted) this.getProps().onActiveFileChange(id)
      },
      onClose: id => !this.controller.signal.aborted && this.getProps().onCloseFile(id),
      onReopen: id => {
        if (!this.controller.signal.aborted) this.getProps().onReopenFile(id)
      },
      onEditor: editor => {
        if (this.controller.signal.aborted) return
        this.activeEditor = editor
        if (this.workbench) this.updateEditors()
      },
      onPreviewHost: (id, preview) => {
        if (this.controller.signal.aborted) return
        if (preview) this.previewHosts.set(id, preview)
        else this.previewHosts.delete(id)
        this.getProps().onPreviewHost(id, preview)
      },
      onPreviewOpenChange: ids => {
        if (!this.controller.signal.aborted) this.getProps().onPreviewOpenChange(ids)
      },
      onVisiblePreviews: ids => {
        if (!this.controller.signal.aborted) this.getProps().onVisiblePreviews(ids)
      },
      takePrewarmedHost: id => (this.controller.signal.aborted ? undefined : this.getProps().takePrewarmedHost?.(id)),
    }
  }

  private async initializeWorkbench(bench: ShaderWorkbench) {
    if (this.controller.signal.aborted) {
      bench.dispose()
      return
    }
    this.workbench = bench
    this.languageService.configure(this.resources)
    this.registerCommands()
    const actions = await registerShaderProjectActions({
      getFiles: () => this.getProps().files,
      getActiveFileId: () => this.getProps().activeFileId,
      onNewFile: kind => this.getProps().onNewFile(kind),
      onRenameFile: (id, name) => this.getProps().onRenameFile(id, name),
      onReopenFile: id => this.getProps().onReopenFile(id),
      onToggleVim: () => this.getProps().onToggleVim(),
      onShowPreview: id => bench.showPreview(id),
      onRevealSource: async id => {
        if (this.getProps().files.find(file => file.id === id)?.closed) this.getProps().onReopenFile(id)
        await bench.focusShader(id)
      },
    })
    if (this.controller.signal.aborted) {
      actions.dispose()
      return
    }
    this.projectActions = actions
    this.resources.push(actions)
    this.canReconcile = true
    await this.reconcile(true)
    if (!this.controller.signal.aborted) {
      bench.renderVisibleEditors()
      this.workbenchReady = true
      this.getProps().onLayoutReady()
      this.maybeStartAnalyzer()
    }
  }

  maybeStartAnalyzer() {
    if (
      this.analyzerStarted ||
      !this.workbenchReady ||
      !this.getProps().analyzerEnabled ||
      this.controller.signal.aborted
    )
      return
    this.analyzerStarted = true
    this.languageService.start()
  }

  private assemble(fileId: string) {
    return assembleShaderProject(
      selectShaderModule(this.getProps().files, fileId).map(file => ({
        ...file,
        source: this.models.get(file.id)?.model.getValue() ?? file.source,
      })),
    )
  }

  private runFile(fileId: string) {
    this.getProps().onRun(fileId, this.assemble(fileId).source)
  }

  private runInEditor(editor = this.activeEditor) {
    const model = editor?.getModel()
    const fileId = (model && this.modelIds.get(model)) || this.getProps().activeFileId
    this.runFile(fileId)
    if (!this.previewHosts.get(fileId)?.parentElement?.classList.contains('shader-preview-pane')) {
      void this.workbench?.showPreview(fileId).catch(error => {
        if (!this.controller.signal.aborted) console.error('Could not open the shader preview', error)
      })
    }
  }

  private runFromPreview = (event: KeyboardEvent) => {
    if (
      event.defaultPrevented ||
      !(event.ctrlKey || event.metaKey) ||
      event.key !== 'Enter' ||
      !(event.target instanceof Node)
    )
      return
    const target = event.target
    const fileId = [...this.previewHosts].find(
      ([, preview]) =>
        preview.contains(target) ||
        (preview.parentElement === target && preview.parentElement.classList.contains('shader-preview-pane')),
    )?.[0]
    if (!fileId) return
    event.preventDefault()
    event.stopPropagation()
    this.runFile(fileId)
  }

  private registerCommands() {
    const editorLanguage = ContextKeyExpr.equals('editorLangId', language)
    const runCommand = 'earthQuery.run'
    this.resources.push(
      CommandsRegistry.registerCommand(runCommand, () => this.runInEditor()),
      MenuRegistry.appendMenuItem(MenuId.EditorContext, {
        command: { id: runCommand, title: 'Run Earth query' },
        when: editorLanguage,
        group: 'earthQuery',
        order: 1,
      }),
    )
    this.resources.push(
      KeybindingsRegistry.registerKeybindingRule({
        id: runCommand,
        primary: monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter,
        weight: KeybindingWeight.EditorContrib,
        when: ContextKeyExpr.and(editorLanguage, ContextKeyExpr.has('editorTextFocus')),
      }),
    )
  }

  private applyInsertion(focusShader = true) {
    const { insertion, onInserted, files } = this.getProps()
    if (!insertion || this.insertedId.current === insertion.id) return
    const { fileId } = insertion
    const model = this.activeEditor?.getModel()
    if (!model || this.modelIds.get(model) !== fileId) {
      const file = files.find(file => file.id === fileId)
      if (!focusShader || !this.workbench || !file || this.focusingForInsertion?.id === insertion.id) return
      const request = { id: insertion.id, fileId }
      this.focusingForInsertion = request
      if (file.closed) this.getProps().onReopenFile(fileId)
      void this.workbench
        .focusShader(fileId)
        .then(() => {
          if (!this.controller.signal.aborted && this.focusingForInsertion === request) this.applyInsertion(false)
        })
        .catch(error => {
          if (!this.controller.signal.aborted) console.error('Could not focus the shader for point insertion', error)
        })
        .finally(() => {
          if (this.focusingForInsertion === request) this.focusingForInsertion = undefined
        })
      return
    }
    const selection = this.activeEditor?.getSelection()
    if (!this.activeEditor || !selection) return
    this.activeEditor.pushUndoStop()
    if (
      this.activeEditor.executeEdits('earth-insert-point', [
        { range: selection, text: insertion.text, forceMoveMarkers: true },
      ])
    ) {
      this.activeEditor.pushUndoStop()
      this.insertedId.current = insertion.id
      this.activeEditor.focus()
      onInserted?.(insertion.id)
    }
  }

  updateEditors() {
    this.projectActions?.update(
      this.getProps().vim,
      this.getProps().files.some(file => file.closed),
    )
    const editors = new Set(this.workbench?.editors() ?? [])
    if (this.activeEditor) editors.add(this.activeEditor)
    for (const [editor, binding] of this.editorBindings) {
      if (editors.has(editor)) continue
      binding.dispose()
      this.editorBindings.delete(editor)
    }
    for (const editor of editors) {
      editor.updateOptions({ ariaLabel: this.getProps().label })
      if (this.editorBindings.has(editor)) continue
      this.editorBindings.set(editor, this.bindEditor(editor))
    }
    this.updateVim()
    this.applyInsertion()
  }

  private bindEditor(editor: monaco.editor.ICodeEditor): monaco.IDisposable {
    const keydown = editor.onKeyDown(event => {
      // Handle the shortcut in the editor before Vim or workbench keybindings consume it.
      if (
        event.browserEvent.defaultPrevented ||
        !(event.ctrlKey || event.metaKey) ||
        event.keyCode !== monaco.KeyCode.Enter
      )
        return
      event.preventDefault()
      event.stopPropagation()
      this.runInEditor(editor)
    })
    const modelChanged = editor.onDidChangeModel(() => {
      if (editor === this.activeEditor) this.updateEditors()
    })
    return {
      dispose() {
        keydown.dispose()
        modelChanged.dispose()
      },
    }
  }

  private updateVim() {
    const editor = this.getProps().vim ? this.activeEditor : undefined
    const editorModel = editor?.getModel()
    if (editor === this.activeVimEditor && editorModel === this.activeVimModel) return
    this.stopVim?.()
    this.activeVimEditor = editor
    this.activeVimModel = editorModel
    this.stopVim = editor && editorModel ? startVim(editor, this.host, this.panel) : undefined
  }

  private reconcileModels() {
    this.replacing = true
    const wanted = new Set<string>()
    for (const file of this.getProps().files) {
      const model = this.workbench?.model(file.id)
      if (!model) continue
      wanted.add(file.id)
      const source = file.source.replace(/\r\n?/g, '\n')
      const previous = this.models.get(file.id)
      if (previous?.model === model) {
        acceptModelSource(previous, source)
        continue
      }
      previous?.changes.dispose()
      if (previous) this.modelIds.delete(previous.model)
      model.updateOptions({ tabSize: 2, insertSpaces: true })
      const pendingEchoes: string[] = []
      this.models.set(file.id, {
        model,
        source,
        pendingEchoes,
        changes: model.onDidChangeContent(() => {
          if (this.replacing) return
          const value = model.getValue()
          pendingEchoes.push(value)
          if (pendingEchoes.length > 64) pendingEchoes.shift()
          this.getProps().onChange(file.id, value)
          this.languageService.sync()
        }),
      })
      this.modelIds.set(model, file.id)
    }
    this.replacing = false

    for (const [id, item] of this.models) {
      if (wanted.has(id)) continue
      item.changes.dispose()
      this.models.delete(id)
      this.modelIds.delete(item.model)
    }
    this.updateMarkers()
    this.languageService.sync()
  }

  async reconcile(initial = false) {
    this.reconcileModels()
    const bench = this.workbench
    if (!bench || !this.canReconcile) return
    if (this.reconciling) {
      this.needsReconcile = true
      return
    }
    this.reconciling = true
    try {
      do {
        this.needsReconcile = false
        const { files, activeFileId } = this.getProps()
        if (this.matchesWorkbench(files, activeFileId)) {
          this.updateEditors()
          continue
        }
        await bench.sync(
          files,
          files.filter(file => !file.closed).map(file => file.id),
          activeFileId,
        )
        if (this.controller.signal.aborted) return
        this.syncedProject = { files, activeFileId }
        this.reconcileModels()
        this.updateEditors()
      } while (this.needsReconcile)
    } catch (error) {
      if (initial) throw error
      if (!this.controller.signal.aborted) console.error('Could not synchronize shader editors', error)
    } finally {
      this.reconciling = false
    }
  }

  private matchesWorkbench(files: readonly ShaderFile[], activeFileId: string) {
    const synced = this.syncedProject
    return (
      synced?.activeFileId === activeFileId &&
      files.length === synced.files.length &&
      files.every((file, index) => {
        const previous = synced.files[index]
        return file.id === previous?.id && file.name === previous.name && file.closed === previous.closed
      })
    )
  }

  updateMarkers() {
    this.languageService.updateMarkers()
  }

  dispose() {
    this.controller.abort()
    this.languageService.dispose()
    this.host.removeEventListener('keydown', this.runFromPreview)
    for (const resource of this.resources) resource.dispose()
    this.stopVim?.()
    for (const binding of this.editorBindings.values()) binding.dispose()
    for (const { model, changes } of this.models.values()) {
      changes.dispose()
      clearWgslMarkers(model)
    }
    this.workbench?.dispose()
  }
}
