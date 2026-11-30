import { combinedDisposable } from '@codingame/monaco-vscode-api/vscode/vs/base/common/lifecycle'
import {
  getService,
  GroupDirection,
  GroupOrientation,
  GroupsOrder,
  ICodeEditorService,
  IEditorGroupsService,
  IEditorService,
  type EditorGroupLayout,
  type IEditorGroup,
} from '@codingame/monaco-vscode-api'
import { isCodeEditor } from '@codingame/monaco-vscode-api/vscode/vs/editor/browser/editorBrowser'
import {
  EditorCloseContext,
  GroupModelChangeKind,
  SaveReason,
} from '@codingame/monaco-vscode-api/vscode/vs/workbench/common/editor'
import { ITextFileService } from '@codingame/monaco-vscode-api/vscode/vs/workbench/services/textfile/common/textfiles.service'
import { RegisteredMemoryFile } from '@codingame/monaco-vscode-files-service-override'
import { renderEditorPart } from '@codingame/monaco-vscode-views-service-override'
import { editor, Uri } from 'monaco-editor'
import { settleBestEffort } from '../bestEffort.ts'
import {
  EDITOR_LAYOUT_KEY as layoutKey,
  loadSavedEditorLayout,
  type LayoutTab,
  type SavedEditorLayout,
} from './shaderLayout'
import { movePreviewHost, ShaderPreviewInput, ShaderPreviewPane } from './shaderPreviewEditor'
import type { ShaderFile } from './shaderProject'
import { initializeWorkbench, shaderFileProvider } from './shaderWorkbenchSetup.ts'
import { wgslLanguageId } from './wgslTheme'
import './shaderWorkbench.css'

export type PreviewHostsChanged = (hosts: ReadonlyMap<string, HTMLElement>, closed: readonly string[]) => void

type WorkbenchCallbacks = {
  onSelect: (fileId: string) => void
  onClose: (fileId: string) => boolean
  onReopen: (fileId: string) => void
  onSave: () => void
  onEditor: (editor: editor.ICodeEditor | undefined) => void
  onPreviewHosts: PreviewHostsChanged
  onVisiblePreviews: (fileIds: readonly string[]) => void
  takePrewarmedHost?: (fileId: string) => HTMLElement | undefined
}

type FileEntry = {
  id: string
  name: string
  resource: Uri
  registration: { dispose: () => void }
  reference: Awaited<ReturnType<typeof editor.createModelReference>>
  model: editor.ITextModel
}

const filesById = new Map<string, FileEntry>()
const filesByResource = new Map<string, FileEntry>()
let currentMount: (() => void) | undefined
let syncQueue: Promise<void | undefined> = Promise.resolve()
let layoutRestored = false

type EditorLayout = Omit<SavedEditorLayout, 'layout'> & { layout: EditorGroupLayout }

function loadLayout(activeFileId: string): { snapshot: EditorLayout; addPreview: boolean } | undefined {
  const saved = loadSavedEditorLayout(activeFileId)
  if (!saved) return undefined
  return {
    snapshot: saved.snapshot as unknown as EditorLayout,
    addPreview: saved.addPreview,
  }
}

export function getFileId(resource: Uri | undefined) {
  return resource && filesByResource.get(resource.toString())?.id
}

async function addFile(file: ShaderFile) {
  const resource = Uri.file(`/shader-project/${encodeURIComponent(file.id)}/${file.name}`)
  const registration = shaderFileProvider.registerFile(new RegisteredMemoryFile(resource, file.source))
  try {
    const reference = await editor.createModelReference(resource)
    if (!reference.object.isResolved()) {
      reference.dispose()
      throw new Error(`Could not resolve ${file.name}`)
    }
    const model = reference.object.textEditorModel
    editor.setModelLanguage(model, wgslLanguageId)
    const entry = { id: file.id, name: file.name, resource, registration, reference, model }
    filesById.set(file.id, entry)
    filesByResource.set(resource.toString(), entry)
    return entry
  } catch (error) {
    registration.dispose()
    throw error
  }
}

export async function mountShaderWorkbench(host: HTMLElement, callbacks: WorkbenchCallbacks, signal?: AbortSignal) {
  await initializeWorkbench()
  signal?.throwIfAborted()
  const [groups, editorService, codeEditorService, textFiles] = await Promise.all([
    getService(IEditorGroupsService),
    getService(IEditorService),
    getService(ICodeEditorService),
    getService(ITextFileService),
  ])
  await groups.whenRestored
  signal?.throwIfAborted()
  currentMount?.()
  return new ShaderWorkbenchSession(host, callbacks, groups, editorService, codeEditorService).mount(textFiles)
}

function findPreview(group: IEditorGroup, fileId: string) {
  return group.editors.find(input => input instanceof ShaderPreviewInput && input.fileId === fileId)
}

type OpenPreview = { group: IEditorGroup; input: ShaderPreviewInput }

class ShaderWorkbenchSession {
  private readonly parking: HTMLElement
  private readonly subscriptions: { dispose: () => void }[]
  private readonly groupSubscriptions = new Map<number, { dispose: () => void }>()
  private disposed = false
  private syncing = false
  private updateScheduled = false
  private selectedId: string | undefined
  private visiblePreviews: string[] = []
  private readonly previewHosts = new Map<string, HTMLElement>()
  private readonly previewGroupIds = new Map<string, number>()
  private readonly sourceGroupIds = new Map<string, number>()

  constructor(
    private readonly host: HTMLElement,
    private readonly callbacks: WorkbenchCallbacks,
    private readonly groups: IEditorGroupsService,
    private readonly editorService: IEditorService,
    private readonly codeEditorService: ICodeEditorService,
  ) {
    host.classList.add('shader-workbench')
    const attachment = renderEditorPart(host)
    this.parking = host.ownerDocument.createElement('div')
    this.parking.hidden = true
    host.append(this.parking)
    this.subscriptions = [attachment]
  }

  private collectOpenPreviews() {
    const open = new Map<string, OpenPreview>()
    for (const group of this.groups.mainPart.getGroups(GroupsOrder.GRID_APPEARANCE)) {
      for (const input of group.editors) {
        if (!(input instanceof ShaderPreviewInput)) continue
        const existing = open.get(input.fileId)
        // Native whole-group copies can clone a singleton tab.
        if (existing && group.id !== this.previewGroupIds.get(input.fileId)) {
          void group.closeEditor(input, { preserveFocus: true })
          continue
        }
        if (existing) void existing.group.closeEditor(existing.input, { preserveFocus: true })
        open.set(input.fileId, { group, input })
      }
    }
    return open
  }

  private updatePreviews() {
    const open = this.collectOpenPreviews()
    const previousSize = this.previewHosts.size
    const closed: string[] = []
    for (const [fileId, host] of this.previewHosts) {
      const entry = open.get(fileId)
      if (!entry) {
        host.remove()
        this.previewHosts.delete(fileId)
        closed.push(fileId)
      } else {
        const pane = entry.group.activeEditorPane
        if (!(pane instanceof ShaderPreviewPane) || pane.input !== entry.input) movePreviewHost(host, this.parking)
      }
    }

    const visible: string[] = []
    for (const [fileId, { group, input }] of open) {
      this.previewGroupIds.set(fileId, group.id)
      let host = this.previewHosts.get(fileId)
      if (!host) {
        host = this.callbacks.takePrewarmedHost?.(fileId) ?? this.host.ownerDocument.createElement('div')
        host.className = 'sky-preview-host'
        movePreviewHost(host, this.parking)
        this.previewHosts.set(fileId, host)
      }
      const pane = group.activeEditorPane
      if (pane instanceof ShaderPreviewPane && pane.input === input) {
        pane.showHost(host)
        visible.push(fileId)
      }
    }
    if (closed.length || this.previewHosts.size !== previousSize) {
      this.callbacks.onPreviewHosts(new Map(this.previewHosts), closed)
    }
    if (
      visible.length !== this.visiblePreviews.length ||
      visible.some((id, index) => id !== this.visiblePreviews[index])
    ) {
      this.visiblePreviews = visible
      this.callbacks.onVisiblePreviews(visible)
    }
  }

  private editors() {
    return this.codeEditorService
      .listCodeEditors()
      .filter(codeEditor => this.host.contains(codeEditor.getContainerDomNode()))
  }

  private activeEditor() {
    const control = this.editorService.activeTextEditorControl
    return isCodeEditor(control) && this.host.contains(control.getContainerDomNode()) ? control : undefined
  }

  private saveLayout = () => {
    if (this.disposed || this.syncing || !layoutRestored) return
    const part = this.groups.mainPart
    const ordered = part.getGroups(GroupsOrder.GRID_APPEARANCE)
    function layoutTab(input: IEditorGroup['activeEditor']): LayoutTab | undefined {
      return input instanceof ShaderPreviewInput ? { previewFileId: input.fileId } : getFileId(input?.resource)
    }
    const snapshot: EditorLayout = {
      layout: part.getLayout(),
      groups: ordered.map(group => ({
        tabs: group.editors.flatMap(input => {
          const tab = layoutTab(input)
          return tab === undefined ? [] : [tab]
        }),
        active: layoutTab(group.activeEditor),
      })),
      activeGroup: ordered.indexOf(part.activeGroup),
    }
    try {
      localStorage.setItem(layoutKey, JSON.stringify(snapshot))
    } catch {
      /* Storage may be unavailable. */
    }
  }

  private scheduleUpdate = () => {
    if (this.updateScheduled) return
    this.updateScheduled = true
    queueMicrotask(() => {
      this.updateScheduled = false
      if (this.disposed || this.syncing) return
      this.updatePreviews()
      const fileId = getFileId(this.groups.activeGroup.activeEditor?.resource)
      if (fileId && fileId !== this.selectedId) {
        this.selectedId = fileId
        this.callbacks.onSelect(fileId)
      }
      this.callbacks.onEditor(this.activeEditor())
      this.saveLayout()
    })
  }

  private trackGroup(group: IEditorGroup) {
    this.groupSubscriptions.set(
      group.id,
      combinedDisposable(
        group.onDidModelChange(event => {
          if (event.kind !== GroupModelChangeKind.EDITOR_DIRTY) this.scheduleUpdate()
        }),
        group.onDidActiveEditorChange(this.scheduleUpdate),
      ),
    )
  }

  private open(fileId: string, group: IEditorGroup, inactive = false) {
    const entry = filesById.get(fileId)
    if (!entry) return
    return this.editorService.openEditor(
      {
        resource: entry.resource,
        options: { pinned: true, inactive, preserveFocus: true, index: inactive ? group.count : undefined },
      },
      group,
    )
  }

  private openPreview(fileId: string, group: IEditorGroup, inactive = false) {
    const entry = filesById.get(fileId)
    if (!entry) return
    return group.openEditor(findPreview(group, fileId) ?? new ShaderPreviewInput(fileId, entry.name), {
      pinned: true,
      inactive,
      preserveFocus: true,
      index: inactive ? group.count : undefined,
    })
  }

  private addPreviewGroup(source: IEditorGroup) {
    return this.groups.mainPart.addGroup(
      source,
      this.host.clientWidth >= 760 ? GroupDirection.RIGHT : GroupDirection.UP,
    )
  }

  private async activateShader(fileId: string, fallback: IEditorGroup) {
    const entry = filesById.get(fileId)
    if (!entry) return
    const active = this.groups.activeGroup
    const previous = this.sourceGroupIds.get(fileId)
    const group =
      (active.findEditors(entry.resource).length > 0 ? active : undefined) ??
      this.groups.mainPart
        .getGroups(GroupsOrder.GRID_APPEARANCE)
        .find(candidate => candidate.findEditors(entry.resource).length > 0) ??
      (previous === undefined ? undefined : this.groups.mainPart.getGroup(previous)) ??
      fallback
    await this.open(fileId, group)
    this.groups.activateGroup(group)
  }

  private subscribe() {
    this.subscriptions.push(
      this.groups.onDidChangeActiveGroup(this.scheduleUpdate),
      this.editorService.onDidActiveEditorChange(this.scheduleUpdate),
      this.editorService.onDidVisibleEditorsChange(this.scheduleUpdate),
      this.codeEditorService.onCodeEditorAdd(this.scheduleUpdate),
      this.groups.onDidAddGroup(group => {
        this.trackGroup(group)
        this.scheduleUpdate()
      }),
      this.groups.onDidMoveGroup(this.scheduleUpdate),
      this.groups.onDidRemoveGroup(group => {
        this.groupSubscriptions.get(group.id)?.dispose()
        this.groupSubscriptions.delete(group.id)
        this.scheduleUpdate()
      }),
      this.editorService.onDidCloseEditor(event => {
        if (this.disposed || this.syncing || event.context === EditorCloseContext.MOVE) return
        if (event.editor instanceof ShaderPreviewInput) {
          const { fileId } = event.editor
          queueMicrotask(() => {
            if (
              !this.disposed &&
              this.groups.mainPart.getGroups(GroupsOrder.GRID_APPEARANCE).every(group => group.isEmpty)
            ) {
              this.callbacks.onReopen(fileId)
            }
          })
          return
        }
        const id = getFileId(event.editor.resource)
        const entry = id && filesById.get(id)
        if (!entry || this.groups.groups.some(group => group.findEditors(entry.resource).length > 0)) return
        this.sourceGroupIds.set(entry.id, event.groupId)
        if (!this.callbacks.onClose(entry.id)) {
          queueMicrotask(() => {
            if (!this.disposed) void this.open(entry.id, this.groups.getGroup(event.groupId) ?? this.groups.activeGroup)
          })
        }
        this.scheduleUpdate()
      }),
    )
    this.groups.groups.forEach(group => this.trackGroup(group))
    window.addEventListener('pagehide', this.saveLayout)
  }

  private async sync(files: readonly ShaderFile[], openFileIds: readonly string[], activeFileId: string) {
    const pending = syncQueue.then(() => this.applyProject(files, openFileIds, activeFileId))
    syncQueue = settleBestEffort(pending)
    return pending
  }

  private async applyProject(files: readonly ShaderFile[], openFileIds: readonly string[], activeFileId: string) {
    if (this.disposed) return
    this.syncing = true
    const selectionChanged = this.selectedId !== activeFileId
    this.selectedId = activeFileId
    try {
      const present = new Map(files.map(file => [file.id, file]))
      const openIds = new Set(openFileIds)
      await this.syncPreviewTabs(present)
      if (this.disposed) return
      await this.syncFiles(files, present, openIds)
      if (this.disposed) return

      const firstLayout = !layoutRestored
      const saved = firstLayout ? loadLayout(activeFileId) : undefined
      if (saved) await this.restoreLayout(saved.snapshot, openIds)
      if (this.disposed) return
      await this.syncSourceTabs(openFileIds, openIds, activeFileId, firstLayout, selectionChanged)
      if (this.disposed) return
      if ((firstLayout && (saved?.addPreview ?? true)) || this.orderedGroups().every(group => group.isEmpty)) {
        await this.openDefaultPreview(activeFileId, firstLayout && !saved)
      }
      layoutRestored = true
    } finally {
      this.syncing = false
      if (!this.disposed) {
        this.updatePreviews()
        this.callbacks.onEditor(this.activeEditor())
        this.saveLayout()
      }
    }
  }

  private orderedGroups() {
    return this.groups.mainPart.getGroups(GroupsOrder.GRID_APPEARANCE)
  }

  private async syncPreviewTabs(present: ReadonlyMap<string, ShaderFile>) {
    for (const group of this.orderedGroups()) {
      for (const input of group.editors) {
        if (!(input instanceof ShaderPreviewInput)) continue
        const file = present.get(input.fileId)
        if (file) input.setFileName(file.name)
        else {
          await group.closeEditor(input, { preserveFocus: true })
          this.previewGroupIds.delete(input.fileId)
        }
      }
    }
  }

  private async syncFiles(
    files: readonly ShaderFile[],
    present: ReadonlyMap<string, ShaderFile>,
    openIds: ReadonlySet<string>,
  ) {
    for (const entry of [...filesById.values()]) {
      const file = present.get(entry.id)
      const obsolete = !file || file.name !== entry.name
      if (file && openIds.has(entry.id)) {
        if (!obsolete) continue
        const replacement = await addFile(file)
        await this.replaceFileEditors(entry, replacement)
      } else {
        const toClose = this.groups.groups.flatMap(group =>
          group.findEditors(entry.resource).map(input => ({ groupId: group.id, editor: input })),
        )
        if (toClose.length > 0) await this.editorService.closeEditors(toClose)
      }
      if (!obsolete) continue
      entry.reference.dispose()
      entry.registration.dispose()
      if (filesById.get(entry.id) === entry) filesById.delete(entry.id)
      filesByResource.delete(entry.resource.toString())
    }
    for (const file of files) {
      if (!filesById.has(file.id)) await addFile(file)
    }
  }

  private async replaceFileEditors(entry: FileEntry, replacement: FileEntry) {
    for (const group of this.groups.groups) {
      const inputs = group.findEditors(entry.resource)
      if (inputs.length === 0) continue
      await this.editorService.replaceEditors(
        inputs.map(input => ({
          editor: input,
          replacement: { resource: replacement.resource },
          forceReplaceDirty: true,
        })),
        group,
      )
    }
  }

  private async restoreLayout(snapshot: EditorLayout, openIds: ReadonlySet<string>) {
    this.groups.mainPart.applyLayout(snapshot.layout)
    const ordered = this.orderedGroups()
    const restoredPreviews = new Set<string>()
    for (const [index, group] of ordered.entries()) {
      const previous = snapshot.groups[index]
      if (previous) await this.restoreGroup(group, previous, openIds, restoredPreviews)
    }
    const group = ordered[snapshot.activeGroup]
    if (group) this.groups.activateGroup(group)
  }

  private async restoreGroup(
    group: IEditorGroup,
    previous: EditorLayout['groups'][number],
    openIds: ReadonlySet<string>,
    restoredPreviews: Set<string>,
  ) {
    for (const tab of previous.tabs) {
      if (typeof tab === 'string') {
        if (openIds.has(tab)) await this.open(tab, group, true)
      } else if (!restoredPreviews.has(tab.previewFileId)) {
        restoredPreviews.add(tab.previewFileId)
        await this.openPreview(tab.previewFileId, group, true)
      }
    }
    const active = previous.active
    if (typeof active === 'string') {
      if (openIds.has(active)) await this.open(active, group)
    } else if (active && findPreview(group, active.previewFileId)) {
      await this.openPreview(active.previewFileId, group)
    }
  }

  private async syncSourceTabs(
    openFileIds: readonly string[],
    openIds: ReadonlySet<string>,
    activeFileId: string,
    firstLayout: boolean,
    selectionChanged: boolean,
  ) {
    const activeGroup = this.groups.activeGroup
    const previewActive = activeGroup.activeEditor instanceof ShaderPreviewInput
    const target = previewActive
      ? (this.orderedGroups().find(group => group.editors.some(input => getFileId(input.resource))) ?? activeGroup)
      : activeGroup
    let openedActiveFile = false
    for (const id of openFileIds) {
      const entry = filesById.get(id)
      if (!entry || this.groups.groups.some(group => group.findEditors(entry.resource).length > 0)) continue
      const affinity = this.sourceGroupIds.get(id)
      const destination = (affinity === undefined ? undefined : this.groups.mainPart.getGroup(affinity)) ?? target
      await this.open(id, destination, true)
      if (id === activeFileId) openedActiveFile = true
    }
    const keepPreviewActive = previewActive && (firstLayout || (!selectionChanged && !openedActiveFile))
    if (
      openIds.has(activeFileId) &&
      !keepPreviewActive &&
      getFileId(activeGroup.activeEditor?.resource) !== activeFileId
    ) {
      await this.activateShader(activeFileId, target)
    }
  }

  private async openDefaultPreview(activeFileId: string, freshLayout: boolean) {
    const priorGroup = this.groups.activeGroup
    const previewGroup = priorGroup.isEmpty ? priorGroup : this.addPreviewGroup(priorGroup)
    const width = this.host.clientWidth
    if (freshLayout && width >= 760 && previewGroup !== priorGroup) {
      const shaderShare = Math.min(0.4, 680 / width)
      this.groups.mainPart.applyLayout({
        orientation: GroupOrientation.HORIZONTAL,
        groups: [{ size: shaderShare }, { size: 1 - shaderShare }],
      })
    }
    await this.openPreview(activeFileId, previewGroup)
    this.groups.activateGroup(priorGroup)
  }

  private dispose = () => {
    if (this.disposed) return
    this.saveLayout()
    this.disposed = true
    const closed = [...this.previewHosts.keys()]
    for (const host of this.previewHosts.values()) host.remove()
    this.previewHosts.clear()
    if (closed.length) this.callbacks.onPreviewHosts(new Map(), closed)
    this.callbacks.onVisiblePreviews([])
    this.parking.remove()
    window.removeEventListener('pagehide', this.saveLayout)
    this.subscriptions.forEach(subscription => subscription.dispose())
    this.groupSubscriptions.forEach(subscription => subscription.dispose())
    if (currentMount === this.dispose) currentMount = undefined
  }

  mount(textFiles: ITextFileService) {
    this.subscribe()
    this.subscriptions.push(
      textFiles.files.onDidSave(event => {
        if (event.reason === SaveReason.EXPLICIT && getFileId(event.model.resource)) this.callbacks.onSave()
      }),
    )
    currentMount = this.dispose
    return {
      sync: (files: readonly ShaderFile[], openFileIds: readonly string[], activeFileId: string) =>
        this.sync(files, openFileIds, activeFileId),
      editors: () => this.editors(),
      dispose: this.dispose,
      renderVisibleEditors: () => this.renderVisibleEditors(),
      model: (fileId: string) => filesById.get(fileId)?.model,
      focus: () => this.activeEditor()?.focus(),
      focusShader: (fileId: string) => this.focusShader(fileId),
      showPreview: (fileId: string) => this.showPreview(fileId),
      isPreviewVisible: (fileId: string) => this.visiblePreviews.includes(fileId),
      previewFileAt: (target: Node) => {
        for (const [fileId, host] of this.previewHosts) {
          if (
            host.contains(target) ||
            (host.parentElement === target && host.parentElement.classList.contains('shader-preview-pane'))
          ) {
            return fileId
          }
        }
      },
    }
  }

  private renderVisibleEditors() {
    for (const editor of this.editors()) {
      const container = editor.getContainerDomNode()
      if (container.clientWidth && container.clientHeight) editor.render(true)
    }
  }

  private async focusShader(fileId: string) {
    await syncQueue
    if (this.disposed) return
    await this.activateShader(fileId, this.groups.activeGroup)
    this.activeEditor()?.focus()
  }

  private async showPreview(fileId: string) {
    await syncQueue
    const entry = filesById.get(fileId)
    if (this.disposed || !entry) return
    const main = this.groups.mainPart
    const ordered = main.getGroups(GroupsOrder.GRID_APPEARANCE)
    const source =
      (main.activeGroup.findEditors(entry.resource).length > 0 ? main.activeGroup : undefined) ??
      ordered.find(group => group.findEditors(entry.resource).length > 0) ??
      main.activeGroup
    const direction = this.host.clientWidth >= 760 ? GroupDirection.RIGHT : GroupDirection.UP
    const adjacent = main.findGroup({ direction }, source)
    const previous = this.previewGroupIds.get(fileId)
    const group =
      ordered.find(candidate => findPreview(candidate, fileId)) ??
      (previous === undefined ? undefined : main.getGroup(previous)) ??
      (source.isEmpty ? source : (adjacent ?? this.addPreviewGroup(source)))
    await this.openPreview(fileId, group)
    group.focus()
  }
}

export type ShaderWorkbench = Awaited<ReturnType<typeof mountShaderWorkbench>>
