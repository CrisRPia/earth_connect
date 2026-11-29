import { getService, IExtensionService, initialize } from '@codingame/monaco-vscode-api'
import {
  isIMenuItem,
  MenuId,
  MenuRegistry,
} from '@codingame/monaco-vscode-api/vscode/vs/platform/actions/common/actions'
import { ContextKeyExpr } from '@codingame/monaco-vscode-api/vscode/vs/platform/contextkey/common/contextkey'
import { ConfigureEditorAction } from '@codingame/monaco-vscode-api/vscode/vs/workbench/browser/actions/layoutActions'
import {
  COPY_EDITOR_INTO_NEW_WINDOW_COMMAND_ID,
  MOVE_EDITOR_INTO_NEW_WINDOW_COMMAND_ID,
  REOPEN_WITH_COMMAND_ID,
} from '@codingame/monaco-vscode-api/vscode/vs/workbench/browser/parts/editor/editorCommands'
import getConfigurationServiceOverride from '@codingame/monaco-vscode-configuration-service-override'
import getFilesServiceOverride, {
  RegisteredFileSystemProvider,
  registerFileSystemOverlay,
} from '@codingame/monaco-vscode-files-service-override'
import getLanguagesServiceOverride from '@codingame/monaco-vscode-languages-service-override'
import getModelServiceOverride from '@codingame/monaco-vscode-model-service-override'
import getTextMateServiceOverride from '@codingame/monaco-vscode-textmate-service-override'
import TextMateWorker from '@codingame/monaco-vscode-textmate-service-override/worker?worker'
import getThemeServiceOverride from '@codingame/monaco-vscode-theme-service-override'
import getViewsServiceOverride from '@codingame/monaco-vscode-views-service-override'
import EditorWorker from 'monaco-editor/esm/vs/editor/editor.worker.js?worker'
import { registerShaderPreviewPane } from './shaderPreviewEditor'
import { registerWgslTheme, wgslThemeName } from './wgslTheme'

export const shaderFileProvider = new RegisteredFileSystemProvider(false)
let initialization: Promise<void> | undefined

function configureEditorMenus() {
  // The embedded workbench has one text editor type and no Settings or auxiliary window UI.
  const unsupported = new Set([
    ConfigureEditorAction.ID,
    REOPEN_WITH_COMMAND_ID,
    MOVE_EDITOR_INTO_NEW_WINDOW_COMMAND_ID,
    COPY_EDITOR_INTO_NEW_WINDOW_COMMAND_ID,
  ])
  for (const menu of [MenuId.EditorTitle, MenuId.EditorTitleContext]) {
    for (const item of MenuRegistry.getMenuItems(menu)) {
      if (isIMenuItem(item) && unsupported.has(item.command.id)) item.when = ContextKeyExpr.false()
    }
  }
}

export function initializeWorkbench() {
  if (initialization) return initialization
  registerFileSystemOverlay(1, shaderFileProvider)
  configureEditorMenus()
  registerShaderPreviewPane()
  const themeReady = registerWgslTheme()
  window.MonacoEnvironment = {
    getWorker: (_moduleId, label) => (label === 'TextMateWorker' ? new TextMateWorker() : new EditorWorker()),
  }
  initialization = initialize(
    {
      ...getFilesServiceOverride(),
      ...getModelServiceOverride(),
      ...getConfigurationServiceOverride(),
      ...getLanguagesServiceOverride(),
      ...getThemeServiceOverride(),
      ...getTextMateServiceOverride(),
      ...getViewsServiceOverride(undefined, undefined, false),
    },
    document.body,
    {
      configurationDefaults: {
        'workbench.colorTheme': wgslThemeName,
        'workbench.startupEditor': 'none',
        'workbench.editor.enablePreview': false,
        'workbench.editor.closeEmptyGroups': true,
        'workbench.editor.restoreViewState': true,
        'workbench.editor.tabSizing': 'shrink',
        'workbench.editor.alwaysShowEditorActions': true,
        'workbench.editor.dragToOpenWindow': false,
        'workbench.editor.showIcons': false,
        'workbench.tips.enabled': false,
        'breadcrumbs.enabled': false,
        'files.autoSave': 'onFocusChange',
        'editor.minimap.enabled': false,
        'editor.fontSize': 13,
        'editor.wordWrap': 'on',
        'editor.scrollBeyondLastLine': false,
        'editor.lineNumbersMinChars': 3,
        'editor.renderValidationDecorations': 'on',
        'editor.tabSize': 2,
        'editor.insertSpaces': true,
      },
    },
  ).then(async () => {
    await themeReady
    const extensionService = await getService(IExtensionService)
    await extensionService.whenInstalledExtensionsRegistered()
  })
  return initialization
}
