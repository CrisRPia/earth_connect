import type {
  CompletionItem,
  CompletionList,
  Diagnostic,
  Hover,
  Position,
  SignatureHelp,
} from 'vscode-languageserver-types'
import type { WgslAnalyzerServer } from 'wgsl-analyzer-web'

type PublishDiagnosticsParams = { uri: string; version?: number; diagnostics: Diagnostic[] }

type Reply = {
  id?: number
  method?: string
  params?: PublishDiagnosticsParams
  result?: unknown
  error?: { message: string; code: number }
}

class WgslRequestError extends Error {
  readonly code: number

  constructor(message: string, code: number) {
    super(message)
    this.code = code
  }
}

const file = 'shaders/score.wgsl'
const interactiveChanges = new Set<() => void>()

export function flushWgslLanguageChanges() {
  for (const flush of interactiveChanges) flush()
}

function createDocumentChanges(send: (text: string) => void, initial: string) {
  let sent = initial
  let next = initial
  let timer: ReturnType<typeof setTimeout> | undefined

  function dispose() {
    clearTimeout(timer)
    timer = undefined
  }

  function flush() {
    dispose()
    if (next === sent) return
    sent = next
    send(sent)
  }

  return {
    change(text: string) {
      if (text === next) return
      next = text
      dispose()
      if (next !== sent) timer = setTimeout(flush, 120)
    },
    hasPending: () => next !== sent,
    flush,
    dispose,
  }
}

function connect(
  server: WgslAnalyzerServer,
  receiveDiagnostics: (params: PublishDiagnosticsParams | undefined) => boolean,
  refreshDiagnostics: () => void,
) {
  let id = 0
  let disposed = false
  const pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>()
  const subscription = server.onMessage(message => {
    const reply = message as Reply
    if (reply.method === 'textDocument/publishDiagnostics' && receiveDiagnostics(reply.params)) return
    if (reply.method && reply.id != null) {
      // A server request needs a reply even when the client has no handler.
      const result = reply.method === 'workspace/configuration' ? [] : null
      server.sendMessage({ jsonrpc: '2.0', id: reply.id, result })
      if (reply.method === 'workspace/diagnostic/refresh') refreshDiagnostics()
    } else if (reply.id != null) {
      const request = pending.get(reply.id)
      pending.delete(reply.id)
      if (reply.error) request?.reject(new WgslRequestError(reply.error.message, reply.error.code))
      else request?.resolve(reply.result)
    }
  })

  function notify(method: string, params: object) {
    server.sendMessage({ jsonrpc: '2.0', method, params })
  }

  function request<T>(method: string, params: object): Promise<T> {
    return new Promise((resolve, reject) => {
      if (disposed) {
        reject(new Error('WGSL analysis has stopped.'))
        return
      }
      const requestId = ++id
      pending.set(requestId, { resolve: value => resolve(value as T), reject })
      server.sendMessage({ jsonrpc: '2.0', id: requestId, method, params })
    })
  }

  return {
    notify,
    request,
    dispose() {
      if (disposed) return
      disposed = true
      subscription.dispose()
      server.dispose()
      for (const request of pending.values()) request.reject(new Error('WGSL analysis has stopped.'))
      pending.clear()
    },
  }
}

async function requestSyntaxTree(
  request: ReturnType<typeof connect>['request'],
  targetUri: string,
  signal?: AbortSignal,
) {
  for (let attempt = 0; attempt < 8; attempt++) {
    signal?.throwIfAborted()
    try {
      const tree = await request<string>('wgsl-analyzer/viewSyntaxTree', { textDocument: { uri: targetUri } })
      if (tree) return tree
    } catch (error) {
      // Initial indexing and edits can invalidate an analyzer snapshot.
      if (!(error instanceof WgslRequestError) || error.code !== -32801) throw error
    }
    await new Promise(resolve => setTimeout(resolve, 25 * (attempt + 1)))
  }
  throw new Error('The WGSL analyzer could not produce a syntax tree.')
}

function createAnalysisDocument(
  analysisUri: string,
  { notify, request }: ReturnType<typeof connect>,
  isDisposed: () => boolean,
) {
  let analysisOpened = false
  let analysisVersion = 0
  let analysisText: string | undefined
  let analysisQueue = Promise.resolve()
  const trees = new Map<string, string>()
  return function syntaxTreeFor(text: string, signal?: AbortSignal) {
    const task = analysisQueue.then(async () => {
      signal?.throwIfAborted()
      if (isDisposed()) throw new Error('WGSL analysis has stopped.')
      const cached = trees.get(text)
      if (cached !== undefined) {
        trees.delete(text)
        trees.set(text, cached)
        return cached
      }
      if (!analysisOpened) {
        analysisOpened = true
        analysisVersion = 1
        analysisText = text
        notify('textDocument/didOpen', {
          textDocument: { uri: analysisUri, languageId: 'wesl', version: analysisVersion, text },
        })
      } else if (analysisText !== text) {
        analysisText = text
        notify('textDocument/didChange', {
          textDocument: { uri: analysisUri, version: ++analysisVersion },
          contentChanges: [{ text }],
        })
      }
      const tree = await requestSyntaxTree(request, analysisUri, signal)
      signal?.throwIfAborted()
      trees.set(text, tree)
      const oldest = trees.keys().next().value
      if (trees.size > 16 && oldest !== undefined) trees.delete(oldest)
      return tree
    })
    analysisQueue = task.then(
      () => undefined,
      () => undefined,
    )
    return task
  }
}

function createDocumentRequests({ request }: ReturnType<typeof connect>, uri: string, flush: () => void) {
  function requestAt<T>(method: string, position: Position) {
    flush()
    return request<T>(method, { textDocument: { uri }, position })
  }

  return {
    complete: (position: Position) =>
      requestAt<CompletionList | CompletionItem[] | null>('textDocument/completion', position),
    hover: (position: Position) => requestAt<Hover | null>('textDocument/hover', position),
    signatureHelp: (position: Position) => requestAt<SignatureHelp | null>('textDocument/signatureHelp', position),
    syntaxTree(signal?: AbortSignal) {
      flush()
      return requestSyntaxTree(request, uri, signal)
    },
  }
}

export async function startWgslLanguageServer(
  source: () => string,
  publishDiagnostics: ((value: PublishDiagnosticsParams) => void) | null,
  onFailure: () => void,
  signal: AbortSignal,
) {
  const { WgslAnalyzerServer } = await import('wgsl-analyzer-web')
  signal.throwIfAborted()
  const server: WgslAnalyzerServer = await WgslAnalyzerServer.start({
    files: { 'wesl.toml': 'edition = "2026_pre"\n', [file]: source() },
    onExit: onFailure,
  })
  if (signal.aborted) {
    server.dispose()
    signal.throwIfAborted()
  }

  const uri = server.uriOf(file)
  const analysisUri = server.uriOf('shaders/analyze.wgsl')
  let version = 1
  let disposed = false
  let diagnosticTimer: ReturnType<typeof setTimeout> | undefined
  let changes: ReturnType<typeof createDocumentChanges> | undefined
  const connection = connect(
    server,
    params => {
      if (params?.uri !== uri || (params.version !== undefined && params.version !== version)) return false
      if (!changes?.hasPending()) publishDiagnostics?.(params)
      return true
    },
    scheduleDiagnostics,
  )
  const { notify, request } = connection

  function scheduleDiagnostics() {
    if (!publishDiagnostics) return
    clearTimeout(diagnosticTimer)
    const requestedVersion = version
    diagnosticTimer = setTimeout(() => {
      if (changes?.hasPending()) return
      void request<{ kind: string; items?: Diagnostic[] }>('textDocument/diagnostic', {
        textDocument: { uri },
      })
        .then(result => {
          if (result?.kind === 'full' && requestedVersion === version && !changes?.hasPending()) {
            publishDiagnostics({ uri, version, diagnostics: result.items ?? [] })
          }
        })
        .catch(() => {
          /* Diagnostics can be superseded or canceled by editor changes. */
        })
    }, 180)
  }

  function dispose() {
    if (disposed) return
    disposed = true
    clearTimeout(diagnosticTimer)
    if (changes) {
      interactiveChanges.delete(changes.flush)
      changes.dispose()
    }
    signal.removeEventListener('abort', dispose)
    connection.dispose()
  }

  signal.addEventListener('abort', dispose, { once: true })
  try {
    await request('initialize', {
      processId: null,
      rootUri: server.rootUri,
      capabilities: {
        general: { positionEncodings: ['utf-16'] },
        textDocument: {
          completion: { completionItem: { documentationFormat: ['markdown', 'plaintext'] } },
          hover: { contentFormat: ['markdown', 'plaintext'] },
          publishDiagnostics: { versionSupport: true },
          diagnostic: {},
        },
        workspace: { diagnostics: { refreshSupport: true } },
      },
      workspaceFolders: [{ uri: server.rootUri, name: 'Earth Connect' }],
    })
    notify('initialized', {})
    const text = source()
    notify('textDocument/didOpen', {
      textDocument: { uri, languageId: 'wesl', version, text },
    })
    changes = createDocumentChanges(text => {
      notify('textDocument/didChange', {
        textDocument: { uri, version: ++version },
        contentChanges: [{ text }],
      })
      scheduleDiagnostics()
    }, text)
    if (publishDiagnostics) interactiveChanges.add(changes.flush)
    scheduleDiagnostics()
  } catch (error) {
    dispose()
    throw error
  }

  const document = changes
  return {
    change(text: string) {
      if (disposed) return
      document.change(text)
      if (!document.hasPending()) scheduleDiagnostics()
    },
    ...createDocumentRequests(connection, uri, document.flush),
    syntaxTreeFor: createAnalysisDocument(analysisUri, connection, () => disposed),
    dispose,
  }
}
