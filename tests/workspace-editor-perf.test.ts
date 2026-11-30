import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import test from 'node:test'
import type { ShaderProject, ShaderProjectStorage } from '../src/workspace/shaderProject.ts'
import { flushWgslLanguageChanges, startWgslLanguageServer } from '../src/workspace/wgslLanguageServer.ts'

const analyzerUrl =
  'data:text/javascript,' +
  encodeURIComponent(`
  export const messages = []
  export class WgslAnalyzerServer {
    static async start() { return new WgslAnalyzerServer() }
    rootUri = 'file:///workspace'
    uriOf(file) { return this.rootUri + '/' + file }
    onMessage(receive) {
      this.receive = receive
      return { dispose() {} }
    }
    sendMessage(message) {
      messages.push(message)
      if (message.id === undefined) return
      const result = message.method === 'wgsl-analyzer/viewSyntaxTree' ? 'tree' : null
      queueMicrotask(() => this.receive({ id: message.id, result }))
    }
    dispose() {}
  }
`)

const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === 'wgsl-analyzer-web') return { url: analyzerUrl, shortCircuit: true }
    return nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (!url.endsWith('.wgsl?raw')) return nextLoad(url, context)
    return {
      format: 'module',
      source: `export default ${JSON.stringify(readFileSync(new URL(url), 'utf8'))}`,
      shortCircuit: true,
    }
  },
})
const { createShaderProjectAutosave, createShaderPreviewQueue, shaderModulePrograms } = await import(
  '../src/workspace/shaderProject.ts'
)
const {
  messages,
}: {
  messages: { method: string; params?: { contentChanges?: { text: string }[] } }[]
} = await import(analyzerUrl)
test.after(() => hooks.deregister())

function project(source: string): ShaderProject {
  return { activeFileId: 'score', files: [{ id: 'score', name: 'score.wgsl', source }] }
}

test('autosave writes only the latest snapshot after typing and flushes on demand', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const saved: ShaderProject[] = []
  const storage: ShaderProjectStorage = {
    async load() {
      return null
    },
    async save(snapshot) {
      saved.push(snapshot)
    },
  }
  const autosave = createShaderProjectAutosave(storage, 50)
  autosave.schedule(project('a'))
  t.mock.timers.tick(30)
  autosave.schedule(project('ab'))
  t.mock.timers.tick(30)
  await Promise.resolve()
  assert.deepEqual(saved, [])
  t.mock.timers.tick(20)
  await Promise.resolve()
  assert.deepEqual(saved, [project('ab')])

  autosave.schedule(project('abc'))
  await autosave.flush()
  assert.deepEqual(saved, [project('ab'), project('abc')])
})

test('page exit checkpoints the newest edit while an older IndexedDB write is in flight', async t => {
  let fallback: string | null = null
  const previousStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: {
      setItem(_key: string, value: string) {
        fallback = value
      },
      removeItem() {
        fallback = null
      },
    },
  })
  t.after(() => {
    if (previousStorage) Object.defineProperty(globalThis, 'localStorage', previousStorage)
    else Reflect.deleteProperty(globalThis, 'localStorage')
  })
  const firstWrite = Promise.withResolvers<void>()
  const saved: ShaderProject[] = []
  const storage: ShaderProjectStorage = {
    async load() {
      return null
    },
    async save(snapshot) {
      saved.push(snapshot)
      if (saved.length === 1) await firstWrite.promise
      else assert.ok(fallback?.includes('newest'))
    },
  }
  const autosave = createShaderProjectAutosave(storage)
  autosave.schedule(project('old'))
  const firstFlush = autosave.flush()
  await Promise.resolve()
  autosave.schedule(project('intermediate'))
  autosave.schedule(project('newest'))
  const exitFlush = autosave.flushOnExit()
  firstWrite.resolve()
  assert.deepEqual(JSON.parse(fallback ?? 'null'), { ...project('newest'), fallbackPending: true })
  assert.deepEqual(saved, [project('old')])
  await Promise.all([firstFlush, exitFlush])
  assert.deepEqual(saved, [project('old'), project('newest')])
  assert.equal(fallback, null)
})

test('parked previews launch only the latest source on reveal', () => {
  const preview = createShaderPreviewQueue()
  assert.deepEqual(preview('initial', undefined, false, false), { cancel: false })
  assert.deepEqual(preview('next', { id: 1 }, false, false), { cancel: false })
  assert.deepEqual(preview('latest', { id: 1 }, false, false), { cancel: false })
  assert.deepEqual(preview('latest', { id: 1 }, true, false), { source: 'latest' })
  assert.deepEqual(preview('latest', { id: 1 }, true, false), {})
  assert.deepEqual(preview('latest', { id: 2 }, true, false), { source: 'latest' })
})

test('parking interrupts an active score and preserves a completed score', () => {
  const preview = createShaderPreviewQueue()
  assert.deepEqual(preview('source', undefined, true, false), { source: 'source' })
  assert.deepEqual(preview('source', undefined, false, true), { cancel: true })
  assert.deepEqual(preview('source', undefined, true, false), { source: 'source' })
  assert.deepEqual(preview('source', undefined, false, false), { cancel: false })
  assert.deepEqual(preview('source', undefined, true, false), {})
})

test('a preview and its helper reuse the same assembled module for a snapshot', () => {
  const files = [
    { id: 'score', name: 'score.wgsl', source: 'query' },
    { id: 'helper', name: 'helper.wgsl', source: 'helper' },
    { id: 'other', name: 'other.wgsl', source: 'other', kind: 'shader' as const },
  ]
  const programFor = shaderModulePrograms(files)
  assert.equal(programFor('helper'), programFor('score'))
  assert.equal(programFor('score').source, 'query\nhelper')
  assert.equal(programFor('other').source, 'other')
})

test('full-source language updates coalesce and flush before interactive requests and Run', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const server = await startWgslLanguageServer(
    () => 'initial',
    () => undefined,
    assert.fail,
    new AbortController().signal,
  )
  t.after(server.dispose)
  const changes = () =>
    messages
      .filter(message => message.method === 'textDocument/didChange')
      .map(message => message.params?.contentChanges?.[0]?.text)
  const position = { line: 0, character: 0 }

  server.change('n')
  server.change('ne')
  server.change('new')
  assert.deepEqual(changes(), [])
  t.mock.timers.tick(120)
  assert.deepEqual(changes(), ['new'])

  const requests = [
    ['completion', server.complete],
    ['hover', server.hover],
    ['signatureHelp', server.signatureHelp],
  ] as const
  for (const [method, request] of requests) {
    server.change(method + ' draft')
    server.change(method)
    await request(position)
    assert.equal(changes().at(-1), method)
    assert.deepEqual(
      messages.slice(-2).map(message => message.method),
      ['textDocument/didChange', 'textDocument/' + method],
    )
  }
  server.change('run draft')
  server.change('run')
  flushWgslLanguageChanges()
  server.change('reverted edit')
  server.change('run')
  t.mock.timers.tick(120)
  assert.deepEqual(changes(), ['new', 'completion', 'hover', 'signatureHelp', 'run'])
  server.change('unmount edit')
  server.dispose()
  t.mock.timers.tick(120)
  assert.equal(changes().at(-1), 'run')
})

test('repeat planetary analyses reuse cached analyzer syntax trees by source', async t => {
  const server = await startWgslLanguageServer(() => 'initial', null, assert.fail, new AbortController().signal)
  t.after(server.dispose)
  const first = messages.length
  await server.syntaxTreeFor('moon_point(0, 0)')
  await server.syntaxTreeFor('moon_point(1, 1)')
  await server.syntaxTreeFor('moon_point(0, 0)')
  const requests = messages.slice(first).filter(message => message.method === 'wgsl-analyzer/viewSyntaxTree')
  assert.equal(requests.length, 2)
})
