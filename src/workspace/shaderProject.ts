import type { DBSchema, IDBPDatabase, IDBPTransaction } from 'idb'
import { comparisonExamples } from './comparisonExamples.ts'
import { helloWorldExample } from './helloWorldExample.ts'
import { openWorkspaceDatabase } from './openWorkspaceDatabase.ts'

const examples = [...comparisonExamples, helloWorldExample]

export type ShaderFileKind = 'shader' | 'helper'
export type ShaderFile = { id: string; name: string; source: string; closed?: boolean; kind?: ShaderFileKind }
type Segment = { fileId: string; startLine: number; lineCount: number }

export function assembleShaderProject(files: readonly ShaderFile[]) {
  const segments: Segment[] = []
  let startLine = 1
  const source = files
    .map(file => {
      const source = file.source.replace(/\r\n?/g, '\n')
      const lineCount = source.split('\n').length
      segments.push({ fileId: file.id, startLine, lineCount })
      startLine += lineCount
      return source
    })
    .join('\n')
  return { source, segments }
}

export function findShaderLocation(segments: readonly Segment[], line: number) {
  const segment = segments.find(part => line >= part.startLine && line < part.startLine + part.lineCount)
  return segment && { fileId: segment.fileId, line: line - segment.startLine + 1 }
}

export type ProjectFile = Omit<ShaderFile, 'source'> & { source: string | null }
export type ShaderProject = { files: ProjectFile[]; activeFileId: string }

export type ShaderProjectStorage = {
  load(): Promise<unknown>
  save(project: ShaderProject): Promise<void>
}

const legacyStorageKey = 'earth-connect-wgsl-project'
const dbName = 'earth-connect-wgsl-project'
const filesStore = 'files'
const metaStore = 'meta'
const metaKey = 'project'

type ProjectMeta = { activeFileId: string; fileOrder: string[] }

interface ProjectDatabase extends DBSchema {
  files: { key: IDBValidKey; value: unknown }
  meta: { key: string; value: unknown }
}

let openDatabasePromise: Promise<IDBPDatabase<ProjectDatabase> | undefined> | undefined
let writeQueue = Promise.resolve()

function openProjectDatabase() {
  try {
    if (typeof indexedDB === 'undefined') return Promise.resolve(undefined)
  } catch {
    return Promise.resolve(undefined)
  }
  if (!openDatabasePromise) {
    const reset = () => {
      if (openDatabasePromise === pending) openDatabasePromise = undefined
    }
    const pending = openWorkspaceDatabase<ProjectDatabase>(
      dbName,
      db => {
        if (!db.objectStoreNames.contains(filesStore)) db.createObjectStore(filesStore, { keyPath: 'id' })
        if (!db.objectStoreNames.contains(metaStore)) db.createObjectStore(metaStore)
      },
      { blocking: reset, terminated: reset },
    ).then(db => {
      if (!db) reset()
      return db
    })
    openDatabasePromise = pending
  }
  return openDatabasePromise
}

function restoreProjectRecords(meta: unknown, records: unknown[]) {
  if (!meta || typeof meta !== 'object') return null
  const { activeFileId, fileOrder } = meta as Partial<ProjectMeta>
  const byId = new Map<string, unknown>()
  for (const record of records) {
    if (record && typeof record === 'object' && 'id' in record && typeof record.id === 'string') {
      byId.set(record.id, record)
    }
  }
  const files: unknown[] = []
  if (Array.isArray(fileOrder)) {
    for (const id of fileOrder) {
      if (typeof id !== 'string' || !byId.has(id)) continue
      files.push(byId.get(id))
      byId.delete(id)
    }
  }
  return { activeFileId, files: [...files, ...byId.values()] }
}

async function writeProjectRecords(
  tx: IDBPTransaction<ProjectDatabase, ['files', 'meta'], 'readwrite'>,
  project: ShaderProject,
) {
  try {
    const store = tx.objectStore(filesStore)
    const fileOrder = project.files.map(file => file.id)
    const nextIds = new Set(fileOrder)
    const keys = await store.getAllKeys()
    const removed = keys.filter(key => typeof key === 'string' && !nextIds.has(key))
    await Promise.all([
      ...removed.map(async key => store.delete(key)),
      ...project.files.map(async file => store.put(file)),
    ])
    await tx
      .objectStore(metaStore)
      .put({ activeFileId: project.activeFileId, fileOrder } satisfies ProjectMeta, metaKey)
  } catch (error) {
    // A synchronous request failure must roll back earlier writes too.
    try {
      tx.abort()
    } catch {
      /* The transaction already aborted. */
    }
    throw error
  }
}

function createIndexedDbStorage(): ShaderProjectStorage {
  return {
    async load() {
      const db = await openProjectDatabase()
      if (!db) return undefined
      const tx = db.transaction([filesStore, metaStore], 'readonly')
      const [meta, records] = await Promise.all([
        tx.objectStore(metaStore).get(metaKey),
        tx.objectStore(filesStore).getAll(),
        tx.done,
      ])
      return restoreProjectRecords(meta, Array.isArray(records) ? records : [])
    },
    async save(project) {
      const db = await openProjectDatabase()
      if (!db) throw new Error('IndexedDB is unavailable.')
      const tx = db.transaction([filesStore, metaStore], 'readwrite')
      await Promise.all([writeProjectRecords(tx, project), tx.done])
    },
  }
}

const defaultStorage = createIndexedDbStorage()

function addExamples(files: ProjectFile[], newProject = false): ProjectFile[] {
  const ids = new Set(files.map(file => file.id))
  const names = new Set(files.map(file => file.name.toLowerCase()))
  const additions = examples
    .filter(file => !ids.has(file.id))
    .map(file => {
      const stem = file.name.replace(/\.wgsl$/i, '')
      let name: string = file.name
      let suffix = 2
      while (names.has(name.toLowerCase())) name = `${stem}-${suffix++}.wgsl`
      names.add(name.toLowerCase())
      return {
        id: file.id,
        name,
        source: null,
        ...(!newProject && file.id === helloWorldExample.id && { closed: true }),
      }
    })
  return [...files, ...additions]
}

function parseShaderProject(saved: unknown): ShaderProject | null {
  if (
    saved &&
    typeof saved === 'object' &&
    'files' in saved &&
    'activeFileId' in saved &&
    typeof saved.activeFileId === 'string' &&
    Array.isArray(saved.files) &&
    saved.files.every(
      file =>
        file &&
        typeof file === 'object' &&
        typeof file.id === 'string' &&
        typeof file.name === 'string' &&
        (file.source === null || typeof file.source === 'string') &&
        (file.closed === undefined || typeof file.closed === 'boolean') &&
        (file.kind === undefined || file.kind === 'shader' || file.kind === 'helper'),
    ) &&
    saved.files.some(file => file.id === saved.activeFileId) &&
    saved.files.some(file => file.id === 'score') &&
    new Set(saved.files.map(file => file.id)).size === saved.files.length
  ) {
    return {
      files: addExamples(saved.files as ProjectFile[]),
      activeFileId: saved.activeFileId,
    }
  }
  return null
}

function readLegacyEntry(): { project: ShaderProject; pendingFallback: boolean } | null {
  try {
    const raw = localStorage.getItem(legacyStorageKey)
    if (!raw) return null
    const parsedJson: unknown = JSON.parse(raw)
    const project = parseShaderProject(parsedJson)
    if (!project) return null
    const pendingFallback =
      typeof parsedJson === 'object' &&
      parsedJson !== null &&
      'fallbackPending' in parsedJson &&
      (parsedJson as { fallbackPending?: unknown }).fallbackPending === true
    return { project, pendingFallback }
  } catch {
    return null
  }
}

function writeLegacyProject(project: ShaderProject, pendingFallback = false) {
  try {
    const payload = pendingFallback ? { ...project, fallbackPending: true } : project
    localStorage.setItem(legacyStorageKey, JSON.stringify(payload))
  } catch {
    /* Storage may be unavailable. */
  }
}

function clearLegacyProject() {
  try {
    localStorage.removeItem(legacyStorageKey)
  } catch {
    /* Storage may be unavailable. */
  }
}

export function defaultShaderProject(): ShaderProject {
  return {
    files: addExamples([{ id: 'score', name: 'score.wgsl', source: null }], true),
    activeFileId: helloWorldExample.id,
  }
}

function enqueueWrite<T>(task: () => Promise<T>): Promise<T> {
  const pending = writeQueue.then(task, task)
  writeQueue = pending.then(
    () => undefined,
    () => undefined,
  )
  return pending
}

function cloneProject(project: ShaderProject): ShaderProject {
  return {
    activeFileId: project.activeFileId,
    files: project.files.map(file => ({ ...file })),
  }
}

export async function readShaderProject(storage: ShaderProjectStorage | null = defaultStorage): Promise<ShaderProject> {
  const legacyEntry = readLegacyEntry()
  // If a prior save fell back to localStorage while IndexedDB failed, prefer that newer copy
  // and migrate it before reading an older IndexedDB record.
  if (legacyEntry?.pendingFallback) {
    if (storage) {
      try {
        await enqueueWrite(() => storage.save(cloneProject(legacyEntry.project)))
        clearLegacyProject()
      } catch {
        /* Keep the pending fallback copy until IndexedDB accepts writes again. */
      }
    }
    return legacyEntry.project
  }
  if (storage) {
    try {
      const parsed = parseShaderProject(await storage.load())
      if (parsed) return parsed
    } catch {
      /* Fall back to legacy storage or defaults when IndexedDB is unavailable. */
    }
  }
  if (legacyEntry) {
    if (storage) {
      try {
        await enqueueWrite(() => storage.save(cloneProject(legacyEntry.project)))
        clearLegacyProject()
      } catch {
        /* Keep the legacy copy if IndexedDB migration failed. */
      }
    }
    return legacyEntry.project
  }
  return defaultShaderProject()
}

export function saveShaderProject(
  project: ShaderProject,
  storage: ShaderProjectStorage | null = defaultStorage,
): Promise<void> {
  const snapshot = cloneProject(project)
  return enqueueWrite(async () => {
    if (storage) {
      try {
        await storage.save(snapshot)
        clearLegacyProject()
        return
      } catch {
        /* Fall back to localStorage when IndexedDB is unavailable. */
      }
    }
    writeLegacyProject(snapshot, true)
  })
}

export function resolveShaderFiles(project: ShaderProject, baseline: string): ShaderFile[] {
  return project.files.map(file => ({ ...file, source: file.source ?? defaultShaderSource(file.id, baseline) }))
}

export function defaultShaderSource(fileId: string, baseline: string): string {
  return examples.find(file => file.id === fileId)?.source ?? baseline
}

function isComparisonFile(file: Pick<ShaderFile, 'id' | 'kind'>) {
  return file.kind === 'shader' || examples.some(example => example.id === file.id)
}

export function shaderModuleId(fileId: string, files: readonly Pick<ShaderFile, 'id' | 'kind'>[]) {
  return files.some(file => file.id === fileId && isComparisonFile(file)) ? fileId : 'score'
}

export function selectShaderModule(files: readonly ShaderFile[], activeFileId: string): ShaderFile[] {
  const moduleId = shaderModuleId(activeFileId, files)
  if (moduleId !== 'score') return files.filter(file => file.id === moduleId)
  return files.filter(file => file.id === 'score' || !isComparisonFile(file))
}
