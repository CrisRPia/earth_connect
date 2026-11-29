import { ignoreRejection } from '../bestEffort.ts'
import type { ShaderProject } from './shaderProject.ts'

export type PagesWorkspace = {
  Workspace: typeof import('./SharedSkyWorkspace.tsx')['default']
  project: ShaderProject
}

let workspaceModulePromise: Promise<typeof import('./SharedSkyWorkspace.tsx')> | undefined

function loadWorkspaceModule() {
  workspaceModulePromise ??= import('./SharedSkyWorkspace.tsx').catch(error => {
    workspaceModulePromise = undefined
    throw error
  })
  return workspaceModulePromise
}

export async function loadPagesWorkspace(): Promise<PagesWorkspace> {
  const [{ default: Workspace }, { readShaderProject }] = await Promise.all([
    loadWorkspaceModule(),
    import('./shaderProject.ts'),
  ])
  return { Workspace, project: await readShaderProject() }
}

export function prefetchWorkspaceAssets() {
  ignoreRejection(loadWorkspaceModule())
  ignoreRejection(import('./shaderProject.ts'))
}

export type AppRoute = 'hero' | 'workspace'

export function routeFromLocation(): AppRoute {
  const path = window.location.pathname.replace(/\/+$/, '') || '/'
  return path === '/find' || path.startsWith('/find/') ? 'workspace' : 'hero'
}
