import { readShaderProject, type ShaderProject } from './shaderProject.ts'

// Lazily loaded when entering /find so the landing page (/) never pays for Monaco/WGSL analyzer
// or a hidden duplicate WebGPU SurfaceRenderer upfront.
let workspaceModulePromise: Promise<typeof import('./SharedSkyWorkspace.tsx')> | null = null
let projectPromise: Promise<ShaderProject> | null = null
export function loadWorkspaceModule() {
  if (!workspaceModulePromise) {
    const pending = import('./SharedSkyWorkspace.tsx').catch(error => {
      if (workspaceModulePromise === pending) workspaceModulePromise = null
      throw error
    })
    workspaceModulePromise = pending
  }
  return workspaceModulePromise
}
export function loadSavedProject() {
  if (!projectPromise) {
    const pending = readShaderProject().catch(error => {
      if (projectPromise === pending) projectPromise = null
      throw error
    })
    projectPromise = pending
  }
  return projectPromise
}
export function prefetchWorkspaceAssets() {
  void loadWorkspaceModule().catch(() => undefined)
  void loadSavedProject().catch(() => undefined)
}

export type AppRoute = 'hero' | 'workspace'

export function routeFromLocation(): AppRoute {
  const path = window.location.pathname.replace(/\/+$/, '') || '/'
  return path === '/find' || path.startsWith('/find/') ? 'workspace' : 'hero'
}

export type SharedSkyWorkspaceComponent = typeof import('./SharedSkyWorkspace.tsx')['default']
