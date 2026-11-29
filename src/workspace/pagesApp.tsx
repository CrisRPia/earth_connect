import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '../index.css'
import type { createSurfaceDevicePool } from '../shader-test/surface-device.ts'
import { readShaderProject, type ShaderProject } from './shaderProject.ts'
import { WorkspaceStartup } from './WorkspaceStartup.tsx'
import type { WorkspaceAssets } from './workspaceAssets.ts'
import { startWorkspacePrewarm, type WorkspacePrewarm } from './workspacePrewarm.ts'
import type { loadWorkspaceRelease } from './workspaceRelease.ts'

import { EarthConnectShell } from './sharedSkyPagesShell.tsx'
import { loadWorkspaceModule, routeFromLocation, type SharedSkyWorkspaceComponent } from './sharedSkyPagesNavigation.ts'

function createOpener(
  devicePool?: ReturnType<typeof createSurfaceDevicePool>,
  releaseUnclaimedDevice?: () => void,
  getPrewarm?: () => Promise<WorkspacePrewarm> | undefined,
) {
  return async function open(assets: WorkspaceAssets, onReady: (ready?: boolean) => void, signal: AbortSignal) {
    const existing = await getPrewarm?.()
    signal.throwIfAborted()
    let prewarm: WorkspacePrewarm
    if (existing && existing.assets === assets) {
      prewarm = existing
    } else {
      existing?.dispose()
      prewarm = startWorkspacePrewarm(assets, devicePool)
      releaseUnclaimedDevice?.()
    }
    signal.addEventListener('abort', prewarm.dispose, { once: true })

    let initialWorkspaceComponent: SharedSkyWorkspaceComponent | null = null
    let initialProject: ShaderProject | null = null
    if (routeFromLocation() === 'workspace') {
      const [{ default: SharedSkyWorkspace }, loadedProject] = await Promise.all([
        loadWorkspaceModule(),
        readShaderProject(),
      ])
      signal.throwIfAborted()
      initialWorkspaceComponent = SharedSkyWorkspace
      initialProject = loadedProject
    }

    const handleReadyChange = (ready: boolean) => {
      if (ready) prewarm.handoff()
      onReady(ready)
    }
    return (
      <EarthConnectShell
        initialWorkspaceComponent={initialWorkspaceComponent}
        assets={assets}
        resources={prewarm.resources}
        initialProject={initialProject}
        onReadyChange={handleReadyChange}
      />
    )
  }
}

export function mount(
  loadInitialRelease: typeof loadWorkspaceRelease,
  devicePool?: ReturnType<typeof createSurfaceDevicePool>,
  releaseUnclaimedDevice?: () => void,
  getPrewarm?: () => Promise<WorkspacePrewarm> | undefined,
) {
  const open = createOpener(devicePool, releaseUnclaimedDevice, getPrewarm)
  const root = document.getElementById('root')
  if (!root) throw new Error('Workspace root element is missing.')
  createRoot(root).render(
    <StrictMode>
      <WorkspaceStartup open={open} loadInitialRelease={loadInitialRelease} />
    </StrictMode>,
  )
}
