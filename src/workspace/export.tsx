import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '../index.css'
import { embeddedWorkspaceAssets } from './embeddedAssets.ts'
import { WorkspaceStartup } from './WorkspaceStartup.tsx'
import { helloWorldExample, helloWorldInitialView } from './helloWorldExample.ts'
import { assembleShaderProject } from './shaderProject.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'
import './export.css'
import './SharedSkyWorkspace.css'

declare const WORKSPACE_OFFLINE: boolean

const introShader = assembleShaderProject([helloWorldExample])

async function openWorkspace(assets: WorkspaceAssets, onReady: () => void) {
  const { SkyScene } = await import('./sharedSkyScene.tsx')
  return (
    <main className="shared-sky">
      <SkyScene assets={assets} assembled={introShader} onReady={onReady} initialView={helloWorldInitialView} />
    </main>
  )
}

const root = document.getElementById('root')
if (!root) throw new Error('Workspace root element is missing.')
createRoot(root).render(
  <StrictMode>
    <WorkspaceStartup open={openWorkspace} embedded={WORKSPACE_OFFLINE ? embeddedWorkspaceAssets : undefined} />
  </StrictMode>,
)
