import { useCallback, useEffect, useEffectEvent, useRef, useState, type RefObject } from 'react'
import type { BodyId } from '../explorerData.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'
import type { EarthWorkspaceResources } from './earthWorkspaceResources.ts'
import { EarthWorkspaceSession, type Commands, type Reference, type WorkspaceState } from './earthWorkspaceSession.ts'

const initial: WorkspaceState = {
  busy: false,
  status: 'Preparing the Earth surface…',
  error: '',
  inspection: null,
  ready: false,
  surfaceFailed: false,
  worldSettled: false,
  mapName: '',
  shaderActive: false,
  shaderPartial: false,
  shaderDiagnostics: [],
  shaderSource: null,
}
const defaultInitialView = { latitude: 36, longitude: 95 }

export function useEarthWorkspace(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  assets: WorkspaceAssets,
  onSourcePick?: (body: BodyId, latitude: number, longitude: number) => void,
  resources?: EarthWorkspaceResources,
  initialView = defaultInitialView,
) {
  const [state, setState] = useState(initial)
  const commands = useRef<Commands>(null)
  const place = useCallback<Commands['place']>(reference => commands.current?.place(reference), [])
  const pickSourceAt = useCallback<Commands['pickSourceAt']>((...args) => commands.current?.pickSourceAt(...args), [])
  const freezePoint = useCallback<Commands['freezePoint']>(
    (...args) =>
      commands.current?.freezePoint(...args) ?? Promise.reject(new Error('The point sampler is still starting.')),
    [],
  )
  const retry = useCallback(() => commands.current?.retry(), [])
  const setProjection = useCallback<Commands['setProjection']>(
    projection => commands.current?.setProjection(projection),
    [],
  )
  const focus = useCallback<Commands['focus']>(body => commands.current?.focus(body), [])
  const runShader = useCallback<Commands['runShader']>(source => commands.current?.runShader(source), [])
  const cancelShader = useCallback(() => commands.current?.cancelShader(), [])
  const reportSourcePick = useEffectEvent((body: BodyId, point: Pick<Reference, 'latitude' | 'longitude'>) => {
    onSourcePick?.(body, point.latitude, point.longitude)
  })

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const session = new EarthWorkspaceSession(
      canvas,
      assets,
      resources,
      initialView,
      changes => setState(previous => ({ ...previous, ...changes })),
      (body, point) => reportSourcePick(body, point),
    )
    commands.current = session
    session.start()
    return () => {
      commands.current = null
      session.dispose()
    }
  }, [canvasRef, assets, resources, initialView])

  return { ...state, place, pickSourceAt, freezePoint, retry, setProjection, focus, runShader, cancelShader }
}
