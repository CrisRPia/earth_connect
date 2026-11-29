import type { TitleDustAssets } from './constellationTitle.ts'
import { createLogoFrameScheduler } from './logoFrameScheduler.ts'
import { type LogoLayoutRect, StandaloneLogoRenderer } from './standaloneLogoRenderer.ts'

export type { LogoLayoutRect }

export type LogoWorkerInMessage =
  | {
      type: 'boot'
      canvas: OffscreenCanvas
      layout: LogoLayoutRect
      reducedMotion: boolean
    }
  | { type: 'assets'; assets: TitleDustAssets }
  | { type: 'layout'; layout: LogoLayoutRect }
  | { type: 'pointer'; x: number | null; y: number | null }
  | { type: 'reducedMotion'; value: boolean }

export type LogoWorkerOutMessage = { type: 'ready' } | { type: 'error'; message: string }

const send = globalThis.postMessage as (message: LogoWorkerOutMessage) => void

let disposed = false
let frames: ReturnType<typeof createLogoFrameScheduler> | null = null
let renderer: StandaloneLogoRenderer | null = null
let layout: LogoLayoutRect | null = null
let reducedMotion = false
let pendingPointer: { x: number | null; y: number | null } | null = null

let resolveAssets!: (assets: TitleDustAssets) => void
const assetsPromise = new Promise<TitleDustAssets>(resolve => {
  resolveAssets = resolve
})

function cleanup() {
  if (disposed) return
  disposed = true
  frames?.destroy()
  frames = null
  renderer?.destroy()
  renderer = null
}

async function boot(msg: Extract<LogoWorkerInMessage, { type: 'boot' }>) {
  try {
    layout = msg.layout
    reducedMotion = msg.reducedMotion
    const created = await StandaloneLogoRenderer.create(msg.canvas, assetsPromise, msg.layout, () => disposed)
    if (!created || disposed) return
    renderer = created
    if (pendingPointer) {
      renderer.setPointer(pendingPointer.x, pendingPointer.y)
      pendingPointer = null
    }
    frames = createLogoFrameScheduler(
      reduced => layout !== null && created.renderFrame(layout, reduced),
      () => reducedMotion,
      () => send({ type: 'ready' }),
    )
    frames.schedule()
  } catch (err) {
    if (!disposed) {
      cleanup()
      send({
        type: 'error',
        message: err instanceof Error ? err.message : String(err),
      })
    }
  }
}

globalThis.onmessage = (event: MessageEvent<LogoWorkerInMessage>) => {
  const msg = event.data
  if (msg.type === 'boot') {
    void boot(msg)
  } else if (msg.type === 'assets') {
    resolveAssets(msg.assets)
  } else if (msg.type === 'layout') {
    layout = msg.layout
    frames?.schedule()
  } else if (msg.type === 'pointer') {
    if (renderer) {
      renderer.setPointer(msg.x, msg.y)
      if (!reducedMotion) frames?.schedule()
    } else {
      pendingPointer = { x: msg.x, y: msg.y }
    }
  } else if (msg.type === 'reducedMotion') {
    reducedMotion = msg.value
    frames?.motionChanged()
  }
}
