import { useEffect, useRef, useState } from 'react'
import { BayerAnnotations } from './BayerAnnotations.tsx'
import type { LogoLayoutRect, LogoWorkerInMessage, LogoWorkerOutMessage } from './constellationLogo.worker.ts'
import { getTitleDustAssets, type TitleDustAssets } from './constellationTitle.ts'
import { StandaloneLogoRenderer } from './standaloneLogoRenderer.ts'

function measureLogoLayout(canvas: HTMLElement, stage: HTMLElement): LogoLayoutRect {
  const cr = canvas.getBoundingClientRect()
  const sr = stage.getBoundingClientRect()
  return {
    canvasRect: { left: cr.left, top: cr.top, width: cr.width, height: cr.height },
    stageRect: {
      leftPx: sr.left - cr.left,
      topPx: sr.top - cr.top,
      widthPx: sr.width,
      heightPx: sr.height,
    },
  }
}

class ConstellationLogoScene {
  private disposed = false
  private worker: Worker | null = null
  private fallbackRaf = 0
  private fallbackRenderer: StandaloneLogoRenderer | null = null
  private scheduleFallbackFrame: (() => void) | null = null
  private canvasGeneration = 0
  private canvas: HTMLCanvasElement
  private cachedLayout: LogoLayoutRect
  private readonly reducedMedia: MediaQueryList
  private readonly resizeObserver: ResizeObserver

  constructor(
    private readonly wrap: HTMLDivElement,
    private readonly stage: HTMLDivElement,
    private readonly setGpuLive: (live: boolean) => void,
    private readonly setGpuFailed: (failed: boolean) => void,
    private readonly onReady: () => void,
  ) {
    this.canvas = this.createLogoCanvas()
    this.cachedLayout = measureLogoLayout(this.canvas, stage)
    this.reducedMedia = window.matchMedia('(prefers-reduced-motion: reduce)')
    this.resizeObserver = new ResizeObserver(this.pushLayout)
  }

  start() {
    this.resizeObserver.observe(this.wrap)
    this.resizeObserver.observe(this.stage)
    this.resizeObserver.observe(this.canvas)
    window.addEventListener('resize', this.pushLayout, { passive: true })
    this.reducedMedia.addEventListener('change', this.onReducedChange)
    window.addEventListener('pointermove', this.onPointerMove, { passive: true })
    window.addEventListener('pointerleave', this.onPointerLeave)
    void this.boot()
  }

  destroy() {
    this.disposed = true
    cancelAnimationFrame(this.fallbackRaf)
    this.resizeObserver.disconnect()
    window.removeEventListener('resize', this.pushLayout)
    window.removeEventListener('pointermove', this.onPointerMove)
    window.removeEventListener('pointerleave', this.onPointerLeave)
    this.reducedMedia.removeEventListener('change', this.onReducedChange)
    this.scheduleFallbackFrame = null
    this.retireWorker()
    this.fallbackRenderer?.destroy()
    this.fallbackRenderer = null
    this.canvas.remove()
  }

  // Create the canvas element imperatively per effect lifecycle so React StrictMode double-mounts
  // always get a fresh canvas for transferControlToOffscreen().
  private createLogoCanvas() {
    this.canvasGeneration++
    const el = document.createElement('canvas')
    el.className = 'startup-constellation-canvas'
    el.setAttribute('aria-hidden', 'true')
    this.wrap.insertBefore(el, this.stage)
    return el
  }

  private readonly pushLayout = () => {
    if (this.disposed) return
    this.cachedLayout = measureLogoLayout(this.canvas, this.stage)
    this.worker?.postMessage({ type: 'layout', layout: this.cachedLayout } satisfies LogoWorkerInMessage)
    this.scheduleFallbackFrame?.()
  }

  private readonly onReducedChange = () => {
    this.worker?.postMessage({ type: 'reducedMotion', value: this.reducedMedia.matches } satisfies LogoWorkerInMessage)
    if (this.reducedMedia.matches && this.fallbackRaf) {
      cancelAnimationFrame(this.fallbackRaf)
      this.fallbackRaf = 0
    }
    this.scheduleFallbackFrame?.()
  }

  private readonly onPointerMove = (event: PointerEvent) => {
    const coalesced = event.getCoalescedEvents?.()
    const latest = coalesced && coalesced.length > 0 ? coalesced[coalesced.length - 1] : event
    this.worker?.postMessage({ type: 'pointer', x: latest.clientX, y: latest.clientY } satisfies LogoWorkerInMessage)
    this.fallbackRenderer?.setPointer(latest.clientX, latest.clientY)
  }
  private readonly onPointerLeave = () => {
    this.worker?.postMessage({ type: 'pointer', x: null, y: null } satisfies LogoWorkerInMessage)
    this.fallbackRenderer?.setPointer(null, null)
  }

  private retireWorker(target?: Worker | null) {
    const w = target ?? this.worker
    if (!w) return
    w.terminate()
    if (this.worker === w) this.worker = null
  }

  private markLive(gen: number) {
    if (this.disposed || gen !== this.canvasGeneration) return
    this.canvas.setAttribute('data-live', 'true')
    this.setGpuFailed(false)
    this.setGpuLive(true)
    this.onReady()
  }

  private readonly failToFallbackText = () => {
    if (this.disposed) return
    this.retireWorker()
    this.setGpuLive(false)
    this.setGpuFailed(true)
    this.onReady()
  }

  // Fallback: dedicated main-thread GPUDevice via the shared StandaloneLogoRenderer.
  private async startMainThreadFallback(assets: TitleDustAssets) {
    if (this.disposed || !navigator.gpu) {
      this.failToFallbackText()
      return
    }
    try {
      this.canvas.remove()
      this.canvas = this.createLogoCanvas()
      this.resizeObserver.observe(this.canvas)
      const gen = this.canvasGeneration
      this.setGpuLive(false)
      this.cachedLayout = measureLogoLayout(this.canvas, this.stage)

      const created = await StandaloneLogoRenderer.create(this.canvas, assets, this.cachedLayout, () => this.disposed)
      if (!created || this.disposed) return
      this.fallbackRenderer = created

      let announced = false
      const frame = () => {
        this.fallbackRaf = 0
        if (this.disposed || !this.fallbackRenderer) return
        if (this.fallbackRenderer.renderFrame(this.cachedLayout, this.reducedMedia.matches) && !announced) {
          announced = true
          requestAnimationFrame(() => {
            if (!this.disposed) this.markLive(gen)
          })
        }
        if (!this.reducedMedia.matches) {
          this.fallbackRaf = requestAnimationFrame(frame)
        }
      }
      this.scheduleFallbackFrame = () => {
        if (!this.disposed && this.fallbackRenderer && !this.fallbackRaf) {
          this.fallbackRaf = requestAnimationFrame(frame)
        }
      }
      this.scheduleFallbackFrame()
    } catch {
      this.failToFallbackText()
    }
  }

  private async boot() {
    try {
      const canUseWorker = typeof this.canvas.transferControlToOffscreen === 'function' && typeof Worker === 'function'
      if (!canUseWorker) {
        const assets = await getTitleDustAssets()
        if (!this.disposed) await this.startMainThreadFallback(assets)
        return
      }

      // Boot the worker + its dedicated GPUDevice immediately in parallel with font loading & EDT.
      const workerGen = this.canvasGeneration
      const offscreen = this.canvas.transferControlToOffscreen()
      const logoWorker = new Worker(new URL('./constellationLogo.worker.ts', import.meta.url), { type: 'module' })
      this.worker = logoWorker

      const assetsPromise = getTitleDustAssets()
      let fellBack = false
      const fallbackFromWorker = (reason?: string) => {
        if (fellBack || this.disposed) return
        fellBack = true
        if (reason) console.warn('Constellation logo worker fallback:', reason)
        this.retireWorker(logoWorker)
        void assetsPromise.then(assets => {
          if (!this.disposed) void this.startMainThreadFallback(assets)
        }, this.failToFallbackText)
      }

      logoWorker.onmessage = (event: MessageEvent<LogoWorkerOutMessage>) => {
        if (this.disposed) return
        if (event.data.type === 'ready') this.markLive(workerGen)
        else if (event.data.type === 'error') fallbackFromWorker(event.data.message)
      }
      logoWorker.onerror = event => {
        event.preventDefault()
        if (!this.disposed) fallbackFromWorker(event.message || 'Worker error')
      }

      this.cachedLayout = measureLogoLayout(this.canvas, this.stage)
      logoWorker.postMessage(
        {
          type: 'boot',
          canvas: offscreen,
          layout: this.cachedLayout,
          reducedMotion: this.reducedMedia.matches,
        } satisfies LogoWorkerInMessage,
        [offscreen],
      )

      const assets = await assetsPromise
      if (this.disposed || this.worker !== logoWorker) return

      // Clone Float32Arrays for zero-copy transfer so the cached arrays stay intact for BridgeHero.
      const homeCopy = assets.dustHomeData.slice()
      const stateCopy = assets.dustInitState.slice()
      logoWorker.postMessage(
        {
          type: 'assets',
          assets: {
            dustCount: assets.dustCount,
            dustHomeData: homeCopy,
            dustInitState: stateCopy,
          },
        } satisfies LogoWorkerInMessage,
        [homeCopy.buffer, stateCopy.buffer],
      )
    } catch {
      this.failToFallbackText()
    }
  }
}

export function ConstellationLogo({ active = true, onReady }: { active?: boolean; onReady?: () => void }) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const onReadyRef = useRef(onReady)
  const [gpuLive, setGpuLive] = useState(false)
  const [gpuFailed, setGpuFailed] = useState(false)

  useEffect(() => {
    onReadyRef.current = onReady
  }, [onReady])

  useEffect(() => {
    if (!active) return
    const wrap = wrapRef.current
    const stage = stageRef.current
    if (!wrap || !stage) return
    if (!navigator.gpu) {
      queueMicrotask(() => {
        setGpuFailed(true)
        onReadyRef.current?.()
      })
      return
    }

    const logo = new ConstellationLogoScene(wrap, stage, setGpuLive, setGpuFailed, () => onReadyRef.current?.())
    logo.start()
    return () => logo.destroy()
  }, [active])

  return (
    <div ref={wrapRef} className="startup-constellation-wrap" aria-label="Earth Connect">
      <div ref={stageRef} className="startup-constellation-stage">
        {gpuFailed && !gpuLive && (
          <div className="startup-constellation-fallback" aria-hidden="true">
            <span className="startup-constellation-row">Earth</span>
            <span className="startup-constellation-row startup-constellation-row-2">Connect</span>
          </div>
        )}
        <BayerAnnotations
          stageRef={stageRef}
          svgClassName="startup-constellation-bayer"
          labelClassName="startup-bayer-label"
          active={active}
          live={gpuLive}
        />
      </div>
    </div>
  )
}
