import { Collapsible } from '@base-ui/react/collapsible'
import { Tabs } from '@base-ui/react/tabs'
import { ArrowUpRight, Code2, Compass, Crosshair, X } from 'lucide-react'
import { AnimatePresence, m } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { SurfaceRenderer } from '../shader-test/renderer.ts'
import type { EarthWorkspaceResources } from '../workspace/earthWorkspaceResources.ts'
import { scoreManifestUrl, type WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { buildSiteShader, SITES, type SiteId, type SiteShaderRule } from './editorialData.ts'
import { CoordFlow, EdTooltip } from './editorialUi.tsx'
import { highlightWgslLine } from './wgslHighlight.tsx'

function TogglePair({
  label,
  active,
  firstLabel,
  secondLabel,
  firstValue,
  onChange,
}: {
  label: string
  active: boolean
  firstLabel: string
  secondLabel: string
  firstValue: boolean
  onChange: (value: boolean) => void
}) {
  const value = active === firstValue ? 'first' : 'second'
  return (
    <div className="atlas-toggle-pair">
      <span className="atlas-toggle-label" aria-hidden="true">
        {label}
      </span>
      <Tabs.Root
        value={value}
        onValueChange={next => {
          if (next === 'first') onChange(firstValue)
          else if (next === 'second') onChange(!firstValue)
        }}
      >
        <Tabs.List className="atlas-segment-list" aria-label={label}>
          <Tabs.Tab value="first" className="atlas-segment-btn">
            {firstLabel}
          </Tabs.Tab>
          <Tabs.Tab value="second" className="atlas-segment-btn">
            {secondLabel}
          </Tabs.Tab>
          <Tabs.Indicator className="atlas-segment-indicator" />
        </Tabs.List>
      </Tabs.Root>
    </div>
  )
}

async function dispatchAtlasShader(
  renderer: SurfaceRenderer,
  world: ReturnType<EarthWorkspaceResources['acquireWorld']>,
  shader: SiteShaderRule,
  signal: AbortSignal,
) {
  const earth = await world.loading
  if (signal.aborted) return null
  await world.publish(async () => {
    signal.throwIfAborted()
    await earth.dispatchShader(shader.source, signal)
    signal.throwIfAborted()
    await renderer.setComputedScores(earth, { name: shader.name, description: shader.description }, signal)
  })
  if (signal.aborted) return null
  const best = renderer.bestScoreLocation
  return best ? { latitude: best.latitude, longitude: best.longitude } : null
}

type AtlasEnvironment = {
  renderer: SurfaceRenderer
  world: ReturnType<EarthWorkspaceResources['acquireWorld']>
}

type AtlasPeak = { key: string; latitude: number; longitude: number }

function useAtlasVisibility(
  scrollerRef: React.RefObject<HTMLElement | null>,
  rendererRef: React.RefObject<SurfaceRenderer | null>,
) {
  const [activated, setActivated] = useState(() => typeof IntersectionObserver === 'undefined')
  const sectionRef = useRef<HTMLElement>(null)
  const visibleRef = useRef(typeof IntersectionObserver === 'undefined')

  useEffect(() => {
    const scroller = scrollerRef.current
    const el = sectionRef.current
    const activate = () => setActivated(true)

    let removeListeners: (() => void) | undefined
    if (scroller) {
      if (scroller.scrollTop > 0) {
        activate()
      } else {
        const trigger = () => {
          activate()
          removeListeners?.()
          removeListeners = undefined
        }
        const onScroll = () => {
          if (scroller.scrollTop > 0) trigger()
        }
        scroller.addEventListener('scroll', onScroll, { passive: true })
        scroller.addEventListener('wheel', trigger, { passive: true, once: true })
        scroller.addEventListener('touchstart', trigger, { passive: true, once: true })
        removeListeners = () => {
          scroller.removeEventListener('scroll', onScroll)
          scroller.removeEventListener('wheel', trigger)
          scroller.removeEventListener('touchstart', trigger)
        }
      }
    }

    if (!el || typeof IntersectionObserver === 'undefined') return removeListeners
    const io = new IntersectionObserver(
      entries => {
        for (const entry of entries) {
          if (entry.target === el) {
            visibleRef.current = entry.isIntersecting
            if (entry.isIntersecting) activate()
            rendererRef.current?.setPaused(!entry.isIntersecting)
          }
        }
      },
      { root: scroller, rootMargin: '200px 0px', threshold: 0.01 },
    )
    io.observe(el)
    return () => {
      removeListeners?.()
      io.disconnect()
    }
  }, [scrollerRef, rendererRef])

  return { activated, sectionRef, visibleRef }
}

function useAtlasRenderer(
  assets: WorkspaceAssets,
  resources: EarthWorkspaceResources,
  scrollerRef: React.RefObject<HTMLElement | null>,
) {
  const [atlasError, setAtlasError] = useState<string | null>(null)
  const [atlasEnv, setAtlasEnv] = useState<AtlasEnvironment | null>(null)
  const [canvasReady, setCanvasReady] = useState(false)

  const canvasRef = useRef<HTMLCanvasElement>(null)
  const rendererRef = useRef<SurfaceRenderer | null>(null)
  const settledRendererRef = useRef<SurfaceRenderer | null>(null)
  const { activated, sectionRef, visibleRef } = useAtlasVisibility(scrollerRef, rendererRef)

  useEffect(() => {
    if (!activated) return
    const canvas = canvasRef.current
    if (!canvas) return
    const controller = new AbortController()
    const { signal } = controller
    let renderer: SurfaceRenderer | null = null
    let world: ReturnType<EarthWorkspaceResources['acquireWorld']> | null = null

    const bindWorldForDevice = (instance: SurfaceRenderer, device: GPUDevice | null) => {
      world?.release()
      world = null
      settledRendererRef.current = null
      if (!device || signal.aborted) {
        setCanvasReady(false)
        setAtlasEnv(null)
        return
      }
      world = resources.acquireWorld(device, {
        manifestUrl: scoreManifestUrl,
        readAsset: assets.readAsset,
      })
      setAtlasError(null)
      setAtlasEnv({ renderer: instance, world })
    }

    const onComputeDeviceChange = () => {
      if (signal.aborted || !renderer) return
      bindWorldForDevice(renderer, renderer.computeDevice)
    }
    canvas.addEventListener('computedevicechange', onComputeDeviceChange, { signal })

    void (async () => {
      try {
        const instance = await SurfaceRenderer.create(
          canvas,
          () => {},
          err => {
            if (!signal.aborted) setAtlasError(err.message)
          },
          () => {},
          {
            transparent: true,
            peakLoupe: true,
            initialProjection: 'plane',
            initialPhase: 'prepare',
            signal,
            acquireDevice: resources.acquireDevice,
            assets: assets.url,
            loadTerrain: resources.acquireTerrain,
            initialOptions: {
              contextFloor: 0.08,
              contextOpacity: 0.28,
              contourOpacity: 0.2,
              relief: 18,
              bloom: 0.22,
              emission: 1.45,
              imagery: false,
            },
          },
        )
        if (signal.aborted) {
          instance.destroy()
          return
        }
        renderer = instance
        rendererRef.current = instance
        instance.setPaused(!visibleRef.current)
        bindWorldForDevice(instance, instance.computeDevice)
      } catch (err) {
        if (!signal.aborted) {
          setAtlasError(err instanceof Error ? err.message : String(err))
        }
      }
    })()

    return () => {
      controller.abort()
      rendererRef.current = null
      settledRendererRef.current = null
      setCanvasReady(false)
      setAtlasEnv(null)
      world?.release()
      world = null
      renderer?.destroy()
    }
  }, [activated, assets, resources, visibleRef])

  return { sectionRef, canvasRef, settledRendererRef, atlasEnv, atlasError, setAtlasError, canvasReady, setCanvasReady }
}

function useAtlasScore(
  atlasEnv: AtlasEnvironment | null,
  activeShader: SiteShaderRule,
  shaderKey: string,
  settledRendererRef: React.RefObject<SurfaceRenderer | null>,
  setCanvasReady: (ready: boolean) => void,
  setAtlasError: (error: string | null) => void,
) {
  const [peak, setPeak] = useState<AtlasPeak | null>(null)
  useEffect(() => {
    if (!atlasEnv) return
    const controller = new AbortController()
    const { signal } = controller
    void (async () => {
      try {
        const needsSettle = settledRendererRef.current !== atlasEnv.renderer
        const [, best] = await Promise.all([
          needsSettle ? atlasEnv.renderer.waitForTerrainReady(signal) : Promise.resolve(),
          dispatchAtlasShader(atlasEnv.renderer, atlasEnv.world, activeShader, signal),
        ])
        if (signal.aborted) return
        if (needsSettle) {
          await atlasEnv.renderer.settleFrame(signal)
          if (signal.aborted) return
          atlasEnv.renderer.setPhase('live')
          settledRendererRef.current = atlasEnv.renderer
          setCanvasReady(true)
        }
        setAtlasError(null)
        setPeak(best ? { key: shaderKey, latitude: best.latitude, longitude: best.longitude } : null)
      } catch (err) {
        if (signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        atlasEnv.renderer.setPhase('live')
        setAtlasError(err instanceof Error ? err.message : String(err))
      }
    })()
    return () => controller.abort()
  }, [atlasEnv, activeShader, shaderKey, settledRendererRef, setCanvasReady, setAtlasError])
  return peak
}

function AtlasHeader({
  activeSite,
  siteId,
  setSiteId,
}: {
  activeSite: (typeof SITES)[number]
  siteId: SiteId
  setSiteId: (site: SiteId) => void
}) {
  return (
    <header className="atlas-header">
      <Tabs.Root
        value={siteId}
        orientation="vertical"
        onValueChange={value => {
          if (value === 'jezero' || value === 'apollo' || value === 'tycho') setSiteId(value)
        }}
      >
        <Tabs.List className="atlas-site-nav" aria-label="Planetary comparison sites">
          {SITES.map(site => (
            <Tabs.Tab key={site.id} value={site.id} className="atlas-site-btn">
              <span className="atlas-site-label">{site.label}</span>
              <span className="atlas-site-body">{site.body}</span>
            </Tabs.Tab>
          ))}
          <Tabs.Indicator className="ed-tab-rail-indicator" />
        </Tabs.List>
      </Tabs.Root>

      <EdTooltip label={`${activeSite.body} source coordinates`}>
        <p className="atlas-origin">
          <Compass className="ed-icon" size={14} strokeWidth={1.75} aria-hidden="true" />
          <CoordFlow lat={activeSite.lat} lon={activeSite.lon} />
        </p>
      </EdTooltip>

      <AnimatePresence mode="wait" initial={false}>
        <m.div
          key={activeSite.id}
          className="atlas-narrative"
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
        >
          <h3 className="atlas-question">{activeSite.question}</h3>
          <p className="atlas-subline">{activeSite.subline}</p>
        </m.div>
      </AnimatePresence>
    </header>
  )
}

function AtlasCriteria({
  siteId,
  jezeroBasin,
  jezeroArid,
  apolloBare,
  tychoProminence,
  setJezeroBasin,
  setJezeroArid,
  setApolloBare,
  setTychoProminence,
}: {
  siteId: SiteId
  jezeroBasin: boolean
  jezeroArid: boolean
  apolloBare: boolean
  tychoProminence: boolean
  setJezeroBasin: (active: boolean) => void
  setJezeroArid: (active: boolean) => void
  setApolloBare: (active: boolean) => void
  setTychoProminence: (active: boolean) => void
}) {
  return (
    <div className="atlas-toggles" role="group" aria-label="Comparison criteria">
      {siteId === 'jezero' && (
        <>
          <TogglePair
            label="Scope"
            active={jezeroBasin}
            firstValue={false}
            firstLabel="5 km local"
            secondLabel="21 km basin"
            onChange={setJezeroBasin}
          />
          <TogglePair
            label="Climate"
            active={jezeroArid}
            firstValue={true}
            firstLabel="Dry & bare"
            secondLabel="Any climate"
            onChange={setJezeroArid}
          />
        </>
      )}

      {siteId === 'apollo' && (
        <TogglePair
          label="Ground"
          active={apolloBare}
          firstValue={true}
          firstLabel="Bare ground"
          secondLabel="Any cover"
          onChange={setApolloBare}
        />
      )}

      {siteId === 'tycho' && (
        <TogglePair
          label="Relief"
          active={tychoProminence}
          firstValue={true}
          firstLabel="Full prominence"
          secondLabel="Steepness only"
          onChange={setTychoProminence}
        />
      )}
    </div>
  )
}

function AtlasFigure({
  canvasRef,
  canvasReady,
  activeSite,
  activeShader,
  showCode,
  setShowCode,
}: {
  canvasRef: React.RefObject<HTMLCanvasElement | null>
  canvasReady: boolean
  activeSite: (typeof SITES)[number]
  activeShader: SiteShaderRule
  showCode: boolean
  setShowCode: (show: boolean) => void
}) {
  const codeLines = activeShader.source.trim().split('\n')
  return (
    <Collapsible.Root className="atlas-figure" open={showCode} onOpenChange={setShowCode}>
      <div className="atlas-stage">
        <canvas
          ref={canvasRef}
          className="atlas-plane-canvas"
          data-ready={canvasReady ? 'true' : undefined}
          role="img"
          aria-label={`Equal Earth map highlighting terrestrial analogues for ${activeSite.label}.`}
        />
      </div>

      <div className="atlas-caption">
        <Collapsible.Trigger className="atlas-code-toggle">
          {showCode ? (
            <X className="atlas-code-toggle-mark" size={14} strokeWidth={1.8} aria-hidden="true" />
          ) : (
            <Code2 className="atlas-code-toggle-mark" size={15} strokeWidth={1.8} aria-hidden="true" />
          )}
          <span>{activeShader.filename}</span>
        </Collapsible.Trigger>
      </div>

      <Collapsible.Panel className="atlas-code-panel">
        <div className="atlas-code-drawer">
          <pre className="atlas-code-pre" aria-label={`${activeShader.filename} source`}>
            <code>
              {codeLines.map((line, idx) => (
                <span key={`${activeShader.filename}-${idx}`} className="atlas-code-line">
                  <span className="atlas-code-ln" aria-hidden="true">
                    {String(idx + 1).padStart(2, '0')}
                  </span>
                  <span className="atlas-code-src">{highlightWgslLine(line, idx)}</span>
                </span>
              ))}
            </code>
          </pre>
        </div>
      </Collapsible.Panel>
    </Collapsible.Root>
  )
}

export function AtlasSection({
  scrollerRef,
  assets,
  resources,
  onOpenWorkspace,
}: {
  scrollerRef: React.RefObject<HTMLElement | null>
  assets: WorkspaceAssets
  resources: EarthWorkspaceResources
  onOpenWorkspace: () => void
}) {
  const [siteId, setSiteId] = useState<SiteId>('jezero')
  const [jezeroBasin, setJezeroBasin] = useState(true)
  const [jezeroArid, setJezeroArid] = useState(true)
  const [apolloBare, setApolloBare] = useState(true)
  const [tychoProminence, setTychoProminence] = useState(true)
  const [showCode, setShowCode] = useState(false)
  const {
    sectionRef,
    canvasRef,
    atlasEnv,
    atlasError,
    setAtlasError,
    canvasReady,
    setCanvasReady,
    settledRendererRef,
  } = useAtlasRenderer(assets, resources, scrollerRef)

  const activeSite = SITES.find(s => s.id === siteId) ?? SITES[0]
  const activeShader = useMemo(
    () => buildSiteShader(siteId, { jezeroBasin, jezeroArid, apolloBare, tychoProminence }),
    [siteId, jezeroBasin, jezeroArid, apolloBare, tychoProminence],
  )
  const shaderKey = `${siteId}:${jezeroBasin}:${jezeroArid}:${apolloBare}:${tychoProminence}`
  const peak = useAtlasScore(atlasEnv, activeShader, shaderKey, settledRendererRef, setCanvasReady, setAtlasError)
  const peakPending = Boolean(peak && peak.key !== shaderKey)

  const handleLaunchClick = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return
    event.preventDefault()
    onOpenWorkspace()
  }

  return (
    <section ref={sectionRef} className="atlas-section ed-grid" aria-label="Live planetary analogue map">
      {/* Left rail · narrative, site index, live controls & readout (sticky beside the bleeding map) */}
      <div className="atlas-rail">
        <AtlasHeader activeSite={activeSite} siteId={siteId} setSiteId={setSiteId} />
        <div className="atlas-console">
          <AtlasCriteria
            siteId={siteId}
            jezeroBasin={jezeroBasin}
            jezeroArid={jezeroArid}
            apolloBare={apolloBare}
            tychoProminence={tychoProminence}
            setJezeroBasin={setJezeroBasin}
            setJezeroArid={setJezeroArid}
            setApolloBare={setApolloBare}
            setTychoProminence={setTychoProminence}
          />

          <EdTooltip label="Peak analogue on Earth">
            <div className="atlas-readout" aria-live="polite" aria-label="Peak match on Earth">
              <Crosshair className="ed-icon atlas-peak-icon" size={15} strokeWidth={1.75} aria-hidden="true" />
              {atlasError ? (
                <span className="atlas-peak" data-state="error" role="alert">
                  Scoring unavailable: {atlasError}
                </span>
              ) : peak ? (
                <span className="atlas-peak" data-stale={peakPending ? 'true' : undefined}>
                  <CoordFlow lat={peak.latitude} lon={peak.longitude} />
                </span>
              ) : (
                <span className="atlas-peak" data-state="pending">
                  Scoring…
                </span>
              )}
            </div>
          </EdTooltip>

          <a className="atlas-launch-link" href="/find" onClick={handleLaunchClick}>
            <span>Open in workspace</span>
            <ArrowUpRight className="atlas-launch-arrow" size={16} strokeWidth={1.8} aria-hidden="true" />
          </a>
        </div>
      </div>

      {/* Monumental Equal Earth plate · oversized and cropped by the right edge of the viewport */}
      <AtlasFigure
        canvasRef={canvasRef}
        canvasReady={canvasReady}
        activeSite={activeSite}
        activeShader={activeShader}
        showCode={showCode}
        setShowCode={setShowCode}
      />
    </section>
  )
}
