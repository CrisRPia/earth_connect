import { resolveScoreStyle } from './score-style.ts'
import { PostProcess } from './postprocess.ts'
import { createSolidTexture, createUniformBuffer, raceAbort } from './gpu.ts'
import { getSharedTerrainNormals } from './terrain-normals.ts'
import { type Vec3 } from './geometry.ts'
import { MISSING } from './world-grid.ts'
import { loadPreparedTerrain, type PreparedTerrain } from './terrain-loader.ts'
import { createScoreTextures, writeScoreLookup } from './computed-scores.ts'
import type { SolarScene } from '../workspace/solarScene.ts'
import { createSurfaceDevicePool } from './surface-device.ts'
import { EarthTileCache } from './earth-tiles.ts'
import type { SurfaceAssets, RendererSettings, SurfaceDeviceLease } from './surfaceTypes.ts'
import {
  getEarthQuadtree,
  getSurfaceCache,
  EARTH_SENTINEL2_ORBITAL_URL,
  loadSharedEarthTexture,
  loadSharedTerrainTexture,
  getSurfacePipelines,
  getSharedMeshGpu,
  tileCount,
} from './surfacePipelines.ts'
import type { SurfaceState } from './surfaceState.ts'

export class SurfaceResources {
  private deviceLease?: ReturnType<ReturnType<typeof createSurfaceDevicePool>>
  private deviceErrors?: AbortController
  private format: GPUTextureFormat = 'bgra8unorm'
  private layout!: GPUBindGroupLayout
  private earthTexture!: GPUTexture
  private earthOwned = true
  private earthImageUrl: string | null = null
  private earthImageSettled = false
  private earthReadyWaiters = new Set<() => void>()
  private terrainReadyWaiters = new Set<() => void>()
  private assets?: SurfaceAssets
  private unsubscribeEarthTiles?: () => void
  private terrainTexture!: GPUTexture
  private terrainOwned = true
  private terrainNormalsTexture!: GPUTexture
  private terrainNormalsOwned = true
  private terrainRequest = new AbortController()
  private preparedTerrain: PreparedTerrain<'rg32float'> | null = null
  private observer?: ResizeObserver

  private readonly acquireDevice: NonNullable<RendererSettings['acquireDevice']>
  private readonly transparent: boolean
  private readonly onDevice?: RendererSettings['onDevice']

  constructor(
    private readonly state: SurfaceState,
    settings: RendererSettings,
  ) {
    this.acquireDevice = settings.acquireDevice ?? createSurfaceDevicePool()
    this.transparent = settings.transparent ?? false
    this.onDevice = settings.onDevice
  }

  connect({ assets, loadTerrain, hero, initialOptions, initialPhase = 'live', initialProjection }: RendererSettings) {
    const canvas = this.state.canvas
    if (hero?.options) Object.assign(this.state.options, hero.options)
    if (initialOptions) Object.assign(this.state.options, initialOptions)
    this.state.phase = initialPhase
    this.state.style = resolveScoreStyle(null, this.state.options)
    if (initialProjection === 'plane') {
      this.state.options.morph = 0
      this.state.rotation = [0, 0, 0, 1]
      this.state.zoom = 1
      this.state.center = [0, 0, 0]
    }
    const context = canvas.getContext('webgpu')
    if (!context) throw new Error('Could not create the WebGPU surface.')
    this.state.context = context
    const { signal } = this.terrainRequest
    const assetError = (error: unknown) => {
      if (!signal.aborted) this.state.onError(error instanceof Error ? error : new Error(String(error)))
    }
    this.assets = assets
    const terrain = assets
      ? loadTerrain
        ? loadTerrain('textures/earth-terrain.bin', 'rg32float', s => assets('textures/earth-terrain.bin', s), signal)
        : assets('textures/earth-terrain.bin', signal).then(url => loadPreparedTerrain(url, 'rg32float', signal))
      : loadPreparedTerrain(`${import.meta.env.BASE_URL}textures/earth-terrain.bin`, 'rg32float', signal)
    // Skip decoding the 8K Blue Marble texture when the hero disables Earth imagery.
    if (!this.state.heroStage || this.state.options.imagery) this.requestEarthImage()
    void terrain
      .then(prepared => {
        if (this.state.destroyed) return
        this.state.terrain = prepared.terrain
        this.state.earthQuadtree = getEarthQuadtree(prepared.terrain)
        this.state.poleHeights = prepared.poles
        this.preparedTerrain = prepared
        if (!this.state.lost) this.uploadTerrain()
        this.state.loupe.syncPeakLoupeTarget()
        this.state.frameLoop.invalidate()
      })
      .catch(assetError)
    this.observer = new ResizeObserver(() => {
      if (this.state.lost || this.state.destroyed) return
      if (!canvas.clientWidth || !canvas.clientHeight) {
        this.state.post.suspend()
        this.state.cameraHistory = undefined
        canvas.width = canvas.height = 1
        return
      }
      this.state.frameLoop.invalidate()
    })
    this.observer.observe(canvas)
    if (!this.state.heroStage && !this.state.peakLoupe) this.state.input.connect()
    else if (this.state.heroStage) document.addEventListener('visibilitychange', this.onVisibilityChange)
    this.state.frameLoop.invalidate()
  }

  /** Load and dispatch Earth Score on this exact device. Device recovery replaces it. */
  get computeDevice(): GPUDevice | null {
    return this.state.lost || this.state.destroyed ? null : this.state.device
  }

  get solarScene(): SolarScene | undefined {
    return this.state.solar
  }

  waitForTerrainReady(signal?: AbortSignal): Promise<void> {
    if (this.state.terrainGpuReady) return Promise.resolve()
    let waiter!: () => void
    const pending = new Promise<void>(resolve => {
      waiter = resolve
      this.terrainReadyWaiters.add(resolve)
    })
    return raceAbort(pending, signal).finally(() => this.terrainReadyWaiters.delete(waiter))
  }

  waitForEarthReady(signal?: AbortSignal): Promise<void> {
    if (!this.state.earthImageRequested || this.state.earthReady || this.earthImageSettled) return Promise.resolve()
    let waiter!: () => void
    const pending = new Promise<void>(resolve => {
      waiter = resolve
      this.earthReadyWaiters.add(resolve)
    })
    return raceAbort(pending, signal).finally(() => this.earthReadyWaiters.delete(waiter))
  }

  private settleEarthReadyWaiters() {
    this.earthImageSettled = true
    for (const resolve of this.earthReadyWaiters) resolve()
    this.earthReadyWaiters.clear()
  }

  requestEarthImage() {
    if (this.state.earthImageRequested) return
    this.state.earthImageRequested = true
    this.earthImageSettled = false
    this.earthImageUrl = EARTH_SENTINEL2_ORBITAL_URL
    if (!this.state.destroyed && !this.state.lost) this.startEarthUpload(EARTH_SENTINEL2_ORBITAL_URL)
  }

  private onVisibilityChange = () => {
    if (
      !document.hidden &&
      this.state.heroStage?.animate &&
      this.state.phase === 'live' &&
      !this.state.heroPaused &&
      !this.state.destroyed &&
      !this.state.lost
    ) {
      this.state.frameLoop.invalidate(false)
    }
  }

  async initialize(restoreScores = false) {
    const lease = (this.deviceLease = this.acquireDevice())
    const { adapter, device } = await lease.ready
    if (this.state.destroyed || this.deviceLease !== lease) return
    const filterable = device.features.has('float32-filterable')
    this.writeAdapterTelemetry(adapter.info)
    this.state.device = device
    this.observeDeviceLoss(device, lease, restoreScores)
    this.format = navigator.gpu.getPreferredCanvasFormat()
    this.state.context.configure({
      device,
      format: this.format,
      alphaMode: this.transparent ? 'premultiplied' : 'opaque',
    })
    this.onDevice?.(device)
    this.state.bankSize = Math.min(512, device.limits.maxTextureArrayLayers)
    const banks = Math.ceil(tileCount / this.state.bankSize)
    const reverseDepth = Boolean(this.state.solarSettings)
    const enableEarthTiles = !this.state.heroStage && !this.state.peakLoupe
    const post = new PostProcess(device, this.format, this.transparent, reverseDepth)
    this.state.post = post
    const [pipelines, solar] = await Promise.all([
      getSurfacePipelines(device, banks, this.state.bankSize, filterable, reverseDepth, enableEarthTiles),
      this.createSolarScene(device),
      post.initialize(),
    ])
    if (this.state.destroyed || this.state.device !== device) {
      solar?.destroy()
      return
    }
    this.layout = pipelines.layout
    this.state.pipelines = pipelines
    if (solar) {
      this.state.solar = solar
      this.state.solarCamera = solar.camera
    }
    const sunlight = this.state.solar?.sunlight('earth') as Vec3 | undefined
    if (this.state.destroyed || this.state.device !== device) return
    this.createSurfaceResources(device, banks, enableEarthTiles)
    this.writeDeviceTelemetry(sunlight, filterable)
    this.bindResources()
    this.finishInitialization(restoreScores)
  }

  private finishInitialization(restoreScores: boolean) {
    this.state.lost = false
    if (this.state.terrain) this.uploadTerrain()
    if (this.earthImageUrl) this.startEarthUpload(this.earthImageUrl)
    this.state.canvas.dispatchEvent(new Event('computedevicechange'))
    if (!this.state.heroStage && !this.state.peakLoupe) this.state.canvas.classList.add('custom-cursor')
    if (restoreScores && !this.state.distribution) {
      this.state.onStatus('WebGPU recovered. Run the live query again to restore the score map.')
    }
    this.state.frameLoop.invalidate()
  }

  private writeAdapterTelemetry(adapterInfo: GPUAdapterInfo) {
    this.state.telemetry.set(
      'adapter',
      [adapterInfo?.vendor, adapterInfo?.architecture, adapterInfo?.device, adapterInfo?.description]
        .filter(Boolean)
        .join(' · '),
    )
  }

  private observeDeviceLoss(device: GPUDevice, lease: NonNullable<SurfaceDeviceLease>, restoreScores: boolean) {
    const deviceErrors = (this.deviceErrors = new AbortController())
    device.addEventListener(
      'uncapturederror',
      event => {
        if (!this.state.destroyed && this.state.device === device)
          this.state.onError(new Error(`WebGPU: ${event.error.message}`))
      },
      { signal: deviceErrors.signal },
    )
    lease.onLost(info => {
      if (this.state.destroyed || this.state.device !== device) return
      deviceErrors.abort()
      lease.release()
      this.state.lost = true
      this.state.pendingComputed?.abort(new Error(`The WebGPU device was reset: ${info.message || info.reason}`))
      this.state.telemetry.setBoolean('ready', false)
      this.state.telemetry.delete('frameSource')
      this.state.canvas.classList.remove('custom-cursor')
      this.state.frameLoop.cancelFrame()
      this.releaseGpuResources()
      const hadComputedScores = Boolean(this.state.computed)
      if (hadComputedScores) this.state.scores.clearComputedScores()
      this.state.canvas.dispatchEvent(new Event('computedevicechange'))
      void this.initialize(hadComputedScores || restoreScores).catch(error => {
        if (!this.state.destroyed) this.state.onError(error instanceof Error ? error : new Error(String(error)))
      })
    })
  }

  private createSolarScene(device: GPUDevice) {
    const { solarSettings, heroStage, solarCamera, sun, onError } = this.state
    return solarSettings
      ? solarSettings.createScene({
          device,
          date: new Date(sun.timestamp),
          invalidate: () => this.state.frameLoop.invalidate(),
          onError,
          camera: solarCamera,
          assetUrl: solarSettings.assetUrl,
          terrainLoader: solarSettings.loadTerrain,
          options: heroStage
            ? { bodies: heroStage.bodies, eagerTerrain: true, albedoMaxWidths: { moon: 4096, mars: 4096 } }
            : undefined,
        })
      : Promise.resolve(undefined)
  }

  private createSurfaceResources(device: GPUDevice, banks: number, enableEarthTiles: boolean) {
    const uniformBytes = this.state.uniformValues.byteLength
    this.state.uniformBuffer = createUniformBuffer(device, 'Surface parameters', uniformBytes)
    this.state.loupeUniform = createUniformBuffer(device, 'Optical loupe surface parameters', uniformBytes)
    this.state.patchInstanceBuffer = device.createBuffer({
      label: 'Earth quadtree patch instances',
      size: this.state.patchInstances.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.state.loupePatchInstanceBuffer = device.createBuffer({
      label: 'Earth loupe quadtree patch instances',
      size: this.state.loupePatchInstances.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.state.meshGpu = getSharedMeshGpu(device)
    this.state.scoreMap = createScoreTextures(device, this.state.bankSize, banks, 0)
    writeScoreLookup(device, this.state.scoreMap, new Uint16Array(36 * 18).fill(MISSING))
    this.earthTexture = createSolidTexture(
      device,
      'Earth imagery placeholder',
      'rgba8unorm-srgb',
      new Uint8Array([18, 30, 42, 255]),
    )
    this.earthOwned = true
    const surfaceDeviceCache = getSurfaceCache(device)
    const earthTiles = (surfaceDeviceCache.earthTiles ??= new EarthTileCache(device))
    this.state.earthTiles = earthTiles
    earthTiles.attachPacks()
    if (enableEarthTiles) earthTiles.preallocateGpuPool()
    this.unsubscribeEarthTiles = earthTiles.subscribe(
      () => {
        if (!this.state.destroyed && !this.state.lost) this.state.frameLoop.invalidate(false)
      },
      () => {
        if (!this.state.destroyed && !this.state.lost) {
          this.bindResources()
          this.state.frameLoop.invalidate(false)
        }
      },
    )
    this.terrainTexture = createSolidTexture(device, 'Terrain placeholder', 'rg32float', new Float32Array([0, 32]))
    this.terrainOwned = true
    this.terrainNormalsTexture = createSolidTexture(
      device,
      'Terrain normals placeholder',
      'rgba8unorm',
      new Uint8Array([128, 128, 255, 128]),
    )
    this.terrainNormalsOwned = true
  }

  private writeDeviceTelemetry(sunlight: Vec3 | undefined, filterable: boolean) {
    this.state.telemetry.set('sunTime', this.state.sun.timestamp)
    this.state.telemetry.set(
      'sunLatitude',
      (sunlight ? (Math.asin(sunlight[1]) * 180) / Math.PI : this.state.sun.latitude).toFixed(6),
    )
    this.state.telemetry.set(
      'sunLongitude',
      (sunlight ? (Math.atan2(sunlight[0], sunlight[2]) * 180) / Math.PI : this.state.sun.longitude).toFixed(6),
    )
    this.state.telemetry.set('backend', 'webgpu')
    this.state.telemetry.set('hdr', 'float16')
    this.state.telemetry.set('terrainPrecision', 'float32')
    this.state.telemetry.set('terrainFiltering', filterable ? 'hardware' : 'shader')
  }

  bindResources() {
    const map = this.state.scoreMap
    const tiles = this.state.earthTiles
    if (!this.state.uniformBuffer || !map || !tiles) return
    const banks = map.banks.length
    const sharedEntries: GPUBindGroupEntry[] = [
      { binding: 1, resource: map.lookup.createView() },
      { binding: 2, resource: this.earthTexture.createView() },
      { binding: 3, resource: this.terrainTexture.createView() },
      { binding: 4, resource: this.state.meshGpu.geographicSampler },
      { binding: 5, resource: this.terrainNormalsTexture.createView() },
      ...map.banks.map((texture, i) => ({
        binding: 6 + i,
        resource: texture.createView({ dimension: '2d-array' }),
      })),
      { binding: 6 + banks, resource: tiles.pageTexture.createView() },
      { binding: 7 + banks, resource: tiles.poolTexture.createView({ dimension: '2d-array' }) },
      { binding: 8 + banks, resource: tiles.sampler },
      { binding: 9 + banks, resource: tiles.normalPoolTexture.createView({ dimension: '2d-array' }) },
      { binding: 10 + banks, resource: { buffer: tiles.slotFadeBuffer } },
    ]
    const bind = (buffer: GPUBuffer) =>
      this.state.device.createBindGroup({
        label: 'Earth surface bindings',
        layout: this.layout,
        entries: [{ binding: 0, resource: { buffer } }, ...sharedEntries],
      })
    this.state.bindings = bind(this.state.uniformBuffer)
    this.state.loupeBindings = bind(this.state.loupeUniform)
  }

  private uploadTerrain() {
    const device = this.state.device
    const terrain = this.state.terrain
    if (!terrain) return
    const { signal } = this.terrainRequest
    void loadSharedTerrainTexture(device, terrain, this.preparedTerrain, signal)
      .then(async texture => {
        const normals = await raceAbort(getSharedTerrainNormals(device, texture), signal)
        if (this.state.destroyed || this.state.lost || this.state.device !== device || this.state.terrain !== terrain)
          return
        if (this.preparedTerrain) this.preparedTerrain.levels = null
        if (this.terrainOwned) this.terrainTexture.destroy()
        if (this.terrainNormalsOwned) this.terrainNormalsTexture.destroy()
        this.terrainTexture = texture
        this.terrainOwned = false
        this.terrainNormalsTexture = normals
        this.terrainNormalsOwned = false
        this.state.terrainGpuReady = true
        this.state.heroBackdrop = null
        this.bindResources()
        this.state.telemetry.setBoolean('terrainReady', true)
        for (const resolve of this.terrainReadyWaiters) resolve()
        this.terrainReadyWaiters.clear()
        this.state.frameLoop.invalidate()
      })
      .catch(error => {
        if (
          !this.state.destroyed &&
          !this.state.lost &&
          !signal.aborted &&
          this.state.device === device &&
          !getSurfaceCache(device).controller.signal.aborted
        ) {
          this.state.onError(error instanceof Error ? error : new Error(String(error)))
        }
      })
  }

  private startEarthUpload(url: string) {
    const device = this.state.device
    const { signal } = this.terrainRequest
    void loadSharedEarthTexture(device, url, signal, this.state.heroStage ? 2048 : undefined)
      .then(texture => {
        if (this.state.destroyed || this.state.lost || this.state.device !== device || this.earthImageUrl !== url)
          return
        if (this.earthOwned) this.earthTexture.destroy()
        this.earthTexture = texture
        this.earthOwned = false
        this.state.earthReady = true
        this.bindResources()
        this.state.telemetry.setBoolean('earthReady', true)
        this.settleEarthReadyWaiters()
        this.state.frameLoop.invalidate(false)
      })
      .catch(error => {
        if (
          this.state.destroyed ||
          this.state.lost ||
          signal.aborted ||
          this.state.device !== device ||
          getSurfaceCache(device).controller.signal.aborted
        ) {
          return
        }
        if (url === EARTH_SENTINEL2_ORBITAL_URL && !this.assets) {
          const fallbackUrl = `${import.meta.env.BASE_URL}textures/earth-blue-marble.jpg`
          this.earthImageUrl = fallbackUrl
          this.startEarthUpload(fallbackUrl)
          return
        }
        this.settleEarthReadyWaiters()
        this.state.onError(error instanceof Error ? error : new Error(String(error)))
      })
  }

  retrySolarTerrain() {
    this.state.solar?.loadTerrain()
  }

  private releaseGpuResources() {
    this.state.cameraHistory = undefined
    this.state.lockedLoupe = null
    this.state.peakLoupeState = null
    if (this.state.hasSolarLabels) this.state.canvas.dispatchEvent(new CustomEvent('solarlabels', { detail: [] }))
    this.state.hasSolarLabels = false
    this.state.solar?.releasePlanetTileView(this.state)
    this.state.solar?.destroy()
    this.state.solar = undefined
    if (this.earthOwned) this.earthTexture?.destroy()
    if (this.terrainOwned) this.terrainTexture?.destroy()
    if (this.terrainNormalsOwned) this.terrainNormalsTexture?.destroy()
    this.unsubscribeEarthTiles?.()
    this.unsubscribeEarthTiles = undefined
    this.state.earthTiles?.releaseView(this.state)
    this.state.earthTiles = undefined
    this.earthOwned = this.terrainOwned = this.terrainNormalsOwned = false
    this.earthImageSettled = false
    this.state.earthReady = false
    this.state.terrainGpuReady = false
    this.state.scores.releaseScoreMaps()
    this.state.uniformBuffer?.destroy()
    this.state.loupeUniform?.destroy()
    this.state.patchInstanceBuffer?.destroy()
    this.state.loupePatchInstanceBuffer?.destroy()
    this.state.heroBackdrop = null
    this.state.tilesFading = false
    this.state.display.releaseResources()
    this.state.post?.destroy()
    this.state.pipelines = null
  }

  destroy() {
    if (this.state.destroyed) return
    this.state.destroyed = true
    this.state.canvas.dispatchEvent(new Event('computedevicechange'))
    this.terrainRequest.abort()
    this.state.pendingComputed?.abort()
    this.state.computed = null
    this.preparedTerrain = null
    this.state.frameLoop.cancelFrame()
    this.observer?.disconnect()
    this.state.input.disconnect()
    document.removeEventListener('visibilitychange', this.onVisibilityChange)
    this.state.canvas.classList.remove('custom-cursor')
    this.releaseGpuResources()
    this.state.context.unconfigure()
    this.deviceErrors?.abort()
    this.deviceLease?.release()
  }
}
