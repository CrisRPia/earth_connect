import { createUniformBuffer } from '../shader-test/gpu.ts'
import type { Vec3 } from '../shader-test/geometry.ts'
import { CUBE_INSTANCE_FLOATS, MAX_PATCH_INSTANCES, type PlanetPatchSelectArgs } from '../shader-test/quadtreeLod.ts'
import type { ReadonlyVec3 } from '../shader-test/vec3.ts'
import { ANNOTATION_VIEW_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import type { TerrainLoader } from './earthWorkspaceResources.ts'
import { getPlanetCache, loadPlanetAssets, type SharedBodyTerrain } from './planetTerrainAssets.ts'
import { PLANET_TERRAIN_SETTINGS as settings, type TerrainBody } from './planetTerrainMesh.ts'
import { getPlanetPipelines, type PlanetPipelines } from './planetTerrainPipelines.ts'
import {
  createPlanetTerrainParameters,
  writePlanetAnnotationUniform,
  writePlanetSurfaceUniform,
  writePlanetViewUniform,
  type PlanetTerrainAnnotationArgs,
  type PlanetTerrainDrawArgs,
} from './planetTerrainUniforms.ts'
import { PlanetTileCache, type PlanetTileView } from './planetTiles.ts'
import type { WorkspaceAssets } from './workspaceAssets.ts'

type PlanetTerrainCreateArgs = {
  device: GPUDevice
  signal: AbortSignal
  assetUrl: WorkspaceAssets['url']
  loadTerrain?: TerrainLoader
  onTileUpdate?: () => void
  albedoMaxWidths?: Partial<Record<TerrainBody, number>>
  priorityBody?: TerrainBody
  onRendererReady?: (renderer: PlanetTerrainRenderer) => void
}

type PatchViewport = { matrix: Float32Array; width?: number; height?: number }

type GpuTerrainView = {
  parameters: Float32Array<ArrayBuffer>
  uniform: GPUBuffer
  bindGroup: GPUBindGroup
  patchInstances: Float32Array<ArrayBuffer>
  patchInstanceBuffer: GPUBuffer
}

type GpuTerrain = {
  shared: SharedBodyTerrain
  albedo: GPUTexture
  albedoSampler: GPUSampler
  main: GpuTerrainView
  loupe: GpuTerrainView
  annotationUniform: GPUBuffer
  annotationBindGroup: GPUBindGroup
  smallAnnotationParameters: Float32Array<ArrayBuffer>
  smallAnnotationUniform: GPUBuffer
  smallAnnotationBindGroup: GPUBindGroup
  lastPatchMatrix: Float32Array
  fallbackEye: Vec3
  lastPatchEye: [number, number, number]
  lastPatchWidth: number
  lastPatchHeight: number
  lastPatchReliefFade: number
  lastPatchCount: number
}

function drawPatches(pass: GPURenderPassEncoder, shared: SharedBodyTerrain, instances: GPUBuffer, count: number) {
  const { vertexBuffer, indexBuffer, indexCount } = shared.patchMesh
  pass.setVertexBuffer(0, vertexBuffer)
  pass.setVertexBuffer(1, instances)
  pass.setIndexBuffer(indexBuffer, 'uint16')
  pass.drawIndexed(indexCount, count)
}

async function loadPlanetBodies(
  bodies: readonly TerrainBody[],
  loadBody: (body: TerrainBody) => Promise<void>,
  renderer: PlanetTerrainRenderer,
  signal: AbortSignal,
  concurrent: boolean,
) {
  let firstError: unknown
  if (concurrent) {
    // Downscaled hero albedos fit easily in RAM. Isolate failures per body.
    const results = await Promise.allSettled(bodies.map(loadBody))
    signal.throwIfAborted()
    firstError = results.find((result): result is PromiseRejectedResult => result.status === 'rejected')?.reason
  } else {
    // Full 8K workspace albedos load in priority order so the first body renders immediately.
    for (const body of bodies) {
      try {
        await loadBody(body)
      } catch (error) {
        if (signal.aborted) throw error
        firstError ??= error
      }
    }
  }
  if (renderer.readyBodyCount === 0) throw firstError ?? new Error('Could not load planetary terrain.')
}

export class PlanetTerrainRenderer {
  private readonly bodies = new Map<TerrainBody, GpuTerrain>()
  private destroyed = false
  private readonly device: GPUDevice
  private readonly pipelines: PlanetPipelines
  private readonly bindLayout: GPUBindGroupLayout
  private readonly annotationLayout: GPUBindGroupLayout
  private readonly smallAnnotationLayout: GPUBindGroupLayout
  private readonly pipeline: GPURenderPipeline
  private readonly tiles: PlanetTileCache
  private readonly unsubscribeTiles: () => void
  private readonly annotationScratch = new Float32Array(ANNOTATION_VIEW_LAYOUT.floatSize)
  private readonly patchView: PlanetPatchSelectArgs = {
    matrix: new Float32Array(16),
    eyeKm: [0, 0, 0],
    width: 0,
    height: 0,
    relief: 0,
    reliefFade: 1,
    targetErrorPx: 0.75,
  }

  private constructor(
    device: GPUDevice,
    pipelines: PlanetPipelines,
    tiles: PlanetTileCache,
    onTileUpdate?: () => void,
  ) {
    this.device = device
    this.pipelines = pipelines
    this.bindLayout = pipelines.layout
    this.annotationLayout = pipelines.annotationLayout
    this.smallAnnotationLayout = pipelines.smallAnnotationLayout
    this.pipeline = pipelines.surface
    this.tiles = tiles
    this.unsubscribeTiles = tiles.subscribe(
      () => onTileUpdate?.(),
      () => {
        this.rebindAll()
        onTileUpdate?.()
      },
    )
  }

  static async create(args: PlanetTerrainCreateArgs): Promise<PlanetTerrainRenderer> {
    const { device, signal, assetUrl, loadTerrain, albedoMaxWidths, onTileUpdate, priorityBody, onRendererReady } = args
    const source = { device, signal, assetUrl, loadTerrain, albedoMaxWidths }
    const bodies: TerrainBody[] = priorityBody === 'mars' ? ['mars', 'moon'] : ['moon', 'mars']
    const pipelines = await getPlanetPipelines(device)
    signal.throwIfAborted()
    const cache = getPlanetCache(device)
    const tiles = (cache.planetTiles ??= new PlanetTileCache(device))
    tiles.attachPacks()
    const renderer = new PlanetTerrainRenderer(device, pipelines, tiles, onTileUpdate)
    onRendererReady?.(renderer)
    try {
      const loadBody = async (body: TerrainBody) => {
        const { shared, albedo } = await loadPlanetAssets(body, source)
        signal.throwIfAborted()
        renderer.attach(body, shared, albedo)
        onTileUpdate?.()
      }
      await loadPlanetBodies(bodies, loadBody, renderer, signal, Boolean(albedoMaxWidths))
      return renderer
    } catch (error) {
      renderer.destroy()
      throw error
    }
  }

  private createBodyBindGroup(
    body: TerrainBody,
    uniform: GPUBuffer,
    shared: SharedBodyTerrain,
    albedo: GPUTexture,
    albedoSampler: GPUSampler,
  ) {
    return this.device.createBindGroup({
      layout: this.bindLayout,
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: shared.heights.createView() },
        { binding: 2, resource: shared.sampler },
        { binding: 3, resource: albedo.createView() },
        { binding: 4, resource: albedoSampler },
        { binding: 5, resource: this.tiles.pageTexture(body).createView() },
        { binding: 6, resource: this.tiles.poolTexture.createView({ dimension: '2d-array' }) },
        { binding: 7, resource: this.tiles.sampler },
        { binding: 8, resource: { buffer: this.tiles.slotFadeBuffer } },
      ],
    })
  }

  get tileRevision() {
    return this.tiles.revision
  }

  private rebindAll() {
    if (this.destroyed) return
    for (const [body, { main, loupe, shared, albedo, albedoSampler }] of this.bodies) {
      for (const view of [main, loupe]) {
        view.bindGroup = this.createBodyBindGroup(body, view.uniform, shared, albedo, albedoSampler)
      }
    }
  }

  private createBodyView(
    label: string,
    body: TerrainBody,
    shared: SharedBodyTerrain,
    albedo: GPUTexture,
    albedoSampler: GPUSampler,
  ): GpuTerrainView {
    const parameters = createPlanetTerrainParameters(body, shared.radius)
    const uniform = createUniformBuffer(this.device, `${label} terrain parameters`, parameters.byteLength)
    const bindGroup = this.createBodyBindGroup(body, uniform, shared, albedo, albedoSampler)
    const patchInstances = new Float32Array(MAX_PATCH_INSTANCES * CUBE_INSTANCE_FLOATS)
    const patchInstanceBuffer = this.device.createBuffer({
      label: `${label} quadtree patch instances`,
      size: patchInstances.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    return { parameters, uniform, bindGroup, patchInstances, patchInstanceBuffer }
  }

  private attach(body: TerrainBody, shared: SharedBodyTerrain, albedo: GPUTexture) {
    if (this.destroyed) return
    const device = this.device
    const cache = getPlanetCache(device)
    const albedoSampler = (cache.albedoSampler ??= device.createSampler({
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 16,
    }))
    const main = this.createBodyView(body, body, shared, albedo, albedoSampler)
    const loupe = this.createBodyView(`${body} loupe`, body, shared, albedo, albedoSampler)
    const annotationUniform = createUniformBuffer(device, `${body} annotation camera`, ANNOTATION_VIEW_LAYOUT.byteSize)
    const annotationBindGroup = device.createBindGroup({
      layout: this.annotationLayout,
      entries: [
        { binding: 0, resource: { buffer: annotationUniform } },
        { binding: 1, resource: shared.heights.createView() },
        { binding: 2, resource: shared.sampler },
      ],
    })
    const smallAnnotationParameters = new Float32Array(main.parameters)
    const smallAnnotationUniform = createUniformBuffer(
      device,
      `${body} small annotation parameters`,
      smallAnnotationParameters.byteLength,
    )
    const smallAnnotationBindGroup = device.createBindGroup({
      layout: this.smallAnnotationLayout,
      entries: [{ binding: 0, resource: { buffer: smallAnnotationUniform } }],
    })
    this.bodies.set(body, {
      shared,
      albedo,
      albedoSampler,
      main,
      loupe,
      annotationUniform,
      annotationBindGroup,
      smallAnnotationParameters,
      smallAnnotationUniform,
      smallAnnotationBindGroup,
      lastPatchMatrix: new Float32Array(16),
      fallbackEye: [0, 0, shared.radius * 4],
      lastPatchEye: [NaN, NaN, NaN],
      lastPatchWidth: -1,
      lastPatchHeight: -1,
      lastPatchReliefFade: -1,
      lastPatchCount: 0,
    })
  }

  get readyBodyCount() {
    return this.bodies.size
  }

  pauseTilesForFlight() {
    this.tiles.pauseForFlight()
  }

  releaseTileView(viewId: unknown) {
    this.tiles.releaseView(viewId)
  }

  updateTileFades(now: number): boolean {
    return this.tiles.updateFades(now)
  }

  updateTiles(body: TerrainBody, view: PlanetTileView, viewId?: unknown) {
    const data = this.bodies.get(body)
    if (!data) return
    this.tiles.updateView(body, view, data.shared.radius * 1000, viewId)
  }

  tileStatus() {
    const parts: string[] = []
    for (const body of ['moon', 'mars'] as const) {
      if (this.tiles.hasIndex(body)) {
        parts.push(`${body}:${this.tiles.residentCount(body)}/${this.tiles.indexedCount(body)}`)
      }
    }
    return parts.join(' ')
  }

  hasBody(body: TerrainBody) {
    return this.bodies.has(body)
  }

  getPickingMesh(body: TerrainBody) {
    return this.bodies.get(body)?.shared.getMesh()
  }

  positionAt(body: TerrainBody, longitude: number, latitude: number): Vec3 | null {
    return this.bodies.get(body)?.shared.positionAt(longitude, latitude) ?? null
  }

  private prepareMainPatches(
    data: GpuTerrain,
    body: TerrainBody,
    view: PatchViewport,
    eyeKm: ReadonlyVec3,
    reliefFade: number,
  ) {
    const { matrix, width = 1024, height = 1024 } = view
    let same =
      data.lastPatchWidth === width &&
      data.lastPatchHeight === height &&
      data.lastPatchReliefFade === reliefFade &&
      data.lastPatchEye[0] === eyeKm[0] &&
      data.lastPatchEye[1] === eyeKm[1] &&
      data.lastPatchEye[2] === eyeKm[2]
    if (same) {
      for (let i = 0; i < 16; i++) {
        if (data.lastPatchMatrix[i] !== matrix[i]) {
          same = false
          break
        }
      }
    }
    if (same) return data.lastPatchCount

    this.setPatchView(view, eyeKm, settings[body].relief, reliefFade)
    const patchCount = data.shared.quadtree.selectPatches(data.main.patchInstances, this.patchView)
    if (patchCount > 0) this.uploadPatchInstances(data.main, patchCount)
    data.lastPatchMatrix.set(matrix)
    data.lastPatchEye[0] = eyeKm[0]
    data.lastPatchEye[1] = eyeKm[1]
    data.lastPatchEye[2] = eyeKm[2]
    data.lastPatchWidth = width
    data.lastPatchHeight = height
    data.lastPatchReliefFade = reliefFade
    data.lastPatchCount = patchCount
    return patchCount
  }

  private uploadPatchInstances({ patchInstanceBuffer, patchInstances }: GpuTerrainView, count: number) {
    this.device.queue.writeBuffer(patchInstanceBuffer, 0, patchInstances, 0, count * CUBE_INSTANCE_FLOATS)
  }

  private setPatchView(
    { matrix, width = 1024, height = 1024 }: PatchViewport,
    eyeKm: ReadonlyVec3,
    relief: number,
    reliefFade: number,
  ) {
    const view = this.patchView
    view.matrix = matrix
    view.width = width
    view.height = height
    view.eyeKm = eyeKm
    view.relief = relief
    view.reliefFade = reliefFade
  }

  drawAnnotation(pass: GPURenderPassEncoder, body: TerrainBody, args: PlanetTerrainAnnotationArgs) {
    const data = this.bodies.get(body)
    if (!data) return
    const { matrix, reliefFade = 1, isSmall, smallView, eye } = args
    if (isSmall && smallView) {
      const { smallAnnotationParameters, smallAnnotationUniform, smallAnnotationBindGroup } = data
      writePlanetViewUniform(smallAnnotationParameters, args)
      this.device.queue.writeBuffer(smallAnnotationUniform, 0, smallAnnotationParameters)
      pass.setPipeline(this.pipelines.getAnnotationSmall())
      pass.setBindGroup(0, smallAnnotationBindGroup)
      pass.draw(6)
      return
    }
    const { shared, annotationUniform, annotationBindGroup, main } = data
    const patchCount = this.prepareMainPatches(data, body, args, eye ?? data.fallbackEye, reliefFade)
    if (!patchCount) return
    writePlanetAnnotationUniform(this.annotationScratch, body, matrix, shared.radius, reliefFade)
    this.device.queue.writeBuffer(annotationUniform, 0, this.annotationScratch)
    pass.setPipeline(this.pipelines.getAnnotation())
    pass.setBindGroup(0, annotationBindGroup)
    drawPatches(pass, shared, main.patchInstanceBuffer, patchCount)
  }

  draw(pass: GPURenderPassEncoder, body: TerrainBody, args: PlanetTerrainDrawArgs) {
    const data = this.bodies.get(body)
    if (!data) return
    const { parameters, uniform, bindGroup, patchInstanceBuffer } = data.main
    const { eye, isSmall, reliefFade = 1, tileFade = 1 } = args
    writePlanetSurfaceUniform(parameters, args, this.tiles.ready(body) ? tileFade : 0)
    this.device.queue.writeBuffer(uniform, 0, parameters)
    if (isSmall) {
      pass.setPipeline(this.pipelines.getSurfaceSmall())
      pass.setBindGroup(0, bindGroup)
      pass.draw(6)
      return
    }
    const patchCount = this.prepareMainPatches(data, body, args, eye, reliefFade)
    if (!patchCount) return
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, bindGroup)
    drawPatches(pass, data.shared, patchInstanceBuffer, patchCount)
  }

  drawLoupe(pass: GPURenderPassEncoder, body: TerrainBody, args: PlanetTerrainDrawArgs) {
    const data = this.bodies.get(body)
    if (!data) return
    const { shared, loupe } = data
    this.setPatchView(args, args.eye, settings[body].relief, 1)
    const patchCount = shared.quadtree.selectPatches(loupe.patchInstances, this.patchView)
    if (!patchCount) return
    writePlanetSurfaceUniform(loupe.parameters, args, Number(this.tiles.ready(body)))
    this.device.queue.writeBuffer(loupe.uniform, 0, loupe.parameters)
    this.uploadPatchInstances(loupe, patchCount)
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, loupe.bindGroup)
    drawPatches(pass, shared, loupe.patchInstanceBuffer, patchCount)
  }

  destroy() {
    this.destroyed = true
    this.unsubscribeTiles()
    for (const { main, loupe, annotationUniform, smallAnnotationUniform } of this.bodies.values()) {
      for (const view of [main, loupe]) {
        view.uniform.destroy()
        view.patchInstanceBuffer.destroy()
      }
      annotationUniform.destroy()
      smallAnnotationUniform.destroy()
    }
    this.bodies.clear()
  }
}
