import type { Vec3 } from '../shader-test/geometry.ts'
import { CUBE_INSTANCE_FLOATS, MAX_PATCH_INSTANCES, type PlanetPatchSelectArgs } from '../shader-test/quadtreeLod.ts'
import type { ReadonlyVec3 } from '../shader-test/vec3.ts'
import { ANNOTATION_VIEW_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import type { TerrainLoader } from './earthWorkspaceResources.ts'
import { getPlanetCache, loadPlanetAssets, sharedPatchMesh, type SharedBodyTerrain } from './planetTerrainAssets.ts'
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

export {
  buildPlanetPickingMesh,
  buildPlanetTerrain,
  type PlanetPickingMesh,
  type PlanetTerrain,
  type TerrainBody,
} from './planetTerrainMesh.ts'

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

type GpuTerrain = {
  shared: SharedBodyTerrain
  albedo: GPUTexture
  albedoSampler: GPUSampler
  parameters: Float32Array<ArrayBuffer>
  uniform: GPUBuffer
  bindGroup: GPUBindGroup
  loupeParameters: Float32Array<ArrayBuffer>
  loupeUniform: GPUBuffer
  loupeBindGroup: GPUBindGroup
  annotationUniform: GPUBuffer
  annotationBindGroup: GPUBindGroup
  smallAnnotationParameters: Float32Array<ArrayBuffer>
  smallAnnotationUniform: GPUBuffer
  smallAnnotationBindGroup: GPUBindGroup
  patchInstances: Float32Array<ArrayBuffer>
  patchInstanceBuffer: GPUBuffer
  lastPatchMatrix: Float32Array
  fallbackEye: Vec3
  lastPatchEye: [number, number, number]
  lastPatchWidth: number
  lastPatchHeight: number
  lastPatchReliefFade: number
  lastPatchCount: number
  loupePatchInstances: Float32Array<ArrayBuffer>
  loupePatchInstanceBuffer: GPUBuffer
}

function drawPatches(pass: GPURenderPassEncoder, shared: SharedBodyTerrain, instances: GPUBuffer, count: number) {
  pass.setVertexBuffer(0, shared.patchVertices)
  pass.setVertexBuffer(1, instances)
  pass.setIndexBuffer(shared.patchIndices, 'uint16')
  pass.drawIndexed(sharedPatchMesh.indexCount, count)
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
    for (const [body, data] of this.bodies) {
      data.bindGroup = this.createBodyBindGroup(body, data.uniform, data.shared, data.albedo, data.albedoSampler)
      data.loupeBindGroup = this.createBodyBindGroup(
        body,
        data.loupeUniform,
        data.shared,
        data.albedo,
        data.albedoSampler,
      )
    }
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
    }))
    const parameters = createPlanetTerrainParameters(body, shared.radius)
    const uniform = device.createBuffer({
      label: `${body} terrain parameters`,
      size: parameters.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const bindGroup = this.createBodyBindGroup(body, uniform, shared, albedo, albedoSampler)
    const loupeParameters = new Float32Array(parameters)
    const loupeUniform = device.createBuffer({
      label: `${body} loupe terrain parameters`,
      size: loupeParameters.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const loupeBindGroup = this.createBodyBindGroup(body, loupeUniform, shared, albedo, albedoSampler)
    const annotationUniform = device.createBuffer({
      label: `${body} annotation camera`,
      size: ANNOTATION_VIEW_LAYOUT.byteSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const annotationBindGroup = device.createBindGroup({
      layout: this.annotationLayout,
      entries: [
        { binding: 0, resource: { buffer: annotationUniform } },
        { binding: 1, resource: shared.heights.createView() },
        { binding: 2, resource: shared.sampler },
      ],
    })
    const smallAnnotationParameters = new Float32Array(parameters)
    const smallAnnotationUniform = device.createBuffer({
      label: `${body} small annotation parameters`,
      size: smallAnnotationParameters.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const smallAnnotationBindGroup = device.createBindGroup({
      layout: this.smallAnnotationLayout,
      entries: [{ binding: 0, resource: { buffer: smallAnnotationUniform } }],
    })
    const patchInstances = new Float32Array(MAX_PATCH_INSTANCES * CUBE_INSTANCE_FLOATS)
    const patchInstanceBuffer = device.createBuffer({
      label: `${body} quadtree patch instances`,
      size: patchInstances.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    const loupePatchInstances = new Float32Array(MAX_PATCH_INSTANCES * CUBE_INSTANCE_FLOATS)
    const loupePatchInstanceBuffer = device.createBuffer({
      label: `${body} loupe quadtree patch instances`,
      size: loupePatchInstances.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.bodies.set(body, {
      shared,
      albedo,
      albedoSampler,
      parameters,
      uniform,
      bindGroup,
      loupeParameters,
      loupeUniform,
      loupeBindGroup,
      annotationUniform,
      annotationBindGroup,
      smallAnnotationParameters,
      smallAnnotationUniform,
      smallAnnotationBindGroup,
      patchInstances,
      patchInstanceBuffer,
      lastPatchMatrix: new Float32Array(16),
      fallbackEye: [0, 0, shared.radius * 4],
      lastPatchEye: [NaN, NaN, NaN],
      lastPatchWidth: -1,
      lastPatchHeight: -1,
      lastPatchReliefFade: -1,
      lastPatchCount: 0,
      loupePatchInstances,
      loupePatchInstanceBuffer,
    })
  }

  get readyBodyCount() {
    return this.bodies.size
  }

  pauseTilesForFlight() {
    this.tiles.pauseForFlight()
  }

  updateTileFades(now: number): boolean {
    return this.tiles.updateFades(now)
  }

  updateTiles(body: TerrainBody, view: PlanetTileView) {
    const data = this.bodies.get(body)
    if (!data) return
    this.tiles.updateView(body, view, data.shared.radius * 1000)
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

  getTerrain(body: TerrainBody) {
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
    const patchCount = data.shared.quadtree.selectPatches(data.patchInstances, this.patchView)
    if (patchCount > 0) {
      this.device.queue.writeBuffer(
        data.patchInstanceBuffer,
        0,
        data.patchInstances,
        0,
        patchCount * CUBE_INSTANCE_FLOATS,
      )
    }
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
    const { matrix, reliefFade = 1, includeCoverage = false, isSmall, smallView, eye } = args
    if (isSmall && smallView) {
      const { smallAnnotationParameters, smallAnnotationUniform, smallAnnotationBindGroup } = data
      writePlanetViewUniform(smallAnnotationParameters, args)
      this.device.queue.writeBuffer(smallAnnotationUniform, 0, smallAnnotationParameters)
      pass.setPipeline(this.pipelines.getAnnotationSmall(includeCoverage))
      pass.setBindGroup(0, smallAnnotationBindGroup)
      pass.draw(6)
      return
    }
    const { shared, annotationUniform, annotationBindGroup, patchInstanceBuffer } = data
    const patchCount = this.prepareMainPatches(data, body, args, eye ?? data.fallbackEye, reliefFade)
    if (!patchCount) return
    writePlanetAnnotationUniform(this.annotationScratch, body, matrix, shared.radius, reliefFade)
    this.device.queue.writeBuffer(annotationUniform, 0, this.annotationScratch)
    pass.setPipeline(this.pipelines.getAnnotation(includeCoverage))
    pass.setBindGroup(0, annotationBindGroup)
    drawPatches(pass, shared, patchInstanceBuffer, patchCount)
  }

  draw(pass: GPURenderPassEncoder, body: TerrainBody, args: PlanetTerrainDrawArgs) {
    const data = this.bodies.get(body)
    if (!data) return
    const { shared, parameters, uniform, bindGroup, patchInstanceBuffer } = data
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
    drawPatches(pass, shared, patchInstanceBuffer, patchCount)
  }

  drawLoupe(pass: GPURenderPassEncoder, body: TerrainBody, args: PlanetTerrainDrawArgs) {
    const data = this.bodies.get(body)
    if (!data) return
    const { shared, loupeParameters, loupeUniform, loupeBindGroup, loupePatchInstances, loupePatchInstanceBuffer } =
      data
    this.setPatchView(args, args.eye, settings[body].relief, 1)
    const patchCount = shared.quadtree.selectPatches(loupePatchInstances, this.patchView)
    if (!patchCount) return
    writePlanetSurfaceUniform(loupeParameters, args, Number(this.tiles.ready(body)))
    this.device.queue.writeBuffer(loupeUniform, 0, loupeParameters)
    this.device.queue.writeBuffer(
      loupePatchInstanceBuffer,
      0,
      loupePatchInstances,
      0,
      patchCount * CUBE_INSTANCE_FLOATS,
    )
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, loupeBindGroup)
    drawPatches(pass, shared, loupePatchInstanceBuffer, patchCount)
  }

  destroy() {
    this.destroyed = true
    this.unsubscribeTiles()
    for (const {
      uniform,
      loupeUniform,
      annotationUniform,
      smallAnnotationUniform,
      patchInstanceBuffer,
      loupePatchInstanceBuffer,
    } of this.bodies.values()) {
      uniform.destroy()
      loupeUniform.destroy()
      annotationUniform.destroy()
      smallAnnotationUniform.destroy()
      patchInstanceBuffer.destroy()
      loupePatchInstanceBuffer.destroy()
    }
    this.bodies.clear()
  }
}
