import type { WorkspaceAssets } from './workspaceAssets.ts'
import type { TerrainLoader } from './earthWorkspaceResources.ts'
import { EARTH_AXIS, FOV, intersectsAabb } from '../shader-test/geometry.ts'
import { joinWgsl, raceAbort, shaderModule } from '../shader-test/gpu.ts'
import { getPipelineCompileQueue } from '../shader-test/pipeline-queue.ts'
import { LOUPE_TEXTURE_SIZE } from '../shader-test/postprocess.ts'
import fullscreenWgsl from '../shader-test/shaders/fullscreen.wgsl?raw'
import { PlanetTerrainRenderer, type PlanetPickingMesh } from './planetTerrain.ts'
import solarAtmoCoreWgsl from './shaders/solar-atmo-core.wgsl?raw'
import solarAtmoMotionWgsl from './shaders/solar-atmo-motion.wgsl?raw'
import solarAtmoWgsl from './shaders/solar-atmo.wgsl?raw'
import solarBodyWgsl from './shaders/solar-body.wgsl?raw'
import solarCommonWgsl from './shaders/solar-common.wgsl?raw'
import solarHaloWgsl from './shaders/solar-halo.wgsl?raw'
import solarOrbitAccumWgsl from './shaders/solar-orbit-accum.wgsl?raw'
import solarOrbitWgsl from './shaders/solar-orbit.wgsl?raw'
import solarSkyWgsl from './shaders/solar-sky.wgsl?raw'
import { orbitPolyline, solarSystemAt, type BodyId, type Vec3 } from './solarSystem.ts'
import { OrbitGeometry } from './solarSceneOrbitGeometry.ts'
import { loadSkyMap } from './skyMap.ts'
import {
  add,
  bodyMatrix,
  dot,
  length,
  normalized,
  raySphere,
  relativeToEye,
  scale,
  sceneRay,
  SolarCamera,
  subtract,
  toView,
  worldToGeographic,
  type SolarBodies,
  type SolarFrame,
  type SourceBody,
} from './solarCamera.ts'

const EARTH_EQUATORIAL_KM = EARTH_AXIS / 1000
const EARTH_POLAR_STRETCH = 1 / Math.sqrt(1 - 0.0066943799901413165) - 1
const SMALL_PLANET_CSS_PX = 38
const ids: readonly BodyId[] = [
  'sun',
  'mercury',
  'venus',
  'earth',
  'moon',
  'mars',
  'jupiter',
  'saturn',
  'uranus',
  'neptune',
]
const sources: readonly SourceBody[] = ['moon', 'mars']
const colors: Record<BodyId, Vec3> = {
  sun: [10.0, 9.4, 8.6],
  mercury: [0.17, 0.14, 0.12],
  venus: [0.57, 0.46, 0.27],
  earth: [0.1, 0.19, 0.39],
  moon: [0.18, 0.185, 0.2],
  mars: [0.26, 0.11, 0.052],
  jupiter: [0.62, 0.46, 0.35],
  saturn: [0.59, 0.49, 0.36],
  uranus: [0.24, 0.45, 0.5],
  neptune: [0.18, 0.27, 0.57],
}

const skyShader = joinWgsl(fullscreenWgsl, solarCommonWgsl, solarSkyWgsl)
const bodyShader = joinWgsl(solarCommonWgsl, solarBodyWgsl)
const haloShader = joinWgsl(fullscreenWgsl, solarCommonWgsl, solarHaloWgsl)
const earthAtmoCore = joinWgsl(fullscreenWgsl, solarCommonWgsl, solarAtmoCoreWgsl)
const earthAtmoShader = joinWgsl(earthAtmoCore, solarAtmoWgsl)
const earthAtmoMotionShader = joinWgsl(earthAtmoCore, solarAtmoMotionWgsl)
const orbitShader = solarOrbitWgsl
const orbitCompositeShader = joinWgsl(fullscreenWgsl, solarOrbitAccumWgsl)

export type SourcePoint = { latitude: number; longitude: number }
export type SolarLabel = { id: BodyId; x: number; y: number }
export type SolarSceneOptions = {
  bodies?: SolarBodies
  eagerTerrain?: boolean
  albedoMaxWidths?: Partial<Record<'moon' | 'mars', number>>
}

type SolarPipelines = {
  skyPipeline: GPURenderPipeline
  bodyPipeline: GPURenderPipeline
  bodyAnnotationLayout: GPUBindGroupLayout
  getBodyAnnotationPipeline: (includeCoverage: boolean) => GPURenderPipeline
  getOrbitCoveragePipelines: () => GPURenderPipeline[]
  getOrbitAccumPipeline: () => GPURenderPipeline
  haloPipeline: GPURenderPipeline
  lensFlarePipeline: GPURenderPipeline
  earthAtmoPipeline: GPURenderPipeline
  getEarthAtmoMotionPipeline: () => GPURenderPipeline
}

const solarPipelines = new WeakMap<GPUDevice, Promise<SolarPipelines>>()

function getSolarPipelines(device: GPUDevice): Promise<SolarPipelines> {
  let pending = solarPipelines.get(device)
  if (!pending) {
    pending = compileSolarPipelines(device)
    solarPipelines.set(device, pending)
    void pending.catch(() => {
      if (solarPipelines.get(device) === pending) solarPipelines.delete(device)
    })
  }
  return pending
}

async function compileSolarPipelines(device: GPUDevice): Promise<SolarPipelines> {
  const [sky, body, halo, earthAtmo] = await Promise.all([
    shaderModule(device, 'Inertial sky', skyShader),
    shaderModule(device, 'Solar bodies', bodyShader),
    shaderModule(device, 'Sunlight halo', haloShader),
    shaderModule(device, 'Earth Rayleigh atmosphere', earthAtmoShader),
  ])
  const color: GPUColorTargetState = { format: 'rgba16float' }
  const depth: GPUDepthStencilState = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' }
  const common = { layout: 'auto' as const, multisample: { count: 4 } }
  const additive: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'one' },
    alpha: { srcFactor: 'zero', dstFactor: 'one' },
  }
  const bodyAnnotationLayout = device.createBindGroupLayout({
    label: 'Billboard body annotation bind group layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'read-only-storage' },
      },
    ],
  })
  const bodyAnnotationPipelineLayout = device.createPipelineLayout({
    label: 'Billboard body annotation pipeline layout',
    bindGroupLayouts: [bodyAnnotationLayout],
  })
  const [skyPipeline, bodyPipeline, haloPipeline, lensFlarePipeline, earthAtmoPipeline] = await Promise.all([
    device.createRenderPipelineAsync({
      ...common,
      label: 'Inertial sky',
      vertex: { module: sky, entryPoint: 'screenVertex' },
      fragment: { module: sky, entryPoint: 'skyFragment', targets: [color] },
      depthStencil: { ...depth, depthWriteEnabled: false, depthCompare: 'equal' },
    }),
    device.createRenderPipelineAsync({
      ...common,
      label: 'Sun and planet disks',
      vertex: { module: body, entryPoint: 'bodyVertex' },
      fragment: { module: body, entryPoint: 'bodyFragment', targets: [color] },
      depthStencil: depth,
    }),
    device.createRenderPipelineAsync({
      ...common,
      label: 'Solar halo with occlusion',
      vertex: { module: halo, entryPoint: 'screenVertex' },
      fragment: { module: halo, entryPoint: 'haloFragment', targets: [{ ...color, blend: additive }] },
      depthStencil: { ...depth, depthWriteEnabled: false },
    }),
    device.createRenderPipelineAsync({
      ...common,
      label: 'Camera lens flare',
      vertex: { module: halo, entryPoint: 'screenVertex' },
      fragment: { module: halo, entryPoint: 'lensFlareFragment', targets: [{ ...color, blend: additive }] },
      depthStencil: { ...depth, depthWriteEnabled: false, depthCompare: 'always' },
    }),
    device.createRenderPipelineAsync({
      ...common,
      label: 'Earth Rayleigh atmosphere',
      vertex: { module: earthAtmo, entryPoint: 'screenVertex' },
      fragment: { module: earthAtmo, entryPoint: 'earthAtmoFragment', targets: [{ ...color, blend: additive }] },
      depthStencil: { ...depth, depthWriteEnabled: false },
    }),
  ])
  const compileQueue = getPipelineCompileQueue(device)
  return {
    skyPipeline,
    bodyPipeline,
    bodyAnnotationLayout,
    haloPipeline,
    lensFlarePipeline,
    earthAtmoPipeline,
    ...registerSolarAnnotationPipelines(
      device,
      compileQueue,
      body,
      bodyAnnotationPipelineLayout,
      color,
      depth,
      additive,
    ),
    ...registerOrbitPipelines(device, compileQueue, color),
  }
}

function registerSolarAnnotationPipelines(
  device: GPUDevice,
  compileQueue: ReturnType<typeof getPipelineCompileQueue>,
  body: GPUShaderModule,
  bodyAnnotationPipelineLayout: GPUPipelineLayout,
  color: GPUColorTargetState,
  depth: GPUDepthStencilState,
  additive: GPUBlendState,
) {
  const earthAtmoMotionDeferred = compileQueue.register(32, () => {
    const earthAtmoMotion = device.createShaderModule({
      label: 'Earth Rayleigh atmosphere post-motion',
      code: earthAtmoMotionShader,
    })
    return {
      layout: 'auto',
      multisample: { count: 1 },
      label: 'Earth Rayleigh atmosphere post-motion',
      vertex: { module: earthAtmoMotion, entryPoint: 'screenVertex' },
      fragment: {
        module: earthAtmoMotion,
        entryPoint: 'earthAtmoMotionFragment',
        targets: [{ ...color, blend: additive }],
      },
    }
  })
  const bodyAnnotationDeferred = compileQueue.register(66, () => ({
    layout: bodyAnnotationPipelineLayout,
    multisample: { count: 4 },
    label: 'Billboard body annotation occluders',
    vertex: { module: body, entryPoint: 'bodyVertex' },
    fragment: { module: body, entryPoint: 'bodyAnnotationFragment', targets: [color] },
    depthStencil: depth,
  }))
  const bodyAnnotationCoverageDeferred = compileQueue.register(86, () => ({
    layout: bodyAnnotationPipelineLayout,
    multisample: { count: 4 },
    label: 'Billboard body annotation coverage occluders',
    vertex: { module: body, entryPoint: 'bodyVertex' },
    fragment: {
      module: body,
      entryPoint: 'bodyAnnotationCoverageFragment',
      targets: [color, { format: 'rg8unorm' }],
    },
    depthStencil: depth,
  }))
  return {
    getBodyAnnotationPipeline: (includeCoverage: boolean) =>
      includeCoverage ? bodyAnnotationCoverageDeferred.get() : bodyAnnotationDeferred.get(),
    getEarthAtmoMotionPipeline: () => earthAtmoMotionDeferred.get(),
  }
}

function registerOrbitPipelines(
  device: GPUDevice,
  compileQueue: ReturnType<typeof getPipelineCompileQueue>,
  color: GPUColorTargetState,
) {
  const maxBlend: GPUBlendState = {
    color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
    alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
  }
  const premulOver: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  }
  let orbitMod: GPUShaderModule | undefined
  let orbitCoverageLayout: GPUPipelineLayout | undefined
  const getOrbitCoverageShared = () => {
    if (!orbitMod) orbitMod = device.createShaderModule({ label: 'Planetary paths', code: orbitShader })
    if (!orbitCoverageLayout) {
      const orbitCoverageBindGroupLayout = device.createBindGroupLayout({
        label: 'Orbit coverage depth bind group layout',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: 'depth', multisampled: true },
          },
        ],
      })
      orbitCoverageLayout = device.createPipelineLayout({
        label: 'Orbit coverage pipeline layout',
        bindGroupLayouts: [orbitCoverageBindGroupLayout],
      })
    }
    return { orbit: orbitMod, layout: orbitCoverageLayout }
  }
  const channelMasks = [GPUColorWrite.RED, GPUColorWrite.GREEN, GPUColorWrite.BLUE, GPUColorWrite.ALPHA]
  const orbitCoverageDeferred = channelMasks.map((writeMask, i) =>
    compileQueue.register(90 + i, () => {
      const { orbit, layout } = getOrbitCoverageShared()
      return {
        layout,
        multisample: { count: 4 },
        label: `Ephemeris orbit coverage ${i}`,
        vertex: {
          module: orbit,
          entryPoint: 'orbitVertex',
          buffers: [
            {
              arrayStride: 48,
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x4' },
                { shaderLocation: 1, offset: 16, format: 'float32x4' },
                { shaderLocation: 2, offset: 32, format: 'float32x4' },
              ],
            },
          ],
        },
        fragment: {
          module: orbit,
          entryPoint: 'orbitCoverageFragment',
          targets: [{ format: 'rgba8unorm', blend: maxBlend, writeMask }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }
    }),
  )
  const orbitAccumDeferred = compileQueue.register(94, () => {
    const orbitComposite = device.createShaderModule({
      label: 'Planetary path accumulate',
      code: orbitCompositeShader,
    })
    const orbitAccumBindGroupLayout = device.createBindGroupLayout({
      label: 'Orbit accumulate bind group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', multisampled: true },
        },
      ],
    })
    const orbitAccumLayout = device.createPipelineLayout({
      label: 'Orbit accumulate pipeline layout',
      bindGroupLayouts: [orbitAccumBindGroupLayout],
    })
    return {
      layout: orbitAccumLayout,
      multisample: { count: 4 },
      label: 'Ephemeris orbit accumulate',
      vertex: { module: orbitComposite, entryPoint: 'screenVertex' },
      fragment: {
        module: orbitComposite,
        entryPoint: 'orbitAccumFragment',
        targets: [{ ...color, blend: premulOver }],
      },
    }
  })
  let coveragePipelines: GPURenderPipeline[] | undefined
  return {
    getOrbitCoveragePipelines: () => (coveragePipelines ??= orbitCoverageDeferred.map(deferred => deferred.get())),
    getOrbitAccumPipeline: () => orbitAccumDeferred.get(),
  }
}

function writeFloat4(out: Float32Array, offset: number, x: number, y: number, z: number, w: number) {
  out[offset] = x
  out[offset + 1] = y
  out[offset + 2] = z
  out[offset + 3] = w
}

function createUniformBuffer(device: GPUDevice, label: string, size: number) {
  return device.createBuffer({ label, size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.UNIFORM })
}

function bindSceneBuffers(device: GPUDevice, layout: GPUBindGroupLayout, view: GPUBuffer, data: GPUBuffer) {
  return device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: view } },
      { binding: 1, resource: { buffer: data } },
    ],
  })
}

function createSkyPlaceholder(device: GPUDevice) {
  const texture = device.createTexture({
    label: 'Dark sky placeholder',
    size: [1, 1],
    format: 'rgba8unorm-srgb',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
  })
  device.queue.writeTexture({ texture: texture }, new Uint8Array([6, 6, 7, 255]), {}, [1, 1])
  return texture
}

export class SolarScene {
  bodies: SolarBodies
  private terrain?: PlanetTerrainRenderer
  private loadingTerrain = false
  skySettled = false
  terrainSettled = false
  private skyPromise: Promise<void>
  private terrainPromise?: Promise<void>
  private readonly controller = new AbortController()
  private readonly viewBuffer: GPUBuffer
  private readonly annotationViewBuffer: GPUBuffer
  private readonly loupeViewBuffer: GPUBuffer
  private readonly earthAtmoBuffer: GPUBuffer
  private readonly loupeEarthAtmoBuffer: GPUBuffer
  private readonly marsAtmoBuffer: GPUBuffer
  private readonly loupeMarsAtmoBuffer: GPUBuffer
  private readonly haloBuffer: GPUBuffer
  private readonly viewScratch = new Float32Array(24)
  private readonly smallViewScratch = new Float32Array(16)
  private readonly earthAtmoScratch = new Float32Array(12)
  private readonly marsAtmoScratch = new Float32Array(12)
  private readonly haloScratch = new Float32Array(4)
  private haloVisible = false
  private readonly bodyBuffer: GPUBuffer
  private readonly annotationBodyBuffer: GPUBuffer
  private readonly orbitBuffer: GPUBuffer
  private readonly orbitBatchBuffers: GPUBuffer[]
  private readonly orbitBatchScratch = new Float32Array(16)
  private orbitCoverageMsaa?: GPUTexture
  private orbitCoverageMsaaView?: GPUTextureView
  private orbitAccumMsaa?: GPUTexture
  private orbitAccumMsaaView?: GPUTextureView
  private orbitAccumGroups: GPUBindGroup[] = []
  private readonly atmoMotionGroups = new WeakMap<GPUTextureView, { earth: GPUBindGroup; mars: GPUBindGroup }>()
  private readonly orbitDepthGroups = new WeakMap<GPUTextureView, GPUBindGroup>()
  private orbitCoverageKey = ''
  private readonly orbits: { id: BodyId; vertices: readonly Vec3[] }[]
  private readonly bodyData = new Float32Array(ids.length * 12)
  private readonly orbitGeometry: OrbitGeometry
  private skyGroup: GPUBindGroup
  private loupeSkyGroup: GPUBindGroup
  private skyTexture: GPUTexture
  private skyOwned = true
  private readonly skySampler: GPUSampler
  private readonly haloGroup: GPUBindGroup
  private readonly lensFlareGroup: GPUBindGroup
  private readonly earthAtmoGroup: GPUBindGroup
  private readonly loupeEarthAtmoGroup: GPUBindGroup
  private readonly marsAtmoGroup: GPUBindGroup
  private readonly loupeMarsAtmoGroup: GPUBindGroup
  private readonly bodyGroup: GPUBindGroup
  private readonly bodyAnnotationGroup: GPUBindGroup

  static async create(
    device: GPUDevice,
    date: Date,
    invalidate: () => void,
    onError: (error: Error) => void,
    camera: SolarCamera | undefined,
    assetUrl: WorkspaceAssets['url'],
    terrainLoader?: TerrainLoader,
    options?: SolarSceneOptions,
  ) {
    const pipelines = await getSolarPipelines(device)
    return new SolarScene(
      device,
      date,
      pipelines,
      invalidate,
      onError,
      camera ?? new SolarCamera(),
      assetUrl,
      terrainLoader,
      options,
    )
  }

  private constructor(
    private readonly device: GPUDevice,
    date: Date,
    private readonly pipelines: SolarPipelines,
    private readonly invalidate: () => void,
    private readonly onError: (error: Error) => void,
    readonly camera: SolarCamera,
    private readonly assetUrl: WorkspaceAssets['url'],
    private readonly terrainLoader?: TerrainLoader,
    private readonly sceneOptions?: SolarSceneOptions,
  ) {
    const options = sceneOptions
    this.bodies = options?.bodies ?? solarSystemAt(date)
    this.orbits = options?.bodies
      ? []
      : ids.flatMap(id => {
          const vertices = orbitPolyline(id, date)
          return vertices.length > 1 ? [{ id, vertices }] : []
        })
    this.orbitGeometry = new OrbitGeometry(this.orbits)
    this.orbitBuffer = device.createBuffer({
      label: 'Camera-relative orbit ribbons',
      size: this.orbitGeometry.data.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.VERTEX,
    })
    const batchCount = Math.max(1, Math.ceil(this.orbits.length / 4))
    this.orbitBatchBuffers = Array.from({ length: batchCount }, (_, i) =>
      createUniformBuffer(device, `Orbit batch colors ${i}`, 64),
    )
    this.viewBuffer = createUniformBuffer(device, 'Heliocentric camera basis', 96)
    this.annotationViewBuffer = createUniformBuffer(device, 'Annotation camera basis', 96)
    this.loupeViewBuffer = createUniformBuffer(device, 'Loupe sky camera basis', 96)
    this.earthAtmoBuffer = createUniformBuffer(device, 'Earth atmosphere sphere', 48)
    this.loupeEarthAtmoBuffer = createUniformBuffer(device, 'Loupe Earth atmosphere sphere', 48)
    this.marsAtmoBuffer = createUniformBuffer(device, 'Mars atmosphere sphere', 48)
    this.loupeMarsAtmoBuffer = createUniformBuffer(device, 'Loupe Mars atmosphere sphere', 48)
    this.haloBuffer = createUniformBuffer(device, 'Solar glare and lens ghosts', 16)
    this.bodyBuffer = device.createBuffer({
      label: 'Solar system centers in camera space',
      size: this.bodyData.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
    })
    this.annotationBodyBuffer = device.createBuffer({
      label: 'Annotation billboard bodies in camera space',
      size: this.bodyData.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
    })
    this.skySampler = device.createSampler({
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 4,
    })
    this.skyTexture = createSkyPlaceholder(device)
    this.skyGroup = this.bindSky(this.viewBuffer, this.skyTexture)
    this.loupeSkyGroup = this.bindSky(this.loupeViewBuffer, this.skyTexture)
    this.haloGroup = bindSceneBuffers(
      device,
      pipelines.haloPipeline.getBindGroupLayout(0),
      this.viewBuffer,
      this.haloBuffer,
    )
    this.lensFlareGroup = device.createBindGroup({
      layout: pipelines.lensFlarePipeline.getBindGroupLayout(0),
      entries: [{ binding: 1, resource: { buffer: this.haloBuffer } }],
    })
    this.earthAtmoGroup = bindSceneBuffers(
      device,
      pipelines.earthAtmoPipeline.getBindGroupLayout(0),
      this.viewBuffer,
      this.earthAtmoBuffer,
    )
    this.loupeEarthAtmoGroup = bindSceneBuffers(
      device,
      pipelines.earthAtmoPipeline.getBindGroupLayout(0),
      this.loupeViewBuffer,
      this.loupeEarthAtmoBuffer,
    )
    this.marsAtmoGroup = bindSceneBuffers(
      device,
      pipelines.earthAtmoPipeline.getBindGroupLayout(0),
      this.viewBuffer,
      this.marsAtmoBuffer,
    )
    this.loupeMarsAtmoGroup = bindSceneBuffers(
      device,
      pipelines.earthAtmoPipeline.getBindGroupLayout(0),
      this.loupeViewBuffer,
      this.loupeMarsAtmoBuffer,
    )
    this.bodyGroup = bindSceneBuffers(
      device,
      pipelines.bodyPipeline.getBindGroupLayout(0),
      this.viewBuffer,
      this.bodyBuffer,
    )
    this.bodyAnnotationGroup = bindSceneBuffers(
      device,
      pipelines.bodyAnnotationLayout,
      this.annotationViewBuffer,
      this.annotationBodyBuffer,
    )
    this.skyPromise = this.loadSky()
    if (options?.eagerTerrain) this.loadTerrain()
  }

  private loadSky() {
    const { signal } = this.controller
    return this.assetUrl('textures/nasa-deep-star-map.webp', signal)
      .then(webpUrl => loadSkyMap(this.device, signal, webpUrl))
      .then(texture => {
        if (signal.aborted) return
        const group = this.bindSky(this.viewBuffer, texture)
        const loupeGroup = this.bindSky(this.loupeViewBuffer, texture)
        if (this.skyOwned) this.skyTexture.destroy()
        this.skyTexture = texture
        this.skyOwned = false
        this.skyGroup = group
        this.loupeSkyGroup = loupeGroup
      })
      .catch(() => {
        // Keep rendering the planets over dark space if the atlas is unavailable.
      })
      .finally(() => {
        if (signal.aborted) return
        this.skySettled = true
        this.invalidate()
      })
  }

  setBodies(bodies: SolarBodies) {
    this.bodies = bodies
    this.invalidate()
  }

  private bindSky(buffer: GPUBuffer, texture: GPUTexture) {
    return this.device.createBindGroup({
      layout: this.pipelines.skyPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer } },
        { binding: 1, resource: texture.createView() },
        { binding: 2, resource: this.skySampler },
      ],
    })
  }

  get terrainReady() {
    return Boolean(this.terrain && this.terrain.readyBodyCount >= 2)
  }

  get terrainReadyCount() {
    return this.terrain?.readyBodyCount ?? 0
  }

  get tileRevision() {
    return this.terrain?.tileRevision ?? 0
  }

  whenSkySettled(signal?: AbortSignal): Promise<void> {
    if (this.skySettled) return Promise.resolve()
    return raceAbort(this.skyPromise, signal)
  }

  whenTerrainSettled(signal?: AbortSignal): Promise<void> {
    if (this.terrainSettled) return Promise.resolve()
    this.loadTerrain()
    return this.terrainPromise ? raceAbort(this.terrainPromise, signal) : Promise.resolve()
  }

  loadTerrain(priorityBody?: SourceBody) {
    if (this.loadingTerrain || this.terrain || this.controller.signal.aborted) return
    this.loadingTerrain = true
    const { signal } = this.controller
    this.terrainPromise = PlanetTerrainRenderer.create(
      this.device,
      signal,
      this.assetUrl,
      this.terrainLoader,
      this.invalidate,
      this.sceneOptions?.albedoMaxWidths,
      priorityBody,
      renderer => {
        if (!signal.aborted) this.terrain = renderer
      },
    )
      .then(
        terrain => {
          if (signal.aborted) {
            terrain.destroy()
            return
          }
          this.terrain = terrain
          this.invalidate()
        },
        error => {
          if (this.terrain) {
            this.terrain = undefined
          }
          if (!signal.aborted) this.onError(error instanceof Error ? error : new Error(String(error)))
        },
      )
      .finally(() => {
        this.loadingTerrain = false
        if (!signal.aborted) {
          this.terrainSettled = true
          this.invalidate()
        }
      })
  }

  pauseTilesForFlight() {
    this.terrain?.pauseTilesForFlight()
  }

  updatePlanetTileFades(now: number): boolean {
    return this.terrain?.updateTileFades(now) ?? false
  }

  updatePlanetTiles(
    frame: SolarFrame,
    body: SourceBody,
    clientHeight: number,
    pixelRatio: number,
    loupe?: { lon: number; lat: number; zoom: number } | null,
  ) {
    if (!this.terrain) return
    const state = this.bodies[body]
    const eyeUnit = scale(worldToGeographic(state, subtract(frame.eye, state.center)), 1 / state.radius)
    const right = worldToGeographic(state, frame.right)
    const up = worldToGeographic(state, frame.up)
    const back = worldToGeographic(state, frame.back)
    const metrics = this.bodyMarkerMetrics(frame, body, clientHeight)
    const physicalMpp = (metrics.scale * state.radius * 1000) / Math.max(1, pixelRatio)
    this.terrain.updateTiles(body, eyeUnit, right, up, back, frame.aspect, physicalMpp, loupe)
  }

  planetTileStatus() {
    return this.terrain?.tileStatus() ?? ''
  }

  sunlight(id: BodyId) {
    const body = this.bodies[id]
    return normalized(worldToGeographic(body, subtract(this.bodies.sun.center, body.center)))
  }

  bodyRadiusCss(frame: SolarFrame, id: BodyId, clientHeight: number) {
    const body = this.bodies[id]
    const radius = id === 'earth' ? EARTH_EQUATORIAL_KM : body.radius
    const distance = Math.max(1e-6, length(subtract(body.center, frame.eye)))
    return ((radius / distance) * Math.max(1, clientHeight)) / (2 * Math.tan(FOV / 2))
  }

  private detailed(frame: SolarFrame, id: BodyId, clientHeight: number) {
    // Use CSS-pixel height consistently across moving (DPR 1) and settled (DPR 2) passes
    // so bodies never flip between billboard disks and 3D meshes during progressive settle.
    return this.bodyRadiusCss(frame, id, clientHeight) >= 4
  }

  drawEarth(frame: SolarFrame, clientHeight: number) {
    return this.detailed(frame, 'earth', clientHeight)
  }

  /** True iff detailed 3D planet should use analytical per-sample raycasting (< SMALL_PLANET_CSS_PX). */
  isSmallBody(frame: SolarFrame, id: 'earth' | SourceBody, clientHeight: number) {
    if (id !== 'earth' && !this.terrain?.getTerrain(id)) return false
    const radiusCss = this.bodyRadiusCss(frame, id, clientHeight)
    return radiusCss >= 4 && radiusCss < SMALL_PLANET_CSS_PX
  }

  /** Smoothly tapers Moon/Mars mesh displacement to zero across [SMALL_PLANET_CSS_PX, 65] CSS px. */
  bodyReliefFade(frame: SolarFrame, id: BodyId, clientHeight: number) {
    const radiusCss = this.bodyRadiusCss(frame, id, clientHeight)
    const t = Math.max(0, Math.min(1, (radiusCss - SMALL_PLANET_CSS_PX) / 27))
    return t * t * (3 - 2 * t)
  }

  earthMatrix(frame: SolarFrame) {
    return bodyMatrix(frame, this.bodies.earth, EARTH_EQUATORIAL_KM)
  }

  earthEye(frame: SolarFrame): Vec3 {
    const earth = this.bodies.earth
    return scale(worldToGeographic(earth, subtract(frame.eye, earth.center)), 1 / EARTH_EQUATORIAL_KM)
  }

  /** Body-local camera basis + CPU f64 center NDC for analytical small-planet raycasting. */
  bodySmallView(frame: SolarFrame, id: 'earth' | SourceBody, outWidth: number, outHeight: number) {
    const body = this.bodies[id]
    const unitScale = id === 'earth' ? 1 / EARTH_EQUATORIAL_KM : 1
    const right = worldToGeographic(body, frame.right)
    const up = worldToGeographic(body, frame.up)
    const back = worldToGeographic(body, frame.back)
    const [cx, cy, cz] = relativeToEye(frame, body.center)
    const tanY = Math.tan(FOV / 2)
    const tanX = tanY * frame.aspect
    const depthKm = -cz
    const invDepth = 1 / Math.max(1e-6, depthKm)
    const centerNdcX = (cx * invDepth) / tanX
    const centerNdcY = (cy * invDepth) / tanY
    const out = this.smallViewScratch
    writeFloat4(out, 0, right[0], right[1], right[2], tanX)
    writeFloat4(out, 4, up[0], up[1], up[2], tanY)
    writeFloat4(out, 8, back[0], back[1], back[2], depthKm * unitScale)
    writeFloat4(out, 12, centerNdcX, centerNdcY, 2 / Math.max(1, outWidth), 2 / Math.max(1, outHeight))
    return out
  }

  private writeViewBuffer(
    buffer: GPUBuffer,
    frame: SolarFrame,
    width: number,
    height: number,
    cropCenterX = 0,
    cropCenterY = 0,
    cropScaleX = 1,
    cropScaleY = 1,
  ) {
    const tangent = Math.tan(FOV / 2)
    const sunRel = relativeToEye(frame, this.bodies.sun.center)
    this.viewScratch.set(frame.right, 0)
    this.viewScratch[3] = frame.aspect
    this.viewScratch.set(frame.up, 4)
    this.viewScratch[7] = tangent
    this.viewScratch.set(frame.back, 8)
    this.viewScratch[11] = frame.near
    this.viewScratch.set(sunRel, 12)
    this.viewScratch[15] = (tangent * 2 * Math.min(cropScaleX, cropScaleY)) / Math.max(1, height)
    writeFloat4(this.viewScratch, 16, cropCenterX, cropCenterY, cropScaleX, cropScaleY)
    writeFloat4(this.viewScratch, 20, 2 / Math.max(1, width), 2 / Math.max(1, height), 0, 0)
    this.device.queue.writeBuffer(buffer, 0, this.viewScratch)
    return { tangent, sunRel }
  }

  private writeView(frame: SolarFrame, width: number, height: number) {
    const queue = this.device.queue
    const { tangent, sunRel } = this.writeViewBuffer(this.viewBuffer, frame, width, height)
    let sunVis = 0
    let sunNdcX = 10,
      sunNdcY = 10
    let haloVisible = false
    if (-sunRel[2] > frame.near) {
      sunNdcX = sunRel[0] / (-sunRel[2] * tangent * frame.aspect)
      sunNdcY = sunRel[1] / (-sunRel[2] * tangent)
      const sunDist = length(sunRel)
      const sunAng = Math.max(695700 / Math.max(1, sunDist), ((tangent * 2) / height) * 2.6)
      const haloNdcY = (24 * sunAng) / tangent + 0.05
      const haloNdcX = haloNdcY / frame.aspect + 0.05
      haloVisible = Math.abs(sunNdcX) <= 1 + haloNdcX && Math.abs(sunNdcY) <= 1 + haloNdcY
      const toSun = subtract(this.bodies.sun.center, frame.eye)
      const toSunDist = length(toSun)
      const sunDir = scale(toSun, 1 / Math.max(1, toSunDist))
      const sunDiskAng = this.bodies.sun.radius / Math.max(1, toSunDist)
      sunVis = 1
      for (const id of ids) {
        if (id === 'sun') continue
        const body = this.bodies[id]
        const rel = subtract(body.center, frame.eye)
        const proj = dot(rel, sunDir)
        if (proj <= 0 || proj >= toSunDist) continue
        const perpDist = length(subtract(rel, scale(sunDir, proj)))
        const radius = id === 'earth' ? EARTH_EQUATORIAL_KM : body.radius
        const clearAng = (perpDist - radius) / proj
        const t = Math.max(0, Math.min(1, (clearAng + sunDiskAng) / Math.max(1e-6, 2 * sunDiskAng)))
        sunVis = Math.min(sunVis, t * t * (3 - 2 * t))
      }
    }
    this.haloVisible = haloVisible
    writeFloat4(this.haloScratch, 0, sunNdcX, sunNdcY, sunVis, frame.aspect)
    queue.writeBuffer(this.haloBuffer, 0, this.haloScratch)
  }

  private writeBodies(
    buffer: GPUBuffer,
    frame: SolarFrame,
    clientHeight: number,
    pixelRatio: number,
    overview: boolean,
    flightTarget?: SourceBody | 'earth',
  ) {
    const tangent = Math.tan(FOV / 2)
    // Sort bodies farthest-to-nearest so distant billboard disks composite cleanly over space.
    const ordered = ids
      .map(id => {
        const delta = subtract(this.bodies[id].center, frame.eye)
        return { id, distSq: dot(delta, delta) }
      })
      .sort((a, b) => b.distSq - a.distSq)
    const meshFlags: boolean[] = []
    for (const [index, { id }] of ordered.entries()) {
      const body = this.bodies[id]
      const mesh =
        (id === 'earth' || ((id === 'moon' || id === 'mars') && Boolean(this.terrain?.getTerrain(id)))) &&
        this.detailed(frame, id, clientHeight)
      meshFlags.push(mesh)
      const color = colors[id]
      const position = relativeToEye(frame, body.center)
      let glint = 0
      if (!mesh && id === flightTarget && -position[2] > frame.near) {
        const [x, y, z] = position
        const radiusCss = (body.radius * Math.max(1, clientHeight)) / (-2 * z * tangent)
        const nx = x / (-z * tangent * frame.aspect),
          ny = y / (-z * tangent)
        if (
          Math.abs(nx) < 1 &&
          Math.abs(ny) < 1 &&
          this.visiblePoint(frame, nx, ny, id, length(subtract(body.center, frame.eye)) - body.radius)
        ) {
          glint = Math.max(0, Math.min(1, (3.5 - radiusCss) / 2.5))
        }
      }
      // Scale CSS disk minimum radius by pixelRatio so billboard disks keep identical CSS size
      // between moving DPR-1 frames and settled DPR-2 passes.
      const minDiskPx = id === 'sun' ? 0 : (overview ? 1.9 : 1 + 2.2 * glint) * pixelRatio
      const offset = index * 12
      writeFloat4(this.bodyData, offset, position[0], position[1], position[2], body.radius)
      writeFloat4(this.bodyData, offset + 4, color[0], color[1], color[2], Number(id === 'sun'))
      writeFloat4(this.bodyData, offset + 8, Number(!mesh), minDiskPx, glint, 0)
    }
    this.device.queue.writeBuffer(buffer, 0, this.bodyData)
    return { ordered, meshFlags }
  }

  private drawBillboardRuns(
    pass: GPURenderPassEncoder,
    pipeline: GPURenderPipeline,
    bindGroup: GPUBindGroup,
    meshFlags: readonly boolean[],
  ) {
    let runStart = -1
    const flushBodies = (end: number) => {
      if (runStart < 0) return
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.draw(6, end - runStart, 0, runStart)
      runStart = -1
    }
    for (let i = 0; i < meshFlags.length; i++) {
      if (meshFlags[i]) {
        flushBodies(i)
        continue
      }
      if (runStart < 0) runStart = i
    }
    flushBodies(meshFlags.length)
  }

  draw(
    pass: GPURenderPassEncoder,
    frame: SolarFrame,
    width: number,
    height: number,
    clientHeight: number,
    hdr: boolean,
    pixelRatio: number,
    overview: boolean,
    flightTarget?: SourceBody | 'earth',
    drawEarth?: () => void,
    tileFade = 1,
  ) {
    this.writeView(frame, width, height)
    const { ordered, meshFlags } = this.writeBodies(
      this.bodyBuffer,
      frame,
      clientHeight,
      pixelRatio,
      overview,
      flightTarget,
    )
    // 1. Draw all detailed 3D planet meshes front-to-back before skyPipeline. Both large meshes
    //    and small per-sample ellipsoid/sphere meshes write exact matching color and depth per
    //    MSAA sample, so skyPipeline cleanly fills uncovered rim samples and early-Z rejects interiors.
    for (let i = ordered.length - 1; i >= 0; i--) {
      if (!meshFlags[i]) continue
      const { id } = ordered[i]
      if (id === 'earth') {
        drawEarth?.()
      } else if ((id === 'moon' || id === 'mars') && this.terrain?.getTerrain(id)) {
        const metrics = this.bodyMarkerMetrics(frame, id, clientHeight)
        const metresPerPixel = metrics.scale * this.bodies[id].radius * 1000
        const isSmall = this.isSmallBody(frame, id, clientHeight)
        const reliefFade = this.bodyReliefFade(frame, id, clientHeight)
        this.terrain.draw(
          pass,
          id,
          bodyMatrix(frame, this.bodies[id], 1),
          this.sunlight(id),
          this.sourceEye(frame, id),
          metresPerPixel,
          hdr,
          pixelRatio,
          width,
          height,
          isSmall,
          reliefFade,
          isSmall ? this.bodySmallView(frame, id, width, height) : undefined,
          tileFade,
        )
      }
    }
    // 2. Draw distant per-sample opaque billboard disks with depth write so opaque disk interiors
    //    occlude farther orbits and bodies while uncovered fringe samples discard cleanly for the sky.
    this.drawBillboardRuns(pass, this.pipelines.bodyPipeline, this.bodyGroup, meshFlags)
    // 3. Draw sky backdrop only where reverse-Z depth is still 0.0 (unoccluded space and uncovered rim samples).
    pass.setPipeline(this.pipelines.skyPipeline)
    pass.setBindGroup(0, this.skyGroup)
    pass.draw(3)
  }

  drawHalo(pass: GPURenderPassEncoder) {
    if (this.haloVisible) {
      pass.setPipeline(this.pipelines.haloPipeline)
      pass.setBindGroup(0, this.haloGroup)
      pass.draw(3)
    }
    if (this.haloScratch[2] > 0.001 && Math.max(Math.abs(this.haloScratch[0]), Math.abs(this.haloScratch[1])) < 1.55) {
      pass.setPipeline(this.pipelines.lensFlarePipeline)
      pass.setBindGroup(0, this.lensFlareGroup)
      pass.draw(3)
    }
  }

  private atmosphereVisible(frame: SolarFrame, pos: Vec3, radius: number, maxScale: number) {
    if (-pos[2] + radius * maxScale <= frame.near) return false
    const tan = Math.tan(FOV / 2)
    const tanX = tan * frame.aspect
    const innerSq = (radius * 0.985) ** 2
    const posSq = dot(pos, pos)
    // If every viewport corner ray passes strictly inside the opaque core, the limb halo is offscreen.
    for (const sx of [-1, 1])
      for (const sy of [-1, 1]) {
        const dx = sx * tanX,
          dy = sy * tan,
          dz = -1
        const inv = 1 / Math.hypot(dx, dy, dz)
        const proj = (pos[0] * dx + pos[1] * dy + pos[2] * dz) * inv
        if (proj <= 0 || posSq - proj * proj >= innerSq) return true
      }
    return false
  }

  private atmoFade(frame: SolarFrame, id: 'earth' | 'mars', clientHeight: number) {
    const body = this.bodies[id]
    const radius = id === 'earth' ? EARTH_EQUATORIAL_KM : body.radius
    const distance = length(subtract(frame.eye, body.center))
    const radiusPx = ((radius / Math.max(radius, distance)) * Math.max(1, clientHeight)) / (2 * Math.tan(FOV / 2))
    const t = Math.max(0, Math.min(1, (radiusPx - 6) / 12))
    return t * t * (3 - 2 * t)
  }

  private writeEarthAtmo(buffer: GPUBuffer, frame: SolarFrame, strength: number, isSmall: boolean) {
    const pos = relativeToEye(frame, this.bodies.earth.center)
    const pole = toView(frame, this.bodies.earth.rotation[2])
    writeFloat4(this.earthAtmoScratch, 0, pos[0], pos[1], pos[2], EARTH_EQUATORIAL_KM)
    writeFloat4(this.earthAtmoScratch, 4, strength, 0, Number(isSmall), 0)
    writeFloat4(this.earthAtmoScratch, 8, pole[0], pole[1], pole[2], EARTH_POLAR_STRETCH)
    this.device.queue.writeBuffer(buffer, 0, this.earthAtmoScratch)
  }

  drawEarthAtmosphere(
    pass: GPURenderPassEncoder,
    frame: SolarFrame,
    morph: number,
    clientHeight: number,
    isSmall = false,
  ) {
    const strength = morph * this.atmoFade(frame, 'earth', clientHeight)
    if (strength <= 0.001) return
    const pos = relativeToEye(frame, this.bodies.earth.center)
    if (!this.atmosphereVisible(frame, pos, EARTH_EQUATORIAL_KM, 1.058)) return
    this.writeEarthAtmo(this.earthAtmoBuffer, frame, strength, isSmall)
    pass.setPipeline(this.pipelines.earthAtmoPipeline)
    pass.setBindGroup(0, this.earthAtmoGroup)
    pass.draw(3)
  }

  drawLoupeEarthAtmosphere(pass: GPURenderPassEncoder, frame: SolarFrame, morph: number) {
    this.writeEarthAtmo(this.loupeEarthAtmoBuffer, frame, morph, false)
    pass.setPipeline(this.pipelines.earthAtmoPipeline)
    pass.setBindGroup(0, this.loupeEarthAtmoGroup)
    pass.draw(3)
  }

  private writeMarsAtmo(buffer: GPUBuffer, frame: SolarFrame, strength: number, isSmall: boolean) {
    const mars = this.bodies.mars
    const pos = relativeToEye(frame, mars.center)
    writeFloat4(this.marsAtmoScratch, 0, pos[0], pos[1], pos[2], mars.radius)
    writeFloat4(this.marsAtmoScratch, 4, strength, 1, Number(isSmall), 0)
    writeFloat4(this.marsAtmoScratch, 8, 0, 1, 0, 0)
    this.device.queue.writeBuffer(buffer, 0, this.marsAtmoScratch)
  }

  drawMarsAtmosphere(pass: GPURenderPassEncoder, frame: SolarFrame, clientHeight: number, isSmall = false) {
    if (!this.terrain?.getTerrain('mars') || !this.detailed(frame, 'mars', clientHeight)) return
    const strength = this.atmoFade(frame, 'mars', clientHeight)
    if (strength <= 0.001) return
    const mars = this.bodies.mars
    const pos = relativeToEye(frame, mars.center)
    if (!this.atmosphereVisible(frame, pos, mars.radius, 1.032)) return
    this.writeMarsAtmo(this.marsAtmoBuffer, frame, strength, isSmall)
    pass.setPipeline(this.pipelines.earthAtmoPipeline)
    pass.setBindGroup(0, this.marsAtmoGroup)
    pass.draw(3)
  }

  drawLoupeMarsAtmosphere(pass: GPURenderPassEncoder, frame: SolarFrame) {
    if (!this.terrain?.getTerrain('mars')) return
    this.writeMarsAtmo(this.loupeMarsAtmoBuffer, frame, 1, false)
    pass.setPipeline(this.pipelines.earthAtmoPipeline)
    pass.setBindGroup(0, this.loupeMarsAtmoGroup)
    pass.draw(3)
  }

  drawPostMotionAtmospheres(
    encoder: GPUCommandEncoder,
    multisampleView: GPUTextureView,
    sceneView: GPUTextureView,
    motionView: GPUTextureView | null,
    depthView: GPUTextureView,
    frame: SolarFrame,
    renderEarth: boolean,
    earthMorph: number,
    clientHeight: number,
    earthSmall: boolean,
    marsSmall: boolean,
  ) {
    let showEarth = false
    if (renderEarth && earthMorph > 0.001) {
      const strength = earthMorph * this.atmoFade(frame, 'earth', clientHeight)
      if (
        strength > 0.001 &&
        this.atmosphereVisible(frame, relativeToEye(frame, this.bodies.earth.center), EARTH_EQUATORIAL_KM, 1.058)
      ) {
        this.writeEarthAtmo(this.earthAtmoBuffer, frame, strength, earthSmall)
        showEarth = true
      }
    }
    let showMars = false
    if (this.terrain?.getTerrain('mars') && this.detailed(frame, 'mars', clientHeight)) {
      const strength = this.atmoFade(frame, 'mars', clientHeight)
      const mars = this.bodies.mars
      if (strength > 0.001 && this.atmosphereVisible(frame, relativeToEye(frame, mars.center), mars.radius, 1.032)) {
        this.writeMarsAtmo(this.marsAtmoBuffer, frame, strength, marsSmall)
        showMars = true
      }
    }
    if (!showEarth && !showMars) return
    // Keep 4x MSAA scene & resolved HDR scene updated so display-only follow-up frames stay intact.
    const msaaPass = encoder.beginRenderPass({
      label: 'Earth/Mars atmospheres to 4x MSAA scene',
      colorAttachments: [
        {
          view: multisampleView,
          resolveTarget: sceneView,
          loadOp: 'load',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: { view: depthView, depthReadOnly: true },
    })
    msaaPass.setPipeline(this.pipelines.earthAtmoPipeline)
    if (showEarth) {
      msaaPass.setBindGroup(0, this.earthAtmoGroup)
      msaaPass.draw(3)
    }
    if (showMars) {
      msaaPass.setBindGroup(0, this.marsAtmoGroup)
      msaaPass.draw(3)
    }
    msaaPass.end()
    if (!motionView) return
    // Overlay crisp depth-tested atmospheres onto the 1x motion-blurred target after encodeMotion.
    const atmoMotionPipeline = this.pipelines.getEarthAtmoMotionPipeline()
    let motionGroups = this.atmoMotionGroups.get(depthView)
    if (!motionGroups) {
      const layout = atmoMotionPipeline.getBindGroupLayout(0)
      motionGroups = {
        earth: this.device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: this.viewBuffer } },
            { binding: 1, resource: { buffer: this.earthAtmoBuffer } },
            { binding: 2, resource: depthView },
          ],
        }),
        mars: this.device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: this.viewBuffer } },
            { binding: 1, resource: { buffer: this.marsAtmoBuffer } },
            { binding: 2, resource: depthView },
          ],
        }),
      }
      this.atmoMotionGroups.set(depthView, motionGroups)
    }
    const motionPass = encoder.beginRenderPass({
      label: 'Earth/Mars atmospheres post-motion',
      colorAttachments: [{ view: motionView, loadOp: 'load', storeOp: 'store' }],
    })
    motionPass.setPipeline(atmoMotionPipeline)
    if (showEarth) {
      motionPass.setBindGroup(0, motionGroups.earth)
      motionPass.draw(3)
    }
    if (showMars) {
      motionPass.setBindGroup(0, motionGroups.mars)
      motionPass.draw(3)
    }
    motionPass.end()
  }

  drawAnnotations(
    pass: GPURenderPassEncoder,
    frame: SolarFrame,
    clientHeight: number,
    width = Math.max(1, Math.round(clientHeight * frame.aspect)),
    height = Math.max(1, clientHeight),
    overview = false,
    flightTarget?: SourceBody | 'earth',
    includeCoverage = false,
    pixelRatio = height / Math.max(1, clientHeight),
  ) {
    for (const body of sources) {
      if (this.terrain?.getTerrain(body) && this.detailed(frame, body, clientHeight)) {
        const isSmall = this.isSmallBody(frame, body, clientHeight)
        this.terrain.drawAnnotation(
          pass,
          body,
          bodyMatrix(frame, this.bodies[body], 1),
          this.bodyReliefFade(frame, body, clientHeight),
          includeCoverage,
          width,
          height,
          isSmall,
          isSmall ? this.bodySmallView(frame, body, width, height) : undefined,
          this.sourceEye(frame, body),
        )
      }
    }
    // Draw opaque non-mesh billboard disks (e.g., Venus, Sun, or unloaded Moon/Mars) with
    // exact per-sample depth and sky-clear geography so foreground bodies occlude markers behind them.
    this.writeViewBuffer(this.annotationViewBuffer, frame, width, height)
    const { meshFlags } = this.writeBodies(
      this.annotationBodyBuffer,
      frame,
      clientHeight,
      pixelRatio,
      overview,
      flightTarget,
    )
    const pipeline = this.pipelines.getBodyAnnotationPipeline(includeCoverage)
    this.drawBillboardRuns(pass, pipeline, this.bodyAnnotationGroup, meshFlags)
  }

  bodyMarkerMetrics(frame: SolarFrame, id: SourceBody | 'earth', clientHeight: number) {
    const body = this.bodies[id]
    const radius = id === 'earth' ? EARTH_EQUATORIAL_KM : body.radius
    const distance = length(subtract(frame.eye, body.center))
    const tanHalf = Math.tan(FOV / 2)
    const h = Math.max(1, clientHeight)
    const scale = (2 * tanHalf * Math.max(0.001, distance / radius - 1)) / h
    const radiusPx = ((radius / Math.max(radius, distance)) * h) / (2 * tanHalf)
    const t = Math.max(0, Math.min(1, (radiusPx - 12) / 22))
    const alpha = t * t * (3 - 2 * t)
    return { scale, alpha }
  }

  sourceMatrix(frame: SolarFrame, body: SourceBody) {
    return bodyMatrix(frame, this.bodies[body], 1)
  }

  sourcePosition(body: SourceBody, point: SourcePoint): Vec3 | null {
    if (!this.terrain) return null
    const rad = Math.PI / 180
    return this.terrain.positionAt(body, point.longitude * rad, point.latitude * rad)
  }

  sourceEye(frame: SolarFrame, body: SourceBody): Vec3 {
    const state = this.bodies[body]
    return worldToGeographic(state, subtract(frame.eye, state.center))
  }

  drawLoupeSky(pass: GPURenderPassEncoder, frame: SolarFrame, nx: number, ny: number, invSx: number, invSy: number) {
    this.writeViewBuffer(this.loupeViewBuffer, frame, LOUPE_TEXTURE_SIZE, LOUPE_TEXTURE_SIZE, nx, ny, invSx, invSy)
    pass.setPipeline(this.pipelines.skyPipeline)
    pass.setBindGroup(0, this.loupeSkyGroup)
    pass.draw(3)
  }

  drawLoupe(
    pass: GPURenderPassEncoder,
    body: SourceBody,
    frame: SolarFrame,
    matrix: Float32Array,
    metresPerPixel: number,
    hdr: boolean,
    pixelRatio: number,
  ) {
    if (this.terrain?.getTerrain(body)) {
      this.terrain.drawLoupe(
        pass,
        body,
        matrix,
        this.sunlight(body),
        this.sourceEye(frame, body),
        metresPerPixel,
        hdr,
        pixelRatio,
        LOUPE_TEXTURE_SIZE,
      )
    }
  }

  labels(frame: SolarFrame): SolarLabel[] {
    const tan = Math.tan(FOV / 2)
    return ids.flatMap(id => {
      if (id === 'moon') return []
      const body = this.bodies[id]
      const [x, y, z] = relativeToEye(frame, body.center)
      const px = 0.5 - x / (2 * z * tan * frame.aspect)
      const py = 0.5 + y / (2 * z * tan)
      if (z >= -frame.near || px < 0 || px > 1 || py < 0 || py > 1) return []
      const distance = length(subtract(frame.eye, body.center)) - body.radius
      if (!this.visiblePoint(frame, px * 2 - 1, 1 - py * 2, id, distance)) return []
      return [{ id, x: px, y: py }]
    })
  }

  private ensureOrbitCoverage(width: number, height: number) {
    const key = `${width},${height}`
    if (key === this.orbitCoverageKey && this.orbitCoverageMsaa && this.orbitAccumMsaa) return
    this.orbitCoverageMsaa?.destroy()
    this.orbitAccumMsaa?.destroy()
    this.orbitCoverageMsaa = this.device.createTexture({
      label: 'Orbit coverage 4x MSAA',
      size: [width, height],
      format: 'rgba8unorm',
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    })
    this.orbitAccumMsaa = this.device.createTexture({
      label: 'Orbit accumulated 4x MSAA',
      size: [width, height],
      format: 'rgba16float',
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    })
    const covMsaaView = this.orbitCoverageMsaa.createView()
    const accumMsaaView = this.orbitAccumMsaa.createView()
    this.orbitCoverageMsaaView = covMsaaView
    this.orbitAccumMsaaView = accumMsaaView
    const accumLayout = this.pipelines.getOrbitAccumPipeline().getBindGroupLayout(0)
    this.orbitAccumGroups = this.orbitBatchBuffers.map(buffer =>
      this.device.createBindGroup({
        layout: accumLayout,
        entries: [
          { binding: 0, resource: { buffer } },
          { binding: 1, resource: covMsaaView },
        ],
      }),
    )
    this.orbitCoverageKey = key
  }

  prepareOrbits(
    encoder: GPUCommandEncoder,
    depthView: GPUTextureView,
    width: number,
    height: number,
    frame: SolarFrame,
    pixelRatio: number,
  ): GPUTextureView | null {
    if (!this.orbits.length) return null
    this.ensureOrbitCoverage(width, height)
    const { data, firstVertices, vertexCounts } = this.orbitGeometry
    const size = this.orbitGeometry.write(frame, width, height, pixelRatio)
    if (!size) return null
    this.device.queue.writeBuffer(this.orbitBuffer, 0, data, 0, size)
    const orbitCoveragePipelines = this.pipelines.getOrbitCoveragePipelines()
    const orbitAccumPipeline = this.pipelines.getOrbitAccumPipeline()
    const covMsaaView = this.orbitCoverageMsaaView!
    const accumMsaaView = this.orbitAccumMsaaView!
    let coverageDepthGroup = this.orbitDepthGroups.get(depthView)
    if (!coverageDepthGroup) {
      coverageDepthGroup = this.device.createBindGroup({
        layout: orbitCoveragePipelines[0].getBindGroupLayout(0),
        entries: [{ binding: 0, resource: depthView }],
      })
      this.orbitDepthGroups.set(depthView, coverageDepthGroup)
    }
    let accumulated = false
    for (let batch = 0; batch < this.orbitBatchBuffers.length; batch++) {
      const firstPath = batch * 4
      const endPath = Math.min(firstPath + 4, this.orbits.length)
      let active = false
      for (let path = firstPath; path < endPath; path++) {
        if (vertexCounts[path]) {
          active = true
          break
        }
      }
      if (!active) continue
      this.orbitBatchScratch.fill(0)
      const covPass = encoder.beginRenderPass({
        label: `Orbit coverage batch ${batch}`,
        colorAttachments: [
          {
            view: covMsaaView,
            clearValue: [0, 0, 0, 0],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      })
      covPass.setVertexBuffer(0, this.orbitBuffer)
      for (let path = firstPath; path < endPath; path++) {
        const vertexCount = vertexCounts[path]
        if (!vertexCount) continue
        const channel = path - firstPath
        const color = colors[this.orbits[path].id]
        const colorOffset = channel * 4
        writeFloat4(this.orbitBatchScratch, colorOffset, color[0], color[1], color[2], 0.42)
        covPass.setPipeline(orbitCoveragePipelines[channel])
        covPass.setBindGroup(0, coverageDepthGroup)
        covPass.draw(vertexCount, 1, firstVertices[path], 0)
      }
      covPass.end()
      this.device.queue.writeBuffer(this.orbitBatchBuffers[batch], 0, this.orbitBatchScratch)
      const accumPass = encoder.beginRenderPass({
        label: `Orbit accumulate batch ${batch}`,
        colorAttachments: [
          {
            view: accumMsaaView,
            clearValue: [0, 0, 0, 0],
            loadOp: accumulated ? 'load' : 'clear',
            storeOp: 'store',
          },
        ],
      })
      accumPass.setPipeline(orbitAccumPipeline)
      accumPass.setBindGroup(0, this.orbitAccumGroups[batch])
      accumPass.draw(3)
      accumPass.end()
      accumulated = true
    }
    return accumMsaaView
  }

  visiblePoint(frame: SolarFrame, nx: number, ny: number, focus: BodyId, distance: number) {
    const ray = sceneRay(frame, nx, ny)
    return !ids.some(id => {
      if (id === focus) return false
      const body = this.bodies[id]
      return raySphere(frame.eye, ray, body.center, body.radius) < distance
    })
  }

  pickSource(frame: SolarFrame, body: SourceBody, nx: number, ny: number, clientHeight = 1000): SourcePoint | null {
    const terrain = this.terrain?.getTerrain(body)
    if (!terrain) return null
    const state = this.bodies[body]
    const ray = sceneRay(frame, nx, ny)
    if (!Number.isFinite(raySphere(frame.eye, ray, state.center, terrain.radius + 100))) return null
    const eye = worldToGeographic(state, subtract(frame.eye, state.center))
    const direction = worldToGeographic(state, ray)
    const radiusCss = this.bodyRadiusCss(frame, body, clientHeight)
    const reliefFade = this.bodyReliefFade(frame, body, clientHeight)
    const distance =
      radiusCss < SMALL_PLANET_CSS_PX
        ? raySphere(eye, direction, [0, 0, 0], terrain.radius)
        : pickTerrain(terrain, eye, direction, reliefFade)
    if (!Number.isFinite(distance) || !this.visiblePoint(frame, nx, ny, body, distance)) return null
    const [x, y, z] = add(eye, scale(direction, distance))
    return {
      longitude: (Math.atan2(x, z) * 180) / Math.PI,
      latitude: (Math.atan2(y, Math.hypot(x, z)) * 180) / Math.PI,
    }
  }

  destroy() {
    this.controller.abort()
    this.terrain?.destroy()
    if (this.skyOwned) this.skyTexture.destroy()
    this.viewBuffer.destroy()
    this.annotationViewBuffer.destroy()
    this.loupeViewBuffer.destroy()
    this.earthAtmoBuffer.destroy()
    this.loupeEarthAtmoBuffer.destroy()
    this.marsAtmoBuffer.destroy()
    this.loupeMarsAtmoBuffer.destroy()
    this.haloBuffer.destroy()
    this.bodyBuffer.destroy()
    this.annotationBodyBuffer.destroy()
    this.orbitBuffer.destroy()
    this.orbitBatchBuffers.forEach(buffer => buffer.destroy())
    this.orbitCoverageMsaa?.destroy()
    this.orbitAccumMsaa?.destroy()
  }
}

function intersectsBlock(block: { min: Vec3; max: Vec3 }, eye: Vec3, ray: Vec3, nearest: number, pad = 0) {
  return intersectsAabb(block.min, block.max, eye, ray, nearest, pad + 1e-6, 1e-12)
}

// Ray/triangle intersection on the CPU picking mesh (including smooth radial relief taper
// across [SMALL_PLANET_CSS_PX, 65] CSS px), accelerated by 8x8-cell blocks.
function pickTerrain(
  { columns, indices, positions, blocks, radius }: PlanetPickingMesh,
  eye: Vec3,
  ray: Vec3,
  reliefFade = 1,
) {
  const [ox, oy, oz] = eye,
    [dx, dy, dz] = ray
  const tapered = reliefFade < 1
  const blockPad = tapered ? 80 : 0
  let nearest = Infinity
  for (const block of blocks) {
    if (!intersectsBlock(block, eye, ray, nearest, blockPad)) continue
    for (let row = block.y; row < block.endY; row++) {
      const rowStart = row * columns
      const end = (rowStart + block.endX) * 6
      for (let i = (rowStart + block.x) * 6; i < end; i += 3) {
        const a = indices[i] * 3,
          b = indices[i + 1] * 3,
          c = indices[i + 2] * 3
        let ax = positions[a],
          ay = positions[a + 1],
          az = positions[a + 2]
        let bx = positions[b],
          by = positions[b + 1],
          bz = positions[b + 2]
        let cx = positions[c],
          cy = positions[c + 1],
          cz = positions[c + 2]
        if (tapered) {
          const sa = reliefFade + (1 - reliefFade) * (radius / Math.hypot(ax, ay, az))
          const sb = reliefFade + (1 - reliefFade) * (radius / Math.hypot(bx, by, bz))
          const sc = reliefFade + (1 - reliefFade) * (radius / Math.hypot(cx, cy, cz))
          ax *= sa
          ay *= sa
          az *= sa
          bx *= sb
          by *= sb
          bz *= sb
          cx *= sc
          cy *= sc
          cz *= sc
        }
        const ex = bx - ax,
          ey = by - ay,
          ez = bz - az
        const fx = cx - ax,
          fy = cy - ay,
          fz = cz - az
        const px = dy * fz - dz * fy,
          py = dz * fx - dx * fz,
          pz = dx * fy - dy * fx
        const determinant = ex * px + ey * py + ez * pz
        if (Math.abs(determinant) < 1e-8) continue
        const sx = ox - ax,
          sy = oy - ay,
          sz = oz - az
        const u = (sx * px + sy * py + sz * pz) / determinant
        if (u < -1e-8 || u > 1 + 1e-8) continue
        const qx = sy * ez - sz * ey,
          qy = sz * ex - sx * ez,
          qz = sx * ey - sy * ex
        const v = (dx * qx + dy * qy + dz * qz) / determinant
        if (v < -1e-8 || u + v > 1 + 1e-8) continue
        const distance = (fx * qx + fy * qy + fz * qz) / determinant
        if (distance > 0 && distance < nearest) nearest = distance
      }
    }
  }
  return nearest
}
