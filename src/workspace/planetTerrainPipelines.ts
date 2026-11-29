import { joinWgsl, shaderModule } from '../shader-test/gpu.ts'
import { getPipelineCompileQueue } from '../shader-test/pipeline-queue.ts'
import { CUBE_INSTANCE_FLOATS } from '../shader-test/quadtreeLod.ts'
import colorWgsl from '../shader-test/shaders/color.wgsl?raw'
import contoursWgsl from '../shader-test/shaders/contours.wgsl?raw'
import quadWgsl from '../shader-test/shaders/quad.wgsl?raw'
import { VIRTUAL_TILE_GUTTER, VIRTUAL_TILE_INNER, VIRTUAL_TILE_SIZE } from '../shader-test/virtual-tiles.ts'
import { getPlanetCache } from './planetTerrainAssets.ts'
import { PLANET_TILE_BASE_COLS, PLANET_TILE_BASE_ROWS, planetTilePairCapacity } from './planetTiles.ts'
import planetAnnotationWgsl from './shaders/planet-annotation.wgsl?raw'
import planetCommonWgsl from './shaders/planet-common.wgsl?raw'
import planetTerrainWgsl from './shaders/planet-terrain.wgsl?raw'

const surfaceShader = joinWgsl(colorWgsl, contoursWgsl, quadWgsl, planetCommonWgsl, planetTerrainWgsl)
const annotationShader = joinWgsl(planetCommonWgsl, planetAnnotationWgsl)

export type PlanetPipelines = {
  layout: GPUBindGroupLayout
  annotationLayout: GPUBindGroupLayout
  smallAnnotationLayout: GPUBindGroupLayout
  surface: GPURenderPipeline
  getSurfaceSmall: () => GPURenderPipeline
  getAnnotation: (includeCoverage: boolean) => GPURenderPipeline
  getAnnotationSmall: (includeCoverage: boolean) => GPURenderPipeline
}

export function getPlanetPipelines(device: GPUDevice): Promise<PlanetPipelines> {
  const cache = getPlanetCache(device)
  if (!cache.pipelines) {
    const pending = compilePlanetPipelines(device)
    cache.pipelines = pending
    void pending.catch(() => {
      if (cache.pipelines === pending) cache.pipelines = undefined
    })
  }
  return cache.pipelines
}

function createPlanetPipelineLayouts(device: GPUDevice) {
  const vertexBuffers: GPUVertexBufferLayout[] = [
    { arrayStride: 12, stepMode: 'vertex', attributes: [{ shaderLocation: 0, format: 'float32x3', offset: 0 }] },
    {
      arrayStride: CUBE_INSTANCE_FLOATS * 4,
      stepMode: 'instance',
      attributes: [
        { shaderLocation: 1, format: 'float32x2', offset: 0 },
        { shaderLocation: 2, format: 'float32', offset: 8 },
        { shaderLocation: 3, format: 'uint32', offset: 12 },
        { shaderLocation: 4, format: 'float32', offset: 16 },
        { shaderLocation: 5, format: 'float32', offset: 20 },
      ],
    },
  ]
  const vf = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT
  const bindLayout = device.createBindGroupLayout({
    label: 'Planetary DEM resources',
    entries: [
      { binding: 0, visibility: vf, buffer: { type: 'uniform' } },
      { binding: 1, visibility: vf, texture: { sampleType: 'float' } },
      { binding: 2, visibility: vf, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint' } },
      {
        binding: 6,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    ],
  })
  const smallAnnotationLayout = device.createBindGroupLayout({
    label: 'Planetary analytic annotation resources',
    entries: [{ binding: 0, visibility: vf, buffer: { type: 'uniform' } }],
  })
  const annotationLayout = device.createBindGroupLayout({
    label: 'Planetary DEM annotation resources',
    entries: [
      { binding: 0, visibility: vf, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, texture: { sampleType: 'float' } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, sampler: { type: 'filtering' } },
    ],
  })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindLayout] })
  const smallAnnotationPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [smallAnnotationLayout] })
  const annotationPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [annotationLayout] })
  const surfaceConstants = {
    PLANET_TILE_PAIRS: planetTilePairCapacity(device),
    VIRTUAL_TILE_SIZE,
    VIRTUAL_TILE_INNER,
    VIRTUAL_TILE_GUTTER,
    PLANET_TILE_BASE_COLS,
    PLANET_TILE_BASE_ROWS,
  }
  return {
    vertexBuffers,
    bindLayout,
    smallAnnotationLayout,
    annotationLayout,
    layout,
    smallAnnotationPipelineLayout,
    annotationPipelineLayout,
    surfaceConstants,
  }
}

function compilePlanetPipelines(device: GPUDevice): Promise<PlanetPipelines> {
  const configuration = createPlanetPipelineLayouts(device)
  const { bindLayout, annotationLayout, smallAnnotationLayout, layout, vertexBuffers, surfaceConstants } = configuration
  return shaderModule(device, 'Planetary DEM terrain shader', surfaceShader).then(async module => {
    const surface = await device.createRenderPipelineAsync({
      label: 'Planetary DEM terrain',
      layout,
      vertex: { module, entryPoint: 'vertexMain', buffers: vertexBuffers },
      fragment: {
        module,
        entryPoint: 'fragmentMain',
        targets: [{ format: 'rgba16float' }],
        constants: surfaceConstants,
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      multisample: { count: 4 },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    })
    const compileQueue = getPipelineCompileQueue(device)
    const surfaceSmallDeferred = compileQueue.register(42, () => ({
      label: 'Planetary DEM small per-sample sphere',
      layout,
      vertex: { module, entryPoint: 'smallVertex' },
      fragment: {
        module,
        entryPoint: 'smallFragment',
        targets: [{ format: 'rgba16float' }],
        constants: surfaceConstants,
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: 4 },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    }))
    return {
      layout: bindLayout,
      annotationLayout,
      smallAnnotationLayout,
      surface,
      getSurfaceSmall: () => surfaceSmallDeferred.get(),
      ...registerPlanetAnnotations(device, compileQueue, module, configuration),
    }
  })
}

function registerPlanetAnnotations(
  device: GPUDevice,
  compileQueue: ReturnType<typeof getPipelineCompileQueue>,
  module: GPUShaderModule,
  {
    annotationPipelineLayout,
    smallAnnotationPipelineLayout,
    vertexBuffers,
  }: ReturnType<typeof createPlanetPipelineLayouts>,
) {
  let annotationModule: GPUShaderModule | undefined
  const getAnnotationModule = () =>
    (annotationModule ??= device.createShaderModule({
      label: 'Planetary DEM annotation shader',
      code: annotationShader,
    }))
  const annotationDeferred = compileQueue.register(62, () => {
    const annMod = getAnnotationModule()
    return {
      label: 'Planetary DEM annotations',
      layout: annotationPipelineLayout,
      vertex: { module: annMod, entryPoint: 'vertexMain', buffers: vertexBuffers },
      fragment: { module: annMod, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      multisample: { count: 4 },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    }
  })
  const annotationSmallDeferred = compileQueue.register(64, () => ({
    label: 'Planetary DEM small per-sample annotations',
    layout: smallAnnotationPipelineLayout,
    vertex: { module, entryPoint: 'smallVertex' },
    fragment: { module, entryPoint: 'smallAnnotationFragment', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    multisample: { count: 4 },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
  }))
  const annotationCoverageDeferred = compileQueue.register(82, () => {
    const annMod = getAnnotationModule()
    return {
      label: 'Planetary DEM annotations with coverage mask',
      layout: annotationPipelineLayout,
      vertex: { module: annMod, entryPoint: 'vertexMain', buffers: vertexBuffers },
      fragment: {
        module: annMod,
        entryPoint: 'fragmentCoverageMain',
        targets: [{ format: 'rgba16float' }, { format: 'rg8unorm' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      multisample: { count: 4 },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    }
  })
  const annotationSmallCoverageDeferred = compileQueue.register(84, () => ({
    label: 'Planetary DEM small per-sample annotations with coverage mask',
    layout: smallAnnotationPipelineLayout,
    vertex: { module, entryPoint: 'smallVertex' },
    fragment: {
      module,
      entryPoint: 'smallAnnotationCoverageFragment',
      targets: [{ format: 'rgba16float' }, { format: 'rg8unorm' }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    multisample: { count: 4 },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
  }))
  return {
    getAnnotationSmall: (includeCoverage: boolean) =>
      includeCoverage ? annotationSmallCoverageDeferred.get() : annotationSmallDeferred.get(),
    getAnnotation: (includeCoverage: boolean) =>
      includeCoverage ? annotationCoverageDeferred.get() : annotationDeferred.get(),
  }
}
