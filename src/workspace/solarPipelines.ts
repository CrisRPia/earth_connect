import { joinWgsl, shaderModule } from '../shader-test/gpu.ts'
import { getPipelineCompileQueue } from '../shader-test/pipeline-queue.ts'
import fullscreenWgsl from '../shader-test/shaders/fullscreen.wgsl?raw'
import solarAtmoCoreWgsl from './shaders/solar-atmo-core.wgsl?raw'
import solarAtmoMotionWgsl from './shaders/solar-atmo-motion.wgsl?raw'
import solarAtmoWgsl from './shaders/solar-atmo.wgsl?raw'
import solarBodyWgsl from './shaders/solar-body.wgsl?raw'
import solarCommonWgsl from './shaders/solar-common.wgsl?raw'
import solarHaloWgsl from './shaders/solar-halo.wgsl?raw'
import solarOrbitAccumWgsl from './shaders/solar-orbit-accum.wgsl?raw'
import solarOrbitWgsl from './shaders/solar-orbit.wgsl?raw'
import solarSkyWgsl from './shaders/solar-sky.wgsl?raw'

const skyShader = joinWgsl(fullscreenWgsl, solarCommonWgsl, solarSkyWgsl)
const bodyShader = joinWgsl(solarCommonWgsl, solarBodyWgsl)
const haloShader = joinWgsl(fullscreenWgsl, solarCommonWgsl, solarHaloWgsl)
const earthAtmoCore = joinWgsl(fullscreenWgsl, solarCommonWgsl, solarAtmoCoreWgsl)
const earthAtmoShader = joinWgsl(earthAtmoCore, solarAtmoWgsl)
const earthAtmoMotionShader = joinWgsl(earthAtmoCore, solarAtmoMotionWgsl)
const orbitShader = solarOrbitWgsl
const orbitCompositeShader = joinWgsl(fullscreenWgsl, solarOrbitAccumWgsl)

export type SolarPipelines = {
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

export function getSolarPipelines(device: GPUDevice): Promise<SolarPipelines> {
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
    ...registerSolarAnnotationPipelines(device, compileQueue, body, bodyAnnotationPipelineLayout, {
      color,
      depth,
      additive,
    }),
    ...registerOrbitPipelines(device, compileQueue, color),
  }
}

function registerSolarAnnotationPipelines(
  device: GPUDevice,
  compileQueue: ReturnType<typeof getPipelineCompileQueue>,
  body: GPUShaderModule,
  bodyAnnotationPipelineLayout: GPUPipelineLayout,
  {
    color,
    depth,
    additive,
  }: {
    color: GPUColorTargetState
    depth: GPUDepthStencilState
    additive: GPUBlendState
  },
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
