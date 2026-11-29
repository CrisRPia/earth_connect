import { joinWgsl, shaderModule } from './gpu.ts'
import { getPipelineCompileQueue } from './pipeline-queue.ts'
import { motionBlurShader } from './motion-blur.ts'
import bloomWgsl from './shaders/bloom.wgsl?raw'
import colorWgsl from './shaders/color.wgsl?raw'
import compositionWgsl from './shaders/composition.wgsl?raw'
import coverageWgsl from './shaders/coverage.wgsl?raw'
import cursorWgsl from './shaders/cursor.wgsl?raw'
import equalEarthWgsl from './shaders/equal-earth.wgsl?raw'
import fullscreenWgsl from './shaders/fullscreen.wgsl?raw'
import loupeWgsl from './shaders/loupe.wgsl?raw'
import postUniformsWgsl from './shaders/post-uniforms.wgsl?raw'
import presentationWgsl from './shaders/presentation.wgsl?raw'
import quadWgsl from './shaders/quad.wgsl?raw'
import reticleWgsl from './shaders/reticle.wgsl?raw'

const bloomShader = joinWgsl(fullscreenWgsl, bloomWgsl)
const compositionShader = joinWgsl(fullscreenWgsl, postUniformsWgsl, colorWgsl, coverageWgsl, compositionWgsl)
const presentationShader = joinWgsl(
  fullscreenWgsl,
  postUniformsWgsl,
  colorWgsl,
  equalEarthWgsl,
  reticleWgsl,
  presentationWgsl,
)
const cursorShader = joinWgsl(quadWgsl, cursorWgsl)
const loupeShader = joinWgsl(colorWgsl, quadWgsl, loupeWgsl)
const backdropBlitShader = joinWgsl(
  fullscreenWgsl,
  `
@group(0) @binding(0) var backdropTex: texture_2d<f32>;

@fragment fn backdropBlitFragment(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return textureLoad(backdropTex, vec2i(pos.xy), 0);
}
`,
)

export type PostPipelines = {
  bloom: GPURenderPipeline
  composition: GPURenderPipeline
  presentation: GPURenderPipeline
  getCursor: () => GPURenderPipeline
  getLoupe: () => GPURenderPipeline
  getMotion?: () => GPURenderPipeline
  getStaticResolve?: () => GPURenderPipeline
  backdropBlit?: GPURenderPipeline
}

const postPipelines = new WeakMap<GPUDevice, Map<string, Promise<PostPipelines>>>()

export function getPostPipelines(
  device: GPUDevice,
  format: GPUTextureFormat,
  reverseDepth: boolean,
): Promise<PostPipelines> {
  const byKey = postPipelines.get(device) ?? new Map<string, Promise<PostPipelines>>()
  postPipelines.set(device, byKey)
  const key = `${format}:${reverseDepth}`
  const cached = byKey.get(key)
  if (cached) return cached
  const pending = compilePostPipelines(device, format, reverseDepth)
  byKey.set(key, pending)
  void pending.catch(() => {
    if (byKey.get(key) === pending) byKey.delete(key)
  })
  return pending
}

async function compilePostPipelines(
  device: GPUDevice,
  format: GPUTextureFormat,
  reverseDepth: boolean,
): Promise<PostPipelines> {
  const [bloom, composition, presentation, backdropBlit] = await Promise.all([
    shaderModule(device, 'Bloom WGSL', bloomShader),
    shaderModule(device, 'Composition WGSL', compositionShader),
    shaderModule(device, 'Presentation WGSL', presentationShader),
    reverseDepth ? shaderModule(device, 'Hero backdrop blit WGSL', backdropBlitShader) : undefined,
  ])
  const vertex = (module: GPUShaderModule, entryPoint = 'screenVertex') => ({ module, entryPoint })
  const alphaBlend: GPUBlendState = {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  }
  const [bp, cp, pp, bbp] = await Promise.all([
    device.createRenderPipelineAsync({
      label: 'HDR bloom',
      layout: 'auto',
      vertex: vertex(bloom),
      fragment: { module: bloom, entryPoint: 'bloomFragment', targets: [{ format: 'rgba16float' }] },
    }),
    device.createRenderPipelineAsync({
      label: 'Cached tone map and coverage',
      layout: 'auto',
      vertex: vertex(composition),
      fragment: { module: composition, entryPoint: 'compositeFragment', targets: [{ format }] },
    }),
    device.createRenderPipelineAsync({
      label: 'Cached image and surface markers',
      layout: 'auto',
      vertex: vertex(presentation),
      fragment: { module: presentation, entryPoint: 'presentFragment', targets: [{ format }] },
    }),
    backdropBlit
      ? device.createRenderPipelineAsync({
          label: 'Hero cached backdrop blit',
          layout: 'auto',
          vertex: vertex(backdropBlit),
          fragment: {
            module: backdropBlit,
            entryPoint: 'backdropBlitFragment',
            targets: [{ format: 'rgba16float' }],
          },
          multisample: { count: 4 },
          depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
        })
      : undefined,
  ])
  let motionModule: GPUShaderModule | undefined
  const getMotionModule = () =>
    (motionModule ??= device.createShaderModule({ label: 'Camera motion blur WGSL', code: motionBlurShader }))
  const compileQueue = getPipelineCompileQueue(device)
  const cursorDeferred = compileQueue.register(10, () => {
    const mod = device.createShaderModule({ label: 'Cursor WGSL', code: cursorShader })
    return {
      label: 'Space cursor',
      layout: 'auto',
      vertex: vertex(mod, 'cursorVertex'),
      fragment: { module: mod, entryPoint: 'cursorFragment', targets: [{ format, blend: alphaBlend }] },
    }
  })
  const motionDeferred = reverseDepth
    ? compileQueue.register(30, () => ({
        label: 'Depth-aware camera motion blur',
        layout: 'auto',
        vertex: vertex(getMotionModule()),
        fragment: {
          module: getMotionModule(),
          entryPoint: 'blurFragment',
          targets: [{ format: 'rgba16float' }],
        },
      }))
    : undefined
  const staticResolveDeferred = reverseDepth
    ? compileQueue.register(50, () => ({
        label: 'Per-sample static marker and orbit resolve',
        layout: 'auto',
        vertex: vertex(getMotionModule()),
        fragment: {
          module: getMotionModule(),
          entryPoint: 'staticResolveFragment',
          targets: [{ format: 'rgba16float' }],
        },
      }))
    : undefined
  const loupeDeferred = compileQueue.register(55, () => {
    const mod = device.createShaderModule({ label: 'Optical loupe WGSL', code: loupeShader })
    return {
      label: 'Optical loupe',
      layout: 'auto',
      vertex: vertex(mod, 'loupeVertex'),
      fragment: { module: mod, entryPoint: 'loupeFragment', targets: [{ format, blend: alphaBlend }] },
    }
  })
  return {
    bloom: bp,
    composition: cp,
    presentation: pp,
    getCursor: () => cursorDeferred.get(),
    getLoupe: () => loupeDeferred.get(),
    getMotion: motionDeferred ? () => motionDeferred.get() : undefined,
    getStaticResolve: staticResolveDeferred ? () => staticResolveDeferred.get() : undefined,
    backdropBlit: bbp,
  }
}
