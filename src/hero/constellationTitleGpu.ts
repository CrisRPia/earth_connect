import { joinWgsl, shaderModule } from '../shader-test/gpu.ts'
import {
  STAGE_RECT_LAYOUT,
  TITLE_COUNTS_LAYOUT,
  TITLE_TIMING_LAYOUT,
  TITLE_UNIFORM_LAYOUT,
  TITLE_VIEWPORT_LAYOUT,
  VIEW_BOX_META_LAYOUT,
} from '../shader-test/wgslLayouts.generated.ts'
import type { BlackHoleGeometry } from './blackHoleLens.ts'
import { STAR_TINT_RGB } from './constellationData.ts'
import titleWgsl from './constellationTitle.wgsl?raw'
import noiseWgsl from './noise.wgsl?raw'

const titleShader = joinWgsl(noiseWgsl, titleWgsl)

export type TitleStageRect = {
  leftPx: number
  topPx: number
  widthPx: number
  heightPx: number
}

export type CanvasBounds = { left: number; top: number; width: number; height: number }
export type ViewPoint = { x: number; y: number }

export type TitleFrame = {
  canvasRect: CanvasBounds
  width: number
  height: number
  ratio: number
  timeSeconds: number
  reducedMotion: boolean
  opacity?: number
  blackHole?: BlackHoleGeometry
}

export const NO_PARALLAX = { x: 0, y: 0 } as const
export const STAR_FLOATS = 8 // StarGpu: pos(2), mag(1), phase(1), color(3), spiked(1)
export const EDGE_FLOATS = 8

const { viewport, stage, view, timing, counts } = TITLE_UNIFORM_LAYOUT.offsets
const viewportOffsets = TITLE_VIEWPORT_LAYOUT.offsets
const stageOffsets = STAGE_RECT_LAYOUT.offsets
const viewOffsets = VIEW_BOX_META_LAYOUT.offsets
const timingOffsets = TITLE_TIMING_LAYOUT.offsets
const countsOffsets = TITLE_COUNTS_LAYOUT.offsets

export function createTitleUniformData(viewWidth: number, viewHeight: number, fieldPad: number, dustCount: number) {
  const out = new Float32Array(TITLE_UNIFORM_LAYOUT.floatSize)
  out[view + viewOffsets.size] = viewWidth
  out[view + viewOffsets.size + 1] = viewHeight
  out[view + viewOffsets.fieldPad] = fieldPad
  out[counts + countsOffsets.particleCount] = dustCount
  return out
}

export function writeTitleFrameUniforms(
  out: Float32Array,
  stageRect: TitleStageRect,
  frame: TitleFrame,
  dt: number,
  outlineShiftX: number,
  outlineShiftY: number,
) {
  out[viewport + viewportOffsets.sizePx] = frame.width
  out[viewport + viewportOffsets.sizePx + 1] = frame.height
  out[viewport + viewportOffsets.dpr] = frame.ratio
  out[viewport + viewportOffsets.opacity] = frame.opacity ?? 1
  out[stage + stageOffsets.originPx] = stageRect.leftPx
  out[stage + stageOffsets.originPx + 1] = stageRect.topPx
  out[stage + stageOffsets.sizePx] = stageRect.widthPx
  out[stage + stageOffsets.sizePx + 1] = stageRect.heightPx
  out[timing + timingOffsets.timeSeconds] = frame.timeSeconds
  out[timing + timingOffsets.dt] = dt
  out[timing + timingOffsets.outlineShift] = outlineShiftX
  out[timing + timingOffsets.outlineShift + 1] = outlineShiftY
  out[counts + countsOffsets.reducedMotion] = frame.reducedMotion ? 1 : 0
}

export function initStarRecord(
  out: Float32Array,
  offset: number,
  star: {
    x: number
    y: number
    mag: 1 | 2 | 3
    tint: keyof typeof STAR_TINT_RGB
    delay: number
  },
  spiked: boolean,
): number {
  const rgb = STAR_TINT_RGB[star.tint]
  out[offset] = star.x
  out[offset + 1] = star.y
  out[offset + 2] = star.mag
  out[offset + 3] = star.delay * 1.37
  out[offset + 4] = rgb[0]
  out[offset + 5] = rgb[1]
  out[offset + 6] = rgb[2]
  out[offset + 7] = spiked ? 1 : 0
  return offset + STAR_FLOATS
}

export type CtaPipelines = {
  ctaDustCompute: GPUComputePipeline
  ctaDustLayout: GPUBindGroupLayout
  ctaDustRender: GPURenderPipeline
  ctaEdgeRender: GPURenderPipeline
  ctaStarRender: GPURenderPipeline
  ctaRenderLayout: GPUBindGroupLayout
}

export type TitlePipelines = {
  velCompute: GPUComputePipeline
  velLayout: GPUBindGroupLayout
  dustCompute: GPUComputePipeline
  dustLayout: GPUBindGroupLayout
  dustRender: GPURenderPipeline
  edgeRender: GPURenderPipeline
  starRender: GPURenderPipeline
  renderLayout: GPUBindGroupLayout
  cta?: CtaPipelines
}

export type TitlePipelineTarget = {
  format?: GPUTextureFormat
  sampleCount?: 1 | 4
  hasDepth?: boolean
  includeCta?: boolean
}

const pipelineCache = new WeakMap<GPUDevice, Map<string, Promise<TitlePipelines>>>()

export function getTitlePipelines(device: GPUDevice, target: TitlePipelineTarget = {}): Promise<TitlePipelines> {
  const format = target.format ?? 'rgba16float'
  const sampleCount = target.sampleCount ?? 4
  const hasDepth = target.hasDepth ?? true
  const includeCta = target.includeCta ?? true
  const key = `${format}:${sampleCount}:${hasDepth ? 'd' : 'nd'}:${includeCta ? 'cta' : 'title'}`

  let byKey = pipelineCache.get(device)
  if (!byKey) {
    byKey = new Map()
    pipelineCache.set(device, byKey)
  }
  let pending = byKey.get(key)
  if (!pending) {
    pending = createTitlePipelines(device, { format, sampleCount, hasDepth, includeCta })
    byKey.set(key, pending)
    void pending.catch(() => {
      if (byKey?.get(key) === pending) byKey.delete(key)
    })
  }
  return pending
}

async function createTitlePipelines(
  device: GPUDevice,
  { format, sampleCount, hasDepth, includeCta }: Required<TitlePipelineTarget>,
): Promise<TitlePipelines> {
  const module = await shaderModule(device, 'Hero constellation title shader', titleShader)

  const velLayout = device.createBindGroupLayout({
    label: 'Hero title velocity compute layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
      {
        binding: 3,
        visibility: GPUShaderStage.COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba16float' },
      },
    ],
  })
  const dustLayout = device.createBindGroupLayout({
    label: 'Hero title dust compute layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
    ],
  })
  const vf = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT
  const renderLayout = device.createBindGroupLayout({
    label: 'Hero title render layout',
    entries: [
      { binding: 0, visibility: vf, buffer: { type: 'uniform' } },
      { binding: 1, visibility: vf, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: vf, sampler: { type: 'filtering' } },
      { binding: 3, visibility: vf, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 6, visibility: vf, texture: { sampleType: 'float' } },
    ],
  })

  const additive: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'one' },
    alpha: { srcFactor: 'zero', dstFactor: 'one' },
  }
  const depthStencil: GPUDepthStencilState | undefined = hasDepth
    ? {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'always',
      }
    : undefined
  const renderPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [renderLayout] })
  const makeRender = (label: string, layout: GPUPipelineLayout, vertexEntry: string, fragmentEntry: string) =>
    device.createRenderPipelineAsync({
      label,
      layout,
      multisample: { count: sampleCount },
      vertex: { module, entryPoint: vertexEntry },
      fragment: { module, entryPoint: fragmentEntry, targets: [{ format, blend: additive }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil,
    })
  const ctaPromise = includeCta ? createCtaPipelines(device, module, makeRender) : undefined

  const [velCompute, dustCompute, dustRender, edgeRender, starRender, cta] = await Promise.all([
    device.createComputePipelineAsync({
      label: 'Hero title fluid velocity compute',
      layout: device.createPipelineLayout({ bindGroupLayouts: [velLayout] }),
      compute: { module, entryPoint: 'velCompute' },
    }),
    device.createComputePipelineAsync({
      label: 'Hero title stardust particle compute',
      layout: device.createPipelineLayout({ bindGroupLayouts: [dustLayout] }),
      compute: { module, entryPoint: 'dustCompute' },
    }),
    makeRender('Hero title stardust particle render', renderPipelineLayout, 'dustVertex', 'dustFragment'),
    makeRender('Hero title constellation edges render', renderPipelineLayout, 'edgeVertex', 'edgeFragment'),
    makeRender('Hero title HDR stars render', renderPipelineLayout, 'starVertex', 'starFragment'),
    ctaPromise,
  ])

  return {
    velCompute,
    velLayout,
    dustCompute,
    dustLayout,
    dustRender,
    edgeRender,
    starRender,
    renderLayout,
    cta,
  }
}

async function createCtaPipelines(
  device: GPUDevice,
  module: GPUShaderModule,
  makeRender: (
    label: string,
    layout: GPUPipelineLayout,
    vertexEntry: string,
    fragmentEntry: string,
  ) => Promise<GPURenderPipeline>,
): Promise<CtaPipelines> {
  const vf = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT
  const ctaDustLayout = device.createBindGroupLayout({
    label: 'Hero CTA dust compute layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  })
  const ctaRenderLayout = device.createBindGroupLayout({
    label: 'Hero CTA render layout',
    entries: [
      { binding: 0, visibility: vf, buffer: { type: 'uniform' } },
      { binding: 1, visibility: vf, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: vf, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 7, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
    ],
  })
  const ctaRenderPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [ctaRenderLayout] })
  const [ctaDustCompute, ctaDustRender, ctaEdgeRender, ctaStarRender] = await Promise.all([
    device.createComputePipelineAsync({
      label: 'Hero CTA stardust particle compute',
      layout: device.createPipelineLayout({ bindGroupLayouts: [ctaDustLayout] }),
      compute: { module, entryPoint: 'ctaDustCompute' },
    }),
    makeRender('Hero CTA stardust particle render', ctaRenderPipelineLayout, 'ctaDustVertex', 'dustFragment'),
    makeRender('Hero CTA constellation edges render', ctaRenderPipelineLayout, 'edgeVertex', 'ctaEdgeFragment'),
    makeRender('Hero CTA HDR stars render', ctaRenderPipelineLayout, 'ctaStarVertex', 'starFragment'),
  ])
  return { ctaDustCompute, ctaDustLayout, ctaDustRender, ctaEdgeRender, ctaStarRender, ctaRenderLayout }
}
