import { FOV } from '../shader-test/geometry.ts'
import { shaderModule } from '../shader-test/gpu.ts'
import {
  BRIDGE_TIMING_LAYOUT,
  BRIDGE_UNIFORM_LAYOUT,
  BRIDGE_VIEWPORT_LAYOUT,
} from '../shader-test/wgslLayouts.generated.ts'
import {
  add,
  dot,
  length,
  normalized,
  relativeToEye,
  scale,
  subtract,
  type SolarFrame,
} from '../workspace/solarCamera.ts'
import type { Vec3 } from '../workspace/solarSystem.ts'
import bridgeWgsl from './bridge.wgsl?raw'

type BridgePipelines = {
  arc: GPURenderPipeline
  anchor: GPURenderPipeline
  layout: GPUBindGroupLayout
}

const bridgePipelineCache = new WeakMap<GPUDevice, Promise<BridgePipelines>>()

function getBridgePipelines(device: GPUDevice): Promise<BridgePipelines> {
  let pending = bridgePipelineCache.get(device)
  if (!pending) {
    pending = (async () => {
      const module = await shaderModule(device, 'The Bridge telemetry filament', bridgeWgsl)
      const layout = device.createBindGroupLayout({
        label: 'Bridge filament uniforms',
        entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }],
      })
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
      const additive: GPUBlendState = {
        color: { srcFactor: 'one', dstFactor: 'one' },
        alpha: { srcFactor: 'zero', dstFactor: 'one' },
      }
      const depthStencil: GPUDepthStencilState = {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'greater',
      }
      const [arc, anchor] = await Promise.all([
        device.createRenderPipelineAsync({
          label: 'Bridge 3D filament arc',
          layout: pipelineLayout,
          multisample: { count: 4 },
          vertex: {
            module,
            entryPoint: 'arcVertex',
            buffers: [
              {
                arrayStride: 32,
                stepMode: 'instance',
                attributes: [
                  { shaderLocation: 0, offset: 0, format: 'float32x3' },
                  { shaderLocation: 1, offset: 12, format: 'float32' },
                  { shaderLocation: 2, offset: 16, format: 'float32x3' },
                  { shaderLocation: 3, offset: 28, format: 'float32' },
                ],
              },
            ],
          },
          fragment: {
            module,
            entryPoint: 'arcFragment',
            targets: [{ format: 'rgba16float', blend: additive }],
          },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil,
        }),
        device.createRenderPipelineAsync({
          label: 'Bridge surface anchors',
          layout: pipelineLayout,
          multisample: { count: 4 },
          vertex: {
            module,
            entryPoint: 'anchorVertex',
            buffers: [
              {
                arrayStride: 20,
                stepMode: 'instance',
                attributes: [
                  { shaderLocation: 0, offset: 0, format: 'float32x3' },
                  { shaderLocation: 1, offset: 12, format: 'float32' },
                  { shaderLocation: 2, offset: 16, format: 'float32' },
                ],
              },
            ],
          },
          fragment: {
            module,
            entryPoint: 'anchorFragment',
            targets: [{ format: 'rgba16float', blend: additive }],
          },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil,
        }),
      ])
      return { arc, anchor, layout }
    })()
    bridgePipelineCache.set(device, pending)
    void pending.catch(() => {
      if (bridgePipelineCache.get(device) === pending) bridgePipelineCache.delete(device)
    })
  }
  return pending
}

export type BridgeEndpoints = {
  marsPoint: Vec3
  marsNormal: Vec3
  earthPoint: Vec3
  earthNormal: Vec3
}

export type BridgeOverlayFrame = {
  width: number
  height: number
  ratio: number
  timeSeconds: number
  reducedMotion: boolean
  opacity?: number
  mirror?: boolean
}

const bridgeOffsets = BRIDGE_UNIFORM_LAYOUT.offsets
const viewportOffsets = BRIDGE_VIEWPORT_LAYOUT.offsets
const timingOffsets = BRIDGE_TIMING_LAYOUT.offsets

const ARC_SEGMENTS = 96
const ARC_FLOATS_PER_INSTANCE = 8
const ANCHOR_INSTANCE_COUNT = 2
const ANCHOR_FLOATS_PER_INSTANCE = 5

function cubicBezier(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: number): Vec3 {
  const u = 1 - t
  const b0 = u * u * u
  const b1 = 3 * u * u * t
  const b2 = 3 * u * t * t
  const b3 = t * t * t
  return [
    b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
    b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
    b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
  ]
}

export class BridgeOverlay {
  private readonly uniformData = new Float32Array(BRIDGE_UNIFORM_LAYOUT.floatSize)
  private readonly uniformBuffer: GPUBuffer
  private readonly arcData = new Float32Array(ARC_SEGMENTS * ARC_FLOATS_PER_INSTANCE)
  private readonly arcBuffer: GPUBuffer
  private readonly anchorData = new Float32Array(ANCHOR_INSTANCE_COUNT * ANCHOR_FLOATS_PER_INSTANCE)
  private readonly anchorBuffer: GPUBuffer
  private readonly bindGroup: GPUBindGroup
  private destroyed = false

  private constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: BridgePipelines,
  ) {
    this.uniformBuffer = device.createBuffer({
      label: 'Bridge filament uniform buffer',
      size: this.uniformData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.arcBuffer = device.createBuffer({
      label: 'Bridge filament ribbon vertices',
      size: this.arcData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.anchorBuffer = device.createBuffer({
      label: 'Bridge surface anchor vertices',
      size: this.anchorData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    })
    this.bindGroup = device.createBindGroup({
      layout: pipelines.layout,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    })
  }

  static async create(device: GPUDevice) {
    const pipelines = await getBridgePipelines(device)
    return new BridgeOverlay(device, pipelines)
  }

  draw(pass: GPURenderPassEncoder, frame: SolarFrame, endpoints: BridgeEndpoints, overlayFrame: BridgeOverlayFrame) {
    const { ratio, opacity = 1, mirror = false } = overlayFrame
    if (this.destroyed || opacity <= 0.001) return
    this.uploadUniforms(frame, overlayFrame)
    this.uploadArc(frame, endpoints, mirror)

    const marsAnchor = relativeToEye(frame, add(endpoints.marsPoint, scale(endpoints.marsNormal, 26)))
    const earthAnchor = relativeToEye(frame, add(endpoints.earthPoint, scale(endpoints.earthNormal, 48)))
    this.anchorData.set([marsAnchor[0], marsAnchor[1], marsAnchor[2], 0, 10.5 * ratio], 0)
    this.anchorData.set([earthAnchor[0], earthAnchor[1], earthAnchor[2], 1, 9.5 * ratio], 5)
    this.device.queue.writeBuffer(this.anchorBuffer, 0, this.anchorData)

    pass.setPipeline(this.pipelines.arc)
    pass.setBindGroup(0, this.bindGroup)
    pass.setVertexBuffer(0, this.arcBuffer)
    pass.draw(6, ARC_SEGMENTS)

    pass.setPipeline(this.pipelines.anchor)
    pass.setBindGroup(0, this.bindGroup)
    pass.setVertexBuffer(0, this.anchorBuffer)
    pass.draw(6, ANCHOR_INSTANCE_COUNT)
  }

  private uploadUniforms(frame: SolarFrame, overlayFrame: BridgeOverlayFrame) {
    const { width, height, ratio, timeSeconds, reducedMotion, opacity = 1, mirror = false } = overlayFrame
    const out = this.uniformData
    const { viewport, timing, marsColor, earthColor, arcHalfWidthPx } = bridgeOffsets
    const tanY = Math.tan(FOV / 2)
    out[viewport + viewportOffsets.sizePx] = width
    out[viewport + viewportOffsets.sizePx + 1] = height
    out[viewport + viewportOffsets.tanFov] = tanY * frame.aspect
    out[viewport + viewportOffsets.tanFov + 1] = tanY
    out[timing + timingOffsets.near] = frame.near
    out[timing + timingOffsets.timeSeconds] = timeSeconds
    out[timing + timingOffsets.reducedMotion] = reducedMotion ? 1 : 0
    out[timing + timingOffsets.opacity] = opacity
    // Cool lunar silver or warm Martian amber at the origin, with gold-coral at the Earth peak.
    out[marsColor] = mirror ? 1.06 : 1.28
    out[marsColor + 1] = mirror ? 1.14 : 0.72
    out[marsColor + 2] = mirror ? 1.34 : 0.44
    out[arcHalfWidthPx] = 5.5 * ratio
    out[earthColor] = 1.55
    out[earthColor + 1] = mirror ? 0.64 : 0.62
    out[earthColor + 2] = 0.36
    this.device.queue.writeBuffer(this.uniformBuffer, 0, out)
  }

  private uploadArc(frame: SolarFrame, endpoints: BridgeEndpoints, mirror: boolean) {
    // Compute a single graceful, non-hooking 3D cubic Bezier arch sweeping across
    // space from Mars/Moon (p0) into Earth's glowing analogue peak (p3).
    const p0 = add(endpoints.marsPoint, scale(endpoints.marsNormal, mirror ? 18 : 22))
    const p3 = add(endpoints.earthPoint, scale(endpoints.earthNormal, 40))
    const chord = subtract(p3, p0)
    const span = length(chord)
    const chordDir = normalized(chord)
    // On wide desktop, bow gently up-and-outward across the Milky Way (up-left for Mars->Earth,
    // up-right for Moon->Earth); on portrait mobile, keep a tighter arch inside the narrow viewport.
    const narrow = frame.aspect < 0.95
    const dirSign = mirror ? -1 : 1
    const rawLift = narrow
      ? add(scale(frame.right, 0.48 * dirSign), scale(frame.up, 0.32))
      : add(scale(frame.up, 0.88), scale(frame.right, -0.34 * dirSign))
    const liftDir = normalized(subtract(rawLift, scale(chordDir, dot(rawLift, chordDir))))
    const archHeight = span * (narrow ? 0.048 : mirror ? 0.095 : 0.125)
    let p1 = add(
      add(p0, scale(chordDir, span * (narrow ? 0.12 : 0.3))),
      add(scale(liftDir, archHeight), scale(endpoints.marsNormal, narrow ? 4600 : 1200)),
    )
    let p2 = add(
      add(p3, scale(chordDir, -span * (narrow ? 0.26 : 0.28))),
      add(scale(liftDir, archHeight * 0.92), scale(endpoints.earthNormal, narrow ? 1400 : 1600)),
    )
    // Guarantee the Bezier tangents at both endpoints point strictly outward from the
    // surface tangent planes so the filament never tunnels through lunar/Martian highlands or Earth.
    const minStartOutward = Math.max(1200, span * 0.045)
    const startOutward = dot(subtract(p1, p0), endpoints.marsNormal)
    if (startOutward < minStartOutward) {
      p1 = add(p1, scale(endpoints.marsNormal, minStartOutward - startOutward))
    }
    const minEndOutward = Math.max(1200, span * 0.04)
    const endOutward = dot(subtract(p2, p3), endpoints.earthNormal)
    if (endOutward < minEndOutward) {
      p2 = add(p2, scale(endpoints.earthNormal, minEndOutward - endOutward))
    }

    let prev = relativeToEye(frame, p0)
    let offset = 0
    for (let i = 0; i < ARC_SEGMENTS; i++) {
      const t0 = i / ARC_SEGMENTS
      const t1 = (i + 1) / ARC_SEGMENTS
      const next = relativeToEye(frame, cubicBezier(p0, p1, p2, p3, t1))
      this.arcData[offset++] = prev[0]
      this.arcData[offset++] = prev[1]
      this.arcData[offset++] = prev[2]
      this.arcData[offset++] = t0
      this.arcData[offset++] = next[0]
      this.arcData[offset++] = next[1]
      this.arcData[offset++] = next[2]
      this.arcData[offset++] = t1
      prev = next
    }
    this.device.queue.writeBuffer(this.arcBuffer, 0, this.arcData)
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    this.uniformBuffer.destroy()
    this.arcBuffer.destroy()
    this.anchorBuffer.destroy()
  }
}
