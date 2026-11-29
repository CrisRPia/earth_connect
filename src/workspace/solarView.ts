import { FOV } from '../shader-test/geometry.ts'
import { HALO_PARAMS_LAYOUT, SOLAR_COMMON_VIEW_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import { EARTH_EQUATORIAL_KM, ids } from './solarBodies.ts'
import { dot, length, relativeToEye, scale, subtract, type SolarBodies, type SolarFrame } from './solarCamera.ts'
import type { SolarPipelines } from './solarPipelines.ts'
import { bindSceneBuffers, createUniformBuffer } from './solarUniforms.ts'

const TAN_HALF_FOV = Math.tan(FOV / 2)
const viewOffsets = SOLAR_COMMON_VIEW_LAYOUT.offsets
const haloOffsets = HALO_PARAMS_LAYOUT.offsets
const fullView = { centerX: 0, centerY: 0, scaleX: 1, scaleY: 1 }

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

export class SolarView {
  readonly viewBuffer: GPUBuffer
  readonly annotationViewBuffer: GPUBuffer
  readonly loupeViewBuffer: GPUBuffer
  private readonly haloBuffer: GPUBuffer
  private readonly viewScratch = new Float32Array(SOLAR_COMMON_VIEW_LAYOUT.floatSize)
  private readonly haloScratch = new Float32Array(HALO_PARAMS_LAYOUT.floatSize)
  private haloVisible = false
  private skyGroup: GPUBindGroup
  private loupeSkyGroup: GPUBindGroup
  private skyPlaceholder?: GPUTexture
  private readonly skySampler: GPUSampler
  private readonly haloGroup: GPUBindGroup
  private readonly lensFlareGroup: GPUBindGroup

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: SolarPipelines,
  ) {
    const { byteSize } = SOLAR_COMMON_VIEW_LAYOUT
    this.viewBuffer = createUniformBuffer(device, 'Heliocentric camera basis', byteSize)
    this.annotationViewBuffer = createUniformBuffer(device, 'Annotation camera basis', byteSize)
    this.loupeViewBuffer = createUniformBuffer(device, 'Loupe sky camera basis', byteSize)
    this.haloBuffer = createUniformBuffer(device, 'Solar glare and lens ghosts', HALO_PARAMS_LAYOUT.byteSize)
    this.skySampler = device.createSampler({
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 4,
    })
    this.skyPlaceholder = createSkyPlaceholder(device)
    this.skyGroup = this.bindSky(this.viewBuffer, this.skyPlaceholder)
    this.loupeSkyGroup = this.bindSky(this.loupeViewBuffer, this.skyPlaceholder)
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
  }

  setSky(texture: GPUTexture) {
    const group = this.bindSky(this.viewBuffer, texture)
    const loupeGroup = this.bindSky(this.loupeViewBuffer, texture)
    this.skyPlaceholder?.destroy()
    this.skyPlaceholder = undefined
    this.skyGroup = group
    this.loupeSkyGroup = loupeGroup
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

  private writeViewBuffer(
    buffer: GPUBuffer,
    bodies: SolarBodies,
    frame: SolarFrame,
    width: number,
    height: number,
    { centerX, centerY, scaleX, scaleY } = fullView,
  ) {
    const sunRel = relativeToEye(frame, bodies.sun.center)
    const out = this.viewScratch
    out.set(frame.right, viewOffsets.right)
    out[viewOffsets.aspect] = frame.aspect
    out.set(frame.up, viewOffsets.up)
    out[viewOffsets.tanHalfFovY] = TAN_HALF_FOV
    out.set(frame.back, viewOffsets.back)
    out[viewOffsets.near] = frame.near
    out.set(sunRel, viewOffsets.lightPos)
    out[viewOffsets.pixelAngularScale] = (TAN_HALF_FOV * 2 * Math.min(scaleX, scaleY)) / Math.max(1, height)
    out[viewOffsets.cropCenter] = centerX
    out[viewOffsets.cropCenter + 1] = centerY
    out[viewOffsets.cropScale] = scaleX
    out[viewOffsets.cropScale + 1] = scaleY
    out[viewOffsets.invScreenSize] = 2 / Math.max(1, width)
    out[viewOffsets.invScreenSize + 1] = 2 / Math.max(1, height)
    this.device.queue.writeBuffer(buffer, 0, out)
    return sunRel
  }

  writeMainView(bodies: SolarBodies, frame: SolarFrame, width: number, height: number) {
    const queue = this.device.queue
    const sunRel = this.writeViewBuffer(this.viewBuffer, bodies, frame, width, height)
    const tangent = TAN_HALF_FOV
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
      const toSun = subtract(bodies.sun.center, frame.eye)
      const toSunDist = length(toSun)
      const sunDir = scale(toSun, 1 / Math.max(1, toSunDist))
      const sunDiskAng = bodies.sun.radius / Math.max(1, toSunDist)
      sunVis = 1
      for (const id of ids) {
        if (id === 'sun') continue
        const body = bodies[id]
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
    this.haloScratch[haloOffsets.sunNdc] = sunNdcX
    this.haloScratch[haloOffsets.sunNdc + 1] = sunNdcY
    this.haloScratch[haloOffsets.visibility] = sunVis
    this.haloScratch[haloOffsets.aspect] = frame.aspect
    queue.writeBuffer(this.haloBuffer, 0, this.haloScratch)
  }

  writeAnnotationView(bodies: SolarBodies, frame: SolarFrame, width: number, height: number) {
    this.writeViewBuffer(this.annotationViewBuffer, bodies, frame, width, height)
  }

  writeLoupeView(bodies: SolarBodies, frame: SolarFrame, size: number, crop: typeof fullView) {
    this.writeViewBuffer(this.loupeViewBuffer, bodies, frame, size, size, crop)
  }

  drawSky(pass: GPURenderPassEncoder, loupe = false) {
    pass.setPipeline(this.pipelines.skyPipeline)
    pass.setBindGroup(0, loupe ? this.loupeSkyGroup : this.skyGroup)
    pass.draw(3)
  }

  drawHalo(pass: GPURenderPassEncoder) {
    if (this.haloVisible) {
      pass.setPipeline(this.pipelines.haloPipeline)
      pass.setBindGroup(0, this.haloGroup)
      pass.draw(3)
    }
    const halo = this.haloScratch
    const offAxis = Math.max(Math.abs(halo[haloOffsets.sunNdc]), Math.abs(halo[haloOffsets.sunNdc + 1]))
    if (halo[haloOffsets.visibility] > 0.001 && offAxis < 1.55) {
      pass.setPipeline(this.pipelines.lensFlarePipeline)
      pass.setBindGroup(0, this.lensFlareGroup)
      pass.draw(3)
    }
  }

  destroy() {
    this.skyPlaceholder?.destroy()
    this.viewBuffer.destroy()
    this.annotationViewBuffer.destroy()
    this.loupeViewBuffer.destroy()
    this.haloBuffer.destroy()
  }
}
