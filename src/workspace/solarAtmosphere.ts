import { createUniformBuffer } from '../shader-test/gpu.ts'
import { FOV } from '../shader-test/geometry.ts'
import { PLANET_ATMO_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import type { PlanetTerrainRenderer } from './planetTerrain.ts'
import { detailed, EARTH_EQUATORIAL_KM } from './solarBodies.ts'
import { dot, length, relativeToEye, subtract, toView, type SolarBodies, type SolarFrame } from './solarCamera.ts'
import type { SolarPipelines } from './solarPipelines.ts'
import type { SolarPostMotionAtmoArgs } from './solarScene.ts'
import type { Vec3 } from './solarSystem.ts'
import { bindSceneBuffers } from './solarUniforms.ts'

const EARTH_POLAR_STRETCH = 1 / Math.sqrt(1 - 0.0066943799901413165) - 1
const offsets = PLANET_ATMO_LAYOUT.offsets
const marsPole: Vec3 = [0, 1, 0]

function atmosphereVisible(frame: SolarFrame, pos: Vec3, radius: number, maxScale: number) {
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

function atmoFade(bodies: SolarBodies, frame: SolarFrame, id: 'earth' | 'mars', clientHeight: number) {
  const body = bodies[id]
  const radius = id === 'earth' ? EARTH_EQUATORIAL_KM : body.radius
  const distance = length(subtract(frame.eye, body.center))
  const radiusPx = ((radius / Math.max(radius, distance)) * Math.max(1, clientHeight)) / (2 * Math.tan(FOV / 2))
  const t = Math.max(0, Math.min(1, (radiusPx - 6) / 12))
  return t * t * (3 - 2 * t)
}

type Atmosphere = { buffer: GPUBuffer; group: GPUBindGroup }
type MotionGroups = { earth: GPUBindGroup; mars: GPUBindGroup }

export class SolarAtmosphere {
  private readonly earth: Atmosphere
  private readonly loupeEarth: Atmosphere
  private readonly mars: Atmosphere
  private readonly loupeMars: Atmosphere
  private readonly motionGroups = new WeakMap<GPUTextureView, MotionGroups>()
  private readonly scratch = new Float32Array(PLANET_ATMO_LAYOUT.floatSize)

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: SolarPipelines,
    private readonly view: GPUBuffer,
    loupeView: GPUBuffer,
  ) {
    this.earth = this.createAtmosphere('Earth atmosphere sphere', view)
    this.loupeEarth = this.createAtmosphere('Loupe Earth atmosphere sphere', loupeView)
    this.mars = this.createAtmosphere('Mars atmosphere sphere', view)
    this.loupeMars = this.createAtmosphere('Loupe Mars atmosphere sphere', loupeView)
  }

  private createAtmosphere(label: string, view: GPUBuffer): Atmosphere {
    const buffer = createUniformBuffer(this.device, label, PLANET_ATMO_LAYOUT.byteSize)
    const layout = this.pipelines.earthAtmoPipeline.getBindGroupLayout(0)
    return { buffer, group: bindSceneBuffers(this.device, layout, view, buffer) }
  }

  private writeAtmosphere(
    target: Atmosphere,
    bodies: SolarBodies,
    frame: SolarFrame,
    id: 'earth' | 'mars',
    strength: number,
    isSmall: boolean,
  ) {
    const body = bodies[id]
    const isMars = id === 'mars'
    const out = this.scratch
    out.set(relativeToEye(frame, body.center), offsets.center)
    out[offsets.radius] = isMars ? body.radius : EARTH_EQUATORIAL_KM
    out[offsets.strength] = strength
    out[offsets.isMars] = Number(isMars)
    out[offsets.isSmall] = Number(isSmall)
    out.set(isMars ? marsPole : toView(frame, body.rotation[2]), offsets.poleAxis)
    out[offsets.poleStretch] = isMars ? 0 : EARTH_POLAR_STRETCH
    this.device.queue.writeBuffer(target.buffer, 0, out)
  }

  private prepareEarth(bodies: SolarBodies, frame: SolarFrame, morph: number, clientHeight: number, isSmall: boolean) {
    const strength = morph * atmoFade(bodies, frame, 'earth', clientHeight)
    if (strength <= 0.001) return false
    const pos = relativeToEye(frame, bodies.earth.center)
    if (!atmosphereVisible(frame, pos, EARTH_EQUATORIAL_KM, 1.058)) return false
    this.writeAtmosphere(this.earth, bodies, frame, 'earth', strength, isSmall)
    return true
  }

  private prepareMars(bodies: SolarBodies, frame: SolarFrame, clientHeight: number, isSmall: boolean) {
    const strength = atmoFade(bodies, frame, 'mars', clientHeight)
    if (strength <= 0.001) return false
    const mars = bodies.mars
    const pos = relativeToEye(frame, mars.center)
    if (!atmosphereVisible(frame, pos, mars.radius, 1.032)) return false
    this.writeAtmosphere(this.mars, bodies, frame, 'mars', strength, isSmall)
    return true
  }

  private drawAtmosphere(pass: GPURenderPassEncoder, target: Atmosphere) {
    pass.setPipeline(this.pipelines.earthAtmoPipeline)
    pass.setBindGroup(0, target.group)
    pass.draw(6)
  }

  drawEarth(
    pass: GPURenderPassEncoder,
    bodies: SolarBodies,
    frame: SolarFrame,
    morph: number,
    height: number,
    small: boolean,
  ) {
    if (this.prepareEarth(bodies, frame, morph, height, small)) this.drawAtmosphere(pass, this.earth)
  }

  drawMars(pass: GPURenderPassEncoder, bodies: SolarBodies, frame: SolarFrame, height: number, small: boolean) {
    if (this.prepareMars(bodies, frame, height, small)) this.drawAtmosphere(pass, this.mars)
  }

  drawLoupeEarth(pass: GPURenderPassEncoder, bodies: SolarBodies, frame: SolarFrame, morph: number) {
    this.writeAtmosphere(this.loupeEarth, bodies, frame, 'earth', morph, false)
    this.drawAtmosphere(pass, this.loupeEarth)
  }

  drawLoupeMars(pass: GPURenderPassEncoder, bodies: SolarBodies, frame: SolarFrame) {
    this.writeAtmosphere(this.loupeMars, bodies, frame, 'mars', 1, false)
    this.drawAtmosphere(pass, this.loupeMars)
  }

  private getMotionGroups(depthView: GPUTextureView, pipeline: GPURenderPipeline) {
    let groups = this.motionGroups.get(depthView)
    if (!groups) {
      const layout = pipeline.getBindGroupLayout(0)
      const createGroup = (target: Atmosphere) =>
        this.device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: this.view } },
            { binding: 1, resource: { buffer: target.buffer } },
            { binding: 2, resource: depthView },
          ],
        })
      groups = { earth: createGroup(this.earth), mars: createGroup(this.mars) }
      this.motionGroups.set(depthView, groups)
    }
    return groups
  }

  drawPostMotion(
    encoder: GPUCommandEncoder,
    bodies: SolarBodies,
    terrain: PlanetTerrainRenderer | undefined,
    args: SolarPostMotionAtmoArgs,
  ) {
    const {
      multisampleView,
      sceneView,
      motionView,
      depthView,
      frame,
      renderEarth,
      earthMorph,
      clientHeight,
      earthSmall,
      marsSmall,
    } = args
    const showEarth =
      renderEarth && earthMorph > 0.001 && this.prepareEarth(bodies, frame, earthMorph, clientHeight, earthSmall)
    const showMars =
      Boolean(terrain?.hasBody('mars')) &&
      detailed(bodies, frame, 'mars', clientHeight) &&
      this.prepareMars(bodies, frame, clientHeight, marsSmall)
    if (!showEarth && !showMars) return

    if (motionView) {
      // Motion frames present the motion-filtered HDR target; skip the 4x MSAA scene round-trip
      // and only composite depth-tested atmospheres onto motionView. PostProcess restores the
      // static MSAA/scene atmosphere once on the first stationary follow-up frame.
      const pipeline = this.pipelines.getEarthAtmoMotionPipeline()
      const { earth, mars } = this.getMotionGroups(depthView, pipeline)
      const motionPass = encoder.beginRenderPass({
        label: 'Earth/Mars atmospheres post-motion',
        colorAttachments: [{ view: motionView, loadOp: 'load', storeOp: 'store' }],
      })
      motionPass.setPipeline(pipeline)
      this.drawVisible(motionPass, earth, mars, showEarth, showMars)
      motionPass.end()
      return
    }

    // Static frames (or first stationary follow-up after motion): update 4x MSAA + resolved HDR scene.
    const msaaPass = encoder.beginRenderPass({
      label: 'Earth/Mars atmospheres to 4x MSAA scene',
      colorAttachments: [{ view: multisampleView, resolveTarget: sceneView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: depthView, depthReadOnly: true },
    })
    msaaPass.setPipeline(this.pipelines.earthAtmoPipeline)
    this.drawVisible(msaaPass, this.earth.group, this.mars.group, showEarth, showMars)
    msaaPass.end()
  }

  private drawVisible(
    pass: GPURenderPassEncoder,
    earth: GPUBindGroup,
    mars: GPUBindGroup,
    showEarth: boolean,
    showMars: boolean,
  ) {
    if (showEarth) {
      pass.setBindGroup(0, earth)
      pass.draw(6)
    }
    if (showMars) {
      pass.setBindGroup(0, mars)
      pass.draw(6)
    }
  }

  destroy() {
    this.earth.buffer.destroy()
    this.loupeEarth.buffer.destroy()
    this.mars.buffer.destroy()
    this.loupeMars.buffer.destroy()
  }
}
