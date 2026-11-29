import { cameraMatrix } from './geometry.ts'
import { EARTH_INSTANCE_FLOATS, type EarthPatchSelectArgs } from './quadtreeLod.ts'
import type { SolarFrame } from '../workspace/solarCamera.ts'
import type { SolarAnnotationArgs, SolarDrawArgs, SolarScene } from '../workspace/solarScene.ts'
import type { HeroStage } from './surfaceTypes.ts'
import { sharedPatchMesh, type SurfacePipelines } from './surfacePipelines.ts'
import { writeSurfaceUniforms, type SurfaceUniformBase } from './surfaceUniforms.ts'
import type { SurfaceState } from './surfaceState.ts'
import type { RenderFrame } from './surfaceFrameLoop.ts'

export class SurfaceDraws {
  private earthPatchCount = 0
  private readonly patchView: EarthPatchSelectArgs = {
    matrix: [],
    eye: [0, 0, 0],
    width: 0,
    height: 0,
    morph: 0,
    activeRelief: 0,
  }
  private solarDrawArgs?: SolarDrawArgs
  private solarAnnotationArgs?: SolarAnnotationArgs
  private earthDrawPass?: GPURenderPassEncoder
  private earthDrawPipelines?: SurfacePipelines
  private earthDrawSmall = false

  private readonly drawSolarEarth = () => {
    const { earthDrawPass, earthDrawPipelines, earthDrawSmall } = this
    if (earthDrawPass && earthDrawPipelines) this.drawEarthSurface(earthDrawPass, earthDrawSmall, earthDrawPipelines)
  }

  constructor(private readonly state: SurfaceState) {}

  prepareEarthDraw(device: GPUDevice, frame: RenderFrame) {
    const { redraw, annotations, canUseHeroBackdrop, surfaceUniformBase, detail, renderEarth } = frame
    const { skipAnnotations } = frame.interaction
    if ((!redraw || canUseHeroBackdrop) && (!annotations || skipAnnotations)) return
    const { sceneFrame, solar, camera } = frame.view
    const { renderWidth, renderHeight, renderRatio } = frame.resolution
    const { earthSmall } = frame.earth
    const baseMatrix = sceneFrame && solar ? solar.earthMatrix(sceneFrame) : cameraMatrix(camera)
    const smallView =
      sceneFrame && solar ? solar.bodySmallView(sceneFrame, 'earth', renderWidth, renderHeight) : undefined
    writeSurfaceUniforms(this.state.uniformValues, surfaceUniformBase, baseMatrix, renderRatio, detail, smallView)
    device.queue.writeBuffer(this.state.uniformBuffer, 0, this.state.uniformValues)
    if (renderEarth && !earthSmall) {
      this.earthPatchCount = this.selectEarthPatches(
        this.state.patchInstances,
        this.state.patchInstanceBuffer,
        baseMatrix,
        surfaceUniformBase,
        renderWidth,
        renderHeight,
      )
    }
  }

  selectEarthPatches(
    instances: Float32Array<ArrayBuffer>,
    buffer: GPUBuffer,
    matrix: Float32Array,
    uniforms: SurfaceUniformBase,
    width: number,
    height: number,
  ) {
    const view = this.patchView
    view.matrix = matrix
    view.eye = uniforms.eyePos
    view.width = width
    view.height = height
    view.morph = uniforms.morph
    view.activeRelief = uniforms.meshRelief
    const count = this.state.earthQuadtree.selectPatches(instances, view)
    if (count > 0) this.state.device.queue.writeBuffer(buffer, 0, instances, 0, count * EARTH_INSTANCE_FLOATS)
    return count
  }

  drawMesh(
    pass: GPURenderPassEncoder,
    pipeline: GPURenderPipeline,
    bindings: GPUBindGroup,
    instanceBuffer = this.state.patchInstanceBuffer,
    instanceCount = this.earthPatchCount,
  ) {
    if (instanceCount <= 0) return
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindings)
    pass.setVertexBuffer(0, this.state.vertexBuffer)
    pass.setVertexBuffer(1, instanceBuffer)
    pass.setIndexBuffer(this.state.indexBuffer, 'uint16')
    pass.drawIndexed(sharedPatchMesh.indexCount, instanceCount)
  }

  private drawEarthSurface(pass: GPURenderPassEncoder, earthSmall: boolean, pipelines: SurfacePipelines) {
    if (earthSmall) {
      pass.setPipeline(pipelines.surfaceSmall.get())
      pass.setBindGroup(0, this.state.bindings)
      pass.draw(6)
    } else {
      this.drawMesh(pass, pipelines.surface, this.state.bindings)
    }
  }

  encodeScene(encoder: GPUCommandEncoder, frame: RenderFrame, pipelines: SurfacePipelines) {
    const { hero, canUseHeroBackdrop } = frame
    const { sceneFrame, solar, heroTimeSeconds } = frame.view
    const { renderWidth, renderHeight, renderRatio } = frame.resolution
    const overlayFrame = canUseHeroBackdrop && this.state.heroBackdrop ? this.state.heroBackdrop.frame : sceneFrame
    if (overlayFrame && hero?.prepareOverlay) {
      hero.prepareOverlay(encoder, overlayFrame, renderWidth, renderHeight, renderRatio, heroTimeSeconds)
    }
    if (hero && sceneFrame && solar && frame.heroBackdropEligible) {
      if (!canUseHeroBackdrop) this.encodeHeroBackdrop(encoder, frame, hero, solar, sceneFrame, pipelines)
      const overlayPass = this.state.post.beginHeroOverlay(encoder, canUseHeroBackdrop)
      hero.drawOverlay?.(
        overlayPass,
        overlayFrame ?? sceneFrame,
        renderWidth,
        renderHeight,
        renderRatio,
        heroTimeSeconds,
      )
      overlayPass.end()
    } else {
      this.encodeSurfacePass(encoder, frame, pipelines)
    }
  }

  private encodeHeroBackdrop(
    encoder: GPUCommandEncoder,
    frame: RenderFrame,
    hero: HeroStage,
    solar: SolarScene,
    sceneFrame: SolarFrame,
    pipelines: SurfacePipelines,
  ) {
    const { hdr, renderEarth, clientHeight, tileRevision } = frame
    const { renderWidth, renderHeight } = frame.resolution
    const { earthMorph, earthSmall, marsSmall } = frame.earth
    const backdropPass = this.state.post.beginHeroBackdrop(encoder, hdr)
    this.drawSolarSurface(backdropPass, solar, sceneFrame, frame, pipelines, true)
    if (renderEarth && earthMorph > 0.001)
      solar.drawEarthAtmosphere(backdropPass, sceneFrame, earthMorph, clientHeight, earthSmall)
    solar.drawMarsAtmosphere(backdropPass, sceneFrame, clientHeight, marsSmall)
    solar.drawHalo(backdropPass)
    backdropPass.end()
    this.state.heroBackdrop = {
      frame: sceneFrame,
      width: renderWidth,
      height: renderHeight,
      hdr,
      bodies: hero.bodies,
      earthReady: this.state.earthReady,
      terrainReady: this.state.terrainGpuReady,
      solarTerrainCount: solar.terrainReadyCount,
      tileRevision,
      scoreRevision: this.state.scoreRevision,
    }
  }

  private encodeSurfacePass(encoder: GPUCommandEncoder, frame: RenderFrame, pipelines: SurfacePipelines) {
    const { hero, hdr, renderEarth, drawSystemOrbits } = frame
    const { sceneFrame, solar, motion, heroTimeSeconds } = frame.view
    const { renderWidth, renderHeight, renderRatio, tile, useLowRes } = frame.resolution
    const pass = this.state.post.begin(encoder, hdr, Boolean(motion) || drawSystemOrbits, useLowRes, tile)
    if (sceneFrame && solar) {
      this.drawSolarSurface(pass, solar, sceneFrame, frame, pipelines, false)
      this.drawSolarAtmospheres(pass, solar, sceneFrame, frame)
    } else if (renderEarth) {
      this.drawEarthSurface(pass, false, pipelines)
    }
    if (sceneFrame && hero?.drawOverlay)
      hero.drawOverlay(pass, sceneFrame, renderWidth, renderHeight, renderRatio, heroTimeSeconds)
    pass.end()
  }

  private drawSolarSurface(
    pass: GPURenderPassEncoder,
    solar: SolarScene,
    sceneFrame: SolarFrame,
    frame: RenderFrame,
    pipelines: SurfacePipelines,
    backdrop: boolean,
  ) {
    const args = (this.solarDrawArgs ??= {
      frame: sceneFrame,
      width: 0,
      height: 0,
      clientHeight: 0,
      hdr: false,
      pixelRatio: 1,
      overview: false,
      tileFade: 1,
    })
    const { solarFocus } = this.state
    const { renderWidth, renderHeight, renderRatio } = frame.resolution
    args.frame = sceneFrame
    args.width = renderWidth
    args.height = renderHeight
    args.clientHeight = frame.clientHeight
    args.hdr = frame.hdr
    args.pixelRatio = renderRatio
    args.overview = !backdrop && solarFocus === 'system'
    args.flightTarget = !backdrop && solarFocus !== 'system' && solar.camera.flying ? solarFocus : undefined
    args.drawEarth = frame.renderEarth ? this.drawSolarEarth : undefined
    args.tileFade = backdrop ? 1 : frame.tileFade
    this.earthDrawPass = pass
    this.earthDrawPipelines = pipelines
    this.earthDrawSmall = frame.earth.earthSmall
    try {
      solar.draw(pass, args)
    } finally {
      this.earthDrawPass = undefined
      this.earthDrawPipelines = undefined
    }
  }

  private drawSolarAtmospheres(
    pass: GPURenderPassEncoder,
    solar: SolarScene,
    sceneFrame: SolarFrame,
    frame: RenderFrame,
  ) {
    const { earthMorph, earthSmall, marsSmall } = frame.earth
    if (!frame.view.motion) {
      if (frame.renderEarth && earthMorph > 0.001)
        solar.drawEarthAtmosphere(pass, sceneFrame, earthMorph, frame.clientHeight, earthSmall)
      solar.drawMarsAtmosphere(pass, sceneFrame, frame.clientHeight, marsSmall)
    }
    solar.drawHalo(pass)
  }

  encodeAnnotations(encoder: GPUCommandEncoder, frame: RenderFrame, pipelines: SurfacePipelines) {
    const { annotations, renderEarth, clientHeight } = frame
    const { skipAnnotations, earthBoundary } = frame.interaction
    const { activeSettlePass, useLowRes, renderWidth, renderHeight, renderRatio } = frame.resolution
    const { earthSmall } = frame.earth
    const { sceneFrame, solar } = frame.view
    if (!annotations) return
    if (skipAnnotations) {
      if (activeSettlePass <= 0) this.state.annotationsStale = true
      return
    }
    const pass = this.state.post.beginAnnotations(encoder, earthBoundary, useLowRes)
    if (renderEarth) this.drawEarthAnnotations(pass, earthSmall, earthBoundary, pipelines)
    if (sceneFrame && solar) {
      const { solarFocus } = this.state
      const args = (this.solarAnnotationArgs ??= {
        frame: sceneFrame,
        width: 0,
        height: 0,
        clientHeight: 0,
        overview: false,
        includeCoverage: false,
        pixelRatio: 1,
      })
      args.frame = sceneFrame
      args.clientHeight = clientHeight
      args.width = renderWidth
      args.height = renderHeight
      args.overview = solarFocus === 'system'
      args.flightTarget = solarFocus !== 'system' && solar.camera.flying ? solarFocus : undefined
      args.includeCoverage = earthBoundary
      args.pixelRatio = renderRatio
      solar.drawAnnotations(pass, args)
    }
    pass.end()
    this.state.annotationsStale = false
  }

  private drawEarthAnnotations(
    pass: GPURenderPassEncoder,
    earthSmall: boolean,
    earthBoundary: boolean,
    pipelines: SurfacePipelines,
  ) {
    if (earthSmall) {
      const pipeline = earthBoundary ? pipelines.coverageSmall.get() : pipelines.annotationSmall.get()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, this.state.bindings)
      pass.draw(6)
    } else {
      const pipeline = earthBoundary ? pipelines.coverage.get() : pipelines.annotation.get()
      this.drawMesh(pass, pipeline, this.state.bindings)
    }
  }
}
