import { cameraMatrix } from './geometry.ts'
import { EARTH_INSTANCE_FLOATS, MAX_PATCH_INSTANCES, type EarthPatchSelectArgs } from './quadtreeLod.ts'
import { binEarthPatches } from './quadtreePatchMesh.ts'
import type { SolarFrame } from '../workspace/solarCamera.ts'
import type { SolarDrawArgs, SolarScene } from '../workspace/solarScene.ts'
import type { HeroStage } from './surfaceTypes.ts'
import type { SurfacePipelines } from './surfacePipelines.ts'
import { writeSurfaceView } from './surfaceUniforms.ts'
import type { SurfaceState } from './surfaceState.ts'
import type { RenderFrame } from './surfaceFrameLoop.ts'
import type { PostMarkers } from './postprocess.ts'
import { needsAnnotationPass } from './surfaceDisplay.ts'

export class SurfaceDraws {
  private earthPatchCount = 0
  private earthPatchBuffer?: GPUBuffer
  private scenePatchRange?: { firstInstance: number; instanceCount: number }
  private settleBuffer?: GPUBuffer
  private settleInstances?: Float32Array<ArrayBuffer>
  private settleSelection?: {
    quadtree: SurfaceState['earthQuadtree']
    terrainReady: boolean
    camera: Float32Array
    eye: readonly number[]
    width: number
    height: number
    morph: number
    relief: number
    count: number
    ranges: ReturnType<typeof binEarthPatches>['ranges']
  }
  private readonly patchView: EarthPatchSelectArgs = {
    matrix: [],
    eye: [0, 0, 0],
    width: 0,
    height: 0,
    morph: 0,
    activeRelief: 0,
  }
  private solarDrawArgs?: SolarDrawArgs
  private earthDrawPass?: GPURenderPassEncoder
  private earthDrawPipelines?: SurfacePipelines
  private earthDrawSmall = false

  private readonly drawSolarEarth = () => {
    const { earthDrawPass, earthDrawPipelines, earthDrawSmall } = this
    if (earthDrawPass && earthDrawPipelines) this.drawEarthSurface(earthDrawPass, earthDrawSmall, earthDrawPipelines)
  }

  private readonly state: SurfaceState

  constructor(state: SurfaceState) {
    this.state = state
  }

  releaseResources() {
    this.settleBuffer?.destroy()
    this.settleBuffer = this.earthPatchBuffer = undefined
    this.settleSelection = undefined
  }

  prepareEarthDraw(device: GPUDevice, frame: RenderFrame, annotationOnly = false) {
    const { redraw, canUseHeroBackdrop, detail, renderEarth } = frame
    if (!annotationOnly && (!redraw || canUseHeroBackdrop)) return
    const { sceneFrame, solar, camera } = frame.view
    const { renderWidth, renderHeight, renderRatio, tile } = frame.resolution
    const { earthSmall } = frame.earth
    const baseMatrix = sceneFrame && solar ? solar.earthMatrix(sceneFrame) : cameraMatrix(camera)
    const smallView =
      sceneFrame && solar ? solar.bodySmallView(sceneFrame, 'earth', renderWidth, renderHeight) : undefined
    writeSurfaceView(this.state.uniformValues, baseMatrix, renderRatio, detail, smallView)
    device.queue.writeBuffer(this.state.uniformBuffer, 0, this.state.uniformValues)
    if (!renderEarth || earthSmall) return
    this.scenePatchRange = undefined
    if (tile?.count === 4 || this.matchesSettleSelection(baseMatrix, frame)) {
      const selection = this.prepareSettleSelection(device, baseMatrix, frame)
      this.earthPatchCount = selection.count
      this.earthPatchBuffer = this.settleBuffer
      if (tile?.count === 4) this.scenePatchRange = selection.ranges[tile.index]
    } else {
      this.earthPatchBuffer = this.state.patchInstanceBuffer
      this.earthPatchCount = this.selectEarthPatches(
        this.state.patchInstances,
        this.state.patchInstanceBuffer,
        baseMatrix,
        frame.earth,
        renderWidth,
        renderHeight,
      )
    }
  }

  private matchesSettleSelection(matrix: Float32Array, frame: RenderFrame) {
    const cached = this.settleSelection
    const { renderWidth, renderHeight } = frame.resolution
    const { earthEye, earthMorph, activeMeshRelief } = frame.earth
    return (
      cached?.quadtree === this.state.earthQuadtree &&
      cached.terrainReady === this.state.terrainGpuReady &&
      cached.width === renderWidth &&
      cached.height === renderHeight &&
      cached.morph === earthMorph &&
      cached.relief === activeMeshRelief &&
      earthEye.every((value, i) => value === cached.eye[i]) &&
      matrix.every((value, i) => value === cached.camera[i])
    )
  }

  private prepareSettleSelection(device: GPUDevice, matrix: Float32Array, frame: RenderFrame) {
    if (this.settleSelection && this.matchesSettleSelection(matrix, frame)) return this.settleSelection
    const { renderWidth, renderHeight } = frame.resolution
    const { earthEye, earthMorph, activeMeshRelief } = frame.earth
    const view = this.setPatchView(matrix, frame.earth, renderWidth, renderHeight)
    const quadtree = this.state.earthQuadtree
    const instances = this.state.patchInstances
    const count = quadtree.selectPatches(instances, view)
    const packed = (this.settleInstances ??= new Float32Array(5 * MAX_PATCH_INSTANCES * EARTH_INSTANCE_FLOATS))
    const { ranges, instanceCount } = binEarthPatches(packed, instances, count, view)
    const buffer = (this.settleBuffer ??= device.createBuffer({
      label: 'Earth quadtree settle quadrants and full annotation instances',
      size: packed.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    }))
    if (instanceCount) device.queue.writeBuffer(buffer, 0, packed, 0, instanceCount * EARTH_INSTANCE_FLOATS)
    return (this.settleSelection = {
      quadtree,
      terrainReady: this.state.terrainGpuReady,
      camera: matrix.slice(),
      eye: [...earthEye],
      width: renderWidth,
      height: renderHeight,
      morph: earthMorph,
      relief: activeMeshRelief,
      count,
      ranges,
    })
  }

  selectEarthPatches(
    instances: Float32Array<ArrayBuffer>,
    buffer: GPUBuffer,
    matrix: Float32Array,
    earth: RenderFrame['earth'],
    width: number,
    height: number,
  ) {
    const view = this.setPatchView(matrix, earth, width, height)
    const count = this.state.earthQuadtree.selectPatches(instances, view)
    if (count > 0) this.state.device.queue.writeBuffer(buffer, 0, instances, 0, count * EARTH_INSTANCE_FLOATS)
    return count
  }

  private setPatchView(
    matrix: Float32Array,
    { earthEye, earthMorph, activeMeshRelief }: RenderFrame['earth'],
    width: number,
    height: number,
  ) {
    const view = this.patchView
    view.matrix = matrix
    view.eye = earthEye
    view.width = width
    view.height = height
    view.morph = earthMorph
    view.activeRelief = activeMeshRelief
    return view
  }

  drawMesh(
    pass: GPURenderPassEncoder,
    pipeline: GPURenderPipeline,
    bindings: GPUBindGroup,
    instanceBuffer = this.earthPatchBuffer ?? this.state.patchInstanceBuffer,
    instanceCount = this.earthPatchCount,
    firstInstance = 0,
  ) {
    if (instanceCount <= 0) return
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindings)
    const { vertexBuffer, indexBuffer, indexCount } = this.state.meshGpu
    pass.setVertexBuffer(0, vertexBuffer)
    pass.setVertexBuffer(1, instanceBuffer)
    pass.setIndexBuffer(indexBuffer, 'uint16')
    pass.drawIndexed(indexCount, instanceCount, 0, 0, firstInstance)
  }

  private drawEarthSurface(pass: GPURenderPassEncoder, earthSmall: boolean, pipelines: SurfacePipelines) {
    if (earthSmall && pipelines.surfaceSmall) {
      pass.setPipeline(pipelines.surfaceSmall.get())
      pass.setBindGroup(0, this.state.bindings)
      pass.draw(6)
    } else {
      const range = this.scenePatchRange
      this.drawMesh(
        pass,
        pipelines.surface,
        this.state.bindings,
        this.earthPatchBuffer,
        range?.instanceCount,
        range?.firstInstance,
      )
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
      if (hero) this.state.heroBackdrop = null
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
    const { hdr, tileRevision } = frame
    const { renderWidth, renderHeight } = frame.resolution
    const backdropPass = this.state.post.beginHeroBackdrop(encoder, hdr)
    this.drawSolarSurface(backdropPass, solar, sceneFrame, frame, pipelines, true)
    this.drawSolarAtmospheres(backdropPass, solar, sceneFrame, frame)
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
    const pass =
      hero && !motion && !useLowRes && !tile
        ? this.state.post.beginHeroDirect(encoder, hdr)
        : this.state.post.begin(encoder, hdr, Boolean(motion) || drawSystemOrbits, useLowRes, tile)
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
    const args = this.solarFrameArgs(frame, sceneFrame, backdrop)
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

  private solarFrameArgs(frame: RenderFrame, sceneFrame: SolarFrame, backdrop = false) {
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
    args.flightTarget = !backdrop && solarFocus !== 'system' && frame.view.solar?.camera.flying ? solarFocus : undefined
    return args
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

  encodeAnnotations(encoder: GPUCommandEncoder, frame: RenderFrame, pipelines: SurfacePipelines, markers: PostMarkers) {
    const { redraw, hero, renderEarth } = frame
    const { useLowRes, tile } = frame.resolution
    const { earthSmall } = frame.earth
    const { sceneFrame, solar } = frame.view
    const { post } = this.state
    if (hero || post.annotationBankIsLowRes(useLowRes, tile) !== useLowRes) return false
    if (!needsAnnotationPass(markers, post.hasAnnotations(useLowRes))) return false
    if (!redraw) this.prepareEarthDraw(this.state.device, frame, true)
    const pass = post.beginAnnotations(encoder, useLowRes)
    if (renderEarth) this.drawEarthAnnotations(pass, earthSmall, pipelines)
    if (sceneFrame && solar) solar.drawAnnotations(pass, this.solarFrameArgs(frame, sceneFrame))
    pass.end()
    post.recordAnnotations(useLowRes)
    return true
  }

  private drawEarthAnnotations(pass: GPURenderPassEncoder, earthSmall: boolean, pipelines: SurfacePipelines) {
    if (earthSmall && pipelines.annotationSmall) {
      const pipeline = pipelines.annotationSmall.get()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, this.state.bindings)
      pass.draw(6)
    } else {
      const pipeline = pipelines.annotation.get()
      this.drawMesh(pass, pipeline, this.state.bindings)
    }
  }
}
