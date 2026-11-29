import { SURFACE_UNIFORMS_LAYOUT } from './wgslLayouts.generated.ts'

export type SurfaceUniformBase = {
  anchors: readonly number[]
  cutoff: number
  contrast: number
  topRange: number
  emission: number
  contextFloor: number
  contextOpacity: number
  minimumScore: number
  highlightOpacity: number
  morph: number
  relief: number
  bestScore: number
  scoreMipCount: number
  landContourInterval: number
  depthContourInterval: number
  contourOpacity: number
  hdr: boolean
  autoPalette: boolean
  showGrid: boolean
  preservePeaks: boolean
  showImagery: boolean
  terrainReady: boolean
  nativeDepth: boolean
  earthReady: boolean
  earthTilesReady: number
  poleHeights: readonly [number, number]
  meshRelief: number
  lonShift?: number
  sunDirection: readonly [number, number, number]
  eyePos: readonly [number, number, number]
}

const { offsets, floatSize } = SURFACE_UNIFORMS_LAYOUT

export function writeSurfaceUniforms(
  out: Float32Array,
  p: SurfaceUniformBase,
  matrix: Float32Array,
  pixelRatio: number,
  contourDetail: readonly [number, number],
  smallView?: Float32Array,
) {
  out.set(matrix, offsets.camera)
  out.set(p.anchors, offsets.anchors)
  out[offsets.cutoff] = p.cutoff
  out[offsets.contrast] = p.contrast
  out[offsets.topRange] = p.topRange
  out[offsets.emission] = p.emission
  out[offsets.contextFloor] = p.contextFloor
  out[offsets.contextOpacity] = p.contextOpacity
  out[offsets.minimumScore] = p.minimumScore
  out[offsets.highlightOpacity] = p.highlightOpacity
  out[offsets.morph] = p.morph
  out[offsets.relief] = p.relief
  out[offsets.bestScore] = p.bestScore
  out[offsets.scoreMipCount] = p.scoreMipCount
  out[offsets.landContourInterval] = p.landContourInterval
  out[offsets.depthContourInterval] = p.depthContourInterval
  out[offsets.contourOpacity] = p.contourOpacity
  out[offsets.pixelRatio] = pixelRatio
  out[offsets.contourDetail] = contourDetail[0]
  out[offsets.contourDetail + 1] = contourDetail[1]
  out[offsets._padDetail] = 0
  out[offsets.hdr] = Number(p.hdr)
  out[offsets.autoPalette] = Number(p.autoPalette)
  out[offsets.showGrid] = Number(p.showGrid)
  out[offsets.preservePeaks] = Number(p.preservePeaks)
  out[offsets.showImagery] = Number(p.showImagery)
  out[offsets.terrainReady] = Number(p.terrainReady)
  out[offsets.nativeDepth] = Number(p.nativeDepth)
  out[offsets.earthReady] = Number(p.earthReady)
  out[offsets.earthTilesReady] = Number(p.earthTilesReady)
  out[offsets.southPoleHeight] = p.poleHeights[0]
  out[offsets.northPoleHeight] = p.poleHeights[1]
  out[offsets.meshRelief] = p.meshRelief
  out[offsets.lonShift] = p.lonShift ?? 0
  out[offsets.sunDirection] = p.sunDirection[0]
  out[offsets.sunDirection + 1] = p.sunDirection[1]
  out[offsets.sunDirection + 2] = p.sunDirection[2]
  out[offsets._padSun] = 0
  out[offsets.eyePos] = p.eyePos[0]
  out[offsets.eyePos + 1] = p.eyePos[1]
  out[offsets.eyePos + 2] = p.eyePos[2]
  out[offsets._padEye] = 0
  if (smallView) out.set(smallView, offsets.camRight)
  else out.fill(0, offsets.camRight, floatSize)
}
