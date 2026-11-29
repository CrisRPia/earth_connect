import { SURFACE_UNIFORMS_LAYOUT } from './wgslLayouts.generated.ts'

const { offsets, floatSize } = SURFACE_UNIFORMS_LAYOUT

// The main view and loupe upload the same frame data to separate GPU buffers.
export function writeSurfaceView(
  out: Float32Array,
  matrix: Float32Array,
  pixelRatio: number,
  contourDetail: readonly [number, number],
  smallView?: Float32Array,
) {
  out.set(matrix, offsets.camera)
  out[offsets.pixelRatio] = pixelRatio
  out.set(contourDetail, offsets.contourDetail)
  if (smallView) out.set(smallView, offsets.camRight)
  else out.fill(0, offsets.camRight, floatSize)
}
