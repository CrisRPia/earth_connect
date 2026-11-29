import { contourDetail } from '../shader-test/contours.ts'
import type { ReadonlyVec3 } from '../shader-test/vec3.ts'
import { ANNOTATION_VIEW_LAYOUT, PLANET_TERRAIN_VIEW_LAYOUT } from '../shader-test/wgslLayouts.generated.ts'
import { PLANET_TERRAIN_SETTINGS as settings, type TerrainBody } from './planetTerrainMesh.ts'

const terrainOffsets = PLANET_TERRAIN_VIEW_LAYOUT.offsets
const annotationOffsets = ANNOTATION_VIEW_LAYOUT.offsets

export type PlanetTerrainDrawArgs = {
  matrix: Float32Array
  sunlight: ReadonlyVec3
  eye: ReadonlyVec3
  metresPerPixel: number
  hdr: boolean
  pixelRatio: number
  width: number
  height: number
  isSmall?: boolean
  reliefFade?: number
  smallView?: Float32Array
  tileFade?: number
}

export type PlanetTerrainAnnotationArgs = {
  matrix: Float32Array
  reliefFade?: number
  includeCoverage?: boolean
  width?: number
  height?: number
  isSmall?: boolean
  smallView?: Float32Array
  eye?: ReadonlyVec3
}

export function createPlanetTerrainParameters(body: TerrainBody, radius: number) {
  const out = new Float32Array(PLANET_TERRAIN_VIEW_LAYOUT.floatSize)
  const { relief, interval, low, high } = settings[body]
  out[terrainOffsets.radiusMeters] = radius * 1000
  out[terrainOffsets.relief] = relief
  out[terrainOffsets.majorContourInterval] = interval
  out[terrainOffsets.pixelRatio] = 1
  out.set(low, terrainOffsets.lowAlbedo)
  out.set(high, terrainOffsets.highAlbedo)
  out[terrainOffsets.bodyKind] = Number(body === 'mars')
  return out
}

export function writePlanetViewUniform(
  out: Float32Array,
  { matrix, eye, smallView }: Pick<PlanetTerrainAnnotationArgs, 'matrix' | 'eye' | 'smallView'>,
) {
  out.set(matrix, terrainOffsets.camera)
  if (eye) out.set(eye, terrainOffsets.eyeKm)
  if (smallView) out.set(smallView, terrainOffsets.camRight)
}

export function writePlanetSurfaceUniform(out: Float32Array, args: PlanetTerrainDrawArgs, tileFade: number) {
  const { sunlight, metresPerPixel, hdr, pixelRatio, reliefFade = 1 } = args
  const [minor, fine] = contourDetail(metresPerPixel)
  writePlanetViewUniform(out, args)
  out.set(sunlight, terrainOffsets.sunDirection)
  out[terrainOffsets.hdr] = Number(hdr)
  out[terrainOffsets.pixelRatio] = pixelRatio
  out[terrainOffsets.minorContourDetail] = minor
  out[terrainOffsets.fineContourDetail] = fine
  out[terrainOffsets.tilesReady] = tileFade
  out[terrainOffsets.reliefFade] = reliefFade
}

export function writePlanetAnnotationUniform(
  out: Float32Array,
  body: TerrainBody,
  matrix: Float32Array,
  radius: number,
  reliefFade: number,
) {
  out.set(matrix, annotationOffsets.camera)
  out[annotationOffsets.bodyUOffset] = body === 'moon' ? 2 : 4
  out[annotationOffsets.reliefFade] = reliefFade
  out[annotationOffsets.radiusKm] = radius
  out[annotationOffsets.relief] = settings[body].relief
}
