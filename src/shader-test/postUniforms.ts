import type { LoupeOverlay, MarkerUniform, PostMarkers, Presentation } from './postprocess.ts'
import {
  BLOOM_UNIFORMS_LAYOUT,
  CURSOR_UNIFORMS_LAYOUT,
  LOUPE_UNIFORMS_LAYOUT,
  MARKER_RECORD_LAYOUT,
  MOTION_LAYOUT,
  POST_UNIFORMS_LAYOUT,
} from './wgslLayouts.generated.ts'

type Viewport = { width: number; height: number }

const markerSize = MARKER_RECORD_LAYOUT.floatSize
const markerFields = MARKER_RECORD_LAYOUT.offsets

function writeMarkerRecord(out: Float32Array, offset: number, marker: MarkerUniform) {
  out[offset + markerFields.uv] = marker.u
  out[offset + markerFields.uv + 1] = marker.v
  out[offset + markerFields.opacity] = marker.opacity
  out[offset + markerFields.unitsPerPixel] = marker.unitsPerPixel
}

export function packSelectedMarkers(out: Float32Array, { selEarth, selMoon, selMars }: PostMarkers) {
  writeMarkerRecord(out, 0, selEarth)
  writeMarkerRecord(out, markerSize, selMoon)
  writeMarkerRecord(out, 2 * markerSize, selMars)
  return selEarth.opacity > 0.005 || selMoon.opacity > 0.005 || selMars.opacity > 0.005
}

export function selectedMarkerStorage() {
  return new Float32Array(3 * markerSize)
}

export class PostUniforms {
  readonly bloom: GPUBuffer[]
  readonly composite: GPUBuffer
  readonly cursor: GPUBuffer
  readonly loupe: GPUBuffer
  private motion?: GPUBuffer
  private readonly bloomScratch = new Float32Array(BLOOM_UNIFORMS_LAYOUT.floatSize)
  private readonly compositeScratch = new Float32Array(POST_UNIFORMS_LAYOUT.floatSize)
  private readonly cursorScratch = new Float32Array(CURSOR_UNIFORMS_LAYOUT.floatSize)
  private readonly loupeScratch = new Float32Array(LOUPE_UNIFORMS_LAYOUT.floatSize)

  constructor(private readonly device: GPUDevice) {
    this.bloom = [0, 1, 2].map(i => this.create(`Bloom parameters ${i}`, BLOOM_UNIFORMS_LAYOUT.byteSize))
    this.composite = this.create('Display parameters', POST_UNIFORMS_LAYOUT.byteSize)
    this.cursor = this.create('Space cursor parameters', CURSOR_UNIFORMS_LAYOUT.byteSize)
    this.loupe = this.create('Optical loupe parameters', LOUPE_UNIFORMS_LAYOUT.byteSize)
  }

  private create(label: string, size: number) {
    return this.device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  }

  motionBuffer() {
    return (this.motion ??= this.create('Camera motion parameters', MOTION_LAYOUT.byteSize))
  }

  writePresentation(
    p: Presentation,
    viewport: Viewport,
    coverageValid: boolean,
    displayOnlyHover: boolean,
    bakedMode: 0 | 1 | 2,
    hasOrbits: boolean,
  ) {
    const fields = POST_UNIFORMS_LAYOUT.offsets
    const out = this.compositeScratch
    out[fields.hoverScreenPx] = p.hoverScreen?.[0] ?? 0
    out[fields.hoverScreenPx + 1] = p.hoverScreen?.[1] ?? 0
    out[fields.hasHoverScreen] = Number(Boolean(p.hoverScreen))
    out[fields.hdr] = Number(p.hdr)
    out[fields.exposure] = p.exposure
    out[fields.bloomGlow] = p.hdr ? p.glow : 0
    out[fields.pixelRatio] = p.ratio
    out[fields.showDataBoundary] = Number(p.dataBoundary && coverageValid)
    out[fields.displayOnlyHover] = Number(displayOnlyHover)
    out[fields.hoverBody] = p.hoverBody
    out[fields.outSizePx] = viewport.width
    out[fields.outSizePx + 1] = viewport.height
    writeMarkerRecord(out, fields.hover, p.markers.hover)
    out[fields.earthMorph] = p.markers.earthMorph
    out[fields.bakedMode] = bakedMode
    out[fields.hasOrbits] = Number(hasOrbits)
    out[fields.bakeMarkers] = Number(bakedMode !== 0)
    writeMarkerRecord(out, fields.selEarth, p.markers.selEarth)
    writeMarkerRecord(out, fields.selMoon, p.markers.selMoon)
    writeMarkerRecord(out, fields.selMars, p.markers.selMars)
    this.device.queue.writeBuffer(this.composite, 0, out)
  }

  writeBloom(index: number, width: number, height: number, ratio: number) {
    const fields = BLOOM_UNIFORMS_LAYOUT.offsets
    const out = this.bloomScratch
    out[fields.texelStep] = index === 0 ? 1 / width : index === 1 ? (2 * ratio) / width : 0
    out[fields.texelStep + 1] = index === 0 ? 1 / height : index === 2 ? (2 * ratio) / height : 0
    out[fields.downsample] = Number(index === 0)
    this.device.queue.writeBuffer(this.bloom[index], 0, out)
  }

  writeCursor(cursor: [number, number], viewport: Viewport, ratio: number) {
    const fields = CURSOR_UNIFORMS_LAYOUT.offsets
    const out = this.cursorScratch
    out[fields.centerPx] = cursor[0]
    out[fields.centerPx + 1] = cursor[1]
    out[fields.viewportPx] = viewport.width
    out[fields.viewportPx + 1] = viewport.height
    out[fields.pixelRatio] = ratio
    this.device.queue.writeBuffer(this.cursor, 0, out)
  }

  writeLoupe(p: Presentation, loupe: LoupeOverlay, viewport: Viewport) {
    const fields = LOUPE_UNIFORMS_LAYOUT.offsets
    const out = this.loupeScratch
    out[fields.centerPx] = loupe.x
    out[fields.centerPx + 1] = loupe.y
    out[fields.radiusCss] = loupe.radiusCss
    out[fields.pixelRatio] = p.ratio
    out[fields.viewportPx] = viewport.width
    out[fields.viewportPx + 1] = viewport.height
    out[fields.exposure] = p.exposure
    out[fields.hdr] = Number(p.hdr)
    out[fields.aimOffsetCss] = loupe.aimX
    out[fields.aimOffsetCss + 1] = loupe.aimY
    out[fields.locked] = Number(loupe.locked)
    out[fields.selectedOffsetCss] = loupe.selected?.[0] ?? 0
    out[fields.selectedOffsetCss + 1] = loupe.selected?.[1] ?? 0
    out[fields.hasSelected] = Number(Boolean(loupe.selected))
    this.device.queue.writeBuffer(this.loupe, 0, out)
  }

  destroy() {
    this.motion?.destroy()
    for (const buffer of this.bloom) buffer.destroy()
    this.composite.destroy()
    this.cursor.destroy()
    this.loupe.destroy()
  }
}
