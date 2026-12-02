import { BinaryReader } from './binaryReader.ts'
import type { Terrain } from './terrain.ts'

export const ECT3_MAGIC = 0x45435433
export const ECT3_HEADER_BYTES = 32

export type ZstdRawDecoder = (frame: ArrayBuffer, signal?: AbortSignal) => Promise<Uint8Array<ArrayBuffer>>

export type Ect3Header = {
  width: number
  height: number
  flags: number
  minElev: number
  maxElev: number
  avifBytes: number
  coastZstdBytes: number
}

export type Ect3PayloadInput = {
  width: number
  height: number
  flags: number
  minElev: number
  maxElev: number
  samples: Uint16Array
  maxVal: number
  coastDeltaPayload?: Uint8Array | null
}

const MDAT_TYPE = 0x6d646174

export function parseEct3Header(buffer: ArrayBuffer): Ect3Header {
  const reader = new BinaryReader(buffer)
  if (!reader.has(ECT3_HEADER_BYTES) || reader.u32(false) !== ECT3_MAGIC) {
    throw new Error('Invalid ECT3 terrain header.')
  }
  const width = reader.u32()
  const height = reader.u32()
  const flags = reader.u32()
  const minElev = reader.f32()
  const maxElev = reader.f32()
  const avifBytes = reader.u32()
  const coastZstdBytes = reader.u32()
  if (
    !width ||
    !height ||
    width > 16384 ||
    height > 16384 ||
    !Number.isFinite(minElev) ||
    !Number.isFinite(maxElev) ||
    avifBytes === 0 ||
    ECT3_HEADER_BYTES + avifBytes + coastZstdBytes > buffer.byteLength
  ) {
    throw new Error('Invalid ECT3 terrain dimensions or length.')
  }
  return { width, height, flags, minElev, maxElev, avifBytes, coastZstdBytes }
}

/** Extract the raw AV1 OBU payload from the top-level ISOBMFF `mdat` box of a single-frame AVIF. */
export function extractAvifPrimaryObu(avif: Uint8Array): Uint8Array | null {
  const view = new DataView(avif.buffer, avif.byteOffset, avif.byteLength)
  let pos = 0
  while (pos + 8 <= avif.byteLength) {
    const rawSize = view.getUint32(pos, false)
    const type = view.getUint32(pos + 4, false)
    let headerLen = 8
    let boxEnd: number
    if (rawSize === 0) {
      boxEnd = avif.byteLength
    } else if (rawSize === 1) {
      if (pos + 16 > avif.byteLength) return null
      const hi = view.getUint32(pos + 8, false)
      const lo = view.getUint32(pos + 12, false)
      if (hi !== 0) return null
      headerLen = 16
      boxEnd = pos + lo
    } else {
      if (rawSize < 8) return null
      boxEnd = pos + rawSize
    }
    if (boxEnd > avif.byteLength || boxEnd < pos + headerLen) return null
    if (type === MDAT_TYPE) return avif.subarray(pos + headerLen, boxEnd)
    pos = boxEnd
  }
  return null
}

function readPlaneU16(buf: ArrayBuffer, layout: PlaneLayout, width: number, height: number): Uint16Array<ArrayBuffer> {
  const samples = new Uint16Array(width * height)
  const dst = new Uint8Array(samples.buffer)
  const src = new Uint8Array(buf)
  const rowBytes = width * 2
  for (let y = 0; y < height; y++) {
    const srcStart = layout.offset + y * layout.stride
    dst.set(src.subarray(srcStart, srcStart + rowBytes), y * rowBytes)
  }
  return samples
}

async function copyVideoFrame10(
  frame: VideoFrame,
  width: number,
  height: number,
  signal?: AbortSignal,
): Promise<{ samples: Uint16Array<ArrayBuffer>; maxVal: number } | null> {
  const format: string = frame.format ?? ''
  if (!format.includes('10') || typeof frame.allocationSize !== 'function' || typeof frame.copyTo !== 'function') {
    return null
  }
  const buf = new ArrayBuffer(frame.allocationSize())
  const layouts = await frame.copyTo(buf)
  signal?.throwIfAborted()
  if (!layouts.length) return null
  const maxVal = format === 'P010' ? 65472 : 1023
  return { samples: readPlaneU16(buf, layouts[0], width, height), maxVal }
}

function closeVideoDecoder(vd: VideoDecoder | null) {
  if (!vd || vd.state === 'closed') return
  try {
    vd.close()
  } catch {
    // Ignore decoder shutdown errors.
  }
}

async function decodeAvifViaVideoDecoder(
  avif: Uint8Array,
  width: number,
  height: number,
  signal?: AbortSignal,
): Promise<{ samples: Uint16Array<ArrayBuffer>; maxVal: number } | null> {
  if (typeof VideoDecoder === 'undefined' || typeof EncodedVideoChunk === 'undefined') return null
  const obu = extractAvifPrimaryObu(avif)
  if (!obu || obu.byteLength === 0) return null

  let outputFrame: VideoFrame | null = null
  let failed = false
  let vd: VideoDecoder | null = null
  try {
    vd = new VideoDecoder({
      output: frame => {
        if (outputFrame) frame.close()
        else outputFrame = frame
      },
      error: () => {
        failed = true
      },
    })
    vd.configure({
      codec: 'av01.0.12M.10',
      codedWidth: width,
      codedHeight: height,
      hardwareAcceleration: 'prefer-software',
    })
    vd.decode(new EncodedVideoChunk({ type: 'key', timestamp: 0, data: obu }))
    await vd.flush()
    signal?.throwIfAborted()
    if (failed || !outputFrame) return null
    return await copyVideoFrame10(outputFrame, width, height, signal)
  } catch (error) {
    if (signal?.aborted) throw error
    return null
  } finally {
    if (outputFrame) (outputFrame as VideoFrame).close()
    closeVideoDecoder(vd)
  }
}

async function decodeAvifViaBitmap(
  avif: Uint8Array<ArrayBuffer>,
  width: number,
  height: number,
  signal?: AbortSignal,
): Promise<{ samples: Uint16Array<ArrayBuffer>; maxVal: number }> {
  const bitmap = await createImageBitmap(new Blob([avif], { type: 'image/avif' }), {
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
  })
  try {
    signal?.throwIfAborted()
    let data: Uint8ClampedArray
    if (typeof OffscreenCanvas !== 'undefined') {
      const canvas = new OffscreenCanvas(width, height)
      const ctx = canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) throw new Error('Unable to acquire 2D context for ECT3 terrain decode.')
      ctx.drawImage(bitmap, 0, 0, width, height)
      data = ctx.getImageData(0, 0, width, height).data
    } else {
      const canvas = document.createElement('canvas')
      canvas.width = width
      canvas.height = height
      const ctx = canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) throw new Error('Unable to acquire 2D context for ECT3 terrain decode.')
      ctx.drawImage(bitmap, 0, 0, width, height)
      data = ctx.getImageData(0, 0, width, height).data
    }
    const count = width * height
    const samples = new Uint16Array(count)
    for (let i = 0; i < count; i++) samples[i] = data[i * 4]
    return { samples, maxVal: 255 }
  } finally {
    bitmap.close()
  }
}

function decodePredictedCoast(width: number, height: number, coastDelta: Uint8Array, pixels: Uint8ClampedArray) {
  const prevCoast = new Uint8Array(width)
  for (let y = 0; y < height; y++) {
    const rowOff = y * width
    let leftCoast = 128
    for (let x = 0; x < width; x++) {
      const i = rowOff + x
      const czz = coastDelta[i]
      const cs = (czz >>> 1) ^ -(czz & 1)
      const cpred = y === 0 ? (x === 0 ? 128 : leftCoast) : x === 0 ? prevCoast[0] : (leftCoast + prevCoast[x]) >> 1
      const ccode = (cpred + cs) & 0xff
      leftCoast = ccode
      prevCoast[x] = ccode
      const o = i * 4
      pixels[o + 2] = ccode
      pixels[o + 3] = 255
    }
  }
}

/** Reconstruct Terrain pixels from decoded ECT3 elevation samples and optional delta-zigzag coast bytes. */
export function decodeTerrainEct3Payload({
  width,
  height,
  flags,
  minElev,
  maxElev,
  samples,
  maxVal,
  coastDeltaPayload,
}: Ect3PayloadInput): Terrain {
  const count = width * height
  const hasCoast = Boolean(flags & 4)
  if (!width || !height || width > 16384 || height > 16384 || samples.length !== count || !(maxVal > 0)) {
    throw new Error('Invalid ECT3 terrain payload dimensions.')
  }
  if (hasCoast && (!coastDeltaPayload || coastDeltaPayload.byteLength !== count)) {
    throw new Error('Invalid ECT3 coast payload length.')
  }
  const stride: 2 | 4 = hasCoast ? 4 : 2
  const pixels = new Uint8ClampedArray(count * stride)
  const span = Math.max(maxElev - minElev, 1)
  const scale = span / maxVal
  for (let i = 0; i < count; i++) {
    const metres = minElev + samples[i] * scale
    const code = Math.max(0, Math.min(65535, Math.round(metres + 32768)))
    const o = i * stride
    pixels[o] = code >> 8
    pixels[o + 1] = code & 255
  }
  if (hasCoast && coastDeltaPayload) {
    decodePredictedCoast(width, height, coastDeltaPayload, pixels)
  }
  return { pixels, width, height, stride, polarSmoothed: Boolean(flags & 2) }
}

export async function decodeTerrainEct3(
  buffer: ArrayBuffer,
  decodeZstdRaw?: ZstdRawDecoder,
  signal?: AbortSignal,
): Promise<Terrain> {
  const header = parseEct3Header(buffer)
  const hasCoast = Boolean(header.flags & 4)
  if (hasCoast && (!decodeZstdRaw || header.coastZstdBytes === 0)) {
    throw new Error('Zstd decoder and coast stream are required for ECT3 terrain with coast.')
  }
  const avifSlice = new Uint8Array(buffer.slice(ECT3_HEADER_BYTES, ECT3_HEADER_BYTES + header.avifBytes))
  const coastStart = ECT3_HEADER_BYTES + header.avifBytes
  const coastPromise =
    hasCoast && decodeZstdRaw
      ? decodeZstdRaw(buffer.slice(coastStart, coastStart + header.coastZstdBytes), signal)
      : Promise.resolve(null)
  const elevPromise = decodeAvifViaVideoDecoder(avifSlice, header.width, header.height, signal).then(
    decoded => decoded ?? decodeAvifViaBitmap(avifSlice, header.width, header.height, signal),
  )
  const [{ samples, maxVal }, coastDeltaPayload] = await Promise.all([elevPromise, coastPromise])
  signal?.throwIfAborted()
  return decodeTerrainEct3Payload({
    width: header.width,
    height: header.height,
    flags: header.flags,
    minElev: header.minElev,
    maxElev: header.maxElev,
    samples,
    maxVal,
    coastDeltaPayload,
  })
}
