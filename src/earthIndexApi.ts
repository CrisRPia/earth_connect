import { raceAbort } from './earth-score/abort.ts'
import type { PlanetaryShaderMeasurement } from './earth-score/planetShaderSchema.ts'
import type { BodyId } from './explorerData.ts'
import { Av1Height10Decoder } from './shader-test/ecv3Decoders.ts'
import { ECV3_CDN_BASE } from './shader-test/ecv3-tile-cache.ts'
import { Ecp1PackReader, httpQueryRangeByteSource, type Ecp1Av1Decoder } from './workspace/ecp1Reader.ts'

const ECP1_VERSION_TAG = 'ecp1v1'
const ECP1_URLS: Record<BodyId, string> = {
  moon: `${ECV3_CDN_BASE}/ecp1/moon-1km.ecp1?v=${ECP1_VERSION_TAG}`,
  mars: `${ECV3_CDN_BASE}/ecp1/mars-1km.ecp1?v=${ECP1_VERSION_TAG}`,
}

export type SampleMeasurement = PlanetaryShaderMeasurement & { sourceId?: string }
export type SampleResult = { measurements: readonly SampleMeasurement[]; partial: boolean; cached: boolean }

const av1Decoders = new Map<number, Av1Height10Decoder>()
const readers = new Map<BodyId, Promise<Ecp1PackReader>>()

const sharedAv1Decoder: Ecp1Av1Decoder = async (obuBytes, tileSize, signal) => {
  let decoder = av1Decoders.get(tileSize)
  if (!decoder) {
    decoder = new Av1Height10Decoder(tileSize)
    av1Decoders.set(tileSize, decoder)
  }
  const activeSignal = signal ?? new AbortController().signal
  return decoder.decode(obuBytes, activeSignal, 0)
}

function openBodyPack(body: BodyId): Promise<Ecp1PackReader> {
  let pending = readers.get(body)
  if (!pending) {
    pending = Ecp1PackReader.open(httpQueryRangeByteSource(ECP1_URLS[body]), {
      av1Decoder: sharedAv1Decoder,
      maxDecodedTiles: 96,
    }).catch(err => {
      if (readers.get(body) === pending) readers.delete(body)
      throw err
    })
    readers.set(body, pending)
  }
  return pending
}

function errorText(error: unknown) {
  if (error instanceof Error) return error.message
  return String(error)
}

export function friendlyApiError(error: unknown) {
  const message = errorText(error)
  if (/deadline|timeout/i.test(message)) return 'Planetary data fetch timed out. Try again.'
  if (/fetch|network|unavailable/i.test(message)) return 'Planetary data is offline. Try again shortly.'
  return message
}

export async function samplePoint(
  body: BodyId,
  latitude: number,
  longitude: number,
  signal: AbortSignal,
): Promise<SampleResult> {
  const reader = await raceAbort(openBodyPack(body), signal)
  const result = await reader.samplePoint(latitude, longitude, signal)
  return {
    measurements: result.measurements,
    partial: result.partial,
    cached: result.cached,
  }
}
