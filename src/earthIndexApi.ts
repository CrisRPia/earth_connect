import { raceAbort } from './earth-score/abort.ts'
import type { PlanetaryShaderMeasurement } from './earth-score/planetShaderSchema.ts'
import type { BodyId } from './explorerData.ts'
import { Av1Height10Decoder } from './shader-test/ecv3Decoders.ts'
import { ECV3_CDN_BASE } from './shader-test/ecv3-tile-cache.ts'
import {
  blobByteSource,
  Ecp1PackReader,
  httpQueryRangeByteSource,
  type Ecp1Av1Decoder,
} from './workspace/ecp1Reader.ts'
import type { WorkspaceAssets } from './workspace/workspaceAssets.ts'

export const PLANETARY_PACK_PATHS: Record<BodyId, string> = {
  moon: 'compute-data/planetary/moon-1km.ecp1',
  mars: 'compute-data/planetary/mars-1km.ecp1',
}

const ECP1_VERSION_TAG = 'ecp1v1'
const ECP1_URLS: Record<BodyId, string> = {
  moon: `${ECV3_CDN_BASE}/ecp1/moon-1km.ecp1?v=${ECP1_VERSION_TAG}`,
  mars: `${ECV3_CDN_BASE}/ecp1/mars-1km.ecp1?v=${ECP1_VERSION_TAG}`,
}

export type SampleMeasurement = PlanetaryShaderMeasurement & { sourceId?: string }
export type SampleResult = { measurements: readonly SampleMeasurement[]; partial: boolean; cached: boolean }

const av1Decoders = new Map<number, Av1Height10Decoder>()
const remoteReaders = new Map<BodyId, Promise<Ecp1PackReader>>()
const assetReaders = new WeakMap<WorkspaceAssets, Map<BodyId, Promise<Ecp1PackReader>>>()

const sharedAv1Decoder: Ecp1Av1Decoder = async (obuBytes, tileSize, signal) => {
  let decoder = av1Decoders.get(tileSize)
  if (!decoder) {
    decoder = new Av1Height10Decoder(tileSize)
    av1Decoders.set(tileSize, decoder)
  }
  const activeSignal = signal ?? new AbortController().signal
  return decoder.decode(obuBytes, activeSignal, 0)
}

function openRemotePack(body: BodyId): Promise<Ecp1PackReader> {
  let pending = remoteReaders.get(body)
  if (!pending) {
    pending = Ecp1PackReader.open(httpQueryRangeByteSource(ECP1_URLS[body]), {
      av1Decoder: sharedAv1Decoder,
      maxDecodedTiles: 96,
    }).catch(err => {
      if (remoteReaders.get(body) === pending) remoteReaders.delete(body)
      throw err
    })
    remoteReaders.set(body, pending)
  }
  return pending
}

function openLocalPack(assets: WorkspaceAssets, body: BodyId): Promise<Ecp1PackReader> {
  let map = assetReaders.get(assets)
  if (!map) {
    map = new Map()
    assetReaders.set(assets, map)
  }
  let pending = map.get(body)
  if (!pending) {
    const ownerSignal = new AbortController().signal
    pending = assets
      .blob(PLANETARY_PACK_PATHS[body], ownerSignal)
      .then(blob =>
        Ecp1PackReader.open(blobByteSource(blob), {
          av1Decoder: sharedAv1Decoder,
          maxDecodedTiles: 96,
        }),
      )
      .catch(() => openRemotePack(body))
      .catch(err => {
        if (map.get(body) === pending) map.delete(body)
        throw err
      })
    map.set(body, pending)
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

export function createSamplePoint(assets?: WorkspaceAssets) {
  return async function samplePointFromSource(
    body: BodyId,
    latitude: number,
    longitude: number,
    signal: AbortSignal,
  ): Promise<SampleResult> {
    const reader = await raceAbort(assets ? openLocalPack(assets, body) : openRemotePack(body), signal)
    const result = await reader.samplePoint(latitude, longitude, signal)
    return {
      measurements: result.measurements,
      partial: result.partial,
      cached: result.cached,
    }
  }
}

export const samplePoint = createSamplePoint()
