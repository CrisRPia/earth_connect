import type { Ecv3Pack, Ecv3TileEntry } from './ecv3.ts'
import type { TilePageDirty, TileVec3 } from './virtual-tiles.ts'

export type Ecv3TileLoupe = { lon: number; lat: number; zoom: number }
export type Ecv3RayHit = { lon: number; lat: number; cosIncidence: number }
export type Ecv3ViewCamera = {
  eye: TileVec3
  right: TileVec3
  up: TileVec3
  back: TileVec3
  aspect: number
  intersect: (eye: TileVec3, right: TileVec3, up: TileVec3, back: TileVec3, sx: number, sy: number) => Ecv3RayHit | null
  morph: number
  planetary: boolean
}
export type Ecv3ViewMotion = {
  dx: number
  dy: number
  dz: number
  panSpeed: number
  zoomRatio: number
  moved: boolean
  prevMpp: number
}
export type Ecv3ViewRay = { lon: number; lat: number; effectiveMpp: number; priority: number }
export type Ecv3ViewDemand<B extends string> = {
  body: B
  camera: Ecv3ViewCamera
  state: Ecv3BodyState
  normalBias: number
  mpp: number
  l0TexelM: number
  entryThreshold: number
  selectionThreshold: number
  albedo: Map<number, Ecv3TileJob<B>>
  normal: Map<number, Ecv3TileJob<B>>
  onscreenMissing: number
  maxLevel: number
}
export type Ecv3ViewSampling = {
  halo: number
  priorityBias: number
  includeParent?: boolean
  primary?: boolean
  prewarm?: boolean
}
export type Ecv3TileTarget = { level: number; tx: number; ty: number; primary: boolean }
export type Ecv3ZoomCone<B extends string> = {
  body: B
  u: number
  v: number
  startLevel: number
  prefetchLoaded: boolean
  pendingPacks: Set<number>
}
export type Ecv3ViewAdmission<B extends string> = {
  zoomSuppressing: boolean
  frame: number
  nextDemand: Set<string>
  nextQueue: Ecv3TileJob<B>[]
}

export type Ecv3ViewSnapshot<B extends string> = {
  body: B
  eye: [number, number, number]
  back: [number, number, number]
  right: [number, number, number]
  aspect: number
  morph: number
  mpp: number
  loupeLon: number
  loupeLat: number
  loupeZoom: number
  indexRevision: number
  coneSettled: boolean
}

export function sameEcv3View<B extends string>(
  prev: Ecv3ViewSnapshot<B> | null,
  body: B,
  camera: { eye: TileVec3; back: TileVec3; right: TileVec3; aspect: number; morph: number },
  mpp: number,
  loupe: { lon: number; lat: number; zoom: number } | null | undefined,
  state: { indexRevision: number; coneSettled: boolean },
) {
  if (
    !prev ||
    prev.body !== body ||
    prev.indexRevision !== state.indexRevision ||
    prev.coneSettled !== state.coneSettled
  )
    return false
  const ratio = prev.mpp > 0 ? mpp / prev.mpp : 0
  if (
    Math.abs(ratio - 1) > 1e-4 ||
    Math.abs(camera.aspect - prev.aspect) > 1e-6 ||
    Math.abs(camera.morph - prev.morph) > 1e-6
  )
    return false
  const dEye = Math.hypot(camera.eye[0] - prev.eye[0], camera.eye[1] - prev.eye[1], camera.eye[2] - prev.eye[2])
  if (dEye > 1e-7) return false
  const dOri = Math.max(
    Math.abs(camera.back[0] - prev.back[0]),
    Math.abs(camera.back[1] - prev.back[1]),
    Math.abs(camera.back[2] - prev.back[2]),
    Math.abs(camera.right[0] - prev.right[0]),
    Math.abs(camera.right[1] - prev.right[1]),
    Math.abs(camera.right[2] - prev.right[2]),
  )
  if (dOri > 1e-6) return false
  const lZoom = loupe?.zoom ?? 0
  if (Math.abs(lZoom - prev.loupeZoom) > 1e-6) return false
  if (lZoom > 0 && loupe) {
    if (Math.abs(loupe.lon - prev.loupeLon) > 1e-6 || Math.abs(loupe.lat - prev.loupeLat) > 1e-6) return false
  }
  return true
}

export function writeEcv3ViewSnapshot<B extends string>(
  target: Ecv3ViewSnapshot<B> | null,
  body: B,
  camera: { eye: TileVec3; back: TileVec3; right: TileVec3; aspect: number; morph: number },
  mpp: number,
  loupe: { lon: number; lat: number; zoom: number } | null | undefined,
  state: { indexRevision: number; coneSettled: boolean },
): Ecv3ViewSnapshot<B> {
  const snap: Ecv3ViewSnapshot<B> = target ?? {
    body,
    eye: [0, 0, 0],
    back: [0, 0, 0],
    right: [0, 0, 0],
    aspect: 0,
    morph: 0,
    mpp: 0,
    loupeLon: 0,
    loupeLat: 0,
    loupeZoom: 0,
    indexRevision: -1,
    coneSettled: false,
  }
  snap.body = body
  snap.eye[0] = camera.eye[0]
  snap.eye[1] = camera.eye[1]
  snap.eye[2] = camera.eye[2]
  snap.back[0] = camera.back[0]
  snap.back[1] = camera.back[1]
  snap.back[2] = camera.back[2]
  snap.right[0] = camera.right[0]
  snap.right[1] = camera.right[1]
  snap.right[2] = camera.right[2]
  snap.aspect = camera.aspect
  snap.morph = camera.morph
  snap.mpp = mpp
  snap.loupeLon = loupe?.lon ?? 0
  snap.loupeLat = loupe?.lat ?? 0
  snap.loupeZoom = loupe?.zoom ?? 0
  snap.indexRevision = state.indexRevision
  snap.coneSettled = state.coneSettled
  return snap
}

export type Ecv3TileSlot<B extends string> = {
  body: B
  kind: 0 | 1
  key: number
  level: number
  tx: number
  ty: number
  lastUsed: number
  readyAt: number
}

export type Ecv3TileJob<B extends string> = {
  body: B
  kind: 0 | 1
  key: number
  level: number
  tx: number
  ty: number
  priority: number
}

export type Ecv3BodyState = {
  packs: (Ecv3Pack | null)[]
  loadingPacks: Set<number>
  failedPacks: Set<number>
  index: Map<number, Ecv3TileEntry>
  residentAlbedo: Map<number, number>
  residentNormal: Map<number, number>
  inFlight: Set<number>
  pageData: Uint8Array<ArrayBuffer>
  pageAlbedoView: Uint8Array<ArrayBuffer>
  pageNormalView: Uint8Array<ArrayBuffer>
  pageTexture: GPUTexture
  pageDirty: readonly [TilePageDirty, TilePageDirty]
  pagePaintLevel: number
  viewMaxLevel: number
  indexed: boolean
  indexRevision: number
  lastEye: [number, number, number] | null
  lastMpp: number
}

export type Ecv3TileCacheConfig<B extends string> = {
  bodies: readonly B[]
  baseCols: number
  baseRows: number
  levelCount: number
  packCount: number
  slotCapacity: number
  fadeStride: number
  labelPrefix: string
  storage: 'separate' | 'combined'
}
