import { buildPickingBlocks, intersectPickingGrid } from './gridPicking.ts'
import { vec3Dot, vec3Sub, type MutableVec3 } from './vec3.ts'

export type Vec3 = MutableVec3
export type Rotation = [number, number, number, number]
export type Selection = { longitude: number; latitude: number; position: Vec3; elevation?: number }
export type Camera = {
  yaw: number
  pitch: number
  rotation?: Rotation
  center?: Vec3
  distance: number
  aspect: number
  near?: number
}
export const FOV = Math.PI / 4
export const COLUMNS = 512
export const ROWS = 256
export const EARTH_AXIS = 6378137
export const EARTH_FLATTENING = 1 / 298.257223563
export const EARTH_E2 = EARTH_FLATTENING * (2 - EARTH_FLATTENING)

export function sphericalNormal(longitude: number, latitude: number): Vec3 {
  if (Math.abs(latitude) === Math.PI / 2) return [0, Math.sign(latitude), 0]
  const c = Math.cos(latitude)
  return [c * Math.sin(longitude), Math.sin(latitude), c * Math.cos(longitude)]
}

export function wgs84UnitPoint(longitude: number, latitude: number, heightRatio = 0): Vec3 {
  const cos = Math.abs(latitude) === Math.PI / 2 ? 0 : Math.cos(latitude)
  const sin = Math.sin(latitude)
  const n = 1 / Math.sqrt(1 - EARTH_E2 * sin * sin)
  return [
    (n + heightRatio) * cos * Math.sin(longitude),
    (n * (1 - EARTH_E2) + heightRatio) * sin,
    (n + heightRatio) * cos * Math.cos(longitude),
  ]
}

export function ease(value: number) {
  return value * value * (3 - 2 * value)
}

// Equal Earth (Šavrič et al., 2018): strictly equal-area pseudocylindrical projection (~2.05:1).
const EE_A1 = 1.340264
const EE_A2 = -0.081106
const EE_A3 = 0.000893
const EE_A4 = 0.003796
const EE_M = Math.sqrt(3) / 2
const EE_X_SCALE = 2 / Math.sqrt(3)
export const EQUAL_EARTH_HALF_WIDTH = (Math.PI * EE_X_SCALE) / EE_A1
export const EQUAL_EARTH_HALF_HEIGHT = (() => {
  const t = Math.PI / 3,
    t2 = t * t,
    t6 = t2 * t2 * t2
  return t * (EE_A1 + EE_A2 * t2 + t6 * (EE_A3 + EE_A4 * t2))
})()

export function equalEarthProject(longitude: number, latitude: number): [number, number] {
  const theta = Math.asin(Math.max(-1, Math.min(1, EE_M * Math.sin(latitude))))
  const t2 = theta * theta,
    t6 = t2 * t2 * t2
  const d = EE_A1 + 3 * EE_A2 * t2 + t6 * (7 * EE_A3 + 9 * EE_A4 * t2)
  return [(EE_X_SCALE * longitude * Math.cos(theta)) / d, theta * (EE_A1 + EE_A2 * t2 + t6 * (EE_A3 + EE_A4 * t2))]
}

export function equalEarthInverse(x: number, y: number): { lon: number; lat: number } | null {
  if (Math.abs(y) > EQUAL_EARTH_HALF_HEIGHT) return null
  let theta = y / EE_A1
  let d = EE_A1
  for (let i = 0; i < 6; i++) {
    const t2 = theta * theta,
      t6 = t2 * t2 * t2
    d = EE_A1 + 3 * EE_A2 * t2 + t6 * (7 * EE_A3 + 9 * EE_A4 * t2)
    const f = theta * (EE_A1 + EE_A2 * t2 + t6 * (EE_A3 + EE_A4 * t2)) - y
    theta -= f / d
  }
  const cosT = Math.cos(theta)
  if (cosT < 1e-9) return null
  const lon = (x * d * EE_M) / cosT
  if (Math.abs(lon) > Math.PI) return null
  const lat = Math.asin(Math.max(-1, Math.min(1, Math.sin(theta) / EE_M)))
  return { lon, lat }
}

// Equal Earth flat map opening at ±180°, morphing smoothly to the WGS84 ellipsoid.
export function surfacePoint(
  longitude: number,
  latitude: number,
  morph: number,
  elevation = 0,
  exaggeration = 1,
): Vec3 {
  const height = (Math.max(0, elevation) / EARTH_AXIS) * exaggeration
  const [sx, sy, sz] = wgs84UnitPoint(longitude, latitude, height)
  const [px, py] = equalEarthProject(longitude, latitude)
  return [px * (1 - morph) + sx * morph, py * (1 - morph) + sy * morph, height * (1 - morph) + sz * morph]
}

// Compose in camera space: dragging always turns around the current screen axes,
// including when the camera is over a pole or upside down. Normalize each step.
export function orbitRotation(rotation: Rotation, horizontal: number, vertical: number): Rotation {
  const angle = Math.hypot(horizontal, vertical)
  if (angle === 0) return rotation
  const scale = -Math.sin(angle / 2) / angle
  const dx = vertical * scale,
    dy = horizontal * scale,
    dw = Math.cos(angle / 2)
  return composeRotation(rotation, [dx, dy, 0, dw])
}

/**
 * Production globe pointer-drag rotation: converts screen-space pixel deltas from the
 * grab point into screen-axis orbit angles scaled by the visible altitude above the surface.
 */
export function dragGlobeRotation(
  camera: Camera,
  fallbackRotation: Rotation,
  dxPx: number,
  dyPx: number,
  viewportHeight: number,
  morph = 1,
): Rotation {
  const scale = (2 * Math.tan(FOV / 2) * Math.max(0.001, camera.distance - ease(morph))) / Math.max(1, viewportHeight)
  return orbitRotation(camera.rotation ?? fallbackRotation, dxPx * scale, dyPx * scale)
}

function composeRotation(a: Rotation, b: Rotation): Rotation {
  const [x, y, z, w] = a,
    [dx, dy, dz, dw] = b
  const next: Rotation = [
    x * dw + w * dx + y * dz - z * dy,
    y * dw + z * dx + w * dy - x * dz,
    z * dw + x * dy - y * dx + w * dz,
    w * dw - x * dx - y * dy - z * dz,
  ]
  const length = Math.hypot(...next)
  return next.map(value => value / length) as Rotation
}

export function cameraBasis(camera: Camera) {
  const { yaw, pitch, distance } = camera
  let right: Vec3 = [Math.cos(yaw), 0, -Math.sin(yaw)]
  let up: Vec3 = [-Math.sin(yaw) * Math.sin(pitch), Math.cos(pitch), -Math.cos(yaw) * Math.sin(pitch)]
  let back: Vec3 = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)]
  if (camera.rotation) {
    const [x, y, z, w] = camera.rotation
    right = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)]
    up = [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)]
    back = [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]
  }
  const eye = back.map((value, i) => value * distance + (camera.center?.[i] ?? 0)) as Vec3
  return { right, up, back, eye }
}

export function grabCenter(camera: Camera, anchor: Vec3, ndcX: number, ndcY: number): Vec3 {
  const { right, up, back, eye } = cameraBasis(camera)
  const depth = dot(sub(eye, anchor), back),
    tangent = Math.tan(FOV / 2)
  return anchor.map(
    (value, i) =>
      (camera.center?.[i] ?? 0) +
      value -
      (eye[i] + depth * (-back[i] + right[i] * ndcX * tangent * camera.aspect + up[i] * ndcY * tangent)),
  ) as Vec3
}

export function cameraMatrix(camera: Camera): Float32Array {
  const { right: r, up: u, back: b, eye } = cameraBasis(camera)
  const dot = (a: Vec3, v: Vec3) => a[0] * v[0] + a[1] * v[1] + a[2] * v[2]
  const view = [
    r[0],
    u[0],
    b[0],
    0,
    r[1],
    u[1],
    b[1],
    0,
    r[2],
    u[2],
    b[2],
    0,
    -dot(r, eye),
    -dot(u, eye),
    -dot(b, eye),
    1,
  ]
  const f = 1 / Math.tan(FOV / 2),
    near = camera.near ?? 0.05,
    far = 100
  const projection = [
    f / camera.aspect,
    0,
    0,
    0,
    0,
    f,
    0,
    0,
    0,
    0,
    (far + near) / (near - far),
    -1,
    0,
    0,
    (2 * far * near) / (near - far),
    0,
  ]
  const result = new Float32Array(16)
  for (let col = 0; col < 4; col++)
    for (let row = 0; row < 4; row++) {
      for (let k = 0; k < 4; k++) result[col * 4 + row] += projection[k * 4 + row] * view[col * 4 + k]
    }
  return result
}

type Mesh = Readonly<{ columns: number; rows: number; uv: ArrayLike<number>; indices: ArrayLike<number> }>
let sharedGrid: Mesh | undefined

export function createMesh(columns = COLUMNS, rows = ROWS): Mesh {
  if (columns === COLUMNS && rows === ROWS) return (sharedGrid ??= Object.freeze(buildGrid(columns, rows)))
  return buildGrid(columns, rows)
}

function buildGrid(columns: number, rows: number): Mesh {
  const uv = new Float32Array((columns + 1) * (rows + 1) * 2)
  for (let y = 0; y <= rows; y++)
    for (let x = 0; x <= columns; x++) {
      const index = (y * (columns + 1) + x) * 2
      uv[index] = x / columns
      uv[index + 1] = y / rows
    }
  const indices = new Uint32Array(columns * rows * 6)
  for (let y = 0; y < rows; y++)
    for (let x = 0; x < columns; x++) {
      const a = y * (columns + 1) + x,
        b = a + 1,
        c = a + columns + 1,
        d = c + 1
      const i = (y * columns + x) * 6
      indices[i] = a
      indices[i + 1] = b
      indices[i + 2] = c
      indices[i + 3] = b
      indices[i + 4] = d
      indices[i + 5] = c
    }
  return { uv, indices, columns, rows }
}

const sub = vec3Sub
const dot = vec3Dot

type TerrainSurface = {
  heightAt: (longitude: number, latitude: number) => number
  exaggeration: number
  revision?: object
}
type PickGeometry = {
  columns: number
  indices: ArrayLike<number>
  positions: Float64Array
  basePositions: Float64Array
  unitDisp: Float64Array
  blocks: ReturnType<typeof buildPickingBlocks>
}

function preparePickGeometry(mesh: Mesh, morph: number, terrain?: TerrainSurface): PickGeometry {
  const vertexCount = mesh.uv.length / 2
  const positions = new Float64Array(vertexCount * 3)
  const basePositions = new Float64Array(vertexCount * 3)
  const unitDisp = new Float64Array(vertexCount * 3)
  const exaggeration = terrain?.exaggeration ?? 1
  const im = 1 - morph
  const oneMinusE2 = 1 - EARTH_E2
  for (let i = 0, o = 0; i < mesh.uv.length; i += 2, o += 3) {
    const longitude = (mesh.uv[i] - 0.5) * Math.PI * 2
    const latitude = (mesh.uv[i + 1] - 0.5) * Math.PI
    const sinLat = Math.sin(latitude)
    const cosLat = Math.abs(latitude) >= Math.PI / 2 - 1e-7 ? 0 : Math.cos(latitude)
    const nx = cosLat * Math.sin(longitude)
    const ny = sinLat
    const nz = cosLat * Math.cos(longitude)
    const n = 1 / Math.sqrt(1 - EARTH_E2 * sinLat * sinLat)
    let bx: number
    let by: number
    let bz: number
    if (morph >= 1) {
      bx = n * nx
      by = n * oneMinusE2 * ny
      bz = n * nz
    } else {
      const [px, py] = equalEarthProject(longitude, latitude)
      bx = px * im + n * nx * morph
      by = py * im + n * oneMinusE2 * ny * morph
      bz = n * nz * morph
    }
    const elev = terrain ? terrain.heightAt(longitude, latitude) : 0
    const unitH = elev > 0 ? elev / EARTH_AXIS : 0
    const dx = nx * morph * unitH
    const dy = ny * morph * unitH
    const dz = (im + nz * morph) * unitH
    basePositions[o] = bx
    basePositions[o + 1] = by
    basePositions[o + 2] = bz
    unitDisp[o] = dx
    unitDisp[o + 1] = dy
    unitDisp[o + 2] = dz
    positions[o] = bx + dx * exaggeration
    positions[o + 1] = by + dy * exaggeration
    positions[o + 2] = bz + dz * exaggeration
  }
  return {
    columns: mesh.columns,
    indices: mesh.indices,
    positions,
    basePositions,
    unitDisp,
    blocks: buildPickingBlocks(positions, mesh.columns, mesh.rows),
  }
}

function rescalePickGeometry(mesh: Mesh, prev: PickGeometry, exaggeration: number): PickGeometry {
  const { positions, basePositions, unitDisp } = prev
  for (let i = 0; i < positions.length; i++) {
    positions[i] = basePositions[i] + unitDisp[i] * exaggeration
  }
  return {
    columns: prev.columns,
    indices: prev.indices,
    positions,
    basePositions,
    unitDisp,
    blocks: buildPickingBlocks(positions, mesh.columns, mesh.rows),
  }
}

// Include shared edges despite roundoff, especially the longitude seam.
const pickTolerances = { pad: 1e-9, dirEps: 1e-15, detEps: 1e-10, edgeEps: 1e-9 }

// Geometry is invariant during camera motion. Rebuild only when the surface
// changes; reject whole 8x8-cell blocks before testing their exact triangles.
export class SurfacePicker {
  private readonly mesh: Mesh
  private morph: number
  private terrain?: TerrainSurface
  private readonly surface: { prepared: PickGeometry }

  constructor(mesh: Mesh, morph = 1, terrain?: TerrainSurface) {
    this.mesh = mesh
    this.morph = morph
    this.terrain = terrain
    this.surface = { prepared: preparePickGeometry(mesh, morph, terrain) }
  }

  isSurfaceCurrent(morph: number, terrain?: TerrainSurface) {
    return this.matchesBase(morph, terrain) && this.terrain?.exaggeration === terrain?.exaggeration
  }

  matchesBase(morph: number, terrain?: TerrainSurface) {
    return (
      this.morph === morph &&
      this.terrain?.revision === terrain?.revision &&
      this.terrain?.heightAt === terrain?.heightAt
    )
  }

  setSurface(morph: number, terrain?: TerrainSurface) {
    if (this.isSurfaceCurrent(morph, terrain)) return
    if (terrain && this.matchesBase(morph, terrain)) {
      this.surface.prepared = rescalePickGeometry(this.mesh, this.surface.prepared, terrain.exaggeration)
      this.terrain = terrain
      return
    }
    this.surface.prepared = preparePickGeometry(this.mesh, morph, terrain)
    this.morph = morph
    this.terrain = terrain
  }

  pick(ndcX: number, ndcY: number, camera: Camera) {
    return pickSurface(ndcX, ndcY, camera, this.morph, this.mesh, this.surface)
  }
}

// Match the fragment shader: longitude must be recovered from interpolated
// directions on the globe, rather than interpolated through the polar UV fan.
export function geographicCoordinates(uv: [number, number], direction: Vec3, morph: number) {
  const globeU = Math.atan2(direction[0], direction[2]) / (2 * Math.PI) + 0.5
  const globeV = Math.atan2(direction[1], Math.hypot(direction[0], direction[2])) / Math.PI + 0.5
  const delta = globeU - uv[0]
  const u = uv[0] + (delta - Math.floor(delta + 0.5)) * morph
  return { longitude: ((((u % 1) + 1) % 1) - 0.5) * 360, latitude: (uv[1] + (globeV - uv[1]) * morph - 0.5) * 180 }
}

// Intersect the same triangles that the vertex shader draws, including mid-morph.
export function pickSurface(
  ndcX: number,
  ndcY: number,
  camera: Camera,
  morph: number,
  mesh: ReturnType<typeof createMesh>,
  surface?: TerrainSurface | { terrain?: TerrainSurface; prepared?: PickGeometry },
): Selection | null {
  const { right, up, back, eye } = cameraBasis(camera)
  const t = Math.tan(FOV / 2)
  const direction = back.map((value, i) => -value + right[i] * ndcX * t * camera.aspect + up[i] * ndcY * t) as Vec3
  const ray = { eye, direction }
  const geometry =
    surface && 'heightAt' in surface
      ? preparePickGeometry(mesh, morph, surface)
      : (surface?.prepared ?? preparePickGeometry(mesh, morph, surface?.terrain))
  const hit = { triangle: -1, u: 0, v: 0 }
  const distance = intersectPickingGrid(geometry, ray, pickTolerances, 0, 1, hit)
  const { triangle, u: rawU, v: rawV } = hit
  if (triangle < 0) return null
  const ia = mesh.indices[triangle],
    ib = mesh.indices[triangle + 1],
    ic = mesh.indices[triangle + 2]
  const u = Math.max(0, Math.min(1, rawU))
  const v = Math.max(0, Math.min(1 - u, rawV))
  const weight = 1 - u - v
  const interpolate = (offset: number) =>
    mesh.uv[ia * 2 + offset] * weight + mesh.uv[ib * 2 + offset] * u + mesh.uv[ic * 2 + offset] * v
  const normal = (index: number): Vec3 => {
    const lon = (mesh.uv[index * 2] - 0.5) * Math.PI * 2
    const lat = (mesh.uv[index * 2 + 1] - 0.5) * Math.PI
    const cos = Math.abs(lat) === Math.PI / 2 ? 0 : Math.cos(lat)
    return [cos * Math.sin(lon), Math.sin(lat), cos * Math.cos(lon)]
  }
  const na = normal(ia),
    nb = normal(ib),
    nc = normal(ic)
  const geodetic = na.map((value, index) => value * weight + nb[index] * u + nc[index] * v) as Vec3
  return {
    ...geographicCoordinates([interpolate(0), interpolate(1)], geodetic, morph),
    position: eye.map((value, index) => value + direction[index] * distance) as Vec3,
  }
}
