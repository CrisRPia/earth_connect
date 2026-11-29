import { createMesh, sphericalNormal, type Vec3 } from '../shader-test/geometry.ts'
import { buildPickingBlocks } from '../shader-test/gridPicking.ts'
import { elevationAt, poleElevations, type Terrain } from '../shader-test/terrain.ts'
import { bodyRadius } from './solarSystem.ts'

export type TerrainBody = 'moon' | 'mars'

// sRGB fallback albedo stops linearized in the fragment shader when photographic albedo is absent.
export const PLANET_TERRAIN_SETTINGS = {
  moon: { relief: 2.2, interval: 1500, low: [0.24, 0.25, 0.27], high: [0.64, 0.65, 0.68] },
  mars: { relief: 3.0, interval: 2400, low: [0.28, 0.12, 0.07], high: [0.72, 0.39, 0.24] },
} as const

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))

/** Standalone geographic elevation sampler closing both poles consistently with the DEM. */
export function createPlanetElevationSampler(terrain: Terrain) {
  const [south, north] = poleElevations(terrain)
  return (longitude: number, latitude: number) => {
    if (latitude <= -Math.PI / 2) return south
    if (latitude >= Math.PI / 2) return north
    return elevationAt(terrain, longitude, latitude)
  }
}

export type PlanetPickingMesh = {
  radius: number
  columns: number
  rows: number
  positions: Float32Array
  indices: ArrayLike<number>
  blocks: ReturnType<typeof buildPickingBlocks>
  positionAt: (longitude: number, latitude: number) => Vec3
}

/** Compute a single displaced 3D surface point without building the full picking mesh. */
export function samplePlanetPosition(body: TerrainBody, terrain: Terrain, longitude: number, latitude: number): Vec3 {
  const { relief } = PLANET_TERRAIN_SETTINGS[body]
  const radius = bodyRadius(body)
  const elevation =
    Math.abs(latitude) < Math.PI / 2
      ? elevationAt(terrain, longitude, latitude)
      : createPlanetElevationSampler(terrain)(longitude, latitude)
  const magnitude = radius + (elevation * relief) / 1000
  const [x, y, z] = sphericalNormal(longitude, latitude)
  return [magnitude * x, magnitude * y, magnitude * z]
}

/**
 * Build a 512x256 CPU picking and marker-placement mesh for Moon/Mars.
 * GPU rendering uses DEM-displaced cube-sphere patches; this mesh accelerates
 * ray/triangle picking and marker coordinate interpolation on the CPU.
 */
export function buildPlanetPickingMesh(body: TerrainBody, terrain: Terrain): PlanetPickingMesh {
  const { relief } = PLANET_TERRAIN_SETTINGS[body]
  const radius = bodyRadius(body)
  const { columns, rows, uv, indices } = createMesh()
  const readElevation = createPlanetElevationSampler(terrain)
  const vertexCount = uv.length / 2
  const positions = new Float32Array(vertexCount * 3)
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const longitude = (uv[vertex * 2] - 0.5) * 2 * Math.PI
    const latitude = (uv[vertex * 2 + 1] - 0.5) * Math.PI
    const magnitude = radius + (readElevation(longitude, latitude) * relief) / 1000
    const o = vertex * 3
    const pole = Math.abs(latitude) === Math.PI / 2
    const cosLatitude = pole ? 0 : Math.cos(latitude)
    positions[o] = magnitude * (pole ? 0 : cosLatitude * Math.sin(longitude))
    positions[o + 1] = magnitude * (pole ? Math.sign(latitude) : Math.sin(latitude))
    positions[o + 2] = magnitude * (pole ? 0 : cosLatitude * Math.cos(longitude))
  }

  const positionAt = (longitude: number, latitude: number): Vec3 => {
    const x = clamp((longitude / (2 * Math.PI) + 0.5) * columns, 0, columns)
    const y = clamp((latitude / Math.PI + 0.5) * rows, 0, rows)
    const column = Math.min(columns - 1, Math.floor(x))
    const row = Math.min(rows - 1, Math.floor(y))
    const dx = x - column,
      dy = y - row
    const bottomLeft = row * (columns + 1) + column
    const topLeft = bottomLeft + columns + 1
    // These weights use the same bottom-right to top-left diagonal as createMesh.
    const interpolate = (axis: number) => {
      const bottomRight = positions[(bottomLeft + 1) * 3 + axis]
      const top = positions[topLeft * 3 + axis]
      return dx + dy <= 1
        ? positions[bottomLeft * 3 + axis] * (1 - dx - dy) + bottomRight * dx + top * dy
        : positions[(topLeft + 1) * 3 + axis] * (dx + dy - 1) + bottomRight * (1 - dy) + top * (1 - dx)
    }
    return [interpolate(0), interpolate(1), interpolate(2)]
  }
  const blocks = buildPickingBlocks(positions, columns, rows)

  return {
    radius,
    columns,
    rows,
    positions,
    indices,
    blocks,
    positionAt,
  }
}

export type PlanetTerrain = PlanetPickingMesh & {
  elevationAt: (longitude: number, latitude: number) => number
}

/** Build the picking mesh together with an elevation reader for CPU tests. */
export function buildPlanetTerrain(body: TerrainBody, terrain: Terrain): PlanetTerrain {
  return {
    ...buildPlanetPickingMesh(body, terrain),
    elevationAt: createPlanetElevationSampler(terrain),
  }
}
