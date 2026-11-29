import { intersectPickingGrid } from '../shader-test/gridPicking.ts'
import type { PlanetPickingMesh } from './planetTerrainMesh.ts'
import type { Vec3 } from './solarSystem.ts'

// Allow for the change in the bounds when relief tapers toward the reference sphere.
export function pickTerrain(mesh: PlanetPickingMesh, eye: Vec3, direction: Vec3, reliefFade = 1) {
  const tolerances = { pad: (reliefFade < 1 ? 80 : 0) + 1e-6, dirEps: 1e-12, detEps: 1e-8, edgeEps: 1e-8 }
  return intersectPickingGrid(mesh, { eye, direction }, tolerances, mesh.radius, reliefFade)
}
