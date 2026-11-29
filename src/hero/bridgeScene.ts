import { EARTH_AXIS, FOV, sphericalNormal, wgs84UnitPoint } from '../shader-test/geometry.ts'
import {
  add,
  cross,
  dot,
  geographicToWorld,
  normalized,
  scale,
  type SolarBodies,
  type SolarFrame,
} from '../workspace/solarCamera.ts'
import { bodyRadius, type BodyId, type BodyRotation, type BodyState, type Vec3 } from '../workspace/solarSystem.ts'
import type { BridgeEndpoints } from './bridgeOverlay.ts'
import { HERO_BRIDGE_SCORE_SHADER, HERO_MARS_SITE, HERO_MOON_SCORE_SHADER, HERO_MOON_SITE } from './editorialData.ts'

export { HERO_BRIDGE_SCORE_SHADER, HERO_MOON_SCORE_SHADER }

export const BRIDGE_SITES = { mars: HERO_MARS_SITE, moon: HERO_MOON_SITE }
export type BridgeSource = keyof typeof BRIDGE_SITES
export type Coordinates = { latitude: number; longitude: number }

const DEG = Math.PI / 180
const EARTH_EQUATORIAL_KM = EARTH_AXIS / 1000

function geoDirection(latDeg: number, lonDeg: number): Vec3 {
  return sphericalNormal(lonDeg * DEG, latDeg * DEG)
}

function earthSurfaceUnit(latDeg: number, lonDeg: number): Vec3 {
  return wgs84UnitPoint(lonDeg * DEG, latDeg * DEG)
}

/**
 * Orient a planet so geographic `(latDeg, lonDeg)` points along `targetWorldDir`
 * with geographic north aligned toward `upHint`.
 */
function orientBodyPoint(latDeg: number, lonDeg: number, targetWorldDir: Vec3, upHint: Vec3): BodyRotation {
  const gFwd = geoDirection(latDeg, lonDeg)
  const gRight = normalized(cross([0, 1, 0], gFwd))
  const gUp = cross(gFwd, gRight)

  const wFwd = normalized(targetWorldDir)
  const wRight = normalized(cross(upHint, wFwd))
  const wUp = cross(wFwd, wRight)

  const mapGeo = (e: Vec3): Vec3 =>
    add(add(scale(wRight, dot(e, gRight)), scale(wUp, dot(e, gUp))), scale(wFwd, dot(e, gFwd)))

  return [mapGeo([0, 0, 1]), mapGeo([1, 0, 0]), mapGeo([0, 1, 0])]
}

/**
 * Base camera basis oriented toward the Scorpius/Sagittarius Milky Way plane
 * so the 8K NASA Deep Star Map sweeps diagonally behind the bridge.
 */
function baseCameraBasis(): { right: Vec3; up: Vec3; back: Vec3 } {
  // Aim near ecliptic longitude ~278°, latitude ~-8° (rich Milky Way dust lane).
  const forward = normalized([0.14, -0.98, -0.14])
  const back = scale(forward, -1)
  const rawUp: Vec3 = [0.24, 0.16, 0.96]
  const right = normalized(cross(rawUp, back))
  const up = cross(back, right)
  return { right, up, back }
}

const BASE_BASIS = baseCameraBasis()

function camToWorld(cx: number, cy: number, cz: number): Vec3 {
  return add(add(scale(BASE_BASIS.right, cx), scale(BASE_BASIS.up, cy)), scale(BASE_BASIS.back, cz))
}

function camDirToWorld(cx: number, cy: number, cz: number): Vec3 {
  return normalized(camToWorld(cx, cy, cz))
}

function assembleBodies(mars: BodyState, moon: BodyState, earth: BodyState, sunCenter: Vec3): SolarBodies {
  const parked = camToWorld(0, 0, 500_000_000)
  const identity: BodyRotation = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]
  const body = (id: BodyId, center = parked): BodyState => ({ center, radius: bodyRadius(id), rotation: identity })
  return {
    sun: body('sun', sunCenter),
    mercury: body('mercury'),
    venus: body('venus'),
    earth,
    moon,
    mars,
    jupiter: body('jupiter'),
    saturn: body('saturn'),
    uranus: body('uranus'),
    neptune: body('neptune'),
  }
}

/** Art-directed entry (Mars foreground) and exit (Moon foreground) vistas. */
export function buildBridgeBodies(aspect: number, source: BridgeSource, earthTarget: Coordinates): SolarBodies {
  const fit = (wide: number, compact: number) => (aspect < 0.95 ? compact : wide)
  const exit = source === 'moon'
  const side = exit ? -1 : 1
  const tanY = Math.tan(FOV / 2)
  const tanX = tanY * Math.max(0.55, Math.min(2.2, aspect))
  const place = (id: BridgeSource | 'earth', depth: number, x: number, y: number, dir: Vec3, up: Vec3): BodyState => {
    const site = id === 'earth' ? earthTarget : BRIDGE_SITES[id]
    return {
      center: camToWorld(x * depth * tanX, y * depth * tanY, -depth),
      radius: bodyRadius(id),
      rotation: orientBodyPoint(site.latitude, site.longitude, camDirToWorld(...dir), camDirToWorld(...up)),
    }
  }

  // The large foreground source and distant crescent trade sides without using identical framing.
  const mars = exit
    ? place('mars', fit(108_000, 138_000), fit(-0.78, -0.68), fit(0.48, 0.44), [0.18, -0.1, 0.98], [-0.12, 0.99, 0])
    : place(
        'mars',
        fit(9_900, 12_600),
        fit(-0.35, -0.34),
        fit(-0.85, -0.84),
        [fit(0.46, 0.32), fit(0.61, 0.56), fit(0.64, 0.76)],
        [-0.18, 0.97, 0.12],
      )
  const moon = exit
    ? place(
        'moon',
        fit(5_080, 6_450),
        fit(0.36, 0.34),
        fit(-0.85, -0.84),
        [fit(-0.46, -0.32), fit(0.6, 0.56), fit(0.65, 0.76)],
        [0.18, 0.97, 0.12],
      )
    : place('moon', fit(56_000, 72_000), fit(0.79, 0.68), fit(0.62, 0.54), [-0.15, -0.1, 0.98], [0.12, 0.99, 0])
  const earth = place(
    'earth',
    fit(45_500, 58_000),
    fit(0.44, 0.28) * side,
    exit ? fit(0.15, 0.1) : fit(0.22, 0.16),
    [-0.22 * side, -0.06, 0.973],
    [-0.14 * side, 0.988, 0.04],
  )
  return assembleBodies(mars, moon, earth, scale(camDirToWorld(0.79 * side, 0.16, -0.59), 150_000_000))
}

/** Shared camera drift and parallax with mirrored vertical motion along the scroll runway. */
export function buildBridgeFrame(
  aspect: number,
  timeSeconds: number,
  pointer: { x: number; y: number },
  reducedMotion: boolean,
  source: BridgeSource,
  progress: number,
): SolarFrame {
  const driftX = reducedMotion ? 0 : Math.sin(timeSeconds * 0.16) * 110
  const driftY = reducedMotion ? 0 : Math.cos(timeSeconds * 0.12) * 55
  const px = reducedMotion ? 0 : pointer.x * 180
  const py = reducedMotion ? 0 : pointer.y * 110
  const exit = source === 'moon'
  const travel = exit ? Math.max(0, Math.min(1, 1 - progress)) : progress
  const ease = travel * travel * (3 - 2 * travel) * (exit ? 1 : -1)
  const eye = camToWorld(driftX + px, driftY + py + ease * 720, 0)

  const yaw = reducedMotion ? 0 : (driftX + px) * -0.000018
  const pitch = (reducedMotion ? 0 : (driftY + py) * 0.000018) + ease * 0.24
  const back = normalized(add(add(BASE_BASIS.back, scale(BASE_BASIS.right, yaw)), scale(BASE_BASIS.up, -pitch)))
  const right = normalized(cross(BASE_BASIS.up, back))
  const up = cross(back, right)
  return { eye, right, up, back, near: 120, aspect }
}

/**
 * Project a rest-frame screen UV `(u, v)` anchored on the infinite celestial sphere
 * (`BASE_BASIS`) through the live camera `frame`, matching `solar-sky.wgsl` exactly.
 */
export function projectSkyUv(u: number, v: number, frame: SolarFrame): { u: number; v: number } | null {
  const tanY = Math.tan(FOV / 2)
  const tanX = tanY * frame.aspect
  const dir = camDirToWorld((u * 2 - 1) * tanX, (1 - v * 2) * tanY, -1)
  const cx = dot(dir, frame.right)
  const cy = dot(dir, frame.up)
  const cz = -dot(dir, frame.back)
  if (cz <= 0.02) return null
  return {
    u: (cx / (cz * tanX) + 1) * 0.5,
    v: (1 - cy / (cz * tanY)) * 0.5,
  }
}

/**
 * Project a rest-frame box (CSS px relative to the hero viewport) anchored on the
 * celestial sphere through the live camera `frame`, returning both the pixel-locked
 * live box and its CSS translation delta from rest.
 */
export function projectSkyBox(
  rest: { left: number; top: number; width: number; height: number },
  viewportW: number,
  viewportH: number,
  frame: SolarFrame,
): { left: number; top: number; width: number; height: number; dx: number; dy: number } | null {
  if (viewportW <= 1 || viewportH <= 1 || rest.width <= 1 || rest.height <= 1) return null
  const u0 = (rest.left + rest.width * 0.5) / viewportW
  const v0 = (rest.top + rest.height * 0.5) / viewportH
  const projected = projectSkyUv(u0, v0, frame)
  if (!projected) return null
  const dx = (projected.u - u0) * viewportW
  const dy = (projected.v - v0) * viewportH
  return {
    left: rest.left + dx,
    top: rest.top + dy,
    width: rest.width,
    height: rest.height,
    dx,
    dy,
  }
}

/** Compute the filament endpoints from the source terrain to the WGS84 analogue. */
export function bridgeEndpoints(
  bodies: SolarBodies,
  source: BridgeSource,
  earthTarget: Coordinates,
  displacedLocal?: Vec3 | null,
): BridgeEndpoints {
  const body = bodies[source]
  const site = BRIDGE_SITES[source]
  const unit = geoDirection(site.latitude, site.longitude)
  const local = displacedLocal ?? scale(unit, body.radius)
  const marsPoint = add(body.center, geographicToWorld(body, local))
  const marsNormal = normalized(geographicToWorld(body, unit))

  const earthLocal = scale(earthSurfaceUnit(earthTarget.latitude, earthTarget.longitude), EARTH_EQUATORIAL_KM)
  const earthUnit = geoDirection(earthTarget.latitude, earthTarget.longitude)
  const earthPoint = add(bodies.earth.center, geographicToWorld(bodies.earth, earthLocal))
  const earthNormal = normalized(geographicToWorld(bodies.earth, earthUnit))
  return { marsPoint, marsNormal, earthPoint, earthNormal }
}
