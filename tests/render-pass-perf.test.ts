import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  cameraMatrix,
  createMesh,
  EARTH_AXIS,
  surfacePoint,
  SurfacePicker,
  type Camera,
} from '../src/shader-test/geometry.ts'
import { EarthQuadtree } from '../src/shader-test/quadtreeEarth.ts'
import {
  binEarthPatches,
  EARTH_INSTANCE_FLOATS,
  earthSettleSplit,
  MAX_PATCH_INSTANCES,
  PATCH_SEGMENTS,
} from '../src/shader-test/quadtreePatchMesh.ts'
import { SurfaceDraws } from '../src/shader-test/surfaceDraws.ts'
import type { PostMarkers } from '../src/shader-test/postprocess.ts'
import type { RenderFrame } from '../src/shader-test/surfaceFrameLoop.ts'
import type { SurfacePipelines } from '../src/shader-test/surfacePipelines.ts'
import { SurfacePicking } from '../src/shader-test/surfacePicking.ts'
import type { SurfaceState } from '../src/shader-test/surfaceState.ts'
import { SURFACE_UNIFORMS_LAYOUT } from '../src/shader-test/wgslLayouts.generated.ts'

const camera: Camera = { yaw: 0, pitch: 0, distance: 6, aspect: 1 }

test('the picker builds the requested surface once and invalidates only on a surface revision', () => {
  const mesh = createMesh(16, 8)
  const vertices = mesh.uv.length / 2
  let samples = 0
  let elevation = 8000
  const surface = {
    heightAt: () => {
      samples++
      return elevation
    },
    exaggeration: 15,
    revision: {},
  }
  const morph = 0.5
  const picker = new SurfacePicker(mesh, morph, surface)
  assert.equal(samples, vertices)
  const before = picker.pick(0, 0, camera)
  assert.ok(before && Math.abs(before.position[2] - surfacePoint(0, 0, morph, elevation, 15)[2]) < 1e-10)

  picker.setSurface(morph, { ...surface })
  assert.equal(samples, vertices)
  elevation = 2000
  const nextSurface = { ...surface, revision: {} }
  picker.setSurface(morph, nextSurface)
  assert.equal(samples, 2 * vertices)
  assert.ok((picker.pick(0, 0, camera)?.position[2] ?? Infinity) < before.position[2])
  picker.setSurface(morph, { ...nextSurface, exaggeration: 20 })
  assert.equal(samples, 2 * vertices)
  assert.ok(
    Math.abs((picker.pick(0, 0, camera)?.position[2] ?? 0) - surfacePoint(0, 0, morph, elevation, 20)[2]) < 1e-10,
  )
  picker.setSurface(1, { ...nextSurface, exaggeration: 20 })
  assert.equal(samples, 3 * vertices)
})

test('the first hover builds current geometry synchronously and pending idle warmup reuses it', async t => {
  const terrain = { pixels: new Uint8ClampedArray([128, 0]), width: 1, height: 1, stride: 2 }
  const mock = {
    terrain,
    options: { morph: 0.7 },
    solarFocus: 'earth',
    displayedMeshRelief: 14,
    poleHeights: [0, 0],
    canvas: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) },
    view: { camera: () => camera },
    frameLoop: { hasPendingDraw: () => false },
    input: { isDragging: () => false },
  }
  const picking = new SurfacePicking(mock as unknown as SurfaceState)
  const setSurface = t.mock.method(SurfacePicker.prototype, 'setSurface')
  const sample = t.mock.method(picking, 'terrainHeight', () => 4000)
  picking.scheduleWarmup()
  assert.ok(picking.pickAt(50, 50))
  assert.equal(setSurface.mock.callCount(), 0)
  const firstBuildSamples = sample.mock.callCount()
  assert.ok(firstBuildSamples > 0)
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(setSurface.mock.callCount(), 0)
  assert.equal(sample.mock.callCount(), firstBuildSamples)

  mock.terrain = { ...terrain }
  picking.scheduleWarmup()
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.equal(sample.mock.callCount(), 2 * firstBuildSamples)
  assert.ok(picking.pickAt(50, 50))
  assert.equal(sample.mock.callCount(), 2 * firstBuildSamples)
})

function marker(opacity = 0) {
  return { u: 0.5, v: 0.5, unitsPerPixel: 1, opacity }
}

test('geography is drawn only for visible reticles, before presentation can use it', () => {
  let valid = false
  let passes = 0
  let ended = 0
  const post = {
    annotationBankIsLowRes: () => false,
    hasAnnotations: () => valid,
    beginAnnotations: () => {
      passes++
      return { end: () => ended++ }
    },
    recordAnnotations: () => {
      assert.equal(ended, passes)
      valid = true
    },
  }
  const draws = new SurfaceDraws({ post } as unknown as SurfaceState)
  const frame = {
    redraw: true,
    renderEarth: false,
    resolution: { useLowRes: false },
    earth: {},
    view: {},
  } as RenderFrame
  const markers: PostMarkers = {
    hover: marker(),
    earthMorph: 0.5,
    selEarth: marker(),
    selMoon: marker(0.005),
    selMars: marker(),
  }
  const encode = () => draws.encodeAnnotations({} as GPUCommandEncoder, frame, {} as SurfacePipelines, markers)
  assert.equal(encode(), false)
  assert.equal(passes, 0)
  markers.hover.opacity = 1
  assert.equal(encode(), true)
  assert.equal(valid, true)
  assert.equal(encode(), false)
  assert.equal(passes, 1)

  valid = false
  markers.hover.opacity = 0
  markers.selMars.opacity = 0.5
  assert.equal(encode(), true)
  assert.equal(passes, 2)

  valid = false
  markers.selMars.opacity = 0
  assert.equal(encode(), false)
  assert.equal(passes, 2)
})

test('flat patches enter only the bins they overlap, including the even-aligned seam', () => {
  const patches = new Float32Array([0.15, 0.6, 0.05, 0.05, 0, 0.002, 0.48, 0.48, 0.04, 0.04, 0, 0.002])
  const { ranges } = binEarthPatches(new Float32Array(patches.length * 5), patches, 2, {
    matrix: [0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    width: 802,
    height: 602,
    morph: 0,
    activeRelief: 14,
  })
  assert.deepEqual(
    ranges.map(range => range.instanceCount),
    [2, 1, 1, 1],
  )
})

function coveredByBins(out: Float32Array, ranges: ReturnType<typeof binEarthPatches>['ranges']) {
  return ranges.map(({ firstInstance, instanceCount }) => {
    const origins = new Set<string>()
    for (let i = firstInstance; i < firstInstance + instanceCount; i++) {
      const offset = i * EARTH_INSTANCE_FLOATS
      origins.add(`${out[offset]}:${out[offset + 1]}`)
    }
    return origins
  })
}

function verifyPatchVertices(
  patch: Float32Array,
  bins: Set<string>[],
  matrix: Float32Array,
  { width, height, morph, activeRelief }: { width: number; height: number; morph: number; activeRelief: number },
) {
  const [u0, v0, du, dv, , skirt] = patch
  const key = `${u0}:${v0}`
  for (let j = 0; j <= PATCH_SEGMENTS; j++) {
    for (let i = 0; i <= PATCH_SEGMENTS; i++) {
      const lon = (u0 + (du * i) / PATCH_SEGMENTS - 0.5) * 2 * Math.PI
      const lat = (v0 + (dv * j) / PATCH_SEGMENTS - 0.5) * Math.PI
      const [x, y, z] = surfacePoint(lon, lat, morph)
      const nx = Math.cos(lat) * Math.sin(lon) * morph
      const ny = Math.sin(lat) * morph
      const nz = Math.cos(lat) * Math.cos(lon) * morph + 1 - morph
      // Include the full signed DEM bound and extrude below the mesh for skirts.
      for (const h of [-skirt, (32767 * activeRelief) / EARTH_AXIS, (32767 * activeRelief) / EARTH_AXIS - skirt]) {
        const [a, b, c] = [x + nx * h, y + ny * h, z + nz * h]
        const w = matrix[3] * a + matrix[7] * b + matrix[11] * c + matrix[15]
        if (w <= 0) continue
        const clipX = matrix[0] * a + matrix[4] * b + matrix[8] * c + matrix[12]
        const clipY = matrix[1] * a + matrix[5] * b + matrix[9] * c + matrix[13]
        const px = ((clipX / w + 1) * width) / 2
        const py = ((1 - clipY / w) * height) / 2
        const q = Number(px >= earthSettleSplit(width)) + 2 * Number(py >= earthSettleSplit(height))
        if (!bins[q].has(key)) assert.fail(`missing quadrant ${q} for patch ${key} at height ${h}`)
      }
    }
  }
}

test('settle bins cover displaced vertices and skirts through flat, morph and globe projection', () => {
  const width = 1202
  const height = 802
  const inputs = new Float32Array(MAX_PATCH_INSTANCES * EARTH_INSTANCE_FLOATS)
  const packed = new Float32Array(inputs.length * 5)
  const tree = EarthQuadtree.createFlat()
  for (const morph of [0, 0.48, 1]) {
    const viewCamera = { yaw: 0.4, pitch: 0.23, distance: 2.1, aspect: width / height }
    const matrix = cameraMatrix(viewCamera)
    const view = { matrix, eye: [0, 0, 2.1] as const, width, height, morph, activeRelief: 20 }
    const count = tree.selectPatches(inputs, view)
    const { ranges, instanceCount } = binEarthPatches(packed, inputs, count, view)
    assert.ok(instanceCount < count * 4, 'a settle sequence should submit fewer than four full lists')
    const bins = coveredByBins(packed, ranges)
    for (let offset = 0; offset < count * EARTH_INSTANCE_FLOATS; offset += EARTH_INSTANCE_FLOATS) {
      verifyPatchVertices(inputs.subarray(offset, offset + EARTH_INSTANCE_FLOATS), bins, matrix, view)
    }
  }
})

test('four settle tiles share one patch selection and one instance upload', t => {
  const priorUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage')
  Object.defineProperty(globalThis, 'GPUBufferUsage', { value: { VERTEX: 32, COPY_DST: 8 }, configurable: true })
  t.after(() => {
    if (priorUsage) Object.defineProperty(globalThis, 'GPUBufferUsage', priorUsage)
    else Reflect.deleteProperty(globalThis, 'GPUBufferUsage')
  })
  const tree = EarthQuadtree.createFlat()
  const select = t.mock.method(tree, 'selectPatches')
  const settleBuffer = {}
  const uploaded: object[] = []
  const device = {
    createBuffer: () => settleBuffer,
    queue: { writeBuffer: (buffer: object) => uploaded.push(buffer) },
  }
  const state = {
    earthQuadtree: tree,
    terrainGpuReady: false,
    uniformBuffer: {},
    uniformValues: new Float32Array(SURFACE_UNIFORMS_LAYOUT.floatSize),
    patchInstances: new Float32Array(MAX_PATCH_INSTANCES * EARTH_INSTANCE_FLOATS),
  }
  const draws = new SurfaceDraws(state as unknown as SurfaceState)
  const frame = {
    redraw: true,
    renderEarth: true,
    detail: [1, 1],
    view: { camera },
    earth: { earthEye: [0, 0, 6], earthMorph: 1, activeMeshRelief: 14 },
    resolution: { renderWidth: 1600, renderHeight: 1600, renderRatio: 2, tile: { index: 0, count: 4 } },
  } as RenderFrame
  for (let i = 0; i < 4; i++) {
    if (frame.resolution.tile) frame.resolution.tile.index = i
    draws.prepareEarthDraw(device as unknown as GPUDevice, frame)
  }
  assert.equal(select.mock.callCount(), 1)
  assert.equal(uploaded.filter(buffer => buffer === settleBuffer).length, 1)
  state.terrainGpuReady = true
  draws.prepareEarthDraw(device as unknown as GPUDevice, frame)
  assert.equal(select.mock.callCount(), 2)
  assert.equal(uploaded.filter(buffer => buffer === settleBuffer).length, 2)
})
