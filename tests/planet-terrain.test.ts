import { strict as assert } from 'node:assert'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { gunzipSync, zstdDecompressSync } from 'node:zlib'
import { createMesh } from '../src/shader-test/geometry.ts'
import {
  decodeTerrain,
  decodeTerrainEct2Payload,
  decodeTerrainEct3Payload,
  ECT3_MAGIC,
  parseEct3Header,
} from '../src/shader-test/terrain.ts'
import { buildPlanetTerrain, type TerrainBody } from '../src/workspace/planetTerrainMesh.ts'
import { bodyRadius } from '../src/workspace/solarSystem.ts'

const radians = Math.PI / 180

function decodeAvifGray10Sync(avif: Uint8Array, width: number, height: number): Uint16Array {
  const dir = mkdtempSync(join(tmpdir(), 'ect3-test-'))
  try {
    const file = join(dir, 'elev.avif')
    writeFileSync(file, avif)
    const raw10 = execFileSync(
      'ffmpeg',
      ['-v', 'error', '-i', file, '-f', 'rawvideo', '-pix_fmt', 'gray10le', 'pipe:1'],
      { maxBuffer: width * height * 2 + 4096 },
    )
    return new Uint16Array(raw10.buffer.slice(raw10.byteOffset, raw10.byteOffset + width * height * 2))
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}

function sceneTerrain(body: TerrainBody) {
  const url = new URL(`../public/textures/${body}-terrain.bin`, import.meta.url)
  const file = readFileSync(url)
  if (file.byteLength >= 32 && file.readUInt32BE(0) === ECT3_MAGIC) {
    const ab = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength)
    const header = parseEct3Header(ab)
    const samples = decodeAvifGray10Sync(file.subarray(32, 32 + header.avifBytes), header.width, header.height)
    const coastDeltaPayload =
      header.flags & 4
        ? new Uint8Array(
            zstdDecompressSync(file.subarray(32 + header.avifBytes, 32 + header.avifBytes + header.coastZstdBytes)),
          )
        : null
    return buildPlanetTerrain(
      body,
      decodeTerrainEct3Payload({
        width: header.width,
        height: header.height,
        flags: header.flags,
        minElev: header.minElev,
        maxElev: header.maxElev,
        samples,
        maxVal: 1023,
        coastDeltaPayload,
      }),
    )
  }
  if (file.byteLength >= 16 && file.readUInt32BE(0) === 0x45435432) {
    const width = file.readUInt32LE(4),
      height = file.readUInt32LE(8),
      flags = file.readUInt32LE(12)
    const payload = new Uint8Array(zstdDecompressSync(file.subarray(16)))
    return buildPlanetTerrain(body, decodeTerrainEct2Payload(width, height, flags, payload))
  }
  const raw = Uint8Array.from(gunzipSync(file)).buffer
  return buildPlanetTerrain(body, decodeTerrain(raw))
}

test('the MOLA overview registers Olympus Mons in the west', () => {
  const mars = sceneTerrain('mars')
  const olympus = mars.elevationAt(-133.8 * radians, 18.65 * radians)
  assert.ok(olympus > 18000 && olympus < 22000)
  assert.ok(olympus - mars.elevationAt(133.8 * radians, 18.65 * radians) > 15000)
})

test('the LOLA overview joins the antimeridian and closes the poles', () => {
  const moon = sceneTerrain('moon')
  assert.equal(moon.elevationAt(-Math.PI, 0.23), moon.elevationAt(Math.PI, 0.23))
  assert.equal(moon.elevationAt(0, Math.PI / 2), moon.elevationAt(2, Math.PI / 2))
  assert.deepEqual(moon.positionAt(0, Math.PI / 2), moon.positionAt(2, Math.PI / 2))
})

test('planet picking shares Earth grid topology and uses each body’s radius and relief', () => {
  const { indices } = createMesh()
  for (const [body, exaggeration] of [
    ['moon', 2.2],
    ['mars', 3.0],
  ] as const) {
    const mesh = sceneTerrain(body)
    assert.equal(mesh.indices, indices)
    assert.equal(mesh.radius, bodyRadius(body))
    const atPrimeMeridian = mesh.positionAt(0, 0)
    const expectedRadius = mesh.radius + (mesh.elevationAt(0, 0) * exaggeration) / 1000
    assert.equal(atPrimeMeridian[0], 0)
    assert.equal(atPrimeMeridian[1], 0)
    assert.ok(Math.abs(atPrimeMeridian[2] - expectedRadius) < 0.001)
  }
})
