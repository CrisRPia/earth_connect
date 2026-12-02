import { strict as assert } from 'node:assert'
import test from 'node:test'
import { parseRelease } from '../src/workspace/workspaceRelease.ts'

function sha(seed: string): string {
  return seed.repeat(64).slice(0, 64)
}

function makeAsset(path: string, seed: string, bytes: number, contentType = 'application/octet-stream') {
  const hash = sha(seed)
  const dot = path.lastIndexOf('.')
  const prefix = path.startsWith('compute-data/world/') ? '' : 'assets/'
  return {
    key: `${prefix}${path.slice(0, dot)}-${hash}${path.slice(dot)}`,
    sha256: hash,
    bytes,
    contentType,
  }
}

function makeManifest(extra: Record<string, ReturnType<typeof makeAsset>> = {}) {
  const scoreAsset = makeAsset('compute-data/world/manifest.json', '5', 512, 'application/json')
  const assets: Record<string, ReturnType<typeof makeAsset>> = {
    'textures/earth-terrain.bin': makeAsset('textures/earth-terrain.bin', '1', 1000),
    'textures/moon-terrain.bin': makeAsset('textures/moon-terrain.bin', '2', 2000),
    'textures/mars-terrain.bin': makeAsset('textures/mars-terrain.bin', '3', 3000),
    'textures/nasa-deep-star-map.avif': makeAsset('textures/nasa-deep-star-map.avif', '4', 4000, 'image/avif'),
    'compute-data/world/manifest.json': scoreAsset,
    'compute-data/world/chunk-000.zst': makeAsset('compute-data/world/chunk-000.zst', '6', 6000),
    'compute-data/planetary/moon-1km.ecp1': makeAsset('compute-data/planetary/moon-1km.ecp1', '7', 7000),
    ...extra,
  }
  const entries = Object.values(assets)
  return {
    format: 'earth-connect-assets-v1',
    assets,
    scoreManifest: { key: scoreAsset.key, sha256: scoreAsset.sha256, bytes: scoreAsset.bytes },
    runtimeFileCount: entries.length,
    runtimeBytes: entries.reduce((sum, item) => sum + item.bytes, 0),
  }
}

test('parseRelease preserves ETag and all supported assets', () => {
  const manifest = makeManifest()
  const release = parseRelease(manifest, '"etag-v1"')
  assert.equal(release.etag, '"etag-v1"')
  assert.equal(Object.keys(release.files).length, 7)
  assert.equal(release.bytes, 23512)
  assert.ok(release.files['compute-data/planetary/moon-1km.ecp1'])
})

test('parseRelease skips unknown future and retired assets without failing startup', () => {
  const manifest = makeManifest({
    'compute-data/planetary/venus-1km.ecp1': makeAsset('compute-data/planetary/venus-1km.ecp1', '8', 8000),
    'textures/earth-tiles-0.bin': makeAsset('textures/earth-tiles-0.bin', '9', 9000),
  })
  const release = parseRelease(manifest, '"etag-v2"')
  assert.equal(release.etag, null)
  assert.equal(Object.keys(release.files).length, 7)
  assert.equal(release.bytes, 23512)
  assert.equal(release.files['compute-data/planetary/venus-1km.ecp1'], undefined)
  assert.equal(release.files['textures/earth-tiles-0.bin'], undefined)
})

test('parseRelease still rejects invalid totals, missing required files, and malformed unknown entries', () => {
  const badTotals = makeManifest({
    'compute-data/planetary/venus-1km.ecp1': makeAsset('compute-data/planetary/venus-1km.ecp1', '8', 8000),
  })
  badTotals.runtimeBytes -= 1
  assert.throws(() => parseRelease(badTotals, null), /inconsistent file totals/)

  const badUnknown = makeManifest({
    'compute-data/planetary/venus-1km.ecp1': {
      ...makeAsset('compute-data/planetary/venus-1km.ecp1', '8', 8000),
      key: '',
    },
  })
  assert.throws(() => parseRelease(badUnknown, null), /Invalid Earth data URL/)

  const missingRequired = makeManifest()
  delete missingRequired.assets['textures/earth-terrain.bin']
  assert.throws(() => parseRelease(missingRequired, null), /missing required files/)
})
