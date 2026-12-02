import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)
const root = fileURLToPath(new URL('../', import.meta.url))
const bucket = 'earth-connect-assets'
const immutableCacheControl = 'public, max-age=31536000, immutable'
const manifestCacheControl = 'public, max-age=0, must-revalidate'

const renderAssets = [
  { path: 'textures/earth-terrain.bin', contentType: 'application/octet-stream' },
  { path: 'textures/moon-terrain.bin', contentType: 'application/octet-stream' },
  { path: 'textures/mars-terrain.bin', contentType: 'application/octet-stream' },
  { path: 'textures/nasa-deep-star-map.avif', contentType: 'image/avif' },
  { path: 'textures/moon-albedo.avif', contentType: 'image/avif' },
  { path: 'textures/mars-albedo.avif', contentType: 'image/avif' },
]

const planetaryAssets = [
  { path: 'compute-data/planetary/moon-1km.ecp1', contentType: 'application/octet-stream' },
  { path: 'compute-data/planetary/mars-1km.ecp1', contentType: 'application/octet-stream' },
]

const metadataAssets = [
  { path: 'compute-data/world/CREDITS.md', contentType: 'text/markdown; charset=utf-8' },
  { path: 'textures/CREDITS.txt', contentType: 'text/plain; charset=utf-8' },
]

function sha256Hex(bytes) {
  return createHash('sha256').update(bytes).digest('hex')
}

function md5Hex(bytes) {
  return createHash('md5').update(bytes).digest('hex')
}

function versionedKey(logicalPath, hash) {
  const dot = logicalPath.lastIndexOf('.')
  const prefix = logicalPath.startsWith('compute-data/world/') ? '' : 'assets/'
  return `${prefix}${logicalPath.slice(0, dot)}-${hash}${logicalPath.slice(dot)}`
}

async function buildRelease() {
  const localScoreManifest = JSON.parse(await readFile(join(root, 'compute-data/world/manifest.json'), 'utf8'))
  const assets = {}
  const uploads = []

  const cdnChunks = []
  for (const chunk of localScoreManifest.chunks) {
    const logicalPath = `compute-data/world/${chunk.file}`
    const localPath = join(root, logicalPath)
    const bytes = await readFile(localPath)
    if (bytes.byteLength !== chunk.compressedBytes) {
      throw new Error(`Chunk size mismatch for ${logicalPath}: ${bytes.byteLength} != ${chunk.compressedBytes}`)
    }
    const sha256 = sha256Hex(bytes)
    const key = versionedKey(logicalPath, sha256)
    assets[logicalPath] = {
      key,
      bytes: bytes.byteLength,
      sha256,
      etag: md5Hex(bytes),
      contentType: 'application/zstd',
      cacheControl: immutableCacheControl,
      role: 'runtime',
    }
    uploads.push({ key, localPath, contentType: 'application/zstd', cacheControl: immutableCacheControl })
    const dot = chunk.file.lastIndexOf('.')
    cdnChunks.push({ ...chunk, file: `${chunk.file.slice(0, dot)}-${sha256}${chunk.file.slice(dot)}` })
  }

  const cdnScoreManifest = { ...localScoreManifest, chunks: cdnChunks }
  const cdnScoreBytes = Buffer.from(JSON.stringify(cdnScoreManifest, null, 2) + '\n', 'utf8')
  const scoreSha256 = sha256Hex(cdnScoreBytes)
  const scoreKey = versionedKey('compute-data/world/manifest.json', scoreSha256)
  const scoreEntry = {
    key: scoreKey,
    bytes: cdnScoreBytes.byteLength,
    sha256: scoreSha256,
    etag: md5Hex(cdnScoreBytes),
    contentType: 'application/json',
    cacheControl: immutableCacheControl,
    role: 'score-manifest',
  }
  assets['compute-data/world/manifest.json'] = scoreEntry
  uploads.push({
    key: scoreKey,
    bytes: cdnScoreBytes,
    contentType: 'application/json',
    cacheControl: immutableCacheControl,
  })

  for (const spec of [...renderAssets, ...planetaryAssets]) {
    const localPath = spec.path.startsWith('compute-data/') ? join(root, spec.path) : join(root, 'public', spec.path)
    const bytes = await readFile(localPath)
    const sha256 = sha256Hex(bytes)
    const key = versionedKey(spec.path, sha256)
    assets[spec.path] = {
      key,
      bytes: bytes.byteLength,
      sha256,
      etag: md5Hex(bytes),
      contentType: spec.contentType,
      cacheControl: immutableCacheControl,
      role: 'runtime',
    }
    uploads.push({ key, localPath, contentType: spec.contentType, cacheControl: immutableCacheControl })
  }

  const metadata = {}
  for (const spec of metadataAssets) {
    const localPath = spec.path.startsWith('compute-data/') ? join(root, spec.path) : join(root, 'public', spec.path)
    const bytes = await readFile(localPath)
    const sha256 = sha256Hex(bytes)
    const key = versionedKey(spec.path, sha256)
    metadata[spec.path] = {
      key,
      bytes: bytes.byteLength,
      sha256,
      etag: md5Hex(bytes),
      contentType: spec.contentType,
      cacheControl: immutableCacheControl,
      role: 'metadata',
    }
    uploads.push({ key, localPath, contentType: spec.contentType, cacheControl: immutableCacheControl })
  }

  const sortedAssets = Object.fromEntries(Object.entries(assets).sort(([a], [b]) => a.localeCompare(b)))
  const runtimeFileCount = Object.keys(sortedAssets).length
  const runtimeBytes = Object.values(sortedAssets).reduce((sum, item) => sum + item.bytes, 0)
  const core = {
    format: 'earth-connect-assets-v1',
    runtimeFileCount,
    runtimeBytes,
    scoreManifest: scoreEntry,
    assets: sortedAssets,
    metadata,
  }
  const releaseHash = sha256Hex(Buffer.from(JSON.stringify(core), 'utf8'))
  const immutableManifestKey = `releases/${releaseHash}.json`
  const release = { ...core, release: releaseHash, immutableManifestKey }
  const releaseBytes = Buffer.from(JSON.stringify(release, null, 2) + '\n', 'utf8')
  return { release, releaseBytes, uploads }
}

async function putR2Object(key, filePath, contentType, cacheControl) {
  const args = [
    'wrangler@4.129.0',
    'r2',
    'object',
    'put',
    `${bucket}/${key}`,
    '--remote',
    '--file',
    filePath,
    '--content-type',
    contentType,
    '--cache-control',
    cacheControl,
  ]
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      await execFileAsync('npx', args, { cwd: join(root, 'cdn'), maxBuffer: 10 * 1024 * 1024 })
      return
    } catch (error) {
      if (attempt === 4) throw error
      console.warn(`Retry ${attempt}/3 for ${key}: ${error.message.split('\n')[0]}`)
      await new Promise(resolve => setTimeout(resolve, attempt * 2000))
    }
  }
}

async function main() {
  const args = process.argv.slice(2)
  const upload = args.includes('--upload')
  const manifestName = args.includes('--promote-v1') ? 'manifest.json' : 'manifest-v2.json'
  const { release, releaseBytes, uploads } = await buildRelease()

  await writeFile(join(root, 'cdn/pinned-release.json'), releaseBytes)
  console.log(
    `Wrote cdn/pinned-release.json: ${release.runtimeFileCount} files, ${(release.runtimeBytes / 1048576).toFixed(2)} MiB, release ${release.release.slice(0, 12)}`,
  )

  if (!upload) return

  const tmpDir = join(tmpdir(), `earth-release-${process.pid}`)
  await mkdir(tmpDir, { recursive: true })
  try {
    let done = 0
    for (const item of uploads) {
      let filePath = item.localPath
      if (!filePath) {
        filePath = join(tmpDir, `blob-${done}.bin`)
        await writeFile(filePath, item.bytes)
      }
      await putR2Object(item.key, filePath, item.contentType, item.cacheControl)
      done++
      if (done % 10 === 0 || done === uploads.length) {
        console.log(`Uploaded ${done}/${uploads.length} versioned objects`)
      }
    }
    const releaseFile = join(tmpDir, 'release.json')
    await writeFile(releaseFile, releaseBytes)
    await putR2Object(release.immutableManifestKey, releaseFile, 'application/json', immutableCacheControl)
    console.log(`Uploaded ${release.immutableManifestKey}`)
    await putR2Object(manifestName, releaseFile, 'application/json', manifestCacheControl)
    console.log(`Updated ${manifestName} -> release ${release.release}`)
  } finally {
    await rm(tmpDir, { recursive: true, force: true })
  }
}

await main()
