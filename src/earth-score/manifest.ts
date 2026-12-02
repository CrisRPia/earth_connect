import * as v from 'valibot'

export const BLOCK_SIZE = 128
export const WORKGROUP_SIZE = 256
export const TILE_SIZE = 278
export const COVERAGE_FIELDS = ['landcover_valid_fraction', 'terrain_valid_fraction'] as const
export const FEATURE_COUNT = 9
export const GROUP_COUNT = 5
const maxChunkBytes = 128 * 1024 ** 2

export type FieldEncoding = Readonly<{ origin: number; denominator: number }>
export type ScoreFeature = Readonly<{
  field: string
  target: number
  tolerance: number
  weight: number
  group: number
}>

export type ChunkAsset = Readonly<{
  file: string
  rows: number
  packedBytes: number
  compressedBytes: number
}>

export type ScoreManifest = Readonly<{
  format: 'earth-score-v1'
  rows: number
  tileSize: typeof TILE_SIZE
  sites: readonly string[]
  columns: readonly string[]
  encodings: readonly FieldEncoding[]
  features: readonly ScoreFeature[]
  chunks: readonly ChunkAsset[]
}>

const tileRows = TILE_SIZE ** 2
const boundedInteger = (min: number, max: number) =>
  v.pipe(v.number(), v.safeInteger(), v.minValue(min), v.maxValue(max))
const positiveFinite = v.pipe(v.number(), v.finite(), v.gtValue(0))
const dimensionsSchema = v.object({
  format: v.literal('earth-score-v1'),
  rows: v.number(),
  tileSize: v.literal(TILE_SIZE),
  sites: v.pipe(v.custom<unknown[]>(Array.isArray), v.minLength(1), v.maxLength(648)),
})
const siteKeysSchema = v.object({
  sites: v.array(v.pipe(v.string(), v.regex(/^h(?:[0-2]\d|3[0-5])v(?:0\d|1[0-7])$/))),
})
const fieldsSchema = v.object({
  columns: v.pipe(v.array(v.pipe(v.string(), v.regex(/^[a-z][a-z0-9_]*$/))), v.maxLength(25)),
  encodings: v.array(
    v.object({
      origin: boundedInteger(-1_000_000, 1_000_000),
      denominator: v.pipe(v.number(), v.finite(), v.gtValue(0), v.maxValue(1_000_000)),
    }),
  ),
})
const baselineSchema = v.object({
  features: v.pipe(
    v.array(
      v.object({
        field: v.string(),
        target: v.pipe(v.number(), v.finite()),
        tolerance: positiveFinite,
        weight: positiveFinite,
        group: boundedInteger(0, GROUP_COUNT - 1),
      }),
    ),
    v.length(FEATURE_COUNT),
  ),
})
const chunksSchema = v.object({
  chunks: v.pipe(
    v.array(
      v.object({
        file: v.pipe(v.string(), v.regex(/^[a-zA-Z0-9_-]+\.zst$/)),
        rows: v.pipe(v.number(), v.safeInteger(), v.minValue(tileRows), v.multipleOf(tileRows)),
        packedBytes: v.pipe(boundedInteger(16, maxChunkBytes), v.multipleOf(4)),
        compressedBytes: boundedInteger(1, maxChunkBytes),
      }),
    ),
    v.minLength(1),
  ),
})

function allUnique(values: readonly (string | number)[]) {
  return new Set(values).size === values.length
}

function validChunkLayout({
  chunks,
  sites,
  rows,
  columns,
}: Pick<ScoreManifest, 'chunks' | 'sites' | 'rows' | 'columns'>) {
  return (
    chunks.length <= sites.length &&
    chunks.every(
      chunk => chunk.rows <= rows && chunk.packedBytes >= 16 + 8 * columns.length * Math.ceil(chunk.rows / BLOCK_SIZE),
    ) &&
    allUnique(chunks.map(({ file }) => file)) &&
    chunks.reduce((total, chunk) => total + chunk.rows, 0) === rows
  )
}

function hasValidChunkCount(data: unknown, maxChunks: number) {
  const chunks = (data as { chunks?: unknown }).chunks
  return Array.isArray(chunks) && chunks.length > 0 && chunks.length <= maxChunks
}

export function parseManifest(data: unknown): ScoreManifest {
  if (!v.is(dimensionsSchema, data) || data.rows !== data.sites.length * tileRows) {
    throw new Error('Invalid Earth Score manifest or tile dimensions')
  }
  if (!v.is(siteKeysSchema, data) || !allUnique(data.sites)) {
    throw new Error('Invalid or duplicate Earth Score site keys')
  }
  if (!v.is(fieldsSchema, data) || data.columns.length !== data.encodings.length || !allUnique(data.columns)) {
    throw new Error('Invalid Earth Score field encodings')
  }
  const { columns } = data
  if (
    !v.is(baselineSchema, data) ||
    !data.features.every(({ field }) => columns.includes(field)) ||
    !allUnique(data.features.map(({ field }) => field)) ||
    new Set(data.features.map(({ group }) => group)).size !== GROUP_COUNT ||
    !COVERAGE_FIELDS.every(field => columns.includes(field))
  ) {
    throw new Error('Invalid Earth Score baseline features')
  }
  if (!hasValidChunkCount(data, data.sites.length) || !v.is(chunksSchema, data) || !validChunkLayout(data)) {
    throw new Error('Invalid Earth Score chunk layout')
  }

  // Freeze the validated input itself so callers keep the original arrays and records.
  const manifest: ScoreManifest = data
  manifest.encodings.forEach(Object.freeze)
  manifest.features.forEach(Object.freeze)
  manifest.chunks.forEach(Object.freeze)
  for (const list of [manifest.sites, manifest.columns, manifest.encodings, manifest.features, manifest.chunks]) {
    Object.freeze(list)
  }
  return Object.freeze(manifest)
}
