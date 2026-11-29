import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  computeUniformLayouts,
  generatedFile,
  generateLayoutSource,
  readShaderSources,
} from '../scripts/generate-wgsl-layouts.mjs'

function uniform(declarations: string, type = 'U', path = 'src/uniform.wgsl') {
  return { path, source: `${declarations}\n@group(0) @binding(0) var<uniform> data: ${type};` }
}

function layoutOf(declarations: string, type = 'U') {
  const layout = computeUniformLayouts([uniform(declarations, type)]).find(layout => layout.name === type)
  assert.ok(layout, `Missing layout for ${type}`)
  return {
    alignment: layout.alignment,
    byteSize: layout.byteSize,
    byteOffsets: Object.fromEntries(layout.members.map(({ name, offset }) => [name, offset])),
  }
}

test('checked-in layouts match a fresh scan of all WGSL uniform structs verbatim', () => {
  const sources = readShaderSources()
  assert.notEqual(sources.length, 0)
  assert.equal(
    readFileSync(generatedFile, 'utf8'),
    generateLayoutSource(sources),
    'Regenerate with node scripts/generate-wgsl-layouts.mjs',
  )
})

test('32-bit scalars, vector spellings and column-major matrices use their WGSL sizes and alignments', () => {
  const types = [
    { types: ['f32', 'i32', 'u32'], alignment: 4, size: 4 },
    { types: ['vec2f', 'vec2u', 'vec2i', 'vec2<f32>', 'vec2<u32>', 'vec2<i32>'], alignment: 8, size: 8 },
    { types: ['vec3f', 'vec3u', 'vec3i', 'vec3<f32>', 'vec3<u32>', 'vec3<i32>'], alignment: 16, size: 12 },
    { types: ['vec4f', 'vec4u', 'vec4i', 'vec4<f32>', 'vec4<u32>', 'vec4<i32>'], alignment: 16, size: 16 },
    { types: ['mat2x2f', 'mat2x2<f32>'], alignment: 8, size: 16 },
    { types: ['mat2x4f'], alignment: 16, size: 32 },
    { types: ['mat3x3f', 'mat3x3<f32>'], alignment: 16, size: 48 },
    { types: ['mat4x4f', 'mat4x4<f32>'], alignment: 16, size: 64 },
  ]
  for (const { types: spellings, alignment, size } of types) {
    for (const type of spellings) {
      const layout = layoutOf(`struct U { before: f32, value: ${type}, after: u32 }`)
      assert.equal(layout.alignment, alignment, type)
      assert.deepEqual(layout.byteOffsets, { before: 0, value: alignment, after: alignment + size }, type)
      assert.equal(layout.byteSize % alignment, 0, type)
    }
  }
})

test('@align and @size control member placement and the struct has final alignment padding', () => {
  assert.deepEqual(
    layoutOf(`struct U {
      first: vec2f,
      @size(20u) @align(0x20,) custom: f32,
      tail: vec2i,
    }`),
    { alignment: 32, byteSize: 64, byteOffsets: { first: 0, custom: 32, tail: 56 } },
  )
  assert.deepEqual(layoutOf('struct U { vector: vec3f }'), {
    alignment: 16,
    byteSize: 16,
    byteOffsets: { vector: 0 },
  })
  assert.throws(() => layoutOf('struct U { @align(12) value: f32 }'), /@align must be a power of two/)
  assert.throws(() => layoutOf('struct U { @size(8) value: vec3f }'), /@size must be at least 12/)
})

test('arrays round element size up to element alignment, including nested arrays and structs', () => {
  assert.deepEqual(
    layoutOf(`struct Element { @size(16) x: f32 }
      struct U {
        elements: array<Element, 2>,
        vectors: array<array<vec3 < i32 >, 2>, 3>,
        matrices: array<mat2x2f, 2>,
        tail: u32,
      }`),
    { alignment: 16, byteSize: 176, byteOffsets: { elements: 0, vectors: 32, matrices: 128, tail: 160 } },
  )
  assert.deepEqual(
    layoutOf(`requires uniform_buffer_standard_layout;
      struct U { start: f32, scalars: array<f32, 2>, pairs: array<vec2u, 2>, tail: i32 }`),
    { alignment: 8, byteSize: 40, byteOffsets: { start: 0, scalars: 4, pairs: 16, tail: 32 } },
  )
})

test('legacy uniforms require explicit array and nested struct padding', () => {
  const child = 'struct Child { item: f32 }'
  assert.deepEqual(layoutOf(`${child} struct U { child: Child, @align(16) second: f32 }`), {
    alignment: 16,
    byteSize: 32,
    byteOffsets: { child: 0, second: 16 },
  })
  assert.deepEqual(layoutOf(`${child} struct U { last: Child }`), {
    alignment: 4,
    byteSize: 4,
    byteOffsets: { last: 0 },
  })
  assert.throws(() => layoutOf(`${child} struct U { child: Child, second: f32 }`), /requires padding before second/)
  assert.throws(() => layoutOf(`${child} struct U { first: f32, child: Child }`), /16-byte-aligned uniform offset/)
  assert.throws(() => layoutOf('struct U { items: array<f32, 2> }'), /array stride 4/)
  assert.throws(() => layoutOf('struct U { first: vec2f, items: array<mat2x2f, 2> }'), /16-byte-aligned uniform offset/)
})

test('only uniform structs and their dependencies are emitted, with comments stripped', () => {
  const source = generateLayoutSource([
    uniform(`
      // struct U { fake: f32 } var<uniform> ghost: Missing;
      /* nested /* struct U { fake: f32 } */ // var<uniform> ghost: Missing; */
      struct StorageOnly { ignored: atomic<u32> }
      struct Item { value: vec4f }
      struct /* split tokens */ U { item: Item /* inline */, tail: u32 }
      var< uniform > another : U ;
      var<uniform> directArray: array<vec4f, 2>;
    `),
  ])
  assert.equal(
    [...source.matchAll(/^export const (\w+) =/gm)].map(([, name]) => name).join(' '),
    'ITEM_LAYOUT U_LAYOUT',
  )
  assert.ok(source.includes('offsets: {\n    item: 0,\n    tail: 4,'))
  assert.ok(source.includes('byteOffsets: {\n    item: 0, // Item\n    tail: 16, // u32'))
  assert.ok(source.includes('byteSize: 32,\n  floatSize: 8,'))
})

test('each module uses its own struct, with unique shared definitions resolved across files', () => {
  const sources = [
    uniform('struct View { small: f32 }', 'View', 'src/planet-terrain.wgsl'),
    uniform('struct View { large: vec4f }', 'View', 'src/solar-common.wgsl'),
    uniform('', 'PostUniforms', 'src/composition.wgsl'),
    uniform('', 'PostUniforms', 'src/presentation.wgsl'),
    { path: 'src/post-uniforms.wgsl', source: 'struct PostUniforms { screen: vec2f }' },
  ]
  const generated = generateLayoutSource(sources)
  assert.equal(generated, generateLayoutSource([...sources].reverse()))
  assert.ok(generated.includes('PLANET_TERRAIN_VIEW_LAYOUT = {\n  byteSize: 4,'))
  assert.ok(generated.includes('SOLAR_COMMON_VIEW_LAYOUT = {\n  byteSize: 16,'))
  assert.equal([...generated.matchAll(/export const POST_UNIFORMS_LAYOUT/g)].length, 1)
  assert.throws(
    () => generateLayoutSource([...sources, uniform('', 'View', 'src/unknown.wgsl')]),
    /ambiguous WGSL type View/,
  )
})

test('same-size member type changes also make the checked-in source stale', () => {
  const signed = generateLayoutSource([uniform('struct U { value: i32 }')])
  const unsigned = generateLayoutSource([uniform('struct U { value: u32 }')])
  assert.equal(signed.replace('// i32', '// u32'), unsigned)
  assert.notEqual(signed, unsigned)
})
