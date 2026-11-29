import { existsSync, globSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, join, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const sourceDirectory = fileURLToPath(new URL('../src/', import.meta.url))
export const generatedFile = new URL('../src/shader-test/wgslLayouts.generated.ts', import.meta.url)

const wordSize = 4
const uniformAlignment = 16
const roundUp = (alignment, size) => Math.ceil(size / alignment) * alignment

function skipBlockComment(source, start) {
  const delimiters = /\/\*|\*\//g
  delimiters.lastIndex = start
  let depth = 1
  for (let match; (match = delimiters.exec(source)); ) {
    depth += match[0] === '/*' ? 1 : -1
    if (depth === 0) return delimiters.lastIndex
  }
  throw new Error('Unterminated WGSL block comment')
}

function stripComments(source) {
  const comments = /\/\/[^\r\n\v\f\u0085\u2028\u2029]*|\/\*/g
  const chunks = []
  let start = 0
  for (let match; (match = comments.exec(source)); ) {
    chunks.push(source.slice(start, match.index), ' ')
    if (match[0] === '/*') comments.lastIndex = skipBlockComment(source, comments.lastIndex)
    start = comments.lastIndex
  }
  return chunks.join('') + source.slice(start)
}

// Member-separating commas appear outside attribute arguments and type templates.
function splitMembers(body) {
  const members = []
  let depth = 0
  let start = 0
  for (const { 0: token, index } of body.matchAll(/[<>(),]/g)) {
    if (token === ',' && depth === 0) {
      members.push(body.slice(start, index).trim())
      start = index + 1
    } else if (token !== ',') {
      depth += '<('.includes(token) ? 1 : -1
    }
  }
  const last = body.slice(start).trim()
  if (last) members.push(last)
  return members
}

function positiveInteger(literal, label) {
  const digits = literal.replace(/[iu]$/, '')
  const value = Number(digits)
  if (!/^(?:[1-9]\d*|0x[\da-f]+)$/i.test(digits) || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive integer literal, found ${literal}`)
  }
  return value
}

function parseMember(source, structLabel) {
  const match = /^((?:@\s*\w+\s*\([^)]*\)\s*)*)([\p{XID_Start}_][\p{XID_Continue}]*?)\s*:\s*([\s\S]+)$/u.exec(source)
  if (!match) throw new Error(`${structLabel} has an unsupported member declaration: ${source}`)
  const [, attributes, name, rawType] = match
  const type = normalizeType(rawType)
  const member = { name, type, signature: type }
  const attributeSignatures = []
  for (const [, attr, argument] of attributes.matchAll(/@\s*(\w+)\s*\(([^)]*)\)/g)) {
    const value = argument.trim().replace(/,\s*$/, '').trim()
    if (attr === 'align' || attr === 'size') {
      if (member[attr] !== undefined) throw new Error(`${structLabel}.${name} repeats @${attr}`)
      member[attr] = positiveInteger(value, `${structLabel}.${name} @${attr}`)
    }
    attributeSignatures.push(`@${attr}(${value.replace(/\s+/g, ' ')})`)
  }
  member.signature = [...attributeSignatures, type].join(' ')
  return member
}

function normalizeType(type) {
  return type
    .trim()
    .replace(/\s*([<>,])\s*/g, '$1')
    .replace(/,>/g, '>')
    .replace(/,/g, ', ')
}

function indexModules(sources) {
  const definitions = new Map()
  const modules = sources.map(({ path, source }) => {
    const code = stripComments(source)
    const structs = new Map()
    const module = {
      path,
      structs,
      uniforms: [
        ...code.matchAll(/\bvar\s*<\s*uniform\s*,?\s*>\s*([\p{XID_Start}_]\p{XID_Continue}*)\s*:\s*([^;]+);/gu),
      ],
      standardLayout: [...code.matchAll(/\brequires\s+([^;]+);/g)].some(([, features]) =>
        features.split(',').some(feature => feature.trim() === 'uniform_buffer_standard_layout'),
      ),
    }
    for (const [, name, body] of code.matchAll(/\bstruct\s+([\p{XID_Start}_]\p{XID_Continue}*)\s*\{([^}]*)\}/gu)) {
      const label = `${path}:${name}`
      if (structs.has(name)) throw new Error(`Duplicate WGSL struct ${label}`)
      const definition = { module, name, body, label }
      structs.set(name, definition)
      const matches = definitions.get(name) ?? []
      matches.push(definition)
      definitions.set(name, matches)
    }
    return module
  })
  return { definitions, modules }
}

function valueLayout(type) {
  if (/^(f32|u32|i32)$/.test(type)) return { alignment: wordSize, byteSize: wordSize, kind: 'value' }
  const vector = /^vec([234])(?:[fui]|<(?:f32|u32|i32)>)$/.exec(type)
  const matrix = /^mat([234])x([234])(?:f|<f32>)$/.exec(type)
  if (!vector && !matrix) return undefined

  const rows = Number(matrix ? matrix[2] : vector[1])
  const columnSize = rows * wordSize
  const alignment = rows === 3 ? 4 * wordSize : columnSize
  const byteSize = matrix ? Number(matrix[1]) * roundUp(alignment, columnSize) : columnSize
  return { alignment, byteSize, kind: 'value' }
}

function layoutStruct(definition, readType) {
  const { module, name, body, label } = definition
  let alignment = 1
  let end = 0
  const members = []
  const names = new Set()
  for (const source of splitMembers(body)) {
    const member = parseMember(source, label)
    const memberLabel = `${label}.${member.name}`
    if (names.has(member.name)) throw new Error(`Duplicate WGSL member ${memberLabel}`)
    names.add(member.name)
    const type = readType(member.type, module, memberLabel)
    const memberAlignment = member.align ?? type.alignment
    const memberSize = member.size ?? type.byteSize
    if (memberAlignment < type.alignment || !Number.isInteger(Math.log2(memberAlignment))) {
      throw new Error(`${memberLabel} @align must be a power of two and at least ${type.alignment}`)
    }
    if (memberSize < type.byteSize) throw new Error(`${memberLabel} @size must be at least ${type.byteSize}`)
    const offset = roundUp(memberAlignment, end)
    members.push({ name: member.name, signature: member.signature, type, offset })
    alignment = Math.max(alignment, memberAlignment)
    end = offset + memberSize
  }
  if (!members.length) throw new Error(`${label} must have at least one member`)
  return { kind: 'struct', name, path: module.path, alignment, byteSize: roundUp(alignment, end), members }
}

function createLayoutReader(definitions, layouts) {
  const active = new Set()

  function readType(type, module, label) {
    const value = valueLayout(type)
    if (value) return value

    const array = /^array<(.+), ([^,<>]+)>$/.exec(type)
    if (array) {
      const element = readType(array[1], module, label)
      const count = positiveInteger(array[2].trim(), `${label} array length`)
      const { alignment } = element
      const stride = roundUp(alignment, element.byteSize)
      return { kind: 'array', alignment, byteSize: stride * count, stride, element }
    }

    const matches = definitions.get(type) ?? []
    const definition = module.structs.get(type) ?? (matches.length === 1 ? matches[0] : undefined)
    if (definition) return readStruct(definition)
    if (matches.length > 1) throw new Error(`${label} refers to ambiguous WGSL type ${type}`)
    throw new Error(`${label} has unsupported WGSL type ${type}`)
  }

  function readStruct(definition) {
    if (layouts.has(definition)) return layouts.get(definition)
    if (active.has(definition)) throw new Error(`Recursive WGSL struct ${definition.label}`)
    active.add(definition)
    const layout = layoutStruct(definition, readType)
    layouts.set(definition, layout)
    active.delete(definition)
    return layout
  }

  return readType
}

// Legacy uniform constraints validate the declared layout. They do not insert padding.
function validateLegacyUniform(type, label, validated) {
  if (validated.has(type)) return
  if (type.kind === 'array') {
    if (type.stride % uniformAlignment !== 0) {
      throw new Error(`${label} has array stride ${type.stride}; uniform arrays require a multiple of 16 bytes`)
    }
    validateLegacyUniform(type.element, `${label}[]`, validated)
  }
  if (type.kind === 'struct') {
    for (const [index, member] of type.members.entries()) {
      const memberLabel = `${label}.${member.name}`
      if (member.type.kind !== 'value' && member.offset % uniformAlignment !== 0) {
        throw new Error(`${memberLabel} requires a 16-byte-aligned uniform offset, found ${member.offset}`)
      }
      const next = type.members[index + 1]
      if (
        next &&
        member.type.kind === 'struct' &&
        next.offset - member.offset < roundUp(uniformAlignment, member.type.byteSize)
      ) {
        throw new Error(`${memberLabel} requires padding before ${next.name} in uniform memory`)
      }
      validateLegacyUniform(member.type, memberLabel, validated)
    }
  }
  validated.add(type)
}

export function readShaderSources() {
  return globSync('**/*.wgsl', { cwd: sourceDirectory })
    .sort()
    .map(path => ({
      path: `src/${path.split(sep).join('/')}`,
      source: readFileSync(join(sourceDirectory, path), 'utf8'),
    }))
}

export function computeUniformLayouts(sources) {
  const { definitions, modules } = indexModules(sources)
  const layouts = new Map()
  const validated = new Set()
  const readType = createLayoutReader(definitions, layouts)
  for (const module of modules) {
    for (const [, uniformName, type] of module.uniforms) {
      const label = `${module.path}:${uniformName}`
      const layout = readType(normalizeType(type), module, label)
      if (!module.standardLayout) validateLegacyUniform(layout, label, validated)
    }
  }
  return [...layouts.values()]
}

function constantCase(name) {
  return name
    .replace(/([A-Z])([A-Z][a-z])/g, '$1_$2')
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .replace(/[^\p{XID_Continue}]+/gu, '_')
    .replace(/^([\d\p{M}])/u, '_$1')
    .toUpperCase()
}

function nameLayouts(layouts) {
  const byStructName = Map.groupBy(layouts, layout => constantCase(layout.name))
  const entries = layouts.map(layout => {
    const name = constantCase(layout.name)
    const stem = constantCase(basename(layout.path, '.wgsl'))
    return { layout, name: byStructName.get(name).length === 1 ? name : `${stem}_${name}` }
  })
  const byExportName = Map.groupBy(entries, entry => entry.name)
  const names = new Set()
  for (const entry of entries) {
    if (byExportName.get(entry.name).length > 1) {
      entry.name = `${constantCase(entry.layout.path.replace(/\.wgsl$/, ''))}_${constantCase(entry.layout.name)}`
    }
    if (names.has(entry.name)) throw new Error(`Conflicting WGSL layout export ${entry.name}_LAYOUT`)
    names.add(entry.name)
  }
  return entries.sort((a, b) => (a.name < b.name ? -1 : Number(a.name > b.name)))
}

function renderLayout({ layout, name }) {
  const { byteSize, members, name: structName, path } = layout
  const offsets = members.map(member => `    ${member.name}: ${member.offset / wordSize},`)
  const byteOffsets = members.map(member => `    ${member.name}: ${member.offset}, // ${member.signature}`)
  return [
    `// ${path}: ${structName}`,
    `export const ${name}_LAYOUT = {`,
    `  byteSize: ${byteSize},`,
    `  floatSize: ${byteSize / wordSize},`,
    '  offsets: {',
    ...offsets,
    '  },',
    '  byteOffsets: {',
    ...byteOffsets,
    '  },',
    '} as const',
  ].join('\n')
}

export function generateLayoutSource(sources) {
  const header =
    '// Generated by scripts/generate-wgsl-layouts.mjs.\n// Offsets are relative to the start of each struct.'
  const declarations = nameLayouts(computeUniformLayouts(sources)).map(renderLayout)
  return [header, ...declarations].join('\n\n') + '\n'
}

function main(args) {
  const source = generateLayoutSource(readShaderSources())
  if (!args.length) {
    writeFileSync(generatedFile, source)
  } else if (args.length === 1 && args[0] === '--check') {
    if (!existsSync(generatedFile) || readFileSync(generatedFile, 'utf8') !== source) {
      throw new Error('WGSL layouts are out of date. Run node scripts/generate-wgsl-layouts.mjs')
    }
  } else {
    throw new Error('Usage: node scripts/generate-wgsl-layouts.mjs [--check]')
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main(process.argv.slice(2))
  } catch (error) {
    console.error(error.message)
    process.exitCode = 1
  }
}
