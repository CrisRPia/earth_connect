// Offset indices use UTF-16 so they can be used with String.slice and editor locations.
export function* wgslTokens(source: string) {
  const lex = /[\s\u0085]+|\/\/[^\n\v\f\r\u0085\u2028\u2029]*|\/\*|([_\p{XID_Start}][_\p{XID_Continue}]*)|[^]/gu
  const comments = /\/\*|\*\//g
  for (let match = lex.exec(source); match; match = lex.exec(source)) {
    const [text, identifier] = match
    if (text.startsWith('//') || /^[\s\u0085]/u.test(text)) continue
    if (text === '/*') {
      comments.lastIndex = lex.lastIndex
      let depth = 1
      for (let next = comments.exec(source); next; next = comments.exec(source)) {
        depth += next[0] === '/*' ? 1 : -1
        if (!depth) break
      }
      if (depth) return // Leave the unterminated comment to the compiler.
      lex.lastIndex = comments.lastIndex
      continue
    }
    yield { text, offset: match.index, identifier: identifier !== undefined }
  }
}
