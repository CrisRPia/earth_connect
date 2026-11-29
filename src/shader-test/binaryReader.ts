export class BinaryReader {
  readonly view: DataView
  readonly bytes: Uint8Array
  offset: number

  constructor(buffer: ArrayBufferLike | ArrayBufferView, byteOffset = 0, byteLength?: number) {
    const baseBuffer = ArrayBuffer.isView(buffer) ? buffer.buffer : buffer
    const baseOffset = ArrayBuffer.isView(buffer) ? buffer.byteOffset : 0
    const maxLength = buffer.byteLength
    const length = byteLength ?? maxLength - byteOffset
    if (byteOffset < 0 || length < 0 || byteOffset + length > maxLength) {
      throw new RangeError('BinaryReader slice exceeds buffer bounds.')
    }
    this.view = new DataView(baseBuffer, baseOffset + byteOffset, length)
    this.bytes = new Uint8Array(baseBuffer, baseOffset + byteOffset, length)
    this.offset = 0
  }

  get remaining(): number {
    return this.bytes.byteLength - this.offset
  }

  has(byteCount: number): boolean {
    return byteCount >= 0 && this.offset + byteCount <= this.bytes.byteLength
  }

  u8(): number {
    const value = this.view.getUint8(this.offset)
    this.offset += 1
    return value
  }

  u16(littleEndian = true): number {
    const value = this.view.getUint16(this.offset, littleEndian)
    this.offset += 2
    return value
  }

  i16(littleEndian = true): number {
    const value = this.view.getInt16(this.offset, littleEndian)
    this.offset += 2
    return value
  }

  u32(littleEndian = true): number {
    const value = this.view.getUint32(this.offset, littleEndian)
    this.offset += 4
    return value
  }

  f32(littleEndian = true): number {
    const value = this.view.getFloat32(this.offset, littleEndian)
    this.offset += 4
    return value
  }

  subarray(length: number): Uint8Array {
    if (!this.has(length)) {
      throw new RangeError(`BinaryReader cannot read ${length} bytes with ${this.remaining} remaining.`)
    }
    const slice = this.bytes.subarray(this.offset, this.offset + length)
    this.offset += length
    return slice
  }

  copyBytes(length: number): Uint8Array<ArrayBuffer> {
    const out = new Uint8Array(length)
    out.set(this.subarray(length))
    return out
  }

  skip(byteCount: number): void {
    this.offset += byteCount
  }

  align(boundary: number, origin = 0): void {
    const mask = boundary - 1
    this.offset += -(this.offset - origin) & mask
  }
}
