export type Bc7MipLevel = {
  mip: number
  width: number
  height: number
  blocksX: number
  blocksY: number
  rowStrideBlocks: number
  bytesPerRow: number
  offsetBlocks: number
  offsetBytes: number
  byteLength: number
}

export type Bc7MipLayout = {
  width: number
  height: number
  mipCount: number
  totalBlocks: number
  totalBytes: number
  mips: Bc7MipLevel[]
}

export type Bc7Strip = {
  /** Dense uniform index into the per-strip uniform parameter buffer. */
  paramIndex: number
  mip: Bc7MipLevel
  startBlockY: number
  stripBlocksY: number
  /** Block offset inside the reusable per-unit block staging buffer. */
  localOffsetBlocks: number
  localOffsetBytes: number
  blocks: number
}

export type Bc7StripUnit = {
  strips: Bc7Strip[]
  totalBlocks: number
  totalBytes: number
}

export type Bc7StripPlan = {
  layout: Bc7MipLayout
  units: Bc7StripUnit[]
  totalStrips: number
  maxUnitBlocks: number
  maxUnitBytes: number
}

/**
 * Target BC7 blocks per cooperative GPU work unit (~262,144 blocks = 8192×512 px = 4 MiB).
 * Splits an 8K×4K texture into ~11 short (~2–3.5 ms) slices and reduces temporary
 * block staging VRAM by >10× compared to encoding the entire mip chain at once.
 */
export const BC7_TARGET_STRIP_BLOCKS = 262_144

export function computeBc7Layout(width: number, height: number, mipCount: number): Bc7MipLayout {
  const mips: Bc7MipLevel[] = []
  let offsetBlocks = 0
  for (let mip = 0; mip < mipCount; mip++) {
    const mw = Math.max(1, width >> mip)
    const mh = Math.max(1, height >> mip)
    const blocksX = Math.ceil(mw / 4)
    const blocksY = Math.ceil(mh / 4)
    // Align row stride to 16 BC7 blocks (256 bytes) so copyBufferToTexture works for every mip.
    const rowStrideBlocks = Math.ceil(blocksX / 16) * 16
    const bytesPerRow = rowStrideBlocks * 16
    const mipBlocks = rowStrideBlocks * blocksY
    mips.push({
      mip,
      width: mw,
      height: mh,
      blocksX,
      blocksY,
      rowStrideBlocks,
      bytesPerRow,
      offsetBlocks,
      offsetBytes: offsetBlocks * 16,
      byteLength: mipBlocks * 16,
    })
    offsetBlocks += mipBlocks
  }
  return {
    width,
    height,
    mipCount,
    totalBlocks: offsetBlocks,
    totalBytes: offsetBlocks * 16,
    mips,
  }
}

/**
 * Partition all mip levels of a BC7 texture into bounded horizontal strips grouped into
 * cooperative GPU work units. Large mips split along 8-block-row (32 px) workgroup
 * boundaries; small trailing mips coalesce into a single tail unit.
 */
export function computeBc7StripPlan(
  width: number,
  height: number,
  mipCount: number,
  targetBlocks = BC7_TARGET_STRIP_BLOCKS,
): Bc7StripPlan {
  const layout = computeBc7Layout(width, height, mipCount)
  const units: Bc7StripUnit[] = []
  let currentStrips: Bc7Strip[] = []
  let currentBlocks = 0
  let paramIndex = 0

  const flushUnit = () => {
    if (currentStrips.length === 0) return
    units.push({
      strips: currentStrips,
      totalBlocks: currentBlocks,
      totalBytes: currentBlocks * 16,
    })
    currentStrips = []
    currentBlocks = 0
  }

  for (const mip of layout.mips) {
    const rawMaxRows = Math.floor(targetBlocks / mip.rowStrideBlocks)
    const maxStripBlocksY = Math.max(8, rawMaxRows & ~7)
    for (let startBlockY = 0; startBlockY < mip.blocksY; startBlockY += maxStripBlocksY) {
      const stripBlocksY = Math.min(maxStripBlocksY, mip.blocksY - startBlockY)
      const blocks = mip.rowStrideBlocks * stripBlocksY
      if (currentStrips.length > 0 && currentBlocks + blocks > targetBlocks) {
        flushUnit()
      }
      currentStrips.push({
        paramIndex: paramIndex++,
        mip,
        startBlockY,
        stripBlocksY,
        localOffsetBlocks: currentBlocks,
        localOffsetBytes: currentBlocks * 16,
        blocks,
      })
      currentBlocks += blocks
    }
  }
  flushUnit()

  const maxUnitBlocks = units.reduce((max, unit) => Math.max(max, unit.totalBlocks), 16)
  return {
    layout,
    units,
    totalStrips: paramIndex,
    maxUnitBlocks,
    maxUnitBytes: maxUnitBlocks * 16,
  }
}
