export const epb2UnpackWgsl = /* wgsl */ `
// WebGPU compute EPB2 -> EPB1 lossless unpacker.
// Decodes per-128-row-block 1D zigzag deltas (sparse u8 + u16 escape stream),
// reverses cross-column temperature residuals, computes per-block EPB1 descriptors,
// and bit-packs directly into the target EPB1 GPU storage buffer with zero CPU readback.

struct Epb2Params {
  rows: u32,
  fields: u32,
  blocks: u32,
  totalBlocks: u32,
  fieldStridePairs: u32,
  loWordOffset: u32,
  hiWordOffset: u32,
  escWordOffset: u32,
  flags: u32,
  numGroups: u32,
  xcolCold: u32,
  xcolDay: u32,
  xcolHigh: u32,
  xcolLow: u32,
  xcolMean: u32,
  xcolNight: u32,
  xcolRange: u32,
  xcolWarm: u32,
  escapeCount: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Epb2Params;
@group(0) @binding(1) var<storage, read> srcWords: array<u32>;
@group(0) @binding(2) var<storage, read_write> scratchU16: array<u32>;
@group(0) @binding(3) var<storage, read_write> blockConfigs: array<u32>;
@group(0) @binding(4) var<storage, read_write> blockWordCounts: array<u32>;
@group(0) @binding(5) var<storage, read_write> blockOffsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> groupSums: array<u32>;
@group(0) @binding(7) var<storage, read_write> outEpb1: array<u32>;

var<workgroup> smemA: array<u32, 256>;
var<workgroup> smemB: array<u32, 32>;
var<workgroup> smemC: array<u32, 32>;
var<workgroup> smemScalar: u32;
var<workgroup> smemEscBase: u32;
var<workgroup> smemAnyNz: atomic<u32>;

fn readLoByte(byteIndex: u32) -> u32 {
  let word = srcWords[params.loWordOffset + (byteIndex >> 2u)];
  return (word >> ((byteIndex & 3u) * 8u)) & 0xffu;
}

fn readHiU16(elemIndex: u32) -> u32 {
  let word = srcWords[params.hiWordOffset + (elemIndex >> 1u)];
  return (word >> ((elemIndex & 1u) * 16u)) & 0xffffu;
}

fn unzigzag16(z: u32) -> u32 {
  let half = z >> 1u;
  let neg = select(0u, 0xffffu, (z & 1u) != 0u);
  return (half ^ neg) & 0xffffu;
}

// 32-thread reduction of per-thread (hasMissing, minV, maxV) -> EPB1 (config, wordCount).
// Must be called from uniform control flow with @workgroup_size(32).
fn reduceAndStoreMeasure32(
  blockIdx: u32,
  blockRows: u32,
  tid: u32,
  hmIn: u32,
  mnIn: u32,
  mxIn: u32,
) {
  smemA[tid] = hmIn;
  smemB[tid] = mnIn;
  smemC[tid] = mxIn;
  workgroupBarrier();

  if (tid < 16u) {
    smemA[tid] = smemA[tid] | smemA[tid + 16u];
    smemB[tid] = min(smemB[tid], smemB[tid + 16u]);
    smemC[tid] = max(smemC[tid], smemC[tid + 16u]);
  }
  workgroupBarrier();
  if (tid < 8u) {
    smemA[tid] = smemA[tid] | smemA[tid + 8u];
    smemB[tid] = min(smemB[tid], smemB[tid + 8u]);
    smemC[tid] = max(smemC[tid], smemC[tid + 8u]);
  }
  workgroupBarrier();
  if (tid < 4u) {
    smemA[tid] = smemA[tid] | smemA[tid + 4u];
    smemB[tid] = min(smemB[tid], smemB[tid + 4u]);
    smemC[tid] = max(smemC[tid], smemC[tid + 4u]);
  }
  workgroupBarrier();
  if (tid < 2u) {
    smemA[tid] = smemA[tid] | smemA[tid + 2u];
    smemB[tid] = min(smemB[tid], smemB[tid + 2u]);
    smemC[tid] = max(smemC[tid], smemC[tid + 2u]);
  }
  workgroupBarrier();

  if (tid == 0u) {
    let hasMissing = smemA[0] | smemA[1];
    let minV = min(smemB[0], smemB[1]);
    let maxV = max(smemC[0], smemC[1]);
    if (minV == 0xffffu && maxV == 0u) {
      blockConfigs[blockIdx] = 0u;
      blockWordCounts[blockIdx] = 0u;
    } else if (hasMissing == 0u) {
      let span = maxV - minV;
      let bits = select(32u - countLeadingZeros(span), 0u, span == 0u);
      blockConfigs[blockIdx] = minV | (bits << 16u);
      blockWordCounts[blockIdx] = select((blockRows * bits + 31u) >> 5u, 0u, bits == 0u);
    } else {
      let span = (maxV - minV) + 1u;
      let bits = 32u - countLeadingZeros(span);
      blockConfigs[blockIdx] = minV | (bits << 16u) | (1u << 21u);
      blockWordCounts[blockIdx] = (blockRows * bits + 31u) >> 5u;
    }
  }
  workgroupBarrier();
}

fn measure4(v0: u32, v1: u32, v2: u32, v3: u32, r0: u32, rows: u32) -> vec3u {
  var hm = 0u;
  var mn = 0xffffu;
  var mx = 0u;
  if (r0 < rows) {
    if (v0 == 0u) { hm = 1u; } else { mn = min(mn, v0); mx = max(mx, v0); }
  }
  if (r0 + 1u < rows) {
    if (v1 == 0u) { hm = 1u; } else { mn = min(mn, v1); mx = max(mx, v1); }
  }
  if (r0 + 2u < rows) {
    if (v2 == 0u) { hm = 1u; } else { mn = min(mn, v2); mx = max(mx, v2); }
  }
  if (r0 + 3u < rows) {
    if (v3 == 0u) { hm = 1u; } else { mn = min(mn, v3); mx = max(mx, v3); }
  }
  return vec3u(hm, mn, mx);
}

// Pass 1: Per-(field, block) 4-rows/thread sparse-u8 decode + 1D 128-row prefix sum -> scratchU16,
// fused with EPB1 block measurement for all non-cross-column-target fields.
// Dispatch: (blocks, fields, 1)
@compute @workgroup_size(32)
fn undeltaBlocks(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let b = wg.x;
  let f = wg.y;
  let tid = lid.x;
  if (b >= params.blocks || f >= params.fields) {
    return;
  }

  let blockIdx = f * params.blocks + b;
  if (tid == 0u) {
    let base = srcWords[params.escWordOffset + blockIdx];
    let next = select(
      params.escapeCount,
      srcWords[params.escWordOffset + blockIdx + 1u],
      blockIdx + 1u < params.totalBlocks,
    );
    smemEscBase = base;
    smemScalar = next - base;
    atomicStore(&smemAnyNz, 0u);
  }
  let blockEsc = workgroupUniformLoad(&smemScalar);

  let r0 = b * 128u + tid * 4u;
  let baseByte = f * params.rows + r0;
  var zz0 = 0u;
  var zz1 = 0u;
  var zz2 = 0u;
  var zz3 = 0u;
  if (r0 + 3u < params.rows && (baseByte & 3u) == 0u) {
    let w = srcWords[params.loWordOffset + (baseByte >> 2u)];
    zz0 = w & 0xffu;
    zz1 = (w >> 8u) & 0xffu;
    zz2 = (w >> 16u) & 0xffu;
    zz3 = w >> 24u;
  } else {
    if (r0 < params.rows) { zz0 = readLoByte(baseByte); }
    if (r0 + 1u < params.rows) { zz1 = readLoByte(baseByte + 1u); }
    if (r0 + 2u < params.rows) { zz2 = readLoByte(baseByte + 2u); }
    if (r0 + 3u < params.rows) { zz3 = readLoByte(baseByte + 3u); }
  }

  let isXcolTarget =
    (params.flags & 1u) != 0u &&
    (f == params.xcolHigh ||
      f == params.xcolLow ||
      f == params.xcolMean ||
      f == params.xcolRange ||
      f == params.xcolWarm);
  let isAnyXcol =
    isXcolTarget ||
    ((params.flags & 1u) != 0u && (f == params.xcolCold || f == params.xcolDay || f == params.xcolNight));
  let pairBase = f * params.fieldStridePairs + (r0 >> 1u);

  if (blockEsc == 0u) {
    if ((zz0 | zz1 | zz2 | zz3) != 0u) {
      atomicStore(&smemAnyNz, 1u);
    }
    workgroupBarrier();
    if (tid == 0u) {
      smemScalar = atomicLoad(&smemAnyNz);
    }
    if (workgroupUniformLoad(&smemScalar) == 0u) {
      if (isAnyXcol) {
        if (r0 < params.rows) { scratchU16[pairBase] = 0u; }
        if (r0 + 2u < params.rows) { scratchU16[pairBase + 1u] = 0u; }
      }
      if (!isXcolTarget && tid == 0u) {
        blockConfigs[blockIdx] = 0u;
        blockWordCounts[blockIdx] = 0u;
      }
      return;
    }
  } else {
    let e0 = select(0u, 1u, r0 < params.rows && zz0 == 255u);
    let e1 = select(0u, 1u, r0 + 1u < params.rows && zz1 == 255u);
    let e2 = select(0u, 1u, r0 + 2u < params.rows && zz2 == 255u);
    let e3 = select(0u, 1u, r0 + 3u < params.rows && zz3 == 255u);
    let myEsc = e0 + e1 + e2 + e3;

    smemA[tid] = myEsc;
    workgroupBarrier();
    smemB[tid] = smemA[tid] + select(0u, smemA[tid - 1u], tid >= 1u);
    workgroupBarrier();
    smemA[tid] = smemB[tid] + select(0u, smemB[tid - 2u], tid >= 2u);
    workgroupBarrier();
    smemB[tid] = smemA[tid] + select(0u, smemA[tid - 4u], tid >= 4u);
    workgroupBarrier();
    smemA[tid] = smemB[tid] + select(0u, smemB[tid - 8u], tid >= 8u);
    workgroupBarrier();
    let escIncl = smemA[tid] + select(0u, smemA[tid - 16u], tid >= 16u);
    let escExcl = escIncl - myEsc;
    workgroupBarrier();

    var cursor = smemEscBase + escExcl;
    if (e0 != 0u) { zz0 = readHiU16(cursor); cursor = cursor + 1u; }
    if (e1 != 0u) { zz1 = readHiU16(cursor); cursor = cursor + 1u; }
    if (e2 != 0u) { zz2 = readHiU16(cursor); cursor = cursor + 1u; }
    if (e3 != 0u) { zz3 = readHiU16(cursor); }
  }

  let d0 = unzigzag16(zz0);
  let d1 = (d0 + unzigzag16(zz1)) & 0xffffu;
  let d2 = (d1 + unzigzag16(zz2)) & 0xffffu;
  let d3 = (d2 + unzigzag16(zz3)) & 0xffffu;

  smemA[tid] = d3;
  workgroupBarrier();
  smemB[tid] = (smemA[tid] + select(0u, smemA[tid - 1u], tid >= 1u)) & 0xffffu;
  workgroupBarrier();
  smemA[tid] = (smemB[tid] + select(0u, smemB[tid - 2u], tid >= 2u)) & 0xffffu;
  workgroupBarrier();
  smemB[tid] = (smemA[tid] + select(0u, smemA[tid - 4u], tid >= 4u)) & 0xffffu;
  workgroupBarrier();
  smemA[tid] = (smemB[tid] + select(0u, smemB[tid - 8u], tid >= 8u)) & 0xffffu;
  workgroupBarrier();
  let inclD3 = (smemA[tid] + select(0u, smemA[tid - 16u], tid >= 16u)) & 0xffffu;
  let basePrefix = (inclD3 - d3) & 0xffffu;
  workgroupBarrier();

  let v0 = (basePrefix + d0) & 0xffffu;
  let v1 = (basePrefix + d1) & 0xffffu;
  let v2 = (basePrefix + d2) & 0xffffu;
  let v3 = (basePrefix + d3) & 0xffffu;

  if (r0 < params.rows) {
    let hi1 = select(0u, v1, r0 + 1u < params.rows);
    scratchU16[pairBase] = v0 | (hi1 << 16u);
  }
  if (r0 + 2u < params.rows) {
    let hi3 = select(0u, v3, r0 + 3u < params.rows);
    scratchU16[pairBase + 1u] = v2 | (hi3 << 16u);
  }

  if (!isXcolTarget) {
    let m = measure4(v0, v1, v2, v3, r0, params.rows);
    let blockRows = min(128u, params.rows - b * 128u);
    reduceAndStoreMeasure32(blockIdx, blockRows, tid, m.x, m.y, m.z);
  }
}

// Pass 2: Undo cross-column temperature residuals in-place in scratchU16 (4 rows per thread)
// and fuse EPB1 block measurement for all 5 reconstructed columns.
// Dispatch: (blocks, 1, 1) when (params.flags & 1u) != 0u.
@compute @workgroup_size(32)
fn undoCrossCol(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let b = wg.x;
  let tid = lid.x;
  if (b >= params.blocks) {
    return;
  }

  let r0 = b * 128u + tid * 4u;
  let pair0 = b * 64u + tid * 2u;
  let pair1 = pair0 + 1u;
  let s = params.fieldStridePairs;

  var high0 = 0u; var high1 = 0u; var high2 = 0u; var high3 = 0u;
  var low0 = 0u; var low1 = 0u; var low2 = 0u; var low3 = 0u;
  var mean0 = 0u; var mean1 = 0u; var mean2 = 0u; var mean3 = 0u;
  var range0 = 0u; var range1 = 0u; var range2 = 0u; var range3 = 0u;
  var warm0 = 0u; var warm1 = 0u; var warm2 = 0u; var warm3 = 0u;

  if (r0 < params.rows) {
    let dayW = scratchU16[params.xcolDay * s + pair0];
    let nightW = scratchU16[params.xcolNight * s + pair0];
    let rHighW = scratchU16[params.xcolHigh * s + pair0];
    let rLowW = scratchU16[params.xcolLow * s + pair0];
    let rMeanW = scratchU16[params.xcolMean * s + pair0];
    let rRangeW = scratchU16[params.xcolRange * s + pair0];
    let coldW = scratchU16[params.xcolCold * s + pair0];
    let rWarmW = scratchU16[params.xcolWarm * s + pair0];

    let day0 = dayW & 0xffffu;
    let night0 = nightW & 0xffffu;
    high0 = (day0 + (rHighW & 0xffffu)) & 0xffffu;
    low0 = (night0 + (rLowW & 0xffffu)) & 0xffffu;
    mean0 = (((day0 + night0) >> 1u) + (rMeanW & 0xffffu)) & 0xffffu;
    range0 = (((high0 - low0) & 0xffffu) + (rRangeW & 0xffffu)) & 0xffffu;
    warm0 = ((coldW & 0xffffu) + (rWarmW & 0xffffu)) & 0xffffu;

    if (r0 + 1u < params.rows) {
      let day1 = dayW >> 16u;
      let night1 = nightW >> 16u;
      high1 = (day1 + (rHighW >> 16u)) & 0xffffu;
      low1 = (night1 + (rLowW >> 16u)) & 0xffffu;
      mean1 = (((day1 + night1) >> 1u) + (rMeanW >> 16u)) & 0xffffu;
      range1 = (((high1 - low1) & 0xffffu) + (rRangeW >> 16u)) & 0xffffu;
      warm1 = ((coldW >> 16u) + (rWarmW >> 16u)) & 0xffffu;
    }

    scratchU16[params.xcolHigh * s + pair0] = high0 | (high1 << 16u);
    scratchU16[params.xcolLow * s + pair0] = low0 | (low1 << 16u);
    scratchU16[params.xcolMean * s + pair0] = mean0 | (mean1 << 16u);
    scratchU16[params.xcolRange * s + pair0] = range0 | (range1 << 16u);
    scratchU16[params.xcolWarm * s + pair0] = warm0 | (warm1 << 16u);
  }

  if (r0 + 2u < params.rows) {
    let dayW = scratchU16[params.xcolDay * s + pair1];
    let nightW = scratchU16[params.xcolNight * s + pair1];
    let rHighW = scratchU16[params.xcolHigh * s + pair1];
    let rLowW = scratchU16[params.xcolLow * s + pair1];
    let rMeanW = scratchU16[params.xcolMean * s + pair1];
    let rRangeW = scratchU16[params.xcolRange * s + pair1];
    let coldW = scratchU16[params.xcolCold * s + pair1];
    let rWarmW = scratchU16[params.xcolWarm * s + pair1];

    let day2 = dayW & 0xffffu;
    let night2 = nightW & 0xffffu;
    high2 = (day2 + (rHighW & 0xffffu)) & 0xffffu;
    low2 = (night2 + (rLowW & 0xffffu)) & 0xffffu;
    mean2 = (((day2 + night2) >> 1u) + (rMeanW & 0xffffu)) & 0xffffu;
    range2 = (((high2 - low2) & 0xffffu) + (rRangeW & 0xffffu)) & 0xffffu;
    warm2 = ((coldW & 0xffffu) + (rWarmW & 0xffffu)) & 0xffffu;

    if (r0 + 3u < params.rows) {
      let day3 = dayW >> 16u;
      let night3 = nightW >> 16u;
      high3 = (day3 + (rHighW >> 16u)) & 0xffffu;
      low3 = (night3 + (rLowW >> 16u)) & 0xffffu;
      mean3 = (((day3 + night3) >> 1u) + (rMeanW >> 16u)) & 0xffffu;
      range3 = (((high3 - low3) & 0xffffu) + (rRangeW >> 16u)) & 0xffffu;
      warm3 = ((coldW >> 16u) + (rWarmW >> 16u)) & 0xffffu;
    }

    scratchU16[params.xcolHigh * s + pair1] = high2 | (high3 << 16u);
    scratchU16[params.xcolLow * s + pair1] = low2 | (low3 << 16u);
    scratchU16[params.xcolMean * s + pair1] = mean2 | (mean3 << 16u);
    scratchU16[params.xcolRange * s + pair1] = range2 | (range3 << 16u);
    scratchU16[params.xcolWarm * s + pair1] = warm2 | (warm3 << 16u);
  }

  let blockRows = min(128u, params.rows - b * 128u);
  let mHigh = measure4(high0, high1, high2, high3, r0, params.rows);
  reduceAndStoreMeasure32(params.xcolHigh * params.blocks + b, blockRows, tid, mHigh.x, mHigh.y, mHigh.z);
  let mLow = measure4(low0, low1, low2, low3, r0, params.rows);
  reduceAndStoreMeasure32(params.xcolLow * params.blocks + b, blockRows, tid, mLow.x, mLow.y, mLow.z);
  let mMean = measure4(mean0, mean1, mean2, mean3, r0, params.rows);
  reduceAndStoreMeasure32(params.xcolMean * params.blocks + b, blockRows, tid, mMean.x, mMean.y, mMean.z);
  let mRange = measure4(range0, range1, range2, range3, r0, params.rows);
  reduceAndStoreMeasure32(params.xcolRange * params.blocks + b, blockRows, tid, mRange.x, mRange.y, mRange.z);
  let mWarm = measure4(warm0, warm1, warm2, warm3, r0, params.rows);
  reduceAndStoreMeasure32(params.xcolWarm * params.blocks + b, blockRows, tid, mWarm.x, mWarm.y, mWarm.z);
}

// Pass 3a: Local exclusive prefix sum of blockWordCounts in groups of 256.
// Dispatch: (numGroups, 1, 1)
@compute @workgroup_size(256)
fn scanLocal(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let g = wg.x;
  let tid = lid.x;
  let idx = g * 256u + tid;
  let val = select(0u, blockWordCounts[idx], idx < params.totalBlocks);
  smemA[tid] = val;
  workgroupBarrier();

  for (var stride = 1u; stride < 256u; stride = stride << 1u) {
    var addVal = 0u;
    if (tid >= stride) {
      addVal = smemA[tid - stride];
    }
    workgroupBarrier();
    smemA[tid] = smemA[tid] + addVal;
    workgroupBarrier();
  }

  if (idx < params.totalBlocks) {
    blockOffsets[idx] = smemA[tid] - val;
  }
  if (tid == 255u) {
    groupSums[g] = smemA[255];
  }
}

// Pass 3b: Exclusive prefix sum across groupSums (single workgroup, supports arbitrary numGroups).
// Dispatch: (1, 1, 1)
@compute @workgroup_size(256)
fn scanGroups(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  var running = 0u;
  var base = 0u;
  loop {
    if (base >= params.numGroups) {
      break;
    }
    let idx = base + tid;
    let val = select(0u, groupSums[idx], idx < params.numGroups);
    smemA[tid] = val;
    workgroupBarrier();

    for (var stride = 1u; stride < 256u; stride = stride << 1u) {
      var addVal = 0u;
      if (tid >= stride) {
        addVal = smemA[tid - stride];
      }
      workgroupBarrier();
      smemA[tid] = smemA[tid] + addVal;
      workgroupBarrier();
    }

    if (idx < params.numGroups) {
      groupSums[idx] = running + smemA[tid] - val;
    }
    running = running + smemA[255];
    workgroupBarrier();
    base = base + 256u;
  }
}

// Pass 3c: Write final EPB1 header and all (offset, config) descriptors directly into outEpb1.
// Dispatch: (numGroups, 1, 1)
@compute @workgroup_size(256)
fn writeDescriptors(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let g = wg.x;
  let tid = lid.x;
  let idx = g * 256u + tid;
  if (idx == 0u) {
    outEpb1[0] = 0x31425045u;
    outEpb1[1] = 128u;
    outEpb1[2] = params.rows;
    outEpb1[3] = params.fields;
  }
  if (idx >= params.totalBlocks) {
    return;
  }
  let initialOffset = 4u + 2u * params.totalBlocks;
  let finalOffset = initialOffset + groupSums[g] + blockOffsets[idx];
  blockOffsets[idx] = finalOffset;
  let d = 4u + 2u * idx;
  outEpb1[d] = finalOffset;
  outEpb1[d + 1u] = blockConfigs[idx];
}

// Pass 4: Bit-pack 128 values per (field, block) directly into outEpb1 (2 rows per thread read, 1 thread per output u32 word).
// Dispatch: (blocks, fields, 1)
@compute @workgroup_size(64)
fn packEpb1(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let b = wg.x;
  let f = wg.y;
  let tid = lid.x;
  if (b >= params.blocks || f >= params.fields) {
    return;
  }

  let blockIdx = f * params.blocks + b;
  if (tid == 0u) {
    smemScalar = blockConfigs[blockIdx];
  }
  let config = workgroupUniformLoad(&smemScalar);
  let bits = (config >> 16u) & 31u;
  if (bits == 0u) {
    return;
  }

  let base = config & 0xffffu;
  let hasMissing = (config & (1u << 21u)) != 0u;
  let r0 = b * 128u;
  let blockRows = min(128u, params.rows - r0);

  let rowA = tid * 2u;
  var c0 = 0u;
  var c1 = 0u;
  if (rowA < blockRows) {
    let pair = scratchU16[f * params.fieldStridePairs + b * 64u + tid];
    let v0 = pair & 0xffffu;
    if (hasMissing) {
      c0 = select(v0 - base + 1u, 0u, v0 == 0u);
    } else {
      c0 = v0 - base;
    }
    if (rowA + 1u < blockRows) {
      let v1 = pair >> 16u;
      if (hasMissing) {
        c1 = select(v1 - base + 1u, 0u, v1 == 0u);
      } else {
        c1 = v1 - base;
      }
    }
  }
  smemA[rowA] = c0;
  smemA[rowA + 1u] = c1;
  workgroupBarrier();

  let nwords = (blockRows * bits + 31u) >> 5u;
  if (tid >= nwords) {
    return;
  }

  let bitStart = tid * 32u;
  let bitEnd = bitStart + 32u;
  let firstRow = bitStart / bits;
  let lastRow = min(blockRows - 1u, (bitEnd - 1u) / bits);

  var outWord = 0u;
  for (var k = firstRow; k <= lastRow; k = k + 1u) {
    let rowBit = k * bits;
    let c = smemA[k];
    if (rowBit >= bitStart) {
      outWord = outWord | (c << (rowBit - bitStart));
    } else {
      outWord = outWord | (c >> (bitStart - rowBit));
    }
  }
  outEpb1[blockOffsets[blockIdx] + tid] = outWord;
}
`
