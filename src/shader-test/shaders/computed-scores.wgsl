override publish_MISSING: u32 = 65535u;
override publish_SIZE: u32 = 256u;
override publish_TILE_CELLS: u32 = 65536u;
override publish_GROUP_WIDTH: u32 = 16u;
override publish_GROUP_HEIGHT: u32 = 8u;
override publish_HISTOGRAM_SHARDS: u32 = 16u;

// Begin score publication
struct BatchParams {
  firstSite: u32,
  firstChunkTile: u32,
  packLayerOffset: u32,
  _pad: u32,
}

@group(0) @binding(1) var<storage, read_write> publish_packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> publish_histogram: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> publish_peaks: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> publish_batch: BatchParams;

var<workgroup> publish_groupPeak: atomic<u32>;
var<workgroup> publish_zeros: atomic<u32>;
var<workgroup> publish_hotCode: u32;
var<workgroup> publish_hotCount: atomic<u32>;

// Two uint16 pixels share a storage word. Copy rows have 256-byte alignment.
fn publish_storePair(id: vec3u, layerOffset: u32, dimensions: vec2u, lo: u32, hi: u32) {
  let wordsPerRow = ((dimensions.x + 127u) / 128u) * 64u;
  publish_packed[((layerOffset + id.z) * dimensions.y + id.y) * wordsPerRow + id.x] = lo | (hi << 16u);
}

fn publish_count(code: u32, amount: u32, shard: u32, hot: u32) {
  if (code == 0u) { atomicAdd(&publish_zeros, amount); }
  else if (hot != 0u && code == hot) { atomicAdd(&publish_hotCount, amount); }
  else if (code < publish_MISSING) { atomicAdd(&publish_histogram[shard * publish_MISSING + code], amount); }
}

fn publish_statistics(shard: u32, local: u32, firstPixel: u32, inBounds: bool, lo: u32, hi: u32) -> u32 {
  if (local == 0u) {
    publish_hotCode = select(0u, lo, inBounds && lo > 0u && lo < publish_MISSING);
  }
  workgroupBarrier();
  let hot = publish_hotCode;
  if (inBounds) {
    if (lo == hi) { publish_count(lo, 2u, shard, hot); }
    else {
      publish_count(lo, 1u, shard, hot);
      publish_count(hi, 1u, shard, hot);
    }
    if (lo < publish_MISSING || hi < publish_MISSING) {
      let useHi = lo == publish_MISSING || (hi < publish_MISSING && hi > lo);
      let code = select(lo, hi, useHi);
      // A group contains 256 pixels. Lower pixel addresses break score ties.
      let pixel = firstPixel + u32(useHi);
      atomicMax(&publish_groupPeak, ((code + 1u) << 8u) | (255u - pixel));
    }
  }
  workgroupBarrier();
  if (local != 0u) { return 0u; }
  let zeroCount = atomicLoad(&publish_zeros);
  if (zeroCount > 0u) { atomicAdd(&publish_histogram[shard * publish_MISSING], zeroCount); }
  let cachedCount = atomicLoad(&publish_hotCount);
  if (cachedCount > 0u) { atomicAdd(&publish_histogram[shard * publish_MISSING + hot], cachedCount); }
  return atomicLoad(&publish_groupPeak);
}

fn publish_tilePeak(site: u32, pixel: u32, peak: u32) {
  // The tile's address needs 17 bits. Each half fits a score and address
  // into one atomic word, with zero reserved for an empty half.
  atomicMax(&publish_peaks[site * 2u + (pixel >> 16u)], ((peak >> 8u) << 16u) | (65535u - (pixel & 65535u)));
}
// End score publication

@group(0) @binding(0) var<storage, read> scores: array<u32>;
@group(0) @binding(5) var previous: texture_2d_array<u32>;
@group(0) @binding(6) var<storage, read_write> summary: array<u32>;

@compute @workgroup_size(publish_GROUP_WIDTH, publish_GROUP_HEIGHT)
fn base(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(workgroup_id) group: vec3u,
  @builtin(local_invocation_index) local: u32,
) {
  let x = id.x * 2u;
  let site = publish_batch.firstSite + id.z;
  let inBounds = x < publish_SIZE && id.y < publish_SIZE;
  var lo = publish_MISSING;
  var hi = publish_MISSING;
  if (inBounds) {
    let row = (publish_batch.firstChunkTile + id.z) * publish_TILE_CELLS + id.y * publish_SIZE + x;
    lo = min(publish_MISSING, scores[row]);
    hi = min(publish_MISSING, scores[row + 1u]);
    publish_storePair(id, publish_batch.packLayerOffset, vec2u(publish_SIZE), lo, hi);
  }
  let shard = (group.x + group.y * 7u + site * 11u) % publish_HISTOGRAM_SHARDS;
  let peak = publish_statistics(shard, local, local * 2u, inBounds, lo, hi);
  if (peak > 0u) {
    let localPixel = 255u - (peak & 255u);
    let px = group.x * publish_GROUP_WIDTH * 2u + localPixel % (publish_GROUP_WIDTH * 2u);
    let py = group.y * publish_GROUP_HEIGHT + localPixel / (publish_GROUP_WIDTH * 2u);
    publish_tilePeak(site, py * publish_SIZE + px, peak);
  }
}

fn footprint(position: vec2u, layer: u32, dimensions: vec2u, source: vec2u) -> u32 {
  let first = position * source / dimensions;
  let end = (position + 1u) * source / dimensions;
  var best = publish_MISSING;
  for (var y = first.y; y < end.y; y++) {
    for (var x = first.x; x < end.x; x++) {
      let code = textureLoad(previous, vec2i(i32(x), i32(y)), i32(layer), 0).x;
      if (code < publish_MISSING) { best = select(max(best, code), code, best == publish_MISSING); }
    }
  }
  return best;
}

@compute @workgroup_size(publish_GROUP_WIDTH, publish_GROUP_HEIGHT)
fn mip(@builtin(global_invocation_id) id: vec3u) {
  let source = textureDimensions(previous);
  let dimensions = max(vec2u(1u), source / 2u);
  let x = id.x * 2u;
  if (x >= dimensions.x || id.y >= dimensions.y) { return; }
  let lo = footprint(vec2u(x, id.y), id.z, dimensions, source);
  var hi = publish_MISSING;
  if (x + 1u < dimensions.x) { hi = footprint(vec2u(x + 1u, id.y), id.z, dimensions, source); }
  publish_storePair(id, 0u, dimensions, lo, hi);
}

@compute @workgroup_size(256)
fn summarize(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= publish_MISSING) { return; }
  var total = 0u;
  for (var shard = 0u; shard < publish_HISTOGRAM_SHARDS; shard++) {
    total += atomicLoad(&publish_histogram[shard * publish_MISSING + id.x]);
  }
  summary[id.x] = total;
}
