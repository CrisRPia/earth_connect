// WebGPU compute BC7 Mode 6 encoder (7-bit RGBA endpoints + unique P-bit, 4-bit indices).
// Encodes raw 0..255 RGBA channel bytes from an `rgba8unorm` view (works identically for both
// `bc7-rgba-unorm-srgb` from sRGB bytes and `bc7-rgba-unorm` from linear bytes, preserving
// alpha masks such as Earth 500m tile water/land masks in [128..255]).
//
// Register-lean layout: pixels are kept packed as `array<u32, 16>` (64 B instead of 256 B) and
// Mode 6 bitfields are packed directly into `w0..w3` without a separate `indices[16]` array or
// function-pointer bitwriter, preventing scratch-memory register spills on integrated GPUs.

struct Bc7Params {
  width: u32,
  height: u32,
  blocksX: u32,
  blocksY: u32,
  rowStrideBlocks: u32,
  outOffsetBlocks: u32,
  startBlockY: u32,
  stripBlocksY: u32,
}

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Bc7Params;
@group(0) @binding(2) var<storage, read_write> outBlocks: array<vec4u>;

override IS_GRAYSCALE: bool = false;

fn packEndpoints(u0: vec4u, u1: vec4u, hasAlpha: bool) -> vec3u {
  // Mode 6 stores 7-bit RGBA endpoints + 1 unique P-bit per endpoint.
  // When alpha is constant opaque (255), vote P-bits by RGB LSB majority;
  // when alpha varies (e.g. Earth water/land mask), include alpha in the vote.
  let ones0 = (u0.x & 1u) + (u0.y & 1u) + (u0.z & 1u) + select(0u, u0.w & 1u, hasAlpha);
  let ones1 = (u1.x & 1u) + (u1.y & 1u) + (u1.z & 1u) + select(0u, u1.w & 1u, hasAlpha);
  let p0 = select(0u, 1u, ones0 >= 2u);
  let p1 = select(0u, 1u, ones1 >= 2u);
  // Keep water alpha (128) at <= 128 when P-bit is 1 so (a - 0.5) * 2 stays strictly 0.0.
  let r0 = u0.x >> 1u;
  let r1 = u1.x >> 1u;
  let g0 = u0.y >> 1u;
  let g1 = u1.y >> 1u;
  let b0 = u0.z >> 1u;
  let b1 = u1.z >> 1u;
  let a0 = select(u0.w >> 1u, 63u, u0.w == 128u && p0 == 1u);
  let a1 = select(u1.w >> 1u, 63u, u1.w == 128u && p1 == 1u);

  // Direct 128-bit BC7 Mode 6 packing:
  //   w0: mode(7) | r0(7) | r1(7) | g0(7) | g1[3:0](4)
  //   w1: g1[6:4](3) | b0(7) | b1(7) | a0(7) | a1(7) | p0(1)
  //   w2: p1(1) | idx0(3) | idx1..idx7(7*4)
  //   w3: idx8..idx15(8*4)
  let w0 = 0x40u | (r0 << 7u) | (r1 << 14u) | (g0 << 21u) | ((g1 & 0xfu) << 28u);
  let w1 = (g1 >> 4u) | (b0 << 3u) | (b1 << 10u) | (a0 << 17u) | (a1 << 24u) | (p0 << 31u);
  return vec3u(w0, w1, p1);
}

@compute @workgroup_size(8, 8)
fn encodeBc7Mode6(@builtin(global_invocation_id) gid: vec3u) {
  let bx = gid.x;
  let localBy = gid.y;
  let by = params.startBlockY + localBy;
  let maxBy = select(params.blocksY, min(params.blocksY, params.startBlockY + params.stripBlocksY), params.stripBlocksY > 0u);
  if (bx >= params.blocksX || by >= maxBy) {
    return;
  }

  var px: array<u32, 16>;
  var minC = vec4f(255.0);
  var maxC = vec4f(0.0);
  var mean = vec4f(0.0);

  let maxX = params.width - 1u;
  let maxY = params.height - 1u;
  let baseX = bx * 4u;
  let baseY = by * 4u;
  for (var j = 0u; j < 4u; j = j + 1u) {
    let sy = min(baseY + j, maxY);
    for (var i = 0u; i < 4u; i = i + 1u) {
      let sx = min(baseX + i, maxX);
      let raw = textureLoad(srcTex, vec2u(sx, sy), 0);
      px[j * 4u + i] = pack4x8unorm(raw);
      let c = raw * 255.0;
      minC = min(minC, c);
      maxC = max(maxC, c);
      mean = mean + c;
    }
  }
  let outIndex = params.outOffsetBlocks + localBy * params.rowStrideBlocks + bx;
  if (all(maxC == minC)) {
    let color = vec4u(floor(minC + 0.5));
    outBlocks[outIndex] = vec4u(packEndpoints(color, color, minC.w < 254.0), 0u);
    return;
  }

  // For opaque grayscale tiles the RGBA principal axis is (1, 1, 1, 0).
  // Its extremal projections are exactly the per-channel min and max.
  var e0 = floor(minC + 0.5);
  var e1 = floor(maxC + 0.5);
  if (!IS_GRAYSCALE) {
    mean = mean * 0.0625;

    // Principal axis via 3 power iterations on the 4x4 RGBA covariance matrix.
    var cov0 = vec4f(0.0);
    var cov1 = vec4f(0.0);
    var cov2 = vec4f(0.0);
    var cov3 = vec4f(0.0);
    for (var k = 0u; k < 16u; k = k + 1u) {
      let d = unpack4x8unorm(px[k]) * 255.0 - mean;
      cov0 = cov0 + d * d.x;
      cov1 = cov1 + d * d.y;
      cov2 = cov2 + d * d.z;
      cov3 = cov3 + d * d.w;
    }

    var axis = maxC - minC;
    if (dot(axis, axis) < 1e-4) {
      axis = vec4f(1.0, 1.0, 1.0, 0.0);
    } else {
      axis = normalize(axis);
      for (var it = 0u; it < 3u; it = it + 1u) {
        let nxt = vec4f(dot(cov0, axis), dot(cov1, axis), dot(cov2, axis), dot(cov3, axis));
        let len = length(nxt);
        if (len > 1e-5) {
          axis = nxt / len;
        }
      }
    }

    var minT: f32 = 1e9;
    var maxT: f32 = -1e9;
    for (var k = 0u; k < 16u; k = k + 1u) {
      let t = dot(unpack4x8unorm(px[k]) * 255.0 - mean, axis);
      minT = min(minT, t);
      maxT = max(maxT, t);
    }
    e0 = clamp(floor(mean + axis * minT + 0.5), vec4f(0.0), vec4f(255.0));
    e1 = clamp(floor(mean + axis * maxT + 0.5), vec4f(0.0), vec4f(255.0));
  }

  var dir = e1 - e0;
  var dirLen2 = dot(dir, dir);

  // One-step least-squares endpoint refinement in 4D RGBA space.
  if (dirLen2 > 0.5) {
    let invLen2 = 1.0 / dirLen2;
    var sumW: f32 = 0.0;
    var sumW2: f32 = 0.0;
    var sumC = vec4f(0.0);
    var sumWC = vec4f(0.0);
    for (var k = 0u; k < 16u; k = k + 1u) {
      let c = unpack4x8unorm(px[k]) * 255.0;
      let t = clamp(dot(c - e0, dir) * invLen2, 0.0, 1.0);
      let q = floor(t * 15.0 + 0.5) * (1.0 / 15.0);
      sumW = sumW + q;
      sumW2 = sumW2 + q * q;
      sumC = sumC + c;
      sumWC = sumWC + c * q;
    }
    let det = 16.0 * sumW2 - sumW * sumW;
    if (abs(det) > 1e-3) {
      let invDet = 1.0 / det;
      let newE0 = (sumW2 * sumC - sumW * sumWC) * invDet;
      let slope = (16.0 * sumWC - sumW * sumC) * invDet;
      e0 = clamp(floor(newE0 + 0.5), vec4f(0.0), vec4f(255.0));
      e1 = clamp(floor(newE0 + slope + 0.5), vec4f(0.0), vec4f(255.0));
      dir = e1 - e0;
      dirLen2 = dot(dir, dir);
    }
  }

  let invDirLen2 = select(0.0, 1.0 / dirLen2, dirLen2 > 0.5);
  let c0 = unpack4x8unorm(px[0]) * 255.0;
  var idx0 = select(0u, min(15u, u32(floor(clamp(dot(c0 - e0, dir) * invDirLen2, 0.0, 1.0) * 15.0 + 0.5))), dirLen2 > 0.5);

  // Mode 6 anchor rule: index[0] must fit in 3 bits [0..7]. Swap endpoints before emitting indices.
  if (idx0 >= 8u) {
    let tmp = e0;
    e0 = e1;
    e1 = tmp;
    dir = -dir;
    idx0 = 15u - idx0;
  }

  let endpoints = packEndpoints(vec4u(e0), vec4u(e1), (maxC.w - minC.w) > 0.5 || minC.w < 254.0);
  var w2 = endpoints.z | (idx0 << 1u);
  var w3 = 0u;
  if (dirLen2 > 0.5) {
    for (var k = 1u; k < 8u; k = k + 1u) {
      let c = unpack4x8unorm(px[k]) * 255.0;
      let idx = min(15u, u32(floor(clamp(dot(c - e0, dir) * invDirLen2, 0.0, 1.0) * 15.0 + 0.5)));
      w2 = w2 | (idx << (k * 4u));
    }
    for (var k = 8u; k < 16u; k = k + 1u) {
      let c = unpack4x8unorm(px[k]) * 255.0;
      let idx = min(15u, u32(floor(clamp(dot(c - e0, dir) * invDirLen2, 0.0, 1.0) * 15.0 + 0.5)));
      w3 = w3 | (idx << ((k - 8u) * 4u));
    }
  }

  outBlocks[outIndex] = vec4u(endpoints.xy, w2, w3);
}
