@group(0) @binding(0) var sceneDepth: texture_depth_multisampled_2d;

struct OrbitVertex {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) startPx: vec2f,
  @location(1) @interpolate(flat) startDepth: f32,
  @location(2) @interpolate(flat) halfWidthPx: f32,
  @location(3) @interpolate(flat) endPx: vec2f,
  @location(4) @interpolate(flat) endDepth: f32,
}

@vertex fn orbitVertex(
  @location(0) position: vec4f,
  @location(1) segA: vec4f,
  @location(2) segB: vec4f,
) -> OrbitVertex {
  return OrbitVertex(position, segA.xy, segA.z, segA.w, segB.xy, segB.z);
}

@fragment fn orbitCoverageFragment(input: OrbitVertex) -> @location(0) vec4f {
  // Analytically clip each segment to its exact reverse-Z depth-visible sub-interval [t0, t1]
  // against all 4 MSAA scene depth samples and average into a 1x coverage mask.
  let basePx = floor(input.position.xy);
  let pixel = vec2i(basePx);
  let destCenter = basePx + vec2f(.5);
  let a = input.startPx;
  let b = input.endPx;
  let zA = input.startDepth;
  let zB = input.endDepth;
  let dz = zB - zA;
  let ab = b - a;
  let abLenSq = dot(ab, ab);
  let tUnclamped = select(0., dot(destCenter - a, ab) / abLenSq, abLenSq > 1e-12);
  let midDist = length(destCenter - (a + b) * .5);
  var covSum = 0.;
  for (var s = 0; s < 4; s++) {
    let occ = textureLoad(sceneDepth, pixel, s);
    let visA = zA > occ;
    let visB = zB > occ;
    if (!visA && !visB) { continue; }
    var t0 = 0.;
    var t1 = 1.;
    if (visA != visB) {
      let tCut = select(select(1., 0., visA), clamp((occ - zA) / dz, 0., 1.), abs(dz) > 0.);
      if (visA) { t1 = tCut; } else { t0 = tCut; }
    }
    let dist = select(length(destCenter - (a + ab * clamp(tUnclamped, t0, t1))), midDist, abLenSq <= 1e-12);
    covSum += clamp(input.halfWidthPx + .5 - dist, 0., 1.);
  }
  let cov = covSum * .25;
  if (cov <= .002) { discard; }
  return vec4f(cov);
}
