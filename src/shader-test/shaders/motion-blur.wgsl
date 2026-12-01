struct Motion {
  currentToPrevious: mat3x3f,
  eyeDelta: vec3f,
  near: f32,
  projectionScale: vec2f,
  _padProj0: f32,
  _padProj1: f32,
  shutterFraction: f32,
  maxTrailPx: f32,
  minTrailPx: f32,
  _padShutter: f32,
}

struct BlurVelocity {
  velocity: vec2f,
  speed: f32,
  skip: bool,
}

struct OrbitBatch {
  colors: array<vec4f, 4>,
}

@group(0) @binding(0) var<uniform> motion: Motion;
@group(0) @binding(1) var sceneMsaa: texture_multisampled_2d<f32>;
@group(0) @binding(2) var sceneDepth: texture_depth_multisampled_2d;
@group(0) @binding(3) var<uniform> p: PostUniforms;
@group(0) @binding(4) var geography: texture_multisampled_2d<f32>;
@group(0) @binding(5) var orbitCoverage0: texture_multisampled_2d<f32>;
@group(0) @binding(6) var sceneResolved: texture_2d<f32>;
@group(0) @binding(7) var orbitCoverage1: texture_multisampled_2d<f32>;
@group(0) @binding(8) var<uniform> orbitColors0: OrbitBatch;
@group(0) @binding(9) var<uniform> orbitColors1: OrbitBatch;

fn blendOrbitBatch(cov: vec4f, colors: array<vec4f, 4>) -> vec4f {
  var result = vec4f(0.);
  for (var i = 0; i < 4; i++) {
    let a = colors[i].a * cov[i];
    if (a > .0005) {
      result = vec4f(colors[i].rgb * a, a) + result * (1. - a);
    }
  }
  return result;
}

fn roundOrbitColor(value: vec4f) -> vec4f {
  // Match the conversion performed by the former rgba16float render target.
  return vec4f(unpack2x16float(pack2x16float(value.xy)), unpack2x16float(pack2x16float(value.zw)));
}

fn loadOrbitSample(pixel: vec2i, k: i32) -> vec4f {
  if (p.hasOrbits <= .5) { return vec4f(0.); }
  let cov0 = textureLoad(orbitCoverage0, pixel, k);
  let cov1 = textureLoad(orbitCoverage1, pixel, k);
  var background = vec4f(0.);
  if (any(cov0 > vec4f(0.))) {
    background = roundOrbitColor(blendOrbitBatch(cov0, orbitColors0.colors));
  }
  if (any(cov1 > vec4f(0.))) {
    let foreground = blendOrbitBatch(cov1, orbitColors1.colors);
    return roundOrbitColor(foreground + background * (1. - foreground.a));
  }
  return background;
}

// Composite placed world markers into linear HDR taps so they blur along the
// planet's exact 3D velocity with full depth-aware silhouette protection.
fn sampleWorldSample(pixel: vec2i, k: i32, dk: f32, anyMarker: bool) -> vec4f {
  let s = textureLoad(sceneMsaa, pixel, k);
  if (!anyMarker || dk <= 0.) { return s; }
  let geo = decodeGeo(textureLoad(geography, pixel, k));
  return evalWorldMarkerSample(
    s, geo, p.selEarth, p.selMoon, p.selMars,
    p.earthMorph, p.exposure, p.pixelRatio, p.hdr > .5,
  );
}

fn nearSelectedMarker(pixel: vec2i) -> bool {
  let geo = decodeGeo(textureLoad(geography, pixel, 0));
  if (!geo.valid) { return true; }
  let sel = markerForBody(geo.bodyId, p.selEarth, p.selMoon, p.selMars);
  if (sel.opacity <= .005) { return false; }
  let bodyMorph = select(1., p.earthMorph, geo.bodyId == 0);
  // Marker radius (16 px) + max blur trail span (20 px) + safety margin.
  return length(worldTangent(geo.uv, sel.uv, bodyMorph, sel.unitsPerPixel)) <= 42.;
}

fn computeBlurVelocity(uv: vec2f, dk: f32, size: vec2f) -> BlurVelocity {
  let ndc = uv * vec2f(2., -2.) + vec2f(-1., 1.);
  let ray = vec3f(ndc * motion.projectionScale, -1.);
  // Reverse-Z stores near / viewDistance. Divide the transformed position by
  // that distance before projecting. Clear sky is at infinity and only rotates.
  let previous = motion.currentToPrevious * ray + motion.eyeDelta * (dk / motion.near);
  if (previous.z >= -0.0001) { return BlurVelocity(vec2f(0.), 0., true); }
  let previousNdc = previous.xy / (-previous.z * motion.projectionScale);
  var velocity = (previousNdc - ndc) * vec2f(.5, -.5) * size * motion.shutterFraction;
  let speed = length(velocity);
  if (speed < motion.minTrailPx) { return BlurVelocity(vec2f(0.), 0., true); }
  let clampedSpeed = min(speed, motion.maxTrailPx);
  velocity *= clampedSpeed / speed;
  return BlurVelocity(velocity, clampedSpeed, false);
}

fn blurUniformResolved(
  pixel: vec2i, dk: f32, uv: vec2f, pos: vec2f, size: vec2f,
) -> vec4f {
  let color = textureLoad(sceneResolved, pixel, 0);
  let blur = computeBlurVelocity(uv, dk, size);
  if (blur.skip) { return color; }
  let velocity = blur.velocity;
  // Short drag trails (<= 7 px) are well sampled with 4 taps; reserve 8 taps for fast whips.
  let halfTaps = select(2, 4, blur.speed > 7.);
  let invSpan = 1. / f32(halfTaps * 2);

  let isSolid = dk > 0.;
  var sum = color;
  var weights = 1.;
  for (var tap = -halfTaps; tap <= halfTaps; tap++) {
    if (tap == 0) { continue; }
    let offset = f32(tap) * invSpan;
    let q = vec2i(floor(pos + velocity * offset));
    if (any(q < vec2i(0)) || any(q >= vec2i(size))) { continue; }
    let dq0 = textureLoad(sceneDepth, q, 0);
    if ((dq0 > 0.) != isSolid) { continue; }
    let dq3 = textureLoad(sceneDepth, q, 3);
    if ((dq3 > 0.) != isSolid) { continue; }
    var dqMax = max(dq0, dq3);
    var dqMin = min(dq0, dq3);
    // Only load the remaining two MSAA depth samples when solid diagonal samples diverge.
    if (isSolid && dqMax - dqMin > .005 * dqMax) {
      let dq1 = textureLoad(sceneDepth, q, 1);
      let dq2 = textureLoad(sceneDepth, q, 2);
      if ((dq1 > 0.) != isSolid || (dq2 > 0.) != isSolid) { continue; }
      dqMax = max(dqMax, max(dq1, dq2));
      dqMin = min(dqMin, min(dq1, dq2));
    }
    var weight = 1. - abs(offset);
    if (isSolid) {
      if (dqMax - dqMin > .035 * dqMax) { continue; }
      let separation = abs(dqMax - dk) / max(dqMax, dk);
      weight *= 1. - smoothstep(.025, .12, separation);
    }
    if (weight <= 1e-4) { continue; }
    sum += textureLoad(sceneResolved, q, 0) * weight;
    weights += weight;
  }
  return sum / weights;
}

fn blurSample(
  pixel: vec2i, k: i32, dk: f32, uv: vec2f, pos: vec2f, size: vec2f, anyMarker: bool,
) -> vec4f {
  let color = sampleWorldSample(pixel, k, dk, anyMarker);
  let blur = computeBlurVelocity(uv, dk, size);
  if (blur.skip) { return color; }
  let velocity = blur.velocity;

  var sum = color;
  var weights = 1.;
  for (var tap = -4; tap <= 4; tap++) {
    if (tap == 0) { continue; }
    let offset = f32(tap) / 8.;
    let q = vec2i(floor(pos + velocity * offset));
    if (any(q < vec2i(0)) || any(q >= vec2i(size))) { continue; }
    let dq = textureLoad(sceneDepth, q, k);
    if ((dk > 0.) != (dq > 0.)) { continue; }
    var weight = 1. - abs(offset);
    if (dk > 0.) {
      let separation = abs(dq - dk) / max(dq, dk);
      weight *= 1. - smoothstep(.025, .12, separation);
    }
    if (weight <= 1e-4) { continue; }
    sum += sampleWorldSample(q, k, dq, anyMarker) * weight;
    weights += weight;
  }
  return sum / weights;
}

@fragment fn blurFragment(input: ScreenVertex) -> @location(0) vec4f {
  // Unified per-sample 4x MSAA motion blur + world markers + crisp depth-tested orbits.
  // Evaluating one consistent per-sample kernel regardless of orbit coverage guarantees zero
  // discontinuity when an orbit edge enters a pixel or transitions between partial and full
  // sample visibility, and exact per-sample marker ownership via sample-aligned 4x MSAA geography.
  let size = vec2f(textureDimensions(sceneMsaa));
  let pixel = vec2i(input.position.xy);
  let anyMarker = p.selEarth.opacity > .005 || p.selMoon.opacity > .005 || p.selMars.opacity > .005;
  let hasOrbits = p.hasOrbits > .5;
  let d = array<f32, 4>(
    textureLoad(sceneDepth, pixel, 0),
    textureLoad(sceneDepth, pixel, 1),
    textureLoad(sceneDepth, pixel, 2),
    textureLoad(sceneDepth, pixel, 3),
  );
  let dMax = max(max(d[0], d[1]), max(d[2], d[3]));
  let dMin = min(min(d[0], d[1]), min(d[2], d[3]));
  let covCount = select(0u, 1u, d[0] > 0.) + select(0u, 1u, d[1] > 0.)
    + select(0u, 1u, d[2] > 0.) + select(0u, 1u, d[3] > 0.);
  let isMixed = covCount != 0u && dMax - dMin > .035 * dMax;

  // Fast 1x resolved path for uniform open-sky and uniform-depth interior pixels that have no
  // nearby selected marker and uniform (or absent) orbit coverage across all 4 MSAA samples.
  let uniformDepth = covCount == 0u || (covCount == 4u && dMax - dMin <= .005 * dMax);
  if (!isMixed && uniformDepth) {
    let needsMarker = covCount == 4u && anyMarker && nearSelectedMarker(pixel);
    if (!needsMarker) {
      var o0 = vec4f(0.);
      var uniformOrbit = true;
      if (hasOrbits) {
        o0 = loadOrbitSample(pixel, 0);
        let o1 = loadOrbitSample(pixel, 1);
        let o2 = loadOrbitSample(pixel, 2);
        let o3 = loadOrbitSample(pixel, 3);
        let oMin = min(min(o0, o1), min(o2, o3));
        let oMax = max(max(o0, o1), max(o2, o3));
        uniformOrbit = all(oMax - oMin <= vec4f(1e-4));
      }
      if (uniformOrbit) {
        let bk = blurUniformResolved(pixel, dMax, input.uv, input.position.xy, size);
        return vec4f(o0.rgb + bk.rgb * (1. - o0.a), o0.a + bk.a * (1. - o0.a));
      }
    }
  }

  var outSum = vec4f(0.);
  for (var k = 0; k < 4; k++) {
    var bk: vec4f;
    if (isMixed) {
      bk = sampleWorldSample(pixel, k, d[k], anyMarker);
    } else {
      bk = blurSample(pixel, k, d[k], input.uv, input.position.xy, size, anyMarker);
    }
    let ok = loadOrbitSample(pixel, k);
    outSum += vec4f(ok.rgb + bk.rgb * (1. - ok.a), ok.a + bk.a * (1. - ok.a));
  }
  return outSum * .25;
}

@fragment fn staticResolveFragment(input: ScreenVertex) -> @location(0) vec4f {
  // Exact zero-velocity counterpart to blurFragment: evaluates per-sample selected world markers
  // on each MSAA sample's own color, composites foreground orbits over markers, and resolves.
  let pixel = vec2i(input.position.xy);
  let bakeMarkers = p.bakeMarkers > .5;
  let anyMarker = bakeMarkers && (p.selEarth.opacity > .005 || p.selMoon.opacity > .005 || p.selMars.opacity > .005);
  var outSum = vec4f(0.);
  for (var k = 0; k < 4; k++) {
    let dk = textureLoad(sceneDepth, pixel, k);
    let bk = sampleWorldSample(pixel, k, dk, anyMarker);
    let ok = loadOrbitSample(pixel, k);
    outSum += vec4f(ok.rgb + bk.rgb * (1. - ok.a), ok.a + bk.a * (1. - ok.a));
  }
  return outSum * .25;
}
