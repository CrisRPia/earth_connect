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
@group(0) @binding(1) var sceneResolved: texture_2d<f32>;
@group(0) @binding(2) var sceneDepth: texture_depth_multisampled_2d;
@group(0) @binding(3) var<uniform> p: PostUniforms;
@group(0) @binding(4) var geography: texture_2d<f32>;
@group(0) @binding(5) var orbitCoverage0: texture_2d<f32>;
@group(0) @binding(7) var orbitCoverage1: texture_2d<f32>;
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

fn loadOrbitSample(pixel: vec2i) -> vec4f {
  if (p.hasOrbits <= .5) { return vec4f(0.); }
  let cov0 = textureLoad(orbitCoverage0, pixel, 0);
  let cov1 = textureLoad(orbitCoverage1, pixel, 0);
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
// planet's exact 3D velocity with depth-aware silhouette protection.
fn sampleWorldSample(pixel: vec2i, anyMarker: bool) -> vec4f {
  let s = textureLoad(sceneResolved, pixel, 0);
  if (!anyMarker) { return s; }
  let geo = decodeGeo(textureLoad(geography, pixel, 0));
  if (!geo.valid) { return s; }
  return evalWorldMarkerSample(
    s, geo, p.selEarth, p.selMoon, p.selMars,
    p.earthMorph, p.exposure, p.pixelRatio, p.hdr > .5,
  );
}

fn nearSelectedMarker(pixel: vec2i) -> bool {
  let geo = decodeGeo(textureLoad(geography, pixel, 0));
  if (!geo.valid) { return false; }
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

fn blurResolved(
  pixel: vec2i, dk: f32, uv: vec2f, pos: vec2f, size: vec2f, withMarkers: bool,
) -> vec4f {
  let color = sampleWorldSample(pixel, withMarkers);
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
    sum += sampleWorldSample(q, withMarkers) * weight;
    weights += weight;
  }
  return sum / weights;
}

@fragment fn blurFragment(input: ScreenVertex) -> @location(0) vec4f {
  // Depth-aware 1x camera motion blur over the 4x MSAA-resolved HDR scene, preserving crisp
  // silhouettes via 4-sample depth classification and compositing 1x world markers & orbits.
  let size = vec2f(textureDimensions(sceneResolved));
  let pixel = vec2i(input.position.xy);
  let anyMarker = p.selEarth.opacity > .005 || p.selMoon.opacity > .005 || p.selMars.opacity > .005;
  let d0 = textureLoad(sceneDepth, pixel, 0);
  let d1 = textureLoad(sceneDepth, pixel, 1);
  let d2 = textureLoad(sceneDepth, pixel, 2);
  let d3 = textureLoad(sceneDepth, pixel, 3);
  let dMax = max(max(d0, d1), max(d2, d3));
  let dMin = min(min(d0, d1), min(d2, d3));
  let covCount = select(0u, 1u, d0 > 0.) + select(0u, 1u, d1 > 0.)
    + select(0u, 1u, d2 > 0.) + select(0u, 1u, d3 > 0.);
  let isMixed = covCount != 0u && (covCount != 4u || dMax - dMin > .035 * dMax);

  let needsMarker = covCount > 0u && anyMarker && nearSelectedMarker(pixel);
  var bk: vec4f;
  if (isMixed) {
    bk = sampleWorldSample(pixel, needsMarker);
  } else {
    bk = blurResolved(pixel, dMax, input.uv, input.position.xy, size, needsMarker);
  }
  let ok = loadOrbitSample(pixel);
  return vec4f(ok.rgb + bk.rgb * (1. - ok.a), ok.a + bk.a * (1. - ok.a));
}

@fragment fn staticResolveFragment(input: ScreenVertex) -> @location(0) vec4f {
  // Zero-velocity counterpart to blurFragment: composites selected world markers and foreground
  // orbits onto the 4x MSAA-resolved linear HDR scene without modifying the pristine base scene.
  let pixel = vec2i(input.position.xy);
  let bakeMarkers = p.bakeMarkers > .5;
  let anyMarker = bakeMarkers && (p.selEarth.opacity > .005 || p.selMoon.opacity > .005 || p.selMars.opacity > .005);
  let bk = sampleWorldSample(pixel, anyMarker);
  let ok = loadOrbitSample(pixel);
  return vec4f(ok.rgb + bk.rgb * (1. - ok.a), ok.a + bk.a * (1. - ok.a));
}
