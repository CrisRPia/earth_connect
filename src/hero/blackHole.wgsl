// Pre-bloom HDR Schwarzschild gravitational lensing & Interstellar-esque event horizon shader.
// Runs on the resolved rgba16float HDR scene before bloom so stretched starlight and the
// razor-thin critical photon ring naturally acquire true HDR optical bloom.

struct HoleGeometry {
  center: vec2f, // viewport UV (0..1)
  rh: f32,       // event horizon radius in viewport-height units
  aspect: f32,   // viewport aspect ratio (width / height)
}

struct LensParams {
  timeSeconds: f32,
  scrollProgress: f32,
  lensStrength: f32,
  ringIntensity: f32,
}

struct CueParams {
  hoverUv: vec2f,     // cursor viewport UV (0..1)
  opacity: f32,       // 0..1 horizon texture visibility (fades out on scroll)
  direction: f32,     // +1 entry (downward), -1 exit (upward)
  hoverStrength: f32, // 0..1 smooth cursor proximity wake
  dpr: f32,           // device pixel ratio for CSS-px crisp strokes
  reducedMotion: f32, // 0/1
  _pad: f32,
}

struct BlackHoleUniform {
  hole: HoleGeometry,
  params: LensParams,
  cue: CueParams,
  viewportHeightPx: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> bh: BlackHoleUniform;
@group(0) @binding(1) var sceneTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;

fn fbm(p: vec2f) -> f32 {
  var v = 0.;
  var amp = .52;
  var q = p;
  for (var i = 0; i < 4; i++) {
    v += amp * valueNoise(q);
    q = mat2x2f(.8, -.6, .6, .8) * q * 2.03 + vec2f(11.7, 6.4);
    amp *= .5;
  }
  return v;
}

fn applyBoundedOffset(u: f32, delta: f32) -> f32 {
  // Exact identity when delta == 0 (zero step across the gravity boundary!),
  // and asymptotically compresses large deflections inside [0.001, 0.999] with zero hard clamp.
  if (delta > 0.) {
    let room = max(.999 - u, 0.);
    return u + room * (delta / (delta + max(room, .06)));
  }
  if (delta < 0.) {
    let room = max(u - .001, 0.);
    let ad = -delta;
    return u - room * (ad / (ad + max(room, .06)));
  }
  return u;
}

fn sampleLensedScene(uv: vec2f, offset: vec2f) -> vec3f {
  let boundedUv = vec2f(applyBoundedOffset(uv.x, offset.x), applyBoundedOffset(uv.y, offset.y));
  return textureSampleLevel(sceneTex, linearSampler, boundedUv, 0.).rgb;
}

fn sdSegment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
  let pa = p - a;
  let ba = b - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0., 1.);
  return length(pa - ba * h);
}

// GSAP-style single-cell envelope: snappy power3.out attack (0..0.24), silky exponential release (0.24..1),
// with physical downward dip lagging slightly behind brightness so each cell conveys downward momentum.
fn cueCellEnvelope(localT: f32) -> vec3f {
  if (localT <= 0. || localT >= 1.) {
    return vec3f(0., 0., 1.);
  }
  let attack = .24;
  var glow = 0.;
  if (localT < attack) {
    let u = localT / attack;
    glow = 1. - pow(1. - u, 3.);
  } else {
    let u = (localT - attack) / (1. - attack);
    glow = pow(1. - u, 2.6);
  }
  let dipPeak = .34;
  var dip = 0.;
  if (localT < dipPeak) {
    let u = localT / dipPeak;
    dip = 1. - pow(1. - u, 2.4);
  } else {
    let u = (localT - dipPeak) / (1. - dipPeak);
    dip = pow(1. - u, 2.1);
  }
  return vec3f(glow, dip, 1. + glow * .11);
}

// Dense staggered double-nested hex-chevron texture etched inside the peeking event horizon void.
// Uses analytical O(1) segment SDF in CSS pixels (12px cell) with GSAP-style Stardust Cascade stagger:
// discrete per-cell row cascade + organic hash jitter, physical 2px downward dip, trailing inner echo, and rest beat.
fn evalHorizonCue(uv: vec2f, dr: f32) -> vec3f {
  let cueOp = bh.cue.opacity;
  if (cueOp <= .001 || dr >= .002) {
    return vec3f(0.);
  }

  let dpr = max(bh.cue.dpr, .5);
  let pxH = bh.viewportHeightPx / dpr;
  let aspect = bh.hole.aspect;
  let pxW = pxH * aspect;
  let depthPx = -dr * pxH;
  if (depthPx <= 1.8) {
    return vec3f(0.);
  }

  let dirSign = bh.cue.direction;
  let cx = bh.hole.center.x;
  let cy = bh.hole.center.y;
  let rh = bh.hole.rh;
  let xPx = (uv.x - cx) * pxW;
  let yPx = uv.y * pxH;

  let rimMask = smoothstep(2.0, 8.0, depthPx);
  let halfSpanPx = min(pxW * .30, pxH * .36);
  let pxHorizRatio = abs(xPx) / max(halfSpanPx, 1.);
  if (pxHorizRatio >= 1.05) {
    return vec3f(0.);
  }

  // Measure vertical coordinate along travel direction from the horizon apex (0 at apex, + toward viewport edge).
  let isEntry = dirSign > 0.;
  let crestY = select((cy + rh) * pxH, (cy - rh) * pxH, isEntry);
  let yLocal = select(crestY - yPx, yPx - crestY, isEntry);
  let capH = max(select(crestY, pxH - crestY, isEntry), 28.);

  let cell = 12.0;
  let colStep = cell * 1.15;
  let rowStep = cell * .82;
  let gridY = yLocal - 2.0;
  let baseRow = floor(gridY / rowStep);
  let aaPx = .55 / max(dpr, 1.);
  let cycleT = fract(bh.params.timeSeconds / 3.4);
  let activeDur = .36;
  let reduced = bh.cue.reducedMotion > .5;
  let hoverLift = 1. + bh.cue.hoverStrength * .10;

  var bestIntensity = 0.;
  // Evaluate own row and the row directly above so cells dipping up to 3px downward never clip cell bounds.
  for (var drRow = -1; drRow <= 0; drRow++) {
    let r = baseRow + f32(drRow);
    let rowParity = abs(r - 2. * floor(r * .5));
    let xShifted = xPx - rowParity * (colStep * .5);
    let c = floor(xShifted / colStep + .5);

    let cellX = c * colStep + rowParity * (colStep * .5);
    let cellY = (r + .5) * rowStep;
    let localX = xPx - cellX;
    let localY = gridY - cellY;

    let cellHorizRatio = abs(cellX) / max(halfSpanPx, 1.);
    let cellHorizMask = pow(max(0., 1. - cellHorizRatio), 1.15);
    let cellMask = rimMask * cellHorizMask;

    let rn = clamp((cellY + 2.0) / capH, 0., 1.);
    let jitter = hash21(vec2f(c + 37.5, r + 19.3)) * .22;
    let delay = rn * .28 + min(cellHorizRatio, 1.) * .06 + jitter;

    var outerEnv = vec3f(.28 + jitter * .75, 0., 1.);
    var innerEnv = vec3f(.26 + jitter * .75, 0., 1.);
    if (!reduced) {
      outerEnv = cueCellEnvelope((cycleT - delay) / activeDur);
      innerEnv = cueCellEnvelope((cycleT - delay - .025) / activeDur);
    }

    let outerDip = outerEnv.y * 2.0;
    let innerDip = innerEnv.y * 2.0;

    let hw = colStep * .34 * outerEnv.z;
    let hh = rowStep * .28 * outerEnv.z;
    let qOuter = vec2f(abs(localX), localY - 1.0 - outerDip);
    let dOuter = sdSegment(qOuter, vec2f(0., hh), vec2f(hw, -hh));

    let hw2 = colStep * .34 * .58 * innerEnv.z;
    let hh2 = rowStep * .28 * .58 * innerEnv.z;
    let innerY = -1.15 * (rowStep * .28 * innerEnv.z);
    let qInner = vec2f(abs(localX), localY - 1.0 - innerDip);
    let dInner = sdSegment(qInner, vec2f(0., innerY + hh2), vec2f(hw2, innerY - hh2));

    let outerCov = 1. - smoothstep(.70 - aaPx, .70 + aaPx, dOuter);
    let innerCov = 1. - smoothstep(.48 - aaPx, .48 + aaPx, dInner);

    let outerAlpha = clamp((0.24 + outerEnv.x * 0.88) * cellMask * 0.82 * hoverLift * cueOp, 0., 1.);
    let innerAlpha = clamp((0.20 + innerEnv.x * 0.88) * cellMask * 0.82 * 0.56 * hoverLift * cueOp, 0., 1.);

    bestIntensity = max(bestIntensity, max(outerCov * outerAlpha, innerCov * innerAlpha));
  }

  if (bestIntensity <= .001) {
    return vec3f(0.);
  }

  // Convert calibrated obsidian champagne sRGB intensity into linear HDR light.
  let srgb = vec3f(.975, .855, .645) * bestIntensity;
  return pow(max(srgb, vec3f(0.)), vec3f(2.2));
}

@fragment fn lensFragment(input: ScreenVertex) -> @location(0) vec4f {
  let uv = input.uv;
  let cx = bh.hole.center.x;
  let cy = bh.hole.center.y;
  let rh = bh.hole.rh;
  let aspect = bh.hole.aspect;
  let time = bh.params.timeSeconds;
  let scroll = bh.params.scrollProgress;
  let lensStrength = bh.params.lensStrength;
  let ringIntensity = bh.params.ringIntensity;

  // Aspect-corrected offset from black hole center (units of viewport height).
  let delta = vec2f((uv.x - cx) * aspect, uv.y - cy);
  let r = length(delta);
  let dir = delta / max(r, 1e-5);
  let dr = r - rh;

  // Pure pitch-black event horizon shadow void (#000000) with crisp sub-pixel anti-aliasing.
  let aa = max(1.5 / max(bh.viewportHeightPx, 1.), .0016);
  let outsideMask = smoothstep(-aa, aa * 1.35, dr);
  let voidColor = evalHorizonCue(uv, dr);

  if (outsideMask <= .0005) {
    return vec4f(voidColor, 1.);
  }

  // Smooth gravitational influence zone outside the event horizon.
  // Tighter at scroll=0 so bottom-right CTA stays level; expands gently on horizon hover.
  let reach = mix(.33, .54, smoothstep(0., .35, scroll)) + bh.cue.hoverStrength * .07;
  let prox = smoothstep(reach, 0., dr);

  // Fast path outside the gravity well: zero extra texture samples, pixel-exact passthrough.
  if (prox <= .0001) {
    return textureSampleLevel(sceneTex, linearSampler, uv, 0.);
  }

  // Schwarzschild / Einstein-ring radial deflection: background light near the horizon
  // bends outward around the shadow, forming curved Einstein arcs along the unseen limb.
  let soften = .052;
  let baseCurve = (1. / (max(dr, 0.) + soften)) - (1. / (reach + soften));
  let deflect = baseCurve * .027 * prox * lensStrength;

  // Subtle tangential frame-dragging shear right next to the photon sphere (Kerr spin cue).
  let tang = vec2f(-dir.y, dir.x);
  let frameDrag = exp(-max(dr, 0.) / .075) * .014 * lensStrength * prox;

  let toUv = vec2f(1. / max(aspect, .001), 1.);
  // Subtle gravitational chromatic dispersion right near the critical curve.
  // Skip the separate R/B taps once chromatic separation drops below ~0.08 px.
  let chroma = .032 * exp(-max(dr, 0.) / .12) * prox;
  let offG = -(dir * deflect + tang * frameDrag) * toUv;
  var color: vec3f;
  if (deflect * chroma * bh.viewportHeightPx > .08) {
    let offR = -(dir * (deflect * (1. + chroma)) + tang * frameDrag) * toUv;
    let offB = -(dir * (deflect * (1. - chroma)) + tang * frameDrag) * toUv;
    color = vec3f(
      sampleLensedScene(uv, offR).r,
      sampleLensedScene(uv, offG).g,
      sampleLensedScene(uv, offB).b,
    );
  } else {
    color = sampleLensedScene(uv, offG);
  }

  // Subtle gravitational lensing magnification right outside the critical photon sphere
  // (Einstein ring brightening of background stars & Milky Way dust!).
  if (dr < .42) {
    let einsteinBoost = exp(-max(dr, 0.) / .068) * .42 * lensStrength * prox;
    color *= 1. + einsteinBoost;
  }

  // Subtle gravitational dimming right before the absolute event horizon cliff (photon capture).
  if (dr < .015) {
    let captureShadow = smoothstep(0., .014, dr);
    color *= mix(.12, 1., captureShadow);
  }

  // ---------- Interstellar-esque Border: Razor-thin HDR Photon Ring & Accretion Rim ----------
  // Gate polar trig and multi-octave FBM strictly to the bands where each emission term is non-zero.
  if (dr < .36) {
    let angle = atan2(dir.y, dir.x);
    // Relativistic Doppler beaming: slightly brighter warm-gold along the upper-left arc (facing Mars),
    // softer champagne-ivory along the opposite limb.
    let doppler = .80 + .28 * cos(angle + 2.25);

    // Polar relativistic accretion wisps swirling slowly around the horizon rim.
    let logR = log(max(dr, .0006) + .010);
    let swirlNoise = fbm(vec2f(angle * 4.8 + time * .14, logR * 4.4 - time * .06));

    // 1. Razor-sharp Interstellar critical photon ring (fine incandescent hairline feeding HDR bloom).
    let photonCore = select(
      0.,
      exp(-pow(max(dr - .0018, 0.) / .0036, 1.5)) * smoothstep(-.0015, .0018, dr),
      dr < .04,
    );
    // 2. Inner lensed accretion halo (delicate swirling golden-amber relativistic filaments hugging the border).
    var innerCorona = 0.;
    if (dr < .16) {
      let fineStreak = fbm(vec2f(angle * 14.0 + time * .24, logR * 8.5));
      let wispMask = (.42 + .58 * swirlNoise) * (.62 + .38 * fineStreak);
      innerCorona = exp(-max(dr, 0.) / .022) * wispMask;
    }
    // 3. Subtle extended gravitational sheen (whispers along bottom center at scroll=0 as a diegetic scroll cue).
    let outerGlow = exp(-max(dr, 0.) / .082) * (.38 + .62 * swirlNoise) * smoothstep(.36, .28, dr);

    let ringColorCore = vec3f(1.65, 1.38, 1.00);
    let ringColorAmber = vec3f(1.24, .66, .26);
    let ringColorMist = vec3f(.86, .56, .34);

    let ringEmission =
      (ringColorCore * (photonCore * 1.95) +
        ringColorAmber * (innerCorona * .44) +
        ringColorMist * (outerGlow * .11)) *
      doppler *
      ringIntensity *
      prox;

    color += ringEmission;
  }

  // Smoothly transition into the pure pitch-black event horizon interior.
  let finalRgb = mix(voidColor, color, outsideMask);
  return vec4f(finalRgb, 1.);
}
