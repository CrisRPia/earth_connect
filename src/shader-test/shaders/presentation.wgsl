@group(0) @binding(0) var<uniform> p: PostUniforms;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var geography: texture_2d<f32>;
@group(0) @binding(4) var sceneLinear: texture_2d<f32>;
@group(0) @binding(5) var bloomTex: texture_2d<f32>;

fn sampleLuma(uv: vec2f) -> f32 {
  let s = textureSampleLevel(source, linearSampler, clamp(uv, vec2f(.001), vec2f(.999)), 0.);
  let rgb = s.rgb / max(s.a, .0001);
  return dot(rgb, vec3f(.2126, .7152, .0722));
}

fn localLuma(screenUv: vec2f) -> f32 {
  let step = 6. * p.pixelRatio / max(p.outSizePx, vec2f(1.));
  var sum = sampleLuma(screenUv);
  sum += sampleLuma(screenUv + vec2f(step.x, 0.));
  sum += sampleLuma(screenUv - vec2f(step.x, 0.));
  sum += sampleLuma(screenUv + vec2f(0., step.y));
  sum += sampleLuma(screenUv - vec2f(0., step.y));
  sum += sampleLuma(screenUv + vec2f(step.x, step.y) * .707);
  sum += sampleLuma(screenUv + vec2f(-step.x, step.y) * .707);
  sum += sampleLuma(screenUv + vec2f(step.x, -step.y) * .707);
  sum += sampleLuma(screenUv - vec2f(step.x, step.y) * .707);
  return sum / 9.;
}

fn sampleNearReticle(geo: DecodedGeo, hasSel: bool, hasHover: bool, hoverBody: i32, hoverUv: vec2f) -> bool {
  if (!geo.valid) { return false; }
  let bodyMorph = select(1., p.earthMorph, geo.bodyId == 0);
  if (hasSel) {
    let sel = markerForBody(geo.bodyId, p.selEarth, p.selMoon, p.selMars);
    if (sel.opacity > .005 && length(worldTangent(geo.uv, sel.uv, bodyMorph, sel.unitsPerPixel)) <= 16.) { return true; }
  }
  if (hasHover && geo.bodyId == hoverBody) {
    if (length(worldTangent(geo.uv, hoverUv, bodyMorph, p.hover.unitsPerPixel)) <= 16.) { return true; }
  }
  return false;
}

fn evalSampleReticle(
  s: vec4f, bg: f32, geo: DecodedGeo, hasSel: bool, hasHover: bool, hoverBody: i32, hoverUv: vec2f, aa: f32, hdr: bool,
) -> vec4f {
  if (!geo.valid || s.a <= .0001) { return s; }
  let bodyMorph = select(1., p.earthMorph, geo.bodyId == 0);
  let sel = markerForBody(geo.bodyId, p.selEarth, p.selMoon, p.selMars);
  let useSel = hasSel && sel.opacity > .005;
  let useHover = hasHover && geo.bodyId == hoverBody;
  if (!useSel && !useHover) { return s; }
  var c = s.rgb / s.a;
  if (useSel) {
    let tSel = worldTangent(geo.uv, sel.uv, bodyMorph, sel.unitsPerPixel);
    c = applyPrecisionReticle(c, bg, tSel, length(tSel), aa, sel.opacity, hdr);
  }
  if (useHover) {
    let tHov = worldTangent(geo.uv, hoverUv, bodyMorph, p.hover.unitsPerPixel);
    c = applyPrecisionReticle(c, bg, tHov, length(tHov), aa, 1., hdr);
  }
  return vec4f(c * s.a, s.a);
}

fn loadLinearSample(samplePx: vec2i, geo: DecodedGeo, bakedSel: bool, hdr: bool) -> vec4f {
  var s = textureLoad(sceneLinear, samplePx, 0);
  if (bakedSel) {
    s = evalWorldMarkerSample(s, geo, p.selEarth, p.selMoon, p.selMars, p.earthMorph, p.exposure, p.pixelRatio, hdr);
  }
  return s;
}

fn finishLinear(s: vec4f, uv: vec2f) -> vec3f {
  let hdr = p.hdr > .5;
  let bloomRgb = select(vec3f(0.), textureSampleLevel(bloomTex, linearSampler, uv, 0.).rgb, hdr);
  return finishSceneColor(s, bloomRgb, p.bloomGlow, p.exposure, hdr);
}

@fragment fn presentFragment(input: ScreenVertex) -> @location(0) vec4f {
  let scene = textureSampleLevel(source, linearSampler, input.uv, 0.);
  let bakedSel = p.bakedMode > .5;
  let isMotion = p.bakedMode > 1.5;
  let hasSel = !bakedSel && (p.selEarth.opacity > .005 || p.selMoon.opacity > .005 || p.selMars.opacity > .005);
  let hasHover = p.hover.opacity > .5;
  if (!hasSel && !hasHover) { return scene; }
  // Hover reticles have a hard 16 CSS px tangent-space cutoff; skip geography loads
  // outside a generous 36 CSS px screen-space radius around the cursor when no unbaked selection exists.
  if (!hasSel && p.hasHoverScreen > .5 && length(input.position.xy - p.hoverScreenPx) > 36. * max(p.pixelRatio, 1.)) {
    return scene;
  }
  let pixel = vec2i(input.position.xy);
  let geoSize = vec2i(textureDimensions(geography));
  let outSize = vec2i(round(p.outSizePx));
  let sameRes = geoSize.x == outSize.x && geoSize.y == outSize.y;
  let samplePx = select(
    clamp(vec2i(floor(input.uv * vec2f(geoSize))), vec2i(0), geoSize - vec2i(1)),
    clamp(pixel, vec2i(0), geoSize - vec2i(1)),
    sameRes,
  );
  let geo = decodeGeo(textureLoad(geography, samplePx, 0));
  if (!geo.valid) { return scene; }
  let hoverBody = i32(round(p.hoverBody));
  var hoverUv = p.hover.uv;
  if (hasHover && p.hasHoverScreen > .5) {
    let cursorPx = select(
      clamp(vec2i(floor((p.hoverScreenPx / max(p.outSizePx, vec2f(1.))) * vec2f(geoSize))), vec2i(0), geoSize - vec2i(1)),
      clamp(vec2i(p.hoverScreenPx), vec2i(0), geoSize - vec2i(1)),
      sameRes,
    );
    let cursorGeo = decodeGeo(textureLoad(geography, cursorPx, 0));
    if (cursorGeo.valid && cursorGeo.bodyId == hoverBody) {
      hoverUv = cursorGeo.uv;
    }
  }
  if (!sampleNearReticle(geo, hasSel, hasHover, hoverBody, hoverUv)) { return scene; }
  let aa = clamp(.65 / max(p.pixelRatio, 1.), .15, .75);
  let displayOnlyHover = p.displayOnlyHover > .5;
  if (displayOnlyHover) {
    let base = scene.rgb / max(scene.a, .0001);
    let bg = localLuma(input.uv);
    let sBase = vec4f(base, 1.);
    let h = evalSampleReticle(sBase, bg, geo, hasSel, hasHover, hoverBody, hoverUv, aa, false);
    if (all(h == sBase)) { return scene; }
    return vec4f(h.rgb * scene.a, scene.a);
  }
  let hdr = p.hdr > .5;
  let plain = loadLinearSample(samplePx, geo, bakedSel, hdr);
  if (plain.a <= .0001) { return scene; }
  let bg = localLuma(input.uv);
  let hovered = evalSampleReticle(plain, bg, geo, hasSel, hasHover, hoverBody, hoverUv, aa, hdr);
  if (all(hovered == plain)) { return scene; }
  let hoverCol = finishLinear(hovered, input.uv);
  let direct = !isMotion && p.hasOrbits < .5 && sameRes;
  if (direct) { return vec4f(hoverCol * scene.a, scene.a); }
  let base = scene.rgb / max(scene.a, .0001);
  let plainCol = finishLinear(plain, input.uv);
  let outCol = clamp(base + (hoverCol - plainCol), vec3f(0.), vec3f(1.));
  return vec4f(outCol * scene.a, scene.a);
}
