import { useEffect, useRef, useState } from 'react'
import type { TeamMember } from './editorialData.ts'

const VERT_SRC = /* glsl */ `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
  gl_Position = vec4(pos, 0.0, 1.0);
}
`

const FRAG_SRC = /* glsl */ `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uCurrTex;
uniform sampler2D uCurrMask;
uniform sampler2D uPrevTex;
uniform sampler2D uPrevMask;

uniform float uTime;
uniform float uMix;
uniform float uMotion;

uniform vec2 uCurrPull;
uniform vec2 uCurrPivot;

uniform vec2 uPrevPull;
uniform vec2 uPrevPivot;

vec2 rot2(vec2 p, float a) {
  float c = cos(a);
  float s = sin(a);
  return vec2(p.x * c - p.y * s, p.x * s + p.y * c);
}

vec3 sampleWarped(
  sampler2D tex,
  sampler2D maskTex,
  vec2 uv,
  vec2 pullRaw,
  vec2 pivot,
  float t,
  float motion
) {
  if (motion < 0.001) {
    return texture(tex, uv).rgb;
  }

  vec2 pull = normalize(pullRaw);
  vec2 perp = vec2(-pull.y, pull.x);

  // Subtle zero-G tug along the pull axis & gentle lateral float:
  // negative pullTug = astronaut gently pulling away from the gravity sink (stretches tail tighter).
  float pullTug = (sin(t * 0.92) * 0.0115 + sin(t * 0.41 + 1.3) * 0.0045) * motion;
  float latDrift = cos(t * 0.66 + 0.5) * 0.0095 * motion;
  float bodyAngle = sin(t * 0.58 - 0.4) * 0.024 * motion;

  // Approximate the mask at the inverse-shifted UV first so edges never clip when moving.
  vec2 coarseBodyDisp = pull * pullTug + perp * latDrift;
  vec2 maskEst = texture(maskTex, clamp(uv - coarseBodyDisp * 0.5, 0.0, 1.0)).rg;
  float tailW = maskEst.r;
  float hoseW = maskEst.g;

  // Belt-attached flexible prop (Micaela's dangling hoses): lazy pendulum sway lag at the free tips.
  vec2 hoseDisp = vec2(0.0);
  if (hoseW > 0.001) {
    float sway = (sin(t * 1.28 - 0.85) * 0.014 + sin(t * 0.61 + 0.3) * 0.005) * motion;
    hoseDisp = vec2(sway, abs(sway) * 0.18);
  }

  // Upper body rigid displacement (translation + gentle rotation around chest pivot).
  vec2 bodyRotDelta = rot2(uv - pivot, -bodyAngle) - (uv - pivot);
  vec2 bodyDisp = coarseBodyDisp - bodyRotDelta;

  // Coupled elastic deformation:
  // - tailW = 0 (helmet/hands/torso): moves rigidly with bodyDisp.
  // - tailW -> 1 (vanishing tail tip): stays PINNED in space, so body drift elastically
  //   elongates & curves the stretched spaghettified section!
  vec2 disp = bodyDisp * (1.0 - tailW) + hoseDisp * hoseW;

  // Re-sample mask cleanly at the displaced coordinate to lock borders seamlessly.
  vec2 m = texture(maskTex, clamp(uv - disp, 0.0, 1.0)).rg;
  tailW = mix(tailW, m.r, 0.5);

  // Volume-conserving Poisson pinch: when the body pulls AWAY from the gravity sink (-pullTug > 0),
  // the stretched tail narrows slightly perpendicular to the pull axis, relaxing when drifting back.
  float along = dot(uv - pivot, pull);
  float across = dot(uv - pivot, perp);
  float stretchEnv = tailW * (1.0 - tailW * 0.35);
  float pinch = (-pullTug * 5.2) * stretchEnv;

  // Gentle traveling tidal wave flowing down the stretched filaments toward the pinned tip.
  float wavePhase = along * 24.0 - t * 2.65;
  float tidalPerp = sin(wavePhase) * 0.0038 * tailW * tailW * motion;
  float tidalAlong = cos(wavePhase * 0.78 + 0.4) * 0.0020 * tailW * tailW * motion;

  vec2 tailWarp = perp * (across * pinch + tidalPerp) + pull * tidalAlong;
  vec2 srcUv = uv - disp - tailWarp;

  if (srcUv.x < 0.0 || srcUv.x > 1.0 || srcUv.y < 0.0 || srcUv.y > 1.0) {
    return vec3(0.0);
  }
  return texture(tex, srcUv).rgb;
}

void main() {
  vec3 curr = sampleWarped(uCurrTex, uCurrMask, vUv, uCurrPull, uCurrPivot, uTime, uMotion);

  if (uMix >= 0.999) {
    outColor = vec4(curr, 1.0);
    return;
  }

  vec3 prev = sampleWarped(uPrevTex, uPrevMask, vUv, uPrevPull, uPrevPivot, uTime, uMotion);
  float blend = smoothstep(0.0, 1.0, uMix);
  outColor = vec4(mix(prev, curr, blend), 1.0);
}
`

type LoadedSlot = {
  colorTex: WebGLTexture
  maskTex: WebGLTexture
  ready: boolean
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type)
  if (!sh) throw new Error('Could not allocate WebGL2 shader.')
  gl.shaderSource(sh, src)
  gl.compileShader(sh)
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'Shader compile error'
    gl.deleteShader(sh)
    throw new Error(log)
  }
  return sh
}

function createPlaceholderTexture(gl: WebGL2RenderingContext) {
  const tex = gl.createTexture()
  if (!tex) return null
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]))
  return tex
}

function loadImageElement(src: string, priority: 'high' | 'auto' = 'auto'): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.decoding = 'async'
    if (priority === 'high') img.fetchPriority = 'high'
    img.onload = () => {
      if (typeof img.decode === 'function') {
        img.decode().then(
          () => resolve(img),
          () => resolve(img),
        )
      } else {
        resolve(img)
      }
    }
    img.onerror = reject
    img.src = src
  })
}

const CROSSFADE_SEC = 0.34

type CrewPortraitState = {
  currIdx: number
  prevIdx: number
  mix: number
  visible: boolean
  members: readonly TeamMember[]
  needsDraw: boolean
  syncVisibility: (() => void) | null
}

function createPortraitProgram(gl: WebGL2RenderingContext) {
  let prog: WebGLProgram | null = null
  let vao: WebGLVertexArrayObject | null
  let vs: WebGLShader | null = null
  let fs: WebGLShader | null = null
  try {
    vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC)
    fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC)
    prog = gl.createProgram()
    if (!prog) return null
    gl.attachShader(prog, vs)
    gl.attachShader(prog, fs)
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || 'WebGL2 program link failed')
    }
    vao = gl.createVertexArray()
  } catch {
    if (prog) gl.deleteProgram(prog)
    return null
  } finally {
    gl.deleteShader(vs)
    gl.deleteShader(fs)
  }
  const loc = {
    currTex: gl.getUniformLocation(prog, 'uCurrTex'),
    currMask: gl.getUniformLocation(prog, 'uCurrMask'),
    prevTex: gl.getUniformLocation(prog, 'uPrevTex'),
    prevMask: gl.getUniformLocation(prog, 'uPrevMask'),
    time: gl.getUniformLocation(prog, 'uTime'),
    mix: gl.getUniformLocation(prog, 'uMix'),
    motion: gl.getUniformLocation(prog, 'uMotion'),
    currPull: gl.getUniformLocation(prog, 'uCurrPull'),
    currPivot: gl.getUniformLocation(prog, 'uCurrPivot'),
    prevPull: gl.getUniformLocation(prog, 'uPrevPull'),
    prevPivot: gl.getUniformLocation(prog, 'uPrevPivot'),
  }

  gl.useProgram(prog)
  gl.uniform1i(loc.currTex, 0)
  gl.uniform1i(loc.currMask, 1)
  gl.uniform1i(loc.prevTex, 2)
  gl.uniform1i(loc.prevMask, 3)

  return { prog, vao, loc }
}

function createPortraitAnimation(
  gl: WebGL2RenderingContext,
  canvas: HTMLCanvasElement,
  state: CrewPortraitState,
  { prog, vao, loc }: NonNullable<ReturnType<typeof createPortraitProgram>>,
  slots: LoadedSlot[],
) {
  let disposed = false
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
  const syncCanvasSize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const rect = canvas.getBoundingClientRect()
    const w = Math.max(2, Math.round(rect.width * dpr))
    const h = Math.max(2, Math.round(rect.height * dpr))
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
      state.needsDraw = true
    }
  }
  const ro = new ResizeObserver(() => {
    syncCanvasSize()
    syncVisibility()
  })
  ro.observe(canvas)
  syncCanvasSize()

  let rafId = 0
  let lastNow = performance.now() * 0.001
  let elapsed = 0

  const drawCurrent = (reduced: boolean) => {
    const currSlot = slots[state.currIdx]
    const prevSlot = slots[state.prevIdx] ?? currSlot
    const currMember = state.members[state.currIdx]
    const prevMember = state.members[state.prevIdx] ?? currMember
    if (!currSlot || !currMember || !prevSlot || !prevMember) return

    gl.viewport(0, 0, canvas.width, canvas.height)
    gl.useProgram(prog)
    gl.bindVertexArray(vao)

    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, currSlot.colorTex)
    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, currSlot.maskTex)
    gl.activeTexture(gl.TEXTURE2)
    gl.bindTexture(gl.TEXTURE_2D, prevSlot.colorTex)
    gl.activeTexture(gl.TEXTURE3)
    gl.bindTexture(gl.TEXTURE_2D, prevSlot.maskTex)

    gl.uniform1f(loc.time, elapsed)
    gl.uniform1f(loc.mix, state.mix)
    gl.uniform1f(loc.motion, reduced ? 0 : 1)

    gl.uniform2f(loc.currPull, currMember.warp.pullDir[0], currMember.warp.pullDir[1])
    gl.uniform2f(loc.currPivot, currMember.warp.pivot[0], currMember.warp.pivot[1])

    gl.uniform2f(loc.prevPull, prevMember.warp.pullDir[0], prevMember.warp.pullDir[1])
    gl.uniform2f(loc.prevPivot, prevMember.warp.pivot[0], prevMember.warp.pivot[1])

    gl.drawArrays(gl.TRIANGLES, 0, 3)
    state.needsDraw = false
  }

  const renderFrame = (nowMs: number) => {
    rafId = 0
    if (disposed) return
    if (!state.visible) return

    const now = nowMs * 0.001
    const dt = Math.min(0.05, Math.max(0, now - lastNow))
    lastNow = now

    const reduced = reducedMotion.matches
    if (!reduced) elapsed += dt

    if (state.mix < 1) {
      state.mix = reduced ? 1 : Math.min(1, state.mix + dt / CROSSFADE_SEC)
      state.needsDraw = true
    }

    if (!reduced || state.needsDraw) drawCurrent(reduced)
    if (!reduced || state.mix < 1) rafId = requestAnimationFrame(renderFrame)
  }

  const syncVisibility = () => {
    if (disposed) return
    if (!state.visible) {
      if (rafId) {
        cancelAnimationFrame(rafId)
        rafId = 0
      }
      return
    }
    lastNow = performance.now() * 0.001
    if (state.needsDraw) drawCurrent(reducedMotion.matches)
    if (!rafId && (!reducedMotion.matches || state.mix < 1)) {
      rafId = requestAnimationFrame(renderFrame)
    }
  }
  state.syncVisibility = syncVisibility

  return {
    syncVisibility,
    isDisposed: () => disposed,
    stop() {
      disposed = true
      state.syncVisibility = null
      cancelAnimationFrame(rafId)
      ro.disconnect()
    },
  }
}

function deletePortraitSlots(gl: WebGL2RenderingContext, slots: LoadedSlot[]) {
  for (const slot of slots) {
    gl.deleteTexture(slot.colorTex)
    gl.deleteTexture(slot.maskTex)
  }
}

function createPortraitSlots(gl: WebGL2RenderingContext, count: number) {
  const slots: LoadedSlot[] = []
  for (let i = 0; i < count; i++) {
    const colorTex = createPlaceholderTexture(gl)
    const maskTex = createPlaceholderTexture(gl)
    if (!colorTex || !maskTex) {
      gl.deleteTexture(colorTex)
      gl.deleteTexture(maskTex)
      deletePortraitSlots(gl, slots)
      return null
    }
    slots.push({ colorTex, maskTex, ready: false })
  }
  return slots
}

function preloadPortraitTextures(
  gl: WebGL2RenderingContext,
  members: readonly TeamMember[],
  slots: LoadedSlot[],
  state: CrewPortraitState,
  syncVisibility: () => void,
  isDisposed: () => boolean,
) {
  const uploadSlot = (idx: number, priority: 'high' | 'auto') => {
    const member = members[idx]
    const slot = slots[idx]
    if (!member || !slot) return
    void Promise.all([loadImageElement(member.portrait, priority), loadImageElement(member.mask, priority)])
      .then(([colorImg, maskImg]) => {
        if (isDisposed()) return
        gl.bindTexture(gl.TEXTURE_2D, slot.colorTex)
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, colorImg)
        gl.generateMipmap(gl.TEXTURE_2D)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)

        gl.bindTexture(gl.TEXTURE_2D, slot.maskTex)
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, maskImg)

        slot.ready = true
        if (state.currIdx === idx || state.prevIdx === idx) {
          state.needsDraw = true
          syncVisibility()
        }
      })
      .catch(() => {
        // Keep black placeholder on load abort/error
      })
  }

  // Load the initially selected crew member at high priority first, then the remaining 5.
  const initialIdx = state.currIdx
  uploadSlot(initialIdx, 'high')
  for (let i = 0; i < members.length; i++) {
    if (i !== initialIdx) uploadSlot(i, 'auto')
  }
}

function useCrewPortrait(members: readonly TeamMember[], activeIndex: number, visible: boolean) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [fallbackMode, setFallbackMode] = useState(false)

  const stateRef = useRef<CrewPortraitState>({
    currIdx: activeIndex,
    prevIdx: activeIndex,
    mix: 1,
    visible,
    members,
    needsDraw: true,
    syncVisibility: null,
  })

  useEffect(() => {
    stateRef.current.members = members
    stateRef.current.needsDraw = true
    stateRef.current.syncVisibility?.()
  }, [members])

  useEffect(() => {
    stateRef.current.visible = visible
    if (visible) stateRef.current.needsDraw = true
    stateRef.current.syncVisibility?.()
  }, [visible])

  useEffect(() => {
    const st = stateRef.current
    if (st.currIdx !== activeIndex) {
      st.prevIdx = st.currIdx
      st.currIdx = activeIndex
      st.mix = 0
      st.needsDraw = true
      st.syncVisibility?.()
    }
  }, [activeIndex])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'low-power',
      preserveDrawingBuffer: false,
    })
    if (!gl) {
      setFallbackMode(true)
      return
    }

    const program = createPortraitProgram(gl)
    if (!program) {
      setFallbackMode(true)
      return
    }

    const deleteProgram = () => {
      if (program.vao) gl.deleteVertexArray(program.vao)
      gl.deleteProgram(program.prog)
    }
    const slots = createPortraitSlots(gl, members.length)
    if (!slots) {
      deleteProgram()
      setFallbackMode(true)
      return
    }
    const state = stateRef.current
    const animation = createPortraitAnimation(gl, canvas, state, program, slots)
    preloadPortraitTextures(gl, members, slots, state, animation.syncVisibility, animation.isDisposed)
    animation.syncVisibility()

    return () => {
      animation.stop()
      deletePortraitSlots(gl, slots)
      deleteProgram()
    }
  }, [members])

  return { canvasRef, fallbackMode }
}

export function CrewPortraitStage({
  members,
  activeIndex,
  visible,
}: {
  members: readonly TeamMember[]
  activeIndex: number
  visible: boolean
}) {
  const { canvasRef, fallbackMode } = useCrewPortrait(members, activeIndex, visible)

  const activeMember = members[activeIndex] ?? members[0]

  if (fallbackMode) {
    return (
      <img
        src={activeMember.portrait}
        alt={activeMember.portraitAlt}
        width={1024}
        height={1024}
        decoding="async"
        draggable={false}
        className="crew-portrait-canvas"
      />
    )
  }

  return <canvas ref={canvasRef} className="crew-portrait-canvas" role="img" aria-label={activeMember.portraitAlt} />
}
