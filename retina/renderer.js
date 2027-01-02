import { loadTexturePack } from './assets.js';
import { AudioEngine, CUE } from './audio.js';
import { NPC_ROLE_NAMES, NPC_LINES } from './npc_data.js';
import { loadCharacterPack, CharacterInstance } from './models.js';

// VESPERA // DUALITY — GPU retina.
// The Blood WASM brain generates terrain heights, scatter instances and environment
// parameters; this file only turns those buffers into light.

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
if (!gl) { document.getElementById('loadingText').textContent = 'This browser cannot show the game. Try a current version of Chrome, Edge, Safari or Firefox.'; throw new Error('no webgl2'); }
const multDrawExt = gl.getExtension('WEBGL_multi_draw');
// Half-float render targets power the HDR scene, bloom and planar reflection. iOS Safari exposes
// EXT_color_buffer_float on recent versions and EXT_color_buffer_half_float on older ones; if
// neither is available we transparently fall back to 8-bit targets instead of failing FBO checks.
const HDR_OK = !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));
// Two front ends share this engine: play.html is the full game (lobby, first steps, clean HUD)
// and demo.html is the original showcase HUD used for demos and regression tests.
const GAME_UI = document.body.dataset.experience === 'game';
// Optional CC0 texture pack (Poly Haven). Procedural shading remains the fallback.
let texPack = null;
function makeFallbackArray(r, g, b, a) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, t);
  gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([r, g, b, a]));
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return t;
}
const fallbackTex = { albedo: makeFallbackArray(255, 255, 255, 255), mat: makeFallbackArray(128, 128, 200, 255) };
function activeTex() { return texPack || fallbackTex; }
const timerExt = location.search.includes('gpu') ? gl.getExtension('EXT_disjoint_timer_query_webgl2') : null;
let gpuQuery = null, gpuPending = null, gpuMs = 0, gpuSamples = [];
const skipPass = new Set(); // profiling only: passes named here are left out so their cost can be compared
let shaderTime = 0; // single time value per frame so every pass agrees (and frame-freeze tests are exact)
// A GPU reset (context loss) must not leave a frozen or half-drawn canvas; reload once restored.
let contextLost = false;
canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); contextLost = true; });
canvas.addEventListener('webglcontextrestored', () => { location.reload(); });

// ---------------------------------------------------------------------------------------------
// Small math kit
// ---------------------------------------------------------------------------------------------
const V3 = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
};
const M4 = {
  perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  },
  ortho(l, r, b, t, n, f) {
    return new Float32Array([2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, -2 / (f - n), 0, -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n), 1]);
  },
  lookAt(eye, target, up) {
    const z = V3.norm(V3.sub(eye, target));
    const x = V3.norm(V3.cross(up, z));
    const y = V3.cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -V3.dot(x, eye), -V3.dot(y, eye), -V3.dot(z, eye), 1]);
  },
  mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
    return o;
  },
  invert(m) {
    const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3], a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
    const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11], a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!det) return new Float32Array(16);
    det = 1.0 / det;
    return new Float32Array([
      (a11 * b11 - a12 * b10 + a13 * b09) * det, (a02 * b10 - a01 * b11 - a03 * b09) * det,
      (a31 * b05 - a32 * b04 + a33 * b03) * det, (a22 * b04 - a21 * b05 - a23 * b03) * det,
      (a12 * b08 - a10 * b11 - a13 * b07) * det, (a00 * b11 - a02 * b08 + a03 * b07) * det,
      (a32 * b02 - a30 * b05 - a33 * b01) * det, (a20 * b05 - a22 * b02 + a23 * b01) * det,
      (a10 * b10 - a11 * b08 + a13 * b06) * det, (a01 * b08 - a00 * b10 - a03 * b06) * det,
      (a30 * b04 - a31 * b02 + a33 * b00) * det, (a21 * b02 - a20 * b04 - a23 * b00) * det,
      (a11 * b07 - a10 * b09 - a12 * b06) * det, (a00 * b09 - a01 * b07 + a02 * b06) * det,
      (a31 * b01 - a30 * b03 - a32 * b00) * det, (a20 * b03 - a21 * b01 + a22 * b00) * det,
    ]);
  },
};

// ---------------------------------------------------------------------------------------------
// GL helpers
// ---------------------------------------------------------------------------------------------
function compile(type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src); gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    console.error('shader compile failed:\n' + log + '\n' + src.split('\n').map((l, i) => `${i + 1}: ${l}`).join('\n'));
    throw new Error(log);
  }
  return sh;
}
function program(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(p);
    console.error('program link failed:\n' + log);
    throw new Error(log);
  }
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i);
    u[info.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, info.name);
  }
  return { p, u };
}
function texture2D(w, h, internal, format, type, filter = gl.LINEAR, wrap = gl.CLAMP_TO_EDGE) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  return t;
}
function framebuffer(colorTex, depthTex) {
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  if (colorTex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, colorTex, 0);
  if (depthTex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depthTex, 0);
  if (!colorTex) { gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE); }
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (status !== gl.FRAMEBUFFER_COMPLETE) console.error('FBO incomplete', status);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return fb;
}
function buffer(data, target = gl.ARRAY_BUFFER, usage = gl.STATIC_DRAW) {
  const b = gl.createBuffer();
  gl.bindBuffer(target, b);
  gl.bufferData(target, data, usage);
  return b;
}

// ---------------------------------------------------------------------------------------------
// Shared GLSL
// ---------------------------------------------------------------------------------------------
const GLSL_NOISE = `
float hash12(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
  return mix(mix(hash12(i), hash12(i+vec2(1,0)), f.x), mix(hash12(i+vec2(0,1)), hash12(i+vec2(1,1)), f.x), f.y); }
// Value noise plus its analytic gradient: water normals and foam reuse one evaluation instead of three.
vec3 vnoiseG(vec2 p){ vec2 i = floor(p), f = fract(p); vec2 u = f*f*(3.-2.*f); vec2 du = 6.*f*(1.-f);
  float a = hash12(i), b = hash12(i+vec2(1,0)), c = hash12(i+vec2(0,1)), d = hash12(i+vec2(1,1));
  float v = mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  return vec3(v, mix(b-a, d-c, u.y) * du.x, mix(c-a, d-b, u.x) * du.y); }
float fbm(vec2 p){ float s = 0., a = .5; for (int i = 0; i < 5; i++) { s += a * vnoise(p); p *= 2.03; a *= .5; } return s; }
`;

const GLSL_SKY = `
uniform vec3 uSunDir, uSunColor, uZenith, uHorizon;
uniform float uClouds, uTime;
uniform sampler2D uCloudTex;
// Sky dome WITHOUT the direct sun disk/corona: used for fog and aerial perspective so distant
// geometry, snow slopes and roofs never have a bright sun spot painted onto them through fog.
vec3 skyFog(vec3 d, out float cloudCov) {
  float y = max(d.y, 0.0);
  vec3 col = mix(uZenith, uHorizon, pow(1.0 - y, 3.0));
  float haze = exp(-y * 9.0);
  col = mix(col, uHorizon * 1.06, haze * 0.22);
  float sd = max(dot(d, uSunDir), 0.0);
  float sunUp = smoothstep(-0.08, 0.02, uSunDir.y);
  cloudCov = 0.0;
  if (d.y > 0.015) {
    float cover = clamp(uClouds, 0.0, 1.0);
    if (cover > 0.01) {
      float az = atan(d.x, d.z) * 0.15915494 + 0.13;
      float el = asin(clamp(d.y, -1.0, 1.0)) * 0.31830989;
      vec2 base = vec2(az, el);
      vec2 drift = vec2(uTime * 0.0024, uTime * 0.0010);
      // Integer azimuth scales keep the 360° equirect wrap seamless (non-integer u jumps caused a vertical sky seam).
      vec4 c1 = textureLod(uCloudTex, vec2(base.x * 2.0, base.y * 2.35) + drift, 0.0);
      vec4 c2 = textureLod(uCloudTex, vec2(base.x * 5.0 + 0.37, base.y * 5.30 + 0.19) - drift * 0.6, 0.0);
      float n = c1.r * 0.60 + c1.g * 0.28 + c1.b * 0.12;
      float m = c2.r * 0.50 + c2.g * 0.32 + c2.b * 0.18;
      float dens = n * 0.76 + m * 0.24 + (c1.b - 0.5) * 0.04;
      float th = 0.678 - 0.185 * smoothstep(0.0, 0.7, cover);
      float cov = smoothstep(th, th + 0.075, dens) * smoothstep(0.015, 0.20, d.y);
      cloudCov = cov;
      if (cov > 0.001) {
        float rim = 1.0 - smoothstep(th, th + 0.15, dens);
        float thick = smoothstep(th + 0.04, th + 0.20, dens);
        float lit = clamp(rim * 0.80 + (m - 0.5) * 0.55 + 0.34, 0.0, 1.0);
        vec3 shadowC = mix(uHorizon * 0.62, uZenith * 1.25 + vec3(0.06), 0.42);
        vec3 lightC = uSunColor * 0.15 * sunUp + mix(uHorizon, vec3(1.0), 0.55) * 0.62;
        lightC = mix(lightC, (uHorizon + vec3(0.16)) * 0.72, (1.0 - sunUp) * 0.50);
        vec3 ccol = mix(shadowC, lightC, lit);
        ccol = mix(ccol, shadowC * 0.86, thick * 0.28);
        ccol += uSunColor * pow(sd, 16.0) * 0.30 * sunUp * (1.0 - thick * 0.60);
        col = mix(col, ccol, cov * 0.90);
      }
    }
  }
  vec3 below = mix(uHorizon * 1.013, vec3(0.015, 0.02, 0.026), smoothstep(0.02, 0.40, -d.y));
  return mix(below, col, smoothstep(-0.01, 0.01, d.y));
}
// Colour of the air between the camera and a surface. Matches the cloudless sky at the horizon, so land and
// sea dissolve into it, and stays bright below the horizon where the dome itself turns dark.
vec3 skyFog(vec3 d) {
  float y = max(d.y, 0.0);
  vec3 col = mix(uZenith, uHorizon, pow(1.0 - y, 3.0));
  col = mix(col, uHorizon * 1.06, exp(-y * 9.0) * 0.22);
  return mix(col, uHorizon * 0.62 + uZenith * 0.18, smoothstep(0.02, 0.55, -d.y));
}
vec3 skyColor(vec3 d) {
  float cc = 0.0;
  vec3 col = skyFog(d, cc);
  float sd = max(dot(d, uSunDir), 0.0);
  float sunUp = smoothstep(-0.08, 0.02, uSunDir.y);
  // Direct sun disk + tight corona + broad Mie glow, attenuated when opaque cloud covers it.
  col += uSunColor * (pow(sd, 1800.0) * 6.0 + pow(sd, 260.0) * 0.55 + pow(sd, 24.0) * 0.13) * sunUp * (1.0 - cc * 0.78);
  return col;
}
`;

const GLSL_CLOUD_SHADOW = `
float cloudShadow(vec3 p) {
  if (uClouds < 0.02) return 1.0;
  float t = (420.0 - p.y) / max(uSunDir.y, 0.18);
  vec2 cp = p.xz + uSunDir.xz * t;
  vec2 uv = cp * 0.0016 + vec2(uTime * 0.004, uTime * 0.0015);
  float n = texture(uCloudTex, uv * 0.55).r * 0.7 + texture(uCloudTex, uv * 1.3 + 0.3).g * 0.3;
  return 1.0 - smoothstep(0.42, 0.66, n) * 0.55 * smoothstep(0.05, 0.3, uClouds);
}
`;

const GLSL_SHADOW = `
uniform sampler2D uShadow;
float shadowFactor(vec4 sp, vec3 N, vec3 L) {
  vec3 proj = sp.xyz / sp.w * 0.5 + 0.5;
  if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) return 1.0;
  float bias = max(0.0012 * (1.0 - dot(N, L)), 0.0005);
  vec2 texel = 1.0 / vec2(textureSize(uShadow, 0));
  // Rotated 6-tap Vogel disk: soft penumbra at 40% fewer shadow fetches than a 10-tap kernel.
  float ang = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831;
  float ca = cos(ang), sa = sin(ang);
  float s = 0.0;
  for (int i = 0; i < 6; i++) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / 6.0) * 2.9;
    float a = fi * 2.39996323;
    vec2 o = vec2(cos(a), sin(a)) * r;
    o = vec2(o.x * ca - o.y * sa, o.x * sa + o.y * ca);
    float d = texture(uShadow, proj.xy + o * texel).r;
    s += proj.z - bias <= d ? 1.0 : 0.0;
  }
  return s / 6.0;
}
`;

const GLSL_LAMPS = `
uniform vec3 uLampPos[2];
uniform vec3 uLampCol[2];
uniform float uLampCount;
vec3 lampLight(vec3 albedo, vec3 N, vec3 p) {
  vec3 add = vec3(0.0);
  for (int i = 0; i < 2; i++) {
    if (float(i) >= uLampCount) break;
    vec3 ld = uLampPos[i] - p;
    float d2 = dot(ld, ld);
    if (d2 > 400.0) continue;
    vec3 L = ld * inversesqrt(max(d2, 0.05));
    float att = 1.0 / (1.0 + 0.55 * d2 + 0.10 * d2 * d2);
    float wrap = clamp(dot(N, L) * 0.8 + 0.2, 0.0, 1.0);
    add += albedo * uLampCol[i] * (att * wrap);
  }
  return add;
}
`;

const GLSL_TERRAIN_SHADOW = `
// Marches the Blood heightfield toward the sun so distant ridges shade valleys and villages
// even outside the local shadow-map frustum (stops low sun leaking through mountains).
float terrainHorizon(vec3 p, float stepLen) {
  // Only low sun can be blocked by distant ridges; above ~21° skip the whole march.
  if (uSunDir.y > 0.36) return 1.0;
  if (uSunDir.y < 0.012) return 0.25;
  float vis = 1.0;
  for (int i = 1; i <= 4; i++) {
    float t = float(i) * stepLen;
    vec3 q = p + uSunDir * t;
    vec2 uv = q.xz / uSize + 0.5;
    if (uv.x > 0.003 && uv.x < 0.997 && uv.y > 0.003 && uv.y < 0.997) {
      float th = textureLod(uHeightTex, uv, 0.0).r;
      float diff = p.y + uSunDir.y * t - th - 0.40;
      vis = min(vis, clamp(diff / (0.65 + t * 0.010), 0.0, 1.0));
      if (vis < 0.02) break;
    }
  }
  return vis;
}
`;

const GLSL_PBR = `
uniform vec3 uCamPos;
uniform float uExposure;
vec3 pbrLight(vec3 albedo, float rough, vec3 N, vec3 V, vec3 L, vec3 lightCol, float shadow, vec3 skyAmb, vec3 groundAmb) {
  float ndl = max(dot(N, L), 0.0);
  vec3 H = normalize(V + L);
  float ndh = max(dot(N, H), 0.0);
  float a = rough * rough; float a2 = a * a;
  float d = a2 / (3.14159 * pow(ndh * ndh * (a2 - 1.0) + 1.0, 2.0));
  float k = (rough + 1.0); k = k * k / 8.0;
  float gv = ndl / (ndl * (1.0 - k) + k + 1e-5);
  float glv = 1.0 / (max(dot(N, L), 0.0) * (1.0 - k) + k + 1e-5);
  vec3 spec = vec3(0.04) * d * gv * glv / (4.0 * max(ndl, 0.001) + 1e-4) * ndl;
  vec3 direct = (albedo / 3.14159 + spec) * lightCol * ndl * shadow;
  vec3 amb = mix(groundAmb, skyAmb, N.y * 0.5 + 0.5) * albedo * 0.50;
  // Analytic environment specular: glossy surfaces mirror sky/sun ambient.
  vec3 R = reflect(-V, N);
  vec3 env = mix(groundAmb, skyAmb * 2.1, clamp(R.y * 0.55 + 0.45, 0.0, 1.0));
  float fres = pow(1.0 - max(dot(N, V), 0.0), 5.0);
  float gloss = 1.0 - rough;
  vec3 specAmb = env * (0.04 + 0.55 * fres) * gloss * gloss;
  return direct + amb + specAmb * 0.9;
}
`;

// ---------------------------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------------------------
const VS_FULL = `#version 300 es
out vec2 vUv;
void main(){
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const FS_SKY = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 o;
uniform vec3 uFwd, uRight, uUp, uCamPos;
uniform float uTanHalf, uAspect, uExposure;
${GLSL_NOISE}
${GLSL_SKY}
void main(){
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 dir = normalize(uFwd + uRight * ndc.x * uTanHalf * uAspect + uUp * ndc.y * uTanHalf);
  vec3 col = skyColor(dir);
  col *= uExposure;
  o = vec4(col, 1.0);
}`;

const VS_TERRAIN = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in float aHeight;
uniform mat4 uViewProj, uLightVP;
out vec3 vPos, vNormal;
out float vSurfaceH;
out vec4 vShadow;
void main(){
  vPos = aPos; vNormal = aNormal; vSurfaceH = aHeight;
  vShadow = uLightVP * vec4(aPos + aNormal * 0.35, 1.0);
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const FS_TERRAIN = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec3 vPos, vNormal;
in float vSurfaceH;
in vec4 vShadow;
out vec4 o;
uniform sampler2D uHeightTex, uDetail, uMeadowTex, uRockTex, uRoadTex;
uniform sampler2DArray uAlbArr, uMatArr;
uniform float uTexOn, uStyle, uSwamp;
uniform vec3 uSkyAmb, uGroundAmb;
uniform vec3 uGrass, uRock, uSand, uSnow, uWaterCol;
uniform float uWaterLevel, uSnowLine, uRockSlope, uSize;
uniform float uFogDensity, uFogHeight, uReflPass;
${GLSL_NOISE}
${GLSL_SKY}
${GLSL_LAMPS}
${GLSL_CLOUD_SHADOW}
${GLSL_SHADOW}
${GLSL_TERRAIN_SHADOW}
${GLSL_PBR}
// Ground materials: 0 grass, 1 rock, 2 sand, 3 snow, 4 forest earth, 5 peat.
struct Ground { vec3 tone; float lift; float rough; float ao; vec2 bump; };

float groundLayer(int id) {
  if (id == 0) return 0.0;
  if (id == 1) return 1.0;
  if (id == 2) return uStyle > 0.5 ? 15.0 : 2.0;
  if (id == 3) return 3.0;
  return id == 4 ? 12.0 : 13.0;
}
float groundScale(int id) {
  return id == 0 ? 0.26 : (id == 1 ? 0.14 : (id == 2 ? 0.17 : (id == 3 ? 0.10 : 0.23)));
}
// Mean linear colour of each photographic layer. Dividing by it leaves only the surface variation, so the
// realm palette decides the colour and the photo decides the detail.
vec3 groundMean(int id) {
  if (id == 0) return vec3(0.319, 0.236, 0.106);
  if (id == 1) return vec3(0.232, 0.146, 0.084);
  if (id == 2) return uStyle > 0.5 ? vec3(0.282, 0.238, 0.195) : vec3(0.227, 0.174, 0.110);
  if (id == 3) return vec3(0.380, 0.378, 0.390);
  return id == 4 ? vec3(0.152, 0.109, 0.063) : vec3(0.139, 0.099, 0.038);
}
const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);

// p/dx/dy are metres on the projection plane. A second, rotated and larger copy of the layer takes over
// in soft patches and with distance, which hides the tile grid.
Ground groundSample(int id, vec2 p, vec2 dx, vec2 dy, float blend) {
  Ground g;
  float k = groundScale(id);
  const mat2 turn = mat2(0.809, 0.588, -0.588, 0.809);
  if (uTexOn > 0.5) {
    float layer = groundLayer(id);
    vec2 uvA = p * k, uvB = turn * p * (k * 0.41) + 0.37;
    vec3 a = textureGrad(uAlbArr, vec3(uvA, layer), dx * k, dy * k).rgb;
    // The rotated anti-tiling copy is only fetched where it actually contributes.
    vec3 b = blend > 0.02 ? textureGrad(uAlbArr, vec3(uvB, layer), turn * dx * (k * 0.41), turn * dy * (k * 0.41)).rgb : a;
    vec4 mat = textureGrad(uMatArr, vec3(uvA, layer), dx * k, dy * k);
    vec3 ratio = mix(a, b, blend) / groundMean(id);
    float lum = dot(ratio, LUM);
    g.tone = clamp(mix(vec3(lum), ratio, id == 1 ? 0.30 : (uStyle > 0.5 ? 0.12 : 0.55)), 0.0, 2.6);
    if (id == 3) g.tone = mix(vec3(1.0), g.tone, 0.30);
    g.lift = lum;
    g.rough = clamp(mat.b, 0.2, 1.0);
    g.ao = mat.a;
    g.bump = (mat.rg * 2.0 - 1.0) * (1.0 - blend * 0.6);
  } else {
    vec4 t = id == 1 ? textureGrad(uRockTex, p * 0.16, dx * 0.16, dy * 0.16)
      : (id == 0 || id >= 4 ? textureGrad(uMeadowTex, p * 0.30, dx * 0.30, dy * 0.30)
                            : textureGrad(uDetail, p * 0.22, dx * 0.22, dy * 0.22).wxyz);
    bool fine = id == 2 || id == 3;
    g.lift = fine ? 0.86 + 0.28 * t.r : 0.52 + 1.05 * t.r;
    g.tone = vec3(g.lift);
    g.rough = id == 3 ? 0.6 : 0.88;
    g.ao = fine ? 1.0 : t.a;
    g.bump = (t.gb * 2.0 - 1.0) * (fine ? 0.35 : 0.8);
  }
  return g;
}
void main(){
  // Planar reflection is rendered from a mirrored camera; clip anything below the water plane
  // so submerged seabed geometry never mirrors into the sky/water reflection.
  if (uReflPass > 0.5 && vPos.y < uWaterLevel + 0.02) discard;
  vec3 Ng = normalize(vNormal);
  vec3 N = Ng;
  vec3 V = normalize(uCamPos - vPos);
  vec3 dpx = dFdx(vPos), dpy = dFdy(vPos);
  float h = vSurfaceH;
  float slope = 1.0 - N.y;
  float dist = length(vPos - uCamPos);
  float broad = vnoise(vPos.xz * 0.018 + 5.0);
  float n1 = vnoise(vPos.xz * 0.07 + 3.1);
  float n2 = vnoise(vPos.xz * 0.31 + 3.7);
  float edge = (n1 - 0.5) * 0.7 + (n2 - 0.5) * 0.3;

  // How much each material wants this spot, before the surfaces compete by height.
  float w[6];
  float bank = 1.0 - smoothstep(uWaterLevel + 0.25, uWaterLevel + 1.35, h + edge * 0.8);
  if (uStyle > 0.5) bank = max(bank, smoothstep(0.34, 0.56, n1 * 0.55 + broad * 0.45));
  float cliff = smoothstep(uRockSlope * 0.46, uRockSlope * 0.80, slope + edge * 0.16);
  float cold = smoothstep(uSnowLine - 10.0, uSnowLine + 5.0, h + edge * 22.0);
  // In winter realms wind leaves snow lying in the sheltered, level parts of the valley as well.
  float winter = step(uSnowLine, 80.0);
  cold = max(cold, winter * smoothstep(0.30, 0.52, n1 * 0.45 + broad * 0.40 + n2 * 0.15 - slope * 0.55) * 0.86);
  float forest = smoothstep(0.50, 0.68, vnoise(vPos.xz * 0.021 + 17.3) * 0.7 + n1 * 0.3);
  vec4 trail = texture(uRoadTex, vPos.xz / uSize + 0.5);
  float litter = smoothstep(0.05, 0.75, trail.a);
  w[1] = max(cliff, cold * 0.35 * smoothstep(0.10, 0.30, slope));
  w[3] = cold * (1.0 - smoothstep(0.30, 0.62, slope + edge * 0.12));
  w[2] = bank * (1.0 - w[1]) * (1.0 - uSwamp);
  w[5] = bank * (1.0 - w[1]) * uSwamp;
  float open = max(1.0 - w[1] - w[2] - w[3] - w[5], 0.0);
  float earth = clamp(max(forest * 0.72, max(litter * 0.9, uSwamp * 0.45)) + smoothstep(0.12, 0.32, slope) * 0.25, 0.0, 0.94);
  if (uStyle > 0.5) earth *= 0.35;
  w[4] = open * earth;
  w[0] = open * (1.0 - earth);

  int first = 0, second = 0;
  float wFirst = -1.0, wSecond = -1.0;
  for (int i = 0; i < 6; i++) {
    if (w[i] > wFirst) { second = first; wSecond = wFirst; first = i; wFirst = w[i]; }
    else if (w[i] > wSecond) { second = i; wSecond = w[i]; }
  }

  vec3 tint[6];
  // Sunlit meadow drifts between lush and dry; both stay close to the realm's own green.
  float dry = smoothstep(0.35, 0.75, broad * 0.65 + n1 * 0.35);
  tint[0] = uGrass * mix(vec3(0.98, 0.94, 1.02), vec3(1.30, 1.02, 1.00), dry * (1.0 - 0.75 * uStyle));
  float strata = vnoise(vec2(vPos.y * 0.55 + n1 * 2.2, broad * 4.0));
  tint[1] = uRock * (0.80 + 0.42 * strata);
  tint[2] = uSand * mix(vec3(1.0), vec3(0.80, 0.75, 0.68), uStyle);
  tint[3] = uSnow * (0.97 + 0.03 * n1);
  tint[4] = mix(vec3(0.150, 0.112, 0.072), uGrass, 0.42);
  tint[5] = mix(vec3(0.080, 0.064, 0.040), uGrass, 0.30);

  // Steep faces project from the side so nothing stretches down a cliff.
  float side = smoothstep(0.22, 0.42, slope);
  bool alongX = abs(N.x) > abs(N.z);
  vec2 p = vPos.xz, dx = dpx.xz, dy = dpy.xz;
  vec2 ps = alongX ? vPos.zy : vPos.xy, dxs = alongX ? dpx.zy : dpx.xy, dys = alongX ? dpy.zy : dpy.xy;
  float blend = max(smoothstep(0.38, 0.62, vnoise(vPos.xz * 0.11 + 9.0)), smoothstep(30.0, 130.0, dist));
  Ground ga = groundSample(first, p, dx, dy, blend);
  if (first == 1 && side > 0.01) {
    Ground gs = groundSample(1, ps, dxs, dys, blend);
    ga.tone = mix(ga.tone, gs.tone, side); ga.lift = mix(ga.lift, gs.lift, side);
    ga.rough = mix(ga.rough, gs.rough, side); ga.ao = mix(ga.ao, gs.ao, side); ga.bump = mix(ga.bump, gs.bump, side);
  }
  vec3 albedo = ga.tone * tint[first];
  float rough = ga.rough, ao = ga.ao;
  vec2 bump = ga.bump * (first == 1 ? 1.35 : 1.0);
  float mixB = 0.0;
  if (wSecond > 0.04) {
    Ground gb = groundSample(second, p, dx, dy, blend);
    if (second == 1 && side > 0.01) {
      Ground gs = groundSample(1, ps, dxs, dys, blend);
      gb.tone = mix(gb.tone, gs.tone, side); gb.lift = mix(gb.lift, gs.lift, side); gb.bump = mix(gb.bump, gs.bump, side);
    }
    // The taller surface wins the border: grass breaks up around stones, snow settles between them.
    float ha = wFirst + ga.lift * 0.32, hb = wSecond + gb.lift * 0.32;
    float reach = max(ha, hb) - mix(0.16, 0.34, smoothstep(20.0, 160.0, dist));
    float ka = max(ha - reach, 0.0), kb = max(hb - reach, 0.0);
    mixB = kb / (ka + kb + 1e-5);
    albedo = mix(albedo, gb.tone * tint[second], mixB);
    rough = mix(rough, gb.rough, mixB);
    ao = mix(ao, gb.ao, mixB);
    bump = mix(bump, gb.bump * (second == 1 ? 1.35 : 1.0), mixB);
  }
  float onRock = (first == 1 ? 1.0 - mixB : 0.0) + (second == 1 ? mixB : 0.0);
  float wSnow = (first == 3 ? 1.0 - mixB : 0.0) + (second == 3 ? mixB : 0.0);
  float onSand = (first == 2 ? 1.0 - mixB : 0.0) + (second == 2 ? mixB : 0.0);
  // Lichen and moss gather on the ledges of rock in the green realms.
  float moss = onRock * smoothstep(0.42, 0.70, n1 * 0.6 + n2 * 0.4) * (1.0 - smoothstep(0.30, 0.55, slope)) * (1.0 - cold) * (1.0 - uStyle);
  albedo = mix(albedo, uGrass * dot(ga.tone, LUM) * 1.05, moss * 0.55);
  albedo *= mix(0.72, 1.0, ao);

  // Roads: packed dirt lanes with pebbles + irregular cobblestone village plazas.
  float rag = (n2 - 0.5) * 0.22;
  float pathW = smoothstep(0.10, 0.62, trail.r + rag * step(0.02, trail.r));
  float cobbleW = smoothstep(0.14, 0.58, trail.g + rag * step(0.02, trail.g));
  float roadW = clamp(max(pathW, cobbleW), 0.0, 1.0);
  if (roadW > 0.001) {
    vec3 roadCol = vec3(0.35, 0.29, 0.21);
    if (pathW > 0.02) {
      float dn1 = vnoise(vPos.xz * 2.6), dn2 = vnoise(vPos.xz * 11.0);
      vec3 dirt = mix(vec3(0.27, 0.22, 0.155), vec3(0.43, 0.36, 0.26), dn1) * (0.78 + 0.34 * dn2);
      float peb = smoothstep(0.66, 0.88, dn2);
      dirt = mix(dirt, vec3(0.56, 0.53, 0.48), peb * 0.40);
      roadCol = dirt;
    }
    if (cobbleW > 0.02) {
      // Jittered-cell cobblestones: domed stones, mortar gaps, per-stone tint.
      vec2 cq = vPos.xz * 2.35;
      vec2 ci = floor(cq), cf = fract(cq);
      float best = 1e9, cid = 0.0;
      for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        vec2 g = vec2(float(i), float(j));
        vec2 cellId = ci + g;
        vec2 jit = vec2(hash12(cellId), hash12(cellId + 17.3)) * 0.62 + 0.19;
        vec2 d = g + jit - cf;
        float dist = dot(d, d);
        if (dist < best) { best = dist; cid = hash12(cellId + 41.7); }
      }
      float stoneEdge = smoothstep(0.62, 0.28, best);
      float dome = smoothstep(0.62, 0.06, best);
      vec3 cob = mix(vec3(0.23, 0.225, 0.215), vec3(0.50, 0.47, 0.42), cid) * (0.40 + 0.60 * stoneEdge) * (0.86 + 0.18 * dome);
      cob *= 0.90 + 0.20 * vnoise(vPos.xz * 14.0);
      roadCol = mix(roadCol, cob, cobbleW);
    }
    // CC0 cobble / dirt texture layers (albedo detail over the procedural road).
    if (cobbleW > 0.02) {
      vec3 cAlb = texture(uAlbArr, vec3(vPos.xz * 0.30, 4.0)).rgb;
      roadCol = mix(roadCol, cAlb * 0.82, uTexOn * 0.72 * cobbleW);
    }
    if (pathW > 0.02) {
      float pw = pathW * (1.0 - cobbleW * 0.8);
      vec3 dAlb = texture(uAlbArr, vec3(vPos.xz * 0.34, 5.0)).rgb;
      roadCol = mix(roadCol, dAlb * 1.85, uTexOn * 0.55 * pw);
    }
    float snowRoad = clamp(max(winter * 0.72, smoothstep(uSnowLine - 8.0, uSnowLine + 4.0, h)), 0.0, 1.0);
    roadCol = mix(roadCol, uSnow * 0.94, snowRoad * (0.62 - 0.25 * pathW));
    albedo = mix(albedo, roadCol, roadW * 0.94);
    rough = mix(rough, mix(0.95, 0.78, cobbleW), roadW);
    wSnow *= (1.0 - roadW * 0.55);
  }

  // Earth lies in the shade of whatever stands on it.
  albedo *= 1.0 - trail.a * 0.34 * (1.0 - roadW * 0.5);

  // Wet shoreline and river banks.
  float wet = 1.0 - smoothstep(uWaterLevel + 0.02, uWaterLevel + 0.60, h + edge * 0.25);
  albedo *= 1.0 - wet * 0.42;
  rough = mix(rough, 0.36, wet * 0.7);

  // Fine grain close to the eye; it fades out before it can shimmer.
  float nearK = 1.0 - smoothstep(4.0, 34.0, dist);
  vec4 grain = texture(uDetail, vPos.xz * 0.62);
  albedo *= 1.0 + (grain.a - 0.5) * 0.34 * nearK * (1.0 - wSnow * 0.6);
  bump += (grain.xy * 2.0 - 1.0) * nearK * 0.30;
  // Wind ripples on open sand.
  float ripple = vPos.x * 2.1 + vPos.z * 1.0 + n2 * 3.4 + n1 * 5.0;
  bump += vec2(0.90, 0.42) * cos(ripple) * onSand * uStyle * 0.20 * (1.0 - smoothstep(25.0, 90.0, dist)) * (1.0 - roadW);

  float relief = mix(1.0, 0.45, smoothstep(40.0, 220.0, dist)) * (1.0 - wSnow * 0.45);
  bump *= relief;
  vec3 lean = vec3(bump.x, 0.0, bump.y);
  vec3 leanSide = alongX ? vec3(0.0, bump.y, bump.x) : vec3(bump.x, bump.y, 0.0);
  N = normalize(N + mix(lean, leanSide, side * onRock) * 0.80);

  float glint = pow(max(0.0, vnoise(vPos.xz * 8.5) - 0.62) * 2.6, 3.0);
  albedo *= 1.0 + glint * wSnow * (1.0 - roadW) * 0.28;

  float sh = shadowFactor(vShadow, N, uSunDir) * cloudShadow(vPos) * terrainHorizon(vPos + N * 0.45, 42.0);
  vec3 col = pbrLight(albedo, rough, N, V, uSunDir, uSunColor, sh, uSkyAmb, uGroundAmb);
  col += lampLight(albedo, N, vPos);
  col += vec3(0.020, 0.025, 0.020) * glint * wSnow * sh;

  // Height + distance fog with sun in-scattering.
  float hf = exp(-max(h - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyFog(vdir);
  col = mix(col, fogCol, clamp(fog, 0.0, 0.92));
  o = vec4(col, 1.0);
}`;

const VS_DEPTH_TERRAIN = `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uLightVP;
void main(){ gl_Position = uLightVP * vec4(aPos, 1.0); }`;
const FS_DEPTH = `#version 300 es
precision highp float;
void main(){}`;

const FS_DEPTH_ALPHA = `#version 300 es
precision highp float;
in vec2 vUv;
in float vMat;
in float vLayer;
uniform sampler2D uFoliage0, uFoliage1, uFoliage2;
uniform highp sampler2DArray uTreeArr;
void main(){
  int m = int(vMat + 0.5);
  if (m == 1) { if (texture(uFoliage0, vUv).a < 0.45) discard; }
  else if (m == 2) { if (texture(uFoliage1, vUv).a < 0.45) discard; }
  else if (m == 23) { if (texture(uFoliage2, vUv).a < 0.45) discard; }
  else if (m == 15) { if (texture(uTreeArr, vec3(vUv, vLayer)).a < 0.45) discard; }
}`;

// Per-instance build of trees and rocks, shared by the lit and depth passes so shadows match.
// Instance kinds: 0 conifer, 1 broadleaf, 2 rock, 3 boulder, 15 bush, 22 swamp willow.
const GLSL_PROP_SHAPE = `
float propKind(float packed) { return floor(packed + 0.01); }
vec3 propShape(float kind, float variation) {
  float a = fract(variation * 7.31), b = fract(variation * 17.93);
  if (kind < 0.5) return vec3(mix(0.80, 1.10, a), mix(1.12, 0.94, b), mix(0.80, 1.10, a));
  if (kind < 1.5 || kind == 22.0) return vec3(mix(0.88, 1.16, a), mix(1.10, 0.90, b), mix(1.12, 0.90, a));
  if (kind < 3.5) return vec3(mix(0.82, 1.26, a), mix(0.72, 1.16, b), mix(1.16, 0.84, a));
  return vec3(1.0);
}
// Far trees pick one of four baked views; the choice belongs to the instance so it never changes on screen.
float treeLayer(float kind, float variation) {
  float species = kind < 0.5 ? 0.0 : (kind < 1.5 ? 1.0 : (kind == 22.0 ? 2.0 : 3.0));
  return species * 4.0 + floor(fract(variation * 23.7) * 3.999);
}
`;

const VS_PROPS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in float aMat;
layout(location=5) in vec2 aUv;
layout(location=6) in vec3 iPos;
layout(location=7) in vec4 iParams; // scale, rotY, kind, variation (+ gesture amount fraction for villagers)
uniform mat4 uViewProj, uLightVP;
uniform float uTime;
uniform vec3 uCamPos, uSunDir;
out vec3 vPos, vNormal;
out vec4 vShadow;
out float vMat, vVar, vLocalY, vAux, vFade;
out vec2 vUv;
out vec3 vLeafN, vLocal, vLocalN;

${GLSL_PROP_SHAPE}
void nRotX(inout vec3 p, inout vec3 n, vec3 piv, float a) {
  float c = cos(a), s = sin(a);
  vec3 q = p - piv;
  p = piv + vec3(q.x, q.y * c - q.z * s, q.y * s + q.z * c);
  n = vec3(n.x, n.y * c - n.z * s, n.y * s + n.z * c);
}
void nRotZ(inout vec3 p, inout vec3 n, vec3 piv, float a) {
  float c = cos(a), s = sin(a);
  vec3 q = p - piv;
  p = piv + vec3(q.x * c - q.y * s, q.x * s + q.y * c, q.z);
  n = vec3(n.x * c - n.y * s, n.x * s + n.y * c, n.z);
}
invariant gl_Position;
void main(){
  float scale = iParams.x, rot = iParams.y, variation = iParams.w;
  float c = cos(rot), s = sin(rot);
  float m = aMat;
  vec3 np = aPos;
  vec3 nn = aNormal;
  float npcPart = 0.0;
  float kind = m < 30.5 ? propKind(iParams.z) : 99.0;
  vec3 shape = propShape(kind, variation);
  np *= shape;
  nn = normalize(nn / shape);
  if (m > 14.5 && m < 15.5) {
    // Far tree card turns about its trunk to face the viewer.
    vec2 f = normalize(uCamPos.xz - iPos.xz + vec2(1e-4, 0.0));
    nn = vec3(f.x, 0.0, f.y);
    np = vec3(f.y * np.x, np.y, -f.x * np.x);
    c = 1.0; s = 0.0;
  }
  if (m > 32.5 && m < 33.5) {
    // Procedural villager rig: decode role/variant/gesture/state from the packed variation word.
    float code = aUv.x;
    float limb = floor(code / 10.0 + 0.001);
    npcPart = code - limb * 10.0;
    float mask = aUv.y;
    float vr = floor(variation + 0.5);
    float role = mod(vr, 8.0);
    float variant = mod(floor(vr / 8.0), 2.0);
    float gesture = mod(floor(vr / 16.0), 4.0);
    float state = floor(vr / 64.0);
    float gAmt = clamp((variation - vr) / 0.45, 0.0, 1.0);
    if (mask > 0.5 && abs(mask - (role + 1.0)) > 0.5) {
      // One merged mesh carries every costume; collapse the ones this villager does not wear.
      np = vec3(0.0, -40.0, 0.0);
      nn = vec3(0.0, 1.0, 0.0);
      limb = 0.0;
    } else {
      float ph = iParams.z;
      float sw = sin(ph);
      float walk = (state > 0.5 && state < 1.5) ? 1.0 : 0.0;
      float breathe = sin(ph * 2.0);
      float wave = (gesture > 0.5 && gesture < 1.5) ? gAmt : 0.0;
      float talk = (gesture > 1.5 && gesture < 2.5) ? gAmt : 0.0;
      float stride = sw * walk;
      float hipL = stride * 0.52;
      float hipR = -stride * 0.52;
      float kneeL = (0.06 + 0.72 * max(0.0, -sin(ph + 0.25))) * walk;
      float kneeR = (0.06 + 0.72 * max(0.0, sin(ph + 0.25))) * walk;
      vec3 hipLp = vec3(-0.105, 0.86, 0.0), hipRp = vec3(0.105, 0.86, 0.0);
      vec3 kneeLp = vec3(-0.108, 0.48, 0.012), kneeRp = vec3(0.108, 0.48, 0.012);
      vec3 shLp = vec3(-0.35, 1.375, 0.0), shRp = vec3(0.35, 1.375, 0.0);
      vec3 elLp = vec3(-0.405, 1.09, 0.02), elRp = vec3(0.405, 1.09, 0.02);
      vec3 neckP = vec3(0.0, 1.42, 0.0);
      // Arm pose channels: shoulder X/Z plus elbow X/Z. The right forearm inherits the shoulder pose.
      float luX = -stride * 0.42 - talk * 0.165;
      float luZ = -talk * 0.22;
      float ruX = 0.0, ruZ = 0.0, leX = 0.0, leZ = 0.0, reX = 0.0, reZ = 0.0;
      if (role < 0.5) {
        // Elder keeps the right arm in a fixed staff grip and rests the left hand near the stole.
        luX = -stride * 0.34 - 0.10;
        luZ = 0.07;
        leX = -0.55;
        ruX = -0.55; ruZ = 0.08;
        reX = -1.02; reZ = -0.06;
      } else {
        ruX = stride * 0.42 - talk * 0.165 - wave * 0.18;
        ruZ = wave * 1.92 + talk * 0.22;
        leX = -0.14 * walk - 0.22 * gAmt;
        if (talk > 0.001) {
          leX = leX - talk * 0.88 + talk * 0.10 * sin(ph * 2.0);
          leZ = -(0.26 + 0.20 * sin(ph * 2.0 + 3.14)) * talk;
        }
        if (wave > 0.001) {
          reX = -0.20 - wave * 0.15;
          reZ = wave * 0.30 * sin(ph);
        } else if (talk > 0.001) {
          reX = -0.14 * walk - 0.22 * gAmt - talk * 0.95 + talk * 0.10 * sin(ph * 2.0 + 1.5);
          reZ = (0.28 + 0.20 * sin(ph * 2.0)) * talk;
        } else {
          reX = -0.14 * walk - 0.22 * gAmt;
        }
      }
      if (limb > 0.5 && limb < 1.5) {
        nRotX(np, nn, hipLp, hipL);
      } else if (limb > 1.5 && limb < 2.5) {
        nRotX(np, nn, hipRp, hipR);
      } else if (limb > 7.5 && limb < 8.5) {
        nRotX(np, nn, kneeLp, kneeL);
        nRotX(np, nn, hipLp, hipL);
      } else if (limb > 8.5 && limb < 9.5) {
        nRotX(np, nn, kneeRp, kneeR);
        nRotX(np, nn, hipRp, hipR);
      } else if (limb > 2.5 && limb < 3.5) {
        nRotX(np, nn, shLp, luX);
        nRotZ(np, nn, shLp, luZ);
      } else if (limb > 3.5 && limb < 4.5) {
        nRotX(np, nn, shRp, ruX);
        nRotZ(np, nn, shRp, ruZ);
      } else if (limb > 5.5 && limb < 6.5) {
        nRotX(np, nn, elLp, leX);
        nRotZ(np, nn, elLp, leZ);
        nRotX(np, nn, shLp, luX);
        nRotZ(np, nn, shLp, luZ);
      } else if (limb > 6.5 && limb < 7.5) {
        nRotX(np, nn, elRp, reX);
        nRotZ(np, nn, elRp, reZ);
        nRotX(np, nn, shRp, ruX);
        nRotZ(np, nn, shRp, ruZ);
      } else if (limb > 4.5 && limb < 5.5) {
        nRotX(np, nn, neckP, 0.028 * walk * sin(ph * 2.0) + talk * (-0.07 + 0.055 * sin(ph * 2.0)) + 0.02 * breathe * (1.0 - walk));
        nRotZ(np, nn, neckP, wave * 0.06 + talk * 0.04 * sin(ph * 2.0 + 0.7));
        np.y += 0.003 * breathe;
      } else if (limb > 9.5 && limb < 10.5) {
        // Cloak secondary motion: lags behind the stride and breathes with the wind.
        float hang = clamp((1.37 - np.y) / 0.71, 0.0, 1.0);
        np.z -= (sin(ph + np.x * 2.4) * 0.07 * walk + sin(uTime * 1.6 + iPos.x * 0.7 + np.y * 1.3) * 0.028) * hang;
        np.x += (sin(ph * 0.5 + 1.1) * 0.038 * walk + sin(uTime * 2.3 + iPos.z) * 0.016) * hang;
      } else if (limb > 10.5 && limb < 11.5) {
        // Tunic hems and long robes sway around the legs.
        float hem = clamp((0.98 - np.y) / 0.8, 0.0, 1.0);
        np.x += sin(ph + np.z * 3.2) * 0.036 * hem * walk + sin(uTime * 1.9 + iPos.x) * 0.008 * hem;
        np.z += sin(ph * 0.6 + np.x * 4.0) * 0.018 * hem * walk;
      }
      if (limb < 0.5 || limb > 2.5) {
        np.y += 0.022 * abs(cos(ph)) * walk + 0.0035 * breathe;
      }
    }
  }
  vec3 lp = vec3(np.x * c - np.z * s, np.y, np.x * s + np.z * c);
  vec3 ln = vec3(nn.x * c - nn.z * s, nn.y, nn.x * s + nn.z * c);
  // Bent (spherical) canopy normals for leaf cards: shading flows across the crown instead of per flat card.
  vec3 lnLeaf = ln;
  if ((m > 0.5 && m < 2.5) || (m > 20.5 && m < 24.5)) {
    vec3 rad = normalize(vec3(aPos.x, 0.66 + max(aPos.y - 1.8, 0.0) * 0.11, aPos.z) + vec3(0.0, 0.001, 0.0));
    lnLeaf = normalize(vec3(rad.x * c - rad.z * s, rad.y, rad.x * s + rad.z * c));
  }
  float leaf = ((m > 0.5 && m < 2.5) || (m > 14.5 && m < 31.5)) ? 1.0 : 0.0;
  float sway = leaf > 0.5 ? (m > 14.5 ? 0.55 : 1.0) : (m < 0.5 ? 0.18 : 0.0);
  float hLocal = max(aPos.y, 0.0);
  float wave = sin(uTime * 1.35 + iPos.x * 0.31 + iPos.z * 0.24) * 0.036 + sin(uTime * 2.25 + iPos.z * 0.6 + iPos.x * 0.2) * 0.013;
  lp.x += wave * sway * (0.35 + hLocal * 0.34);
  lp.z += wave * 0.65 * sway * (0.35 + hLocal * 0.34);
  if (leaf > 0.5) {
    float fk = ((m > 18.5 && m < 20.5) ? 0.34 : (m > 14.5 ? 0.55 : 1.0)) * (0.020 + 0.022 * aUv.y);
    float fl = sin(uTime * 4.6 + aUv.x * 5.0 + aUv.y * 3.0 + iPos.x * 0.9 + iPos.z * 0.7) * 0.62
             + sin(uTime * 7.4 + aUv.y * 6.0 + iPos.z * 1.3) * 0.38;
    lp.x += fl * fk;
    lp.y -= abs(fl) * fk * 0.50;
    lp.z += cos(uTime * 3.9 + aUv.x * 4.0 + iPos.z) * fk * 0.55;
  }
  if (m > 31.5 && m < 32.5) {
    // Bramble slimes float, breathe and squash for a living silhouette.
    float wob = sin(uTime * 2.6 + iPos.x * 1.7 + iPos.z * 1.3);
    lp.y += 0.18 + 0.05 * wob;
    lp.xz *= 1.0 + 0.045 * sin(uTime * 2.1 + iPos.z + iPos.x);
    lp.y *= 1.0 - 0.06 * wob;
  }
  vec3 world = iPos + lp * scale;
  vPos = world; vNormal = normalize(ln); vMat = aMat; vVar = variation; vLocalY = aPos.y;
  vAux = (m > 32.5 && m < 33.5) ? npcPart : iParams.z;
  vFade = 0.0;
  if (kind < 98.0) {
    vFade = iParams.z - kind;
    vAux = (m > 14.5 && m < 15.5) ? treeLayer(kind, variation) : kind;
  }
  vUv = aUv;
  if (m > 29.5 && m < 30.5) vUv = vec2((floor(fract(variation * 9.71) * 2.999) + clamp(aUv.x, 0.015, 0.985)) / 3.0, aUv.y);
  vLeafN = normalize(lnLeaf); vLocal = aPos; vLocalN = normalize(aNormal);
  vShadow = uLightVP * vec4(world + normalize(ln) * 0.12, 1.0);
  // A far card stands inside its own crown; read the shadow map from the sunlit side so it does not shade itself.
  if (m > 14.5 && m < 15.5) vShadow = uLightVP * vec4(vPos + uSunDir * scale * 3.2, 1.0);
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const VS_PROPS_DEPTH = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=2) in float aMat;
layout(location=5) in vec2 aUv;
layout(location=6) in vec3 iPos;
layout(location=7) in vec4 iParams;
uniform mat4 uLightVP;
uniform float uTime;
uniform vec2 uFacing;
out vec2 vUv;
out float vMat, vLayer;
${GLSL_PROP_SHAPE}
void main(){
  float c = cos(iParams.y), s = sin(iParams.y);
  float kind = propKind(iParams.z);
  vec3 np = aPos * propShape(kind, iParams.w);
  if (aMat > 14.5 && aMat < 15.5) { np = vec3(uFacing.y * np.x, np.y, -uFacing.x * np.x); c = 1.0; s = 0.0; }
  vLayer = treeLayer(kind, iParams.w);
  vec3 lp = vec3(np.x * c - np.z * s, np.y, np.x * s + np.z * c);
  float leaf = ((aMat > 0.5 && aMat < 2.5) || aMat > 14.5) ? 1.0 : 0.0;
  float sway = leaf > 0.5 ? (aMat > 14.5 ? 0.55 : 1.0) : (aMat < 0.5 ? 0.18 : 0.0);
  float hLocal = max(aPos.y, 0.0);
  float wave = sin(uTime * 1.35 + iPos.x * 0.31 + iPos.z * 0.24) * 0.036 + sin(uTime * 2.25 + iPos.z * 0.6 + iPos.x * 0.2) * 0.013;
  lp.x += wave * sway * (0.35 + hLocal * 0.34);
  lp.z += wave * 0.65 * sway * (0.35 + hLocal * 0.34);
  if (leaf > 0.5) {
    float fk = ((aMat > 18.5 && aMat < 20.5) ? 0.34 : (aMat > 14.5 ? 0.55 : 1.0)) * (0.020 + 0.022 * aUv.y);
    float fl = sin(uTime * 4.6 + aUv.x * 5.0 + aUv.y * 3.0 + iPos.x * 0.9 + iPos.z * 0.7) * 0.62
             + sin(uTime * 7.4 + aUv.y * 6.0 + iPos.z * 1.3) * 0.38;
    lp.x += fl * fk;
    lp.y -= abs(fl) * fk * 0.50;
    lp.z += cos(uTime * 3.9 + aUv.x * 4.0 + iPos.z) * fk * 0.55;
  }
  vUv = aUv; vMat = aMat;
  gl_Position = uLightVP * vec4(iPos + lp * iParams.x, 1.0);
}`;

// Which tree fragments exist at all. The depth and lit passes share this: if they disagreed, crowns would show holes.
const GLSL_TREE_CUT = `
bool treeDithered(int m) {
  float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  // Near and far trees trade places through dither instead of popping. The far one is fully in before the
  // near one starts to go, so the crown never has holes.
  if (vFade > 0.02 && (vFade < 0.45 ? ign < vFade * 5.0 - 1.0 : ign >= 2.0 - (vFade - 0.5) * 5.0)) return true;
  // Boughs brushing the lens thin out so standing in a tree never blinds the player.
  if (m == 1 || m == 2 || m == 23) {
    float near = distance(uCamPos, vPos);
    if (near < 3.2 && ign > smoothstep(1.2, 3.2, near)) return true;
  }
  return false;
}
// Settled snow bridges the gaps between needles.
float needleCut(float up) { return mix(0.38, 0.10, uSnowCover * smoothstep(0.05, 0.50, up)); }
`;
const FS_TREE_DEPTH = `#version 300 es
precision highp float;
in vec3 vPos, vNormal;
in float vMat, vAux, vFade;
in vec2 vUv;
uniform vec3 uCamPos;
uniform float uSnowCover;
uniform sampler2D uFoliage0, uFoliage1, uFoliage2;
uniform highp sampler2DArray uTreeArr;
${GLSL_TREE_CUT}
void main(){
  int m = int(vMat + 0.5);
  if (treeDithered(m)) discard;
  if (m == 1) {
    float up = normalize(vNormal).y;
    if (texture(uFoliage0, vUv).a < needleCut(gl_FrontFacing ? up : -up)) discard;
  } else if (m == 2) { if (texture(uFoliage1, vUv).a < 0.36) discard; }
  else if (m == 23) { if (texture(uFoliage2, vUv).a < 0.36) discard; }
  else if (m == 15) { if (texture(uTreeArr, vec3(vUv, vAux)).a < 0.42) discard; }
}`;
const FS_PROPS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec3 vPos, vNormal;
in vec4 vShadow;
in float vMat, vVar, vLocalY, vAux, vFade;
in vec2 vUv;
in vec3 vLeafN, vLocal, vLocalN;
out vec4 o;
uniform sampler2D uDetail, uFoliage0, uFoliage1, uFoliage2, uRockPattern, uGrassClumpTex, uWaterPlant, uFernTex, uGrassTuftTex;
uniform sampler2DArray uAlbArr, uMatArr, uTreeArr;
uniform sampler2D uHeightTex;
uniform float uTexOn, uSwamp, uSize;
uniform vec3 uSkyAmb, uGroundAmb, uTreeCol, uRockCol, uGrassCol, uSnowCol;
uniform float uSnowLine, uFogDensity, uFogHeight, uWaterLevel, uGlow, uSnowCover, uStyle;
${GLSL_NOISE}
${GLSL_SKY}
${GLSL_CLOUD_SHADOW}
${GLSL_SHADOW}
${GLSL_TERRAIN_SHADOW}
${GLSL_LAMPS}
${GLSL_PBR}
// Screen-space bump from a procedural height field in metres (standard derivative tangent frame).
vec3 bumpNormal(vec3 N, vec3 p, float hgt, float strength) {
  vec3 dpdx = dFdx(p), dpdy = dFdy(p);
  vec3 r1 = cross(dpdy, N), r2 = cross(N, dpdx);
  float det = dot(dpdx, r1);
  vec3 grad = sign(det) * (dFdx(hgt) * r1 + dFdy(hgt) * r2);
  return normalize(abs(det) * N - strength * grad);
}
vec3 bumpNormalUV(vec3 N, vec3 p, vec2 uv, vec2 nxy, float strength) {
  vec3 dpdx = dFdx(p), dpdy = dFdy(p);
  vec2 duvdx = dFdx(uv), duvdy = dFdy(uv);
  vec3 T = dpdx * duvdy.y - dpdy * duvdx.y;
  vec3 B = dpdy * duvdx.x - dpdx * duvdy.x;
  float lt = length(T), lb = length(B);
  if (lt < 1e-7 || lb < 1e-7) return N;
  T = normalize(T / lt - N * dot(N, T / lt));
  vec3 Bc = cross(N, T);
  B = normalize(B / lb);
  B = Bc * sign(dot(Bc, B) + 1e-5);
  return normalize(N + (T * nxy.x + B * nxy.y) * strength);
}
// Project physical-scale UVs from local position + facet normal: walls, beams, doors and roof planes all tile at a
// consistent texel density instead of stretching one 0..1 UV across the whole face (the old blurry wood/wall look).
vec2 projUV(vec3 p, vec3 n, float scale) {
  vec3 an = abs(n);
  if (an.y > an.x && an.y > an.z) return p.xz * scale;
  if (an.x > an.z) return p.zy * scale;
  return p.xy * scale;
}
vec3 texAlb(float layer, vec2 uv) { return texture(uAlbArr, vec3(uv, layer)).rgb; }
vec3 lumMatch(vec3 proc, vec3 realA) {
  float lp = max(dot(proc, vec3(0.2126, 0.7152, 0.0722)), 0.004);
  float lr = max(dot(realA, vec3(0.2126, 0.7152, 0.0722)), 0.004);
  return realA * (lp / lr);
}
${GLSL_TREE_CUT}
// Half-width of a crown at a given height, by species; keeps far-card shading in step with the near model.
float crownRadius(float species, float y) {
  if (species < 0.5) return mix(2.55, 0.25, clamp((y - 1.0) / 8.6, 0.0, 1.0));
  if (species > 2.5) return 1.0;
  float t = clamp((y - 4.7) / 2.5, -1.0, 1.0);
  return 2.5 * sqrt(max(1.0 - t * t, 0.04));
}
void main(){
  if (treeDithered(int(vMat + 0.5))) discard;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vPos);
  if (!gl_FrontFacing) N = -N;
  int m = int(vMat + 0.5);
  // Slightly desaturated, natural forest green derived from the preset palette.
  float treeLum = dot(uTreeCol, vec3(0.299, 0.587, 0.114));
  vec3 treeNat = mix(uTreeCol, vec3(treeLum) * vec3(0.94, 1.04, 0.84), 0.50) * 0.90;
  if (uStyle > 0.5) treeNat = vec3(0.118, 0.124, 0.072);
  if (uSwamp > 0.5) treeNat = mix(treeNat, vec3(treeLum) * vec3(0.98, 1.02, 0.70), 0.46) * 0.90;
  vec3 albedo = vec3(0.5);
  float rough = 0.85;
  vec3 emit = vec3(0.0);
  float npcRim = 0.0;
  float heightM = 0.0;
  bool bumpy = false;
  vec3 leafN = vLeafN, baked = vec3(0.0);
  float species = -1.0, leafLum = 0.0, bark = 0.0;
  bool foliage = (m == 1 || m == 2 || m == 15 || m == 17 || m == 19 || m == 21 || m == 23 || m == 30 || m == 31);
  vec3 bp = vPos;
  vec2 gMatUv = vec2(0.0);
  float gMatLayer = 0.0, gMatK = 0.0;
  if (m == 0) { // bark: cylindrical wrap on upright trunks/branches, wrapped around the X axis on fallen logs
    vec2 bkUv;
    if (abs(vLocal.x) > 0.95 && vLocal.y < 1.0) {
      float la = atan(vLocal.y - 0.35, vLocal.z) * 0.6366198;
      bkUv = vec2(vLocal.x * 0.85, la * 1.5);
    } else {
      float ang = atan(vLocal.x, vLocal.z) * 0.6366198;
      bkUv = vec2(ang * 2.0, vLocal.y * 0.55);
    }
    float g1 = vnoise(vec2(bkUv.x * 8.0, bkUv.y * 3.2) + vVar * 4.0);
    float g2 = vnoise(vec2(bkUv.x * 22.0, bkUv.y * 9.5 + vVar));
    float furrow = 0.58 + 0.42 * sin(bkUv.x * 28.0 + g1 * 8.0);
    albedo = mix(vec3(0.088, 0.068, 0.049), vec3(0.262, 0.205, 0.145), g1 * 0.62 + g2 * 0.38) * furrow * (0.80 + 0.38 * vVar);
    albedo = mix(albedo, vec3(0.15, 0.20, 0.10), smoothstep(0.7, 0.95, g2) * 0.20 * (1.0 - smoothstep(0.5, 3.0, vLocalY)));
    vec3 bkA = texAlb(11.0, bkUv);
    albedo = mix(albedo, mix(lumMatch(albedo, bkA), bkA, 0.20), uTexOn * 0.82);
    gMatUv = bkUv; gMatLayer = 11.0; gMatK = 0.62;
    heightM = g1 * 0.011 + g2 * 0.005;
    rough = 0.93;
    bumpy = true;
  } else if (m == 1) { // conifer bough card (needle sprays with baked light/shade)
    vec4 tx = texture(uFoliage0, vUv);
    // Settled snow bridges the gaps between needles.
    if (tx.a < needleCut(N.y)) discard;
    float tl = clamp(dot(tx.rgb, vec3(0.30, 0.56, 0.14)) * 1.42, 0.0, 1.35);
    leafLum = tl;
    float shade = mix(0.72, 1.06, smoothstep(0.8, 8.0, vLocalY)) * mix(1.0, 0.46, smoothstep(7.4, 9.8, vLocalY));
    vec3 tint = mix(vec3(0.90, 0.98, 0.90), vec3(1.08, 1.00, 0.80), smoothstep(0.72, 0.97, vVar) * 0.45);
    albedo = treeNat * tint * tl * (0.76 + 0.42 * vVar) * shade;
    rough = 0.90;
  } else if (m == 2) { // broadleaf cluster card (lobed leaves, sunlit outer sprays)
    vec4 tx = texture(uFoliage1, vUv);
    if (tx.a < 0.36) discard;
    float tl = clamp(dot(tx.rgb, vec3(0.30, 0.58, 0.12)) * 1.34, 0.0, 1.35);
    leafLum = tl;
    float shade = vAux > 14.5 && vAux < 15.5 ? 0.86 : mix(0.66, 1.06, smoothstep(2.0, 7.2, vLocalY));
    vec3 tint = vAux > 21.5 ? mix(vec3(0.78, 0.92, 0.72), vec3(1.04, 0.94, 0.56), smoothstep(0.66, 0.96, vVar))
      : mix(vec3(1.02, 1.04, 0.92), vec3(1.34, 1.10, 0.60), smoothstep(0.70, 0.95, vVar));
    albedo = treeNat * tint * tl * (0.80 + 0.36 * vVar) * shade;
    rough = 0.88;
  } else if (m == 15) { // far tree, baked from the near model: r light, g upward-facing, b distance from trunk
    vec4 tx = texture(uTreeArr, vec3(vUv, vAux));
    if (tx.a < 0.42) discard;
    species = floor(vAux / 4.0);
    baked = tx.rgb;
    leafLum = tx.r * 1.5;
    vec3 tint = species < 0.5 ? mix(vec3(0.90, 0.98, 0.90), vec3(1.08, 1.00, 0.80), smoothstep(0.72, 0.97, vVar) * 0.45)
      : (species > 1.5 && species < 2.5) ? mix(vec3(0.78, 0.92, 0.72), vec3(1.04, 0.94, 0.56), smoothstep(0.66, 0.96, vVar))
      : mix(vec3(1.02, 1.04, 0.92), vec3(1.34, 1.10, 0.60), smoothstep(0.70, 0.95, vVar));
    albedo = treeNat * tint * tx.r * 1.5 * (0.78 + 0.39 * vVar);
    if (species < 0.5) albedo *= mix(1.0, 0.46, smoothstep(7.4, 9.8, vLocalY));
    float bare = species < 0.5 ? 1.0 : (species < 1.5 ? 2.9 : (species < 2.5 ? 2.2 : 0.0));
    bark = (1.0 - smoothstep(bare - 0.35, bare + 0.15, vLocalY)) * (1.0 - smoothstep(0.30, 0.62, abs(vLocal.x)));
    albedo = mix(albedo, vec3(0.135, 0.105, 0.075) * (0.80 + 0.38 * vVar), bark);
    float cr = crownRadius(species, vLocalY);
    float side = clamp(vLocal.x, -cr, cr);
    float fwdZ = sqrt(max(cr * cr - side * side, 0.0));
    vec3 face = normalize(vNormal);
    vec3 rad = vec3(face.z, 0.0, -face.x) * side + face * fwdZ * 0.55;
    leafN = normalize(vec3(rad.x, 0.66 + max(vLocalY - 1.8, 0.0) * 0.11, rad.z));
    rough = 0.90;
  } else if (m == 17) { // lush grass tuft card (3-variant atlas, palette-matched)
    vec4 tx = texture(uGrassClumpTex, vUv);
    if (tx.a < 0.34) discard;
    float patchN0 = vnoise(bp.xz * 0.11 + 4.0);
    float lr = max(dot(tx.rgb, vec3(0.2126, 0.7152, 0.0722)), 0.01);
    float hgt = 1.0 - vUv.y;
    vec3 tint = mix(uGrassCol, uGrassCol * vec3(1.22, 1.11, 0.78), smoothstep(0.42, 0.85, patchN0) * 0.52);
    albedo = tint * (0.17 + 1.12 * lr) * mix(vec3(1.0), tx.rgb / lr, 0.18) * (0.82 + 0.34 * vVar) * mix(0.66, 1.04, smoothstep(0.0, 0.58, hgt));
    if (uSwamp > 0.5) albedo *= vec3(0.74, 0.84, 0.66);
    rough = 0.92;
  } else if (m == 3) { // rock: scanned stone on three planes, moss on damp tops, dust and shade at the base
    vec3 tw = pow(abs(N), vec3(4.0));
    tw /= tw.x + tw.y + tw.z;
    vec3 rp3 = bp * 0.42;
    vec4 rp = texture(uRockPattern, rp3.zy) * tw.x + texture(uRockPattern, rp3.xz) * tw.y + texture(uRockPattern, rp3.xy) * tw.z;
    vec3 scan = texAlb(1.0, rp3.zy) * tw.x + texAlb(1.0, rp3.xz) * tw.y + texAlb(1.0, rp3.xy) * tw.z;
    float broad = vnoise(bp.xz * 0.55 + bp.y * 0.4 + vVar * 11.0);
    float rockL = dot(uRockCol, vec3(0.2126, 0.7152, 0.0722));
    vec3 stone = mix(uRockCol, vec3(rockL) * vec3(1.02, 1.0, 0.96), 0.55) * mix(0.82, 1.16, vVar);
    albedo = stone * (0.52 + 0.80 * rp.r) * mix(0.84, 1.10, broad) * (0.70 + 0.36 * rp.a);
    vec3 vein = scan / vec3(0.232, 0.146, 0.084);
    float veinL = dot(vein, vec3(0.2126, 0.7152, 0.0722));
    albedo = mix(albedo, stone * mix(0.84, 1.10, broad) * clamp(mix(vec3(veinL), vein, 0.25), 0.25, 2.2), uTexOn * 0.80);
    N = normalize(N + (tw.x * vec3(0.0, rp.g - 0.5, rp.b - 0.5) + tw.y * vec3(rp.g - 0.5, 0.0, rp.b - 0.5) + tw.z * vec3(rp.g - 0.5, rp.b - 0.5, 0.0)) * 0.95);
    float damp = 1.0 - uStyle;
    float moss = smoothstep(0.42, 0.86, normalize(vNormal).y * 0.72 + broad * 0.42 + (rp.a - 0.5) * 0.35) * damp * (uSwamp > 0.5 ? 0.85 : 0.52);
    albedo = mix(albedo, mix(uGrassCol * 0.52, treeNat * 0.80, 0.5) * (0.62 + 0.62 * rp.r), moss);
    albedo *= mix(0.52, 1.0, smoothstep(0.02, 0.62, vLocalY));
    rough = mix(0.80, 0.95, moss);
  } else if (m == 4) { // plaster wall: physical-scale limewash + scanned rough plaster PBR
    vec2 wuv = projUV(vLocal, vLocalN, 0.62);
    float g1 = vnoise(wuv * 2.2 + vVar * 3.0);
    float g2 = vnoise(wuv * 11.0 + 4.0);
    float trowel = vnoise(wuv * 1.35 + 7.0);
    albedo = mix(vec3(0.95, 0.89, 0.77), vec3(0.84, 0.81, 0.74), vVar) * (0.88 + 0.14 * g1 + 0.06 * g2 + 0.06 * trowel);
    albedo *= mix(0.84, 1.0, smoothstep(0.0, 1.0, vLocalY));
    float stain = smoothstep(0.60, 0.94, vnoise(vec2(wuv.x * 1.4, wuv.y * 0.55) + 3.0));
    albedo *= 1.0 - 0.075 * stain;
    if (uStyle > 0.5) albedo = mix(albedo, mix(vec3(0.84, 0.66, 0.42), vec3(0.70, 0.51, 0.32), vVar) * (0.87 + 0.15 * g1 + 0.07 * g2 + 0.05 * trowel), 0.92);
    vec3 plA = texAlb(6.0, wuv);
    float plL = max(dot(plA, vec3(0.2126, 0.7152, 0.0722)), 0.004);
    vec3 plT = mix(albedo * clamp(plL / 0.247, 0.72, 1.32), lumMatch(albedo, plA), 0.30) * 1.03;
    albedo = mix(albedo, plT, uTexOn * 0.84);
    gMatUv = wuv; gMatLayer = 6.0; gMatK = 0.58;
    if (uStyle > 0.5) albedo = mix(albedo, albedo * vec3(1.06, 0.86, 0.62), 0.6);
    heightM = g1 * 0.004 + g2 * 0.003 + trowel * 0.003;
    rough = 0.88;
    bumpy = true;
  } else if (m == 5) { // stone masonry: projected scanned stone blocks
    vec2 wuv = projUV(vLocal, vLocalN, 1.0); // metres
    vec2 sq = vec2(wuv.x * 1.15, wuv.y * 2.0);
    float row = floor(sq.y);
    float rowJ = hash12(vec2(row, 3.7)) * 0.9;
    float colF = sq.x + rowJ + hash12(vec2(row, 9.1)) * 0.5;
    vec2 cell = vec2(floor(colF), row);
    vec2 f = vec2(fract(colF), fract(sq.y));
    float sh = hash12(cell + 3.1);
    float edge = smoothstep(0.0, 0.10, f.x) * smoothstep(1.0, 0.90, f.x) * smoothstep(0.0, 0.12, f.y) * smoothstep(1.0, 0.88, f.y);
    albedo = mix(vec3(0.33, 0.32, 0.30), vec3(0.63, 0.60, 0.54), sh) * (0.46 + 0.54 * edge) * (0.84 + 0.28 * vnoise(wuv * 2.1 + 1.7));
    albedo *= mix(0.74, 1.0, smoothstep(0.0, 1.2, vLocalY));
    if (uStyle > 0.5) albedo *= vec3(1.14, 1.0, 0.80);
    float moss = (1.0 - smoothstep(0.2, 1.4, vLocalY)) * smoothstep(0.42, 0.8, vnoise(wuv * 3.6 + 2.2));
    albedo = mix(albedo, vec3(0.15, 0.22, 0.09), moss * 0.28);
    vec2 stUv = wuv * 0.52;
    vec3 stA = texAlb(7.0, stUv);
    albedo = mix(albedo, mix(lumMatch(albedo, stA), stA, 0.42), uTexOn * 0.88);
    gMatUv = stUv; gMatLayer = 7.0; gMatK = 0.62;
    if (uStyle > 0.5) albedo *= vec3(1.10, 0.97, 0.80);
    heightM = edge * 0.008 + sh * 0.003;
    rough = 0.82;
    bumpy = true;
  } else if (m == 6) { // timber beam / frame: crisp projected planks
    vec2 wuv = projUV(vLocal, vLocalN, 1.05);
    float g1 = vnoise(wuv * 1.7 + vVar * 3.0);
    float g2 = vnoise(wuv * vec2(6.0, 15.0) + 2.0);
    float knot = smoothstep(0.82, 0.96, vnoise(wuv * 3.2 + 7.0));
    albedo = mix(vec3(0.115, 0.072, 0.042), vec3(0.285, 0.185, 0.105), g1 * 0.55 + g2 * 0.45);
    albedo *= 0.86 + 0.28 * vVar;
    albedo = mix(albedo, albedo * 0.58, knot * 0.50);
    vec3 tbA = texAlb(16.0, wuv);
    float tbL = max(dot(tbA, vec3(0.2126, 0.7152, 0.0722)), 0.008);
    float tbK = clamp(tbL / 0.129, 0.42, 2.1);
    albedo = mix(albedo, mix(albedo * tbK, tbA * 0.55 + albedo * tbK * 0.45, 0.25), uTexOn * 0.92);
    gMatUv = wuv; gMatLayer = 16.0; gMatK = 0.62;
    heightM = g1 * 0.005 + g2 * 0.003;
    rough = 0.80;
    bumpy = true;
  } else if (m == 7) { // roof shingles: procedural rows + projected scanned tile relief
    vec2 q = vec2(vUv.x * 9.5, vUv.y * 6.0);
    float row = floor(q.y);
    q.x += mod(row, 2.0) * 0.5 + hash12(vec2(row, 1.3)) * 0.16;
    vec2 cell = floor(q), f = fract(q);
    float th = hash12(cell + 5.0);
    float bevel = smoothstep(0.0, 0.10, f.y) * (0.66 + 0.34 * smoothstep(0.84, 1.0, f.y)) * smoothstep(0.0, 0.08, f.x) * smoothstep(1.0, 0.92, f.x);
    vec3 rc = mix(vec3(0.34, 0.33, 0.33), vec3(0.56, 0.35, 0.23), smoothstep(0.52, 0.95, vVar));
    if (uStyle > 0.5) rc = mix(vec3(0.50, 0.34, 0.22), vec3(0.68, 0.50, 0.32), vVar);
    rc *= 0.78 + 0.46 * th;
    float streak = vnoise(vec2(vUv.x * 17.0, vUv.y * 2.2 + th));
    rc *= 0.86 + 0.30 * streak;
    albedo = rc * (0.56 + 0.44 * bevel);
    float mossT = smoothstep(0.80, 0.98, streak) * (1.0 - bevel * 0.5) * (1.0 - smoothstep(0.0, 0.5, vUv.y));
    albedo = mix(albedo, vec3(0.29, 0.34, 0.21) * (0.6 + 0.6 * streak), mossT * 0.24);
    vec2 wuv = projUV(vLocal, vLocalN, 0.72);
    vec3 rfA = texAlb(8.0, wuv);
    vec3 rfT = mix(lumMatch(albedo, rfA), rfA * 1.04, 0.22);
    albedo = mix(albedo, rfT, uTexOn * 0.74);
    gMatUv = wuv; gMatLayer = 8.0; gMatK = 0.56;
    heightM = bevel * 0.016 + th * 0.004;
    rough = 0.72;
    bumpy = true;
  } else if (m == 8) { // thatch: layered straw rows + projected scanned thatch
    float st = vnoise(vec2(vUv.x * 42.0, vUv.y * 4.0 + bp.x * 0.3));
    float st2 = vnoise(vec2(vUv.x * 13.0 + 3.0, vUv.y * 11.0));
    albedo = mix(vec3(0.33, 0.24, 0.11), vec3(0.72, 0.58, 0.31), 0.34 + 0.5 * st2) * (0.62 + 0.58 * st);
    albedo *= mix(0.68, 1.0, smoothstep(0.0, 0.5, vUv.y));
    vec2 wuv = projUV(vLocal, vLocalN, 0.82);
    vec3 thA = texAlb(9.0, wuv);
    albedo = mix(albedo, mix(lumMatch(albedo, thA), thA * 1.28, 0.28), uTexOn * 0.82);
    gMatUv = wuv; gMatLayer = 9.0; gMatK = 0.55;
    heightM = st2 * 0.010 + st * 0.007;
    rough = 0.96;
    bumpy = true;
  } else if (m == 9) { // leaded window glass with linen curtains, warm interior at dusk
    float fr = smoothstep(0.0, 0.10, vUv.x) * smoothstep(1.0, 0.90, vUv.x) * smoothstep(0.0, 0.09, vUv.y) * smoothstep(1.0, 0.91, vUv.y);
    float paneVar = hash12(vec2(floor(vUv.x * 2.0) + floor(bp.y * 0.37), floor(vUv.y * 2.0) + vVar * 7.0));
    vec3 skyRef = uSkyAmb * (0.30 + 0.85 * (1.0 - vUv.y)) + uSunColor * 0.06;
    vec3 glass = vec3(0.016, 0.024, 0.036) + skyRef * 0.56 + vec3(0.015, 0.022, 0.034) * vUv.y + paneVar * 0.022;
    // Drapes gathered at the sides and across the lintel; folds read even in daylight.
    float sideC = max(smoothstep(0.30, 0.02, min(vUv.x, 1.0 - vUv.x)), smoothstep(0.30, 0.05, vUv.y) * 0.85);
    float folds = 0.66 + 0.34 * sin(vUv.x * 46.0 + vUv.y * 5.0 + paneVar * 3.0);
    vec3 curtainC = mix(vec3(0.46, 0.37, 0.27), vec3(0.62, 0.47, 0.31), paneVar) * (0.70 + 0.30 * folds);
    albedo = mix(glass, curtainC, sideC * 0.60);
    rough = mix(0.08, 0.92, sideC * 0.60);
    float room = 0.56 + 0.44 * vnoise(vec2(vUv.x * 3.0 + paneVar * 9.0, vUv.y * 2.2));
    emit = vec3(1.0, 0.57, 0.23) * uGlow * (1.85 + 0.70 * paneVar) * fr * room
      * (0.72 + 0.28 * (1.0 - abs(vUv.x - 0.5))) * mix(1.0, 0.68, sideC);
  } else if (m == 10) { // plank door with iron bands and studs (texture applied before iron overlays)
    vec2 drUv = projUV(vLocal, vLocalN, 1.10);
    float pl = vnoise(drUv * vec2(3.5, 8.0) + 1.5);
    float seam = smoothstep(0.94, 1.0, abs(fract(vUv.x * 5.0) - 0.5) * 2.0);
    float bandY = abs(fract(vUv.y * 3.0 + 0.25) - 0.5);
    float band = smoothstep(0.075, 0.042, bandY);
    float stud = smoothstep(0.055, 0.02, length(fract(vec2(vUv.x * 10.0 + 0.5, vUv.y * 3.0 + 0.25)) - 0.5)) * band;
    vec3 woodC = mix(vec3(0.12, 0.075, 0.043), vec3(0.30, 0.195, 0.11), pl);
    vec3 drA = texAlb(10.0, drUv);
    float drL = max(dot(drA, vec3(0.2126, 0.7152, 0.0722)), 0.008);
    float drK = clamp(drL / 0.043, 0.42, 2.1);
    woodC = mix(woodC, mix(woodC * drK, drA * 0.55 + woodC * drK * 0.45, 0.25), uTexOn * 0.92);
    albedo = woodC * (1.0 - 0.24 * seam);
    albedo = mix(albedo, vec3(0.055, 0.060, 0.066), band);
    albedo = mix(albedo, vec3(0.34, 0.32, 0.29), stud * 0.75);
    gMatUv = drUv; gMatLayer = 10.0; gMatK = 0.55;
    heightM = band * 0.006 + pl * 0.002;
    rough = 0.76;
    bumpy = true;
  } else if (m == 11) { // iron
    float r = vnoise(bp.xz * 4.0 + bp.y * 6.0);
    albedo = mix(vec3(0.055, 0.06, 0.07), vec3(0.28, 0.155, 0.09), smoothstep(0.6, 0.9, r) * 0.55) * (0.8 + 0.4 * r);
    heightM = r * 0.003;
    rough = 0.42 + 0.26 * smoothstep(0.6, 0.9, r);
    bumpy = true;
  } else if (m == 12) { // lantern glass
    float core = 1.0 - abs(vUv.x - 0.5) * 1.2 - abs(vUv.y - 0.5) * 0.6;
    albedo = vec3(0.24, 0.17, 0.08);
    rough = 0.3;
    emit = vec3(1.0, 0.68, 0.30) * (0.35 + 3.1 * uGlow) * (0.55 + 0.6 * max(core, 0.2));
  } else if (m == 14) { // well water: dark still pool with a soft sky reflection and slow ripples
    vec2 rp = vPos.xz * 3.2 + vec2(uTime * 0.11, -uTime * 0.07);
    float w1 = vnoise(rp), w2 = vnoise(rp * 2.3 + 7.1);
    vec3 Nw = normalize(vec3((w1 - 0.5) * 0.34 + (w2 - 0.5) * 0.10, 1.0, (vnoise(rp.yx * 1.1 + 3.7) - 0.5) * 0.34));
    N = Nw;
    vec3 Rw = reflect(-V, Nw);
    vec3 skyR = mix(uGroundAmb, uSkyAmb * 2.0, clamp(Rw.y * 0.55 + 0.45, 0.0, 1.0));
    albedo = mix(vec3(0.012, 0.032, 0.036), skyR * vec3(0.42, 0.56, 0.62), 0.58 + 0.18 * w2);
    rough = 0.06;
  } else if (m == 36) { // window flower box: trailing greenery with red and cream blossoms
    float n1 = vnoise(vPos.xz * 11.0 + vPos.y * 5.0 + vVar * 3.0);
    float n2 = vnoise(vPos.xz * 23.0 - vPos.y * 9.0 + vVar);
    float n3 = vnoise(vPos.xz * 17.0 + vPos.y * 19.0 + vVar * 7.0);
    vec3 green = mix(vec3(0.075, 0.165, 0.045), vec3(0.24, 0.40, 0.10), smoothstep(0.25, 0.85, n1));
    vec3 petals = mix(vec3(0.86, 0.18, 0.14), vec3(0.95, 0.82, 0.50), smoothstep(0.62, 0.9, n3));
    float bloom = smoothstep(0.70, 0.86, n2) * smoothstep(0.30, 0.55, n1);
    float trail = smoothstep(0.38, 0.72, vLocal.y);
    albedo = mix(vec3(0.10, 0.075, 0.045), mix(green, petals, bloom * 0.9), trail * 0.86);
    rough = 0.78;
    heightM = n2 * 0.01;
  } else if (m == 13) { // crates / planks: projected planks + slat pattern from face UV
    vec2 crUv = projUV(vLocal, vLocalN, 1.0);
    float g = vnoise(crUv * vec2(3.5, 5.5) + vVar * 2.0);
    float g2 = vnoise(crUv * 11.0 + 3.0);
    float slat = 0.82 + 0.18 * smoothstep(0.0, 0.08, abs(fract(vUv.y * 4.0) - 0.5));
    float seam = smoothstep(0.95, 1.0, abs(fract(vUv.x * 3.0) - 0.5) * 2.0);
    vec3 woodC = mix(vec3(0.15, 0.094, 0.054), vec3(0.34, 0.225, 0.13), g * 0.65 + g2 * 0.35) * slat * (1.0 - 0.22 * seam);
    vec3 crA = texAlb(10.0, crUv);
    float crL = max(dot(crA, vec3(0.2126, 0.7152, 0.0722)), 0.008);
    float crK = clamp(crL / 0.043, 0.42, 2.1);
    albedo = mix(woodC, mix(woodC * crK, crA * 0.50 + woodC * crK * 0.50, 0.22), uTexOn * 0.92);
    gMatUv = crUv; gMatLayer = 10.0; gMatK = 0.58;
    heightM = g * 0.004 + g2 * 0.002;
    rough = 0.82;
    bumpy = true;
  } else if (m == 18) { // painted slatted shutters (projected wood detail, face-UV slats)
    vec3 paint = mix(vec3(0.17, 0.36, 0.30), vec3(0.48, 0.21, 0.14), smoothstep(0.45, 0.8, vVar));
    float slat = smoothstep(0.0, 0.10, abs(fract(vUv.y * 7.0) - 0.5) * 2.0);
    vec2 shUv = projUV(vLocal, vLocalN, 1.25);
    float grain = vnoise(shUv * vec2(5.0, 9.0) + vVar * 4.0);
    albedo = paint * (0.70 + 0.55 * slat) * (0.84 + 0.28 * grain);
    albedo *= mix(0.74, 1.0, smoothstep(0.0, 0.25, vUv.y));
    vec3 shT = texAlb(10.0, shUv);
    float shL = max(dot(shT, vec3(0.2126, 0.7152, 0.0722)), 0.01);
    albedo = mix(albedo, paint * clamp(shL / 0.115, 0.52, 1.60) * (0.70 + 0.45 * slat), uTexOn * 0.84);
    gMatUv = shUv; gMatLayer = 10.0; gMatK = 0.55;
    heightM = slat * 0.006 + grain * 0.002;
    rough = 0.74;
    bumpy = true;
  } else if (m == 19) { // cattails and reeds (wetland margin cards)
    vec4 tx = texture(uWaterPlant, vUv);
    if (tx.a < 0.34) discard;
    albedo = tx.rgb * vec3(0.32, 0.46, 0.28) * (0.82 + 0.28 * vVar) * mix(0.74, 1.04, smoothstep(0.0, 1.5, vLocalY));
    rough = 0.86;
  } else if (m == 20) { // floating lily pads
    vec4 tx = texture(uWaterPlant, vUv);
    if (tx.a < 0.40) discard;
    albedo = tx.rgb * vec3(0.70, 0.92, 0.66) * (0.86 + 0.30 * vVar);
    rough = 0.30;
  } else if (m == 21) { // forest fern clump
    vec4 tx = texture(uFernTex, vUv);
    if (tx.a < 0.36) discard;
    float tl = clamp(dot(tx.rgb, vec3(0.30, 0.58, 0.12)) * 1.42, 0.0, 1.35);
    albedo = treeNat * vec3(0.86, 1.08, 0.80) * tl * (0.80 + 0.40 * vVar) * mix(0.62, 1.04, smoothstep(0.05, 0.95, vLocalY));
    rough = 0.90;
  } else if (m == 23) { // swamp willow / cypress canopy (olive green, mossy)
    vec4 tx = texture(uFoliage2, vUv);
    if (tx.a < 0.36) discard;
    float tl = clamp(dot(tx.rgb, vec3(0.30, 0.58, 0.12)) * 1.42, 0.0, 1.35);
    leafLum = tl;
    vec3 tintS = mix(vec3(0.78, 0.92, 0.72), vec3(1.04, 0.94, 0.56), smoothstep(0.66, 0.96, vVar));
    albedo = treeNat * tintS * tl * (0.80 + 0.36 * vVar) * mix(0.66, 1.06, smoothstep(1.2, 6.0, vLocalY));
    rough = 0.90;
  } else if (m == 30) { // world-fixed lush grass tussock (3-variant atlas)
    vec4 tx = texture(uGrassTuftTex, vUv);
    if (tx.a < 0.34) discard;
    float lr = max(dot(tx.rgb, vec3(0.2126, 0.7152, 0.0722)), 0.01);
    float hgt = 1.0 - vUv.y;
    float patchN0 = vnoise(bp.xz * 0.11 + 4.0);
    vec3 tint = mix(uGrassCol, uGrassCol * vec3(1.16, 1.09, 0.82), smoothstep(0.42, 0.85, patchN0) * 0.42);
    albedo = tint * (0.17 + 1.12 * lr) * mix(vec3(1.0), tx.rgb / lr, 0.18) * (0.84 + 0.30 * vVar) * mix(0.66, 1.04, smoothstep(0.0, 0.58, hgt));
    if (uSwamp > 0.5) albedo *= vec3(0.78, 0.88, 0.70);
    rough = 0.92;
  } else if (m == 31) { // marsh herb clump: slender serrated leaves + tiny pale blossoms
    float h = 1.0 - vUv.y;
    float x = vUv.x - 0.5;
    float mask = 0.0;
    float blossom = 0.0;
    float tone = 0.0;
    for (int i = 0; i < 5; i++) {
      float fi = (float(i) - 2.0) * 0.5;
      float len = 0.70 + 0.18 * (1.0 - abs(fi)) + 0.06 * sin(vVar * 15.0 + float(i) * 2.3);
      float t = clamp(h / len, 0.0, 1.0);
      float bend = fi * 0.34 * t * t + fi * 0.04;
      float w = 0.070 * sin(3.14159265 * t) * (0.70 + 0.30 * sin(t * 30.0 + vVar * 7.0));
      float lf = smoothstep(w, w * 0.30, abs(x - bend)) * step(h, len);
      if (lf > mask) { mask = lf; tone = t; }
      if (i == 0 || i == 4) {
        float bl = length(vec2((x - fi * 0.34) * 1.6, h - len - 0.02));
        blossom = max(blossom, smoothstep(0.034, 0.012, bl));
      }
    }
    if (mask < 0.38 && blossom < 0.38) discard;
    vec3 leafC = mix(vec3(0.026, 0.058, 0.028), vec3(0.082, 0.158, 0.062), clamp(tone, 0.0, 1.0));
    float vein = vnoise(vec2(vUv.x * 14.0, h * 7.0) + vVar * 6.0);
    vec3 petal = vec3(0.88, 0.82, 0.62);
    albedo = mix(leafC * (0.84 + 0.32 * vein), petal, blossom);
    rough = mix(0.88, 0.58, blossom);
    emit = vec3(0.62, 0.48, 0.24) * blossom * (0.22 + 0.18 * uGlow);
  } else if (m == 32) { // bramble slime: glossy moss body with ember eyes (uv.x = 1 marks eyes)
    float spots = vnoise(vLocal.xz * 5.5 + vVar * 9.0 + vLocal.y * 2.5);
    float core = smoothstep(0.05, 0.8, vLocal.y);
    vec3 bodyC = mix(vec3(0.030, 0.082, 0.046), vec3(0.15, 0.33, 0.13), spots * 0.75 + core * 0.35);
    bodyC *= mix(0.70, 1.0, smoothstep(-0.25, 0.35, vLocal.y));
    albedo = bodyC;
    rough = 0.24;
    if (vUv.x > 0.5) {
      albedo = vec3(1.0, 0.66, 0.20);
      rough = 0.16;
      emit = vec3(1.75, 0.72, 0.14);
    }
    float flash = clamp(vAux, 0.0, 1.0);
    albedo = mix(albedo, vec3(1.0, 0.92, 0.78), flash * 0.78);
    emit += vec3(1.0, 0.85, 0.6) * flash * 0.55;
    heightM = spots * 0.012;
    bumpy = true;
  } else if (m == 33) { // villagers (kind 31): role costumes, natural skin/fabric/leather/metal shading
    float vr = floor(vVar + 0.5);
    int role = int(mod(vr, 8.0));
    int variant = int(mod(floor(vr / 8.0), 2.0));
    int part = int(vAux + 0.5);
    float vf = float(variant);
    float weave = vnoise(vLocal.xz * 42.0 + vLocal.y * 27.0 + vVar * 5.0);
    float grain = vnoise(vLocal.xz * 17.0 + vLocal.y * 19.0 + 2.3);
    vec3 skinC = vec3(0.62, 0.43, 0.31);
    vec3 tunicC = vec3(0.11, 0.18, 0.13);
    vec3 accentC = vec3(0.55, 0.43, 0.23);
    vec3 hairC = vec3(0.14, 0.09, 0.06);
    vec3 legC = vec3(0.13, 0.11, 0.09);
    vec3 metalC = vec3(0.55, 0.43, 0.20);
    vec3 eyeC = vec3(0.20, 0.14, 0.08);
    if (role == 0) { // Elder · midnight wool, antique gold stole, silver hair and beard
      skinC = vec3(0.68, 0.51, 0.40); tunicC = vec3(0.10, 0.13, 0.18); accentC = vec3(0.065, 0.085, 0.135);
      hairC = mix(vec3(0.60, 0.59, 0.56), vec3(0.44, 0.43, 0.42), vf); legC = vec3(0.075, 0.075, 0.085);
      metalC = vec3(0.64, 0.47, 0.18); eyeC = vec3(0.16, 0.22, 0.28);
    } else if (role == 1) { // Herbalist · forest green, cream linen/straw, chestnut hair
      skinC = vec3(0.60, 0.42, 0.30); tunicC = vec3(0.085, 0.21, 0.105); accentC = vec3(0.67, 0.58, 0.38);
      hairC = mix(vec3(0.33, 0.17, 0.08), vec3(0.15, 0.085, 0.05), vf); legC = vec3(0.17, 0.12, 0.08);
      metalC = vec3(0.58, 0.47, 0.21); eyeC = vec3(0.24, 0.32, 0.14);
    } else if (role == 2) { // Smith · umber tunic, dark leather apron, coal or iron-grey hair
      skinC = vec3(0.54, 0.35, 0.24); tunicC = vec3(0.24, 0.15, 0.09); accentC = vec3(0.105, 0.072, 0.048);
      hairC = mix(vec3(0.08, 0.06, 0.05), vec3(0.36, 0.34, 0.31), vf); legC = vec3(0.10, 0.10, 0.11);
      metalC = vec3(0.50, 0.52, 0.54); eyeC = vec3(0.20, 0.13, 0.07);
    } else if (role == 3) { // Wayfarer · deep teal, rust or olive hood/scarf, travel pack
      skinC = vec3(0.58, 0.39, 0.27); tunicC = vec3(0.055, 0.15, 0.20);
      accentC = mix(vec3(0.53, 0.22, 0.10), vec3(0.28, 0.30, 0.12), vf);
      hairC = mix(vec3(0.17, 0.10, 0.06), vec3(0.40, 0.28, 0.15), vf); legC = vec3(0.12, 0.12, 0.13);
      metalC = vec3(0.55, 0.40, 0.18); eyeC = vec3(0.20, 0.27, 0.22);
    } else if (role == 4) { // Child · burnt orange, cream cap and neckerchief
      skinC = vec3(0.72, 0.52, 0.40); tunicC = vec3(0.42, 0.18, 0.08); accentC = vec3(0.76, 0.66, 0.48);
      hairC = mix(vec3(0.58, 0.42, 0.20), vec3(0.20, 0.12, 0.07), vf); legC = vec3(0.12, 0.09, 0.07);
      metalC = vec3(0.62, 0.48, 0.28); eyeC = mix(vec3(0.22, 0.34, 0.42), vec3(0.24, 0.16, 0.09), vf);
    } else { // Villager · plum tunic, tan or sage apron/kerchief, wicker basket
      skinC = vec3(0.63, 0.44, 0.31); tunicC = vec3(0.25, 0.12, 0.15);
      accentC = mix(vec3(0.60, 0.47, 0.31), vec3(0.28, 0.34, 0.22), vf);
      hairC = mix(vec3(0.14, 0.09, 0.06), vec3(0.35, 0.15, 0.08), vf); legC = vec3(0.15, 0.12, 0.09);
      metalC = vec3(0.48, 0.36, 0.18); eyeC = vec3(0.25, 0.18, 0.10);
    }
    skinC *= 0.88 + 0.22 * vf;
    tunicC *= 0.86 + 0.26 * vf;
    accentC *= 0.90 + 0.18 * vf;
    if (part == 0) {
      albedo = skinC * (0.93 + 0.08 * grain);
      rough = 0.56;
      npcRim = 1.0;
    } else if (part == 1) {
      albedo = tunicC * (0.80 + 0.30 * weave) * (0.92 + 0.16 * grain);
      rough = 0.88; heightM = weave * 0.005; bumpy = true;
    } else if (part == 2) {
      albedo = accentC * (0.84 + 0.24 * weave) * (0.90 + 0.20 * grain);
      rough = (role == 2) ? 0.62 : 0.82; heightM = weave * 0.004; bumpy = true;
    } else if (part == 3) {
      albedo = hairC * (0.78 + 0.38 * vnoise(vec2(vLocal.x * 55.0, vLocal.y * 18.0) + vVar));
      rough = 0.58;
    } else if (part == 4) {
      albedo = vec3(0.12, 0.08, 0.048) * (0.82 + 0.28 * grain);
      rough = 0.60; heightM = grain * 0.004; bumpy = true;
    } else if (part == 5) {
      albedo = legC * (0.84 + 0.24 * weave);
      rough = 0.88; heightM = weave * 0.004; bumpy = true;
    } else if (part == 6) {
      albedo = vec3(0.82, 0.80, 0.75);
      rough = 0.22;
    } else if (part == 7) {
      albedo = eyeC;
      rough = 0.20;
    } else if (part == 8) {
      albedo = mix(hairC, vec3(0.62), 0.22) * (0.80 + 0.30 * grain);
      rough = 0.66;
    } else {
      albedo = metalC * (0.88 + 0.20 * grain);
      rough = (role == 0 || role == 2 || role == 3) ? 0.32 : 0.68;
    }
  } else if (m == 34) { // ichor droplet (kind 32): glossy dark crimson
    float n = vnoise(vLocal.xz * 12.0 + vLocal.y * 5.0 + vVar * 3.0);
    albedo = mix(vec3(0.16, 0.008, 0.014), vec3(0.46, 0.025, 0.040), n);
    rough = 0.14;
    emit = vec3(0.08, 0.004, 0.006) * (0.55 + 0.45 * n);
  } else if (m == 35) { // ground stain (kind 33): wet dark crimson pool with noisy spokes
    vec2 c = vUv - 0.5;
    float rr = clamp(length(c) * 2.0, 0.0, 1.0);
    float spokes = vnoise(c * 11.0 + vVar * 9.0);
    if (rr > 0.52 + 0.46 * vnoise(c * 7.0 + vVar * 23.0) + 0.12 * vnoise(c * 24.0)) discard;
    albedo = mix(vec3(0.075, 0.004, 0.007), vec3(0.022, 0.003, 0.005), smoothstep(0.15, 0.85, rr));
    albedo *= 0.72 + 0.55 * spokes;
    rough = 0.58;
  } else {
    albedo = uGrassCol * (0.6 + 0.4 * vVar); rough = 0.95;
  }
  if (bumpy) N = bumpNormal(N, vPos, heightM, 0.64);
  if (uTexOn > 0.5 && gMatK > 0.0) {
    vec4 gm = texture(uMatArr, vec3(gMatUv, gMatLayer));
    rough = mix(rough, clamp(gm.b, 0.16, 1.0), gMatK * uTexOn);
    albedo *= mix(1.0, mix(0.74, 1.08, gm.a), gMatK * uTexOn * 0.9);
    if (bumpy) N = bumpNormalUV(N, vPos, gMatUv, gm.rg * 2.0 - 1.0, gMatK * 0.82 * uTexOn);
  }

  // Winter: snow settles on roofs, stone caps and upward-facing surfaces; foliage gets a dusting.
  // It follows the shape underneath, not the fine relief, so tile joints do not show through as dark specks.
  vec3 faceN = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
  float snowTop = smoothstep(0.22, 0.68, mix(faceN.y, N.y, 0.15));
  float snowAlt = smoothstep(uSnowLine - 6.0, uSnowLine + 3.0, vPos.y);
  float snowW = max(uSnowCover, snowAlt) * snowTop;
  if (foliage) {
    snowW = max(uSnowCover * 0.42 * smoothstep(1.0, 6.5, vLocalY), snowAlt * (0.25 + 0.35 * N.y));
    if (m == 1 || m == 2 || m == 15 || m == 23) {
      // Snow lies along the lit tops of boughs and in clumps over a leafy crown, never as a solid sheet.
      bool needle = m == 1 || (m == 15 && species < 0.5);
      float lay = needle ? (m == 15 ? baked.g : smoothstep(0.10, 0.60, N.y)) : smoothstep(0.30, 0.85, leafN.y);
      if (needle) lay = max(lay * 0.95, smoothstep(8.6, 10.2, vLocalY) * 0.7);
      float clump = vnoise(vPos.xz * 1.7 + vPos.y * 1.3) * 0.75 + vnoise(vPos.zy * 5.3) * 0.25;
      snowW = max(uSnowCover, snowAlt) * lay * (1.0 - bark) * smoothstep(0.30, 0.62, clump * 0.62 + (needle ? 0.18 + leafLum * 0.16 : leafLum * 0.62));
    }
  }
  if (m == 9 || m == 12 || m == 14) snowW *= 0.12;
  if (m == 36) snowW *= 0.30;
  if (m == 19 || m == 20) snowW *= 0.22;
  if (m == 18) snowW *= 1.1;
  if (m == 31 || m == 32) snowW *= 0.15;
  if (m >= 33) snowW = 0.0;
  albedo = mix(albedo, uSnowCol * 0.94, snowW * 0.86);
  rough = mix(rough, 0.55, snowW * 0.78);
  if (!foliage) N = normalize(mix(N, faceN, clamp(snowW, 0.0, 1.0) * 0.85));

  float sh = shadowFactor(vShadow, N, uSunDir) * cloudShadow(vPos) * terrainHorizon(vPos + N * 0.25, 46.0);
  vec3 col;
  if (foliage) {
    // Leaf cards: wrap-lit canopy with bent normals, upward sky fill, height AO and backlit translucency.
    vec3 Nf = normalize(leafN + vec3(0.0, 0.18, 0.0));
    float ndl = clamp(dot(Nf, uSunDir) * 0.70 + 0.30, 0.0, 1.0);
    float sunUp = 0.58 + 0.42 * clamp(uSunDir.y + 0.28, 0.0, 1.0);
    // How close this leaf is to the outside of its crown: 0 at the trunk, 1 at the silhouette.
    float outer = smoothstep(0.18, 2.30, length(vLocal.xz));
    if (m == 1) outer = smoothstep(0.15, 0.95, length(vLocal.xz) / crownRadius(0.0, vLocalY));
    else if (m == 2 && vAux < 14.5) outer = smoothstep(0.30, 1.05, length((vLocal - vec3(0.0, 4.6, 0.0)) * vec3(0.40, 0.46, 0.40)));
    else if (m == 15) outer = baked.b;
    float heightT = smoothstep(0.4, 7.0, vLocalY);
    float aoF;
    if (m == 17 || m == 19 || m == 30 || m == 31) aoF = mix(0.78, 1.04, smoothstep(0.0, 1.4, vLocalY));
    else if (m == 21) aoF = mix(0.68, 1.02, smoothstep(0.05, 0.95, vLocalY));
    else aoF = mix(0.52, 1.0, outer) * mix(0.70, 1.0, heightT);
    // Sunlight passing through leaves turns warmer; needles and willow less so than broad leaves.
    bool willow = m == 23 || species == 2.0 || (m == 2 && vAux > 21.5);
    vec3 glowTint = m == 1 || species == 0.0 ? vec3(1.10, 1.0, 0.70) : (willow ? vec3(1.06, 0.92, 0.66) : mix(vec3(1.16, 1.02, 0.64), vec3(1.05, 1.0, 0.82), uStyle));
    vec3 lit = albedo * mix(glowTint, vec3(1.0), max(snowW, bark));
    col = lit * uSunColor * ndl * sh * sunUp * 0.90 + albedo * vec3(1.04, 1.0, 0.80) * (uSkyAmb * (0.42 + 0.20 * Nf.y) + uGroundAmb * 0.34) * aoF;
    // Proximity scattering: shaded inner leaves bounce warm sky light between neighbours, while outer
    // leaves and tips carry the bright backlit silhouette.
    float inner = (m > 15) ? 0.0 : (1.0 - outer) * (1.0 - heightT * 0.35);
    col += albedo * uSkyAmb * inner * 0.17 + albedo * uGroundAmb * (1.0 - heightT) * 0.12;
    float back = pow(clamp(dot(-V, uSunDir), 0.0, 1.0), 2.3);
    float rimV = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 2.0);
    col += lit * uSunColor * (back * (0.28 + 0.42 * outer) + rimV * (0.08 + 0.08 * outer)) * sh * mix(0.48, 1.0, max(heightT, outer));
    col += lampLight(albedo, N, vPos);
  } else {
    col = pbrLight(albedo, rough, N, V, uSunDir, uSunColor, sh, uSkyAmb, uGroundAmb);
    col += lampLight(albedo, N, vPos);
  }
  col += emit;
  if (npcRim > 0.5) {
    // Soft skin rim from sky and grazing sun keeps faces readable and alive in shade.
    float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.4);
    col += (uSkyAmb * 0.55 + uSunColor * max(dot(N, uSunDir), 0.0) * 0.22) * fres * 0.42;
  }
  float dist = length(vPos - uCamPos);
  float hf = exp(-max(vPos.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyFog(vdir);
  col = mix(col, fogCol, clamp(fog, 0.0, 0.92));
  o = vec4(col, 1.0);
}`;

const VS_CHARACTER = `#version 300 es
precision highp float;
precision highp sampler2D;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUv;
layout(location=3) in vec4 aJoints;
layout(location=4) in vec4 aWeights;
uniform mat4 uViewProj, uLightVP, uModel;
uniform sampler2D uJoints; // RGBA32F 260xN: 4 columns per joint, row = character slot
uniform int uJointRow;
out vec3 vPos, vNormal;
out vec2 vUv;
out vec4 vShadow;
mat4 jointMat(int j) {
  int x = j * 4;
  return mat4(
    texelFetch(uJoints, ivec2(x + 0, uJointRow), 0),
    texelFetch(uJoints, ivec2(x + 1, uJointRow), 0),
    texelFetch(uJoints, ivec2(x + 2, uJointRow), 0),
    texelFetch(uJoints, ivec2(x + 3, uJointRow), 0));
}
void main(){
  mat4 skin = aWeights.x * jointMat(int(aJoints.x + 0.5))
            + aWeights.y * jointMat(int(aJoints.y + 0.5))
            + aWeights.z * jointMat(int(aJoints.z + 0.5))
            + aWeights.w * jointMat(int(aJoints.w + 0.5));
  vec3 sp = (skin * vec4(aPos, 1.0)).xyz;
  vec3 sn = mat3(skin) * aNormal;
  vec3 world = (uModel * vec4(sp, 1.0)).xyz;
  vec3 n = normalize(mat3(uModel) * sn);
  vPos = world; vNormal = n; vUv = aUv;
  vShadow = uLightVP * vec4(world + n * 0.12, 1.0);
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FS_CHARACTER = `#version 300 es
precision highp float;
in vec3 vPos, vNormal;
in vec2 vUv;
in vec4 vShadow;
out vec4 o;
uniform sampler2D uAlbedo, uNormal, uOrm, uHeightTex;
uniform vec3 uFactor, uSkyAmb, uGroundAmb;
uniform float uRoughness, uMetallic, uFogDensity, uFogHeight, uWaterLevel, uSize, uHurt;
${GLSL_SKY}
${GLSL_CLOUD_SHADOW}
${GLSL_SHADOW}
${GLSL_TERRAIN_SHADOW}
${GLSL_LAMPS}
${GLSL_PBR}
vec3 bumpNormalUV(vec3 N, vec3 p, vec2 uv, vec2 nxy, float strength) {
  vec3 dpdx = dFdx(p), dpdy = dFdy(p);
  vec2 duvdx = dFdx(uv), duvdy = dFdy(uv);
  vec3 T = dpdx * duvdy.y - dpdy * duvdx.y;
  vec3 B = dpdy * duvdx.x - dpdx * duvdy.x;
  float lt = length(T), lb = length(B);
  if (lt < 1e-7 || lb < 1e-7) return N;
  T = normalize(T / lt - N * dot(N, T / lt));
  vec3 Bc = cross(N, T);
  B = normalize(B / lb);
  B = Bc * sign(dot(Bc, B) + 1e-5);
  return normalize(N + (T * nxy.x + B * nxy.y) * strength);
}
void main(){
  // Bodies pressed against the lens thin out so a crowd never blinds the player.
  float lens = distance(uCamPos, vPos);
  if (lens < 1.5 && fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) > smoothstep(0.65, 1.5, lens)) discard;
  vec3 albedo = texture(uAlbedo, vUv).rgb * uFactor;
  vec4 orm = texture(uOrm, vUv);
  float rough = clamp(orm.g * uRoughness, 0.06, 1.0);
  float metal = clamp(orm.b * uMetallic, 0.0, 1.0);
  vec3 N = normalize(vNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - vPos);
  vec2 nxy = (texture(uNormal, vUv).xy * 2.0 - 1.0) * 0.85;
  vec3 Nm = bumpNormalUV(N, vPos, vUv, nxy, 1.0);
  float sh = shadowFactor(vShadow, Nm, uSunDir) * cloudShadow(vPos) * terrainHorizon(vPos + Nm * 0.25, 46.0);
  vec3 col = pbrLight(albedo, rough, Nm, V, uSunDir, uSunColor, sh, uSkyAmb, uGroundAmb);
  col += lampLight(albedo, Nm, vPos);
  // Soft skin/fabric rim keeps faces readable in shade; baked AO from the packed ORM map grounds folds.
  float fres = pow(1.0 - clamp(dot(Nm, V), 0.0, 1.0), 2.4);
  col += (uSkyAmb * 0.5 + uSunColor * max(dot(Nm, uSunDir), 0.0) * 0.18) * fres * 0.30;
  col *= mix(1.0, orm.r, 0.35);
  if (metal > 0.5) col = mix(col, albedo * (uSunColor * 0.3 + uSkyAmb * 0.7), 0.35);
  // A struck body flushes along its outline and keeps its own cloth and skin readable.
  float struck = clamp(uHurt, 0.0, 1.0);
  col = mix(col, col * vec3(1.55, 0.62, 0.55), struck * 0.45) + vec3(0.80, 0.07, 0.04) * pow(1.0 - max(dot(Nm, V), 0.0), 3.0) * struck * 0.55;
  float dist = length(vPos - uCamPos);
  float hf = exp(-max(vPos.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyFog(vdir);
  col = mix(col, fogCol, clamp(fog, 0.0, 0.92));
  o = vec4(col, 1.0);
}`;

const VS_BIRDS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=4) in vec2 aWing; // x = wing weight (0 root .. 1 tip), y = tone (0 back .. 1 belly)
layout(location=5) in vec2 aUv;   // >= 0: feathered wing atlas; < 0: solid body/tail facet
layout(location=1) in vec3 iPos;
layout(location=2) in vec3 iVel;
layout(location=3) in vec2 iMisc; // wing phase, kind (0 swift, 1 gull, 2 raptor)
uniform mat4 uViewProj;
out vec3 vWorld;
out float vKind, vWing, vTone;
out vec2 vUv;
void main(){
  float phase = iMisc.x, kind = iMisc.y;
  vec3 v = iVel; float vy = v.y; v.y = 0.0;
  float vl = length(v);
  v = vl > 0.01 ? v / vl : vec3(0.0, 0.0, 1.0);
  float c = v.z, s = v.x; // yaw so local +z aligns with velocity
  float wing = aWing.x;
  // Long glides with occasional flutter bursts; raptors soar, swifts flutter more.
  float glideWave = sin(phase * 0.17 + iPos.x * 0.13 + kind * 2.1);
  float glide = smoothstep(-0.10, 0.55, glideWave);
  // Swifts flutter in short bursts, gulls alternate, raptors spend most of the cycle soaring.
  float glideAmt = mix(0.62, 0.95, clamp(kind * 0.5, 0.0, 1.0));
  float flutter = 1.0 - glide * glideAmt;
  float flap = sin(phase - wing * 1.05) * (0.56 + 0.05 * kind) * flutter;
  // Raised dihedral during glides; outer wing lags the inner wing for a natural whip.
  float dihedral = 0.06 + 0.20 * glide + 0.05 * kind;
  float ly = aPos.y + (flap + dihedral) * wing * 1.15;
  vec3 lp = vec3(aPos.x, ly, aPos.z + wing * abs(aPos.x) * 0.10);
  // Gentle bank into the circling turn (roll around the forward axis), strongest in glides.
  float bank = sin(phase * 0.13 + iPos.x * 0.08 + kind * 1.7) * (0.20 + 0.06 * kind) * (0.45 + 0.55 * glide);
  float cb = cos(bank), sb = sin(bank);
  lp = vec3(lp.x * cb - lp.y * sb, lp.x * sb + lp.y * cb, lp.z);
  // Nose follows a clamped climb angle so birds never point straight up or divebomb.
  float pa = clamp(vy * 0.055, -0.22, 0.22);
  float cp = cos(pa), sp = sin(pa);
  lp = vec3(lp.x, lp.y * cp + lp.z * sp, -lp.y * sp + lp.z * cp);
  float scale = 0.42 + kind * 0.15;
  vec3 rp = vec3(lp.x * c + lp.z * s, lp.y, -lp.x * s + lp.z * c) * scale;
  vec3 world = iPos + rp;
  vWorld = world; vKind = kind; vWing = wing; vTone = aWing.y; vUv = aUv;
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FS_BIRDS = `#version 300 es
precision highp float;
in vec3 vWorld;
in float vKind, vWing, vTone;
in vec2 vUv;
out vec4 o;
uniform sampler2D uBirdTex;
uniform vec3 uCamPos, uSkyAmb;
uniform float uFogDensity, uFogHeight, uWaterLevel;
${GLSL_NOISE}
${GLSL_SKY}
void main(){
  // Three readable species: dark swifts, pale gulls with grey wings, warm brown soaring raptors.
  vec3 swiftC = mix(vec3(0.040, 0.046, 0.064), vec3(0.40, 0.41, 0.45), smoothstep(0.45, 0.95, vTone) * 0.55);
  vec3 gullC = mix(vec3(0.36, 0.40, 0.45), vec3(0.78, 0.80, 0.83), smoothstep(0.30, 0.72, vTone));
  vec3 hawkC = mix(vec3(0.24, 0.16, 0.095), vec3(0.58, 0.45, 0.28), smoothstep(0.30, 0.90, vTone) * 0.85);
  vec3 base = vKind < 0.5 ? swiftC : (vKind < 1.5 ? gullC : hawkC);
  if (vUv.x >= 0.0) {
    vec4 t = texture(uBirdTex, vec2(clamp(vUv.x, 0.01, 0.49), clamp(vUv.y, 0.01, 0.99)));
    if (t.a < 0.30) discard;
    vec3 speciesTint = vKind < 0.5 ? vec3(0.30, 0.32, 0.38) : (vKind < 1.5 ? vec3(0.80, 0.83, 0.86) : vec3(1.0, 0.76, 0.50));
    // White wing bars on gulls, dark shoulders on swifts.
    base = t.rgb * speciesTint;
  }
  base *= 1.0 + 0.20 * smoothstep(0.55, 1.0, vWing);
  float sunAmt = clamp(uSunDir.y * 1.3 + 0.2, 0.18, 1.0);
  vec3 col = base * (uSkyAmb * 0.85 + uSunColor * (0.10 + 0.16 * sunAmt) * (0.55 + 0.45 * vTone));
  float dist = length(vWorld - uCamPos);
  float hf = exp(-max(vWorld.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf) * 1.25);
  col = mix(col, skyFog(normalize(vWorld - uCamPos)), clamp(fog, 0.0, 0.88));
  o = vec4(col, 1.0);
}`;

const VS_FX = `#version 300 es
layout(location=0) in vec2 aCorner;
layout(location=1) in vec4 iPosSize;
layout(location=2) in vec4 iMisc; // mode (0 smoke, 1 glow), phase, variation, intensity
uniform mat4 uViewProj;
uniform vec3 uCamRight, uCamUp;
uniform float uTime;
out vec2 vUv;
out vec4 vMisc;
out vec3 vWorld;
void main(){
  float mode = iMisc.x;
  vec3 center = iPosSize.xyz;
  float size = iPosSize.w;
  vec2 c = aCorner;
  if (mode < 0.5) {
    float rise = fract(uTime * 0.036 + iMisc.y);
    center.y += rise * size * 4.1;
    center.x += (iMisc.z - 0.5) * rise * 3.2 + sin(uTime * 0.55 + iMisc.y * 11.0) * rise * 1.7;
    center.z += cos(uTime * 0.42 + iMisc.y * 7.0) * rise * 1.3;
    float grow = mix(0.14, 1.02, rise);
    vec3 side = normalize(vec3(uCamRight.x, 0.0, uCamRight.z) + vec3(0.0001, 0.0, 0.0));
    vec3 world = center + side * c.x * size * grow + vec3(0.0, 1.0, 0.0) * c.y * size * grow * 1.15;
    vWorld = world; vUv = c * 0.5 + 0.5; vMisc = vec4(rise, iMisc.y, mode, iMisc.w);
    gl_Position = uViewProj * vec4(world, 1.0);
  } else {
    vec3 world = center + uCamRight * c.x * size + uCamUp * c.y * size;
    vWorld = world; vUv = c * 0.5 + 0.5; vMisc = vec4(0.0, iMisc.y, mode, iMisc.w);
    gl_Position = uViewProj * vec4(world, 1.0);
  }
}`;

const FS_SMOKE = `#version 300 es
precision highp float;
in vec2 vUv;
in vec4 vMisc;
in vec3 vWorld;
out vec4 o;
uniform sampler2D uPuff;
uniform vec3 uCamPos, uSkyAmb, uSunColor;
uniform float uTime, uFogDensity, uFogHeight, uWaterLevel;
void main(){
  float rise = vMisc.x;
  vec2 uv = vUv + vec2(uTime * 0.018, uTime * 0.05);
  vec4 t1 = texture(uPuff, uv);
  vec4 t2 = texture(uPuff, vUv * 1.6 + vec2(-uTime * 0.02, uTime * 0.07));
  float n = t1.r * 0.62 + t2.r * 0.38;
  // Erode the puff with the detail layer so smoke reads as ragged wisps rather than a solid dome.
  float a = t1.a * smoothstep(0.30, 0.92, t1.a * 0.48 + t2.a * 0.80) * smoothstep(0.0, 0.07, rise) * (1.0 - smoothstep(0.42, 0.97, rise)) * 0.50;
  if (a < 0.008) discard;
  vec3 col = mix(vec3(0.30, 0.32, 0.37), vec3(0.74, 0.74, 0.74), n) * (uSunColor * 0.13 + uSkyAmb * 0.46 + 0.14);
  float dist = length(vWorld - uCamPos);
  float hf = exp(-max(vWorld.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  col = mix(col, uSkyAmb * 1.4 + 0.28, clamp(fog, 0.0, 0.9));
  o = vec4(col, a);
}`;

const FS_GLOW = `#version 300 es
precision highp float;
in vec2 vUv;
in vec4 vMisc;
out vec4 o;
uniform sampler2D uGlowTex;
uniform float uGlow;
void main(){
  float g = texture(uGlowTex, vUv).a;
  float k = uGlow * vMisc.w;
  if (k < 0.01) discard;
  o = vec4(vec3(1.0, 0.62, 0.28) * 1.15 * g * k, 1.0);
}`;

// Short-lived combat particles from Blood: sparks stretch along their flight, dust faces the camera.
const VS_SPRITE = `#version 300 es
layout(location=0) in vec2 aCorner;
layout(location=1) in vec4 iPosSize;
layout(location=2) in vec4 iVelFade;
layout(location=3) in vec2 iKindSeed; // 0 spark, 1 dust
uniform mat4 uViewProj;
uniform vec3 uCamPos, uCamRight, uCamUp;
out vec2 vUv;
out vec3 vMisc;
void main(){
  vec3 at = iPosSize.xyz, world;
  if (iKindSeed.x < 0.5) {
    float speed = length(iVelFade.xyz);
    vec3 along = iVelFade.xyz / max(speed, 0.001);
    vec3 across = normalize(cross(along, at - uCamPos) + vec3(1e-5));
    world = at + along * aCorner.y * (iPosSize.w + speed * 0.016) + across * aCorner.x * iPosSize.w;
  } else {
    float a = iKindSeed.y * 6.2831, c = cos(a), s = sin(a);
    vec2 q = mat2(c, s, -s, c) * aCorner * iPosSize.w;
    world = at + uCamRight * q.x + uCamUp * q.y;
  }
  vUv = aCorner * 0.5 + 0.5;
  vMisc = vec3(iKindSeed, iVelFade.w);
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FS_SPRITE = `#version 300 es
precision highp float;
in vec2 vUv;
in vec3 vMisc;
out vec4 o;
uniform sampler2D uPuff;
uniform vec3 uDust, uSunColor, uSkyAmb;
void main(){
  if (vMisc.x < 0.5) {
    vec2 c = vUv * 2.0 - 1.0;
    float core = max(1.0 - abs(c.x), 0.0) * max(1.0 - c.y * c.y, 0.0);
    vec3 heat = mix(vec3(1.0, 0.26, 0.05), vec3(1.0, 0.80, 0.46), vMisc.z * core);
    o = vec4(heat * core * core * vMisc.z * 5.5, 0.0);
    return;
  }
  float a = texture(uPuff, vUv).a * vMisc.z * 0.42;
  if (a < 0.006) discard;
  vec3 lit = uDust * (uSunColor * 0.30 + uSkyAmb * 0.75);
  o = vec4(lit * a, a);
}`;

// Ribbon swept by a blade: aEdge.x = age 0..1, aEdge.y = 0 at the guard, 1 at the tip.
const VS_TRAIL = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aEdge;
uniform mat4 uViewProj;
out vec3 vEdge;
void main(){ vEdge = aEdge; gl_Position = uViewProj * vec4(aPos, 1.0); }`;

const FS_TRAIL = `#version 300 es
precision highp float;
in vec3 vEdge;
out vec4 o;
uniform vec3 uTint;
void main(){
  float tail = (1.0 - vEdge.x) * (1.0 - vEdge.x);
  float body = smoothstep(0.10, 0.92, vEdge.y) * (1.0 - smoothstep(0.985, 1.0, vEdge.y));
  float lip = smoothstep(0.86, 0.96, vEdge.y);
  float k = tail * vEdge.z * (body * 0.16 + lip * 0.42);
  o = vec4(uTint * k, k * 0.25);
}`;

const VS_CONTACT = `#version 300 es
layout(location=0) in vec2 aCorner;
layout(location=1) in vec4 iPosSize; // x, y, z, radius
layout(location=2) in float iStrength;
uniform mat4 uViewProj;
out vec2 vUv;
out float vStrength;
void main(){
  vec3 world = vec3(iPosSize.x + aCorner.x * iPosSize.w, iPosSize.y, iPosSize.z + aCorner.y * iPosSize.w * 0.84);
  vUv = aCorner; vStrength = iStrength;
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FS_CONTACT = `#version 300 es
precision highp float;
in vec2 vUv;
in float vStrength;
out vec4 o;
uniform float uShadowStrength;
void main(){
  float r = length(vUv);
  float a = smoothstep(1.0, 0.10, r);
  a = a * a * vStrength * uShadowStrength * 0.78;
  if (a < 0.004) discard;
  o = vec4(0.010, 0.012, 0.018, a);
}`;

const VS_VIEWMODEL = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in float aPart;
uniform mat4 uProj;
uniform float uTime, uSwing, uMove, uBob, uHoriz, uGuard;
out vec3 vNormal, vViewPos;
out float vPart, vLocalY;
vec3 vRotZ(vec3 p, float a){ float c = cos(a), s = sin(a); return vec3(p.x * c - p.y * s, p.x * s + p.y * c, p.z); }
vec3 vRotX(vec3 p, float a){ float c = cos(a), s = sin(a); return vec3(p.x, p.y * c - p.z * s, p.y * s + p.z * c); }
vec3 vRotY(vec3 p, float a){ float c = cos(a), s = sin(a); return vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c); }
void main(){
  vec3 p = aPos, n = aNormal;
  float sw = clamp(uSwing, 0.0, 1.0);
  float arc = smoothstep(0.0, 0.10, sw) * (1.0 - smoothstep(0.84, 1.0, sw));
  float reach = smoothstep(0.02, 0.80, sw);
  // Breathing and walking bob in view space.
  float bobX = sin(uTime * 1.15) * 0.004 + sin(uBob) * 0.014 * uMove;
  float bobY = sin(uTime * 1.75) * 0.005 + abs(cos(uBob)) * 0.020 * uMove;
  float bobZ = sin(uTime * 0.9) * 0.003;
  // Idle pose on the right third; the slash sweeps right-to-left across the crosshair.
  float angZ = mix(-0.22, -0.48 + 1.65 * reach, arc);
  float angX = -0.04 - 0.30 * arc * sin(sw * 3.14159);
  float angY = -0.05 - 0.25 * arc * sin(sw * 3.14159);
  float gd = clamp(uGuard, 0.0, 1.0);
  angZ = mix(angZ, -1.12, gd);
  angX = mix(angX, 0.22, gd);
  p = vRotY(vRotX(vRotZ(p, angZ), angX), angY);
  n = vRotY(vRotX(vRotZ(n, angZ), angX), angY);
  p *= 0.64;
  // Narrow screens use a smaller horizontal offset and slimmer blade so the weapon stays in frame.
  p.x *= uHoriz;
  float h = max(p.y, 0.0);
  float flex = arc * 0.30 * h;
  p.x -= flex * 0.72 * uHoriz; p.z -= flex * 0.45;
  vec3 offset = vec3((0.405 + bobX) * uHoriz, -0.305 + bobY, -0.86 + bobZ);
  offset += vec3(-0.12 * arc * uHoriz, 0.05 * arc, -0.08 * arc);
  p += offset;
  vNormal = normalize(n); vPart = aPart; vLocalY = aPos.y; vViewPos = p;
  gl_Position = uProj * vec4(p, 1.0);
}`;

const FS_VIEWMODEL = `#version 300 es
precision highp float;
in vec3 vNormal, vViewPos;
in float vPart, vLocalY;
out vec4 o;
uniform float uSkin, uExposure, uTime;
uniform vec3 uSunView, uSunColor, uSkyAmb, uGroundAmb;
${GLSL_NOISE}
vec3 aces(vec3 x){
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}
void main(){
  int sk = int(uSkin + 0.5);
  int part = int(vPart + 0.5);
  vec3 sleeveC, gloveC, bladeC, guardC, trimC, glowC;
  float glow;
  if (sk == 0) { // Wayfarer · forest wool, worn leather, plain steel with a cold rune
    sleeveC = vec3(0.10, 0.18, 0.12); gloveC = vec3(0.25, 0.16, 0.10); bladeC = vec3(0.66, 0.70, 0.74);
    guardC = vec3(0.58, 0.45, 0.20); trimC = vec3(0.55, 0.50, 0.38); glowC = vec3(0.42, 0.68, 0.95); glow = 0.45;
  } else if (sk == 1) { // Ember Warden · charcoal wool, oxblood leather, blackened steel with a glowing ember edge
    sleeveC = vec3(0.085, 0.075, 0.085); gloveC = vec3(0.28, 0.055, 0.065); bladeC = vec3(0.20, 0.18, 0.20);
    guardC = vec3(0.80, 0.52, 0.18); trimC = vec3(0.34, 0.10, 0.08); glowC = vec3(1.0, 0.15, 0.05); glow = 1.0;
  } else if (sk == 2) { // Frostwatch · storm-blue wool, pale leather, frost-lit steel
    sleeveC = vec3(0.17, 0.24, 0.32); gloveC = vec3(0.64, 0.67, 0.72); bladeC = vec3(0.62, 0.80, 0.92);
    guardC = vec3(0.72, 0.78, 0.84); trimC = vec3(0.75, 0.84, 0.90); glowC = vec3(0.36, 0.74, 1.0); glow = 0.9;
  } else { // Gilded Hall · burgundy wool, cream leather, sunsteel
    sleeveC = vec3(0.29, 0.08, 0.10); gloveC = vec3(0.76, 0.68, 0.54); bladeC = vec3(0.88, 0.74, 0.38);
    guardC = vec3(0.92, 0.70, 0.28); trimC = vec3(0.85, 0.74, 0.50); glowC = vec3(1.0, 0.74, 0.28); glow = 0.9;
  }
  float grain = vnoise(vec2(vLocalY * 34.0 + vViewPos.x * 22.0, vViewPos.y * 21.0 + vPart * 9.0));
  float weave = vnoise(vec2(vLocalY * 96.0, vViewPos.x * 88.0 + vViewPos.y * 78.0));
  vec3 albedo = vec3(0.5);
  float rough = 0.5;
  vec3 emit = vec3(0.0);
  if (part == 0) {
    albedo = sleeveC * (0.80 + 0.30 * weave) * (0.90 + 0.18 * grain); rough = 0.86;
  } else if (part == 1) {
    albedo = gloveC * 0.40 * (0.62 + 0.34 * grain + 0.30 * weave); rough = 0.74;
  } else if (part == 2) {
    albedo = bladeC * (0.86 + 0.20 * grain);
    rough = 0.20;
    emit = glowC * glow * (0.008 + 0.12 * smoothstep(0.56, 0.86, vLocalY));
  } else if (part == 3) {
    albedo = guardC * (0.90 + 0.16 * grain); rough = 0.30;
  } else if (part == 4) {
    albedo = mix(glowC, vec3(1.0), 0.30);
    emit = glowC * glow * (0.58 + 0.34 * smoothstep(0.10, 0.78, vLocalY)) * (0.88 + 0.12 * sin(uTime * 3.2 + vLocalY * 9.0));
    rough = 0.30;
  } else if (part == 5) {
    albedo = trimC * 0.42 * (0.80 + 0.32 * weave); rough = 0.74;
  } else {
    albedo = gloveC * 0.30 * (0.80 + 0.34 * grain); rough = 0.70;
  }
  vec3 V = normalize(-vViewPos);
  vec3 N = normalize(vNormal);
  if (dot(N, V) < 0.0) N = -N;
  float ndl = max(dot(N, uSunView), 0.0);
  vec3 H = normalize(uSunView + V);
  float spec = pow(max(dot(N, H), 0.0), mix(10.0, 96.0, 1.0 - rough)) * (0.25 + 0.75 * (1.0 - rough));
  vec3 amb = mix(uGroundAmb, uSkyAmb, 0.55 + 0.45 * N.y);
  vec3 col = albedo * (uSunColor * (ndl * 0.32 + 0.04) + amb * 0.80) + uSunColor * spec * (part == 2 ? 0.16 : 0.22) + emit;
  // A soft camera-side fill keeps the hand readable in shade and at dusk.
  col += albedo * vec3(0.15, 0.16, 0.18) * (0.55 + 0.45 * max(N.y, 0.0)) * (0.45 + 0.55 * max(dot(N, V), 0.0));
  if (part == 2 || part == 3) {
    // Polished metal mirrors a bright sky, a dark horizon line and the ground.
    vec3 R = reflect(-V, N);
    float h = R.y + (grain - 0.5) * 0.10;
    vec3 env = mix(uGroundAmb * 0.8, uSkyAmb * 1.7 + uSunColor * 0.10, smoothstep(-0.10, 0.45, h)) * (0.45 + 0.55 * smoothstep(0.0, 0.22, abs(h)));
    float fres = 0.55 + 0.45 * pow(1.0 - max(dot(N, V), 0.0), 4.0);
    col = mix(col * 0.55, env * albedo * 1.7, fres * 0.62) + uSunColor * spec * 0.30 + emit;
  }
  // Darkened steel reads as metal rather than clipping to white in direct sun.
  if (part == 2) col *= 0.64;
  else if (part == 3) col *= 0.86;
  col *= uExposure * 0.88;
  col = aces(col);
  o = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}`;

const VS_WATER = `#version 300 es
layout(location=0) in vec2 aXZ;
uniform mat4 uViewProj;
uniform float uWaterLevel, uTime, uSize, uSwamp;
out vec3 vPos;
void main(){
  float span = uSize * 14.0;
  float x = aXZ.x * span, z = aXZ.y * span;
  float w = sin(x * 0.09 + uTime * 0.9) * 0.10 + sin(z * 0.13 - uTime * 1.1) * 0.08 + sin((x + z) * 0.05 + uTime * 0.6) * 0.12;
  w *= mix(1.0, 0.22, uSwamp);
  vPos = vec3(x, uWaterLevel + w, z);
  gl_Position = uViewProj * vec4(vPos, 1.0);
}`;

const FS_WATER = `#version 300 es
precision highp float;
in vec3 vPos;
out vec4 o;
uniform sampler2D uHeightTex, uShadow, uReflTex;
uniform mat4 uReflVP;
uniform float uSize, uWaterLevel, uFogDensity, uFogHeight, uReflOn, uSwamp;
uniform vec3 uWaterCol, uCamPos, uSkyAmb;
${GLSL_NOISE}
${GLSL_SKY}
// Wave normal from analytic sine slopes + one gradient-noise lookup (replaces three finite-difference wave evaluations).
vec3 waterNormal(vec2 p, float t){
  float a1 = p.x * 0.22 + t * 1.4, a2 = p.y * 0.27 - t * 1.7, a3 = (p.x + p.y) * 0.41 + t * 2.3;
  float a4 = p.x * 0.93 - t * 2.1, a5 = p.y * 1.21 + t * 1.7;
  vec2 g = vec2(cos(a1) * 0.22 * 0.14 + cos(a3) * 0.41 * 0.055 + cos(a4) * 0.93 * 0.022,
                cos(a2) * 0.27 * 0.11 + cos(a3) * 0.41 * 0.055 + cos(a5) * 1.21 * 0.018);
  g += vnoiseG(p * 0.28 + t * 0.2).yz * 0.28 * 0.24;
  return normalize(vec3(-g.x * 0.30 * 1.75, 1.0, -g.y * 0.30 * 1.75));
}
void main(){
  vec3 V = normalize(uCamPos - vPos);
  vec3 N = normalize(mix(waterNormal(vPos.xz, uTime), vec3(0.0, 1.0, 0.0), uSwamp * 0.42));
  // Terrain depth below this point (heightmap texture is 257x257 over uSize).
  vec2 huv = vPos.xz / uSize + 0.5;
  float inside = step(0.0, huv.x) * step(huv.x, 1.0) * step(0.0, huv.y) * step(huv.y, 1.0);
  float ground = mix(uWaterLevel - 40.0, texture(uHeightTex, clamp(huv, 0.001, 0.999)).r, inside);
  float depth = max(uWaterLevel - ground, 0.0);

  float dcam = length(vPos - uCamPos);
  vec3 R = reflect(-V, N);
  R.y = max(R.y, 0.02);
  vec3 refl = skyColor(R);
  // Planar reflection of the real scene (mirrored quarter-res pass), rippled by the waves.
  vec4 rp = uReflVP * vec4(vPos.x, uWaterLevel, vPos.z, 1.0);
  vec2 ruv = rp.xy / max(abs(rp.w), 0.001) * 0.5 + 0.5;
  // Wave distortion stretches vertically and stays visible at distance so silhouettes never read as hard slabs.
  float distort = 1.0 / (1.0 + dcam * 0.0045);
  vec2 ripple = vec2(N.x * 0.045, N.z * 0.085) * distort;
  vec2 suv = clamp(ruv + ripple, 0.003, 0.997);
  float rvalid = step(0.0, rp.w) * smoothstep(0.0, 0.07, ruv.x) * smoothstep(1.0, 0.93, ruv.x)
               * smoothstep(0.0, 0.06, ruv.y) * smoothstep(1.0, 0.94, ruv.y);
  // Soft 3-tap vertical smear hides the quarter-res block edges of reflected geometry.
  vec2 blurOff = vec2(0.0, 0.006 * distort);
  vec3 sceneRefl = texture(uReflTex, suv).rgb * 0.5
                 + texture(uReflTex, clamp(suv + blurOff, 0.003, 0.997)).rgb * 0.25
                 + texture(uReflTex, clamp(suv - blurOff, 0.003, 0.997)).rgb * 0.25;
  // Distant reflections melt toward the analytic sky reflection; near water keeps true planar detail.
  float reflMix = rvalid * 0.86 * mix(0.35, 1.0, smoothstep(520.0, 70.0, dcam)) * uReflOn;
  refl = mix(refl, sceneRefl, reflMix);
  float fres = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  fres *= mix(1.0, 0.62, uSwamp);

  // Sun specular streak (GGX-ish tight lobe).
  vec3 H = normalize(V + uSunDir);
  float ndh = max(dot(N, H), 0.0);
  float spec = pow(ndh, 1200.0) * 17.0 + pow(ndh, 420.0) * 0.04 + pow(ndh, 90.0) * 0.010;

  vec3 shallow = uWaterCol * 1.15 + vec3(0.012, 0.045, 0.045);
  vec3 deep = uWaterCol * 0.35 + vec3(0.008, 0.028, 0.038);
  vec3 body = mix(shallow, deep, 1.0 - exp(-depth * 0.62));
  body += vec3(0.018, 0.050, 0.044) * (1.0 - smoothstep(0.0, 1.8, depth)) * (0.45 + 0.55 * vnoise(vPos.xz * 2.4 + uTime * 0.7));
  body *= mix(0.5, 1.0, max(uSunDir.y, 0.0)) * (uSunColor * 0.42 + uSkyAmb * 0.55);
  body = mix(body, (body * vec3(0.62, 0.76, 0.46) + vec3(0.010, 0.018, 0.005)) * 0.88, uSwamp * 0.78);
  refl = mix(refl, refl * vec3(0.33, 0.41, 0.27) + uWaterCol * 0.5, uSwamp * 0.76);

  // Sun glint: tight specular streak plus a sparkle layer that twinkles across wave crests.
  float spN = vnoise(vPos.xz * 4.2 + vec2(uTime * 0.55, -uTime * 0.75));
  float glint = pow(max(0.0, spN - 0.58) * 2.4, 4.0) * pow(max(ndh, 0.0), 90.0);
  spec += glint * 17.0;
  vec3 col = mix(body, refl, fres) + uSunColor * spec * smoothstep(0.0, 0.15, uSunDir.y) * clamp(0.25 + 2.2 * fres, 0.25, 1.0);
  // Shoreline foam: a thin wet lip at the waterline and two broken swash lines that drift in and thin out.
  float lace = vnoise(vPos.xz * 1.7 + vec2(uTime * 0.22, -uTime * 0.18)) * 0.62 + vnoise(vPos.xz * 5.3 - uTime * 0.16) * 0.38;
  float swash = fract(depth * 1.9 + uTime * 0.16 + (lace - 0.5) * 0.55);
  float line = smoothstep(0.62, 0.90, swash) * (1.0 - smoothstep(0.90, 1.0, swash));
  float foam = line * (1.0 - smoothstep(0.10, 0.95, depth)) * smoothstep(0.34, 0.66, lace) * 0.42;
  foam += (1.0 - smoothstep(0.02, 0.16, depth)) * smoothstep(0.30, 0.62, lace) * 0.36;
  foam *= (1.0 - uSwamp * 0.80) * inside * (1.0 - smoothstep(120.0, 420.0, dcam) * 0.6);
  col = mix(col, vec3(0.84, 0.88, 0.89) * (uSunColor * 0.30 + uSkyAmb * 0.62), clamp(foam, 0.0, 0.55));

  float dist = dcam;
  float hf = exp(-max(vPos.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyFog(vdir);
  fog = max(clamp(fog, 0.0, 0.96), smoothstep(uSize * 0.9, uSize * 5.5, dist));
  col = mix(col, fogCol, fog);
  // Depth-based clarity: clear shallows over the sand, fully opaque once deeper than ~0.85 m.
  // Deep water never reveals the submerged terrain mesh, so its square rim cannot show through.
  float alpha = mix(0.52, 1.0, smoothstep(0.0, 0.85, depth));
  o = vec4(col, alpha);
}`;

const FS_AO = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uDepth;
uniform mat4 uInvViewProj, uViewProj;
uniform vec3 uCamPos;
uniform vec2 uDepthAB; // projection terms that turn stored depth back into metres in front of the eye
float h21(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 wpos(vec2 uv){
  vec4 p = uInvViewProj * vec4(uv * 2.0 - 1.0, texture(uDepth, uv).r * 2.0 - 1.0, 1.0);
  return p.xyz / p.w;
}
void main(){
  // Sky pixels (cleared depth) have no occlusion; skip the hemisphere taps and blur input.
  if (texture(uDepth, vUv).r >= 0.99999) { o = vec4(1.0); return; }
  vec3 P = wpos(vUv);
  // Quarter-res pass: distance fades out before the reconstructed depth gets noisy.
  float reach = 1.0 - smoothstep(95.0, 190.0, distance(P, uCamPos));
  if (reach <= 0.0) { o = vec4(1.0); return; }
  vec2 px = 1.0 / vec2(textureSize(uDepth, 0));
  vec3 Pr = wpos(vUv + vec2(px.x * 2.0, 0.0));
  vec3 Pu = wpos(vUv + vec2(0.0, px.y * 2.0));
  vec3 N = normalize(cross(Pu - P, Pr - P));
  float ground = 1.0 - smoothstep(0.25, 0.55, abs(N.y)); // fade AO on open flat ground
  float radius = 1.7;
  float ang = h21(gl_FragCoord.xy) * 6.2831;
  float occ = 0.0;
  vec3 up = abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 T = normalize(cross(up, N));
  vec3 B = cross(N, T);
  // Taps are offsets from P, so project the frame once instead of every tap.
  vec4 Pc = uViewProj * vec4(P, 1.0);
  vec4 Tc = uViewProj * vec4(T, 0.0), Bc = uViewProj * vec4(B, 0.0), Nc = uViewProj * vec4(N, 0.0);
  for (int i = 0; i < 6; i++) {
    float fi = float(i);
    float a = ang + fi * 2.399963;
    float r = sqrt((fi + 0.5) / 6.0);
    float z = sqrt(max(0.0, 1.0 - r * r));
    vec4 clip = Pc + (Tc * cos(a) * r + Bc * sin(a) * r + Nc * z) * radius * (0.35 + 0.65 * r);
    vec2 suv = clip.xy / clip.w * 0.5 + 0.5;
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;
    float seen = uDepthAB.y / (textureLod(uDepth, suv, 0.0).r * 2.0 - 1.0 + uDepthAB.x);
    float ahead = clip.w - seen;
    occ += ahead > 0.12 ? smoothstep(0.0, 1.0, radius / ahead) : 0.0;
  }
  float ao = 1.0 - clamp(occ / 6.0 * 1.5, 0.0, 0.88) * (0.45 + 0.55 * ground) * reach;
  o = vec4(ao, ao, ao, 1.0);
}`;

const FS_BRIGHT = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
void main(){
  vec3 c = texture(uTex, vUv).rgb;
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float k = smoothstep(1.30, 3.4, l);
  // Crush fireflies and keep the sun from flooding the whole frame through the blur chain.
  o = vec4(min(c, vec3(2.0)) * k, 1.0);
}`;

const FS_BLUR = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
uniform vec2 uDir;
void main(){
  vec3 s = texture(uTex, vUv).rgb * 0.227;
  s += (texture(uTex, vUv + uDir * 1.38).rgb + texture(uTex, vUv - uDir * 1.38).rgb) * 0.316;
  s += (texture(uTex, vUv + uDir * 3.2).rgb + texture(uTex, vUv - uDir * 3.2).rgb) * 0.070;
  o = vec4(s, 1.0);
}`;

const FS_COMPOSITE = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uScene, uBloomA, uBloomB, uDepth, uAO;
uniform mat4 uInvViewProj;
uniform vec3 uCamPos, uSunDir, uSunColor, uZenith, uHorizon;
uniform float uExposure, uTime, uSunVis, uFocus, uAperture, uMaxBlur, uFogDensity, uFogHeight, uWaterLevel, uClouds;
uniform vec2 uSunPos, uViewport, uDepthAB;

vec3 aces(vec3 x){
  const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
float hash12(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }

void main(){
  // Reconstruct world position and view distance from the depth buffer.
  float depth = texture(uDepth, vUv).r;
  vec4 wp4 = uInvViewProj * vec4(vUv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
  vec3 world = wp4.xyz / wp4.w;
  vec3 ray = world - uCamPos;
  float dist = length(ray);
  vec3 rayDir = ray / max(dist, 0.001);

  // --- Depth of field: thin-lens circle of confusion ---
  float coc = clamp(abs(dist - uFocus) * uAperture / max(dist, 0.5), 0.0, 1.0);
  vec3 col = texture(uScene, vUv).rgb;
  bool isSky = depth >= 0.99999;
  if (coc > 0.02 && !isSky) {
    float radiusPx = coc * uMaxBlur;
    vec2 radUV = radiusPx / uViewport;
    vec3 acc = col;
    float wsum = 1.0;
    // Three rotated taps weighted by linear depth (no per-tap matrix reconstruction); enough for the subtle lens blur.
    for (int i = 0; i < 3; i++) {
      float fi = float(i);
      float a = fi * 2.39996323 + 0.6;
      float r = sqrt((fi + 0.5) / 3.0);
      vec2 uv = clamp(vUv + vec2(cos(a), sin(a)) * r * radUV, 0.002, 0.998);
      float sampleDepth = texture(uDepth, uv).r;
      float sdist = uDepthAB.y / max(sampleDepth * 2.0 - 1.0 + uDepthAB.x, 1e-4);
      float wgt = 1.0 - clamp((sdist - uFocus) * uAperture / max(sdist, 0.5) * 0.9, 0.0, 0.85);
      acc += texture(uScene, uv).rgb * wgt;
      wsum += wgt;
    }
    col = acc / wsum;
  }

  // --- Ray-marched volumetric height fog with sun scattering (air pixels only) ---
  if (!isSky) {
    float maxDist = min(dist, 160.0);
    float stepLen = maxDist / 5.0;
    float startT = fract(hash12(vUv * vec2(1024.0, 768.0))) * stepLen;
    float optical = 0.0;
    float cosSun = dot(rayDir, uSunDir);
    float g = 0.58;
    float hg = (1.0 - g * g) / (12.566 * pow(max(1.0 + g * g - 2.0 * g * cosSun, 0.02), 1.5));
    hg = min(hg, 1.1);
    vec3 scatterColor = uSunColor * (0.14 + hg * 0.50) + uHorizon * 0.24;
    float dens = uFogDensity * 2.2;
    for (int i = 0; i < 5; i++) {
      float t = startT + float(i) * stepLen;
      if (t > maxDist) break;
      vec3 p = uCamPos + rayDir * t;
      float d = dens * exp(-max(p.y - uWaterLevel, 0.0) / uFogHeight);
      optical += d * stepLen;
    }
    float T = exp(-optical);
    // Height fog dims contrast with distance; in-scatter is kept gentle so low sun never washes the frame white.
    // Far surfaces have already dissolved into the sky colour, so the effect fades out before the horizon.
    float nearAir = 1.0 - smoothstep(260.0, 1300.0, dist);
    col = mix(col, col * mix(1.0, T, 0.45) + scatterColor * (1.0 - T) * 0.055, nearAir);
  }

  col *= mix(0.46, 1.0, texture(uAO, vUv).r);
  // Soft-capped bloom: halos glow without washing out the frame when the sun is in view.
  vec3 bl = texture(uBloomA, vUv).rgb * 0.16 + texture(uBloomB, vUv).rgb * 0.12;
  col += bl / (1.0 + dot(bl, vec3(0.35)));
  // Mild 2-tap diagonal unsharp mask restores micro-texture crispness lost to filtering and upscaling.
  vec2 spx = 1.0 / uViewport;
  vec3 nb = (texture(uScene, clamp(vUv + spx * 0.8, 0.001, 0.999)).rgb + texture(uScene, clamp(vUv - spx * 0.8, 0.001, 0.999)).rgb) * 0.5;
  col = max(col + (col - nb) * 0.30, 0.0);

  // --- Screen-space sun shafts (only when the sun is actually on screen and unobstructed) ---
  if (uSunVis > 0.001) {
    vec2 sunUv = clamp(uSunPos, 0.02, 0.98);
    float sunDepth = 1.0;
    for (int i = 0; i < 5; i++) {
      float fi = float(i);
      vec2 o = vec2(cos(fi * 2.4), sin(fi * 2.4)) * 0.018;
      sunDepth = min(sunDepth, texture(uDepth, clamp(sunUv + o, 0.002, 0.998)).r);
    }
    float clearSky = smoothstep(0.9990, 0.9999, sunDepth);
    vec2 stepDir = (uSunPos - vUv) / 6.0;
    vec2 uv = vUv;
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    for (int i = 0; i < 6; i++) {
      uv += stepDir;
      float wgt = 1.0 - float(i) / 6.0;
      acc += max(texture(uBloomA, clamp(uv, 0.002, 0.998)).rgb - 0.35, vec3(0.0)) * wgt;
      wsum += wgt;
    }
    col += (acc / wsum) * uSunVis * clearSky * 0.12;
  }

  col = aces(col * uExposure);
  // Filmic grade: cool shadows, warm highlights, gentle contrast S-curve.
  float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
  col = mix(col, col * vec3(0.94, 0.98, 1.06), (1.0 - l) * 0.20);
  col = mix(col, col * vec3(1.05, 1.00, 0.93), l * 0.18);
  col = col * col * (3.0 - 2.0 * col) * 0.42 + col * 0.58;
  float sat = 1.07;
  col = mix(vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), col, sat);
  col = pow(max(col, 0.0), vec3(1.0 / 2.2));
  vec2 q = vUv - 0.5;
  col *= 1.0 - dot(q, q) * 0.6;
  col += (hash12(vUv * vec2(1920.0, 1080.0) + fract(uTime)) - 0.5) * 0.012;
  o = vec4(col, 1.0);
}`;

const FS_FXAA = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
uniform vec2 uTexel;
float luma(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }
void main(){
  vec3 rgbM = texture(uTex, vUv).rgb;
  float lM = luma(rgbM);
  float lNW = luma(texture(uTex, vUv + uTexel * vec2(-1.0, -1.0)).rgb);
  float lNE = luma(texture(uTex, vUv + uTexel * vec2( 1.0, -1.0)).rgb);
  float lSW = luma(texture(uTex, vUv + uTexel * vec2(-1.0,  1.0)).rgb);
  float lSE = luma(texture(uTex, vUv + uTexel * vec2( 1.0,  1.0)).rgb);
  float lS = luma(texture(uTex, vUv + uTexel * vec2( 0.0,  1.0)).rgb);
  float lN = luma(texture(uTex, vUv + uTexel * vec2( 0.0, -1.0)).rgb);
  float lE = luma(texture(uTex, vUv + uTexel * vec2( 1.0,  0.0)).rgb);
  float lW = luma(texture(uTex, vUv + uTexel * vec2(-1.0,  0.0)).rgb);
  float lMin = min(lM, min(min(lS, lN), min(lE, lW)));
  float lMax = max(lM, max(max(lS, lN), max(lE, lW)));
  if (lMax - lMin < 0.04) { o = vec4(rgbM, 1.0); return; }
  vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), ((lNW + lSW) - (lNE + lSE)));
  float reduce = max((lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);
  float rcpMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * rcpMin, -8.0, 8.0) * uTexel;
  vec3 rgbA = 0.5 * (texture(uTex, vUv + dir * (1.0 / 3.0 - 0.5)).rgb + texture(uTex, vUv + dir * (2.0 / 3.0 - 0.5)).rgb);
  vec3 rgbB = rgbA * 0.5 + 0.25 * (texture(uTex, vUv + dir * -0.5).rgb + texture(uTex, vUv + dir * 0.5).rgb);
  float lB = luma(rgbB);
  o = vec4((lB < lMin || lB > lMax) ? rgbA : rgbB, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------------------------
const progSky = program(VS_FULL, FS_SKY);
const progTerrain = program(VS_TERRAIN, FS_TERRAIN);
const progDepthTerrain = program(VS_DEPTH_TERRAIN, FS_DEPTH);
const progProps = program(VS_PROPS, FS_PROPS);
const progTreeDepth = program(VS_PROPS, FS_TREE_DEPTH);
const progCharacter = program(VS_CHARACTER, FS_CHARACTER);
const progDepthProps = program(VS_PROPS_DEPTH, FS_DEPTH_ALPHA);
const progBirds = program(VS_BIRDS, FS_BIRDS);
const progSmoke = program(VS_FX, FS_SMOKE);
const progGlow = program(VS_FX, FS_GLOW);
const progSprite = program(VS_SPRITE, FS_SPRITE);
const progTrail = program(VS_TRAIL, FS_TRAIL);
const progWater = program(VS_WATER, FS_WATER);
const progAO = program(VS_FULL, FS_AO);
const progBright = program(VS_FULL, FS_BRIGHT);
const progBlur = program(VS_FULL, FS_BLUR);
const progComposite = program(VS_FULL, FS_COMPOSITE);
const progFxaa = program(VS_FULL, FS_FXAA);
const progViewmodel = program(VS_VIEWMODEL, FS_VIEWMODEL);

const emptyVAO = gl.createVertexArray();
const progContact = program(VS_CONTACT, FS_CONTACT);
const CONTACT_MAX = 56;
const contactTmp = new Float32Array(CONTACT_MAX * 5);
let contactCount = 0;
const contactVAO = gl.createVertexArray();
const contactBuf = gl.createBuffer();
{
  gl.bindVertexArray(contactVAO);
  buffer(new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]));
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, contactBuf);
  gl.bufferData(gl.ARRAY_BUFFER, CONTACT_MAX * 5 * 4, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 20, 0); gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 20, 16); gl.vertexAttribDivisor(2, 1);
  gl.bindVertexArray(null);
}

// ---------------------------------------------------------------------------------------------
// World loading (Blood WASM brain)
// ---------------------------------------------------------------------------------------------
const PRESET_NAMES = ['ALPINE DAWN', 'DUNE SEA', 'COASTAL ISLES', 'SNOW BASIN', 'MISTY MIRE'];

// Procedural foliage cards (conifer needles, broadleaf cluster) drawn once on a canvas.
let foliageTex = [null, null, null]; // conifer boughs, broadleaf spray, willow strands
const clamp01 = (v) => Math.max(0, Math.min(1, v));
// Uploads an alpha-cut texture with hand-built mips. Colour is averaged by coverage and bled outward, so
// cut edges carry no dark halo, and each level keeps the share of solid pixels, so leaves do not thin out
// with distance. `layers` images are stacked in `data`; more than one makes a texture array.
const CUTOUT = 0.40;
function cutoutTexture(data, w, h, layers = 1, target = gl.TEXTURE_2D) {
  const tex = gl.createTexture();
  gl.bindTexture(target, tex);
  const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
  if (layers > 1) gl.texStorage3D(target, levels, gl.RGBA8, w, h, layers);
  else gl.texStorage2D(target, levels, gl.RGBA8, w, h);
  const size = w * h * 4;
  for (let layer = 0; layer < layers; layer++) {
    const src = data.subarray(layer * size, (layer + 1) * size);
    let solid = 0;
    const base = new Float32Array(size);
    for (let i = 0; i < size; i += 4) {
      const a = src[i + 3] / 255;
      base[i] = src[i] * a; base[i + 1] = src[i + 1] * a; base[i + 2] = src[i + 2] * a; base[i + 3] = a;
      if (a >= CUTOUT) solid++;
    }
    const share = solid / (w * h);
    const chain = [{ w, h, px: base }];
    while (chain.length < levels) {
      const s = chain[chain.length - 1];
      const nw = Math.max(1, s.w >> 1), nh = Math.max(1, s.h >> 1);
      const px = new Float32Array(nw * nh * 4);
      const sx = s.w > 1 ? 4 : 0, sy = s.h > 1 ? s.w * 4 : 0;
      for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
        const a = (Math.min(y * 2, s.h - 1) * s.w + Math.min(x * 2, s.w - 1)) * 4, o = (y * nw + x) * 4;
        for (let c = 0; c < 4; c++) px[o + c] = (s.px[a + c] + s.px[a + sx + c] + s.px[a + sy + c] + s.px[a + sx + sy + c]) * 0.25;
      }
      chain.push({ w: nw, h: nh, px });
    }
    let coarse = null;
    for (let l = levels - 1; l >= 0; l--) {
      const { w: lw, h: lh, px } = chain[l];
      const n = lw * lh;
      let gain = 1;
      if (l > 0) {
        const bins = new Uint32Array(256);
        for (let i = 3; i < px.length; i += 4) bins[Math.min(255, px[i] * 255) | 0]++;
        let seen = 0, t = 255;
        while (t > 1 && seen + bins[t] < share * n) seen += bins[t--];
        gain = Math.min(4, Math.max(1, CUTOUT / (t / 255)));
      }
      const out = new Uint8Array(n * 4);
      for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) {
        const o = (y * lw + x) * 4, a = px[o + 3];
        const k = coarse ? (Math.min(y >> 1, coarse.h - 1) * coarse.w + Math.min(x >> 1, coarse.w - 1)) * 4 : -1;
        const keep = k < 0 ? 1 : Math.min(1, a * 4);
        for (let c = 0; c < 3; c++) {
          const own = a > 0.002 ? px[o + c] / a : 0;
          out[o + c] = k < 0 ? own : own * keep + coarse.px[k + c] * (1 - keep);
        }
        out[o + 3] = Math.min(255, a * gain * 255);
      }
      if (layers > 1) gl.texSubImage3D(target, l, 0, 0, layer, lw, lh, 1, gl.RGBA, gl.UNSIGNED_BYTE, out);
      else gl.texSubImage2D(target, l, 0, 0, lw, lh, gl.RGBA, gl.UNSIGNED_BYTE, out);
      coarse = { w: lw, h: lh, px: out };
    }
  }
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}
function cutoutFromCanvas(cv) {
  const px = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
  return cutoutTexture(new Uint8Array(px.buffer), cv.width, cv.height);
}

function makeFoliageTexture(kind) {
  const size = 1024;
  const cv = document.createElement('canvas'); cv.width = cv.height = size;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, size, size);
  let seed = [987654321, 123456789, 55667788][kind];
  const rnd = () => { seed = (Math.imul(seed, 16807)) % 2147483647; return (seed & 0x7fffffff) / 2147483647; };
  if (kind === 0) {
    // Three strips, stem running left to right: two flat spruce boughs, then the upright leader.
    const needles = (x0, y0, x1, y1, len, spread, lit0, lit1, width) => {
      const dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy), ang = Math.atan2(dy, dx);
      const n = Math.max(3, Math.floor(L / 2.6));
      for (let i = 0; i < n; i++) {
        const t = i / n, side = i % 2 ? 1 : -1;
        const a = ang + side * (spread + (rnd() - 0.5) * 0.5);
        const l = len * (0.72 + rnd() * 0.5) * (1 - 0.35 * t);
        const lit = (lit0 + (lit1 - lit0) * t) * (0.74 + rnd() * 0.46);
        const v = Math.floor(Math.min(1, lit) * 214 + 16);
        ctx.strokeStyle = `rgb(${Math.floor(v * 0.84)},${Math.min(255, v + 8)},${Math.floor(v * 0.70)})`;
        ctx.lineWidth = width * (0.8 + rnd() * 0.5);
        const px = x0 + dx * t, py = y0 + dy * t;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + Math.cos(a) * l, py + Math.sin(a) * l); ctx.stroke();
      }
    };
    ctx.lineCap = 'round';
    const bough = (yc, half) => {
      const twigs = 17, x0 = 6, reach = size * 0.955;
      for (const pass of [0, 1]) {
        for (let k = 0; k < twigs; k++) {
          const t = 0.03 + (k / twigs) * 0.92;
          const wide = Math.min(1, 0.50 + t * 1.9) * Math.pow(1 - t, 0.62);
          for (const side of [-1, 1]) {
            const a = side * (0.98 - 0.34 * t + (rnd() - 0.5) * 0.16);
            const L = half * 1.02 * wide / Math.sin(Math.abs(a)) * (0.80 + rnd() * 0.22);
            const bx = x0 + reach * (t + (side > 0 ? 0.022 : 0)), ex = bx + Math.cos(a) * L, ey = yc + Math.sin(a) * L;
            if (pass === 0) {
              ctx.strokeStyle = 'rgb(58,48,36)'; ctx.lineWidth = 4;
              ctx.beginPath(); ctx.moveTo(bx, yc); ctx.lineTo(ex, ey); ctx.stroke();
              needles(bx, yc, ex, ey, 24, 0.95, 0.10, 0.26, 4.6);
            } else {
              for (const [f, sd] of [[0.42, 1], [0.60, -1]]) {
                const mx = bx + (ex - bx) * f, my = yc + (ey - yc) * f;
                needles(mx, my, mx + Math.cos(a + sd * 0.62) * L * 0.32, my + Math.sin(a + sd * 0.62) * L * 0.32, 14, 0.72, 0.30, 0.74, 3.0);
              }
              needles(bx, yc, ex, ey, 17, 0.70, 0.24, 0.92, 3.0);
            }
          }
        }
      }
      ctx.strokeStyle = 'rgb(84,68,50)'; ctx.lineWidth = 6;
      ctx.beginPath(); ctx.moveTo(0, yc); ctx.lineTo(x0 + reach * 0.9, yc); ctx.stroke();
      needles(x0 + reach * 0.1, yc, x0 + reach, yc, 18, 0.62, 0.30, 0.90, 3.2);
    };
    bough(size * 0.18, size * 0.165);
    bough(size * 0.54, size * 0.165);
    const yl = size * 0.87;
    for (let k = 0; k < 9; k++) {
      const x = size * (0.03 + k * 0.095), L = size * 0.105 * Math.pow(1 - k / 9.6, 0.8);
      for (const side of [-1, 1]) {
        needles(x, yl, x + L * 0.62, yl + side * L, 17, 0.75, 0.16, 0.40, 4.4);
        needles(x, yl, x + L * 0.66, yl + side * L, 14, 0.70, 0.34, 0.94, 3.0);
      }
    }
    needles(size * 0.02, yl, size * 0.955, yl, 18, 0.55, 0.40, 0.95, 3.4);
  } else if (kind === 2) {
    // Willow curtain: long hanging strands with narrow alternating leaves, dense at the top.
    ctx.lineCap = 'round';
    for (const back of [true, false]) {
      const strands = back ? 30 : 24;
      for (let k = 0; k < strands; k++) {
        const x0 = size * (0.05 + 0.90 * (k + rnd() * 0.8) / strands);
        const len = size * (0.52 + rnd() * 0.44), drift = (rnd() - 0.5) * 60, phase = rnd() * 6.28;
        const at = (t) => [x0 + drift * t * t + Math.sin(t * 5 + phase) * 7, 4 + len * t];
        ctx.strokeStyle = back ? 'rgb(52,58,34)' : 'rgb(96,92,54)'; ctx.lineWidth = 2.6;
        ctx.beginPath(); ctx.moveTo(...at(0));
        for (let t = 0.1; t <= 1.001; t += 0.1) ctx.lineTo(...at(t));
        ctx.stroke();
        const leaves = Math.floor(len / 9);
        for (let i = 0; i < leaves; i++) {
          const t = i / leaves, [x, y] = at(t), side = i % 2 ? 1 : -1;
          const L = (22 + rnd() * 14) * (1 - 0.45 * t), a = Math.PI / 2 - side * (0.42 + rnd() * 0.34);
          const v = Math.floor((back ? 52 : 108) + (back ? 40 : 92) * (0.35 + 0.65 * t) * (0.6 + rnd() * 0.6));
          ctx.fillStyle = `rgb(${Math.floor(v * 0.86)},${Math.min(255, v + 10)},${Math.floor(v * 0.56)})`;
          ctx.save(); ctx.translate(x, y); ctx.rotate(a);
          ctx.beginPath(); ctx.moveTo(0, 0); ctx.quadraticCurveTo(L * 0.4, 4.6, L, 0); ctx.quadraticCurveTo(L * 0.4, -4.6, 0, 0); ctx.fill();
          ctx.restore();
        }
      }
    }
  } else {
    // Broadleaf spray: arching branchlets carrying distinct pointed leaves (two-tone halves, midrib and veins).
    const leaf = (x, y, L, W, ang, lit, warm) => {
      const r0 = Math.floor(30 + lit * 58 + warm * 30), g0 = Math.floor(72 + lit * 84), b0 = Math.floor(24 + lit * 36);
      L *= size; W *= size;
      ctx.save(); ctx.translate(x * size, y * size); ctx.rotate(ang);
      const half = (side, r, g, b) => {
        ctx.fillStyle = `rgb(${Math.min(255, r)},${Math.min(255, g)},${b})`;
        ctx.beginPath(); ctx.moveTo(-L, 0);
        ctx.bezierCurveTo(-L * 0.55, side * W * 1.05, L * 0.25, side * W * 0.95, L, 0); ctx.closePath(); ctx.fill();
      };
      half(1, r0, g0, b0);
      half(-1, r0 + 20, g0 + 20, b0 + 8);
      ctx.strokeStyle = `rgba(${r0 + 46},${g0 + 40},${b0 + 18},0.60)`; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(-L * 0.94, 0); ctx.lineTo(L * 0.86, 0);
      for (let v = -0.5; v < 0.6; v += 0.34) for (const side of [-1, 1]) {
        ctx.moveTo(L * v, 0); ctx.lineTo(L * (v + 0.26), side * W * 0.46);
      }
      ctx.stroke();
      ctx.restore();
    };
    // woody twigs radiating from the spray centre
    ctx.lineCap = 'round';
    const sprays = 16;
    const tips = [];
    for (let sp = 0; sp < sprays; sp++) {
      const a = (sp / sprays) * Math.PI * 2 + rnd() * 0.35;
      const endR = 0.215 + rnd() * 0.155;
      const bend = (rnd() - 0.5) * 0.5;
      const x0 = 0.5 + Math.cos(a) * 0.02, y0 = 0.5 + Math.sin(a) * 0.02;
      const x1 = 0.5 + Math.cos(a + bend * 0.35) * endR * 0.55, y1 = 0.5 + Math.sin(a + bend * 0.35) * endR * 0.55;
      const x2 = 0.5 + Math.cos(a + bend * 0.55) * endR, y2 = 0.5 + Math.sin(a + bend * 0.55) * endR;
      ctx.strokeStyle = 'rgba(62,46,28,0.72)'; ctx.lineWidth = 3.6;
      ctx.beginPath(); ctx.moveTo(x0 * size, y0 * size); ctx.quadraticCurveTo(x1 * size, y1 * size, x2 * size, y2 * size); ctx.stroke();
      tips.push([x2, y2, a, endR]);
      // paired leaves along the twig
      const pairs = 9 + Math.floor(rnd() * 5);
      for (let k = 0; k < pairs; k++) {
        const t = 0.28 + (k / pairs) * 0.72;
        const q = 1 - t;
        const bx = q * q * x0 + 2 * q * t * x1 + t * t * x2, by = q * q * y0 + 2 * q * t * y1 + t * t * y2;
        const side = k % 2 === 0 ? 1 : -1;
        const la = a + side * (0.78 + rnd() * 0.34);
        const lit = clamp01((0.32 + 0.68 * endR / 0.35) * (0.56 + rnd() * 0.58) * (0.74 + 0.26 * t));
        const L = 0.030 + rnd() * 0.028, W = 0.014 + rnd() * 0.011;
        leaf(bx + Math.cos(la) * L * 0.85, by + Math.sin(la) * L * 0.85, L, W, la, lit, rnd() > 0.90 ? 1 : 0);
      }
      // terminal leaf at each twig tip
      leaf(x2, y2, 0.034 + rnd() * 0.024, 0.015 + rnd() * 0.011, a + (rnd() - 0.5) * 0.5, 0.68 + rnd() * 0.32, rnd() > 0.86 ? 1 : 0);
    }
    // inner leaves cover the point where the twigs meet
    for (let i = 0; i < 90; i++) {
      const a = rnd() * Math.PI * 2, r = 0.15 * Math.sqrt(rnd());
      leaf(0.5 + Math.cos(a) * r, 0.5 + Math.sin(a) * r, 0.032 + rnd() * 0.024, 0.015 + rnd() * 0.010, a + (rnd() - 0.5) * 1.6, 0.30 + rnd() * 0.45, 0);
    }
    // crisp stray leaves break up the outer silhouette
    for (let i = 0; i < 68; i++) {
      const a = rnd() * Math.PI * 2, r = 0.265 + rnd() * 0.125;
      leaf(0.5 + Math.cos(a) * r, 0.5 + Math.sin(a) * r, 0.034 + rnd() * 0.026, 0.015 + rnd() * 0.011, a + (rnd() - 0.5) * 0.9, 0.58 + rnd() * 0.42, rnd() > 0.86 ? 1 : 0);
    }
  }
  return cutoutFromCanvas(cv);
}

// Woodland fern clump (512²): arching fronds with paired leaflets, used by forest understory cards.
let fernTex = null;
function makeFernTexture() {
  const S = 512;
  const cv = document.createElement('canvas'); cv.width = cv.height = S;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, S, S);
  let seed = 55443322;
  const rnd = () => { seed = (Math.imul(seed, 16807)) % 2147483647; return (seed & 0x7fffffff) / 2147483647; };
  const fronds = 9;
  for (let f = 0; f < fronds; f++) {
    const spread = ((f / (fronds - 1)) - 0.5) * 2.0;
    const lean = spread * 0.95 + (rnd() - 0.5) * 0.25;
    const length = (0.62 + rnd() * 0.30) * S;
    const x0 = S * 0.5 + spread * 14, y0 = S - 8;
    const x1 = x0 + lean * length * 0.34, y1 = y0 - length * 0.62;
    const x2 = x0 + lean * length * 0.78, y2 = y0 - length * (0.86 + 0.10 * (1 - Math.abs(spread)));
    ctx.strokeStyle = 'rgba(58,86,38,0.92)'; ctx.lineWidth = 4.2; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(x1, y1, x2, y2); ctx.stroke();
    const pinnae = 19;
    for (let k = 1; k <= pinnae; k++) {
      const t = k / (pinnae + 0.5);
      const q = 1 - t;
      const bx = q * q * x0 + 2 * q * t * x1 + t * t * x2, by = q * q * y0 + 2 * q * t * y1 + t * t * y2;
      const dx = 2 * q * (x1 - x0) + 2 * t * (x2 - x1), dy = 2 * q * (y1 - y0) + 2 * t * (y2 - y1);
      const ta = Math.atan2(dy, dx);
      const len = (1.0 - t * 0.82) * (36 + rnd() * 12) * (0.78 + 0.28 * Math.abs(spread));
      const lit = 0.35 + 0.55 * t + rnd() * 0.25;
      for (const sd of [-1, 1]) {
        const la = ta + sd * (1.08 + (rnd() - 0.5) * 0.2);
        const mx = bx + Math.cos(la) * len * 0.55, my = by + Math.sin(la) * len * 0.55;
        const ex = bx + Math.cos(la) * len, ey = by + Math.sin(la) * len;
        ctx.strokeStyle = `rgba(${Math.floor(40 + lit * 44)},${Math.floor(84 + lit * 68)},${Math.floor(30 + lit * 30)},0.95)`;
        ctx.lineWidth = 3.4 + rnd() * 2.4; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(bx, by); ctx.quadraticCurveTo(mx, my, ex, ey); ctx.stroke();
        ctx.strokeStyle = `rgba(${Math.floor(86 + lit * 54)},${Math.floor(132 + lit * 64)},${Math.floor(58 + lit * 34)},0.55)`;
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(ex, ey); ctx.stroke();
      }
    }
  }
  return cutoutFromCanvas(cv);
}

// Far trees are photographs of the near models: each species is rendered from four sides at startup, so
// shape, light and snow line up when a tree changes over. r = leaf light, g = upward-facing, b = outer crown.
const TREE_W = 256, TREE_H = 512, TREE_VIEWS = 4;
const TREE_SPECIES = [0, 1, 22, 15];
const TREE_FAR_GEO = { 0: 5, 1: 6, 22: 23, 15: 16 };
let treeTex = null;
const VS_TREE_BAKE = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in float aMat;
layout(location=5) in vec2 aUv;
uniform vec4 uFrame; // half width, base y, top y, view angle
out vec3 vLocal, vN;
out vec2 vUv;
out float vMat;
void main(){
  float c = cos(uFrame.w), s = sin(uFrame.w);
  vec3 p = vec3(aPos.x * c - aPos.z * s, aPos.y, aPos.x * s + aPos.z * c);
  vN = vec3(aNormal.x * c - aNormal.z * s, aNormal.y, aNormal.x * s + aNormal.z * c);
  vLocal = aPos; vUv = aUv; vMat = aMat;
  float y = p.y - p.z * 0.16;
  gl_Position = vec4(p.x / uFrame.x, (y - uFrame.y) / (uFrame.z - uFrame.y) * -2.0 + 1.0, -p.z / 12.0, 1.0);
}`;
const FS_TREE_BAKE = `#version 300 es
precision highp float;
in vec3 vLocal, vN;
in vec2 vUv;
in float vMat;
uniform sampler2D uFoliage0, uFoliage1, uFoliage2;
uniform float uSpecies;
out vec4 o;
void main(){
  int m = int(vMat + 0.5);
  float light = 0.42, outer = 0.25;
  vec3 n = normalize(vN);
  if (n.z < 0.0) n = -n;
  if (m == 1) {
    vec4 t = texture(uFoliage0, vUv); if (t.a < 0.38) discard;
    light = min(dot(t.rgb, vec3(0.30, 0.56, 0.14)) * 1.42, 1.35) * mix(0.72, 1.06, smoothstep(0.8, 8.0, vLocal.y));
    outer = smoothstep(0.15, 0.95, length(vLocal.xz) / mix(2.55, 0.25, clamp((vLocal.y - 1.0) / 8.6, 0.0, 1.0)));
  } else if (m == 2) {
    vec4 t = texture(uFoliage1, vUv); if (t.a < 0.36) discard;
    light = min(dot(t.rgb, vec3(0.30, 0.58, 0.12)) * 1.34, 1.35) * (uSpecies > 2.5 ? 0.86 : mix(0.66, 1.06, smoothstep(2.0, 7.2, vLocal.y)));
    outer = uSpecies > 2.5 ? smoothstep(0.18, 2.30, length(vLocal.xz))
      : smoothstep(0.30, 1.05, length((vLocal - vec3(0.0, 4.6, 0.0)) * vec3(0.40, 0.46, 0.40)));
  } else if (m == 23) {
    vec4 t = texture(uFoliage2, vUv); if (t.a < 0.36) discard;
    light = min(dot(t.rgb, vec3(0.30, 0.58, 0.12)) * 1.42, 1.35) * mix(0.66, 1.06, smoothstep(1.2, 6.0, vLocal.y));
    outer = smoothstep(0.18, 2.30, length(vLocal.xz));
  }
  o = vec4(light / 1.5, smoothstep(0.05, 0.55, n.y), outer, 1.0);
}`;
function treeFrame(geo) {
  let r = 0, top = 0;
  for (let i = 0; i < geo.length; i += 9) {
    r = Math.max(r, Math.hypot(geo[i], geo[i + 2]));
    top = Math.max(top, geo[i + 1]);
  }
  return { half: r * 1.03, base: -0.35, top: top + 0.55 };
}
function bakeTreeTexture() {
  const prog = program(VS_TREE_BAKE, FS_TREE_BAKE);
  const color = texture2D(TREE_W, TREE_H, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const depth = texture2D(TREE_W, TREE_H, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  const fbo = framebuffer(color, depth);
  const data = new Uint8Array(TREE_W * TREE_H * 4 * TREE_VIEWS * TREE_SPECIES.length);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.viewport(0, 0, TREE_W, TREE_H);
  gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
  gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
  gl.clearColor(0, 0, 0, 0);
  gl.useProgram(prog.p);
  for (let i = 0; i < 3; i++) {
    gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, foliageTex[i]);
    gl.uniform1i(prog.u[`uFoliage${i}`], i);
  }
  const drop = [color, depth];
  TREE_SPECIES.forEach((kind, sp) => {
    const geo = propGeos[kind], frame = treeFrame(geo);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = buffer(geo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 24);
    gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 2, gl.FLOAT, false, 36, 28);
    gl.uniform1f(prog.u.uSpecies, sp);
    for (let v = 0; v < TREE_VIEWS; v++) {
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform4f(prog.u.uFrame, frame.half, frame.base, frame.top, (v / TREE_VIEWS) * Math.PI * 2 + 0.4);
      gl.drawArrays(gl.TRIANGLES, 0, geo.length / 9);
      gl.readPixels(0, 0, TREE_W, TREE_H, gl.RGBA, gl.UNSIGNED_BYTE, data, (sp * TREE_VIEWS + v) * TREE_W * TREE_H * 4);
    }
    gl.bindVertexArray(null);
    gl.deleteVertexArray(vao); gl.deleteBuffer(vbo);
  });
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(fbo); drop.forEach((t) => gl.deleteTexture(t)); gl.deleteProgram(prog.p);
  return cutoutTexture(data, TREE_W, TREE_H, TREE_VIEWS * TREE_SPECIES.length, gl.TEXTURE_2D_ARRAY);
}

// Tileable cloud density texture (256²): R = low, G = mid detail, B = high detail.
let cloudTex = null;
function makeCloudTexture(size = 512) {
  const data = new Uint8Array(size * size * 4);
  const wrapM = (v) => ((v % size) + size) % size;
  const hash = (x, y, sd) => {
    x = wrapM(x); y = wrapM(y);
    let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(sd, 1442695041)) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
  };
  const pn = (u, v, period, sd) => {
    const fx = u * period, fy = v * period;
    const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
    const wrap = (n) => ((n % period) + period) % period;
    const h = (ix, iy) => hash(wrap(ix), wrap(iy), sd);
    const a = h(x0, y0), b = h(x0 + 1, y0), c = h(x0, y0 + 1), d = h(x0 + 1, y0 + 1);
    return (a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy;
  };
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = x / size, v = y / size;
    const low = pn(u, v, 4, 51) * 0.42 + pn(u, v, 8, 52) * 0.26 + pn(u, v, 16, 53) * 0.18 + pn(u, v, 32, 54) * 0.14;
    const mid = pn(u, v, 10, 61) * 0.42 + pn(u, v, 22, 62) * 0.30 + pn(u, v, 48, 63) * 0.18 + pn(u, v, 96, 64) * 0.10;
    const hi = pn(u, v, 28, 71) * 0.38 + pn(u, v, 64, 72) * 0.30 + pn(u, v, 128, 73) * 0.20 + pn(u, v, 220, 74) * 0.12;
    const i = (y * size + x) * 4;
    data[i] = Math.round(low * 255); data[i + 1] = Math.round(mid * 255); data[i + 2] = Math.round(hi * 255); data[i + 3] = 255;
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  return tex;
}

// Tileable terrain pattern maps (512²): R = albedo pattern, G/B = normal xy, A = height/occlusion.
let patternTex = [null, null]; // 0 meadow, 1 rock
function makePatternTexture(kind, size = 1024) {
  const data = new Uint8Array(size * size * 4);
  const hash = (x, y, sd) => {
    x = ((x % size) + size) % size; y = ((y % size) + size) % size;
    let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(sd, 1442695041)) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
  };
  const pn = (u, v, period, sd) => {
    const fx = u * period, fy = v * period;
    const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
    const wrap = (n) => ((n % period) + period) % period;
    const h = (ix, iy) => hash(wrap(ix), wrap(iy), sd);
    const a = h(x0, y0), b = h(x0 + 1, y0), c = h(x0, y0 + 1), d = h(x0 + 1, y0 + 1);
    return (a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy;
  };
  const height = new Float32Array(size * size);
  const alb = new Float32Array(size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = x / size, v = y / size;
    let hgt, a;
    if (kind === 0) {
      const clump = pn(u, v, 18, 1) * 0.40 + pn(u, v, 52, 2) * 0.32 + pn(u, v, 140, 3) * 0.18 + pn(u, v, 260, 4) * 0.10;
      const fine = hash(x, y, 99) * 0.45 + hash(x >> 1, y, 17) * 0.35 + hash(x >> 2, y >> 1, 29) * 0.20;
      const strand = pn(u, v * 6.0, 512, 5) * 0.45 + pn(u, v * 3.0, 256, 6) * 0.25 + fine * 0.30;
      const soil = pn(u, v, 9, 23) * 0.7 + pn(u, v, 27, 24) * 0.3;
      hgt = clump * 0.55 + strand * 0.45;
      a = 0.50 + (strand - 0.5) * 1.15 + (clump - 0.5) * 0.75;
      if (soil < 0.40) { a *= 0.56; hgt *= 0.52; }
      if (soil > 0.72) { a *= 1.12; }
      a += (fine - 0.5) * 0.18;
    } else {
      const base = pn(u, v, 9, 31) * 0.45 + pn(u, v, 32, 32) * 0.30 + pn(u, v, 110, 33) * 0.17 + pn(u, v, 230, 34) * 0.08;
      const crackN = Math.abs(pn(u, v, 13, 37) - 0.5) * 2.0;
      const crackN2 = Math.abs(pn(u, v * 2.0, 41, 38) - 0.5) * 2.0;
      const crack = Math.pow(1.0 - Math.min(1.0, crackN), 4.0) * 0.75 + Math.pow(1.0 - Math.min(1.0, crackN2), 5.0) * 0.35;
      const strata = Math.sin((v * 11.0 + base * 3.5) * 6.2831) * 0.5 + 0.5;
      const fleck = Math.max(0, Math.min(1, (hash(x, y, 55) - 0.72) / 0.18));
      hgt = base * 0.62 + strata * 0.22 - crack * 0.42 + fleck * 0.08;
      a = 0.55 + (base - 0.5) * 0.9 + (strata - 0.5) * 0.32 - crack * 0.38 + fleck * 0.16;
    }
    height[y * size + x] = hgt;
    alb[y * size + x] = Math.max(0, Math.min(1, a));
  }
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = (y * size + x) * 4;
    const l = height[y * size + ((x - 1 + size) % size)], r = height[y * size + ((x + 1) % size)];
    const up = height[((y - 1 + size) % size) * size + x], dn = height[((y + 1) % size) * size + x];
    const nx = (l - r) * 12.0, ny = (up - dn) * 12.0, nz = 1.0, nl = Math.hypot(nx, ny, nz) || 1;
    data[i] = Math.round(alb[y * size + x] * 255);
    data[i + 1] = Math.round((nx / nl * 0.5 + 0.5) * 255);
    data[i + 2] = Math.round((ny / nl * 0.5 + 0.5) * 255);
    data[i + 3] = Math.round(Math.min(1, Math.max(0, height[y * size + x] * 1.25 - 0.05)) * 255);
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  return tex;
}

// Tileable procedural detail map (normal in RGB, height in A) generated once on the CPU.
let detailTex = null;
function makeDetailTexture(size = 512) {
  const data = new Uint8Array(size * size * 4);
  const hash = (x, y) => {
    x = ((x % size) + size) % size; y = ((y % size) + size) % size;
    let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263)) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
  };
  const hgt = new Float32Array(size * size);
  const oct = [[3, 0.34], [6, 0.22], [12, 0.16], [24, 0.12], [48, 0.09], [96, 0.07]];
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let v = 0;
    for (const [freq, amp] of oct) {
      const fx = x / size * freq, fy = y / size * freq;
      const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
      const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
      const a = hash(x0 % freq, y0 % freq), b = hash((x0 + 1) % freq, y0 % freq);
      const c = hash(x0 % freq, (y0 + 1) % freq), d = hash((x0 + 1) % freq, (y0 + 1) % freq);
      v += amp * ((a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy);
    }
    hgt[y * size + x] = v;
  }
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const l = hgt[y * size + ((x - 1 + size) % size)], r = hgt[y * size + ((x + 1) % size)];
    const u = hgt[((y - 1 + size) % size) * size + x], dn = hgt[((y + 1) % size) * size + x];
    const nx = (l - r) * 9.0, ny = (u - dn) * 9.0, nz = 1.0, nl = Math.hypot(nx, ny, nz) || 1;
    const i = (y * size + x) * 4;
    data[i] = Math.round((nx / nl * 0.5 + 0.5) * 255);
    data[i + 1] = Math.round((ny / nl * 0.5 + 0.5) * 255);
    data[i + 2] = Math.round((nz / nl * 0.5 + 0.5) * 255);
    data[i + 3] = Math.round(Math.min(1, Math.max(0, hgt[y * size + x] * 1.35 - 0.12)) * 255);
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  return tex;
}
function cloudShadowAt(p) {
  const t = (420 - p[1]) / Math.max(sunDir[1], 0.18);
  const cx = p[0] + sunDir[0] * t, cz = p[2] + sunDir[2] * t;
  const u = cx * 0.0016 + performance.now() / 1000 * 0.004, v = cz * 0.0016 + 3.7;
  let n = 0, a = 0.5, fx = u, fy = v;
  for (let i = 0; i < 4; i++) {
    n += a * ((Math.sin(fx * 12.9898 + fy * 78.233) * 43758.5453) % 1 * 0.5 + 0.5);
    fx *= 2.03; fy *= 2.03; a *= 0.5;
  }
  return n;
}
let GRID = 513;
let wasm = null;
const BOIDS_N = 140;
const GAME_STATE_WORDS = 32;
const GAME_ENEMY_WORDS = 24;
const GAME_NODE_WORDS = 6;
const GAME_NPC_WORDS = 16;
const GAME_FX_WORDS = 10;
const GAME_MAX_ENEMIES = 8;
const GAME_MAX_NODES = 24;
const GAME_MAX_NPCS = 18;
const GAME_FX_MAX = 160;
const AUDIO_SCRATCH_LEN = 408000; // 8.5 s @ 48 kHz: one ambience loop + crossfade tail
let boidsPtr = 0, playerPtr = 0, inputPtr = 0, sunOutPtr = 0, windOutPtr = 0;
let gameStatePtr = 0, gameEnemiesPtr = 0, gameNodesPtr = 0, npcPtr = 0, fxPtr = 0;
let audioScratchPtr = 0;
let audio = null;
function f32view(ptr, len) { return new Float32Array(wasm.memory.buffer, ptr, len); }
let world = null; // { heights, store, info, instances }

async function initWasm() {
  const bytes = await (await fetch('./world.wasm')).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes);
  wasm = instance.exports;
  wasm.__wasm_call_ctors();
  GRID = Number(wasm.vespera_grid_size());
  boidsPtr = wasm.blood_alloc(BOIDS_N * 8 * 4, 16);
  playerPtr = wasm.blood_alloc(8 * 4, 16);
  inputPtr = wasm.blood_alloc(8 * 4, 16);
  sunOutPtr = wasm.blood_alloc(8 * 4, 16);
  windOutPtr = wasm.blood_alloc(8 * 4, 16);
  gameStatePtr = wasm.blood_alloc(GAME_STATE_WORDS * 4, 16);
  gameEnemiesPtr = wasm.blood_alloc(GAME_MAX_ENEMIES * GAME_ENEMY_WORDS * 4, 16);
  gameNodesPtr = wasm.blood_alloc(GAME_MAX_NODES * GAME_NODE_WORDS * 4, 16);
  npcPtr = wasm.blood_alloc(GAME_MAX_NPCS * GAME_NPC_WORDS * 4, 16);
  fxPtr = wasm.blood_alloc(GAME_FX_MAX * GAME_FX_WORDS * 4, 16);
  audioScratchPtr = wasm.blood_alloc(AUDIO_SCRATCH_LEN * 4, 16);
  audio = new AudioEngine(wasm, audioScratchPtr, AUDIO_SCRATCH_LEN);
  const unlockAudio = () => { if (audio) audio.unlock(); };
  window.addEventListener('pointerdown', unlockAudio, { capture: true, passive: true });
  window.addEventListener('keydown', unlockAudio, { capture: true });
  window.addEventListener('touchstart', unlockAudio, { capture: true, passive: true });
  f32view(sunOutPtr, 8).set([30, 0, 0, 0, 0, 0, 0, 0]);
}

function sampleHeight(heights, x, z, size) {
  const fx = (x / size + 0.5) * (GRID - 1);
  const fz = (z / size + 0.5) * (GRID - 1);
  const x0 = Math.max(0, Math.min(GRID - 2, Math.floor(fx)));
  const z0 = Math.max(0, Math.min(GRID - 2, Math.floor(fz)));
  const tx = Math.max(0, Math.min(1, fx - x0)), tz = Math.max(0, Math.min(1, fz - z0));
  const h00 = heights[x0 * GRID + z0], h10 = heights[(x0 + 1) * GRID + z0];
  const h01 = heights[x0 * GRID + z0 + 1], h11 = heights[(x0 + 1) * GRID + z0 + 1];
  return (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz;
}

// Tileable road mask (513² RGBA8): R = dirt road, G = village cobble, B = max(R,G) for fast culling.
function buildRoads(sites, info) {
  const N = GRID, size = info[0], wl = info[1];
  const R = new Float32Array(N * N), G = new Float32Array(N * N);
  const w2g = (x) => (x / size + 0.5) * (N - 1);
  const stamp = (arr, x, z, rad, strength, minH) => {
    const gx = w2g(x), gz = w2g(z);
    const r = rad + 0.9;
    const x0 = Math.max(0, Math.floor(gx - r)), x1 = Math.min(N - 1, Math.ceil(gx + r));
    const z0 = Math.max(0, Math.floor(gz - r)), z1 = Math.min(N - 1, Math.ceil(gz + r));
    for (let gi = z0; gi <= z1; gi++) for (let gj = x0; gj <= x1; gj++) {
      const d = Math.hypot(gj - gx, gi - gz);
      if (d > r) continue;
      if (minH !== undefined) {
        // Water check: grid cell height (heights layout is [x*N+z]).
        if (world && world.heights && world.heights[gj * N + gi] < minH) continue;
      }
      const t = Math.max(0, 1 - Math.max(0, d - rad * 0.42) / (rad * 0.88));
      const v = strength * t * t * (3 - 2 * t);
      const k = gi * N + gj;
      if (v > arr[k]) arr[k] = v;
    }
  };
  const siteN = sites.length / 4;
  // Plaza cobble rings.
  for (let i = 0; i < siteN; i++) stamp(G, sites[i * 4], sites[i * 4 + 1], 13.2, 0.96);
  // Curved road loop connecting every settlement.
  const curve = (ax, az, bx, bz, bend, seed) => {
    const len = Math.hypot(bx - ax, bz - az);
    const steps = Math.max(8, Math.ceil(len / 0.55));
    const nx = -(bz - az) / (len || 1), nz = (bx - ax) / (len || 1);
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const e = Math.sin(t * Math.PI);
      const wag = Math.sin(t * Math.PI * 3.0 + seed) * 2.2 * e;
      const off = bend * e + wag;
      stamp(R, ax + (bx - ax) * t + nx * off, az + (bz - az) * t + nz * off, 2.35, 0.95, wl + 0.15);
    }
  };
  // Route lanes through low ground: pick the bend with the lowest terrain cost (no cliff climbs).
  const heightAtGrid = (x, z) => {
    if (!world || !world.heights) return 0;
    const gx = Math.max(0, Math.min(N - 1, Math.round(w2g(x))));
    const gz = Math.max(0, Math.min(N - 1, Math.round(w2g(z))));
    return world.heights[gx * N + gz];
  };
  const curveCost = (ax, az, bx, bz, bend, seed) => {
    const len = Math.hypot(bx - ax, bz - az);
    const steps = Math.max(14, Math.ceil(len / 6));
    const nx = -(bz - az) / (len || 1), nz = (bx - ax) / (len || 1);
    let cost = 0;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps, e = Math.sin(t * Math.PI);
      const off = bend * e + Math.sin(t * Math.PI * 3 + seed) * 2.2 * e;
      const h = heightAtGrid(ax + (bx - ax) * t + nx * off, az + (bz - az) * t + nz * off) - wl;
      cost += Math.max(0, h) + (h < 0.2 ? 30 : 0) + (h > 48 ? 80 : 0);
    }
    return cost / steps;
  };
  for (let i = 0; i < siteN; i++) {
    const j = (i + 1) % siteN;
    const ax = sites[i * 4], az = sites[i * 4 + 1], bx = sites[j * 4], bz = sites[j * 4 + 1];
    const seed = i * 1.7 + 0.4;
    let bestBend = 0, bestCost = 1e18;
    for (const cand of [-52, -34, -18, -6, 6, 18, 34, 52]) {
      const c = curveCost(ax, az, bx, bz, cand, seed);
      if (c < bestCost) { bestCost = c; bestBend = cand; }
    }
    curve(ax, az, bx, bz, bestBend, seed);
  }
  // Short lane from each site toward the nearest low ground / shore so villages open to the water.
  if (world && world.heights) {
    for (let i = 0; i < siteN; i++) {
      const sx = sites[i * 4], sz = sites[i * 4 + 1];
      let bestX = sx, bestZ = sz, bestD = 1e9;
      for (let a = 0; a < 24; a++) {
        const ang = (a / 24) * Math.PI * 2;
        for (let d = 24; d <= 150; d += 6) {
          const px = sx + Math.cos(ang) * d, pz = sz + Math.sin(ang) * d;
          if (Math.abs(px) > size * 0.48 || Math.abs(pz) > size * 0.48) break;
          const gx = Math.max(0, Math.min(N - 1, Math.round(w2g(px))));
          const gz = Math.max(0, Math.min(N - 1, Math.round(w2g(pz))));
          if (world.heights[gx * N + gz] < wl + 0.35) {
            if (d < bestD) { bestD = d; bestX = px; bestZ = pz; }
            break;
          }
        }
      }
      if (bestD < 1e8) {
        const seed = i * 2.3 + 0.7;
        let bb = 0, bc = 1e18;
        for (const cand of [-14, -5, 5, 14]) {
          const c = curveCost(sx, sz, bestX, bestZ, cand, seed);
          if (c < bc) { bc = c; bb = cand; }
        }
        curve(sx, sz, bestX, bestZ, bb, seed);
      }
    }
  }
  const data = new Uint8Array(N * N * 4);
  for (let k = 0; k < N * N; k++) {
    const r = Math.min(1, R[k]), g = Math.min(1, G[k]);
    data[k * 4] = Math.round(r * 255);
    data[k * 4 + 1] = Math.round(g * 255);
    data[k * 4 + 2] = Math.round(Math.max(r, g) * 255);
  }
  return { data };
}

// Radius in metres of the shaded, litter-covered earth beneath each kind of object.
const GROUND_STAIN = { 0: [2.9, 0.80], 1: [3.2, 0.72], 22: [3.6, 0.75], 15: [1.9, 0.60], 2: [1.7, 0.62], 3: [2.7, 0.85], 20: [1.7, 0.55], 27: [1.8, 0.50],
  7: [5.0, 0.95], 8: [6.4, 0.95], 9: [3.7, 0.95], 14: [3.8, 0.95], 10: [2.1, 0.70], 13: [1.7, 0.65] };
// Writes object contact into the free alpha channel of the road mask, one texel per metre.
function stainGround(data, instances, count, size) {
  const N = GRID;
  for (let i = 0; i < count; i++) {
    const o = i * 8, kind = Math.round(instances[o + 5]);
    const stain = GROUND_STAIN[kind];
    if (!stain) continue;
    const x = instances[o], z = instances[o + 2];
    if (VEG_KINDS.has(kind) && roadWeightAt(data, x, z, size) > 0.32) continue;
    const r = Math.max(1.5, stain[0] * instances[o + 3]);
    const cx = (x / size + 0.5) * (N - 1), cz = (z / size + 0.5) * (N - 1);
    for (let gz = Math.max(0, Math.ceil(cz - r)); gz <= Math.min(N - 1, cz + r); gz++) {
      for (let gx = Math.max(0, Math.ceil(cx - r)); gx <= Math.min(N - 1, cx + r); gx++) {
        const d = Math.hypot(gx - cx, gz - cz) / r;
        if (d >= 1) continue;
        const t = 1 - d, k = (gz * N + gx) * 4 + 3;
        // Overlapping crowns deepen the shade without ever saturating into a hard blot.
        data[k] += Math.round((255 - data[k]) * stain[1] * t * t * (3 - 2 * t));
      }
    }
  }
}
function roadWeightAt(mask, x, z, size) {
  const N = GRID;
  const gx = Math.round((x / size + 0.5) * (N - 1)), gz = Math.round((z / size + 0.5) * (N - 1));
  if (gx < 0 || gx >= N || gz < 0 || gz >= N) return 0;
  return mask[(gz * N + gx) * 4 + 2] / 255;
}

function generateWorld(preset, seed) {
  const maxInst = 14000;
  const hPtr = wasm.blood_alloc(GRID * GRID * 4, 16);
  const iPtr = wasm.blood_alloc(maxInst * 8 * 4, 16);
  const infoPtr = wasm.blood_alloc(40 * 4, 16);
  const count = Number(wasm.vespera_world_generate(BigInt(seed), BigInt(preset), hPtr, GRID * GRID, iPtr, maxInst * 8, BigInt(maxInst)));
  wasm.vespera_preset_info(BigInt(preset), infoPtr, 40);
  const heights = Float32Array.from(new Float32Array(wasm.memory.buffer, hPtr, GRID * GRID));
  const inst = Float32Array.from(new Float32Array(wasm.memory.buffer, iPtr, count * 8));
  const info = Float32Array.from(new Float32Array(wasm.memory.buffer, infoPtr, 35));
  wasm.blood_free(hPtr, GRID * GRID * 4);
  wasm.blood_free(iPtr, maxInst * 8 * 4);
  wasm.blood_free(infoPtr, 40 * 4);
  const sitePtr = wasm.blood_alloc(64, 16);
  const siteN = Number(wasm.vespera_sites(BigInt(preset), BigInt(seed), sitePtr, 12));
  const sites = Float32Array.from(new Float32Array(wasm.memory.buffer, sitePtr, siteN * 4));
  wasm.blood_free(sitePtr, 64);
  const out = { heights, instances: inst, count, info, sites, roads: null };
  // Roads sample terrain heights lazily via `world`; bind a temporary handle for buildRoads.
  const prevWorld = world;
  world = out;
  out.roads = buildRoads(sites, info);
  world = prevWorld;
  return out;
}

// ---------------------------------------------------------------------------------------------
// Mesh builders
// ---------------------------------------------------------------------------------------------
function buildTerrain(heights) {
  const VSTRIDE = 7; // pos(3), normal(3), surface height(1)
  const mainVerts = new Float32Array(GRID * GRID * VSTRIDE);
  const size = world.info[0];
  const cell = size / (GRID - 1);
  for (let gx = 0; gx < GRID; gx++) {
    for (let gz = 0; gz < GRID; gz++) {
      const i = gx * GRID + gz;
      const x = (gx / (GRID - 1) - 0.5) * size;
      const z = (gz / (GRID - 1) - 0.5) * size;
      const h = heights[i];
      const hL = heights[Math.max(0, gx - 1) * GRID + gz];
      const hR = heights[Math.min(GRID - 1, gx + 1) * GRID + gz];
      const hD = heights[gx * GRID + Math.max(0, gz - 1)];
      const hU = heights[gx * GRID + Math.min(GRID - 1, gz + 1)];
      let nx = hL - hR, ny = 2 * cell, nz = hD - hU;
      const nl = Math.hypot(nx, ny, nz) || 1;
      mainVerts.set([x, h, z, nx / nl, ny / nl, nz / nl, h], i * VSTRIDE);
    }
  }
  // Chunked LOD (16x16 chunks, stride 1/2/4) in ONE element buffer + ONE VAO.
  // Each chunk LOD gets a downward skirt on its 4 edges so neighbouring LODs never show cracks.
  const NV = GRID * GRID;
  const CH = 32;
  const chunksN = (GRID - 1) / CH;
  const skirtDepth = 40.0;
  const extra = [];
  const ebo = [];
  const chunks = [];
  for (let cz = 0; cz < chunksN; cz++) for (let cx = 0; cx < chunksN; cx++) {
    let minY = 1e9, maxY = -1e9;
    for (let gx = cx * CH; gx <= cx * CH + CH; gx++) for (let gz = cz * CH; gz <= cz * CH + CH; gz++) {
      const h = heights[gx * GRID + gz];
      if (h < minY) minY = h; if (h > maxY) maxY = h;
    }
    const x0 = (cx * CH / (GRID - 1) - 0.5) * size, x1 = ((cx * CH + CH) / (GRID - 1) - 0.5) * size;
    const z0 = (cz * CH / (GRID - 1) - 0.5) * size, z1 = ((cz * CH + CH) / (GRID - 1) - 0.5) * size;
    const center = [(x0 + x1) / 2, (minY - skirtDepth + maxY) / 2, (z0 + z1) / 2];
    const radius = Math.hypot((x1 - x0) / 2, (maxY - minY + skirtDepth) / 2, (z1 - z0) / 2);
    const idxOffsets = [], idxCounts = [];
    for (const stride of [1, 2, 4]) {
      const start = ebo.length;
      for (let gx = cx * CH; gx < cx * CH + CH; gx += stride) for (let gz = cz * CH; gz < cz * CH + CH; gz += stride) {
        const a = gx * GRID + gz, b = (gx + stride) * GRID + gz, c = gx * GRID + gz + stride, d = (gx + stride) * GRID + gz + stride;
        ebo.push(a, c, b, b, c, d);
      }
      const addSkirt = (pts) => {
        const low = [];
        for (const gi of pts) {
          const gx = Math.floor(gi / GRID), gz = gi % GRID;
          const x = (gx / (GRID - 1) - 0.5) * size, z = (gz / (GRID - 1) - 0.5) * size;
          const nx = mainVerts[gi * VSTRIDE + 3], ny = mainVerts[gi * VSTRIDE + 4], nz = mainVerts[gi * VSTRIDE + 5];
          // Skirt keeps the top vertex normal and surface height so the cliff face has no shading/splat seam.
          extra.push(x, heights[gi] - skirtDepth, z, nx, ny, nz, heights[gi]);
          low.push(NV + extra.length / VSTRIDE - 1);
        }
        for (let i = 0; i + 1 < pts.length; i++) ebo.push(pts[i], low[i], pts[i + 1], pts[i + 1], low[i], low[i + 1]);
      };
      const e0 = [], e1 = [], e2 = [], e3 = [];
      for (let g = 0; g <= CH; g += stride) {
        e0.push((cx * CH + g) * GRID + cz * CH);
        e1.push((cx * CH + g) * GRID + cz * CH + CH);
        e2.push((cx * CH) * GRID + cz * CH + g);
        e3.push((cx * CH + CH) * GRID + cz * CH + g);
      }
      addSkirt(e0); addSkirt(e1); addSkirt(e2); addSkirt(e3);
      idxOffsets.push(start * 4);
      idxCounts.push(ebo.length - start);
    }
    chunks.push({ center, radius, idxOffsets, idxCounts, x0, x1, z0, z1, minY, maxY, lod: 1 });
  }
  const vdata = new Float32Array(NV * VSTRIDE + extra.length);
  vdata.set(mainVerts, 0);
  vdata.set(extra, NV * VSTRIDE);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  buffer(vdata);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, VSTRIDE * 4, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, VSTRIDE * 4, 12);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, VSTRIDE * 4, 24);
  buffer(new Uint32Array(ebo), gl.ELEMENT_ARRAY_BUFFER);
  gl.bindVertexArray(null);
  return { chunks, size, vao };
}

function frustumPlanes(m) {
  const out = [];
  const add = (a, b, c, d) => { const l = Math.hypot(a, b, c) || 1; out.push([a / l, b / l, c / l, d / l]); };
  add(m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]);
  add(m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]);
  add(m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]);
  add(m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]);
  add(m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]);
  add(m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
  return out;
}
function sphereVisible(planes, c, r) {
  for (let i = 0; i < 6; i++) {
    const p = planes[i];
    if (p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3] < -r) return false;
  }
  return true;
}
function arraysEqual16(a, b) {
  for (let i = 0; i < 16; i++) if (a[i] !== b[i]) return false;
  return true;
}
// Conservative test: does the view frustum cross the water plane inside the water mesh bounds?
function waterVisible(vp, wl, size) {
  const inv = M4.invert(vp);
  let minY = Infinity, maxY = -Infinity, minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < 8; i++) {
    const x = (i & 1) ? 1 : -1, y = (i & 2) ? 1 : -1, z = (i & 4) ? 1 : -1;
    const w = inv[3] * x + inv[7] * y + inv[11] * z + inv[15] || 1e-9;
    const wx = (inv[0] * x + inv[4] * y + inv[8] * z + inv[12]) / w;
    const wy = (inv[1] * x + inv[5] * y + inv[9] * z + inv[13]) / w;
    const wz = (inv[2] * x + inv[6] * y + inv[10] * z + inv[14]) / w;
    if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
    if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
    if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
  }
  if (minY > wl || maxY < wl) return false;
  const span = size * 7;
  return !(maxX < -span || minX > span || maxZ < -span || minZ > span);
}
let statDraws = 0, statTris = 0, statCulled = 0, lastDraws = 0, lastTris = 0, lastCulled = 0;
let occEnabled = !location.search.includes('noocc');
let freezeAnim = false, freezeAnimSet = false, frozenTime = 0;

function buildWater(size) {
  const n = 96;
  const verts = [];
  for (let z = 0; z <= n; z++) for (let x = 0; x <= n; x++) verts.push(x / n - 0.5, z / n - 0.5);
  const idx = [];
  for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) {
    const a = z * (n + 1) + x, b = a + 1, c = a + n + 1, d = c + 1;
    idx.push(a, c, b, b, c, d);
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  buffer(new Float32Array(verts)); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
  buffer(new Uint32Array(idx), gl.ELEMENT_ARRAY_BUFFER);
  gl.bindVertexArray(null);
  return { vao, count: idx.length };
}

// Geometry format: interleaved pos(3), normal(3), mat(1), uv(2) -> 9 floats per vertex.
function makeGeo(tris) {
  return new Float32Array(tris.flat());
}
function pushTri(out, a, b, c, mat, ua = [0, 0], ub = [1, 0], uc = [0, 1]) {
  const n = V3.norm(V3.cross(V3.sub(b, a), V3.sub(c, a)));
  out.push(a[0], a[1], a[2], n[0], n[1], n[2], mat, ua[0], ua[1]);
  out.push(b[0], b[1], b[2], n[0], n[1], n[2], mat, ub[0], ub[1]);
  out.push(c[0], c[1], c[2], n[0], n[1], n[2], mat, uc[0], uc[1]);
}
function pushQuad(out, a, b, c, d, mat, ua, ub, uc, ud) {
  pushTri(out, a, b, c, mat, ua, ub, uc);
  pushTri(out, a, c, d, mat, ua, uc, ud);
}
function pushTriN(out, a, b, c, na, nb, nc, mat, ua = [0, 0], ub = [1, 0], uc = [0, 1]) {
  out.push(a[0], a[1], a[2], na[0], na[1], na[2], mat, ua[0], ua[1]);
  out.push(b[0], b[1], b[2], nb[0], nb[1], nb[2], mat, ub[0], ub[1]);
  out.push(c[0], c[1], c[2], nc[0], nc[1], nc[2], mat, uc[0], uc[1]);
}
function branchGeo(out, p0, p1, r0, r1, segs, mat) {
  const axis = V3.norm(V3.sub(p1, p0));
  const ref = Math.abs(axis[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
  const u = V3.norm(V3.cross(ref, axis));
  const v = V3.cross(axis, u);
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
    const off = (a, r) => {
      const c = Math.cos(a) * r, sn = Math.sin(a) * r;
      return [u[0] * c + v[0] * sn, u[1] * c + v[1] * sn, u[2] * c + v[2] * sn];
    };
    pushQuad(out, V3.add(p0, off(a0, r0)), V3.add(p0, off(a1, r0)), V3.add(p1, off(a1, r1)), V3.add(p1, off(a0, r1)), mat);
  }
}
// Smooth-shaded, noise-displaced icosphere (organic boulders instead of faceted polyhedra).
function icosphereSmoothGeo(out, radius, mat, detail = 1, amp = 0.3, seed = 1.0) {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
  verts = verts.map(v => V3.norm(v));
  let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let d = 0; d < detail; d++) {
    const cache = new Map(); const nf = [];
    const mid = (a, b) => {
      const key = a < b ? a + '_' + b : b + '_' + a;
      if (cache.has(key)) return cache.get(key);
      const m = V3.norm([(verts[a][0] + verts[b][0]) / 2, (verts[a][1] + verts[b][1]) / 2, (verts[a][2] + verts[b][2]) / 2]);
      const idx = verts.push(m) - 1; cache.set(key, idx); return idx;
    };
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nf;
  }
  const pos = verts.map((v) => {
    const n1 = Math.sin(v[0] * 3.1 + 1.7 + seed) * Math.sin(v[1] * 2.7 + 3.1) * 0.48
      + Math.sin(v[2] * 4.3 + v[0] * 2.1 + seed) * 0.34
      + Math.sin((v[0] + v[1] - v[2]) * 6.4 + seed * 2.0) * 0.18;
    const k = 1 + amp * n1;
    return [v[0] * radius * k, (v[1] * 0.74 + 0.30) * radius * k, v[2] * radius * k];
  });
  const nrm = pos.map(() => [0, 0, 0]);
  for (const [a, b, c] of faces) {
    const n = V3.cross(V3.sub(pos[b], pos[a]), V3.sub(pos[c], pos[a]));
    for (const idx of [a, b, c]) { nrm[idx][0] += n[0]; nrm[idx][1] += n[1]; nrm[idx][2] += n[2]; }
  }
  for (let i = 0; i < nrm.length; i++) nrm[i] = V3.norm(nrm[i]);
  for (const [a, b, c] of faces) pushTriN(out, pos[a], pos[b], pos[c], nrm[a], nrm[b], nrm[c], mat);
}

// Broken stone: a sphere cut by random planes, lightly roughened, with softened edges between the faces.
function rockGeo(out, radius, mat, detail, cuts, seed) {
  let r = seed;
  const rnd = () => { r = (r * 16807) % 2147483647; return r / 2147483647; };
  for (let i = 0; i < 8; i++) rnd();
  const t = (1 + Math.sqrt(5)) / 2;
  const verts = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map((v) => V3.norm(v));
  let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let d = 0; d < detail; d++) {
    const cache = new Map(), next = [];
    const mid = (a, b) => {
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (!cache.has(key)) cache.set(key, verts.push(V3.norm(V3.add(verts[a], verts[b]))) - 1);
      return cache.get(key);
    };
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = next;
  }
  const planes = [];
  for (let i = 0; i < cuts; i++) {
    const y = 1 - 2 * (i + 0.5) / cuts, q = Math.sqrt(1 - y * y), a = i * 2.39996 + rnd() * 0.9;
    planes.push({ n: V3.norm([Math.cos(a) * q, y + (rnd() - 0.5) * 0.4, Math.sin(a) * q]), d: 0.66 + rnd() * 0.24 });
  }
  const pos = verts.map((v) => {
    let k = 1;
    for (const { n, d } of planes) { const along = V3.dot(v, n); if (along > 0.05) k = Math.min(k, d / along); }
    k *= 1 + 0.030 * Math.sin(v[0] * 9.1 + seed) * Math.sin(v[1] * 11.3 + v[2] * 7.7);
    return [v[0] * radius * k * 1.12, (v[1] * 0.80 + 0.32) * radius * k, v[2] * radius * k];
  });
  const flat = faces.map(([a, b, c]) => V3.norm(V3.cross(V3.sub(pos[b], pos[a]), V3.sub(pos[c], pos[a]))));
  const smooth = pos.map(() => [0, 0, 0]);
  faces.forEach((f, i) => { for (const v of f) smooth[v] = V3.add(smooth[v], flat[i]); });
  faces.forEach((f, i) => {
    const n = f.map((v) => { const m = V3.norm(smooth[v]); return V3.norm([0, 1, 2].map((c) => m[c] * 0.45 + flat[i][c] * 0.55)); });
    pushTriN(out, pos[f[0]], pos[f[1]], pos[f[2]], n[0], n[1], n[2], mat);
  });
}

function coneGeo(out, yBase, radius, height, segs, mat) {
  const apex = [0, yBase + height, 0];
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
    const p0 = [Math.cos(a0) * radius, yBase, Math.sin(a0) * radius];
    const p1 = [Math.cos(a1) * radius, yBase, Math.sin(a1) * radius];
    pushTri(out, p0, p1, apex, mat);
  }
}
function cylinderGeo(out, y0, y1, r0, r1, segs, mat) {
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
    const b0 = [Math.cos(a0) * r0, y0, Math.sin(a0) * r0], b1 = [Math.cos(a1) * r0, y0, Math.sin(a1) * r0];
    const t0 = [Math.cos(a0) * r1, y1, Math.sin(a0) * r1], t1 = [Math.cos(a1) * r1, y1, Math.sin(a1) * r1];
    pushQuad(out, b0, b1, t1, t0, mat);
  }
}
// Flat upward-facing disc (well water / barrel lids).
function discGeo(out, y, r, segs, mat) {
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
    pushTri(out, [0, y, 0], [Math.cos(a1) * r, y, Math.sin(a1) * r], [Math.cos(a0) * r, y, Math.sin(a0) * r], mat);
  }
}
function icosphereGeo(out, radius, mat, detail = 1, jitter = 0.0) {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
  verts = verts.map(v => V3.norm(v));
  let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let d = 0; d < detail; d++) {
    const cache = new Map(); const nf = [];
    const mid = (a, b) => {
      const key = a < b ? a + '_' + b : b + '_' + a;
      if (cache.has(key)) return cache.get(key);
      const m = V3.norm([(verts[a][0] + verts[b][0]) / 2, (verts[a][1] + verts[b][1]) / 2, (verts[a][2] + verts[b][2]) / 2]);
      const idx = verts.push(m) - 1; cache.set(key, idx); return idx;
    };
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nf;
  }
  const displace = (v, i) => {
    const k = 1 + jitter * (Math.sin(i * 12.9898) * 0.5 + Math.sin(v[0] * 7.1 + v[1] * 5.3) * 0.5);
    return [v[0] * radius * k, v[1] * radius * k, v[2] * radius * k];
  };
  for (const [a, b, c] of faces) pushTri(out, displace(verts[a], a), displace(verts[b], b), displace(verts[c], c), mat);
}

function pushBox(out, cx, cy, cz, sx, sy, sz, mat) {
  const x0 = cx - sx * 0.5, x1 = cx + sx * 0.5, y0 = cy - sy * 0.5, y1 = cy + sy * 0.5, z0 = cz - sz * 0.5, z1 = cz + sz * 0.5;
  const U = [[0, 0], [1, 0], [1, 1], [0, 1]];
  pushQuad(out, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], mat, ...U);
  pushQuad(out, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], mat, ...U);
  pushQuad(out, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], mat, ...U);
  pushQuad(out, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], mat, ...U);
  pushQuad(out, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], mat, ...U);
}
function pushFaceQuad(out, side, x, y, z, w, h, mat) {
  const U = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const hw = w * 0.5, hh = h * 0.5;
  if (side === 'z+') pushQuad(out, [x - hw, y - hh, z], [x + hw, y - hh, z], [x + hw, y + hh, z], [x - hw, y + hh, z], mat, ...U);
  else if (side === 'z-') pushQuad(out, [x + hw, y - hh, z], [x - hw, y - hh, z], [x - hw, y + hh, z], [x + hw, y + hh, z], mat, ...U);
  else if (side === 'x+') pushQuad(out, [x, y - hh, z + hw], [x, y - hh, z - hw], [x, y + hh, z - hw], [x, y + hh, z + hw], mat, ...U);
  else pushQuad(out, [x, y - hh, z - hw], [x, y - hh, z + hw], [x, y + hh, z + hw], [x, y + hh, z - hw], mat, ...U);
}
function pushWindow(out, side, x, y, z, w, h, withShutters = true) {
  // Clean layered joinery: glass on the wall plane, one outer frame, an inset mullion/transom,
  // a projecting sill and shutters hung clear of the frame (never overlapping door frames).
  const horiz = side === 'z+' || side === 'z-';
  const n = (side === 'z+' || side === 'x+') ? 1 : -1;
  const boxAt = (lat, ly, off, latSize, ySize, depth, mat) => {
    if (horiz) pushBox(out, x + lat, y + ly, z + n * off, latSize, ySize, depth, mat);
    else pushBox(out, x + n * off, y + ly, z + lat, depth, ySize, latSize, mat);
  };
  pushFaceQuad(out, side, x, y, z + n * 0.008, w, h, 9);
  const ft = 0.085, fd = 0.10;
  // Outer frame (vertical stiles + head), sitting proud of the glass.
  boxAt(-(w * 0.5 + 0.042), 0, 0.050, ft, h + 0.17, fd, 6);
  boxAt(+(w * 0.5 + 0.042), 0, 0.050, ft, h + 0.17, fd, 6);
  boxAt(0, h * 0.5 + 0.042, 0.050, w + 0.17, ft, fd, 6);
  // Projecting sill.
  boxAt(0, -h * 0.5 - 0.050, 0.070, w + 0.27, 0.095, 0.16, 6);
  // Glazing bars: vertical mullion and a transom across the upper third.
  boxAt(0, 0, 0.058, 0.045, h, 0.075, 6);
  boxAt(0, h * 0.14, 0.052, w, 0.040, 0.062, 6);
  if (withShutters) {
    const sw = w * 0.40, gap = 0.030, zoff = 0.060;
    const sx = w * 0.5 + 0.042 + ft * 0.5 + gap + sw * 0.5;
    boxAt(-sx, 0, zoff, sw, h + 0.07, 0.06, 18);
    boxAt(+sx, 0, zoff, sw, h + 0.07, 0.06, 18);
  }
}
function pushGable(out, baseY, w, d, rise, roofMat, gableMat, trimMat, overhang) {
  const hw = w * 0.5, hd = d * 0.5;
  const ridgeY = baseY + rise;
  pushTri(out, [-hw, baseY, hd], [hw, baseY, hd], [0, ridgeY, hd], gableMat);
  pushTri(out, [hw, baseY, -hd], [-hw, baseY, -hd], [0, ridgeY, -hd], gableMat);
  const ow = hw + overhang, od = hd + overhang, eaveY = baseY - 0.14;
  pushQuad(out, [-ow, eaveY, -od], [-ow, eaveY, od], [0, ridgeY, od], [0, ridgeY, -od], roofMat, [0, 0], [1, 0], [1, 1], [0, 1]);
  pushQuad(out, [ow, eaveY, od], [ow, eaveY, -od], [0, ridgeY, -od], [0, ridgeY, od], roofMat, [0, 0], [1, 0], [1, 1], [0, 1]);
  // Timber soffit boards under the roof (seen from below/eaves instead of a dark back-facing slab).
  const soffitY = eaveY - 0.055, soffitRidge = ridgeY - 0.055;
  pushQuad(out, [-ow, soffitY, -od], [0, soffitRidge, -od], [0, soffitRidge, od], [-ow, soffitY, od], trimMat, [0, 0], [1, 0], [1, 1], [0, 1]);
  pushQuad(out, [ow, soffitY, -od], [ow, soffitY, od], [0, soffitRidge, od], [0, soffitRidge, -od], trimMat, [0, 0], [0, 1], [1, 1], [1, 0]);
  pushBox(out, 0, ridgeY + 0.03, 0, 0.16, 0.14, od * 2 + 0.08, trimMat);
}
function pushDwelling(out, w, d, baseH, wallH, rise, overhang, roofMat, opts = {}) {
  const hw = w * 0.5, hd = d * 0.5;
  // Stone plinth, wall shell and (for the longhouse) a plaster infill band framed by heavy timber.
  pushBox(out, 0, baseH * 0.5, 0, w + 0.34, baseH, d + 0.34, 5);
  pushBox(out, 0, baseH + wallH * 0.5, 0, w, wallH, d, opts.hall ? 6 : 4);
  if (opts.hall) {
    pushBox(out, 0, baseH + wallH * 0.44, 0, w + 0.05, wallH * 0.40, d + 0.05, 4);
  }
  // Corner posts, top plates and sill plates.
  const postH = wallH + 0.12;
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) pushBox(out, sx * hw, baseH + postH * 0.5, sz * hd, 0.17, postH, 0.17, 6);
  pushBox(out, 0, baseH + wallH + 0.04, hd, w + 0.16, 0.16, 0.14, 6);
  pushBox(out, 0, baseH + wallH + 0.04, -hd, w + 0.16, 0.16, 0.14, 6);
  pushBox(out, hw, baseH + wallH + 0.04, 0, 0.14, 0.16, d + 0.16, 6);
  pushBox(out, -hw, baseH + wallH + 0.04, 0, 0.14, 0.16, d + 0.16, 6);
  // Gable roof with ridge cap and chimney.
  const roofBase = baseH + wallH + 0.12;
  pushGable(out, roofBase, w, d, rise, roofMat, 4, 6, overhang);
  const chH = rise * 1.05 + 0.55;
  const chX = w * 0.28, chZ = -d * 0.2;
  pushBox(out, chX, roofBase + chH * 0.5 + 0.1, chZ, 0.52, chH, 0.52, 5);
  pushBox(out, chX, roofBase + chH + 0.18, chZ, 0.66, 0.14, 0.66, 5);
  // Front door, centred, with proper jambs, lintel, handle and a stone doorstep.
  const doorW = opts.hall ? 1.32 : 1.00, doorH = opts.hall ? 2.05 : 1.90;
  const fz = hd + 0.025;
  pushBox(out, 0, baseH + doorH * 0.5, fz + 0.030, doorW, doorH, 0.07, 10);
  pushBox(out, -(doorW * 0.5 + 0.065), baseH + doorH * 0.5, fz + 0.040, 0.13, doorH + 0.14, 0.11, 6);
  pushBox(out, +(doorW * 0.5 + 0.065), baseH + doorH * 0.5, fz + 0.040, 0.13, doorH + 0.14, 0.11, 6);
  pushBox(out, 0, baseH + doorH + 0.065, fz + 0.040, doorW + 0.26, 0.13, 0.11, 6);
  pushBox(out, doorW * 0.33, baseH + doorH * 0.52, fz + 0.075, 0.075, 0.17, 0.05, 11);
  pushBox(out, 0, 0.085, hd + 0.36, doorW + 0.62, 0.17, 0.62, 5);
  // Windows are spaced clear of the door joinery and corner posts.
  const wy = baseH + wallH * 0.56, wh = 0.86;
  if (opts.hall) {
    pushWindow(out, 'z+', 1.72, wy, fz, 0.80, wh);
    pushWindow(out, 'z+', -1.72, wy, fz, 0.80, wh);
    pushWindow(out, 'z-', 1.55, wy, -hd - 0.025, 0.80, wh);
    pushWindow(out, 'z-', -1.55, wy, -hd - 0.025, 0.80, wh);
  } else {
    pushWindow(out, 'z+', 1.44, wy, fz, 0.70, wh);
    pushWindow(out, 'z+', -1.44, wy, fz, 0.70, wh);
    pushWindow(out, 'z-', 0.0, wy, -hd - 0.025, 0.78, wh);
  }
  pushWindow(out, 'x+', hw + 0.025, wy, 0.0, 0.80, wh, false);
  pushWindow(out, 'x-', -hw - 0.025, wy, 0.0, 0.80, wh, false);
  // Small attic light in the gable.
  pushWindow(out, 'z+', 0, roofBase + rise * 0.36, hd + 0.025, 0.38, 0.38, false);
  // Timber window boxes with trailing flowers under the two front windows.
  const boxY = wy - wh * 0.5 - 0.17;
  for (const bx of opts.hall ? [-1.72, 1.72] : [-1.44, 1.44]) {
    pushBox(out, bx, boxY, hd + 0.16, 1.02, 0.16, 0.26, 6);
    pushBox(out, bx, boxY + 0.12, hd + 0.16, 0.92, 0.18, 0.22, 36);
    pushBox(out, bx, boxY + 0.21, hd + 0.16, 0.98, 0.05, 0.24, 36);
  }
}
function pushDwellingFar(out, w, d, baseH, wallH, rise, roofMat, bmat) {
  const hw = w * 0.5, hd = d * 0.5;
  pushBox(out, 0, (baseH + wallH) * 0.5, 0, w + 0.2, baseH + wallH, d + 0.2, bmat);
  const rb = baseH + wallH;
  const od = hd + 0.35, ow = hw + 0.35, eave = rb - 0.12, ridge = rb + rise;
  pushQuad(out, [-ow, eave, -od], [-ow, eave, od], [0, ridge, od], [0, ridge, -od], roofMat, [0, 0], [1, 0], [1, 1], [0, 1]);
  pushQuad(out, [ow, eave, od], [ow, eave, -od], [0, ridge, -od], [0, ridge, od], roofMat, [0, 0], [1, 0], [1, 1], [0, 1]);
  pushTri(out, [-hw, rb, hd], [hw, rb, hd], [0, ridge, hd], bmat);
  pushTri(out, [hw, rb, -hd], [-hw, rb, -hd], [0, ridge, -hd], bmat);
  pushBox(out, w * 0.28, rb + rise * 0.55, -d * 0.2, 0.5, rise * 0.9 + 0.4, 0.5, 5);
}

// Prop geometry library. Materials: 0 bark, 1 conifer bough, 2 leaf card, 3 rock, 4 plaster,
// 5 stone, 6 timber, 7 roof tiles, 8 thatch, 9 lit window, 10 door, 11 iron, 12 lantern, 13 planks,
// 15 conifer silhouette, 16 broadleaf silhouette.
function buildPropGeos() {
  const geos = {};
  let g = [];
  let prand = 20011;
  const rnd = () => { prand = (prand * 16807) % 2147483647; return prand / 2147483647; };
  // --- Conifer: tapering trunk with whorls of drooping, folded boughs up to a single leader ---
  cylinderGeo(g, -0.4, 0.7, 0.34, 0.22, 7, 0);
  cylinderGeo(g, 0.7, 9.2, 0.22, 0.03, 6, 0);
  const whorls = 16;
  for (let t = 0; t < whorls; t++) {
    const f = t / (whorls - 1);
    const y = 1.15 + 7.9 * Math.pow(f, 0.94);
    const n = f < 0.35 ? 6 : 5;
    for (let k = 0; k < n; k++) {
      const a = (k / n) * Math.PI * 2 + t * 1.13 + (rnd() - 0.5) * 0.42;
      const L = (2.55 - 1.92 * Math.pow(f, 0.92)) * (0.80 + rnd() * 0.32);
      const rise = 0.02 + 0.30 * f + (rnd() - 0.5) * 0.14, droop = 0.50;
      const y0 = y + (rnd() - 0.5) * 0.30, half = L * (0.36 + 0.20 * f);
      const ca = Math.cos(a), sa = Math.sin(a);
      const band = rnd() < 0.5 ? 0.18 : 0.54;
      const st = [0, 0.52, 1].map((u) => {
        const r = 0.04 + L * u, h = y0 + L * (rise * u - droop * u * u);
        const fold = half * 0.46;
        return { u, c: [ca * r, h, sa * r], l: [ca * r - sa * half, h - fold, sa * r + ca * half], r: [ca * r + sa * half, h - fold, sa * r - ca * half] };
      });
      for (let q = 0; q < 2; q++) {
        const A = st[q], B = st[q + 1];
        pushQuad(g, A.c, B.c, B.l, A.l, 1, [A.u, band], [B.u, band], [B.u, band - 0.172], [A.u, band - 0.172]);
        pushQuad(g, A.c, A.r, B.r, B.c, 1, [A.u, band], [A.u, band + 0.172], [B.u, band + 0.172], [B.u, band]);
      }
    }
  }
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI, tx = Math.cos(a) * 0.34, tz = Math.sin(a) * 0.34;
    pushQuad(g, [-tx, 8.55, -tz], [tx, 8.55, tz], [tx, 10.45, tz], [-tx, 10.45, -tz], 1, [0, 0.755], [0, 0.985], [1, 0.985], [1, 0.755]);
  }
  geos[0] = makeGeo(g);

  // Leaf cards scattered over a crown at mixed angles: full from every side, including above.
  const leafCrown = (clusters, cards, mat) => {
    for (const [cx, cy, cz, rr] of clusters) {
      for (let k = 0; k < cards; k++) {
        const az = (k / cards) * Math.PI + rnd() * 0.9, tilt = (rnd() - 0.5) * 1.5, roll = rnd() * Math.PI;
        const ux = [Math.cos(az), 0, Math.sin(az)];
        const uy = [-Math.sin(az) * Math.sin(tilt), Math.cos(tilt), Math.cos(az) * Math.sin(tilt)];
        const c = Math.cos(roll) * rr, sn = Math.sin(roll) * rr;
        const e = [0, 1, 2].map((i) => ux[i] * c + uy[i] * sn), f = [0, 1, 2].map((i) => uy[i] * c - ux[i] * sn);
        const o = [cx + (rnd() - 0.5) * 0.4, cy + (rnd() - 0.5) * 0.4, cz + (rnd() - 0.5) * 0.4];
        const at = (a, b) => [o[0] + e[0] * a + f[0] * b, o[1] + e[1] * a + f[1] * b, o[2] + e[2] * a + f[2] * b];
        pushQuad(g, at(-1, -1), at(1, -1), at(1, 1), at(-1, 1), mat, [0, 1], [1, 1], [1, 0], [0, 0]);
      }
    }
  };
  // --- Broadleaf: root flare, forked limbs and an uneven crown carried on them ---
  g = [];
  cylinderGeo(g, -0.4, 0.9, 0.42, 0.28, 8, 0);
  cylinderGeo(g, 0.9, 3.5, 0.28, 0.14, 7, 0);
  for (const [rx, rz] of [[0.62, 0.15], [-0.52, 0.38], [-0.14, -0.62], [0.36, -0.46]]) {
    branchGeo(g, [rx * 0.18, 0.95, rz * 0.18], [rx * 0.62, 0.20, rz * 0.62], 0.16, 0.13, 6, 0);
    branchGeo(g, [rx * 0.58, 0.25, rz * 0.58], [rx * 1.25, -0.22, rz * 1.25], 0.13, 0.05, 6, 0);
  }
  const bClusters = [[0.15, 6.35, -0.10, 1.28], [1.55, 4.55, 0.55, 1.34], [-1.62, 4.85, -0.50, 1.30], [0.35, 4.35, -1.65, 1.28],
    [-0.40, 4.60, 1.62, 1.30], [1.20, 5.75, -0.55, 1.22], [-0.95, 5.95, 0.45, 1.24], [0.10, 5.05, 0.05, 1.45], [1.95, 3.75, -0.55, 1.02],
    [-1.75, 3.85, 0.75, 1.04], [0.95, 3.70, 1.35, 1.02]];
  for (const [cx, cy, cz] of bClusters) {
    const fork = 2.3 + (cy - 3.7) * 0.36;
    branchGeo(g, [cx * 0.04, fork, cz * 0.04], [cx * 0.86, cy - 0.15, cz * 0.86], 0.10, 0.03, 4, 0);
  }
  leafCrown(bClusters, 4, 2);
  geos[1] = makeGeo(g);
  // Rocks.
  g = []; rockGeo(g, 1.02, 3, 2, 9, 11); geos[2] = makeGeo(g);
  g = []; rockGeo(g, 1.06, 3, 3, 14, 47); geos[3] = makeGeo(g);
  // Hillside grass clump: two crossed alpha cards.
  g = [];
  for (let k = 0; k < 2; k++) {
    const a = (k / 2) * Math.PI + 0.17; const tx = Math.cos(a), tz = Math.sin(a);
    pushQuad(g, [-tx * 0.26, 0.0, -tz * 0.26], [tx * 0.26, 0.0, tz * 0.26], [tx * 0.48, 1.02, tz * 0.48], [-tx * 0.48, 1.02, -tz * 0.48], 17, [0, 1], [1, 1], [1, 0], [0, 0]);
  }
  geos[4] = makeGeo(g);
  // --- Village: timber-frame cottage and thatched longhouse ---
  g = []; pushDwelling(g, 4.6, 4.0, 0.55, 2.05, 1.95, 0.45, 7); geos[7] = makeGeo(g);
  g = []; pushDwelling(g, 7.2, 5.0, 0.85, 2.25, 2.55, 0.62, 8, { hall: true }); geos[8] = makeGeo(g);
  // Watchtower.
  g = [];
  pushBox(g, 0, 0.3, 0, 3.1, 0.6, 3.1, 5);
  pushBox(g, 0, 2.4, 0, 2.5, 3.6, 2.5, 5);
  pushBox(g, 0, 4.4, 0, 3.5, 0.2, 3.5, 6);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) pushBox(g, sx * 1.55, 5.4, sz * 1.55, 0.17, 2.2, 0.17, 6);
  pushBox(g, 0, 6.4, 1.55, 3.2, 0.12, 0.12, 6);
  pushBox(g, 0, 6.4, -1.55, 3.2, 0.12, 0.12, 6);
  pushBox(g, 1.55, 6.4, 0, 0.12, 0.12, 3.2, 6);
  pushBox(g, -1.55, 6.4, 0, 0.12, 0.12, 3.2, 6);
  const apex = [0, 8.5, 0], rp = 2.15, ey = 6.5;
  pushTri(g, [-rp, ey, rp], [rp, ey, rp], apex, 7);
  pushTri(g, [rp, ey, -rp], [-rp, ey, -rp], apex, 7);
  pushTri(g, [rp, ey, rp], [rp, ey, -rp], apex, 7);
  pushTri(g, [-rp, ey, -rp], [-rp, ey, rp], apex, 7);
  pushBox(g, 0, 1.3, 1.26, 0.9, 1.8, 0.08, 10);
  pushWindow(g, 'z+', 0, 3.2, 1.27, 0.55, 0.7);
  geos[9] = makeGeo(g);
  // Well: twelve-sided stone drum with a capped rim, dark still water, braced timber frame and a winch.
  g = [];
  cylinderGeo(g, 0, 0.78, 1.10, 1.02, 12, 5);
  cylinderGeo(g, 0.78, 0.94, 1.15, 1.15, 12, 5);
  cylinderGeo(g, 0.94, 1.02, 1.17, 1.12, 12, 5);
  discGeo(g, 0.58, 0.96, 12, 14);
  cylinderGeo(g, 0.58, 0.86, 0.96, 0.96, 12, 5);
  // Stone lip blocks and corner posts.
  for (let k = 0; k < 4; k++) {
    const a = k * Math.PI * 0.5 + Math.PI * 0.25;
    pushBox(g, Math.cos(a) * 1.08, 1.0, Math.sin(a) * 1.08, 0.30, 0.11, 0.30, 5);
  }
  for (const sx of [-1, 1]) {
    pushBox(g, sx * 1.02, 1.78, 0, 0.16, 1.62, 0.16, 6);
    branchGeo(g, [sx * 1.02, 1.02, 0], [sx * 1.02, 1.86, 0.56], 0.065, 0.055, 5, 6);
    branchGeo(g, [sx * 1.02, 1.02, 0], [sx * 1.02, 1.86, -0.56], 0.065, 0.055, 5, 6);
  }
  pushBox(g, 0, 2.52, 0, 2.34, 0.16, 0.16, 6);
  pushBox(g, 0, 2.18, 0, 1.94, 0.11, 0.11, 6);
  // Winch drum, iron crank and rope down to a banded bucket.
  branchGeo(g, [-0.92, 2.02, 0], [0.92, 2.02, 0], 0.11, 0.11, 8, 6);
  pushBox(g, 1.06, 2.02, 0, 0.06, 0.34, 0.06, 11);
  pushBox(g, 1.16, 2.13, 0, 0.24, 0.06, 0.06, 11);
  pushBox(g, 0.02, 1.56, 0.02, 0.035, 0.92, 0.035, 11);
  cylinderGeo(g, 1.0, 1.28, 0.21, 0.24, 8, 13);
  cylinderGeo(g, 1.10, 1.16, 0.235, 0.24, 8, 11);
  cylinderGeo(g, 1.2, 1.25, 0.235, 0.235, 8, 11);
  discGeo(g, 1.0, 0.21, 8, 13);
  // Modest shingled cap with a finial.
  pushGable(g, 2.64, 2.34, 1.14, 0.66, 7, 6, 6, 0.24);
  pushBox(g, 0, 3.38, 0, 0.12, 0.34, 0.12, 6);
  coneGeo(g, 3.52, 0.12, 0.26, 6, 7);
  geos[10] = makeGeo(g);
  // Fence segment along local X: round posts, twin mortised rails and a diagonal brace.
  g = [];
  branchGeo(g, [-1.05, -0.08, 0], [-1.05, 1.12, 0], 0.075, 0.062, 6, 6);
  branchGeo(g, [1.05, -0.08, 0], [1.05, 1.12, 0], 0.075, 0.062, 6, 6);
  pushBox(g, 0, 0.46, 0, 2.14, 0.11, 0.075, 6);
  pushBox(g, 0, 0.86, 0, 2.14, 0.11, 0.075, 6);
  branchGeo(g, [-0.86, 0.18, 0.02], [0.86, 0.76, 0.02], 0.032, 0.032, 5, 6);
  geos[11] = makeGeo(g);
  // Street lantern: stone base, tapering iron post, scrolled bracket and a paned glass lantern.
  g = [];
  cylinderGeo(g, 0, 0.24, 0.24, 0.19, 8, 5);
  cylinderGeo(g, 0.24, 0.34, 0.17, 0.15, 8, 5);
  cylinderGeo(g, 0.34, 2.92, 0.075, 0.052, 8, 11);
  cylinderGeo(g, 0.5, 0.58, 0.10, 0.10, 8, 11);
  cylinderGeo(g, 2.24, 2.32, 0.095, 0.095, 8, 11);
  branchGeo(g, [0, 2.86, 0], [0, 3.06, 0.20], 0.048, 0.045, 6, 11);
  branchGeo(g, [0, 3.06, 0.20], [0, 3.08, 0.42], 0.045, 0.040, 6, 11);
  branchGeo(g, [0, 3.08, 0.42], [0, 2.94, 0.58], 0.040, 0.034, 6, 11);
  branchGeo(g, [0, 2.92, 0.16], [0, 2.76, 0.36], 0.028, 0.026, 5, 11);
  pushBox(g, 0, 2.82, 0.56, 0.045, 0.18, 0.045, 11);
  // Lantern body: iron cap and base, glowing panes, corner bars, roof rain cap.
  pushBox(g, 0, 2.74, 0.56, 0.34, 0.055, 0.34, 11);
  pushBox(g, 0, 2.34, 0.56, 0.29, 0.065, 0.29, 11);
  pushBox(g, 0, 2.54, 0.56, 0.23, 0.38, 0.23, 12);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) pushBox(g, sx * 0.135, 2.54, 0.56 + sz * 0.135, 0.035, 0.42, 0.035, 11);
  pushBox(g, 0, 2.56, 0.56, 0.38, 0.035, 0.38, 11);
  coneGeo(g, 2.77, 0.20, 0.17, 4, 11);
  geos[12] = makeGeo(g);
  // Crates and barrel: banded oak crates and a bulging iron-hooped barrel.
  g = [];
  pushBox(g, 0.28, 0.40, 0, 0.82, 0.80, 0.82, 13);
  pushBox(g, 0.28, 0.815, 0, 0.86, 0.06, 0.86, 6);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) pushBox(g, 0.28 + sx * 0.385, 0.40, sz * 0.385, 0.055, 0.82, 0.055, 11);
  pushBox(g, 0.26, 1.12, 0.03, 0.60, 0.56, 0.60, 13);
  pushBox(g, 0.26, 1.415, 0.03, 0.64, 0.05, 0.64, 6);
  pushBox(g, 0.26, 1.12, 0.03, 0.10, 0.58, 0.63, 11);
  pushBox(g, -0.66, 0.34, 0.2, 0.70, 0.68, 0.70, 13);
  pushBox(g, -0.66, 0.70, 0.2, 0.74, 0.06, 0.74, 6);
  // Barrel: two tapered stave tiers, iron hoops and a plank lid.
  cylinderGeo(g, 0, 0.44, 0.30, 0.37, 12, 13);
  cylinderGeo(g, 0.44, 0.88, 0.37, 0.30, 12, 13);
  cylinderGeo(g, 0.10, 0.18, 0.335, 0.345, 12, 11);
  cylinderGeo(g, 0.40, 0.48, 0.375, 0.375, 12, 11);
  cylinderGeo(g, 0.70, 0.78, 0.345, 0.335, 12, 11);
  discGeo(g, 0.88, 0.295, 12, 13);
  geos[13] = makeGeo(g);
  // Coastal lighthouse.
  g = [];
  pushBox(g, 0, 0.25, 0, 3.8, 0.5, 3.8, 5);
  cylinderGeo(g, 0.5, 4.2, 1.72, 1.5, 8, 5);
  cylinderGeo(g, 4.2, 5.4, 1.54, 1.42, 8, 4);
  cylinderGeo(g, 5.4, 8.6, 1.46, 1.05, 8, 5);
  cylinderGeo(g, 8.6, 8.95, 1.75, 1.7, 8, 6);
  cylinderGeo(g, 8.95, 10.15, 0.85, 0.85, 8, 9);
  for (let k = 0; k < 6; k++) {
    const a = (k / 6) * Math.PI * 2;
    pushBox(g, Math.cos(a) * 0.92, 9.55, Math.sin(a) * 0.92, 0.10, 1.2, 0.10, 11);
  }
  coneGeo(g, 10.15, 1.25, 1.15, 8, 7);
  pushBox(g, 0, 1.45, 1.68, 0.9, 1.8, 0.12, 10);
  pushBox(g, 0, 4.0, 1.52, 0.5, 0.65, 0.12, 9);
  pushBox(g, 0, 6.6, 1.22, 0.45, 0.6, 0.12, 9);
  geos[14] = makeGeo(g);
  // Bush (near / far).
  g = [];
  cylinderGeo(g, 0, 0.6, 0.09, 0.05, 5, 0);
  const bCards = [[0, 1.15, 0, 1.0, 0.9], [0.5, 0.9, 0.3, 0.75, 0.7], [-0.45, 0.95, -0.25, 0.75, 0.7]];
  for (let c = 0; c < bCards.length; c++) {
    const [cx, cy, cz, rr, hh] = bCards[c];
    for (let k = 0; k < 3; k++) {
      const a = k * Math.PI / 3 + c * 0.8; const dx = Math.cos(a) * rr, dz = Math.sin(a) * rr;
      pushQuad(g, [cx - dx, cy - hh, cz - dz], [cx + dx, cy - hh, cz + dz], [cx + dx, cy + hh, cz + dz], [cx - dx, cy + hh, cz - dz], 2, [0, 1], [1, 1], [1, 0], [0, 0]);
    }
  }
  geos[15] = makeGeo(g);
  // Far LOD buildings.
  g = []; pushDwellingFar(g, 4.6, 4.0, 0.55, 2.05, 1.95, 7, 4); geos[17] = makeGeo(g);
  g = []; pushDwellingFar(g, 7.2, 5.0, 0.85, 2.25, 2.55, 8, 4); geos[18] = makeGeo(g);
  g = [];
  pushBox(g, 0, 2.2, 0, 2.5, 4.4, 2.5, 5);
  pushTri(g, [-1.8, 4.4, 1.8], [1.8, 4.4, 1.8], [0, 6.8, 0], 7);
  pushTri(g, [1.8, 4.4, -1.8], [-1.8, 4.4, -1.8], [0, 6.8, 0], 7);
  pushTri(g, [1.8, 4.4, 1.8], [1.8, 4.4, -1.8], [0, 6.8, 0], 7);
  pushTri(g, [-1.8, 4.4, -1.8], [-1.8, 4.4, 1.8], [0, 6.8, 0], 7);
  geos[19] = makeGeo(g);
  g = [];
  cylinderGeo(g, 0.3, 8.6, 1.65, 1.05, 6, 5);
  cylinderGeo(g, 8.6, 10.1, 0.9, 0.9, 6, 9);
  coneGeo(g, 10.1, 1.2, 1.1, 6, 7);
  geos[21] = makeGeo(g);

  // --- Dead snag (kind 20): weathered bare trunk with broken limbs ---
  g = [];
  cylinderGeo(g, 0, 1.3, 0.44, 0.35, 7, 0);
  branchGeo(g, [0, 1.1, 0], [0.14, 4.7, 0.08], 0.35, 0.14, 7, 0);
  branchGeo(g, [0.09, 3.0, 0.04], [-0.95, 5.15, 0.36], 0.13, 0.03, 5, 0);
  branchGeo(g, [0.11, 3.7, 0.06], [1.06, 5.7, -0.42], 0.12, 0.025, 5, 0);
  branchGeo(g, [0.05, 2.2, 0.02], [0.90, 3.55, 0.72], 0.11, 0.03, 5, 0);
  branchGeo(g, [0.0, 2.6, 0.0], [-1.16, 3.85, -0.66], 0.10, 0.028, 5, 0);
  branchGeo(g, [0.13, 4.5, 0.08], [0.34, 6.25, 0.20], 0.12, 0.022, 5, 0);
  branchGeo(g, [-0.10, 4.0, 0.02], [-0.42, 5.5, -0.25], 0.085, 0.02, 5, 0);
  geos[20] = makeGeo(g);

  // --- Swamp willow / cypress (kind 22): buttressed trunk + broad drooping olive canopy ---
  g = [];
  cylinderGeo(g, 0, 0.85, 0.56, 0.36, 8, 0);
  cylinderGeo(g, 0.85, 4.8, 0.36, 0.14, 7, 0);
  for (const [rx, rz] of [[0.78, 0.18], [-0.62, 0.44], [-0.18, -0.74], [0.38, -0.60]]) {
    branchGeo(g, [rx * 0.20, 1.05, rz * 0.20], [rx * 0.66, 0.26, rz * 0.66], 0.19, 0.15, 6, 0);
    branchGeo(g, [rx * 0.62, 0.32, rz * 0.62], [rx * 1.30, -0.22, rz * 1.30], 0.15, 0.06, 6, 0);
  }
  branchGeo(g, [0.05, 2.9, 0], [1.55, 4.5, 0.45], 0.14, 0.05, 5, 0);
  branchGeo(g, [0.02, 3.1, 0], [-1.45, 4.55, -0.40], 0.14, 0.05, 5, 0);
  branchGeo(g, [0.06, 3.6, 0], [0.30, 6.0, -0.35], 0.12, 0.045, 5, 0);
  leafCrown([[0.05, 6.15, -0.05, 1.35], [1.25, 5.55, 0.40, 1.30], [-1.20, 5.60, -0.45, 1.30], [0.20, 5.45, -1.30, 1.25], [-0.30, 5.50, 1.28, 1.25]], 3, 2);
  // Hanging strands: two rings of curved curtains falling from the crown.
  for (const [count, r0, r1, top, fall, off] of [[9, 1.55, 2.35, 5.95, 3.55, 0.0], [7, 0.75, 1.45, 6.10, 3.30, 0.4]]) {
    for (let k = 0; k < count; k++) {
      const a = (k / count) * Math.PI * 2 + off + (rnd() - 0.5) * 0.3, w = 0.95 + rnd() * 0.30;
      const len = fall * (0.78 + rnd() * 0.36), ca = Math.cos(a), sa = Math.sin(a);
      const row = [[r0, top, 0], [r1, top - len * 0.34, 0.34], [r1 + 0.10, top - len, 1]].map(([r, y, v]) => (
        { v, l: [ca * r - sa * w, y, sa * r + ca * w], r: [ca * r + sa * w, y, sa * r - ca * w] }));
      for (let q = 0; q < 2; q++) {
        const A = row[q], B = row[q + 1];
        pushQuad(g, A.l, A.r, B.r, B.l, 23, [0, A.v], [1, A.v], [1, B.v], [0, B.v]);
      }
    }
  }
  geos[22] = makeGeo(g);

  // --- Reeds / cattails (kind 24): three crossed cards sampling the left half of the wetland atlas ---
  g = [];
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI; const tx = Math.cos(a), tz = Math.sin(a);
    pushQuad(g, [-tx * 0.68, 0.0, -tz * 0.68], [tx * 0.68, 0.0, tz * 0.68], [tx * 0.68, 1.52, tz * 0.68], [-tx * 0.68, 1.52, -tz * 0.68], 19, [0.01, 1], [0.49, 1], [0.49, 0], [0.01, 0]);
  }
  geos[24] = makeGeo(g);

  // --- Lily pads (kind 25): flat floating quads sampling the right half of the wetland atlas ---
  g = [];
  pushQuad(g, [-0.78, 0.02, -0.78], [0.78, 0.02, -0.78], [0.78, 0.02, 0.78], [-0.78, 0.02, 0.78], 20, [0.52, 0.98], [0.98, 0.98], [0.98, 0.02], [0.52, 0.02]);
  geos[25] = makeGeo(g);

  // --- Forest ferns / undergrowth (kind 26): three crossed low leaf cards ---
  g = [];
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI + 0.2; const tx = Math.cos(a), tz = Math.sin(a);
    pushQuad(g, [-tx * 0.92, 0.03, -tz * 0.92], [tx * 0.92, 0.03, tz * 0.92], [tx * 0.92, 1.10, tz * 0.92], [-tx * 0.92, 1.10, -tz * 0.92], 21, [0.03, 0.98], [0.97, 0.98], [0.97, 0.02], [0.03, 0.02]);
  }
  geos[26] = makeGeo(g);

  // --- Fallen mossy log (kind 27): cylinder lying along local X with end caps ---
  g = [];
  {
    const logY = 0.35, logR = 0.36, logL = 1.65, lsegs = 10;
    for (let i = 0; i < lsegs; i++) {
      const a0 = (i / lsegs) * Math.PI * 2, a1 = ((i + 1) / lsegs) * Math.PI * 2;
      const c0 = Math.cos(a0) * logR, s0 = Math.sin(a0) * logR, c1 = Math.cos(a1) * logR, s1 = Math.sin(a1) * logR;
      pushQuad(g, [-logL, logY + c0, s0], [logL, logY + c0, s0], [logL, logY + c1, s1], [-logL, logY + c1, s1], 0,
        [0, 0.1], [1.5, 0.1], [1.5, 0.55], [0, 0.55]);
    }
    for (const sx of [-logL, logL]) {
      for (let i = 0; i < lsegs; i++) {
        const a0 = (i / lsegs) * Math.PI * 2, a1 = ((i + 1) / lsegs) * Math.PI * 2;
        pushTri(g, [sx, logY, 0], [sx, logY + Math.cos(a0) * logR, Math.sin(a0) * logR], [sx, logY + Math.cos(a1) * logR, Math.sin(a1) * logR], 0, [0.5, 0.5], [0.2, 0.2], [0.8, 0.2]);
      }
    }
  }
  geos[27] = makeGeo(g);

  // --- World-fixed lush grass tussock (kind 28): three tapered cards, one per atlas variant ---
  g = [];
  for (let k = 0; k < 2; k++) {
    const a = (k / 2) * Math.PI + 0.2; const tx = Math.cos(a), tz = Math.sin(a);
    pushQuad(g, [-tx * 0.24, 0.0, -tz * 0.24], [tx * 0.24, 0.0, tz * 0.24], [tx * 0.47, 0.64, tz * 0.47], [-tx * 0.47, 0.64, -tz * 0.47], 30, [0.015, 1], [0.985, 1], [0.985, 0], [0.015, 0]);
  }
  geos[28] = makeGeo(g);

  // --- Gameplay herb node (kind 29): three crossed leafy cards, procedural blossom silhouette in FS ---
  g = [];
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI + 0.15; const tx = Math.cos(a), tz = Math.sin(a);
    pushQuad(g, [-tx * 0.38, 0.0, -tz * 0.38], [tx * 0.38, 0.0, tz * 0.38], [tx * 0.38, 0.60, tz * 0.38], [-tx * 0.38, 0.60, -tz * 0.38], 31, [0, 1], [1, 1], [1, 0], [0, 0]);
  }
  geos[29] = makeGeo(g);

  // --- Bramble slime (kind 30): blob body + two ember eyes; uv.x = 1 marks eye vertices ---
  g = [];
  const bodyStart = g.length;
  icosphereSmoothGeo(g, 0.62, 32, 2, 0.07, 3.2);
  for (let i = bodyStart; i < g.length; i += 9) { g[i + 7] = 0; g[i + 8] = 0; }
  const eye = (cx, cy, cz, r) => {
    const start = g.length;
    icosphereSmoothGeo(g, r, 32, 1, 0.0, 1.0);
    for (let i = start; i < g.length; i += 9) {
      g[i] += cx; g[i + 1] += cy; g[i + 2] += cz;
      g[i + 7] = 1; g[i + 8] = 1;
    }
  };
  eye(-0.17, 0.33, 0.60, 0.115);
  eye(0.17, 0.33, 0.60, 0.115);
  geos[30] = makeGeo(g);

  // --- Villager (kind 31, material 33): original stylised-realistic humanoid with a procedural rig.
  // uv.x = (part + 10 * limb); uv.y = costume mask (0 base, 1 Elder, 2 Herbalist, 3 Smith, 4 Wayfarer,
  // 5 Child, 6 Villager) so one merged mesh carries every role's outfit and the vertex shader hides the rest.
  // parts: 0 skin, 1 tunic, 2 accent/robe/apron, 3 hair, 4 boots/leather, 5 trousers, 6 sclera, 7 iris,
  // 8 beard, 9 metal/straw/trim. limbs: 0 torso, 1/2 thighs, 3/4 upper arms, 5 head, 6/7 forearms,
  // 8/9 shins+boots, 10 cloak, 11 tunic/robe hem.
  g = [];
  const NP = { skin: 0, tunic: 1, accent: 2, hair: 3, boot: 4, leg: 5, sclera: 6, iris: 7, beard: 8, metal: 9 };
  const ntag = (part, limb) => part + 10 * limb;
  const nuv = (code, mask) => [code, mask || 0];
  const nQuad = (out, a, b, c, d, code, mask = 0) => pushQuad(out, a, b, c, d, 33, nuv(code, mask), nuv(code, mask), nuv(code, mask), nuv(code, mask));
  const nTri = (out, a, b, c, code, mask = 0) => pushTri(out, a, b, c, 33, nuv(code, mask), nuv(code, mask), nuv(code, mask));
  const nBox = (out, cx, cy, cz, sx, sy, sz, code, mask = 0) => {
    const x0 = cx - sx * 0.5, x1 = cx + sx * 0.5, y0 = cy - sy * 0.5, y1 = cy + sy * 0.5, z0 = cz - sz * 0.5, z1 = cz + sz * 0.5;
    nQuad(out, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], code, mask);
    nQuad(out, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], code, mask);
    nQuad(out, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], code, mask);
    nQuad(out, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], code, mask);
    nQuad(out, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], code, mask);
  };
  const nCyl = (out, p0, p1, r0, r1, segs, code, mask = 0) => {
    const axis = V3.norm(V3.sub(p1, p0));
    const ref = Math.abs(axis[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const u = V3.norm(V3.cross(ref, axis));
    const v = V3.cross(axis, u);
    const off = (ang, r) => {
      const c = Math.cos(ang) * r, sn = Math.sin(ang) * r;
      return [u[0] * c + v[0] * sn, u[1] * c + v[1] * sn, u[2] * c + v[2] * sn];
    };
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
      nQuad(out, V3.add(p0, off(a0, r0)), V3.add(p0, off(a1, r0)), V3.add(p1, off(a1, r1)), V3.add(p1, off(a0, r1)), code, mask);
    }
  };
  const nSphere = (out, cx, cy, cz, rx, ry, rz, segs, rings, code, mask = 0) => {
    const pt = (lat, lon) => [cx + Math.cos(lat) * Math.cos(lon) * rx, cy + Math.sin(lat) * ry, cz + Math.cos(lat) * Math.sin(lon) * rz];
    for (let j = 0; j < rings; j++) {
      const lat0 = -Math.PI * 0.5 + Math.PI * j / rings, lat1 = -Math.PI * 0.5 + Math.PI * (j + 1) / rings;
      for (let i = 0; i < segs; i++) {
        const lon0 = Math.PI * 2 * i / segs, lon1 = Math.PI * 2 * (i + 1) / segs;
        const a = pt(lat0, lon0), b = pt(lat1, lon0), c = pt(lat1, lon1), d = pt(lat0, lon1);
        if (j === 0) nTri(out, a, b, c, code, mask);
        else if (j === rings - 1) nTri(out, a, b, d, code, mask);
        else nQuad(out, a, b, c, d, code, mask);
      }
    }
  };
  const nRings = (out, rings, segs, code, mask = 0) => {
    for (let r = 0; r < rings.length - 1; r++) {
      const [y0, rx0, rz0] = rings[r], [y1, rx1, rz1] = rings[r + 1];
      for (let i = 0; i < segs; i++) {
        const a0 = Math.PI * 2 * i / segs, a1 = Math.PI * 2 * (i + 1) / segs;
        nQuad(out,
          [Math.cos(a0) * rx0, y0, Math.sin(a0) * rz0],
          [Math.cos(a0) * rx1, y1, Math.sin(a0) * rz1],
          [Math.cos(a1) * rx1, y1, Math.sin(a1) * rz1],
          [Math.cos(a1) * rx0, y0, Math.sin(a1) * rz0], code, mask);
      }
    }
  };
  const nArc = (out, rows, segs, a0, a1, code, mask = 0) => {
    for (let r = 0; r < rows.length - 1; r++) {
      const [y0, rx0, rz0] = rows[r], [y1, rx1, rz1] = rows[r + 1];
      for (let i = 0; i < segs; i++) {
        const aa0 = a0 + (a1 - a0) * i / segs, aa1 = a0 + (a1 - a0) * (i + 1) / segs;
        nQuad(out,
          [Math.cos(aa0) * rx0, y0, Math.sin(aa0) * rz0],
          [Math.cos(aa0) * rx1, y1, Math.sin(aa0) * rz1],
          [Math.cos(aa1) * rx1, y1, Math.sin(aa1) * rz1],
          [Math.cos(aa1) * rx0, y0, Math.sin(aa1) * rz0], code, mask);
      }
    }
  };
  const lerp3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  const limbDefs = [
    { s: -1, thigh: 1, shin: 8, upper: 3, fore: 6 },
    { s: 1, thigh: 2, shin: 9, upper: 4, fore: 7 },
  ];
  // ── Shared body: articulated legs, boots, torso, tunic hem, belt, mantle, cloak, arms, neck and face.
  for (const L of limbDefs) {
    const sx = L.s;
    nCyl(g, [sx * 0.105, 0.86, 0.0], [sx * 0.108, 0.48, 0.012], 0.102, 0.086, 8, ntag(NP.leg, L.thigh));
    nCyl(g, [sx * 0.108, 0.48, 0.012], [sx * 0.10, 0.19, 0.0], 0.082, 0.070, 8, ntag(NP.leg, L.shin));
    nSphere(g, sx * 0.108, 0.48, 0.012, 0.086, 0.086, 0.086, 8, 4, ntag(NP.leg, L.shin));
    nCyl(g, [sx * 0.10, 0.20, 0.0], [sx * 0.10, 0.052, 0.015], 0.084, 0.090, 8, ntag(NP.boot, L.shin));
    nCyl(g, [sx * 0.10, 0.205, 0.0], [sx * 0.10, 0.255, 0.0], 0.093, 0.087, 8, ntag(NP.boot, L.shin));
    nBox(g, sx * 0.10, 0.062, 0.058, 0.158, 0.112, 0.275, ntag(NP.boot, L.shin));
    nSphere(g, sx * 0.10, 0.082, 0.185, 0.078, 0.062, 0.060, 6, 4, ntag(NP.boot, L.shin));
  }
  // Tunic hem (limb 11, secondary sway) and torso (limb 0).
  nRings(g, [[0.74, 0.338, 0.236], [0.86, 0.314, 0.214], [0.99, 0.304, 0.204]], 10, ntag(NP.tunic, 11));
  nRings(g, [[0.985, 0.30, 0.20], [1.10, 0.316, 0.212], [1.24, 0.352, 0.226], [1.36, 0.385, 0.216], [1.415, 0.305, 0.184]], 10, ntag(NP.tunic, 0));
  nRings(g, [[0.90, 0.318, 0.218], [0.955, 0.318, 0.218]], 10, ntag(NP.accent, 0));
  nBox(g, 0.0, 0.928, 0.226, 0.078, 0.062, 0.024, ntag(NP.metal, 0));
  nRings(g, [[1.29, 0.415, 0.25], [1.36, 0.425, 0.26], [1.455, 0.212, 0.172]], 10, ntag(NP.accent, 0));
  nSphere(g, 0.0, 1.375, 0.224, 0.052, 0.052, 0.03, 8, 4, ntag(NP.metal, 0));
  // Curved back cloak (limb 10): 3-column grid, three rows, hangs and sways below the shoulders.
  {
    const rows = [[1.37, 0.265, -0.242], [1.12, 0.255, -0.265], [0.86, 0.238, -0.287], [0.66, 0.212, -0.292]];
    const col = (r, j) => {
      const [y, w, z] = rows[r];
      if (j === 0) return [-w, y, z];
      if (j === 1) return [0, y, z - 0.05];
      return [w, y, z];
    };
    for (let r = 0; r < rows.length - 1; r++) for (let j = 0; j < 2; j++) {
      nQuad(g, col(r, j), col(r + 1, j), col(r + 1, j + 1), col(r, j + 1), ntag(NP.accent, 10));
    }
  }
  // Arms: sleeve, shoulder cap, elbow cap, forearm and hand.
  for (const L of limbDefs) {
    const sx = L.s;
    const sh = [sx * 0.35, 1.375, 0.0], el = [sx * 0.405, 1.09, 0.02], wr = [sx * 0.445, 0.86, 0.05];
    nCyl(g, sh, el, 0.086, 0.072, 8, ntag(NP.tunic, L.upper));
    nSphere(g, sh[0], sh[1], sh[2], 0.095, 0.095, 0.095, 8, 5, ntag(NP.tunic, L.upper));
    nCyl(g, el, wr, 0.056, 0.047, 8, ntag(NP.skin, L.fore));
    nSphere(g, el[0], el[1], el[2], 0.058, 0.058, 0.058, 8, 4, ntag(NP.skin, L.fore));
    nSphere(g, wr[0] + sx * 0.004, wr[1] - 0.045, wr[2] + 0.006, 0.050, 0.072, 0.056, 8, 5, ntag(NP.skin, L.fore));
    nSphere(g, wr[0] - sx * 0.038, wr[1] - 0.03, wr[2] + 0.03, 0.022, 0.042, 0.026, 6, 4, ntag(NP.skin, L.fore));
  }
  // Neck and sculpted head.
  nCyl(g, [0.0, 1.40, 0.0], [0.0, 1.50, 0.0], 0.064, 0.057, 8, ntag(NP.skin, 5));
  nSphere(g, 0.0, 1.61, 0.005, 0.145, 0.172, 0.150, 14, 9, ntag(NP.skin, 5));
  nSphere(g, 0.0, 1.535, 0.035, 0.108, 0.082, 0.118, 10, 6, ntag(NP.skin, 5));
  nSphere(g, -0.145, 1.605, 0.005, 0.028, 0.052, 0.035, 6, 4, ntag(NP.skin, 5));
  nSphere(g, 0.145, 1.605, 0.005, 0.028, 0.052, 0.035, 6, 4, ntag(NP.skin, 5));
  nSphere(g, 0.0, 1.585, 0.147, 0.031, 0.078, 0.052, 9, 5, ntag(NP.skin, 5));
  nSphere(g, 0.0, 1.548, 0.182, 0.029, 0.027, 0.031, 8, 5, ntag(NP.skin, 5));
  nSphere(g, -0.024, 1.546, 0.168, 0.019, 0.016, 0.022, 7, 4, ntag(NP.skin, 5));
  nSphere(g, 0.024, 1.546, 0.168, 0.019, 0.016, 0.022, 7, 4, ntag(NP.skin, 5));
  for (const ex of [-0.056, 0.056]) {
    nSphere(g, ex, 1.625, 0.129, 0.028, 0.020, 0.019, 8, 5, ntag(NP.sclera, 5));
    nSphere(g, ex, 1.625, 0.146, 0.015, 0.016, 0.010, 8, 5, ntag(NP.iris, 5));
    nSphere(g, ex - 0.004, 1.632, 0.154, 0.0045, 0.0045, 0.004, 5, 3, ntag(NP.sclera, 5));
    nBox(g, ex, 1.657, 0.138, 0.062, 0.011, 0.015, ntag(NP.hair, 5));
  }
  nBox(g, 0.0, 1.506, 0.148, 0.042, 0.007, 0.010, ntag(NP.boot, 5));
  nSphere(g, 0.0, 1.686, -0.018, 0.158, 0.120, 0.162, 14, 8, ntag(NP.hair, 5));
  nSphere(g, 0.0, 1.585, -0.082, 0.150, 0.185, 0.112, 12, 8, ntag(NP.hair, 5));
  nBox(g, -0.139, 1.60, 0.04, 0.025, 0.10, 0.06, ntag(NP.hair, 5));
  nBox(g, 0.139, 1.60, 0.04, 0.025, 0.10, 0.06, ntag(NP.hair, 5));

  // ── Costume 1 · Elder: long robe, stole, wide hat, long beard, long sleeves and a crooked staff.
  {
    const M = 1;
    nRings(g, [[0.14, 0.405, 0.305], [0.45, 0.372, 0.272], [0.75, 0.352, 0.252], [1.00, 0.318, 0.212]], 10, ntag(NP.accent, 11), M);
    nRings(g, [[0.115, 0.412, 0.312], [0.185, 0.405, 0.305]], 10, ntag(NP.metal, 11), M);
    nBox(g, -0.075, 1.14, 0.238, 0.052, 0.52, 0.025, ntag(NP.metal, 0), M);
    nBox(g, 0.075, 1.14, 0.238, 0.052, 0.52, 0.025, ntag(NP.metal, 0), M);
    nSphere(g, 0.0, 1.36, 0.238, 0.055, 0.055, 0.035, 8, 4, ntag(NP.metal, 0), M);
    for (const L of limbDefs) {
      const el = [L.s * 0.405, 1.09, 0.02], wr = [L.s * 0.445, 0.90, 0.045];
      nCyl(g, el, wr, 0.068, 0.088, 8, ntag(NP.tunic, L.fore), M);
      nCyl(g, lerp3(el, wr, 0.84), lerp3(el, wr, 1.0), 0.092, 0.090, 8, ntag(NP.accent, L.fore), M);
    }
    nSphere(g, 0.0, 1.49, 0.158, 0.074, 0.105, 0.056, 10, 5, ntag(NP.beard, 5), M);
    nBox(g, 0.0, 1.512, 0.164, 0.125, 0.034, 0.036, ntag(NP.beard, 5), M);
    nSphere(g, 0.0, 1.36, 0.176, 0.050, 0.115, 0.042, 8, 5, ntag(NP.beard, 5), M);
    nSphere(g, 0.0, 1.752, -0.01, 0.33, 0.028, 0.30, 16, 4, ntag(NP.accent, 5), M);
    nSphere(g, 0.0, 1.805, -0.01, 0.155, 0.105, 0.155, 10, 5, ntag(NP.accent, 5), M);
    nSphere(g, 0.0, 1.742, -0.01, 0.168, 0.026, 0.168, 12, 4, ntag(NP.metal, 5), M);
    nCyl(g, [0.455, 0.03, 0.395], [0.455, 1.75, 0.395], 0.028, 0.032, 7, ntag(NP.boot, 0), M);
    nCyl(g, [0.455, 1.58, 0.395], [0.455, 1.63, 0.395], 0.039, 0.039, 7, ntag(NP.accent, 0), M);
    nSphere(g, 0.455, 1.79, 0.395, 0.056, 0.066, 0.056, 8, 5, ntag(NP.metal, 0), M);
  }
  // ── Costume 2 · Herbalist: cream apron, straw hat, herb satchel and pouches.
  {
    const M = 2;
    nBox(g, 0.0, 1.19, 0.241, 0.24, 0.32, 0.028, ntag(NP.accent, 0), M);
    nBox(g, 0.0, 0.89, 0.254, 0.38, 0.44, 0.030, ntag(NP.accent, 11), M);
    nBox(g, 0.0, 0.70, 0.262, 0.39, 0.050, 0.032, ntag(NP.metal, 11), M);
    nBox(g, 0.0, 1.03, 0.250, 0.405, 0.034, 0.030, ntag(NP.metal, 0), M);
    nBox(g, -0.12, 1.22, 0.236, 0.048, 0.38, 0.022, ntag(NP.boot, 0), M);
    nSphere(g, 0.0, 1.74, -0.01, 0.325, 0.028, 0.31, 16, 4, ntag(NP.accent, 5), M);
    nSphere(g, 0.0, 1.795, -0.01, 0.16, 0.11, 0.16, 10, 5, ntag(NP.accent, 5), M);
    nSphere(g, 0.0, 1.742, -0.01, 0.172, 0.026, 0.172, 12, 4, ntag(NP.metal, 5), M);
    nBox(g, -0.345, 0.87, 0.045, 0.15, 0.20, 0.24, ntag(NP.boot, 0), M);
    nBox(g, -0.345, 0.955, 0.05, 0.16, 0.075, 0.25, ntag(NP.accent, 0), M);
    nSphere(g, 0.30, 0.98, 0.155, 0.062, 0.078, 0.056, 7, 4, ntag(NP.metal, 0), M);
  }
  // ── Costume 3 · Smith: heavy leather apron, shoulder pad, bracers, belted hammer and moustache.
  {
    const M = 3;
    nBox(g, 0.0, 1.18, 0.242, 0.34, 0.38, 0.030, ntag(NP.accent, 0), M);
    nBox(g, 0.0, 0.86, 0.256, 0.43, 0.58, 0.034, ntag(NP.accent, 11), M);
    nBox(g, 0.0, 0.58, 0.263, 0.44, 0.055, 0.036, ntag(NP.boot, 11), M);
    nBox(g, -0.115, 1.41, 0.19, 0.06, 0.12, 0.05, ntag(NP.accent, 0), M);
    nBox(g, 0.115, 1.41, 0.19, 0.06, 0.12, 0.05, ntag(NP.accent, 0), M);
    for (const L of limbDefs) {
      const el = [L.s * 0.405, 1.09, 0.02], wr = [L.s * 0.445, 0.86, 0.05];
      nCyl(g, lerp3(el, wr, 0.22), lerp3(el, wr, 0.9), 0.065, 0.057, 8, ntag(NP.boot, L.fore), M);
    }
    nSphere(g, -0.36, 1.405, 0.0, 0.13, 0.065, 0.135, 8, 5, ntag(NP.boot, 3), M);
    nCyl(g, [-0.31, 0.72, -0.08], [-0.40, 1.03, -0.10], 0.022, 0.026, 7, ntag(NP.boot, 0), M);
    nBox(g, -0.41, 1.055, -0.10, 0.15, 0.075, 0.075, ntag(NP.metal, 0), M);
    nBox(g, 0.0, 1.505, 0.158, 0.090, 0.028, 0.032, ntag(NP.beard, 5), M);
  }
  // ── Costume 4 · Wayfarer: open hood, wrapped scarf with tail, travel pack and bedroll.
  {
    const M = 4;
    nArc(g, [[1.38, 0.228, 0.208], [1.52, 0.208, 0.208], [1.68, 0.194, 0.202], [1.80, 0.158, 0.172], [1.87, 0.088, 0.105]], 8, 140.0 * Math.PI / 180, 400.0 * Math.PI / 180, ntag(NP.accent, 5), M);
    nSphere(g, 0.0, 1.835, -0.01, 0.132, 0.072, 0.142, 10, 5, ntag(NP.accent, 5), M);
    nRings(g, [[1.375, 0.215, 0.195], [1.45, 0.225, 0.20], [1.50, 0.175, 0.155]], 10, ntag(NP.accent, 0), M);
    nBox(g, 0.125, 1.14, 0.243, 0.10, 0.46, 0.032, ntag(NP.accent, 0), M);
    nBox(g, 0.125, 0.91, 0.248, 0.11, 0.045, 0.034, ntag(NP.metal, 0), M);
    nBox(g, 0.0, 1.15, -0.345, 0.35, 0.44, 0.22, ntag(NP.boot, 0), M);
    nSphere(g, 0.0, 1.16, -0.465, 0.15, 0.16, 0.055, 8, 4, ntag(NP.boot, 0), M);
    nCyl(g, [-0.25, 1.42, -0.36], [0.25, 1.42, -0.36], 0.075, 0.075, 8, ntag(NP.accent, 0), M);
    nCyl(g, [-0.16, 1.42, -0.36], [-0.11, 1.42, -0.36], 0.079, 0.079, 8, ntag(NP.metal, 0), M);
    nCyl(g, [0.11, 1.42, -0.36], [0.16, 1.42, -0.36], 0.079, 0.079, 8, ntag(NP.metal, 0), M);
    nBox(g, -0.13, 1.30, 0.168, 0.055, 0.28, 0.045, ntag(NP.boot, 0), M);
    nBox(g, 0.13, 1.30, 0.168, 0.055, 0.28, 0.045, ntag(NP.boot, 0), M);
  }
  // ── Costume 5 · Child: round cap, neckerchief and little backpack.
  {
    const M = 5;
    nSphere(g, 0.0, 1.715, 0.0, 0.168, 0.095, 0.168, 12, 5, ntag(NP.accent, 5), M);
    nSphere(g, 0.0, 1.712, 0.0, 0.172, 0.030, 0.172, 10, 4, ntag(NP.metal, 5), M);
    nRings(g, [[1.40, 0.155, 0.145], [1.44, 0.165, 0.15]], 9, ntag(NP.accent, 0), M);
    nBox(g, 0.08, 1.34, 0.158, 0.08, 0.14, 0.03, ntag(NP.accent, 0), M);
    nBox(g, 0.0, 0.99, -0.345, 0.21, 0.20, 0.11, ntag(NP.boot, 0), M);
    nBox(g, 0.0, 1.035, -0.402, 0.20, 0.07, 0.025, ntag(NP.accent, 0), M);
  }
  // ── Costume 6 · Villager: headscarf with tail, half apron and a wicker basket.
  {
    const M = 6;
    nSphere(g, 0.0, 1.675, -0.036, 0.166, 0.118, 0.160, 12, 7, ntag(NP.accent, 5), M);
    nSphere(g, 0.0, 1.555, -0.195, 0.055, 0.055, 0.045, 7, 4, ntag(NP.accent, 5), M);
    nQuad(g, [-0.045, 1.56, -0.20], [0.045, 1.56, -0.20], [0.035, 1.34, -0.245], [-0.035, 1.34, -0.245], ntag(NP.accent, 10), M);
    nBox(g, 0.0, 0.86, 0.246, 0.34, 0.36, 0.028, ntag(NP.accent, 11), M);
    nBox(g, 0.325, 0.93, -0.10, 0.21, 0.23, 0.22, ntag(NP.metal, 0), M);
    nSphere(g, 0.325, 1.05, -0.10, 0.115, 0.032, 0.12, 8, 4, ntag(NP.accent, 0), M);
  }
  geos[31] = makeGeo(g);

  // --- Ichor droplet (kind 32, material 34): small faceted bead, elongated along Y. ---
  g = [];
  icosphereGeo(g, 0.12, 34, 1, 0.05);
  for (let i = 0; i < g.length; i += 9) g[i + 1] *= 1.22;
  geos[32] = makeGeo(g);

  // --- Ground stain (kind 33, material 35): irregular 24-gon puddle slightly above the turf. ---
  g = [];
  {
    const segs = 24, c = [0, 0.015, 0];
    const rim = (a) => {
      const r = 1.0 + 0.17 * Math.sin(a * 2.7 + 0.5) + 0.09 * Math.sin(a * 5.3 + 1.1);
      return [Math.cos(a) * r, 0.015, Math.sin(a) * r];
    };
    for (let i = 0; i < segs; i++) {
      const a0 = Math.PI * 2 * i / segs, a1 = Math.PI * 2 * (i + 1) / segs;
      const p0 = rim(a0), p1 = rim(a1);
      pushTri(g, c, p1, p0, 35, [0.5, 0.5], [p1[0] * 0.5 + 0.5, p1[2] * 0.5 + 0.5], [p0[0] * 0.5 + 0.5, p0[2] * 0.5 + 0.5]);
    }
  }
  geos[33] = makeGeo(g);
  for (const [kind, far] of Object.entries(TREE_FAR_GEO)) {
    const { half, base, top } = treeFrame(geos[kind]);
    g = [];
    pushQuad(g, [-half, base, 0], [half, base, 0], [half, top, 0], [-half, top, 0], 15, [0, 1], [1, 1], [1, 0], [0, 0]);
    geos[far] = makeGeo(g);
  }
  return geos;
}

// First-person hand + blade: one static merged VAO (no per-frame uploads, no instancing needed).
// parts: 0 sleeve, 1 glove, 2 blade, 3 guard/pommel/bracer metal, 4 rune/emissive edge, 5 cuff/trim, 6 grip wrap.
let viewmodelMesh = null;
function buildViewmodelMesh() {
  const g = [];
  // Smooth tube through [x, y, z, rx, ry] rings; rounded ends close onto the first and last centres.
  const loft = (rings, mat, segs = 14, squash = 0) => {
    const rows = [];
    let u = null;
    for (let i = 0; i < rings.length; i++) {
      const c = rings[i], a = rings[Math.max(0, i - 1)], b = rings[Math.min(rings.length - 1, i + 1)];
      const axis = V3.norm([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
      if (!u) u = Math.abs(axis[0]) > 0.8 ? [0, 0, 1] : [1, 0, 0];
      const d = V3.dot(u, axis);
      u = V3.norm([u[0] - axis[0] * d, u[1] - axis[1] * d, u[2] - axis[2] * d]);
      const v = V3.cross(axis, u), row = [];
      for (let k = 0; k <= segs; k++) {
        const t = k / segs * Math.PI * 2, fold = 1 + squash * Math.sin(t * 3 + i * 1.9);
        const x = Math.cos(t) * c[3] * fold, y = Math.sin(t) * c[4] * fold;
        row.push([0, 1, 2].map(q => c[q] + u[q] * x + v[q] * y));
      }
      rows.push(row);
    }
    const normal = (i, k) => {
      const kp = k === segs ? 1 : k + 1, km = k === 0 ? segs - 1 : k - 1;
      const du = V3.sub(rows[i][kp], rows[i][km]);
      const dv = V3.sub(rows[Math.min(rows.length - 1, i + 1)][k], rows[Math.max(0, i - 1)][k]);
      return V3.norm(V3.cross(du, dv));
    };
    for (let i = 0; i < rows.length - 1; i++) {
      for (let k = 0; k < segs; k++) {
        const a = rows[i][k], b = rows[i][k + 1], c = rows[i + 1][k + 1], d = rows[i + 1][k];
        const na = normal(i, k), nb = normal(i, k + 1), nc = normal(i + 1, k + 1), nd = normal(i + 1, k);
        pushTriN(g, a, b, c, na, nb, nc, mat);
        pushTriN(g, a, c, d, na, nc, nd, mat);
      }
    }
  };
  // Rounded capsule along a path: the radius eases in and out so knuckles and fingertips close softly.
  const finger = (path, r, mat = 1) => {
    const first = path[0], last = path[path.length - 1], n = path.length;
    const dir = (a, b) => V3.norm(V3.sub(a, b));
    const d0 = dir(first, path[1]), d1 = dir(last, path[n - 2]);
    const at = (p, d, k, w) => [p[0] + d[0] * r * k, p[1] + d[1] * r * k, p[2] + d[2] * r * k, r * w, r * w];
    loft([at(first, d0, 0.96, 0.10), at(first, d0, 0.62, 0.74), ...path.map((p, i) => [...p, r * (i % 2 ? 1.0 : 1.06), r * (i % 2 ? 1.0 : 1.06)]), at(last, d1, 0.62, 0.74), at(last, d1, 0.96, 0.10)], mat, 10);
  };
  const vmSphere = (cx, cy, cz, rx, ry, rz, mat, segs = 14, rings = 9) => {
    const pt = (j, i) => {
      const lat = -Math.PI * 0.5 + Math.PI * j / rings, lon = Math.PI * 2 * i / segs;
      const n = [Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon)];
      return [[cx + n[0] * rx, cy + n[1] * ry, cz + n[2] * rz], V3.norm([n[0] / rx, n[1] / ry, n[2] / rz])];
    };
    for (let j = 0; j < rings; j++) {
      for (let i = 0; i < segs; i++) {
        const a = pt(j, i), b = pt(j + 1, i), c = pt(j + 1, i + 1), d = pt(j, i + 1);
        if (j > 0) pushTriN(g, a[0], b[0], d[0], a[1], b[1], d[1], mat);
        if (j < rings - 1) pushTriN(g, b[0], c[0], d[0], b[1], c[1], d[1], mat);
      }
    }
  };
  // Beveled diamond-section blade with a subtle curve and an inlaid rune strip on both faces.
  {
    const st = [
      [0.105, 0.000, 0.050, 0.013],
      [0.300, -0.040, 0.053, 0.014],
      [0.550, -0.085, 0.048, 0.013],
      [0.780, -0.135, 0.028, 0.009],
      [0.865, -0.168, 0.004, 0.002],
    ];
    const pts = (s) => {
      const [y, z, w, t] = s;
      return { L: [-w, y, z], T: [0, y, z + t], R: [w, y, z], B: [0, y, z - t] };
    };
    for (let i = 0; i < st.length - 1; i++) {
      const A = pts(st[i]), B = pts(st[i + 1]);
      pushQuad(g, A.L, A.T, B.T, B.L, 2);
      pushQuad(g, A.R, B.R, B.T, A.T, 2);
      pushQuad(g, A.L, B.L, B.B, A.B, 2);
      pushQuad(g, A.R, A.B, B.B, B.R, 2);
    }
    // Rune inlay, slightly proud of both blade faces.
    for (let i = 0; i < 3; i++) {
      const A = st[i], B = st[i + 1];
      const lA = [-0.016, A[0], A[1] + A[3] + 0.003], rA = [0.016, A[0], A[1] + A[3] + 0.003];
      const lB = [-0.014, B[0], B[1] + B[3] + 0.003], rB = [0.014, B[0], B[1] + B[3] + 0.003];
      pushQuad(g, lA, rA, rB, lB, 4);
      pushQuad(g, rA, lA, lB, rB, 4);
    }
  }
  // Crossguard with flared quillons, leather-wrapped grip and a faceted pommel.
  loft([[-0.150, 0.098, 0, 0.004, 0.004], [-0.146, 0.097, 0, 0.022, 0.020], [-0.128, 0.093, 0, 0.024, 0.021], [-0.108, 0.089, 0, 0.014, 0.014],
    [-0.045, 0.086, 0, 0.017, 0.019], [0, 0.085, 0, 0.030, 0.026], [0.045, 0.086, 0, 0.017, 0.019], [0.108, 0.089, 0, 0.014, 0.014],
    [0.128, 0.093, 0, 0.024, 0.021], [0.146, 0.097, 0, 0.022, 0.020], [0.150, 0.098, 0, 0.004, 0.004]], 3, 12);
  const wrap = [];
  for (let i = 0; i <= 16; i++) {
    const t = i / 16, r = 0.026 + (i % 2 ? 0.003 : 0) + 0.003 * Math.sin(t * Math.PI);
    wrap.push([0, -0.145 + t * 0.215, 0.012 * (1 - t), r, r]);
  }
  loft(wrap, 6, 12);
  vmSphere(0, -0.166, 0.014, 0.040, 0.034, 0.040, 3, 8, 6);
  // Back of the hand and heel, lying along the outer side of the grip.
  loft([[0.030, 0.052, 0.018, 0.006, 0.006], [0.032, 0.044, 0.018, 0.026, 0.024], [0.036, 0.015, 0.020, 0.033, 0.034], [0.040, -0.030, 0.026, 0.036, 0.040],
    [0.046, -0.070, 0.038, 0.037, 0.041], [0.058, -0.104, 0.060, 0.036, 0.038], [0.074, -0.134, 0.088, 0.038, 0.038]], 1, 16);
  // Four fingers close around the grip from the knuckles, each a little lower and shorter than the last.
  for (let k = 0; k < 4; k++) {
    const y = 0.040 - k * 0.0305, r = 0.0172 - (k === 3 ? 0.0022 : 0), out = 0.050 - k * 0.002;
    finger([[0.040, y + 0.004, 0.034], [0.022, y + 0.002, out], [-0.012, y - 0.002, out + 0.002], [-0.038, y - 0.005, 0.028], [-0.040, y - 0.007, 0.000], [-0.022, y - 0.008, -0.024]], r);
    vmSphere(0.043, y + 0.005, 0.041, 0.017, 0.0145, 0.014, 5, 10, 6);
  }
  finger([[0.030, -0.020, -0.016], [0.010, 0.010, -0.038], [-0.018, 0.034, -0.036], [-0.040, 0.046, -0.014]], 0.0185);
  // Gauntlet cuff, strapped bracer and a folded wool sleeve running back out of frame.
  loft([[0.066, -0.120, 0.074, 0.040, 0.040], [0.071, -0.129, 0.083, 0.052, 0.050], [0.082, -0.147, 0.101, 0.056, 0.054], [0.100, -0.176, 0.128, 0.061, 0.058], [0.104, -0.182, 0.134, 0.054, 0.052]], 1, 18);
  loft([[0.069, -0.126, 0.080, 0.050, 0.048], [0.071, -0.129, 0.083, 0.056, 0.054], [0.075, -0.136, 0.090, 0.057, 0.055], [0.077, -0.139, 0.093, 0.051, 0.049]], 5, 18);
  loft([[0.098, -0.172, 0.125, 0.052, 0.050], [0.100, -0.176, 0.129, 0.066, 0.062], [0.150, -0.252, 0.196, 0.074, 0.069], [0.176, -0.290, 0.230, 0.076, 0.071], [0.178, -0.293, 0.233, 0.064, 0.060]], 3, 18);
  for (const t of [0.22, 0.74]) {
    const at = (k, r) => [0.100 + 0.076 * k, -0.176 - 0.114 * k, 0.129 + 0.101 * k, r, r * 0.94];
    loft([at(t - 0.07, 0.066 + 0.010 * t), at(t - 0.05, 0.073 + 0.010 * t), at(t + 0.05, 0.074 + 0.010 * t), at(t + 0.07, 0.066 + 0.010 * t)], 1, 18);
  }
  const sleeve = [];
  for (let i = 0; i <= 14; i++) {
    const t = i / 14, r = 0.073 + 0.036 * t + 0.0045 * Math.sin(i * 1.7);
    sleeve.push([0.168 + 0.200 * t, -0.278 - 0.270 * t, 0.220 + 0.220 * t, r, r * 0.95]);
  }
  loft(sleeve, 0, 20, 0.035);
  const data = makeGeo(g);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  buffer(data);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 24);
  gl.bindVertexArray(null);
  viewmodelMesh = { vao, verts: data.length / 9 };
}

let propGeos = null;
let birdVAO = null, birdCount = 0, birdInstBuf = null;
const birdTmp = new Float32Array(BOIDS_N * 8);
let birdAtlasTex = null;
function makeBirdAtlasTexture() {
  // Feathered wing card (512×256; wings sample the left 256 px half): secondary fan + fingered primaries.
  const W = 512, H = 256;
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, W, H);
  const feather = (x0, y0, x1, y1, w0, w1, tone, darkTip) => {
    const dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy) || 1;
    const nx = -dy / L, ny = dx / L;
    // rounded tapered feather silhouette
    const g = ctx.createLinearGradient(x0, y0, x1, y1);
    const c0 = Math.round(150 + tone * 70), c1 = Math.round(198 + tone * 48);
    g.addColorStop(0, `rgba(${c0},${c0 + 2},${c0 + 4},0.97)`);
    g.addColorStop(0.72, `rgba(${c1},${c1 + 2},${c1 + 4},0.97)`);
    if (darkTip > 0.01) g.addColorStop(Math.max(0.55, 1.0 - darkTip * 0.34), `rgba(${c1},${c1 + 2},${c1 + 4},0.97)`);
    g.addColorStop(1, darkTip > 0.01 ? 'rgba(58,60,66,0.98)' : `rgba(${c1},${c1 + 2},${c1 + 4},0.97)`);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(x0 + nx * w0, y0 + ny * w0);
    ctx.quadraticCurveTo(x0 + dx * 0.42 + nx * w1, y0 + dy * 0.42 + ny * w1, x1, y1);
    ctx.quadraticCurveTo(x0 + dx * 0.42 - nx * w1, y0 + dy * 0.42 - ny * w1, x0 - nx * w0, y0 - ny * w0);
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = 'rgba(40,42,46,0.46)'; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.strokeStyle = 'rgba(250,250,250,0.42)'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - dx * 0.05, y1 - dy * 0.05); ctx.stroke();
  };
  // Secondaries: a neat fan of overlapping feathers from the arm to the trailing edge.
  for (let i = 9; i >= 0; i--) {
    const x = 26 + i * 14.5;
    feather(x, 20 + i * 0.8, x + 13 + i * 0.8, 196 + i * 2.4, 8.5, 10.5, 0.35 + (i % 3) * 0.12, i === 0 ? 0.35 : 0.0);
  }
  // Primaries: longer fingered feathers fanning outward to the wingtip (creates the feathered silhouette).
  for (let i = 6; i >= 0; i--) {
    const x0 = 150 + i * 5.5, y0 = 26 + i * 5.5;
    const x1 = 246 - i * 4.0, y1 = 58 + i * 17.5;
    feather(x0, y0, x1, y1, 8.5, 11.0, 0.55 + (i % 2) * 0.15, 0.55 + (i === 6 ? 0.1 : 0.0));
  }
  // Leading-edge coverts (lighter shoulder blending into the body).
  const g2 = ctx.createLinearGradient(0, 10, 190, 60);
  g2.addColorStop(0, 'rgba(228,229,231,0.98)'); g2.addColorStop(1, 'rgba(186,188,192,0.88)');
  ctx.fillStyle = g2;
  ctx.beginPath(); ctx.moveTo(14, 34); ctx.quadraticCurveTo(90, 8, 178, 28);
  ctx.quadraticCurveTo(130, 62, 46, 72); ctx.quadraticCurveTo(24, 58, 14, 34); ctx.closePath(); ctx.fill();
  ctx.strokeStyle = 'rgba(60,62,68,0.30)'; ctx.lineWidth = 2; ctx.stroke();
  return cutoutFromCanvas(cv);
}

function buildBirdMesh() {
  // Sculpted low-poly bird: diamond body, tail fan and two 3-segment feathered wings (local +z forward).
  const verts = [];
  const put = (p, wing, tone, uv) => verts.push(p[0], p[1], p[2], wing, tone, uv[0], uv[1]);
  const tri = (a, b, c, wa, wb, wc, ta, tb, tc) => { put(a, wa, ta, [-1, -1]); put(b, wb, tb, [-1, -1]); put(c, wc, tc, [-1, -1]); };
  const bodyQuad = (a, b, c, d, ta, tb, tc, td) => {
    put(a, 0, ta, [-1, -1]); put(b, 0, tb, [-1, -1]); put(c, 0, tc, [-1, -1]);
    put(a, 0, ta, [-1, -1]); put(c, 0, tc, [-1, -1]); put(d, 0, td, [-1, -1]);
  };
  const nose = [0, 0, 0.62], tailB = [0, 0, -0.46];
  const top = [0, 0.115, 0.02], bot = [0, -0.09, 0.02], left = [-0.11, 0.01, 0.02], right = [0.11, 0.01, 0.02];
  tri(nose, right, top, 0, 0, 0, 0.45, 0.20, 0.10); tri(nose, top, left, 0, 0, 0, 0.45, 0.10, 0.20);
  tri(right, tailB, top, 0, 0, 0, 0.20, 0.25, 0.10); tri(top, tailB, left, 0, 0, 0, 0.10, 0.25, 0.20);
  tri(nose, bot, right, 0, 0, 0, 0.55, 0.88, 0.70); tri(nose, left, bot, 0, 0, 0, 0.55, 0.70, 0.88);
  tri(right, bot, tailB, 0, 0, 0, 0.70, 0.88, 0.60); tri(bot, left, tailB, 0, 0, 0, 0.88, 0.70, 0.60);
  // Tail fan with slightly darker feather tips.
  tri([0, 0.01, -0.40], [-0.26, 0.03, -0.88], [0.26, 0.03, -0.88], 0, 0, 0, 0.42, 0.62, 0.62);
  tri([-0.26, 0.03, -0.88], [-0.08, 0.025, -0.95], [0.08, 0.025, -0.95], 0, 0, 0, 0.62, 0.52, 0.52);
  tri([-0.26, 0.03, -0.88], [0.08, 0.025, -0.95], [0.26, 0.03, -0.88], 0, 0, 0, 0.62, 0.52, 0.62);
  // Three-segment wing cards textured with the feather atlas (root -> elbow -> wrist -> fingered tip).
  const rows = [[0.075, 0.19, -0.20, 0.0], [0.66, 0.17, -0.43, 0.48], [1.02, 0.05, -0.47, 0.74], [1.46, -0.15, -0.36, 1.0]];
  for (const sd of [-1, 1]) {
    for (let r = 0; r < rows.length - 1; r++) {
      const [ax, afz, abz, aw] = rows[r], [bx, bfz, bbz, bw] = rows[r + 1];
      const aF = [sd * ax, 0, afz], aB = [sd * ax, 0, abz], bF = [sd * bx, 0, bfz], bB = [sd * bx, 0, bbz];
      const ua = 0.01 + aw * 0.48, ub = 0.01 + bw * 0.48;
      // aF (lead, v=0), aB (trail, v=1), bB (trail), bF (lead)
      put(aF, aw, 0.25, [ua, 0.02]); put(aB, aw, 0.40, [ua, 0.98]); put(bB, bw, 0.40, [ub, 0.98]);
      put(aF, aw, 0.25, [ua, 0.02]); put(bB, bw, 0.40, [ub, 0.98]); put(bF, bw, 0.25, [ub, 0.02]);
    }
  }
  const arr = new Float32Array(verts);
  birdCount = arr.length / 7;
  birdVAO = gl.createVertexArray();
  gl.bindVertexArray(birdVAO);
  buffer(arr);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
  gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 28, 12);
  gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 2, gl.FLOAT, false, 28, 20);
  birdInstBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, birdInstBuf);
  gl.bufferData(gl.ARRAY_BUFFER, BOIDS_N * 8 * 4, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 0); gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 32, 12); gl.vertexAttribDivisor(2, 1);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 32, 24); gl.vertexAttribDivisor(3, 1);
  gl.bindVertexArray(null);
}
function makeGrassClumpTexture() {
  // Lightweight far/mid hillside grass tuft (512², thin strokes, low alpha coverage keeps distant overdraw cheap).
  const S = 512;
  const cv = document.createElement('canvas'); cv.width = cv.height = S;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, S, S);
  let seed = 24681357;
  const rnd = () => { seed = (Math.imul(seed, 16807)) % 2147483647; return (seed & 0x7fffffff) / 2147483647; };
  ctx.lineCap = 'round';
  for (let i = 0; i < 44; i++) {
    const x0 = S * 0.5 + (rnd() - 0.5) * 110;
    const h = 130 + Math.pow(rnd(), 0.7) * 335;
    const lean = (rnd() - 0.5) * 175;
    const g = 82 + Math.floor(rnd() * 64);
    ctx.strokeStyle = `rgba(${Math.floor(g * 0.80)},${g + 10},${Math.floor(g * 0.54)},${0.86 + rnd() * 0.14})`;
    ctx.lineWidth = 2.2 + rnd() * 3.2;
    ctx.beginPath(); ctx.moveTo(x0, S - 4);
    ctx.quadraticCurveTo(x0 + lean * 0.28, S - 4 - h * 0.58, x0 + lean, S - 4 - h); ctx.stroke();
    ctx.strokeStyle = `rgba(${Math.min(255, Math.floor(g * 1.05 + 12))},${Math.min(255, g + 42)},${Math.floor(g * 0.62 + 8)},0.40)`;
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(x0 + 1, S - 10); ctx.quadraticCurveTo(x0 + lean * 0.3 + 1, S - 4 - h * 0.58, x0 + lean, S - 4 - h); ctx.stroke();
    if (rnd() > 0.84) {
      ctx.save(); ctx.translate(x0 + lean, S - 4 - h + 6); ctx.rotate(Math.atan2(-h, lean) + Math.PI / 2);
      ctx.fillStyle = 'rgba(132,118,76,0.94)'; ctx.beginPath(); ctx.ellipse(0, 0, 4.5, 17, 0, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }
  }
  return cutoutFromCanvas(cv);
}

function makeGrassTuftTexture() {
  // Lush near-field grass atlas (1024×512, three tuft variants side by side): tapered blades, seed heads, flowers.
  const W = 1024, H = 512, CW = W / 3;
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, W, H);
  let seed = 24681357;
  const rnd = () => { seed = (Math.imul(seed, 16807)) % 2147483647; return (seed & 0x7fffffff) / 2147483647; };
  const blade = (x0, y0, h, lean, wid, tone, light) => {
    const tx = x0 + lean, ty = y0 - h;
    const mx = x0 + lean * 0.30, my = y0 - h * 0.60;
    const g = Math.floor(tone), r = Math.floor(g * 0.80), b = Math.floor(g * 0.56);
    ctx.fillStyle = `rgba(${r},${g},${b},${0.94 + rnd() * 0.06})`;
    ctx.beginPath(); ctx.moveTo(x0 - wid, y0);
    ctx.quadraticCurveTo(mx - wid * 0.72, my, tx, ty);
    ctx.quadraticCurveTo(mx + wid * 0.95, my + h * 0.05, x0 + wid, y0);
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = `rgba(${Math.min(255, r + light * 42)},${Math.min(255, g + light * 36)},${b + light * 16},0.62)`;
    ctx.lineWidth = Math.max(1.4, wid * 0.26); ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(mx, my, tx, ty); ctx.stroke();
  };
  for (let v = 0; v < 3; v++) {
    const cx = CW * (v + 0.5);
    const baseY = H - 6;
    const counts = [24, 22, 20];
    const hMin = [150, 124, 86], hMax = [394, 350, 270];
    const spread = [54, 52, 48];
    // Back layer: darker, taller, softer blades for depth.
    for (let i = 0; i < 6; i++) {
      const x0 = cx + (rnd() - 0.5) * spread[v] * 1.4;
      const h = hMin[v] + rnd() * (hMax[v] - hMin[v]) * 1.04;
      const lean = (rnd() - 0.5) * 120;
      blade(x0, baseY, h, lean, 5 + rnd() * 4, 58 + rnd() * 32, 0.2 + rnd() * 0.3);
    }
    // Mid + front layers.
    for (let i = 0; i < counts[v]; i++) {
      const x0 = cx + (rnd() - 0.5) * spread[v] * 1.5;
      const t = Math.pow(rnd(), 0.78);
      const h = hMin[v] + t * (hMax[v] - hMin[v]);
      const lean = (rnd() - 0.5) * (92 + 112 * (1 - t * 0.5));
      const front = rnd();
      const tone = 92 + front * 66;
      const wid = 4.4 + rnd() * 5.2;
      blade(x0, baseY, h, lean, wid, tone, 0.55 + rnd() * 0.45);
      if (rnd() > (v === 1 ? 0.72 : 0.86)) {
        // seed head at the blade tip
        const tx = x0 + lean, ty = baseY - h;
        ctx.save(); ctx.translate(tx, ty + 8); ctx.rotate(Math.atan2(-h, lean) + Math.PI / 2);
        ctx.fillStyle = `rgba(${128 + Math.floor(rnd() * 34)},${118 + Math.floor(rnd() * 26)},${78 + Math.floor(rnd() * 20)},0.94)`;
        ctx.beginPath(); ctx.ellipse(0, 0, 5.0 + rnd() * 3.0, 22 + rnd() * 12, 0, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }
    }
    // Small wildflower dots on two variants (white / butter yellow).
    if (v !== 1) {
      for (let k = 0; k < 3; k++) {
        const fx = cx + (rnd() - 0.5) * spread[v] * 2.4;
        const fh = 170 + rnd() * (hMax[v] - 200);
        const fy = baseY - fh;
        const col = rnd() > 0.45 ? 'rgba(244,238,212,0.96)' : 'rgba(246,206,92,0.96)';
        ctx.strokeStyle = 'rgba(92,118,62,0.75)'; ctx.lineWidth = 2.4;
        ctx.beginPath(); ctx.moveTo(cx + (rnd() - 0.5) * 30, baseY); ctx.quadraticCurveTo(fx * 0.6 + cx * 0.4, baseY - fh * 0.55, fx, fy); ctx.stroke();
        ctx.fillStyle = col;
        for (let p = 0; p < 5; p++) {
          const pa = p / 5 * Math.PI * 2 + rnd();
          ctx.beginPath(); ctx.arc(fx + Math.cos(pa) * 5.2, fy + Math.sin(pa) * 5.2, 3.6 + rnd() * 1.2, 0, Math.PI * 2); ctx.fill();
        }
        ctx.fillStyle = 'rgba(232,170,52,0.95)'; ctx.beginPath(); ctx.arc(fx, fy, 2.6, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
  return cutoutFromCanvas(cv);
}

// Wetland atlas (1024×512): left half = cattails/reeds, right half = lily pads with a water-lily flower.
let waterPlantTex = null;
function makeWaterPlantTexture() {
  const W = 1024, H = 512;
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, W, H);
  let seed = 1357911;
  const rnd = () => { seed = (Math.imul(seed, 16807)) % 2147483647; return (seed & 0x7fffffff) / 2147483647; };
  // --- left half: reeds, grasses and cattail heads ---
  for (let i = 0; i < 58; i++) {
    const x0 = 30 + rnd() * (512 - 60);
    const hgt = 110 + rnd() * 340;
    const lean = (rnd() - 0.5) * 120;
    const baseY = H + 4;
    const g = 70 + Math.floor(rnd() * 52);
    const r = Math.floor(g * 0.66 + rnd() * 10), b = Math.floor(g * 0.32);
    ctx.strokeStyle = `rgba(${r},${g + 8},${b},${0.86 + rnd() * 0.14})`;
    ctx.lineWidth = 3.2 + rnd() * 5.0; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x0, baseY);
    ctx.quadraticCurveTo(x0 + lean * 0.25, baseY - hgt * 0.55, x0 + lean, baseY - hgt);
    ctx.stroke();
    ctx.strokeStyle = `rgba(${Math.min(255, Math.floor(r * 1.30 + 14))},${Math.min(255, g + 34)},${b + 14},0.34)`;
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x0 + lean * 0.3 + 2, baseY - hgt * 0.15);
    ctx.lineTo(x0 + lean * 0.9, baseY - hgt * 0.9); ctx.stroke();
    if (rnd() > 0.76) {
      const tx = x0 + lean * 0.84, ty = baseY - hgt * 0.86;
      ctx.save(); ctx.translate(tx, ty); ctx.rotate(Math.atan2(-hgt, lean) + Math.PI / 2);
      ctx.fillStyle = 'rgba(74,42,20,0.98)';
      ctx.beginPath(); ctx.ellipse(0, 0, 10 + rnd() * 5, 34 + rnd() * 16, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = 'rgba(134,86,44,0.72)';
      ctx.beginPath(); ctx.ellipse(-3, -6, 3.5, 22, 0, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }
  }
  // --- right half: overlapping lily pads with radial veins, rim light and a V notch ---
  const pads = [[812, 150, 112, 0.4], [630, 370, 98, 2.1], [922, 392, 82, 4.0], [754, 262, 162, 1.1]];
  for (const [cx, cy, R, notch] of pads) {
    ctx.save();
    ctx.fillStyle = 'rgba(58,108,46,0.97)';
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill();
    for (let k = 0; k < 14; k++) {
      const a = k / 14 * Math.PI * 2 + notch;
      ctx.strokeStyle = `rgba(${104 + Math.floor(rnd() * 28)},${158 + Math.floor(rnd() * 26)},${76},0.42)`;
      ctx.lineWidth = 2 + R * 0.01;
      ctx.beginPath(); ctx.moveTo(cx + Math.cos(a) * R * 0.08, cy + Math.sin(a) * R * 0.08);
      ctx.quadraticCurveTo(cx + Math.cos(a + 0.12) * R * 0.52, cy + Math.sin(a + 0.12) * R * 0.52, cx + Math.cos(a) * R * 0.93, cy + Math.sin(a) * R * 0.93);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(150,192,98,0.52)'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(cx, cy, R * 0.93, 0.3, 1.8); ctx.stroke();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, R * 1.04, notch - 0.14, notch + 0.14); ctx.closePath(); ctx.fill();
    ctx.restore();
  }
  const fx = 886, fy = 178;
  for (let ring = 0; ring < 2; ring++) {
    const n = 10 - ring * 3, R = 42 - ring * 13;
    for (let k = 0; k < n; k++) {
      const a = k / n * Math.PI * 2 + ring * 0.4;
      ctx.save(); ctx.translate(fx, fy); ctx.rotate(a);
      ctx.fillStyle = ring === 0 ? 'rgba(244,242,232,0.96)' : 'rgba(255,250,238,0.98)';
      ctx.beginPath(); ctx.ellipse(R * 0.55, 0, R * 0.55, R * 0.22, 0, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }
  }
  ctx.fillStyle = 'rgba(242,196,64,0.98)'; ctx.beginPath(); ctx.arc(fx, fy, 10, 0, Math.PI * 2); ctx.fill();
  return cutoutFromCanvas(cv);
}

// Soft smoke puff (RGB = density, A = alpha) and radial additive glow sprite.
function makePuffTexture(size = 128) {
  const data = new Uint8Array(size * size * 4);
  const hash = (x, y) => { let h = (Math.imul(x, 1597334677) + Math.imul(y, 3812015801)) >>> 0; h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0; return ((h ^ (h >>> 13)) >>> 0) / 4294967295; };
  const vn = (x, y) => {
    const x0 = Math.floor(x), y0 = Math.floor(y), tx = x - x0, ty = y - y0;
    const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
    const a = hash(x0, y0), b = hash(x0 + 1, y0), c = hash(x0, y0 + 1), d = hash(x0 + 1, y0 + 1);
    return (a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy;
  };
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = (x + 0.5) / size * 2 - 1, v = (y + 0.5) / size * 2 - 1;
    const r = Math.hypot(u, v);
    let n = vn(x * 0.040, y * 0.040) * 0.72 + vn(x * 0.085 + 4, y * 0.085) * 0.28;
    n = Math.max(0, Math.min(1, (n - 0.22) * 2.0));
    const fall = Math.max(0, 1 - r);
    const a = Math.pow(fall, 1.7) * (0.55 + 0.45 * n);
    const i = (y * size + x) * 4;
    data[i] = 235; data[i + 1] = 235; data[i + 2] = 235;
    data[i + 3] = Math.round(Math.min(1, a) * 255);
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}
function makeGlowTexture(size = 96) {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = (x + 0.5) / size * 2 - 1, v = (y + 0.5) / size * 2 - 1;
    const r = Math.min(1, Math.hypot(u, v));
    const g = Math.pow(1 - r, 2.6);
    const i = (y * size + x) * 4;
    data[i] = 255; data[i + 1] = 255; data[i + 2] = 255;
    data[i + 3] = Math.round(g * 255);
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}
let puffTex = null, glowTex = null;
let grassClumpTex = null, grassTuftTex = null;

function makeInstVAO(geo, instBuf) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  buffer(geo);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 24);
  gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 2, gl.FLOAT, false, 36, 28);
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.enableVertexAttribArray(6); gl.vertexAttribPointer(6, 3, gl.FLOAT, false, 28, 0); gl.vertexAttribDivisor(6, 1);
  gl.enableVertexAttribArray(7); gl.vertexAttribPointer(7, 4, gl.FLOAT, false, 28, 12); gl.vertexAttribDivisor(7, 1);
  gl.bindVertexArray(null);
  return vao;
}

function dynamicInstBuffer(n) {
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, n * 7 * 4, gl.DYNAMIC_DRAW);
  return b;
}

// Keeps a nearest-first index for a tree bucket; re-sorted only once the eye has moved far enough to matter.
function sortNearFirst(bucket, eye) {
  const at = bucket.sortedAt;
  if (at && Math.abs(at[0] - eye[0]) + Math.abs(at[1] - eye[2]) < 3) return;
  const { inst, n } = bucket;
  if (!bucket.order) { bucket.order = Uint32Array.from({ length: n }, (_, i) => i); bucket.dist = new Float32Array(n); }
  const dist = bucket.dist;
  for (let i = 0; i < n; i++) {
    const dx = inst[i * 7] - eye[0], dz = inst[i * 7 + 2] - eye[2];
    dist[i] = dx * dx + dz * dz;
  }
  bucket.order.sort((a, b) => dist[a] - dist[b]);
  bucket.sortedAt = [eye[0], eye[2]];
}

const LOD_FADE = 7; // metres either side of the switch over which near and far trees dither
// Per-kind culling / LOD metadata shared by every pass.
const PROP_META = {
  0: { fade: true, low: 5, lowDist: 125, cy: 4.4, r: 5.8, top: 10.0, shadow: true },
  1: { fade: true, low: 6, lowDist: 110, cy: 3.6, r: 4.8, top: 7.2, shadow: true },
  2: { low: 0, lowDist: 0, cy: 0.8, r: 2.4, top: 2.4, shadow: true },
  3: { low: 0, lowDist: 0, cy: 1.4, r: 3.8, top: 3.8, shadow: true },
  4: { low: 0, lowDist: 0, cy: 0.48, r: 0.58, top: 1.08, shadow: false, maxDist: 125 },
  15: { fade: true, low: 16, lowDist: 85, cy: 1.0, r: 2.0, top: 2.5, shadow: false },
  7: { low: 17, lowDist: 135, cy: 3.1, r: 4.9, top: 5.9, shadow: true, maxDist: 420 },
  8: { low: 18, lowDist: 145, cy: 3.5, r: 6.1, top: 7.0, shadow: true, maxDist: 460 },
  9: { low: 19, lowDist: 220, cy: 4.8, r: 3.6, top: 9.2, shadow: true },
  14: { low: 21, lowDist: 250, cy: 6.2, r: 3.4, top: 12.2, shadow: true },
  10: { low: 0, lowDist: 0, cy: 1.4, r: 2.4, top: 3.3, shadow: true, maxDist: 130 },
  11: { low: 0, lowDist: 0, cy: 0.6, r: 1.7, top: 1.2, shadow: false, maxDist: 115 },
  12: { low: 0, lowDist: 0, cy: 1.8, r: 1.0, top: 3.1, shadow: false, maxDist: 165 },
  13: { low: 0, lowDist: 0, cy: 0.8, r: 1.4, top: 1.6, shadow: true, maxDist: 115 },
  20: { low: 0, lowDist: 0, cy: 3.2, r: 3.0, top: 6.5, shadow: true, maxDist: 150 },
  22: { fade: true, low: 23, lowDist: 90, cy: 4.2, r: 6.2, top: 8.8, shadow: true, maxDist: 360 },
  24: { low: 0, lowDist: 0, cy: 0.76, r: 1.0, top: 1.58, shadow: false, maxDist: 125 },
  25: { low: 0, lowDist: 0, cy: 0.06, r: 0.95, top: 0.16, shadow: false, maxDist: 78 },
  26: { low: 0, lowDist: 0, cy: 0.52, r: 1.1, top: 1.15, shadow: false, maxDist: 95 },
  27: { low: 0, lowDist: 0, cy: 0.42, r: 2.0, top: 1.15, shadow: true, maxDist: 115 },
  28: { low: 0, lowDist: 0, cy: 0.30, r: 0.68, top: 0.70, shadow: false, maxDist: 52 },
  29: { low: 0, lowDist: 0, cy: 0.32, r: 0.52, top: 0.72, shadow: false, maxDist: 85 },
  30: { low: 0, lowDist: 0, cy: 0.50, r: 0.85, top: 1.05, shadow: false, maxDist: 150 },
  31: { low: 0, lowDist: 0, cy: 0.95, r: 0.68, top: 1.95, shadow: false, maxDist: 140 },
  32: { low: 0, lowDist: 0, cy: 0.0, r: 0.24, top: 0.24, shadow: false, maxDist: 55 },
  33: { low: 0, lowDist: 0, cy: 0.03, r: 1.0, top: 0.12, shadow: false, maxDist: 95 },
};
const VEG_KINDS = new Set([0, 1, 2, 3, 4, 15, 20, 22, 26, 27, 28]);
function buildInstanceVAOs(instances, count) {
  // Group by kind; each pass compacts visible instances (frustum + horizon culling, far LOD) into one upload per kind.
  const byKind = new Map();
  const road = world && world.roads ? world.roads.data : null;
  const size = world ? world.info[0] : 512;
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    const kind = Math.round(instances[o + 5]);
    if (!PROP_META[kind]) continue;
    const x = instances[o], z = instances[o + 2];
    // Roads and village plazas stay clear of trees, bushes and loose rocks.
    if (road && VEG_KINDS.has(kind) && roadWeightAt(road, x, z, size) > 0.32) continue;
    if (!byKind.has(kind)) byKind.set(kind, []);
    const a = byKind.get(kind);
    a.push(x, instances[o + 1], z, instances[o + 3], instances[o + 4], kind, instances[o + 6]);
  }
  const out = [];
  for (const [kind, arr] of byKind) {
    const n = arr.length / 7;
    const inst = new Float32Array(arr);
    const meta = PROP_META[kind];
    const geoH = propGeos[kind];
    const bufH = dynamicInstBuffer(n);
    const high = { vao: makeInstVAO(geoH, bufH), buf: bufH, verts: geoH.length / 9, tmp: new Float32Array(n * 7) };
    let low = null;
    if (meta.low && propGeos[meta.low]) {
      const geoL = propGeos[meta.low];
      const bufL = dynamicInstBuffer(n);
      low = { vao: makeInstVAO(geoL, bufL), buf: bufL, verts: geoL.length / 9, tmp: new Float32Array(n * 7) };
    }
    out.push({ kind, inst, n, high, low, meta });
  }
  return out;
}

function buildFxVAOs(instances, count) {
  const smoke = [], glow = [];
  const rotY = (lx, lz, c, sn) => [lx * c - lz * sn, lx * sn + lz * c];
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    const kind = Math.round(instances[o + 5]);
    if (kind !== 7 && kind !== 8 && kind !== 12 && kind !== 14) continue;
    const x = instances[o], y = instances[o + 1], z = instances[o + 2], sc = instances[o + 3], rot = instances[o + 4], varJ = instances[o + 6];
    const c = Math.cos(rot), sn = Math.sin(rot);
    const phase = Math.abs(Math.sin(i * 12.9898 + kind * 3.1)) % 1;
    const place = (lx, ly, lz) => {
      const r = rotY(lx, lz, c, sn);
      return [x + r[0] * sc, y + ly * sc, z + r[1] * sc];
    };
    if (kind === 7) {
      const w = place(4.6 * 0.28, 2.72 + 2.5975 + 0.30, -4.0 * 0.2);
      smoke.push(w[0], w[1], w[2], 1.15 * sc, 0.0, phase, varJ, 1.0);
    } else if (kind === 8) {
      const w = place(7.2 * 0.28, 3.22 + 3.2275 + 0.30, -5.0 * 0.2);
      smoke.push(w[0], w[1], w[2], 1.35 * sc, 0.0, phase, varJ, 1.0);
    } else if (kind === 12) {
      const w = place(0.0, 2.52, 0.56);
      glow.push(w[0], w[1], w[2], 1.5 * sc, 1.0, 0.0, varJ, 0.52);
    } else if (kind === 14) {
      const w = place(0.0, 9.55, 0.0);
      glow.push(w[0], w[1], w[2], 3.8 * sc, 1.0, 0.0, varJ, 0.9);
    }
  }
  const make = (arr) => {
    const n = arr.length / 8;
    if (n === 0) return { vao: null, count: 0 };
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const quad = new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);
    buffer(quad);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    buffer(new Float32Array(arr));
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 0); gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 32, 16); gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null);
    return { vao, count: n };
  };
  return { smoke: make(smoke), glow: make(glow) };
}


// ---------------------------------------------------------------------------------------------
// Render targets
// ---------------------------------------------------------------------------------------------
// Quality tiers. Touch devices and iPhones default to the "low" tier (lighter post chain,
// 1024 shadow map, no planar reflection, capped backing store + adaptive resolution); desktops
// default to "high". Override with ?q=high|med|low|auto.
const QUALITY = (() => {
  const q = (new URLSearchParams(location.search).get('q') || '').toLowerCase();
  if (q === 'low' || q === 'med' || q === 'high') return q;
  const ua = navigator.userAgent || '';
  const ios = /iPad|iPhone|iPod/.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const coarse = !!(window.matchMedia && (matchMedia('(pointer: coarse)').matches || (matchMedia('(hover: none)').matches && navigator.maxTouchPoints > 0)));
  return ios || coarse ? 'low' : 'high';
})();
const QCFG = {
  high: { dprCap: 1.75, resStart: 1.0, resCeil: 1.0, resFloor: 0.75, shadow: 2048, reflection: true, ao: true, bloom2: true, maxDistMul: 1.0, lowDistMul: 1.0, npcDist: 70, shadowReach: 170, label: 'high' },
  med: { dprCap: 1.5, resStart: 0.9, resCeil: 1.0, resFloor: 0.65, shadow: 1024, reflection: true, ao: true, bloom2: true, maxDistMul: 0.85, lowDistMul: 0.8, npcDist: 55, shadowReach: 140, label: 'med' },
  low: { dprCap: 1.5, resStart: 0.72, resCeil: 0.85, resFloor: 0.5, shadow: 1024, reflection: false, ao: false, bloom2: false, maxDistMul: 0.65, lowDistMul: 0.55, npcDist: 42, shadowReach: 120, label: 'low' },
}[QUALITY];
const SHADOW_SIZE = QCFG.shadow;
// 1×1 white sampler bound in place of the SSAO texture on the low tier (AO multiplies by 1.0).
const aoWhiteTex = texture2D(1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
const shadowTex = texture2D(SHADOW_SIZE, SHADOW_SIZE, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
const shadowFBO = framebuffer(null, shadowTex);
gl.bindTexture(gl.TEXTURE_2D, shadowTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.NONE);

let renderTargets = null;
let heightTex = null, heightUpload = null, roadTex = null;

function ensureTargets(w, h) {
  if (renderTargets && renderTargets.w === w && renderTargets.h === h) return;
  if (renderTargets) {
    gl.deleteTexture(renderTargets.sceneColor); gl.deleteTexture(renderTargets.sceneDepth);
    gl.deleteTexture(renderTargets.bloomA); gl.deleteTexture(renderTargets.bloomB);
    gl.deleteTexture(renderTargets.bloom2A); gl.deleteTexture(renderTargets.bloom2B);
    gl.deleteTexture(renderTargets.reflTex); gl.deleteTexture(renderTargets.reflDepth);
    gl.deleteTexture(renderTargets.ldrTex); gl.deleteFramebuffer(renderTargets.ldrFBO);
    gl.deleteTexture(renderTargets.aoA); gl.deleteTexture(renderTargets.aoB);
    gl.deleteFramebuffer(renderTargets.aoAFBO); gl.deleteFramebuffer(renderTargets.aoBFBO);
    gl.deleteFramebuffer(renderTargets.reflFBO);
    gl.deleteFramebuffer(renderTargets.sceneFBO); gl.deleteFramebuffer(renderTargets.brightFBO);
    gl.deleteFramebuffer(renderTargets.blurAFBO); gl.deleteFramebuffer(renderTargets.blurBFBO);
    gl.deleteFramebuffer(renderTargets.blur2AFBO); gl.deleteFramebuffer(renderTargets.blur2BFBO);
  }
  const hdrI = HDR_OK ? gl.RGBA16F : gl.RGBA8;
  const hdrT = HDR_OK ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
  const sceneColor = texture2D(w, h, hdrI, gl.RGBA, hdrT);
  const sceneDepth = texture2D(w, h, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  const sceneFBO = framebuffer(sceneColor, sceneDepth);
  const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1);
  const qw = Math.max(1, w >> 2), qh = Math.max(1, h >> 2);
  const rw = QCFG.reflection ? qw : 1, rh = QCFG.reflection ? qh : 1;
  const reflTex = texture2D(rw, rh, hdrI, gl.RGBA, hdrT);
  const reflDepth = texture2D(rw, rh, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  const reflFBO = framebuffer(reflTex, reflDepth);
  const ldrTex = texture2D(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const ldrFBO = framebuffer(ldrTex, null);
  // AO runs at quarter res: bilinear upsample + the two blur passes keep it smooth around silhouettes.
  const aoA = texture2D(qw, qh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const aoB = texture2D(qw, qh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const aoAFBO = framebuffer(aoA, null);
  const aoBFBO = framebuffer(aoB, null);
  const bloomA = texture2D(hw, hh, hdrI, gl.RGBA, hdrT);
  const bloomB = texture2D(hw, hh, hdrI, gl.RGBA, hdrT);
  const bw2 = QCFG.bloom2 ? qw : 1, bh2 = QCFG.bloom2 ? qh : 1;
  const bloom2A = texture2D(bw2, bh2, hdrI, gl.RGBA, hdrT);
  const bloom2B = texture2D(bw2, bh2, hdrI, gl.RGBA, hdrT);
  const brightFBO = framebuffer(bloomA, null);
  const blurAFBO = framebuffer(bloomA, null);
  const blurBFBO = framebuffer(bloomB, null);
  const blur2AFBO = framebuffer(bloom2A, null);
  const blur2BFBO = framebuffer(bloom2B, null);
  renderTargets = { w, h, hw, hh, qw, qh, sceneColor, sceneDepth, sceneFBO, reflTex, reflDepth, reflFBO, ldrTex, ldrFBO, aoA, aoB, aoAFBO, aoBFBO, bloomA, bloomB, bloom2A, bloom2B, brightFBO, blurAFBO, blurBFBO, blur2AFBO, blur2BFBO };
}

// ---------------------------------------------------------------------------------------------
// Atmosphere, lighting and scene state
// ---------------------------------------------------------------------------------------------
const PRESET_SUN = []; // base sun elevation/azimuth per preset
let sunTime = 7.2;
let sunDir = [0, 0.3, 0.9];
let sunColor = [1, 0.8, 0.6];
let zenith = [0.1, 0.3, 0.65];
let horizon = [0.7, 0.8, 0.9];
let skyAmb = [0.3, 0.4, 0.6];
let groundAmb = [0.15, 0.14, 0.12];
let exposure = 1.0;
let nightFactor = 0.0;

function lerp3(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
function smoothstep(a, b, x) { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); }

function updateAtmosphere() {
  if (!world) return;
  const info = world.info;
  // Blood runtime owns the celestial clock: elevation/azimuth from the preset and time slider.
  wasm.vespera_sun(BigInt(preset), BigInt(seed), sunTime, sunOutPtr, 8);
  const sun = f32view(sunOutPtr, 2);
  const elev = Math.max(0.03, sun[0] * Math.PI / 180);
  const azim = sun[1] * Math.PI / 180;
  sunDir = V3.norm([Math.sin(azim) * Math.cos(elev), Math.sin(elev), Math.cos(azim) * Math.cos(elev)]);
  const ev = Math.sin(elev);
  const day = smoothstep(0.02, 0.38, ev);
  const night = 1 - smoothstep(-0.02, 0.08, ev);
  let dayZen = [0.04, 0.135, 0.40], dayHor = [0.58, 0.70, 0.86];
  let setZen = [0.14, 0.18, 0.40], setHor = [1.02, 0.50, 0.24];
  if (preset === 4) { dayZen = [0.075, 0.15, 0.25]; dayHor = [0.52, 0.64, 0.73]; setZen = [0.15, 0.18, 0.27]; setHor = [0.86, 0.58, 0.38]; }
  if (preset === 1) { dayZen = [0.055, 0.150, 0.37]; dayHor = [0.82, 0.74, 0.62]; setHor = [1.06, 0.52, 0.25]; }
  if (preset === 2) { dayZen = [0.030, 0.150, 0.42]; dayHor = [0.54, 0.74, 0.86]; }
  if (preset === 3) { dayZen = [0.070, 0.165, 0.38]; dayHor = [0.70, 0.78, 0.88]; setHor = [0.96, 0.56, 0.42]; }
  zenith = lerp3(setZen, dayZen, day);
  horizon = lerp3(setHor, dayHor, day);
  if (night > 0) {
    zenith = lerp3(zenith, [0.012, 0.016, 0.04], night);
    horizon = lerp3(horizon, [0.05, 0.06, 0.10], night);
  }
  // Sun colour warms as it lowers.
  const warm = 1 - smoothstep(0.05, 0.34, ev);
  const baseSun = [info[7], info[8], info[9]];
  sunColor = V3.scale(lerp3(lerp3(baseSun, [1.0, 0.5, 0.26], warm * 0.6), [1.0, 0.93, 0.82], smoothstep(0.3, 0.7, ev) * 0.4), info[6] * (0.4 + 0.84 * smoothstep(0.0, 0.45, ev)));
  skyAmb = V3.add(V3.add(V3.scale(zenith, 1.0), V3.scale(horizon, 0.42)), V3.scale(sunColor, 0.06));
  groundAmb = V3.scale(V3.add(V3.scale(info.slice(13, 16), 0.8), [0.05, 0.05, 0.05]), 0.8);
  exposure = 1.02 + night * 0.30;
  nightFactor = night;
  if (audio) audio.setScene(preset, nightFactor, cam.mode);
}

// ---------------------------------------------------------------------------------------------
// Camera and input
// ---------------------------------------------------------------------------------------------
const cam = { pos: [0, 40, 120], yaw: 0, pitch: -0.15, fov: 58 * Math.PI / 180, mode: 'cine', vy: 0, onGround: false };
const keys = {};
let pointerLocked = false;
let cineT = 0;
// Battle-royale control layer: touch joystick / drag-look / action buttons, pointer lock or drag look
// on desktop, crouch + aim handling and a 1P/3P person-view switch (Free Fire / PUBG-style mapping).
const IS_TOUCH = (() => {
  try {
    const q = new URLSearchParams(location.search).get('touch');
    if (q === '1') return true;
    if (q === '0') return false;
  } catch (_) { /* ignore */ }
  return !!(window.matchMedia && (matchMedia('(pointer: coarse)').matches || (matchMedia('(hover: none)').matches && navigator.maxTouchPoints > 0)));
})();
document.body.dataset.touch = IS_TOUCH ? 'on' : 'off';
let viewMode = 'tpp';
try {
  const sv = localStorage.getItem('vespera.view.v1');
  if (sv === 'fpp' || sv === 'tpp') viewMode = sv;
} catch (_) { /* ignore */ }
let crouch = false;
let aimTouch = false, aimMouse = false;
let fireHeld = false;
let jumpPulse = 0;
let coyoteTimer = 0;
let playerGrounded = true, playerMoving = false, playerSprinting = false;
let crouchBlend = 0, guardBlend = 0, landDip = 0, hurtShake = 0, attackKick = 0;
let playerSpeed = 0, playerAnimPhase = 0;
let playerFacingYaw = null;
// Sword swing animation clock: each Blood swing serial starts the full clip, timed to its combo cooldown.
const PLAYER_SWING_CLIPS = [
  { clip: 'Sword_Regular_A', dur: 0.43333334, speed: 1.03 },
  { clip: 'Sword_Regular_B', dur: 0.53333336, speed: 1.13 },
  { clip: 'Sword_Regular_C', dur: 2.0, speed: 2.86 },
];
const playerSwing = { clip: '', speed: 1, remaining: 0 };
let playerSwingSerial = 0;
const moveJoy = { active: false, id: null, x: 0, y: 0, mag: 0 };
const lookPointers = new Map();

function effectiveView() { return viewMode === 'tpp' && charPack ? 'tpp' : 'fpp'; }
function isAiming() { return (aimTouch || aimMouse) && cam.mode === 'walk'; }
function isGuarding() { return (aimTouch || aimMouse) && cam.mode === 'walk'; }
function applyLook(dx, dy, touch = false) {
  if (cam.mode === 'cine') return;
  const base = touch ? 0.0042 : (pointerLocked ? 0.0022 : 0.0030);
  const sens = base;
  cam.yaw -= dx * sens;
  const lim = effectiveView() === 'tpp' ? [-1.02, 0.86] : [-1.45, 1.45];
  cam.pitch = Math.max(lim[0], Math.min(lim[1], cam.pitch - dy * sens));
  if (dx || dy) TUTORIAL_FLAGS.look = true;
}
function readMoveInput() {
  let fwd = ((keys.KeyW || keys.ArrowUp) ? 1 : 0) - ((keys.KeyS || keys.ArrowDown) ? 1 : 0);
  let strafe = ((keys.KeyD || keys.ArrowRight) ? 1 : 0) - ((keys.KeyA || keys.ArrowLeft) ? 1 : 0);
  if (moveJoy.active) { strafe += moveJoy.x; fwd -= moveJoy.y; }
  const len = Math.hypot(fwd, strafe);
  if (len > 1) { fwd /= len; strafe /= len; }
  return {
    fwd, strafe, mag: Math.min(1, len),
    sprint: !!(keys.ShiftLeft || keys.ShiftRight) || (moveJoy.active && moveJoy.mag > 0.92 && !crouch && !isGuarding()),
  };
}
function syncCrouchUI() {
  const el = document.getElementById('btnCrouch');
  if (el) { el.classList.toggle('on', crouch); el.setAttribute('aria-pressed', crouch ? 'true' : 'false'); }
  document.body.classList.toggle('crouched', crouch);
}
function syncAimUI() {
  const on = isAiming();
  const el = document.getElementById('btnAim');
  if (el) { el.classList.toggle('on', aimTouch); el.setAttribute('aria-pressed', aimTouch ? 'true' : 'false'); el.setAttribute('aria-label', 'Guard'); }
  document.body.classList.toggle('aiming', on);
  const gt = document.getElementById('guardTag');
  if (gt) gt.textContent = on ? 'Guarding' : 'Longsword';
}
function syncViewUI() {
  const eff = effectiveView();
  document.body.dataset.view = eff;
  const label = eff === 'tpp' ? 'Camera: over the shoulder' : 'Camera: first person';
  for (const id of ['viewBtn', 'pauseViewBtn']) {
    const el = document.getElementById(id);
    if (el) el.textContent = label;
  }
  const tv = document.getElementById('btnView');
  if (tv) tv.setAttribute('aria-label', eff === 'tpp' ? 'Switch to first person' : 'Switch to over the shoulder');
}
function toggleView() {
  if (!charPack && document.body.dataset.models === 'off') {
    showToast('Only first person is available right now');
    return;
  }
  const next = viewMode === 'tpp' ? 'fpp' : 'tpp';
  viewMode = next;
  try { localStorage.setItem('vespera.view.v1', viewMode); } catch (_) { /* ignore */ }
  const lim = effectiveView() === 'tpp' ? [-1.02, 0.86] : [-1.45, 1.45];
  cam.pitch = Math.max(lim[0], Math.min(lim[1], cam.pitch));
  syncViewUI();
  audio?.ui('click');
}
function resetInputState() {
  crouch = false; aimTouch = false; aimMouse = false; fireHeld = false; jumpPulse = 0;
  moveJoy.active = false; moveJoy.id = null; moveJoy.x = 0; moveJoy.y = 0; moveJoy.mag = 0;
  lookPointers.clear();
  const knob = document.getElementById('joyKnob');
  if (knob) knob.style.transform = 'translate(0px, 0px)';
  document.getElementById('joy')?.classList.remove('active', 'sprint');
  document.getElementById('btnFire')?.classList.remove('on');
  document.getElementById('btnJump')?.classList.remove('on');
  syncCrouchUI(); syncAimUI(); syncViewUI();
}
function updateHintText() {
  const hintEl = document.getElementById('hint');
  if (!hintEl) return;
  if (IS_TOUCH || cam.mode === 'walk') hintEl.textContent = '';
  else if (cam.mode === 'cine') hintEl.textContent = 'Choose Walk or Fly to look around yourself';
  else hintEl.textContent = 'Click the view, then fly with W A S D. Space goes up, Ctrl goes down, Esc frees the mouse';
}
// First-open scenic landing (Alpine Dawn main village at late morning). Ends on any mode/preset/reseed interaction.
let landing = true;
let landingT = 0;
const LANDING_HOUR = 10.4;

// ── Actual game state: lobby, pause and the guided first steps ────────────────────────────────
let inLobby = GAME_UI;
let paused = false;
let pauseOpenedAt = 0;
let panelClosedAt = 0;
const TUTORIAL_KEY = 'vespera.tutorial.v1';
const TUTORIAL_STEPS = [
  { key: 'move', cap: 'W A S D', touch: 'Push the left stick to walk', desktop: 'Walk' },
  { key: 'look', cap: 'Mouse', touch: 'Drag the view to look around', desktop: 'Look around' },
  { key: 'sprint', cap: 'Shift', touch: 'Push the stick to its edge to sprint', desktop: 'Hold while walking to sprint' },
  { key: 'jump', cap: 'Space', touch: 'Tap Jump', desktop: 'Jump' },
  { key: 'fire', cap: 'Left mouse', touch: 'Tap Strike three times for a combo', desktop: 'Strike three times for a combo' },
  { key: 'guard', cap: 'Right mouse', touch: 'Tap Guard to block from the front', desktop: 'Hold to block from the front' },
  { key: 'slay', cap: 'Left mouse', touch: 'Follow the red arrow and bring down a raider', desktop: 'Follow the red arrow and bring down a raider' },
];
const TUTORIAL_FLAGS = { move: false, look: false, sprint: false, jump: false, fire: false, guard: false, slay: false };
let tutorialDone = false;
try { tutorialDone = localStorage.getItem(TUTORIAL_KEY) === 'done'; } catch (_) { /* ignore */ }
let tutorialActive = false, tutorialIdx = 0, tutorialLastCheck = 0;
const PRESET_TAGS = ['Alpine village at first light', 'Sun-baked dunes and bazaar', 'Tidal coves and sea cliffs', 'Frozen keep under snow peaks', 'Mist-wrapped swamp shrine'];

function terrainAt(x, z) {
  return sampleHeight(world.heights, x, z, world.info[0]);
}

function groundAt(x, z) {
  const h = terrainAt(x, z);
  // Wading floor sits 0.4 m below the water surface; Blood player_step uses the same floor.
  return Math.max(h, world.info[1] - 0.40);
}

// ---------------------------------------------------------------------------------------------
// Visibility: terrain-horizon occlusion culling (conservative) + LOD hysteresis
// ---------------------------------------------------------------------------------------------
// A 64-bin angular horizon map is built from radial heightfield samples in distance rings.
// A chunk/prop is only culled when the MINIMUM horizon over its whole azimuth span (plus a
// safety margin) sits above its highest point, and only using occluders strictly closer than
// its nearest edge. Anything uncertain stays visible.
const HORIZON_AZ = 64;
const HORIZON_DA = (Math.PI * 2) / HORIZON_AZ;
const HORIZON_EDGES = [10, 22, 42, 72, 118, 185, 290, 440, 660];
const HORIZON_RINGS = HORIZON_EDGES.length - 1;
const HORIZON_ROC = new Float32Array(HORIZON_AZ);
const HORIZON_ROS = new Float32Array(HORIZON_AZ);
for (let i = 0; i < HORIZON_AZ; i++) {
  const a = (i + 0.5) * HORIZON_DA;
  HORIZON_ROC[i] = Math.cos(a); HORIZON_ROS[i] = Math.sin(a);
}
const horizonRing = new Float32Array(HORIZON_RINGS * HORIZON_AZ);
const horizonNear = new Float32Array(HORIZON_EDGES.length * HORIZON_AZ);
let horizonReady = false;
let horizonValid = false;
const horizonEye = [1e9, 1e9, 1e9];

function updateHorizon(eye) {
  horizonReady = false;
  const wl = world.info[1], half = world.info[0] * 0.5;
  if (eye[1] < wl - 1) return;
  horizonRing.fill(-1e9);
  for (let r = 0; r < HORIZON_RINGS; r++) {
    const d0 = HORIZON_EDGES[r], d1 = HORIZON_EDGES[r + 1];
    for (let sI = 0; sI < 3; sI++) {
      const dist = d0 + (d1 - d0) * (sI === 0 ? 0.22 : sI === 1 ? 0.5 : 0.78);
      const base = r * HORIZON_AZ;
      for (let az = 0; az < HORIZON_AZ; az++) {
        const x = eye[0] + HORIZON_ROC[az] * dist;
        const z = eye[2] + HORIZON_ROS[az] * dist;
        if (x < -half || x > half || z < -half || z > half) continue;
        const h = terrainAt(x, z);
        if (h <= wl) continue;
        const t = (h - eye[1]) / dist;
        const k = base + az;
        if (t > horizonRing[k]) horizonRing[k] = t;
      }
    }
  }
  // horizonNear[b][az] = max elevation from rings strictly closer than HORIZON_EDGES[b].
  for (let b = 0; b < HORIZON_EDGES.length; b++) {
    for (let az = 0; az < HORIZON_AZ; az++) {
      let m = -1e9;
      for (let r = 0; r < b; r++) {
        const v = horizonRing[r * HORIZON_AZ + az];
        if (v > m) m = v;
      }
      horizonNear[b * HORIZON_AZ + az] = m;
    }
  }
  horizonReady = true;
  horizonValid = true;
  horizonEye[0] = eye[0]; horizonEye[1] = eye[1]; horizonEye[2] = eye[2];
}
function horizonBucket(d) {
  for (let b = HORIZON_EDGES.length - 1; b >= 0; b--) if (d >= HORIZON_EDGES[b]) return b;
  return -1;
}
function horizonMin(b, aMin, aMax) {
  // One extra azimuth bin of slack on each side keeps the test conservative.
  const i0 = Math.floor((aMin - HORIZON_DA) / HORIZON_DA);
  const i1 = Math.ceil((aMax + HORIZON_DA) / HORIZON_DA);
  if (i1 - i0 > HORIZON_AZ) return -1e9;
  const row = b * HORIZON_AZ;
  let m = Infinity;
  for (let i = i0; i <= i1; i++) {
    const idx = ((i % HORIZON_AZ) + HORIZON_AZ) % HORIZON_AZ;
    const v = horizonNear[row + idx];
    if (v < m) m = v;
  }
  return m;
}
function occludedChunk(ch, eye) {
  if (!horizonReady) return false;
  const dx = Math.max(ch.x0 - eye[0], 0, eye[0] - ch.x1);
  const dz = Math.max(ch.z0 - eye[2], 0, eye[2] - ch.z1);
  const dNear = Math.hypot(dx, dz);
  const b = horizonBucket(dNear);
  if (b <= 0) return false;
  const tanTop = (ch.maxY - eye[1]) / Math.max(dNear, 0.5);
  const cx = (ch.x0 + ch.x1) * 0.5 - eye[0], cz = (ch.z0 + ch.z1) * 0.5 - eye[2];
  const a0 = Math.atan2(cz, cx);
  let aMin = Infinity, aMax = -Infinity;
  for (let i = 0; i < 4; i++) {
    const px = (i & 1 ? ch.x1 : ch.x0) - eye[0], pz = (i & 2 ? ch.z1 : ch.z0) - eye[2];
    let a = Math.atan2(pz, px) - a0;
    while (a > Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;
    if (a < aMin) aMin = a; if (a > aMax) aMax = a;
  }
  if (aMax - aMin > Math.PI * 0.9) return false;
  const hMin = horizonMin(b, a0 + aMin, a0 + aMax);
  if (hMin < 0.03) return false; // only ridges rising above eye level occlude
  return hMin * 0.92 - 0.02 > tanTop;
}
function occludedProp(x, topY, z, r, eye) {
  if (!horizonReady) return false;
  const dx = x - eye[0], dz = z - eye[2];
  const d = Math.hypot(dx, dz);
  const dNear = d - r;
  const b = horizonBucket(dNear);
  if (b <= 0) return false;
  const tanTop = (topY - eye[1]) / Math.max(dNear, 0.5);
  const a = Math.atan2(dz, dx);
  const halfW = Math.atan2(r, Math.max(dNear, 0.5));
  const hMin = horizonMin(b, a - halfW, a + halfW);
  if (hMin < 0.03) return false;
  return hMin * 0.92 - 0.02 > tanTop;
}

function releasePointerLock() {
  if (document.pointerLockElement === canvas) { try { document.exitPointerLock?.(); } catch (_) { /* ignore */ } }
}
canvas.addEventListener('click', () => {
  if (IS_TOUCH) return;
  if (cam.mode !== 'cine' && !pointerLocked) {
    try { const pl = canvas.requestPointerLock?.(); if (pl && pl.catch) pl.catch(() => {}); } catch (_) { /* drag look fallback */ }
  }
});
document.addEventListener('pointerlockchange', () => {
  pointerLocked = document.pointerLockElement === canvas;
  if (!pointerLocked) fireHeld = false;
  updateHintText();
});
document.addEventListener('pointerlockerror', () => {
  // Drag-look fallback stays usable when the browser denies pointer lock.
  pointerLocked = false;
  updateHintText();
});
canvas.addEventListener('pointerdown', (e) => {
  if (cam.mode === 'cine') return;
  if (e.pointerType === 'mouse') {
    // Clicking the world returns focus from HUD controls (so Space/keys act in the game again).
    if (document.activeElement && document.activeElement.tagName === 'BUTTON') document.activeElement.blur();
    if (pointerLocked || e.button !== 0) return;
    lookPointers.set(e.pointerId, { x: e.clientX, y: e.clientY, mouse: true });
  } else {
    if (lookPointers.size >= 1) return;
    lookPointers.set(e.pointerId, { x: e.clientX, y: e.clientY, mouse: false });
  }
  try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
});
canvas.addEventListener('pointermove', (e) => {
  const lp = lookPointers.get(e.pointerId);
  if (!lp) return;
  const dx = e.clientX - lp.x, dy = e.clientY - lp.y;
  lp.x = e.clientX; lp.y = e.clientY;
  if (dx || dy) applyLook(dx, dy, !lp.mouse);
});
const endLook = (e) => { lookPointers.delete(e.pointerId); };
canvas.addEventListener('pointerup', endLook);
canvas.addEventListener('pointercancel', endLook);
canvas.addEventListener('lostpointercapture', endLook);
document.addEventListener('mousemove', (e) => {
  if (!pointerLocked) return;
  applyLook(e.movementX, e.movementY, false);
});
function isTypingTarget(t) {
  return !!(t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable));
}
function clearHeldInput() {
  for (const k in keys) keys[k] = false;
  fireHeld = false; aimMouse = false; jumpPulse = 0;
  moveJoy.active = false; moveJoy.id = null; moveJoy.x = 0; moveJoy.y = 0; moveJoy.mag = 0;
  lookPointers.clear();
  const knob = document.getElementById('joyKnob');
  if (knob) knob.style.transform = 'translate(0px, 0px)';
  document.getElementById('joy')?.classList.remove('active', 'sprint');
  document.getElementById('btnFire')?.classList.remove('on');
  document.getElementById('btnJump')?.classList.remove('on');
  syncAimUI();
}
window.addEventListener('keydown', (e) => {
  if (isTypingTarget(e.target)) return;
  // Space/Enter on a focused HUD button activates that button instead of jumping/firing.
  if (e.target && e.target.tagName === 'BUTTON' && (e.code === 'Space' || e.code === 'Enter')) return;
  if (cam.mode !== 'cine' && (e.code === 'Space' || e.code.startsWith('Arrow'))) e.preventDefault();
  keys[e.code] = true;
});
window.addEventListener('keyup', (e) => { keys[e.code] = false; });
window.addEventListener('blur', () => {
  for (const k in keys) keys[k] = false;
  fireHeld = false; aimMouse = false; jumpPulse = 0;
  if (moveJoy.active) { clearHeldInput(); }
  syncAimUI();
});
// iOS Safari: stop rubber-band scrolling, pinch-zoom and double-tap zoom while playing. HUD bar,
// settings/controls panels and range sliders opt out so they can still be scrolled/dragged.
document.addEventListener('touchmove', (e) => {
  if (!e.cancelable) return;
  const t = e.target;
  if (t && t.closest && t.closest('.bar, .settings, input[type=range]')) return;
  e.preventDefault();
}, { passive: false });
document.addEventListener('gesturestart', (e) => e.preventDefault());
document.addEventListener('dblclick', (e) => { if (e.cancelable) e.preventDefault(); });
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') {
    clearHeldInput();
    releasePointerLock();
  } else {
    last = performance.now(); fpsAcc = 0; fpsN = 0; simAcc = 0;
  }
});

// Keep the camera above terrain/water and out of solid props. Fly mode treats the camera as a
// sphere that slides around buildings, trunks and rocks and lands on roofs instead of clipping inside.
function resolveCamera(pos, radius, collideObjects = true) {
  const info = world.info, half = info[0] * 0.5 - 2;
  if (!Number.isFinite(pos[0]) || !Number.isFinite(pos[1]) || !Number.isFinite(pos[2])) pos.splice(0, 3, 0, groundAt(0, 0) + 24, 0);
  if (collideObjects) {
    pos[0] = Math.max(-half, Math.min(half, pos[0]));
    pos[2] = Math.max(-half, Math.min(half, pos[2]));
  }
  const floor = Math.max(groundAt(pos[0], pos[2]), info[1] + 0.05) + Math.min(radius, 0.55) + 0.20;
  if (pos[1] < floor) pos[1] = floor;
  if (!collideObjects || !scene || !scene.colliders) return;
  for (let iter = 0; iter < 3; iter++) {
    let touched = false;
    for (const c of scene.colliders) {
      const top = c.top || 4.0;
      if (pos[1] >= top + radius) continue;
      const dx = pos[0] - c.x, dz = pos[2] - c.z;
      if (c.t === 0) {
        const rr = c.r + radius, d2 = dx * dx + dz * dz;
        if (d2 >= rr * rr) continue;
        if (pos[1] > top - 0.30) { pos[1] = top + radius; }
        else {
          const d = Math.sqrt(d2);
          if (d > 1e-4) { const k = (rr - d) / d; pos[0] += dx * k; pos[2] += dz * k; }
          else { pos[0] += rr; }
        }
        touched = true;
      } else {
        const ex0 = c.hx + radius, ez0 = c.hz + radius;
        if (dx * dx + dz * dz > (ex0 + ez0 + 1.5) ** 2) continue;
        const co = Math.cos(c.rot), si = Math.sin(c.rot);
        let lx = dx * co + dz * si, lz = -dx * si + dz * co;
        if (Math.abs(lx) >= ex0 || Math.abs(lz) >= ez0) continue;
        const penX = ex0 - Math.abs(lx), penZ = ez0 - Math.abs(lz), penY = top + radius - pos[1];
        if (penY < Math.min(penX, penZ) * 0.85) {
          pos[1] = top + radius;
        } else if (penX < penZ) {
          lx += (lx >= 0 ? 1 : -1) * penX;
          pos[0] = c.x + lx * co - lz * si; pos[2] = c.z + lx * si + lz * co;
        } else {
          lz += (lz >= 0 ? 1 : -1) * penZ;
          pos[0] = c.x + lx * co - lz * si; pos[2] = c.z + lx * si + lz * co;
        }
        touched = true;
      }
    }
    if (!touched) break;
    const f2 = Math.max(groundAt(pos[0], pos[2]), info[1] + 0.05) + 0.35;
    if (pos[1] < f2) pos[1] = f2;
  }
}

// Choose a clear plaza-adjacent walk spawn that is not inside a house, well, tree or lamp and
// leaves room behind the player for the third-person shoulder camera.
function pickWalkSpawn(sx, sz) {
  if (!scene || !scene.colliders) {
    const r = resolveCollisions(sx + 4.0, sz + 0.4);
    return r;
  }
  let fallback = null, fallbackScore = -1;
  for (const rad of [6.4, 7.6, 5.4, 8.8, 4.8, 6.0]) {
    for (let k = 0; k < 24; k++) {
      const a = k * Math.PI * 2 / 24 + 0.2;
      const x = sx + Math.cos(a) * rad, z = sz + Math.sin(a) * rad;
      const r = resolveCollisions(x, z);
      if (Math.hypot(r[0] - x, r[1] - z) > 0.3) continue;
      if (Math.hypot(r[0] - sx, r[1] - sz) < 2.4) continue;
      const gy0 = groundAt(r[0], r[1]);
      if (gy0 <= world.info[1] + 0.6) continue;
      // Player needs open space around them (not squeezed between a house and the well).
      let open = 0;
      for (let d = 0; d < 4; d++) {
        const da = d * Math.PI * 0.5;
        const px = r[0] + Math.cos(da) * 1.35, pz = r[1] + Math.sin(da) * 1.35;
        if (!tppCameraBlocked([px, Math.max(gy0 + 1.0, groundAt(px, pz) + 1.0), pz], 0.3)) open++;
      }
      if (open < 3) continue;
      const yaw = Math.atan2(-(sx - r[0]), -(sz - r[1]));
      const bx = Math.sin(yaw), bz = Math.cos(yaw);       // behind the player
      const rx = Math.cos(yaw), rz = -Math.sin(yaw);      // shoulder direction
      let clear = true;
      const gy = gy0 + 1.35;
      // Behind path for the TPP orbit camera.
      for (let i = 1; i <= 9; i++) {
        const t = 4.8 * i / 9;
        const px = r[0] + bx * t, pz = r[1] + bz * t;
        if (tppCameraBlocked([px, Math.max(gy, groundAt(px, pz) + 1.2), pz], 0.32)) { clear = false; break; }
      }
      // Right-shoulder offset at normal and aimed camera distances.
      if (clear) {
        for (const [bd, sh] of [[2.15, 0.70], [3.55, 0.56], [3.55, 1.15], [3.2, 2.0], [2.4, 2.6], [3.2, -1.4]]) {
          const px = r[0] + bx * bd + rx * sh, pz = r[1] + bz * bd + rz * sh;
          if (tppCameraBlocked([px, Math.max(gy, groundAt(px, pz) + 1.2), pz], 0.34)) { clear = false; break; }
        }
      }
      if (!clear) {
        const sc = open;
        if (sc > fallbackScore) { fallbackScore = sc; fallback = r; }
        continue;
      }
      return r;
    }
  }
  return fallback || resolveCollisions(sx + 4.0, sz + 0.4);
}

function tppCameraBlocked(p, r) {
  const gy = Math.max(groundAt(p[0], p[2]), world.info[1] + 0.05);
  if (p[1] < gy + r + 0.12) return true;
  const half = world.info[0] * 0.5 - 1;
  if (Math.abs(p[0]) > half || Math.abs(p[2]) > half) return true;
  if (!scene || !scene.colliders) return false;
  for (const c of collidersNear(p[0], p[2])) {
    if (p[1] >= (c.top || 4.0) + r) continue;
    const dx = p[0] - c.x, dz = p[2] - c.z;
    if (c.t === 0) {
      const rr = c.r + r;
      if (dx * dx + dz * dz < rr * rr) return true;
    } else {
      const ex = c.hx + r, ez = c.hz + r;
      if (dx * dx + dz * dz > (ex + ez + 2.0) ** 2) continue;
      const co = Math.cos(c.rot), si = Math.sin(c.rot);
      const lx = dx * co + dz * si, lz = -dx * si + dz * co;
      if (Math.abs(lx) < ex && Math.abs(lz) < ez) return true;
    }
  }
  return false;
}
// Walls, rocks and terrain between the camera and a point hide the labels anchored there.
function sightBlocked(from, x, y, z) {
  const dx = x - from[0], dy = y - from[1], dz = z - from[2];
  const len = Math.hypot(dx, dy, dz);
  const p = [0, 0, 0];
  for (let d = 0.5; d < len - 0.6; d += 0.4) {
    const t = d / len;
    p[0] = from[0] + dx * t; p[1] = from[1] + dy * t; p[2] = from[2] + dz * t;
    if (p[1] < groundAt(p[0], p[2]) || tppCameraBlocked(p, 0.05)) return true;
  }
  return false;
}

function resolveTppCamera(pivot, desired) {
  let best = desired;
  for (let i = 0; i <= 16; i++) {
    const t = 1 - (i / 16) * 0.84;
    const p = [
      pivot[0] + (desired[0] - pivot[0]) * t,
      pivot[1] + (desired[1] - pivot[1]) * t,
      pivot[2] + (desired[2] - pivot[2]) * t,
    ];
    best = p;
    if (!tppCameraBlocked(p, 0.28)) break;
  }
  const floor = Math.max(groundAt(best[0], best[2]), world.info[1] + 0.05) + 0.36;
  if (best[1] < floor) best[1] = floor;
  // Backed against a wall: rise over the shoulder, and drop the avatar once it would fill the view.
  let gap = Math.hypot(best[0] - pivot[0], best[1] - pivot[1], best[2] - pivot[2]);
  if (gap < 1.7) {
    const lifted = [best[0], best[1] + Math.min(0.45, (1.7 - gap) * 0.45), best[2]];
    if (!tppCameraBlocked(lifted, 0.2)) best = lifted;
    gap = Math.hypot(best[0] - pivot[0], best[1] - pivot[1], best[2] - pivot[2]);
  }
  avatarHidden = gap < (avatarHidden ? 1.2 : 1.05);
  return best;
}
let avatarHidden = false;

function updateCamera(dt) {
  const effView = effectiveView();
  guardBlend += ((isGuarding() ? 1 : 0) - guardBlend) * Math.min(1, dt * 14);
  landDip += (0 - landDip) * Math.min(1, dt * 9);
  hurtShake *= Math.exp(-dt * 8);
  attackKick *= Math.exp(-dt * 9);
  const baseFov = 58 * Math.PI / 180;
  let targetFov = baseFov;
  if (cam.mode === 'walk') {
    if (isGuarding()) targetFov = 55 * Math.PI / 180;
    else if (effView === 'tpp' && playerSprinting && playerMoving) targetFov = 61 * Math.PI / 180;
    const lim = effView === 'tpp' ? [-1.02, 0.86] : [-1.45, 1.45];
    cam.pitch = Math.max(lim[0], Math.min(lim[1], cam.pitch));
  }
  cam.fov += (targetFov - cam.fov) * Math.min(1, dt * 12);
  if (cam.mode === 'cine') {
    cineT += dt;
    if (landing && world) {
      // Curated low coastal-village vista with a gentle breathing drift for the first open.
      landingT += dt;
      const st = world.sites, sx = st[0], sz = st[1];
      const t = landingT * 0.04;
      const ang = 0.70 + Math.sin(t) * 0.12;
      const rad = 78 + Math.sin(t * 0.7 + 1.2) * 3;
      const cx = sx + Math.cos(ang) * rad, cz = sz + Math.sin(ang) * rad;
      const siteH = terrainAt(sx, sz);
      // Anchor altitude to the village terrace (not the drifting terrain under the camera) so the vista stays framed.
      const y = Math.max(terrainAt(cx, cz) + 8, siteH + 16, world.info[1] + 24, 24) + Math.sin(t * 0.8) * 0.8;
      cam.pos = [cx, y, cz];
      const target = [sx, siteH + 6, sz];
      const dir = V3.norm(V3.sub(target, cam.pos));
      cam.yaw = Math.atan2(-dir[0], -dir[2]);
      cam.pitch = Math.asin(Math.max(-1, Math.min(1, dir[1])));
      resolveCamera(cam.pos, 0.8, false);
      return;
    }
    const t = cineT * 0.022;
    const pk = scene.peak;
    const radius = 400 + Math.sin(t * 0.5) * 55;
    const sway = Math.sin(t * 2.3) * 0.5, drift = Math.cos(t * 1.1) * 0.35;
    const cx = pk.x + Math.cos(t) * radius + sway, cz = pk.z + Math.sin(t) * radius + drift;
    const y = Math.max(terrainAt(cx, cz) + 32, world.info[1] + 24, pk.h * 0.31) + Math.sin(t * 1.1) * 5 + Math.sin(t * 2.7) * 0.4;
    cam.pos = [cx, y, cz];
    const target = [pk.x + Math.sin(t * 1.7) * 1.5, Math.max(pk.h * 0.45, world.info[1] + 10), pk.z + Math.cos(t * 1.3) * 1.5];
    const dir = V3.norm(V3.sub(target, cam.pos));
    cam.yaw = Math.atan2(-dir[0], -dir[2]);
    cam.pitch = Math.asin(Math.max(-1, Math.min(1, dir[1])));
    resolveCamera(cam.pos, 0.8, false);
  } else {
    const fwd = [-Math.sin(cam.yaw) * Math.cos(cam.pitch), Math.sin(cam.pitch), -Math.cos(cam.yaw) * Math.cos(cam.pitch)];
    const flatFwd = V3.norm([fwd[0], 0, fwd[2]]);
    const right = V3.norm(V3.cross(flatFwd, [0, 1, 0]));
    const move = readMoveInput();
    const mx = flatFwd[0] * move.fwd + right[0] * move.strafe;
    const mz = flatFwd[2] * move.fwd + right[2] * move.strafe;
    if (cam.mode === 'walk') {
      crouchBlend += ((crouch ? 1 : 0) - crouchBlend) * Math.min(1, dt * 10);
      // Smooth render interpolation between fixed 60 Hz Blood physics states.
      const a = Math.min(1, simAcc / SIM_DT);
      const rx = playerPrev[0] + (playerCur[0] - playerPrev[0]) * a;
      const ry = playerPrev[1] + (playerCur[1] - playerPrev[1]) * a;
      const rz = playerPrev[2] + (playerCur[2] - playerPrev[2]) * a;
      const eyeH = 1.70 - 0.58 * crouchBlend;
      const sprintBob = playerSprinting ? 1.5 : 1.0;
      if (effView === 'tpp') {
        // Shoulder camera: orbits the player, bobs with stride, shortens during a swing and on walls.
        const bobY = Math.sin(viewBob * 1.15) * 0.016 * viewMove * sprintBob - landDip * 0.55;
        const pivot = [rx, ry + eyeH * 0.93 + 0.02 + bobY, rz];
        const aspect = canvas.width / Math.max(1, canvas.height);
        const narrow = Math.min(1.35, Math.max(1, 0.95 / Math.max(0.45, aspect)));
        const dist = 3.55 * narrow - 0.10 * attackKick;
        const shoulder = 0.56 * Math.min(1.15, narrow);
        const desired = [
          pivot[0] - fwd[0] * dist + right[0] * shoulder,
          pivot[1] - fwd[1] * dist + 0.10 - landDip * 0.35,
          pivot[2] - fwd[2] * dist + right[2] * shoulder,
        ];
        const cp = resolveTppCamera(pivot, desired);
        cam.pos[0] = cp[0]; cam.pos[1] = cp[1]; cam.pos[2] = cp[2];
      } else {
        const bobY = Math.sin(viewBob * 1.15) * 0.024 * viewMove * sprintBob - landDip;
        cam.pos = [rx, ry + eyeH + bobY, rz];
        const floor = Math.max(groundAt(cam.pos[0], cam.pos[2]), world.info[1] + 0.1) + Math.min(0.92, eyeH - 0.25);
        cam.pos[1] = Math.max(cam.pos[1], floor);
      }
      if (hurtShake > 0.001) {
        const tShake = performance.now() * 0.04;
        cam.pos[1] += Math.sin(tShake) * hurtShake * 0.045;
        cam.pos[0] += Math.cos(tShake * 0.83) * hurtShake * 0.025;
      }
    } else { // fly
      const speed = move.sprint ? 75 : 22;
      cam.pos[0] += mx * speed * dt;
      cam.pos[2] += mz * speed * dt;
      if (keys.Space) cam.pos[1] += speed * dt;
      if (keys.ControlLeft || keys.ControlRight || keys.KeyC) cam.pos[1] -= speed * dt;
      if (keys.KeyW) cam.pos[1] += fwd[1] * speed * dt * 0.6;
      if (keys.KeyS) cam.pos[1] -= fwd[1] * speed * dt * 0.6;
      resolveCamera(cam.pos, 0.55, true);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Render
// ---------------------------------------------------------------------------------------------
let shadowVP = new Float32Array(16);
let shadowFocus = [0, 0, 0];
let shadowCached = false, lastShadowVP = null, lastShadowSun = null;
const lightRight = [1, 0, 0], lightUp = [0, 1, 0];

function computeShadow(camPos) {
  // Focus the shadow frustum ahead of the camera, snapped to texels to stop shimmer.
  const look = cam.mode === 'cine' ? (landing ? { x: world.sites[0], z: world.sites[1] } : scene.peak) : null;
  let fx = cam.mode === 'cine' ? (cam.pos[0] * 0.3 + look.x * 0.7) : camPos[0] - Math.sin(cam.yaw) * 70;
  let fz = cam.mode === 'cine' ? (cam.pos[2] * 0.3 + look.z * 0.7) : camPos[2] - Math.cos(cam.yaw) * 70;
  fx = Math.max(-230, Math.min(230, fx));
  fz = Math.max(-230, Math.min(230, fz));
  // Quantize the focus to an 8 m (walk/fly) or 12 m (cinematic) grid: the texel-snapped light matrix then stays
  // identical while moving/turning inside a cell, so the cached shadow depth pass is actually skipped at runtime.
  const focusCell = cam.mode === 'cine' ? 12 : 8;
  fx = Math.round(fx / focusCell) * focusCell;
  fz = Math.round(fz / focusCell) * focusCell;
  const fy = terrainAt(fx, fz);
  const R = 115;
  const eye = [fx + sunDir[0] * 220, fy + sunDir[1] * 220 + 30, fz + sunDir[2] * 220];
  const view = M4.lookAt(eye, [fx, fy, fz], Math.abs(sunDir[1]) > 0.98 ? [0, 0, 1] : [0, 1, 0]);
  // Snap light-space translation to texel grid.
  const texel = (2 * R) / SHADOW_SIZE;
  view[12] = Math.round(view[12] / texel) * texel;
  view[13] = Math.round(view[13] / texel) * texel;
  const proj = M4.ortho(-R, R, -R, R, 1, 520);
  shadowVP = M4.mul(proj, view);
  shadowFocus = [fx, fy, fz];
}

function setAtmosphereUniforms(u) {
  if (u.uSunDir) gl.uniform3fv(u.uSunDir, sunDir);
  if (u.uSunColor) gl.uniform3fv(u.uSunColor, sunColor);
  if (u.uZenith) gl.uniform3fv(u.uZenith, zenith);
  if (u.uHorizon) gl.uniform3fv(u.uHorizon, horizon);
  if (u.uClouds) gl.uniform1f(u.uClouds, world.info[12]);
  if (u.uTime) gl.uniform1f(u.uTime, shaderTime);
  if (u.uSkyAmb) gl.uniform3fv(u.uSkyAmb, skyAmb);
  if (u.uGroundAmb) gl.uniform3fv(u.uGroundAmb, groundAmb);
  if (u.uCamPos) gl.uniform3fv(u.uCamPos, cam.pos);
  if (u.uExposure) gl.uniform1f(u.uExposure, exposure);
}

let lampPosArr = new Float32Array(6), lampColArr = new Float32Array(6);
function setLampUniforms(u, glow) {
  if (!u.uLampPos && !u.uLampCol) return;
  let count = 0;
  if (scene && scene.lamps && glow > 0.015) {
    const near = [];
    for (const l of scene.lamps) {
      const d2 = (l.x - cam.pos[0]) ** 2 + (l.y - cam.pos[1]) ** 2 + (l.z - cam.pos[2]) ** 2;
      if (d2 < 3600) near.push([d2, l]);
    }
    near.sort((a, b) => a[0] - b[0]);
    const n = Math.min(2, near.length);
    for (let i = 0; i < n; i++) {
      const l = near[i][1];
      lampPosArr[i * 3] = l.x; lampPosArr[i * 3 + 1] = l.y; lampPosArr[i * 3 + 2] = l.z;
      const k = l.i * glow;
      lampColArr[i * 3] = 6.6 * k; lampColArr[i * 3 + 1] = 3.9 * k; lampColArr[i * 3 + 2] = 1.7 * k;
      count++;
    }
  }
  if (u.uLampPos) gl.uniform3fv(u.uLampPos, lampPosArr);
  if (u.uLampCol) gl.uniform3fv(u.uLampCol, lampColArr);
  if (u.uLampCount) gl.uniform1f(u.uLampCount, count);
}

let scene = null;

function matVec4(m, v) {
  return [
    m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
    m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
    m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
    m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
  ];
}

function render(time) {
  shaderTime = time / 1000;
  if (timerExt && !gpuQuery && !gpuPending) { gpuQuery = gl.createQuery(); gl.beginQuery(timerExt.TIME_ELAPSED_EXT, gpuQuery); }
  statDraws = 0; statTris = 0; statCulled = 0;
  const w = renderTargets.w, h = renderTargets.h;
  const aspect = w / h;
  const proj = M4.perspective(cam.fov, aspect, 0.3, 30000);
  const fwd = [-Math.sin(cam.yaw) * Math.cos(cam.pitch), Math.sin(cam.pitch), -Math.cos(cam.yaw) * Math.cos(cam.pitch)];
  const target = V3.add(cam.pos, fwd);
  const view = M4.lookAt(cam.pos, target, [0, 1, 0]);
  const viewProj = M4.mul(proj, view);
  const info = world.info;
  const size = info[0];
  const right = V3.norm(V3.cross(fwd, [0, 1, 0]));
  const up = V3.cross(right, fwd);
  const tanHalf = Math.tan(cam.fov / 2);
  // Lamps, lit windows and halos wake up as the sun drops toward the ridge.
  const propGlow = Math.max(nightFactor, smoothstep(0.45, 0.08, sunDir[1]));
  const duneOn = preset === 1 ? 1.0 : 0.0;
  const swampOn = preset === 4 ? 1.0 : 0.0;

  computeShadow(cam.pos);
  const occMain = occEnabled && !location.search.includes('nocull');
  if (occMain) {
    // The horizon map only depends on eye position; rebuild only after moving >1.5 m horizontally or 1 m vertically.
    const hdx = cam.pos[0] - horizonEye[0], hdy = cam.pos[1] - horizonEye[1], hdz = cam.pos[2] - horizonEye[2];
    if (!horizonValid || hdx * hdx + hdz * hdz > 2.25 || hdy * hdy > 1.0) updateHorizon(cam.pos);
  }

  const drawSky = (f, r, u, asp, eye) => {
    gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
    gl.useProgram(progSky.p);
    setAtmosphereUniforms(progSky.u);
    gl.uniform3fv(progSky.u.uCamPos, eye);
    gl.uniform3fv(progSky.u.uFwd, f);
    gl.uniform3fv(progSky.u.uRight, r);
    gl.uniform3fv(progSky.u.uUp, u);
    gl.uniform1f(progSky.u.uTanHalf, tanHalf);
    gl.uniform1f(progSky.u.uAspect, asp);
    gl.uniform1f(progSky.u.uExposure, 1.0);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, cloudTex);
    gl.uniform1i(progSky.u.uCloudTex, 0);
    gl.bindVertexArray(emptyVAO);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
  };

  const drawTerrain = (vp, eye, shadowPass, reflPass, cullPlanes) => {
    gl.useProgram(shadowPass ? progDepthTerrain.p : progTerrain.p);
    if (shadowPass) {
      gl.uniformMatrix4fv(progDepthTerrain.u.uLightVP, false, vp);
    } else {
      setAtmosphereUniforms(progTerrain.u);
      setLampUniforms(progTerrain.u, propGlow);
      gl.uniformMatrix4fv(progTerrain.u.uViewProj, false, vp);
      gl.uniformMatrix4fv(progTerrain.u.uLightVP, false, shadowVP);
      gl.uniform3fv(progTerrain.u.uGrass, info.slice(13, 16));
      gl.uniform3fv(progTerrain.u.uRock, info.slice(16, 19));
      gl.uniform3fv(progTerrain.u.uSand, info.slice(19, 22));
      gl.uniform3fv(progTerrain.u.uSnow, info.slice(22, 25));
      gl.uniform3fv(progTerrain.u.uWaterCol, info.slice(25, 28));
      gl.uniform1f(progTerrain.u.uWaterLevel, info[1]);
      gl.uniform1f(progTerrain.u.uSnowLine, info[2]);
      gl.uniform1f(progTerrain.u.uRockSlope, info[3]);
      gl.uniform1f(progTerrain.u.uSize, size);
      gl.uniform1f(progTerrain.u.uFogDensity, info[10]);
      gl.uniform1f(progTerrain.u.uFogHeight, info[11]);
      gl.uniform1f(progTerrain.u.uReflPass, reflPass ? 1.0 : 0.0);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, shadowTex);
      gl.uniform1i(progTerrain.u.uShadow, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, heightTex);
      gl.uniform1i(progTerrain.u.uHeightTex, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, detailTex);
      gl.uniform1i(progTerrain.u.uDetail, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, patternTex[0]);
      gl.uniform1i(progTerrain.u.uMeadowTex, 3);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, patternTex[1]);
      gl.uniform1i(progTerrain.u.uRockTex, 4);
      gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, cloudTex);
      gl.uniform1i(progTerrain.u.uCloudTex, 5);
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, roadTex);
      gl.uniform1i(progTerrain.u.uRoadTex, 6);
      gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D_ARRAY, activeTex().albedo);
      gl.uniform1i(progTerrain.u.uAlbArr, 7);
      gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D_ARRAY, activeTex().mat);
      gl.uniform1i(progTerrain.u.uMatArr, 8);
      gl.uniform1f(progTerrain.u.uTexOn, texPack ? 1.0 : 0.0);
      gl.uniform1f(progTerrain.u.uStyle, duneOn);
      gl.uniform1f(progTerrain.u.uSwamp, swampOn);
    }
    const planes = cullPlanes || frustumPlanes(vp);
    const mainView = !shadowPass && !reflPass;
    const gCounts = [[], [], []], gOffsets = [[], [], []], gDist = [[], [], []];
    for (const ch of scene.terrain.chunks) {
      if (!location.search.includes('nocull') && !sphereVisible(planes, ch.center, ch.radius)) continue;
      // Fully submerged seabed chunks are hidden by opaque deep water (and clipped from reflections).
      if (ch.maxY < info[1] - 1.0) { statCulled++; continue; }
      if (reflPass && ch.maxY < info[1] + 0.05) continue;
      if (mainView && occMain && occludedChunk(ch, eye)) { statCulled++; continue; }
      const d = Math.hypot(ch.center[0] - eye[0], ch.center[2] - eye[2]);
      let lod;
      if (shadowPass) lod = d < 75 ? 0 : d < 230 ? 1 : 2;
      else if (reflPass) lod = Math.min(2, (d < 110 ? 0 : d < 390 ? 1 : 2) + 1);
      else {
        // Hysteresis bands stop LOD flicker when the camera hovers at a threshold.
        const prev = ch.lod;
        if (prev === 0) lod = d > 122 ? 1 : 0;
        else if (prev === 2) lod = d < 360 ? 1 : 2;
        else lod = d < 98 ? 0 : d > 412 ? 2 : 1;
        ch.lod = lod;
      }
      gCounts[lod].push(ch.idxCounts[lod]);
      gOffsets[lod].push(ch.idxOffsets[lod]);
      gDist[lod].push(d);
      if (!shadowPass) statTris += ch.idxCounts[lod] / 3;
    }
    // Front-to-back within each LOD so early-Z rejects fragments hidden behind nearer terrain.
    for (let lod = 0; lod < 3; lod++) {
      const n = gCounts[lod].length;
      if (n > 1) {
        const order = gDist[lod].map((d, i) => i).sort((a, b) => gDist[lod][a] - gDist[lod][b]);
        const c = gCounts[lod], o = gOffsets[lod];
        const cs = new Array(n), os = new Array(n);
        for (let i = 0; i < n; i++) { cs[i] = c[order[i]]; os[i] = o[order[i]]; }
        gCounts[lod] = cs; gOffsets[lod] = os;
      }
    }
    gl.bindVertexArray(scene.terrain.vao);
    for (let lod = 0; lod < 3; lod++) {
      const n = gCounts[lod].length;
      if (n === 0) continue;
      if (multDrawExt) {
        multDrawExt.multiDrawElementsWEBGL(gl.TRIANGLES, new Int32Array(gCounts[lod]), 0, gl.UNSIGNED_INT, new Int32Array(gOffsets[lod]), 0, n);
        statDraws++;
      } else {
        for (let i = 0; i < n; i++) {
          gl.drawElements(gl.TRIANGLES, gCounts[lod][i], gl.UNSIGNED_INT, gOffsets[lod][i]);
          statDraws++;
        }
      }
    }
  };

  const uploadInstances = (mesh, data, count) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, count * 7);
  };
  const drawInstances = (mesh, count, depthOnly) => {
    gl.bindVertexArray(mesh.vao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, mesh.verts, count);
    statDraws++;
    if (!depthOnly) statTris += (mesh.verts / 3) * count;
  };

  const drawPropBuckets = (vp, eye, shadowPass, reflPass, maxDist, cullPlanes) => {
    const planes = cullPlanes || frustumPlanes(vp);
    const pxPerUnit = h / (2 * tanHalf);
    if (shadowPass) {
      gl.useProgram(progDepthProps.p);
      gl.uniformMatrix4fv(progDepthProps.u.uLightVP, false, vp);
      gl.uniform1f(progDepthProps.u.uTime, shaderTime);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, foliageTex[0]);
      gl.uniform1i(progDepthProps.u.uFoliage0, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, foliageTex[1]);
      gl.uniform1i(progDepthProps.u.uFoliage1, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, foliageTex[2]);
      gl.uniform1i(progDepthProps.u.uFoliage2, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D_ARRAY, treeTex);
      gl.uniform1i(progDepthProps.u.uTreeArr, 3);
      const sunFlat = Math.hypot(sunDir[0], sunDir[2]) || 1;
      gl.uniform2f(progDepthProps.u.uFacing, sunDir[0] / sunFlat, sunDir[2] / sunFlat);
    } else {
      gl.disable(gl.CULL_FACE);
      gl.useProgram(progProps.p);
      setAtmosphereUniforms(progProps.u);
      setLampUniforms(progProps.u, propGlow);
      gl.uniformMatrix4fv(progProps.u.uViewProj, false, vp);
      gl.uniformMatrix4fv(progProps.u.uLightVP, false, shadowVP);
      gl.uniform3fv(progProps.u.uTreeCol, info.slice(28, 31));
      gl.uniform3fv(progProps.u.uRockCol, info.slice(16, 19));
      gl.uniform3fv(progProps.u.uGrassCol, info.slice(13, 16));
      gl.uniform3fv(progProps.u.uSnowCol, info.slice(22, 25));
      gl.uniform1f(progProps.u.uSnowLine, info[2]);
      gl.uniform1f(progProps.u.uFogDensity, info[10]);
      gl.uniform1f(progProps.u.uFogHeight, info[11]);
      gl.uniform1f(progProps.u.uWaterLevel, info[1]);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, shadowTex);
      gl.uniform1i(progProps.u.uShadow, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, detailTex);
      gl.uniform1i(progProps.u.uDetail, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, foliageTex[0]);
      gl.uniform1i(progProps.u.uFoliage0, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, foliageTex[1]);
      gl.uniform1i(progProps.u.uFoliage1, 3);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, patternTex[1]);
      gl.uniform1i(progProps.u.uRockPattern, 4);
      gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, cloudTex);
      gl.uniform1i(progProps.u.uCloudTex, 5);
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D_ARRAY, treeTex);
      gl.uniform1i(progProps.u.uTreeArr, 6);
      gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, foliageTex[2]);
      gl.uniform1i(progProps.u.uFoliage2, 7);
      gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, grassClumpTex);
      gl.uniform1i(progProps.u.uGrassClumpTex, 8);
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D_ARRAY, activeTex().albedo);
      gl.uniform1i(progProps.u.uAlbArr, 9);
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D_ARRAY, activeTex().mat);
      gl.uniform1i(progProps.u.uMatArr, 10);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_2D, heightTex);
      gl.uniform1i(progProps.u.uHeightTex, 11);
      gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, waterPlantTex);
      gl.uniform1i(progProps.u.uWaterPlant, 12);
      gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, fernTex);
      gl.uniform1i(progProps.u.uFernTex, 13);
      gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, grassTuftTex);
      gl.uniform1i(progProps.u.uGrassTuftTex, 14);
      gl.uniform1f(progProps.u.uTexOn, texPack ? 1.0 : 0.0);
      gl.uniform1f(progProps.u.uSize, size);
      gl.uniform1f(progProps.u.uSwamp, swampOn);
      // Lanterns and lit windows glow as the sun drops toward the horizon.
      gl.uniform1f(progProps.u.uGlow, propGlow);
      gl.uniform1f(progProps.u.uSnowCover, world.info[2] < 80 ? 1.0 : 0.0);
      gl.uniform1f(progProps.u.uStyle, duneOn);
    }
    const noGrass = location.search.includes('nograss');
    const trees = [];
    for (const k of scene.props) {
      const meta = k.meta;
      if (noGrass && (k.kind === 4 || k.kind === 28)) continue;
      if (!shadowPass && skipPass.has(k.kind)) continue;
      if (shadowPass && !meta.shadow) continue;
      let hc = 0, lc = 0;
      const hi = k.high.tmp, lo = k.low ? k.low.tmp : null;
      const inst = k.inst;
      const tree = !shadowPass && meta.fade;
      if (tree) sortNearFirst(k, eye);
      for (let i = 0; i < k.n; i++) {
        const o = (tree ? k.order[i] : i) * 7;
        const x = inst[o], y = inst[o + 1], z = inst[o + 2], sc = inst[o + 3];
        const cy = y + meta.cy * sc, r = meta.r * sc;
        let vis = true;
        for (let p = 0; p < 6; p++) {
          const pl = planes[p];
          if (pl[0] * x + pl[1] * cy + pl[2] * z + pl[3] < -r) { vis = false; break; }
        }
        if (!vis) continue;
        const d = Math.hypot(x - eye[0], z - eye[2]);
        if (maxDist > 0 && d > maxDist) continue;
        const dCam = Math.hypot(x - cam.pos[0], z - cam.pos[2]);
        // Per-kind draw distance + sub-pixel culling: tiny or far filler props cost nothing.
        if (meta.maxDist && dCam > meta.maxDist * QCFG.maxDistMul) continue;
        if (reflPass && meta.maxDist && dCam > 150 * QCFG.maxDistMul) continue;
        if (dCam > 1 && (r * pxPerUnit) / dCam < 0.35) continue;
        // Horizon occlusion: trees/rocks/buildings hidden behind nearer ridges are skipped.
        if (!shadowPass && !reflPass && occMain && occludedProp(x, y + meta.top * sc, z, r, eye)) { statCulled++; continue; }
        const past = lo ? d - meta.lowDist * QCFG.lowDistMul : -1;
        const fading = lo && meta.fade && !shadowPass && Math.abs(past) < LOD_FADE;
        if (past <= 0 || fading) { hi.set(inst.subarray(o, o + 7), hc * 7); hc++; }
        if (past > 0 || fading) { lo.set(inst.subarray(o, o + 7), lc * 7); lc++; }
        if (fading) {
          // The fraction of the kind word carries the changeover: below 0.4 near, 0.5 and up far.
          const t = (past + LOD_FADE) / (2 * LOD_FADE);
          hi[hc * 7 - 2] += 0.4 * t;
          lo[lc * 7 - 2] += 0.5 + 0.4 * (1 - t);
        }
      }
      if (hc > 0) uploadInstances(k.high, hi, hc);
      if (lc > 0) uploadInstances(k.low, lo, lc);
      if (tree) {
        if (hc > 0) trees.push(k.high, hc);
        if (lc > 0) trees.push(k.low, lc);
        continue;
      }
      if (hc > 0) drawInstances(k.high, hc, shadowPass);
      if (lc > 0) drawInstances(k.low, lc, shadowPass);
    }
    if (trees.length === 0) return;
    // Crowns are dozens of overlapping cards. Settling their depth with a cheap shader first means each
    // pixel is lit once, by the leaf that is actually visible.
    if (!skipPass.has('treedepth')) {
      const du = progTreeDepth.u;
      gl.useProgram(progTreeDepth.p);
      gl.uniformMatrix4fv(du.uViewProj, false, vp);
      gl.uniformMatrix4fv(du.uLightVP, false, shadowVP);
      gl.uniform3fv(du.uCamPos, eye);
      gl.uniform1f(du.uTime, shaderTime);
      gl.uniform1f(du.uSnowCover, info[2] < 80 ? 1.0 : 0.0);
      gl.uniform1i(du.uFoliage0, 2); gl.uniform1i(du.uFoliage1, 3); gl.uniform1i(du.uFoliage2, 7); gl.uniform1i(du.uTreeArr, 6);
      gl.colorMask(false, false, false, false);
      for (let i = 0; i < trees.length; i += 2) drawInstances(trees[i], trees[i + 1], true);
      gl.colorMask(true, true, true, true);
      gl.useProgram(progProps.p);
    }
    for (let i = 0; i < trees.length; i += 2) drawInstances(trees[i], trees[i + 1], false);
  };

  // ---- 1. Shadow depth pass -------------------------------------------------------------
  // Static geometry + texel-snapped light matrix mean the map only changes when the light
  // transform or sun direction changes; standing still (or below-horizon sun) skips the pass.
  const sunUp = sunDir[1] > 0.01;
  let shadowDirty = false;
  if (sunUp) {
    if (!shadowCached || !lastShadowSun || lastShadowSun[0] !== sunDir[0] || lastShadowSun[1] !== sunDir[1] || lastShadowSun[2] !== sunDir[2] || !arraysEqual16(shadowVP, lastShadowVP)) {
      shadowDirty = true;
    }
  }
  if (shadowDirty) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, shadowFBO);
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    gl.colorMask(false, false, false, false);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    drawTerrain(shadowVP, [shadowFocus[0], shadowFocus[1], shadowFocus[2]], true, false);
    // Shadow reach is the ±115 m light box around the focus; ignore casters outside it.
    drawPropBuckets(shadowVP, shadowFocus, true, false, QCFG.shadowReach);
    gl.colorMask(true, true, true, true);
    gl.bindVertexArray(null);
    lastShadowVP = shadowVP.slice(); lastShadowSun = sunDir.slice(); shadowCached = true;
  }

  // ---- 1.5 Planar reflection pass (mirrored across the water plane, half res) -----------
  const wl = info[1];
  const reflEye = [cam.pos[0], 2 * wl - cam.pos[1], cam.pos[2]];
  const reflTarget = [target[0], 2 * wl - target[1], target[2]];
  const reflView = M4.lookAt(reflEye, reflTarget, [0, 1, 0]);
  const reflVP = M4.mul(proj, reflView);
  const drawReflection = () => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.reflFBO);
    gl.viewport(0, 0, renderTargets.qw, renderTargets.qh);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const rf = V3.norm(V3.sub(reflTarget, reflEye));
    const rr = V3.norm(V3.cross(rf, [0, 1, 0]));
    const ru = V3.cross(rr, rf);
    drawSky(rf, rr, ru, renderTargets.qw / renderTargets.qh, reflEye);
    drawTerrain(reflVP, reflEye, false, true);
    drawPropBuckets(reflVP, reflEye, false, true, 220);
  };

  // Water + planar reflection only when the water plane is actually inside the view frustum.
  const showWater = !location.search.includes('nowater') && waterVisible(viewProj, info[1], size);
  const reflUsed = showWater && !location.search.includes('noreflect') && QCFG.reflection;
  if (reflUsed && !skipPass.has('reflection')) drawReflection();

  // ---- 2. Scene pass --------------------------------------------------------------------
  gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.sceneFBO);
  gl.viewport(0, 0, w, h);
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const mainPlanes = frustumPlanes(viewProj);
  drawSky(fwd, right, up, aspect, cam.pos);
  if (!skipPass.has('terrain')) drawTerrain(viewProj, cam.pos, false, false, mainPlanes);
  if (!skipPass.has('props')) drawPropBuckets(viewProj, cam.pos, false, false, 0, mainPlanes);

  // Optional skinned character pack: near villagers are drawn from the CC0 Quaternius outfits with
  // CPU-sampled skeletal animation; distant ones stay on the instanced procedural proxy.
  if (charVisible.length > 0 && charJointTex && !skipPass.has('characters')) {
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    gl.useProgram(progCharacter.p);
    const cu = progCharacter.u;
    setAtmosphereUniforms(cu);
    setLampUniforms(cu, propGlow);
    gl.uniformMatrix4fv(cu.uViewProj, false, viewProj);
    gl.uniformMatrix4fv(cu.uLightVP, false, shadowVP);
    gl.uniform1f(cu.uFogDensity, info[10]);
    gl.uniform1f(cu.uFogHeight, info[11]);
    gl.uniform1f(cu.uWaterLevel, info[1]);
    gl.uniform1f(cu.uSize, size);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, shadowTex); gl.uniform1i(cu.uShadow, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, cloudTex); gl.uniform1i(cu.uCloudTex, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, charJointTex); gl.uniform1i(cu.uJoints, 2);
    gl.uniform1i(cu.uAlbedo, 3);
    gl.uniform1i(cu.uNormal, 4);
    gl.uniform1i(cu.uOrm, 5);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, heightTex); gl.uniform1i(cu.uHeightTex, 6);
    for (const c of charVisible) {
      const inst = c.inst, model = inst.model;
      gl.uniformMatrix4fv(cu.uModel, false, c.mat);
      gl.uniform1i(cu.uJointRow, c.row);
      gl.uniform1f(cu.uHurt, c.hurt || 0);
      for (const prim of model.prims) {
        const mat = prim.isOutfit ? prim.variants[Math.min(c.colorway, prim.variants.length - 1)] : prim.variants[0];
        let fr = mat.factor[0], fg = mat.factor[1], fb = mat.factor[2];
        if (mat.name === 'hair') { fr *= c.hairTint[0]; fg *= c.hairTint[1]; fb *= c.hairTint[2]; }
        else if (mat.name === 'skin') { fr *= c.skinTint[0]; fg *= c.skinTint[1]; fb *= c.skinTint[2]; }
        else if (c.outfitTint && mat.name.startsWith('outfit')) { fr *= c.outfitTint[0]; fg *= c.outfitTint[1]; fb *= c.outfitTint[2]; }
        gl.uniform3f(cu.uFactor, fr, fg, fb);
        gl.uniform1f(cu.uRoughness, mat.roughness);
        gl.uniform1f(cu.uMetallic, mat.metallic);
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, mat.albedo);
        gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, mat.normal);
        gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, mat.orm);
        gl.bindVertexArray(prim.vao);
        gl.drawElements(gl.TRIANGLES, prim.indexCount, prim.indexType, 0);
        statDraws++; statTris += prim.indexCount / 3;
      }
      if (c.weapon && weaponMesh) {
        gl.uniform1f(cu.uRoughness, 1.0);
        gl.uniform1f(cu.uMetallic, 1.0);
        gl.uniform3f(cu.uFactor, 1.0, 1.0, 1.0);
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, weaponAlbedoTex);
        gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, weaponNormalTex);
        gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, weaponOrmTex);
        gl.bindVertexArray(weaponMesh.vao);
        gl.drawElements(gl.TRIANGLES, weaponMesh.count, gl.UNSIGNED_SHORT, 0);
        statDraws++; statTris += weaponMesh.count / 3;
      }
    }
    gl.bindVertexArray(null);
  }

  // Dynamic contact shadows (one instanced quad batch, no shadow-map invalidation).
  if (contactCount > 0) {
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.useProgram(progContact.p);
    gl.uniformMatrix4fv(progContact.u.uViewProj, false, viewProj);
    gl.uniform1f(progContact.u.uShadowStrength, 0.38 + 0.55 * smoothstep(0.02, 0.38, sunDir[1]));
    gl.bindVertexArray(contactVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, contactBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, contactTmp, 0, contactCount * 5);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, contactCount);
    statDraws++;
    gl.depthMask(true); gl.disable(gl.BLEND);
  }

  // Live Blood flock: compact frustum-visible boids from the WASM arena, skip the draw if none show.
  {
    const src = f32view(boidsPtr, BOIDS_N * 8);
    let nb = 0;
    for (let i = 0; i < BOIDS_N; i++) {
      const o = i * 8;
      if (sphereVisible(mainPlanes, [src[o], src[o + 1], src[o + 2]], 7)) {
        birdTmp.set(src.subarray(o, o + 8), nb * 8); nb++;
      }
    }
    if (nb > 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, birdInstBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, birdTmp, 0, nb * 8);
    gl.useProgram(progBirds.p);
    setAtmosphereUniforms(progBirds.u);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, cloudTex);
    gl.uniform1i(progBirds.u.uCloudTex, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, birdAtlasTex);
    gl.uniform1i(progBirds.u.uBirdTex, 1);
    gl.uniformMatrix4fv(progBirds.u.uViewProj, false, viewProj);
    gl.uniform3fv(progBirds.u.uSkyAmb, skyAmb);
    gl.uniform3fv(progBirds.u.uSunDir, sunDir);
    gl.uniform3fv(progBirds.u.uSunColor, sunColor);
    gl.uniform1f(progBirds.u.uFogDensity, info[10]);
    gl.uniform1f(progBirds.u.uFogHeight, info[11]);
    gl.uniform1f(progBirds.u.uWaterLevel, info[1]);
    gl.uniform1f(progBirds.u.uClouds, info[12]);
    gl.uniform1f(progBirds.u.uTime, time / 1000);
    gl.bindVertexArray(birdVAO);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, birdCount, nb);
    statDraws++; statTris += (birdCount / 3) * nb;
    }
  }

  // Grass is world-fixed (kind 4 sparse hillside clumps + kind 28 lush tussocks around settlements),
  // scattered by Blood and drawn with other props; nothing follows the camera.

  // Atmosphere FX: chimney smoke (soft alpha) and lantern/lighthouse halos (additive at dusk).
  if (scene.fx && (scene.fx.smoke.count > 0 || scene.fx.glow.count > 0)) {
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.DEPTH_TEST);
    const fxGlow = propGlow;
    if (scene.fx.smoke.count > 0) {
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.useProgram(progSmoke.p);
      gl.uniformMatrix4fv(progSmoke.u.uViewProj, false, viewProj);
      gl.uniform3fv(progSmoke.u.uCamRight, right);
      gl.uniform3fv(progSmoke.u.uCamUp, up);
      gl.uniform1f(progSmoke.u.uTime, shaderTime);
      gl.uniform3fv(progSmoke.u.uCamPos, cam.pos);
      gl.uniform3fv(progSmoke.u.uSkyAmb, skyAmb);
      gl.uniform3fv(progSmoke.u.uSunColor, sunColor);
      gl.uniform1f(progSmoke.u.uFogDensity, info[10]);
      gl.uniform1f(progSmoke.u.uFogHeight, info[11]);
      gl.uniform1f(progSmoke.u.uWaterLevel, info[1]);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, puffTex);
      gl.uniform1i(progSmoke.u.uPuff, 0);
      gl.bindVertexArray(scene.fx.smoke.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, scene.fx.smoke.count);
      statDraws++;
    }
    if (scene.fx.glow.count > 0 && fxGlow > 0.02) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.depthMask(false);
      gl.useProgram(progGlow.p);
      gl.uniformMatrix4fv(progGlow.u.uViewProj, false, viewProj);
      gl.uniform3fv(progGlow.u.uCamRight, right);
      gl.uniform3fv(progGlow.u.uCamUp, up);
      gl.uniform1f(progGlow.u.uTime, shaderTime);
      gl.uniform1f(progGlow.u.uGlow, fxGlow);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, glowTex);
      gl.uniform1i(progGlow.u.uGlowTex, 0);
      gl.bindVertexArray(scene.fx.glow.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, scene.fx.glow.count);
      statDraws++;
    }
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  // Water (transparent pass last)
  if (showWater && !skipPass.has('water')) {
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    // Water writes depth: AO, depth of field and volumetric fog then treat the water surface as the
    // visible surface (no seabed AO patches or double fog), and nothing behind opaque water is shaded.
    gl.depthMask(true);
    gl.useProgram(progWater.p);
    setAtmosphereUniforms(progWater.u);
    gl.uniformMatrix4fv(progWater.u.uViewProj, false, viewProj);
    gl.uniformMatrix4fv(progWater.u.uReflVP, false, reflVP);
    gl.uniform1f(progWater.u.uSize, size);
    gl.uniform1f(progWater.u.uWaterLevel, info[1]);
    gl.uniform1f(progWater.u.uFogDensity, info[10]);
    gl.uniform1f(progWater.u.uFogHeight, info[11]);
    gl.uniform3fv(progWater.u.uWaterCol, info.slice(25, 28));
    gl.uniform1f(progWater.u.uReflOn, reflUsed ? 1.0 : 0.0);
    gl.uniform1f(progWater.u.uSwamp, swampOn);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, heightTex);
    gl.uniform1i(progWater.u.uHeightTex, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, renderTargets.reflTex);
    gl.uniform1i(progWater.u.uReflTex, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, cloudTex);
    gl.uniform1i(progWater.u.uCloudTex, 2);
    gl.bindVertexArray(scene.water.vao);
    gl.drawElements(gl.TRIANGLES, scene.water.count, gl.UNSIGNED_INT, 0);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  drawCombatFx(viewProj, right, up, info);

  // ---- 2.5 SSAO pass + bilateral-ish blur at half res --------------------------------
  gl.disable(gl.DEPTH_TEST);
  gl.bindVertexArray(emptyVAO);
  if (!location.search.includes('noao') && QCFG.ao && !skipPass.has('ao')) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.aoAFBO);
    gl.viewport(0, 0, renderTargets.qw, renderTargets.qh);
    gl.useProgram(progAO.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneDepth);
    gl.uniform1i(progAO.u.uDepth, 0);
    gl.uniformMatrix4fv(progAO.u.uInvViewProj, false, M4.invert(viewProj));
    gl.uniformMatrix4fv(progAO.u.uViewProj, false, viewProj);
    gl.uniform3fv(progAO.u.uCamPos, cam.pos);
    gl.uniform2f(progAO.u.uDepthAB, proj[10], proj[14]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const blurAO = (src, fbo, dx, dy) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, renderTargets.qw, renderTargets.qh);
      gl.useProgram(progBlur.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src);
      gl.uniform1i(progBlur.u.uTex, 0);
      gl.uniform2f(progBlur.u.uDir, dx / renderTargets.qw, dy / renderTargets.qh);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    blurAO(renderTargets.aoA, renderTargets.aoBFBO, 1.1, 0);
    blurAO(renderTargets.aoB, renderTargets.aoAFBO, 0, 1.1);
  }

  // ---- 3. Bloom -------------------------------------------------------------------------
  gl.disable(gl.DEPTH_TEST);
  gl.bindVertexArray(emptyVAO);
  gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.brightFBO);
  gl.viewport(0, 0, renderTargets.hw, renderTargets.hh);
  gl.useProgram(progBright.p);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneColor);
  gl.uniform1i(progBright.u.uTex, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const blurPass = (src, fbo, ww, hh, dx, dy) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(0, 0, ww, hh);
    gl.useProgram(progBlur.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src);
    gl.uniform1i(progBlur.u.uTex, 0);
    gl.uniform2f(progBlur.u.uDir, dx / ww, dy / hh);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  blurPass(renderTargets.bloomA, renderTargets.blurBFBO, renderTargets.hw, renderTargets.hh, 1.2, 0);
  blurPass(renderTargets.bloomB, renderTargets.blurAFBO, renderTargets.hw, renderTargets.hh, 0, 1.2);
  if (QCFG.bloom2) {
    blurPass(renderTargets.bloomA, renderTargets.blur2AFBO, renderTargets.qw, renderTargets.qh, 1.6, 0);
    blurPass(renderTargets.bloom2A, renderTargets.blur2BFBO, renderTargets.qw, renderTargets.qh, 0, 1.6);
    blurPass(renderTargets.bloom2B, renderTargets.blur2AFBO, renderTargets.qw, renderTargets.qh, 2.4, 0);
    blurPass(renderTargets.bloom2A, renderTargets.blur2BFBO, renderTargets.qw, renderTargets.qh, 0, 2.4);
  }

  // ---- 4. Composite to canvas -----------------------------------------------------------
  const sunWorld = [cam.pos[0] + sunDir[0] * 1000, cam.pos[1] + sunDir[1] * 1000, cam.pos[2] + sunDir[2] * 1000, 1];
  const sc = matVec4(viewProj, sunWorld);
  let sunVis = 0, sunSx = 0.5, sunSy = 0.5;
  if (sc[3] > 0 && V3.dot(fwd, sunDir) > 0.05) {
    const sx = sc[0] / sc[3] * 0.5 + 0.5, sy = sc[1] / sc[3] * 0.5 + 0.5;
    const edge = smoothstep(-0.35, 0.05, sx) * smoothstep(1.35, 0.95, sx) * smoothstep(-0.35, 0.05, sy) * smoothstep(1.35, 0.95, sy);
    sunVis = edge * smoothstep(0.0, 0.3, sunDir[1]) * (1.0 - info[12] * 0.5);
    sunSx = sx; sunSy = sy;
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.ldrFBO);
  gl.viewport(0, 0, w, h);
  gl.useProgram(progComposite.p);
  gl.uniform2f(progComposite.u.uSunPos, sunSx, sunSy);
  gl.uniform2f(progComposite.u.uViewport, w, h);
  gl.uniform2f(progComposite.u.uDepthAB, proj[10], proj[14]);
  gl.uniformMatrix4fv(progComposite.u.uInvViewProj, false, M4.invert(viewProj));
  gl.uniform3fv(progComposite.u.uCamPos, cam.pos);
  gl.uniform3fv(progComposite.u.uSunDir, sunDir);
  gl.uniform3fv(progComposite.u.uSunColor, sunColor);
  gl.uniform3fv(progComposite.u.uZenith, zenith);
  gl.uniform3fv(progComposite.u.uHorizon, horizon);
  gl.uniform1f(progComposite.u.uFogDensity, info[10]);
  gl.uniform1f(progComposite.u.uFogHeight, info[11]);
  gl.uniform1f(progComposite.u.uWaterLevel, info[1]);
  gl.uniform1f(progComposite.u.uClouds, info[12]);
  // Depth of field: cinema mode keeps the subject sharp and melts the distance.
  let dofFocus, dofAperture, dofMaxBlur;
  if (cam.mode === 'cine' && landing) {
    // Keep the first-open village vista crisp with only a hint of foreground/background softness.
    dofFocus = Math.hypot(cam.pos[0] - world.sites[0], cam.pos[2] - world.sites[1]);
    dofAperture = 0.05; dofMaxBlur = 1.8;
  } else if (cam.mode === 'cine') {
    dofFocus = Math.hypot(target[0] - cam.pos[0], target[1] - cam.pos[1], target[2] - cam.pos[2]);
    dofAperture = 0.22; dofMaxBlur = 5.0;
  } else if (cam.mode === 'walk') {
    // First-person eyes stay sharp on nearby walls/wood; only a whisper of far blur remains.
    dofFocus = 8.0; dofAperture = 0.012; dofMaxBlur = 1.2;
  } else {
    // Fly mode: keep close-up inspection crisp, soften only the far distance gently.
    dofFocus = 26.0; dofAperture = 0.045; dofMaxBlur = 1.8;
  }
  gl.uniform1f(progComposite.u.uFocus, dofFocus);
  gl.uniform1f(progComposite.u.uAperture, dofAperture);
  gl.uniform1f(progComposite.u.uMaxBlur, dofMaxBlur);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneColor);
  gl.uniform1i(progComposite.u.uScene, 0);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, renderTargets.bloomA);
  gl.uniform1i(progComposite.u.uBloomA, 1);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, QCFG.bloom2 ? renderTargets.bloom2B : renderTargets.bloomA);
  gl.uniform1i(progComposite.u.uBloomB, 2);
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneDepth);
  gl.uniform1i(progComposite.u.uDepth, 3);
  // Without SSAO (low tier) bind the 1×1 white fallback so AO multiplies by 1.0.
  gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, QCFG.ao ? renderTargets.aoA : aoWhiteTex);
  gl.uniform1i(progComposite.u.uAO, 4);
  gl.uniform1f(progComposite.u.uExposure, exposure * 0.9);
  gl.uniform1f(progComposite.u.uTime, time / 1000);
  gl.uniform1f(progComposite.u.uSunVis, sunVis);
  gl.drawArrays(gl.TRIANGLES, 0, 3);

  // ---- 5. FXAA + upscale to the fixed-size canvas -------------------------------------------
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.useProgram(progFxaa.p);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.ldrTex);
  gl.uniform1i(progFxaa.u.uTex, 0);
  gl.uniform2f(progFxaa.u.uTexel, 1 / w, 1 / h);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.enable(gl.DEPTH_TEST);
  // First-person arm + blade: one static VAO drawn after post so scene depth/fog/DOF stay clean.
  if (viewmodelMesh && cam.mode === 'walk' && effectiveView() === 'fpp') {
    const gstVm = gameState();
    if (gstVm[6] > 0.5) {
      const swT = gstVm[5];
      const swingP = swT > 0.0001 ? 1 - swT / 0.34 : 0;
      const vmProj = M4.perspective(cam.fov * 0.9, canvas.width / canvas.height, 0.05, 4.0);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
      gl.useProgram(progViewmodel.p);
      gl.uniformMatrix4fv(progViewmodel.u.uProj, false, vmProj);
      gl.uniform1f(progViewmodel.u.uTime, shaderTime);
      gl.uniform1f(progViewmodel.u.uSwing, Math.max(0, Math.min(1, swingP)));
      gl.uniform1f(progViewmodel.u.uMove, viewMove);
      gl.uniform1f(progViewmodel.u.uBob, viewBob);
      gl.uniform1f(progViewmodel.u.uSkin, selectedSkin);
      gl.uniform1f(progViewmodel.u.uGuard, guardBlend);
      gl.uniform1f(progViewmodel.u.uHoriz, Math.max(0.34, Math.min(1, (canvas.width / Math.max(1, canvas.height)) / 1.6)));
      gl.uniform1f(progViewmodel.u.uExposure, exposure * 0.9);
      gl.uniform3f(progViewmodel.u.uSunView, V3.dot(sunDir, right), V3.dot(sunDir, up), -V3.dot(sunDir, fwd));
      gl.uniform3fv(progViewmodel.u.uSunColor, sunColor);
      gl.uniform3fv(progViewmodel.u.uSkyAmb, skyAmb);
      gl.uniform3fv(progViewmodel.u.uGroundAmb, groundAmb);
      gl.bindVertexArray(viewmodelMesh.vao);
      gl.drawArrays(gl.TRIANGLES, 0, viewmodelMesh.verts);
      statDraws++; statTris += viewmodelMesh.verts / 3;
    }
  }
  if (gpuQuery) { gl.endQuery(timerExt.TIME_ELAPSED_EXT); gpuPending = gpuQuery; gpuQuery = null; }
}


// ---------------------------------------------------------------------------------------------
// Blood gameplay layer: HUD, interaction, inventory, quests and melee combat
// ---------------------------------------------------------------------------------------------
let gameTarget = null;
let hudLast = 0, toastTimer = 0, hitTimer = 0;
const QUEST_ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X'];
let gameSeq = 0;
let footAccum = 0;
let footVariant = 0;
let combatPos = null;
let subtitleTimer = 0;
let viewBob = 0, viewMove = 0;
let nameplateEls = [], mobEls = [], floatEls = [], floatNext = 0, overlayLast = 0, killFlashTimer = 0;
const projOut = { x: 0, y: 0, ok: false };
const projCache = { yaw: NaN, pitch: NaN, fov: NaN, w: 0, h: 0, cy: 1, sy: 0, cp: 1, sp: 0, tanHalf: 0.55, aspect: 1 };
const SKINS = [
  { id: 'wayfarer', outfit: 'Wayfarer', blade: 'Oak & steel', note: 'Green wool and plain steel' },
  { id: 'ember', outfit: 'Ember Warden', blade: 'Cinder edge', note: 'Charcoal wool, glowing blade' },
  { id: 'frost', outfit: 'Frostwatch', blade: 'Rimeguard', note: 'Storm blue, frost-lit steel' },
  { id: 'gilded', outfit: 'Gilded Hall', blade: 'Sunsteel', note: 'Burgundy wool, golden blade' },
];
let selectedSkin = 0;
try {
  const rawWardrobe = JSON.parse(localStorage.getItem('vespera.wardrobe.v1') || 'null');
  if (rawWardrobe && Number.isInteger(rawWardrobe.skin)) selectedSkin = Math.max(0, Math.min(SKINS.length - 1, rawWardrobe.skin));
} catch (_) { /* defaults are fine */ }

function setSkin(i, silent = false) {
  selectedSkin = ((Number(i) | 0) % SKINS.length + SKINS.length) % SKINS.length;
  try { localStorage.setItem('vespera.wardrobe.v1', JSON.stringify({ skin: selectedSkin })); } catch (_) { /* ignore */ }
  document.body.dataset.skin = String(selectedSkin);
  document.querySelectorAll('.skin-card').forEach((el) => {
    const on = Number(el.dataset.skin) === selectedSkin;
    el.classList.toggle('on', on);
    el.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
  if (!silent) audio?.ui('click');
}

function gameState() { return f32view(gameStatePtr, GAME_STATE_WORDS); }
function gameEnemiesView() { return scene && scene.gameplay ? f32view(gameEnemiesPtr, scene.gameplay.enemyCount * GAME_ENEMY_WORDS) : null; }
function gameNodesView() { return scene && scene.gameplay ? f32view(gameNodesPtr, scene.gameplay.nodeCount * GAME_NODE_WORDS) : null; }

function makeGameplayBucket(kind, cap) {
  const meta = PROP_META[kind];
  const geo = propGeos[kind];
  const buf = dynamicInstBuffer(cap);
  const high = { vao: makeInstVAO(geo, buf), buf, verts: geo.length / 9, tmp: new Float32Array(cap * 7) };
  return { kind, inst: new Float32Array(cap * 7), n: 0, high, low: null, meta };
}

// ---------------------------------------------------------------------------------------------
// Optional CC0 skinned character pack (Quaternius outfits + Universal Animation Library).
// Procedural villagers remain the zero-file fallback; ?nomodels=1 forces it.
// ---------------------------------------------------------------------------------------------
const CHAR_MAX = 24;
const CHAR_JOINTS = 65;
const CHAR_TEX_W = CHAR_JOINTS * 4;
const CHAR_DIST = QCFG.npcDist;
let charPack = null;
let charJointTex = null;
const WEAPON_JOINT = 34; // hand_r in the shared 65-joint Quaternius rig
const WEAPON_GRIP = [-0.835, 1.39, -0.03];
let weaponMesh = null, weaponAlbedoTex = null, weaponNormalTex = null, weaponOrmTex = null;
const RAIDER_NAMES = ['Raider', 'Brute', 'Skirmisher'];
const RAIDER_LOOKS = [
  { model: 'ranger_m', colorway: 1, scale: 1.02, hairTint: [0.13, 0.11, 0.11], skinTint: [0.88, 0.82, 0.76], outfitTint: [1.10, 0.78, 0.78] },
  { model: 'peasant_m', colorway: 1, scale: 1.12, hairTint: [0.20, 0.15, 0.12], skinTint: [0.84, 0.78, 0.72], outfitTint: [0.96, 0.68, 0.64] },
  { model: 'ranger_f', colorway: 1, scale: 0.94, hairTint: [0.42, 0.25, 0.16], skinTint: [0.92, 0.88, 0.84], outfitTint: [1.08, 0.72, 0.74] },
];
// Procedural stand-ins: role and variant pick the costume packed into the villager mesh (material 33).
const RAIDER_FALLBACK = [
  { role: 3, variant: 0, scale: 1.0 },
  { role: 2, variant: 0, scale: 1.1 },
  { role: 3, variant: 1, scale: 0.94 },
];
function raiderLook(variant) { return RAIDER_LOOKS[((Math.round(variant) % 3) + 3) % 3]; }
const charJointData = new Float32Array(CHAR_TEX_W * CHAR_MAX * 4);
const charNear = [];
const charSlots = [];
const charVisible = [];

const PLAYER_LOOKS = [
  { model: 'ranger_m', colorway: 0, hairTint: [0.32, 0.22, 0.15], skinTint: [0.95, 0.91, 0.87], outfitTint: [1.0, 1.0, 1.0] },     // Wayfarer
  { model: 'ranger_m', colorway: 1, hairTint: [0.14, 0.12, 0.11], skinTint: [0.88, 0.82, 0.75], outfitTint: [1.08, 0.94, 0.90] }, // Ember Warden
  { model: 'ranger_m', colorway: 2, hairTint: [0.60, 0.44, 0.27], skinTint: [0.95, 0.96, 1.00], outfitTint: [0.82, 0.94, 1.12] }, // Frostwatch
  { model: 'peasant_m', colorway: 0, hairTint: [0.44, 0.21, 0.12], skinTint: [0.95, 0.91, 0.87], outfitTint: [1.06, 0.98, 0.86] }, // Gilded Hall
];
let playerInst = null;
let playerMat = null;
function playerLook() { return PLAYER_LOOKS[Math.max(0, Math.min(PLAYER_LOOKS.length - 1, selectedSkin))]; }

const HAIR_TINTS = [
  [0.20, 0.15, 0.12], [0.32, 0.22, 0.15], [0.48, 0.33, 0.21],
  [0.60, 0.44, 0.27], [0.44, 0.21, 0.12], [0.14, 0.12, 0.11],
];
const SKIN_TINTS = [
  [1.00, 1.00, 1.00], [0.95, 0.91, 0.87], [0.88, 0.82, 0.75], [0.80, 0.70, 0.60], [0.72, 0.60, 0.48],
];
function npcLook(role, variant) {
  const v = variant, look = {};
  if (role === 0) Object.assign(look, { model: 'peasant_m', colorway: v < 0.5 ? 0 : 1, scale: 0.97 });      // Elder
  else if (role === 1) Object.assign(look, { model: 'peasant_f', colorway: v < 0.5 ? 0 : 2, scale: 0.94 }); // Herbalist
  else if (role === 2) Object.assign(look, { model: 'peasant_m', colorway: 1, scale: 1.03 });               // Smith
  else if (role === 3) Object.assign(look, { model: v < 0.5 ? 'ranger_m' : 'ranger_f', colorway: v < 0.5 ? 0 : 2, scale: 0.98 }); // Wayfarer
  else if (role === 4) Object.assign(look, { model: v < 0.5 ? 'peasant_f' : 'peasant_m', colorway: v < 0.5 ? 2 : 0, scale: 0.66 }); // Child
  else if (v < 0.25) Object.assign(look, { model: 'peasant_f', colorway: 0, scale: 0.93 });
  else if (v < 0.50) Object.assign(look, { model: 'peasant_m', colorway: 2, scale: 0.96 });
  else if (v < 0.75) Object.assign(look, { model: 'peasant_f', colorway: 1, scale: 0.94 });
  else Object.assign(look, { model: 'ranger_f', colorway: 1, scale: 0.96 });
  const hi = Math.floor(((v * 7.31 + role * 0.37) % 1) * HAIR_TINTS.length);
  look.hairTint = role === 0 ? [0.86, 0.86, 0.85] : (role === 4 ? HAIR_TINTS[3] : HAIR_TINTS[hi]);
  const si = Math.floor(((v * 11.7 + role * 0.43) % 1) * SKIN_TINTS.length);
  look.skinTint = role === 0 ? SKIN_TINTS[1] : SKIN_TINTS[si];
  return look;
}

function npcClip(e) {
  if (e.state === 1) return 'Walk_Loop';
  if (e.state === 0) return 'Idle_Talking_Loop';
  if (e.gesture === 1) return 'Yes';
  if (e.role === 2 || e.role === 3) return 'Idle_FoldArms_Loop';
  if (e.role === 5 && e.variant >= 0.5) return 'Idle_FoldArms_Loop';
  return 'Idle_Loop';
}

function charModelMatrix(out, x, y, z, yaw, scale) {
  const c = Math.cos(yaw), sn = Math.sin(yaw);
  out[0] = c * scale; out[1] = 0; out[2] = sn * scale; out[3] = 0;
  out[4] = 0; out[5] = scale; out[6] = 0; out[7] = 0;
  out[8] = -sn * scale; out[9] = 0; out[10] = c * scale; out[11] = 0;
  out[12] = x; out[13] = y; out[14] = z; out[15] = 1;
}

function updateCharacters(dt) {
  charVisible.length = 0;
  trailVerts = 0;
  if (!charPack || !scene) return;
  const effView = effectiveView();
  const inWalk = cam.mode === 'walk';
  const st = gameState();
  const alive = st[6] > 0.5;
  let row = 0;
  const a = Math.min(1, simAcc / SIM_DT);
  const rx = playerPrev[0] + (playerCur[0] - playerPrev[0]) * a;
  const ry = playerPrev[1] + (playerCur[1] - playerPrev[1]) * a;
  const rz = playerPrev[2] + (playerCur[2] - playerPrev[2]) * a;
  // Third-person player avatar: Wardrobe skin → outfit + sword clips (combo, guard, locomotion).
  if (inWalk && effView === 'tpp' && !avatarHidden) {
    const look = playerLook();
    if (!playerInst) playerInst = new CharacterInstance(charPack, look.model);
    else playerInst.setModel(look.model);
    playerInst.colorway = look.colorway;
    // A new swing serial launches the whole clip; it plays through to its cooldown instead of being
    // cut at the 0.34 s hit window (the old bug clipped Sword_Regular_C halfway through).
    const swingId = Math.round(st[19]);
    if (alive && swingId !== playerSwingSerial) {
      playerSwingSerial = swingId;
      if (st[5] > 0.001) {
        const ci = ((Math.round(st[31]) % 3) + 3) % 3;
        const def = PLAYER_SWING_CLIPS[ci];
        playerSwing.clip = def.clip; playerSwing.speed = def.speed; playerSwing.remaining = def.dur / def.speed;
        if (playerInst.clip === def.clip) { playerInst.time = 0; playerInst.prevClip = null; playerInst.fadeDur = 0; }
      }
    }
    let clip = 'Sword_Idle', fade = 0.18, loop = true, speed = 1, hint = 0;
    if (!alive) {
      playerSwing.remaining = 0;
      clip = 'Death01'; fade = 0.07; loop = false; speed = 1.0; hint = 0;
    } else if (playerSwing.remaining > 0) {
      clip = playerSwing.clip; fade = 0.05; loop = false; speed = playerSwing.speed; hint = 0;
    } else if (!playerGrounded) {
      clip = 'Jump_Loop'; fade = 0.10; loop = true; speed = 1.0; hint = 0;
    } else if (isGuarding()) {
      if (playerMoving) { clip = 'Jog_Fwd_Loop'; fade = 0.14; loop = true; speed = Math.max(0.35, Math.min(0.85, playerSpeed / 4.4)); hint = playerAnimPhase * 0.5; }
      else { clip = 'Sword_Block'; fade = 0.10; loop = true; speed = 1.0; hint = 0; }
    } else if (crouch) {
      clip = playerMoving ? 'Crouch_Fwd_Loop' : 'Crouch_Idle_Loop';
      speed = playerMoving ? Math.max(0.7, Math.min(1.4, playerSpeed / 1.7)) : 1.0;
      hint = playerMoving ? playerAnimPhase * 0.55 : 0;
    } else if (playerMoving) {
      if (playerSprinting) {
        clip = 'Sprint_Loop';
        speed = Math.max(0.72, Math.min(1.45, playerSpeed / 6.0));
      } else {
        clip = 'Jog_Fwd_Loop';
        speed = Math.max(0.62, Math.min(1.35, playerSpeed / 4.2));
      }
      hint = playerAnimPhase * 0.5;
    } else {
      clip = 'Sword_Idle'; hint = 0;
    }
    playerInst.update(dt, clip, { fade, loop, time: hint, speed });
    if (playerSwing.remaining > 0) playerSwing.remaining = Math.max(0, playerSwing.remaining - dt);
    charJointData.set(playerInst.joints, row * CHAR_TEX_W * 4);
    if (!playerMat) playerMat = new Float32Array(16);
    // Face where the body travels while moving; guard/strike (and standing still) square up to the camera.
    let targetYaw = Math.PI - cam.yaw;
    if (alive && playerMoving && !isGuarding() && !(st[5] > 0.001) && !(playerSwing.remaining > 0)) {
      const mv = readMoveInput();
      const sy = Math.sin(cam.yaw), cy = Math.cos(cam.yaw);
      const mx = -sy * mv.fwd + cy * mv.strafe, mz = -cy * mv.fwd - sy * mv.strafe;
      if (Math.hypot(mx, mz) > 0.08) targetYaw = Math.atan2(-mx, mz);
    }
    if (playerFacingYaw == null) playerFacingYaw = targetYaw;
    else {
      const turn = Math.atan2(Math.sin(targetYaw - playerFacingYaw), Math.cos(targetYaw - playerFacingYaw));
      playerFacingYaw += turn * Math.min(1, dt * 12);
    }
    charModelMatrix(playerMat, rx, ry, rz, playerFacingYaw, 1.0);
    charVisible.push({
      row, inst: playerInst, mat: playerMat, colorway: look.colorway,
      hairTint: look.hairTint, skinTint: look.skinTint, outfitTint: look.outfitTint, isPlayer: true,
      weapon: true, swinging: playerSwing.remaining > 0, hurt: alive && st[4] > 0 ? Math.min(1, st[4] / 0.38) : 0,
    });
    row++;
  }
  for (const e of charNear) {
    const look = raiderLook(e.variant);
    let slot = charSlots[e.index];
    if (!slot) {
      slot = charSlots[e.index] = { inst: new CharacterInstance(charPack, look.model), modelKey: look.model };
    } else if (slot.modelKey !== look.model) {
      slot.inst.setModel(look.model);
      slot.modelKey = look.model;
    }
    slot.inst.colorway = look.colorway;
    let clip = 'Idle_Loop', fade = 0.18, loop = true, speed = 1, hint = 0;
    const eSpeed = [3.8, 3.0, 4.7][e.variant % 3];
    const heavy = e.variant === 1;
    const swingClip = heavy ? 'Sword_Regular_B' : 'Sword_Regular_A';
    const swingSpeed = heavy ? 1.0 : 0.90;
    if (!e.alive) {
      // Death01 plays once and holds its final pose until the next wave resets the raider.
      clip = 'Death01'; fade = 0.08; loop = false; speed = 1.0; hint = 0;
    } else if (e.ai === 4) {
      // Light hits snap through Hit_Chest (0.33 s ≈ 0.32 s stagger); finishers throw the raider back.
      if (e.hitKind === 1) { clip = 'Hit_Knockback'; fade = 0.05; loop = false; speed = 1.30; hint = 0; }
      else { clip = 'Hit_Chest'; fade = 0.04; loop = false; speed = 1.0; hint = 0; }
    } else if (e.ai === 2) {
      clip = swingClip; fade = 0.05; loop = false; speed = swingSpeed; hint = 0;
    } else if (e.ai === 3 && e.stateTimer > 0.20) {
      // Recovery opens with the tail of the same swing so the blade follows through before returning to idle.
      clip = swingClip; fade = 0.10; loop = false; speed = swingSpeed; hint = 0;
    } else if (e.ai === 3) {
      clip = 'Sword_Idle'; fade = 0.14; loop = true; speed = 1.0; hint = 0;
    } else if (e.hitTimer > 0) {
      clip = 'Hit_Chest'; fade = 0.04; loop = false; speed = 1.0; hint = 0;
    } else if (e.moving) {
      if (e.ai === 1) {
        clip = e.variant === 2 ? 'Sprint_Loop' : 'Jog_Fwd_Loop';
        speed = Math.max(0.72, Math.min(1.35, eSpeed / (e.variant === 2 ? 5.0 : 3.6)));
      } else {
        clip = 'Walk_Loop'; speed = 0.9;
      }
      fade = 0.18; loop = true;
      hint = e.clock * (e.ai === 1 ? 1.0 : 0.5) + e.variant * 2.1;
    } else {
      clip = e.ai === 1 ? 'Sword_Idle' : 'Idle_Loop';
      fade = 0.22; loop = true; speed = 1.0; hint = e.variant * 2.7 + e.clock * 0.15;
    }
    slot.inst.update(dt, clip, { fade, loop, time: hint, speed });
    if (row >= CHAR_MAX) continue;
    charJointData.set(slot.inst.joints, row * CHAR_TEX_W * 4);
    if (!slot.mat) slot.mat = new Float32Array(16);
    charModelMatrix(slot.mat, e.x, e.y, e.z, e.yaw, look.scale);
    charVisible.push({
      row, inst: slot.inst, mat: slot.mat, colorway: look.colorway,
      hairTint: look.hairTint, skinTint: look.skinTint, outfitTint: look.outfitTint,
      id: e.index,
      weapon: true, swinging: e.alive && (e.ai === 2 || e.ai === 3), hurt: e.alive ? Math.min(1, e.hitTimer / 0.28) : 0,
    });
    row++;
  }
  updateBladeTrails(dt);
  if (row > 0) {
    if (!charJointTex) {
      charJointTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, charJointTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, CHAR_TEX_W, CHAR_MAX, 0, gl.RGBA, gl.FLOAT, null);
    }
    gl.bindTexture(gl.TEXTURE_2D, charJointTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, CHAR_TEX_W, row, gl.RGBA, gl.FLOAT, charJointData);
  }
}

// Combat particles and blade ribbons share one upload each per frame.
const SPRITE_WORDS = 10;
const spriteTmp = new Float32Array(GAME_FX_MAX * SPRITE_WORDS);
let spriteVAO = null, spriteBuf = null, spriteCount = 0;
const TRAIL_LIFE = 0.13, TRAIL_SAMPLES = 16, TRAIL_STEPS = 3, TRAIL_WORDS = 6;
const TRAIL_MAX_VERTS = CHAR_MAX * TRAIL_SAMPLES * TRAIL_STEPS * 6;
const trailTmp = new Float32Array(TRAIL_MAX_VERTS * TRAIL_WORDS);
let trailVAO = null, trailBuf = null, trailVerts = 0;
const TRAIL_TINTS = [[0.92, 0.95, 1.0], [1.25, 0.52, 0.22], [0.55, 0.86, 1.25], [1.20, 0.86, 0.38]];

function ensureCombatFxBuffers() {
  if (spriteVAO) return;
  spriteVAO = gl.createVertexArray();
  gl.bindVertexArray(spriteVAO);
  buffer(new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]));
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
  spriteBuf = buffer(spriteTmp, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, SPRITE_WORDS * 4, 0); gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, SPRITE_WORDS * 4, 16); gl.vertexAttribDivisor(2, 1);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, SPRITE_WORDS * 4, 32); gl.vertexAttribDivisor(3, 1);
  trailVAO = gl.createVertexArray();
  gl.bindVertexArray(trailVAO);
  trailBuf = buffer(trailTmp, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, TRAIL_WORDS * 4, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, TRAIL_WORDS * 4, 12);
  gl.bindVertexArray(null);
}

// World position of a point `along` metres up the blade for a posed character.
function bladePoint(inst, mat, along) {
  const bx = WEAPON_GRIP[0], by = WEAPON_GRIP[1] + 0.12 * along, bz = WEAPON_GRIP[2] + 0.99 * along;
  const j = inst.joints, k = WEAPON_JOINT * 16;
  const x = j[k] * bx + j[k + 4] * by + j[k + 8] * bz + j[k + 12];
  const y = j[k + 1] * bx + j[k + 5] * by + j[k + 9] * bz + j[k + 13];
  const z = j[k + 2] * bx + j[k + 6] * by + j[k + 10] * bz + j[k + 14];
  return [mat[0] * x + mat[4] * y + mat[8] * z + mat[12], mat[1] * x + mat[5] * y + mat[9] * z + mat[13], mat[2] * x + mat[6] * y + mat[10] * z + mat[14]];
}

function jointPoint(c, name) {
  const w = c.inst.world, o = c.inst.model.jointByName.get(name) * 16 + 12, m = c.mat;
  return [0, 1, 2].map((i) => m[i] * w[o] + m[4 + i] * w[o + 1] + m[8 + i] * w[o + 2] + m[12 + i]);
}

// Record where each swinging blade has been, then rebuild the ribbons through those points.
function updateBladeTrails(dt) {
  const spline = (a, b, c, d, t) => 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
  let v = 0;
  const put = (p, age, edge, power) => {
    trailTmp[v++] = p[0]; trailTmp[v++] = p[1]; trailTmp[v++] = p[2];
    trailTmp[v++] = age; trailTmp[v++] = edge; trailTmp[v++] = power;
  };
  for (const c of charVisible) {
    const path = c.inst.bladePath || (c.inst.bladePath = []);
    if (dt > 0) {
      for (const s of path) s.age += dt;
      while (path.length && path[0].age > TRAIL_LIFE) path.shift();
      if (c.swinging) {
        const base = bladePoint(c.inst, c.mat, 0.30), tip = bladePoint(c.inst, c.mat, 0.86);
        const last = path[path.length - 1];
        const speed = last ? Math.hypot(tip[0] - last.tip[0], tip[1] - last.tip[1], tip[2] - last.tip[2]) / dt : 0;
        path.push({ base, tip, age: 0, power: smoothstep(3.5, 11, speed) });
        if (path.length > TRAIL_SAMPLES) path.shift();
      }
    }
    for (let i = 0; i + 1 < path.length; i++) {
      const s0 = path[Math.max(0, i - 1)], s1 = path[i], s2 = path[i + 1], s3 = path[Math.min(path.length - 1, i + 2)];
      if (s1.power + s2.power < 0.02) continue;
      let prev = null;
      for (let k = 0; k <= TRAIL_STEPS; k++) {
        const t = k / TRAIL_STEPS;
        const at = (key) => [0, 1, 2].map((a) => spline(s0[key][a], s1[key][a], s2[key][a], s3[key][a], t));
        const cur = { base: at('base'), tip: at('tip'), age: Math.min(1, (s1.age + (s2.age - s1.age) * t) / TRAIL_LIFE), power: s1.power + (s2.power - s1.power) * t };
        if (prev && v + 6 * TRAIL_WORDS <= trailTmp.length) {
          put(prev.base, prev.age, 0, prev.power); put(prev.tip, prev.age, 1, prev.power); put(cur.tip, cur.age, 1, cur.power);
          put(prev.base, prev.age, 0, prev.power); put(cur.tip, cur.age, 1, cur.power); put(cur.base, cur.age, 0, cur.power);
        }
        prev = cur;
      }
    }
  }
  trailVerts = v / TRAIL_WORDS;
}

function drawCombatFx(viewProj, right, up, info) {
  if (!spriteCount && !trailVerts) return;
  ensureCombatFxBuffers();
  gl.enable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.depthMask(false);
  if (spriteCount) {
    gl.useProgram(progSprite.p);
    gl.uniformMatrix4fv(progSprite.u.uViewProj, false, viewProj);
    gl.uniform3fv(progSprite.u.uCamPos, cam.pos);
    gl.uniform3fv(progSprite.u.uCamRight, right);
    gl.uniform3fv(progSprite.u.uCamUp, up);
    gl.uniform3fv(progSprite.u.uSunColor, sunColor);
    gl.uniform3fv(progSprite.u.uSkyAmb, skyAmb);
    gl.uniform3fv(progSprite.u.uDust, preset === 3 ? info.slice(22, 25) : V3.scale(info.slice(19, 22), 0.85));
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, puffTex);
    gl.uniform1i(progSprite.u.uPuff, 0);
    gl.bindVertexArray(spriteVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, spriteBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, spriteTmp, 0, spriteCount * SPRITE_WORDS);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, spriteCount);
    statDraws++;
  }
  if (trailVerts) {
    gl.useProgram(progTrail.p);
    gl.uniformMatrix4fv(progTrail.u.uViewProj, false, viewProj);
    const lum = 0.45 + 0.55 * smoothstep(0.02, 0.40, sunDir[1]);
    gl.uniform3fv(progTrail.u.uTint, V3.scale(TRAIL_TINTS[selectedSkin] || TRAIL_TINTS[0], 1.7 * lum));
    gl.bindVertexArray(trailVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, trailBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, trailTmp, 0, trailVerts * TRAIL_WORDS);
    gl.drawArrays(gl.TRIANGLES, 0, trailVerts);
    statDraws++;
  }
  gl.bindVertexArray(null);
  gl.depthMask(true);
  gl.disable(gl.BLEND);
}

const FX_BURST = { HIT: 0, KILL: 1, SPARKS: 2, DUST: 3 };
function fxBurst(kind, x, y, z, dx, dz, power) {
  wasm.vespera_fx_burst(BigInt(preset), BigInt(seed), fxPtr, GAME_FX_MAX * GAME_FX_WORDS, x, y, z, dx, dz, BigInt(kind), power);
}

// Steel on steel: throw sparks from the guard towards whoever struck it.
function sparkGuard(px, py, pz) {
  const en = gameEnemiesView();
  let best = Infinity, dx = -Math.sin(cam.yaw), dz = -Math.cos(cam.yaw);
  for (let i = 0; i < scene.gameplay.enemyCount; i++) {
    const o = i * GAME_ENEMY_WORDS;
    if (en[o + 6] < 0.5) continue;
    const ex = en[o] - px, ez = en[o + 2] - pz, d = ex * ex + ez * ez;
    if (d < best) { best = d; const l = Math.sqrt(d) || 1; dx = ex / l; dz = ez / l; }
  }
  fxBurst(FX_BURST.SPARKS, px + dx * 0.55, py + 1.15, pz + dz * 0.55, dx, dz, 1.3);
}

function syncGameplayProps() {
  if (!scene || !scene.gameplay || !wasm) return;
  const gp = scene.gameplay;
  const st = gameState();
  const en = f32view(gameEnemiesPtr, gp.enemyCount * GAME_ENEMY_WORDS);
  // Skinned raiders: build the near list (alive plus fresh corpses for the death pose).
  // Everyone else (pack still loading, unavailable, or out of skinned range) uses the procedural body.
  charNear.length = 0;
  const useModels = !!charPack;
  const rb = gp.raiderBucket;
  let rn = 0;
  for (let i = 0; i < gp.enemyCount; i++) {
    const o = i * GAME_ENEMY_WORDS;
    const alive = en[o + 6] > 0.5;
    if (!alive && en[o + 10] > 14) continue;
    const dx = en[o] - cam.pos[0], dz = en[o + 2] - cam.pos[2];
    if (useModels && dx * dx + dz * dz < (CHAR_DIST + 10) * (CHAR_DIST + 10)) {
      charNear.push({
        index: i, x: en[o], y: en[o + 1], z: en[o + 2], yaw: en[o + 3],
        variant: Math.round(en[o + 11]), alive, ai: Math.round(en[o + 12]),
        stateTimer: en[o + 13], hitTimer: en[o + 7], hitKind: Math.round(en[o + 18]),
        clock: en[o + 9], moving: en[o + 19] > 0.5, deadTimer: en[o + 10],
      });
    } else if (alive) {
      const look = RAIDER_FALLBACK[Math.round(en[o + 11]) % 3];
      const ai = Math.round(en[o + 12]), moving = en[o + 19] > 0.5;
      // A raised arm telegraphs the wind-up; 0.12 s eases it in and out.
      const raise = ai === 2 ? Math.max(0, Math.min(1, en[o + 13] / 0.12, (0.6 - en[o + 13]) / 0.12)) : 0;
      const b = rn * 7;
      rb.inst[b] = en[o]; rb.inst[b + 1] = en[o + 1]; rb.inst[b + 2] = en[o + 2];
      rb.inst[b + 3] = look.scale; rb.inst[b + 4] = en[o + 3];
      rb.inst[b + 5] = en[o + 9] * (!moving ? 0.42 : ai === 1 ? 9.0 : 5.0) + i * 2.1;
      rb.inst[b + 6] = look.role + 8 * look.variant + (ai === 2 ? 16 : 0) + (moving ? 64 : 0) + raise * 0.45;
      rn++;
    }
  }
  rb.n = rn;
  // Deterministic blood FX -> two dynamic buckets (droplets, ground stains).
  const fx = f32view(fxPtr, GAME_FX_MAX * GAME_FX_WORDS);
  const db = gp.dropBucket, stb = gp.stainBucket;
  let dn = 0, stn = 0;
  spriteCount = 0;
  for (let s = 0; s < GAME_FX_MAX; s++) {
    const o = s * GAME_FX_WORDS;
    const life = fx[o + 7];
    if (life <= 0) continue;
    const age = fx[o + 6], rem = Math.max(0, (life - age) / life), size = fx[o + 8], kind = fx[o + 9];
    if (kind < 0.5) {
      const b = dn * 7;
      db.inst[b] = fx[o]; db.inst[b + 1] = fx[o + 1]; db.inst[b + 2] = fx[o + 2];
      db.inst[b + 3] = size * (0.6 + (s % 5) * 0.18); db.inst[b + 4] = s * 1.7; db.inst[b + 5] = 0;
      db.inst[b + 6] = (s * 0.37) % 1;
      dn++;
    } else if (kind > 1.5) {
      const b = spriteCount * SPRITE_WORDS, dust = kind > 2.5;
      spriteTmp[b] = fx[o]; spriteTmp[b + 1] = fx[o + 1]; spriteTmp[b + 2] = fx[o + 2]; spriteTmp[b + 3] = size;
      spriteTmp[b + 4] = fx[o + 3]; spriteTmp[b + 5] = fx[o + 4]; spriteTmp[b + 6] = fx[o + 5];
      spriteTmp[b + 7] = dust ? rem * Math.min(1, age * 14) : rem;
      spriteTmp[b + 8] = dust ? 1 : 0; spriteTmp[b + 9] = (s * 0.37) % 1;
      spriteCount++;
    } else {
      const fade = Math.min(1, rem * 8);
      const b = stn * 7;
      stb.inst[b] = fx[o]; stb.inst[b + 1] = fx[o + 1]; stb.inst[b + 2] = fx[o + 2];
      stb.inst[b + 3] = size * (0.42 + 0.58 * fade); stb.inst[b + 4] = s * 0.93; stb.inst[b + 5] = 0;
      stb.inst[b + 6] = (s * 0.61) % 1;
      stn++;
    }
  }
  db.n = dn; stb.n = stn;
  // Contact shadow batch: grounds the third-person player and living raiders.
  let cc = 0;
  const cx = cam.pos[0], cz = cam.pos[2];
  const cMax2 = 92 * 92;
  if (charPack && effectiveView() === 'tpp' && cam.mode === 'walk' && st[6] > 0.5) {
    const b = cc * 5;
    contactTmp[b] = playerCur[0]; contactTmp[b + 1] = playerCur[1] + 0.045; contactTmp[b + 2] = playerCur[2];
    contactTmp[b + 3] = 0.46; contactTmp[b + 4] = 0.88;
    cc++;
  }
  for (let i = 0; i < gp.enemyCount && cc < CONTACT_MAX; i++) {
    const o = i * GAME_ENEMY_WORDS;
    if (en[o + 6] < 0.5) continue;
    const x = en[o], z = en[o + 2];
    const dx = x - cx, dz = z - cz;
    if (dx * dx + dz * dz > cMax2) continue;
    const variant = Math.round(en[o + 11]) % 3;
    const sc = RAIDER_LOOKS[variant].scale;
    const b = cc * 5;
    contactTmp[b] = x; contactTmp[b + 1] = en[o + 1] + 0.045; contactTmp[b + 2] = z;
    contactTmp[b + 3] = 0.52 * sc; contactTmp[b + 4] = 0.82;
    cc++;
  }
  contactCount = cc;
}

// Drain the Blood sound-event ring (state words 22..30) into Web Audio one-shots.
function pumpGameEvents() {
  if (!wasm) return;
  const st = gameState();
  const seq = Math.trunc(st[22]);
  if (seq < gameSeq) gameSeq = seq;
  let guard = 0;
  while (gameSeq < seq && guard++ < 12) {
    const cue = Math.round(st[23 + (gameSeq % 8)]);
    gameSeq++;
    if (!cue || !audio) continue;
    const pl = [playerCur[0], playerCur[1] + 1.4, playerCur[2]];
    const pos = (cue === CUE.SWING || cue === CUE.HIT || cue === CUE.KILL) && combatPos ? combatPos : pl;
    let gain = 0.92;
    if (cue === CUE.SLOT) gain = 0.5;
    else if (cue === CUE.EMPTY) gain = 0.55;
    else if (cue === CUE.GATHER || cue === CUE.TONIC || cue === CUE.CRATE || cue === CUE.BOARD) gain = 0.82;
    else if (cue === CUE.HURT || cue === CUE.SLIME_BITE) gain = 0.88;
    else if (cue === CUE.KILL || cue === CUE.QUEST_DONE) gain = 0.98;
    audio.playCue(cue, { position: pos, gain });
  }
  combatPos = null;
}

function showSubtitle(speaker, text, seconds = 4.2) {
  const el = document.getElementById('subtitle');
  if (!el) return;
  if (audio && !audio.subtitles) { hideSubtitle(); return; }
  const sp = document.getElementById('subtitleSpeaker'), tx = document.getElementById('subtitleText');
  if (sp) sp.textContent = speaker;
  if (tx) tx.textContent = text;
  el.classList.add('show');
  clearTimeout(subtitleTimer);
  subtitleTimer = setTimeout(() => el.classList.remove('show'), seconds * 1000);
}

function hideSubtitle() {
  clearTimeout(subtitleTimer);
  document.getElementById('subtitle')?.classList.remove('show');
}

const DUSTY_GROUND = new Set([CUE.FOOT_SNOW, CUE.FOOT_SAND, CUE.FOOT_DIRT]);
function surfaceCueAt(x, z, h) {
  if (preset === 3) return CUE.FOOT_SNOW;
  if (preset === 1) return CUE.FOOT_SAND;
  if (h < world.info[1] + 0.22) return CUE.FOOT_WATER;
  const road = world.roads && world.roads.data;
  if (road) {
    const N = GRID, size = world.info[0];
    const gx = Math.round((x / size + 0.5) * (N - 1)), gz = Math.round((z / size + 0.5) * (N - 1));
    if (gx >= 0 && gx < N && gz >= 0 && gz < N) {
      const k = (gz * N + gx) * 4;
      if (road[k + 1] > 110) return CUE.FOOT_COBBLE;
      if (road[k] > 90) return CUE.FOOT_DIRT;
    }
  }
  return CUE.FOOT_GRASS;
}

function playFootstep(x, h, z, sprinting) {
  if (!audio || !audio.started) return;
  footVariant++;
  const cue = surfaceCueAt(x, z, h);
  audio.playCue(cue, { variant: footVariant, gain: sprinting ? 0.60 : 0.46, position: [x, h + 1.2, z] });
}

// Project a world point with the same camera basis the renderer uses (no allocations in hot loops).
function projectPoint(wx, wy, wz) {
  // Cache the camera basis + viewport trig once per yaw/pitch/resize instead of per overlay point.
  const vw = window.innerWidth, vh = window.innerHeight;
  if (projCache.yaw !== cam.yaw || projCache.pitch !== cam.pitch || projCache.fov !== cam.fov || projCache.w !== vw || projCache.h !== vh) {
    projCache.yaw = cam.yaw; projCache.pitch = cam.pitch; projCache.fov = cam.fov; projCache.w = vw; projCache.h = vh;
    projCache.cy = Math.cos(cam.yaw); projCache.sy = Math.sin(cam.yaw);
    projCache.cp = Math.cos(cam.pitch); projCache.sp = Math.sin(cam.pitch);
    projCache.tanHalf = Math.tan(cam.fov * 0.5);
    projCache.aspect = vw / Math.max(1, vh);
  }
  const cy = projCache.cy, sy = projCache.sy, cp = projCache.cp, sp = projCache.sp;
  const dx = wx - cam.pos[0], dy = wy - cam.pos[1], dz = wz - cam.pos[2];
  const z = -dx * sy * cp + dy * sp - dz * cy * cp;
  if (z < 0.25) { projOut.ok = false; return projOut; }
  const x = dx * cy - dz * sy;
  const y = dx * sy * sp + dy * cp + dz * cy * sp;
  const ndcX = x / (z * projCache.tanHalf * projCache.aspect), ndcY = y / (z * projCache.tanHalf);
  projOut.x = (ndcX * 0.5 + 0.5) * vw;
  projOut.y = (1 - (ndcY * 0.5 + 0.5)) * vh;
  projOut.ok = ndcX > -1.12 && ndcX < 1.12 && ndcY > -1.12 && ndcY < 1.12;
  return projOut;
}

function buildOverlayElements() {
  const npWrap = document.getElementById('nameplates');
  const mobWrap = document.getElementById('mobBars');
  const floatWrap = document.getElementById('floatLayer');
  if (!mobWrap || !scene || !scene.gameplay) return;
  if (npWrap) npWrap.textContent = '';
  mobWrap.textContent = '';
  nameplateEls = []; mobEls = [];
  const gp = scene.gameplay;
  for (let i = 0; i < gp.enemyCount; i++) {
    const el = document.createElement('div');
    el.className = 'mob';
    const nm = document.createElement('span'); nm.className = 'mob-name'; nm.textContent = RAIDER_NAMES[i % 3];
    const bar = document.createElement('span'); bar.className = 'mob-bar';
    const fill = document.createElement('b'); bar.appendChild(fill);
    el.append(nm, bar); mobWrap.appendChild(el);
    mobEls.push({ el, fill, x: NaN, y: NaN, op: -1, w: -1, show: false, windup: false });
  }
  if (floatWrap && floatEls.length === 0) {
    for (let i = 0; i < 12; i++) {
      const el = document.createElement('div');
      el.className = 'float-text';
      el.addEventListener('animationend', () => { el.classList.remove('run'); });
      floatWrap.appendChild(el);
      floatEls.push(el);
    }
  }
  overlayLast = 0;
}

function hideOverlays() {
  for (const r of nameplateEls) if (r.show) { r.el.style.visibility = 'hidden'; r.show = false; r.x = NaN; r.y = NaN; r.op = -1; }
  for (const r of mobEls) if (r.show) { r.el.style.visibility = 'hidden'; r.show = false; r.x = NaN; r.y = NaN; r.op = -1; }
  overlayLast = 0;
}

const PLATE_HEIGHT = 2.0;
function placePlate(r, x, y) {
  if (Math.abs(x - r.x) < 0.25 && Math.abs(y - r.y) < 0.25) return;
  r.el.style.transform = `translate3d(${x.toFixed(1)}px,${y.toFixed(1)}px,0)`;
  r.x = x; r.y = y;
}

// Shown plates follow their raider every frame; which plates show, and their bars, update at ~14 Hz.
function trackPlates() {
  const en = gameEnemiesView();
  if (!en) return;
  for (let i = 0; i < mobEls.length; i++) {
    if (!mobEls[i].show) continue;
    const o = i * GAME_ENEMY_WORDS;
    const p = projectPoint(en[o], en[o + 1] + PLATE_HEIGHT, en[o + 2]);
    if (p.ok) placePlate(mobEls[i], p.x, p.y);
  }
}

function refreshOverlays() {
  if (!scene || !scene.gameplay) return;
  const now = performance.now();
  if (now - overlayLast < 70) { trackPlates(); return; }
  overlayLast = now;
  const st = gameState();
  const active = cam.mode === 'walk';
  const vw = window.innerWidth;
  const en = gameEnemiesView();
  const shown = [];
  for (let i = 0; i < mobEls.length; i++) {
    const r = mobEls[i];
    let show = false, sx = 0, sy = 0, op = 0, hpFrac = 0, windup = false, dist = 0;
    if (active && en) {
      const o = i * GAME_ENEMY_WORDS;
      if (en[o + 6] > 0.5) {
        const dx = en[o] - cam.pos[0], dz = en[o + 2] - cam.pos[2];
        const d2 = dx * dx + dz * dz;
        const hp = en[o + 4], maxHp = Math.max(1, en[o + 5]);
        const ai = Math.round(en[o + 12]);
        const engaged = ai >= 1 && ai <= 4;
        // Plates stay on raiders in the fight, hurt raiders, or close ones; idle patrols stay clean.
        const wanted = engaged || hp < maxHp - 0.5 || d2 < 56 || st[6] < 0.5;
        if (d2 < 576 && wanted) {
          const p = projectPoint(en[o], en[o + 1] + PLATE_HEIGHT, en[o + 2]);
          if (p.ok && p.x > 44 && p.x < vw - 44 && p.y > 54 && !sightBlocked(cam.pos, en[o], en[o + 1] + 1.7, en[o + 2])) {
            sx = p.x; sy = p.y; dist = Math.sqrt(d2);
            op = Math.max(0.3, Math.min(1, 1.35 - dist / 22)); show = true;
            hpFrac = Math.max(0, Math.min(1, hp / maxHp));
            windup = ai === 2;
          }
        }
      }
    }
    if (show) {
      if (!r.show) { r.el.style.visibility = 'visible'; r.show = true; r.clash = false; r.el.classList.remove('clash'); }
      placePlate(r, sx, sy);
      if (Math.abs(op - r.op) > 0.04) { r.el.style.opacity = op.toFixed(2); r.op = op; }
      const wPct = Math.round(hpFrac * 100);
      if (wPct !== r.w) { r.fill.style.width = wPct + '%'; r.w = wPct; }
      if (windup !== r.windup) { r.el.classList.toggle('windup', windup); r.windup = windup; }
      shown.push({ r, x: sx, y: sy, dist });
    } else if (r.show) {
      r.el.style.visibility = 'hidden'; r.show = false; r.x = NaN; r.y = NaN; r.op = -1;
      if (r.windup) { r.el.classList.remove('windup'); r.windup = false; }
      if (r.clash) { r.el.classList.remove('clash'); r.clash = false; }
    }
  }
  // Declutter: when two plated raiders stand close on screen, keep only the nearest plate so
  // labels and bars never merge into one unreadable strip.
  shown.sort((a, b) => a.dist - b.dist);
  const occupied = [];
  for (const m of shown) {
    const clash = occupied.some((q) => Math.abs(q.x - m.x) < 96 && Math.abs(q.y - m.y) < 26);
    if (!clash) occupied.push({ x: m.x, y: m.y });
    if (clash !== !!m.r.clash) { m.r.el.classList.toggle('clash', clash); m.r.clash = clash; }
  }
}

function spawnFloat(text, kind, sx, sy) {
  if (floatEls.length === 0) return;
  const el = floatEls[floatNext++ % floatEls.length];
  el.textContent = text;
  el.className = 'float-text ' + kind;
  el.style.left = Math.max(34, Math.min(window.innerWidth - 34, sx)).toFixed(1) + 'px';
  el.style.top = Math.max(44, Math.min(window.innerHeight - 150, sy)).toFixed(1) + 'px';
  void el.offsetWidth;
  el.classList.add('run');
  // Fallback cleanup covers reduced-motion (no animationend) and rapid pool reuse.
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('run'), 920);
}

function spawnFloatWorld(text, kind, wx, wy, wz) {
  const p = projectPoint(wx, wy, wz);
  if (p.ok) spawnFloat(text, kind, p.x, p.y);
}

function spawnFloatCenter(text, kind, dx = 0, dy = 0) {
  spawnFloat(text, kind, window.innerWidth * 0.5 + dx, window.innerHeight * 0.5 + dy);
}

function triggerKillFlash() {
  const el = document.getElementById('killFlash');
  if (!el) return;
  el.classList.add('show');
  clearTimeout(killFlashTimer);
  killFlashTimer = setTimeout(() => el.classList.remove('show'), 85);
}

function showToast(msg, cls = '') {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.className = 'toast show' + (cls ? ' ' + cls : '');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.className = 'toast' + (cls ? ' ' + cls : ''); }, 2000 + msg.length * 35);
}

function bearingTo(dx, dz) {
  const c = Math.cos(cam.yaw), s = Math.sin(cam.yaw);
  return Math.atan2(dx * c - dz * s, -dx * s - dz * c);
}

let hitDirTimer = 0, waveCallTimer = 0;
// Points at an attacker the player cannot already see in front of them.
function showHitDirection() {
  const el = document.getElementById('hitDir');
  const en = gameEnemiesView();
  if (!el || !en) return;
  let best = Infinity, bx = 0, bz = 0;
  for (let i = 0; i < scene.gameplay.enemyCount; i++) {
    const o = i * GAME_ENEMY_WORDS;
    if (en[o + 6] < 0.5) continue;
    const dx = en[o] - playerCur[0], dz = en[o + 2] - playerCur[2];
    const ai = Math.round(en[o + 12]);
    const d = Math.hypot(dx, dz) + (ai === 2 || ai === 3 ? 0 : 6);
    if (d < best) { best = d; bx = dx; bz = dz; }
  }
  const angle = bearingTo(bx, bz);
  if (best === Infinity || Math.abs(angle) < 0.6) return;
  el.style.transform = `rotate(${angle.toFixed(3)}rad)`;
  el.classList.add('show');
  clearTimeout(hitDirTimer);
  hitDirTimer = setTimeout(() => el.classList.remove('show'), 700);
}

function hideWaveCall() {
  clearTimeout(waveCallTimer);
  document.getElementById('waveCall')?.classList.remove('show');
}

function callWave(title, text) {
  const el = document.getElementById('waveCall');
  if (!el) return;
  document.getElementById('waveCallTitle').textContent = title;
  document.getElementById('waveCallText').textContent = text;
  el.classList.add('show');
  clearTimeout(waveCallTimer);
  waveCallTimer = setTimeout(hideWaveCall, 2600);
  const flag = document.getElementById('pennant');
  if (flag) { flag.classList.remove('drop'); void flag.offsetWidth; flag.classList.add('drop'); }
}

function raidersAlive() {
  const en = gameEnemiesView();
  let n = 0;
  if (en) for (let i = 0; i < scene.gameplay.enemyCount; i++) if (en[i * GAME_ENEMY_WORDS + 6] >= 0.5) n++;
  return n;
}

function raiderCount(n) { return n === 1 ? '1 raider' : n + ' raiders'; }

let tallyKey = '';
function drawTally(alive, size) {
  const key = alive + '/' + size;
  const el = document.getElementById('questTally');
  if (!el || key === tallyKey) return;
  tallyKey = key;
  let marks = '';
  for (let i = 0; i < size; i++) {
    const x = 4 + i * 15, down = i >= alive;
    marks += `<path${down ? ' class="down"' : ''} d="M${x + 3} 2 ${x} 24"/>`;
    if (down) marks += `<path class="strike" d="M${x - 5} 18 ${x + 8} 8"/>`;
  }
  const w = size * 15 + 4;
  el.setAttribute('viewBox', `0 0 ${w} 26`);
  el.setAttribute('width', String(w));
  el.innerHTML = marks;
}

function flashHit(kill) {
  const el = document.getElementById('hitmark');
  if (!el) return;
  el.classList.remove('show', 'kill');
  void el.offsetWidth;
  el.classList.add('show');
  if (kill) el.classList.add('kill');
  clearTimeout(hitTimer);
  hitTimer = setTimeout(() => el.classList.remove('show', 'kill'), 190);
}

function playSlash() {
  const el = document.getElementById('slash');
  if (!el) return;
  el.classList.remove('swing');
  void el.offsetWidth;
  el.classList.add('swing');
}

function checkQuestProgress(_prevQ, _prevLoop) { /* combat waves replace the old bounty chain */ }

function findGameTarget() { return null; }

function refreshGameTarget() {
  const cross = document.getElementById('crosshair');
  if (cross && scene && scene.gameplay) {
    let combat = false;
    const en = gameEnemiesView();
    if (en && cam.mode === 'walk' && gameState()[6] > 0.5) {
      const fx = -Math.sin(cam.yaw), fz = -Math.cos(cam.yaw);
      for (let i = 0; i < scene.gameplay.enemyCount; i++) {
        const o = i * GAME_ENEMY_WORDS;
        if (en[o + 6] < 0.5) continue;
        const dx = en[o] - playerCur[0], dz = en[o + 2] - playerCur[2];
        const d = Math.hypot(dx, dz);
        if (d < 6.5 && d > 0.05 && (dx * fx + dz * fz) / d > 0.45) { combat = true; break; }
      }
    }
    cross.classList.toggle('combat', combat);
  }
}

function useGameTarget() { /* no interactables in the combat game */ }

function selectGameSlot(_slot) { /* weapon-only combat: slots removed */ }
function cycleGameSlot(_dir) {}
function useSelectedItem() { /* items removed: guard and fight */ }

function tryAttack() {
  if (!wasm || cam.mode !== 'walk' || !scene || !scene.gameplay) return;
  const st = gameState();
  if (st[6] < 0.5) return;
  const enBefore = gameEnemiesView();
  const before = new Float32Array(scene.gameplay.enemyCount * 5);
  for (let i = 0; i < scene.gameplay.enemyCount; i++) {
    const o = i * GAME_ENEMY_WORDS;
    before[i * 5] = enBefore[o + 6]; before[i * 5 + 1] = enBefore[o + 4];
    before[i * 5 + 2] = enBefore[o]; before[i * 5 + 3] = enBefore[o + 1]; before[i * 5 + 4] = enBefore[o + 2];
  }
  combatPos = null;
  const ev = Number(wasm.vespera_game_attack(gameStatePtr, GAME_STATE_WORDS, gameEnemiesPtr, GAME_MAX_ENEMIES * GAME_ENEMY_WORDS,
    BigInt(scene.gameplay.enemyCount), playerCur[0], playerCur[2], cam.yaw));
  if (ev === 8) return;
  TUTORIAL_FLAGS.fire = true;
  attackKick = Math.min(1.2, attackKick + (Math.round(gameState()[31]) === 2 ? 0.85 : 0.5));
  if (effectiveView() === 'fpp') playSlash();
  if (ev & 1) {
    const en = gameEnemiesView();
    for (let i = 0; i < scene.gameplay.enemyCount; i++) {
      const b = i * 5;
      if (before[b] < 0.5) continue;
      const o = i * GAME_ENEMY_WORDS;
      const killed = en[o + 6] < 0.5;
      const damaged = en[o + 4] < before[b + 1] - 0.01;
      if (!killed && !damaged) continue;
      const dmg = Math.max(1, Math.round(before[b + 1] - en[o + 4]));
      const ex = before[b + 2], ey = before[b + 3], ez = before[b + 4];
      const kind = killed ? 1 : 0;
      const hx = ex - playerCur[0], hz = ez - playerCur[2], hl = Math.hypot(hx, hz) || 1;
      fxBurst(kind, ex, ey + 0.75, ez, hx, hz, kind ? 1.6 : 1.0);
      fxBurst(FX_BURST.SPARKS, ex - hx / hl * 0.32, ey + 1.15, ez - hz / hl * 0.32, -hx, -hz, killed ? 1.0 : 0.7);
      if (killed) fxBurst(FX_BURST.DUST, ex, ey, ez, hx, hz, 1.2);
      if (!combatPos) combatPos = [ex, ey + 0.85, ez];
      spawnFloatWorld(killed ? 'Slain' : String(dmg), kind ? 'kill' : 'dmg', ex, ey + 1.85, ez);
      if (killed) triggerKillFlash();
    }
    flashHit((ev & 2) !== 0);
    cam.pitch = Math.min(1.45, cam.pitch + 0.006);
  }
  pumpGameEvents();
  refreshHud(true);
}

function refreshHud(force = false) {
  if (!wasm || !scene) return;
  const now = performance.now();
  if (!force && now - hudLast < 90) return;
  hudLast = now;
  const st = gameState();
  const hp = Math.max(0, Math.round(st[0])), hpMax = Math.max(1, Math.round(st[1]));
  const pct = Math.max(0, Math.min(1, st[0] / hpMax));
  const bar = document.getElementById('hpBar');
  if (bar) {
    bar.style.width = (pct * 100).toFixed(1) + '%';
    bar.classList.toggle('struck', st[4] > 0.02);
  }
  const setText = (id, val) => { const el = document.getElementById(id); if (el && el.textContent !== val) el.textContent = val; };
  const dead = st[6] < 0.5;
  const low = !dead && pct < 0.34;
  setText('hpText', String(hp));
  document.getElementById('vitals')?.classList.toggle('low', low);
  document.getElementById('lowEdge')?.classList.toggle('show', low);
  const wave = Math.round(st[11]) + 1;
  const alive = Math.round(st[12]);
  const waveSize = Math.max(1, Math.round(st[9]) || scene.gameplay?.enemyCount || 8);
  const nextT = Math.max(0, st[13]);
  let nearest = Infinity, bearing = 0;
  const en = gameEnemiesView();
  if (en && scene.gameplay) {
    for (let i = 0; i < scene.gameplay.enemyCount; i++) {
      const o = i * GAME_ENEMY_WORDS;
      if (en[o + 6] < 0.5) continue;
      const dx = en[o] - playerCur[0], dz = en[o + 2] - playerCur[2];
      const d = Math.hypot(dx, dz);
      if (d < nearest) { nearest = d; bearing = bearingTo(dx, dz); }
    }
  }
  setText('questProgress', String(wave));
  document.getElementById('pennant')?.classList.toggle('long', wave > 99);
  drawTally(alive, waveSize);
  const arrow = document.getElementById('nearArrow');
  if (arrow) arrow.style.display = alive > 0 ? '' : 'none';
  if (alive > 0) {
    setText('questTitle', raiderCount(alive) + ' left');
    setText('questReward', Number.isFinite(nearest) ? `Nearest ${Math.max(1, Math.round(nearest))} m` : 'Listen for them');
    if (arrow) arrow.style.transform = `rotate(${bearing.toFixed(2)}rad)`;
  } else {
    setText('questTitle', 'Wave cleared');
    setText('questReward', `Next wave in ${Math.ceil(nextT)} s`);
  }
  const hurtEl = document.getElementById('hurt');
  if (hurtEl) hurtEl.style.opacity = dead ? '0' : Math.min(1, Math.max(0, st[4] / 0.36)).toFixed(2);
  document.getElementById('gameHud')?.classList.toggle('dead', dead);
  document.getElementById('death')?.classList.toggle('show', dead);
  if (dead) { hideWaveCall(); setText('deathText', `Back in the village in ${Math.max(1, Math.ceil(st[7]))} s`); }
}

window.addEventListener('keydown', (e) => {
  if (e.repeat || cam.mode !== 'walk' || isTypingTarget(e.target)) return;
  if (e.target && e.target.tagName === 'BUTTON' && e.code === 'Space') return;
  if (e.code === 'Space') {
    e.preventDefault();
    const st = gameState();
    if (st[6] > 0.5) {
      jumpPulse = Math.max(jumpPulse, 0.16);
      if (f32view(playerPtr, 8)[4] > 0.5) audio?.playCue(CUE.JUMP, { gain: 0.48, position: [playerCur[0], playerCur[1] + 1.2, playerCur[2]] });
    }
    return;
  }
  else if (e.code === 'KeyC') { e.preventDefault(); crouch = !crouch; syncCrouchUI(); audio?.ui('click'); }
  else if (e.code === 'KeyV') { e.preventDefault(); toggleView(); }
});
document.addEventListener('mousedown', (e) => {
  if (cam.mode !== 'walk' || isTypingTarget(e.target)) return;
  const t = e.target;
  if (t && t.closest && t.closest('.bar, .settings') && e.button === 0) return;
  if (e.button === 0) {
    // Fire works with pointer lock or through the drag-look / no-lock fallback.
    if (pointerLocked || t === canvas || t === document.body) {
      e.preventDefault(); fireHeld = true; tryAttack();
    }
  } else if (e.button === 2) {
    if (t && t.closest && t.closest('.settings')) return;
    e.preventDefault(); aimMouse = true; syncAimUI();
  }
});
document.addEventListener('mouseup', (e) => {
  if (e.button === 0) fireHeld = false;
  else if (e.button === 2) { aimMouse = false; syncAimUI(); }
});
document.addEventListener('contextmenu', (e) => {
  if (cam.mode !== 'walk') return;
  const t = e.target;
  if (t && t.closest && t.closest('.settings')) return;
  e.preventDefault();
});

// ---------------------------------------------------------------------------------------------
// World rebuild + HUD
// ---------------------------------------------------------------------------------------------
function rebuildScene(preset, seed) {
  charNear.length = 0; charVisible.length = 0; charSlots.length = 0;
  releasePointerLock();
  resetInputState();
  crouchBlend = 0; playerGrounded = true; playerMoving = false; playerSprinting = false;
  playerFacingYaw = null; playerSwing.remaining = 0; playerSwing.clip = ''; playerSwingSerial = 0;
  syncWorldUrl();
  world = generateWorld(preset, seed);
  sunTime = landing ? LANDING_HOUR : 7.2;
  updateAtmosphere();
  let peakH = -1e9, peakX = 0, peakZ = 0;
  for (let gx = 0; gx < GRID; gx++) for (let gz = 0; gz < GRID; gz++) {
    const h = world.heights[gx * GRID + gz];
    if (h > peakH) { peakH = h; peakX = (gx / (GRID - 1) - 0.5) * world.info[0]; peakZ = (gz / (GRID - 1) - 0.5) * world.info[0]; }
  }
  // Collision world: oriented boxes for buildings/fences/wells + cylinders for trunks, lamps and rocks.
  const colliders = [];
  const lamps = [];
  for (let i = 0; i < world.count; i++) {
    const o = i * 8;
    const x = world.instances[o], y = world.instances[o + 1], z = world.instances[o + 2];
    const sc = world.instances[o + 3], rot = world.instances[o + 4];
    const kind = Math.round(world.instances[o + 5]);
    if (kind === 7 || kind === 8) {
      colliders.push({ t: 1, x, z, hx: (kind === 7 ? 2.47 : 3.77) * sc, hz: (kind === 7 ? 2.17 : 2.67) * sc, rot, top: y + (kind === 7 ? 5.75 : 6.85) * sc });
      const c = Math.cos(rot), sn = Math.sin(rot), off = (kind === 7 ? 2.7 : 3.1) * sc;
      lamps.push({ x: x + sn * off, y: y + (kind === 7 ? 2.6 : 3.0) * sc, z: z + c * off, i: 0.24 });
    } else if (kind === 12) {
      const c = Math.cos(rot), sn = Math.sin(rot);
      colliders.push({ t: 0, x, z, r: 0.28 * sc, top: y + 3.2 * sc });
      lamps.push({ x: x + sn * 0.56 * sc, y: y + 2.52 * sc, z: z + c * 0.56 * sc, i: 0.88 });
    } else if (kind === 14) {
      colliders.push({ t: 0, x, z, r: 2.15 * sc, top: y + 11.6 * sc });
      lamps.push({ x, y: y + 9.55 * sc, z, i: 1.0 });
    } else if (kind === 9) {
      colliders.push({ t: 1, x, z, hx: 1.9 * sc, hz: 1.9 * sc, rot, top: y + 8.8 * sc });
    } else if (kind === 10) {
      colliders.push({ t: 0, x, z, r: 1.42 * sc, top: y + 3.6 * sc });
    } else if (kind === 13) {
      colliders.push({ t: 0, x, z, r: 1.15 * sc, top: y + 1.8 * sc });
    } else if (kind === 11) {
      colliders.push({ t: 1, x, z, hx: 1.22 * sc, hz: 0.16 * sc, rot, top: y + 1.15 * sc });
    } else if (kind === 0 || kind === 1) {
      colliders.push({ t: 0, x, z, r: (kind === 0 ? 0.34 : 0.42) * sc, top: y + (kind === 0 ? 9.6 : 7.2) * sc });
    } else if (kind === 2 || kind === 3) {
      colliders.push({ t: 0, x, z, r: (kind === 2 ? 0.85 : 1.10) * sc, top: y + (kind === 2 ? 1.4 : 2.6) * sc });
    } else if (kind === 20) {
      colliders.push({ t: 0, x, z, r: 0.42 * sc, top: y + 6.2 * sc });
    } else if (kind === 22) {
      colliders.push({ t: 0, x, z, r: 0.58 * sc, top: y + 8.5 * sc });
    } else if (kind === 27) {
      colliders.push({ t: 1, x, z, hx: 1.65 * sc, hz: 0.42 * sc, rot, top: y + 0.95 * sc });
    }
  }
  scene = {
    peak: { x: peakX, z: peakZ, h: peakH },
    terrain: buildTerrain(world.heights),
    water: buildWater(world.info[0]),
    props: buildInstanceVAOs(world.instances, world.count),
    fx: buildFxVAOs(world.instances, world.count),
    colliders,
    colliderGrid: buildColliderGrid(colliders, world.info[0]),
    lamps,
  };
  shadowCached = false;
  horizonValid = false; horizonReady = false;
  if (!heightUpload) heightUpload = new Float32Array(GRID * GRID);
  for (let gx = 0; gx < GRID; gx++) for (let gz = 0; gz < GRID; gz++) heightUpload[gz * GRID + gx] = world.heights[gx * GRID + gz];
  if (!heightTex) heightTex = texture2D(GRID, GRID, gl.R32F, gl.RED, gl.FLOAT, gl.NEAREST);
  gl.bindTexture(gl.TEXTURE_2D, heightTex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, GRID, GRID, 0, gl.RED, gl.FLOAT, heightUpload);
  // Road / plaza mask texture (LinearMipmap so distant roads stay crisp without aliasing).
  if (!roadTex) {
    roadTex = texture2D(GRID, GRID, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  }
  gl.bindTexture(gl.TEXTURE_2D, roadTex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  stainGround(world.roads.data, world.instances, world.count, world.info[0]);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, GRID, GRID, 0, gl.RGBA, gl.UNSIGNED_BYTE, world.roads.data);
  gl.generateMipmap(gl.TEXTURE_2D);
  // Start above the terrain at the scenic centre.
  cineT = 0;
  landingT = 0;
  cam.mode = 'cine';
  cam.pos = [0, groundAt(0, 0) + 24, 120];
  if (GAME_UI) { inLobby = true; paused = false; tutorialActive = false; document.body.classList.remove('paused'); }
  document.body.dataset.mode = GAME_UI ? 'lobby' : 'cine';
  document.querySelectorAll('#modes button').forEach((c) => c.classList.toggle('on', c.dataset.mode === 'cine'));
  if (IS_TOUCH && !GAME_UI) setBarOpen(true);
  // Reset lighting to the preset's own time of day.
  wasm.vespera_boids_init(BigInt(preset), BigInt(seed), boidsPtr, BOIDS_N * 8, BigInt(BOIDS_N));
  // Reset the Blood combat layer: the player, first raid wave and blood FX pools.
  wasm.vespera_game_init(gameStatePtr, GAME_STATE_WORDS);
  const spawn0 = pickWalkSpawn(world.sites[0], world.sites[1]);
  const gpEnemyN = Number(wasm.vespera_game_enemies_init(BigInt(preset), BigInt(seed), spawn0[0], spawn0[1], gameEnemiesPtr, GAME_MAX_ENEMIES * GAME_ENEMY_WORDS, BigInt(GAME_MAX_ENEMIES)));
  wasm.vespera_fx_init(fxPtr, GAME_FX_MAX * GAME_FX_WORDS, BigInt(GAME_FX_MAX));
  gameSeq = 0; footAccum = 0; combatPos = null; hideSubtitle();
  const dropBucket = makeGameplayBucket(32, GAME_FX_MAX);
  const stainBucket = makeGameplayBucket(33, GAME_FX_MAX);
  const raiderBucket = makeGameplayBucket(31, GAME_MAX_ENEMIES);
  scene.props.push(raiderBucket, dropBucket, stainBucket);
  scene.gameplay = { nodeCount: 0, enemyCount: gpEnemyN, npcCount: 0, raiderBucket, dropBucket, stainBucket, interactables: [] };
  enemyPreX.fill(0); enemyPreZ.fill(0);
  settleEnemyBodies(spawn0[0], spawn0[1], false);
  gameTarget = null;
  buildOverlayElements();
  syncGameplayProps();
  refreshGameTarget();
  refreshHud(true);
  const worldNameEl = document.getElementById('worldName');
  if (worldNameEl) worldNameEl.textContent = realmName();
  const timeEl = document.getElementById('time');
  if (timeEl) timeEl.value = String(sunTime);
  if (GAME_UI) updateLobbyUI();
  window.VESPERA = {
    cam, get world() { return world; },
    heightAt: terrainAt,
    setTime: (h) => { sunTime = h; updateAtmosphere(); },
    occlusion: (on) => { occEnabled = !!on; },
    freeze: (on) => { freezeAnim = !!on; freezeAnimSet = false; },
    stats: () => ({ culled: lastCulled, tris: lastTris, draws: lastDraws }),
    // With ?gpu=1: median GPU milliseconds over n frames, optionally with passes left out.
    gpu: async (skip = [], n = 40) => {
      skipPass.clear(); for (const pass of skip) skipPass.add(pass);
      await new Promise((done) => setTimeout(done, 250));
      gpuSamples = [];
      const limit = performance.now() + 6000;
      while (gpuSamples.length < n && performance.now() < limit) await new Promise((done) => setTimeout(done, 50));
      skipPass.clear();
      const sorted = gpuSamples.slice().sort((x, y) => x - y);
      return sorted.length ? Math.round(sorted[sorted.length >> 1] * 10) / 10 : null;
    },
    quality: () => ({ tier: QUALITY, resScale, dprCap: QCFG.dprCap, shadow: SHADOW_SIZE, reflection: QCFG.reflection, ao: QCFG.ao, bloom2: QCFG.bloom2, hdr: HDR_OK, npcDist: QCFG.npcDist }),
    experience: GAME_UI ? 'game' : 'demo',
    lobby: () => ({ inLobby, paused, tutorialActive, tutorialIdx, tutorialDone, preset }),
    dismissTutorial: () => { skipTutorial(true); },
    returnToLobby: () => { if (GAME_UI) returnToLobby(); },
    sun: () => sunDir.slice(),
    player: () => playerCur.slice(),
    teleport: (x, z, yaw) => {
      const r = resolveCollisions(x, z);
      const gy = groundAt(r[0], r[1]);
      const pr = f32view(playerPtr, 8);
      pr.set([r[0], gy, r[1], 0, 1, 0, 0, 0]);
      playerPrev = [r[0], gy, r[1]]; playerCur = [r[0], gy, r[1]];
      cam.pos = [r[0], gy + 1.7, r[1]];
      if (yaw !== undefined) cam.yaw = yaw;
    },
    boids: () => Array.from(f32view(boidsPtr, BOIDS_N * 8)),
    // What the last frame actually drew: camera, bodies and feet, for judging motion frame by frame.
    motion: () => ({
      cam: [...cam.pos, cam.yaw, cam.pitch], res: resScale,
      bodies: charVisible.map((c) => ({
        id: c.isPlayer ? 'player' : c.id, clip: c.inst.clip, pos: [c.mat[12], c.mat[13], c.mat[14]],
        yaw: Math.atan2(c.mat[2], c.mat[0]),
        joints: ['foot_l', 'foot_r', 'ball_l', 'ball_r', 'hand_r', 'Head'].map((name) => jointPoint(c, name)),
      })),
    }),
    game: () => ({
      state: Array.from(f32view(gameStatePtr, GAME_STATE_WORDS)),
      enemies: Array.from(f32view(gameEnemiesPtr, GAME_MAX_ENEMIES * GAME_ENEMY_WORDS)),
      nodes: Array.from(f32view(gameNodesPtr, GAME_MAX_NODES * GAME_NODE_WORDS)),
      npcs: Array.from(f32view(npcPtr, scene.gameplay.npcCount * GAME_NPC_WORDS)),
      fx: Array.from(f32view(fxPtr, GAME_FX_MAX * GAME_FX_WORDS)),
      target: gameTarget ? { ...gameTarget } : null,
    }),
    audio: () => audio ? audio.debug() : null,
    models: () => charPack ? {
      loaded: true, active: charVisible.length,
      files: Object.keys(charPack.models), clips: Object.keys(charPack.clips),
      tris: charVisible.reduce((s, c) => s + c.inst.model.tris, 0),
      rows: charVisible.map((c) => ({ row: c.row, model: c.inst.model.key, colorway: c.colorway, clip: c.inst.clip, player: !!c.isPlayer, mats: c.inst.model.prims.map((p) => p.variants.map((v) => v.name)) })),
    } : { loaded: false, active: 0 },
    view: () => ({ mode: viewMode, effective: effectiveView(), aim: isAiming(), crouch, touch: IS_TOUCH, fov: cam.fov }),
    setView: (m) => {
      viewMode = m === 'fpp' ? 'fpp' : 'tpp';
      try { localStorage.setItem('vespera.view.v1', viewMode); } catch (_) { /* ignore */ }
      syncViewUI();
      return effectiveView();
    },
    controls: () => ({
      crouch, aimTouch, aimMouse, fireHeld, pointerLocked,
      joy: { active: moveJoy.active, x: moveJoy.x, y: moveJoy.y, mag: moveJoy.mag },
      fov: cam.fov, view: effectiveView(), touch: IS_TOUCH,
      grounded: playerGrounded, moving: playerMoving, sprinting: playerSprinting,
    }),
    wardrobe: () => ({ skin: SKINS[selectedSkin].id, outfit: SKINS[selectedSkin].outfit, blade: SKINS[selectedSkin].blade, index: selectedSkin }),
    setSkin: (i) => { setSkin(i, true); return SKINS[selectedSkin].id; },
  };
}

const DEFAULT_SEEDS = [42, 3, 1, 1337, 2718];
function setAniso(tex) {
  const ext = gl.getExtension('EXT_texture_filter_anisotropic');
  if (!ext) return;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
}

const urlParams = new URLSearchParams(location.search);
function parseSeedParam(v) {
  if (v == null || v === '') return null;
  const n = Number(v);
  if (!Number.isFinite(n) || n < 0) return null;
  return Math.floor(n) >>> 0;
}
const urlPreset = parseSeedParam(urlParams.get('preset'));
const urlSeed = parseSeedParam(urlParams.get('seed'));
let preset = (urlPreset != null && urlPreset >= 0 && urlPreset < DEFAULT_SEEDS.length) ? urlPreset : 0;
let seed = urlSeed != null ? urlSeed : DEFAULT_SEEDS[preset];

function syncWorldUrl() {
  try {
    const u = new URL(location.href);
    u.searchParams.set('preset', String(preset));
    u.searchParams.set('seed', String(seed >>> 0));
    history.replaceState(null, '', u.pathname + '?' + u.searchParams.toString());
  } catch (_) { /* ignore */ }
}

async function copyWorldLink() {
  syncWorldUrl();
  const url = location.href;
  if (IS_TOUCH && navigator.share) {
    try {
      await navigator.share({
        title: 'Vespera Realms',
        text: 'Fight the raiders in this ' + realmName() + ' world.',
        url,
      });
      return;
    } catch (_) { /* user cancelled or unsupported — fall back to copy */ }
  }
  try {
    await navigator.clipboard.writeText(url);
    showToast('Link copied', 'ok');
  } catch (_) {
    const ta = document.createElement('textarea');
    ta.value = url; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); showToast('Link copied', 'ok'); }
    catch { showToast('Could not copy. The link is in your address bar', 'bad'); }
    ta.remove();
  }
}
const forceFullRes = location.search.includes('res=1');
let resScale = forceFullRes ? 1.0 : QCFG.resStart;
let lastResChange = 0;

// Keep HUD overlays clear of the bottom control bar when it wraps (small screens / narrow windows).
function layoutHud() {
  const bar = document.querySelector('.bar');
  if (!bar) return;
  const h = Math.ceil(bar.getBoundingClientRect().height);
  document.documentElement.style.setProperty('--bar-h', h + 'px');
}
let walkHintShown = false;
function setBarOpen(open) {
  document.body.classList.toggle('bar-open', !!open);
  const bt = document.getElementById('barToggle');
  if (bt) {
    bt.setAttribute('aria-expanded', open ? 'true' : 'false');
    bt.textContent = open ? 'Done' : 'Options';
  }
  layoutHud();
  requestAnimationFrame(layoutHud);
}

function setMode(m) {
  landing = false;
  if (m !== 'walk') releasePointerLock();
  resetInputState();
  cam.mode = m;
  document.body.dataset.mode = m;
  document.querySelectorAll('#modes button').forEach((c) => c.classList.toggle('on', c.dataset.mode === m));
  if (IS_TOUCH && !GAME_UI) setBarOpen(m !== 'walk');
  if (m === 'walk') {
    // Spawn on the main village plaza, facing the well and houses.
    const st = world.sites;
    const sx = st[0], sz = st[1];
    const [x, z] = pickWalkSpawn(sx, sz);
    const fr = f32view(playerPtr, 8);
    const gy = groundAt(x, z);
    fr.set([x, gy, z, 0, 1, 0, 0, 0]);
    playerPrev = [x, gy, z]; playerCur = [x, gy, z];
    cam.pos = [x, gy + 1.7, z];
    cam.yaw = Math.atan2(-(sx - x), -(sz - z));
    cam.pitch = -0.04;
    cam.fov = 58 * Math.PI / 180;
    crouchBlend = 0; playerGrounded = true; playerMoving = false; playerSprinting = false;
    viewBob = 0; viewMove = 0;
    if (!walkHintShown && !GAME_UI) {
      walkHintShown = true;
      showToast(IS_TOUCH ? 'Left stick walks, drag the view to look' : 'W A S D to walk, left click to strike, right click to guard');
    }
    if (!IS_TOUCH) {
      try { const pl = canvas.requestPointerLock?.(); if (pl && pl.catch) pl.catch(() => {}); } catch (_) { /* drag look fallback */ }
    }
  } else if (m === 'fly') {
    cam.pos[1] = Math.max(cam.pos[1], groundAt(cam.pos[0], cam.pos[2]) + 12);
  }
  updateHintText();
  syncCrouchUI(); syncAimUI(); syncViewUI();
  layoutHud();
  requestAnimationFrame(layoutHud);
  audio?.setScene(preset, nightFactor, m);
  refreshGameTarget();
  syncGameplayProps();
  refreshHud(true);
  if (m === 'walk') {
    const gs = gameState();
    callWave(realmName(), `Wave ${Math.round(gs[11]) + 1}, ${raiderCount(raidersAlive())}`);
  } else hideWaveCall();
  overlayLast = 0;
  refreshOverlays();
}

function wireHud() {
  if (IS_TOUCH) setBarOpen(true);
  layoutHud();
  const presetsEl = document.getElementById('presets');
  PRESET_NAMES.forEach((_, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'choice';
    b.textContent = realmName(i);
    b.dataset.preset = String(i);
    if (i === preset) b.classList.add('on');
    b.addEventListener('click', () => {
      audio?.ui('click');
      b.blur();
      landing = false;
      preset = i;
      seed = DEFAULT_SEEDS[i];
      [...presetsEl.children].forEach((c) => c.classList.toggle('on', Number(c.dataset.preset) === i));
      rebuildScene(preset, seed);
    });
    presetsEl.appendChild(b);
  });
  const modesEl = document.getElementById('modes');
  [...modesEl.children].forEach((b) => b.addEventListener('click', () => { audio?.unlock(); audio?.ui('click'); b.blur(); setMode(b.dataset.mode); }));
  document.getElementById('barToggle')?.addEventListener('click', (e) => {
    e.stopPropagation(); audio?.unlock(); audio?.ui('click');
    setBarOpen(!document.body.classList.contains('bar-open'));
  });
  document.getElementById('viewBtn')?.addEventListener('click', (e) => { e.stopPropagation(); audio?.unlock(); toggleView(); });
  document.getElementById('time').addEventListener('input', (e) => { sunTime = Number(e.target.value); updateAtmosphere(); });
  document.getElementById('reseed').addEventListener('click', () => { audio?.ui('click'); landing = false; seed = (seed * 1664525 + 1013904223) >>> 0; rebuildScene(preset, seed); });
}

function wireTouchControls() {
  const joy = document.getElementById('joy'), knob = document.getElementById('joyKnob');
  if (joy) {
    const setJoy = (e) => {
      const r = joy.getBoundingClientRect();
      const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      let dx = e.clientX - cx, dy = e.clientY - cy;
      const len = Math.hypot(dx, dy), max = r.width * 0.36;
      if (len > max) { dx *= max / len; dy *= max / len; }
      if (knob) knob.style.transform = `translate(${dx}px, ${dy}px)`;
      // Radial dead zone so tiny thumb rests do not drift the player; rescale the usable travel to 0..1.
      const raw = Math.min(1, len / max);
      const dead = 0.14;
      const mag = raw <= dead ? 0 : Math.min(1, (raw - dead) / (1 - dead));
      const dlen = Math.hypot(dx, dy);
      moveJoy.x = dlen > 0.001 ? (dx / dlen) * mag : 0;
      moveJoy.y = dlen > 0.001 ? (dy / dlen) * mag : 0;
      moveJoy.mag = mag;
      moveJoy.active = true;
      joy.classList.add('active');
      joy.classList.toggle('sprint', moveJoy.mag > 0.92 && !crouch && !isGuarding());
    };
    const endJoy = (e) => {
      if (!moveJoy.active || (e && e.pointerId !== moveJoy.id)) return;
      moveJoy.active = false; moveJoy.id = null; moveJoy.x = 0; moveJoy.y = 0; moveJoy.mag = 0;
      if (knob) knob.style.transform = 'translate(0px, 0px)';
      joy.classList.remove('active', 'sprint');
    };
    joy.addEventListener('pointerdown', (e) => {
      if (cam.mode !== 'walk' && cam.mode !== 'fly') return;
      e.preventDefault(); e.stopPropagation(); audio?.unlock();
      moveJoy.id = e.pointerId;
      try { joy.setPointerCapture?.(e.pointerId); } catch (_) { /* ignore */ }
      setJoy(e);
    });
    joy.addEventListener('pointermove', (e) => { if (moveJoy.active && e.pointerId === moveJoy.id) { e.preventDefault(); setJoy(e); } });
    for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) joy.addEventListener(t, endJoy);
  }
  const bindHold = (id, down, up) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('pointerdown', (e) => {
      e.preventDefault(); e.stopPropagation(); audio?.unlock();
      try { el.setPointerCapture?.(e.pointerId); } catch (_) { /* ignore */ }
      down(el);
    });
    for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      el.addEventListener(t, (e) => { e.preventDefault(); if (up) up(el); });
    }
  };
  const tap = (id, fn) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('pointerdown', (e) => { e.preventDefault(); e.stopPropagation(); audio?.unlock(); fn(el); });
  };
  bindHold('btnFire', (el) => {
    fireHeld = true; el.classList.add('on');
    if (cam.mode === 'walk') tryAttack();
  }, (el) => { fireHeld = false; el.classList.remove('on'); });
  bindHold('btnJump', (el) => {
    if (cam.mode !== 'walk' || gameState()[6] < 0.5) return;
    jumpPulse = 0.16; el.classList.add('on');
    if (f32view(playerPtr, 8)[4] > 0.5) audio?.playCue(CUE.JUMP, { gain: 0.4, position: [playerCur[0], playerCur[1] + 1.2, playerCur[2]] });
  }, (el) => el.classList.remove('on'));
  tap('btnCrouch', () => { if (cam.mode === 'walk') { crouch = !crouch; syncCrouchUI(); } });
  tap('btnAim', () => { if (cam.mode === 'walk') { aimTouch = !aimTouch; syncAimUI(); } });
  tap('btnView', () => toggleView());
}

// ── Sound & accessibility settings ───────────────────────────────────────────────────────────
function syncSettingsUI() {
  if (!audio) return;
  const st = audio.getSettings();
  const bind = (id, key) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.value = String(st[key]);
    const out = document.getElementById(id.replace('set', 'out'));
    if (out) out.textContent = Math.round(st[key] * 100) + '%';
  };
  bind('setMaster', 'master'); bind('setSfx', 'sfx'); bind('setAmbience', 'ambience'); bind('setMusic', 'music'); bind('setVoice', 'voice');
  const sub = document.getElementById('setSubtitles'); if (sub) sub.checked = !!st.subtitles;
  const mut = document.getElementById('setMuted'); if (mut) mut.checked = !!st.muted;
  const btn = document.getElementById('settingsBtn');
  if (btn) { btn.textContent = st.muted ? 'Sound off' : 'Sound'; btn.setAttribute('aria-pressed', st.muted ? 'true' : 'false'); }
}

function focusPanelOpener(name, btn) {
  const openers = [...document.querySelectorAll(`[data-open-panel="${name}"]`), btn];
  openers.find((el) => el.offsetParent && getComputedStyle(el).visibility === 'visible')?.focus();
}

function closeSettings() {
  const p = document.getElementById('settingsPanel');
  const b = document.getElementById('settingsBtn');
  if (p && !p.hidden) { p.hidden = true; b?.setAttribute('aria-expanded', 'false'); panelClosedAt = performance.now(); }
}

function closeWardrobe() {
  const p = document.getElementById('wardrobePanel');
  const b = document.getElementById('wardrobeBtn');
  if (p && !p.hidden) { p.hidden = true; b?.setAttribute('aria-expanded', 'false'); panelClosedAt = performance.now(); }
}

function closeControls() {
  const p = document.getElementById('controlsPanel');
  const b = document.getElementById('controlsBtn');
  if (p && !p.hidden) { p.hidden = true; b?.setAttribute('aria-expanded', 'false'); panelClosedAt = performance.now(); }
}

function wireControls() {
  const panel = document.getElementById('controlsPanel'), btn = document.getElementById('controlsBtn');
  if (!btn || !panel) return;
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    closeSettings(); closeWardrobe();
    panel.hidden = !panel.hidden;
    btn.setAttribute('aria-expanded', panel.hidden ? 'false' : 'true');
    audio?.unlock();
    audio?.ui(panel.hidden ? 'back' : 'click');
    if (!panel.hidden) panel.querySelector('header button')?.focus();
  });
  document.getElementById('controlsClose')?.addEventListener('click', () => { audio?.ui('back'); closeControls(); focusPanelOpener('controls', btn); });
  panel.addEventListener('pointerdown', (e) => e.stopPropagation());
  panel.addEventListener('click', (e) => e.stopPropagation());
}

function wireWardrobe() {
  const panel = document.getElementById('wardrobePanel'), btn = document.getElementById('wardrobeBtn');
  if (!btn || !panel) return;
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    closeSettings(); closeControls();
    panel.hidden = !panel.hidden;
    btn.setAttribute('aria-expanded', panel.hidden ? 'false' : 'true');
    audio?.unlock();
    audio?.ui(panel.hidden ? 'back' : 'click');
    if (!panel.hidden) panel.querySelector('header button')?.focus();
  });
  document.getElementById('wardrobeClose')?.addEventListener('click', () => { audio?.ui('back'); closeWardrobe(); focusPanelOpener('wardrobe', btn); });
  panel.addEventListener('pointerdown', (e) => e.stopPropagation());
  panel.addEventListener('click', (e) => e.stopPropagation());
  panel.querySelectorAll('.skin-card').forEach((el) => el.addEventListener('click', () => setSkin(Number(el.dataset.skin))));
}

function wireSettings() {
  const panel = document.getElementById('settingsPanel'), btn = document.getElementById('settingsBtn');
  if (!btn || !panel) return;
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    closeWardrobe(); closeControls();
    panel.hidden = !panel.hidden;
    btn.setAttribute('aria-expanded', panel.hidden ? 'false' : 'true');
    audio?.unlock();
    audio?.ui(panel.hidden ? 'back' : 'click');
    if (!panel.hidden) panel.querySelector('header button')?.focus();
    if (!panel.hidden) syncSettingsUI();
  });
  document.getElementById('settingsClose')?.addEventListener('click', () => { audio?.ui('back'); closeSettings(); focusPanelOpener('settings', btn); });
  panel.addEventListener('pointerdown', (e) => e.stopPropagation());
  panel.addEventListener('click', (e) => e.stopPropagation());
  const bind = (id, key) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('input', () => { audio?.setSetting(key, Number(el.value)); syncSettingsUI(); });
    el.addEventListener('change', () => audio?.ui('click'));
  };
  bind('setMaster', 'master'); bind('setSfx', 'sfx'); bind('setAmbience', 'ambience'); bind('setMusic', 'music'); bind('setVoice', 'voice');
  document.getElementById('setSubtitles')?.addEventListener('change', (e) => {
    audio?.setSetting('subtitles', e.target.checked);
    if (!e.target.checked) hideSubtitle();
    audio?.ui('click');
  });
  document.getElementById('setMuted')?.addEventListener('change', (e) => {
    audio?.setSetting('muted', e.target.checked);
    syncSettingsUI();
  });
  window.addEventListener('keydown', (e) => {
    if (e.repeat || isTypingTarget(e.target)) return;
    if (e.code === 'Escape') {
      const anyOpen = ['settingsPanel', 'wardrobePanel', 'controlsPanel'].some((id) => { const el = document.getElementById(id); return el && !el.hidden; });
      closeSettings(); closeWardrobe(); closeControls();
      if (anyOpen) { e.preventDefault(); e.stopImmediatePropagation(); }
    }
    else if (e.code === 'KeyM' && audio) {
      const muted = audio.toggleMute();
      syncSettingsUI();
      showToast(muted ? 'Sound muted' : 'Sound on');
    }
  });
  syncSettingsUI();
}


// ---------------------------------------------------------------------------------------------
// Actual game front end: lobby, pause menu, realm picker and guided first steps
// ---------------------------------------------------------------------------------------------
function realmName(i = preset) {
  return (PRESET_NAMES[i] || 'Realm').toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

function updateLobbyUI() {
  if (!GAME_UI) return;
  const name = realmName();
  const set = (id, val) => { const el = document.getElementById(id); if (el && el.textContent !== val) el.textContent = val; };
  set('lobbyRealm', name);
  set('lobbyTag', PRESET_TAGS[preset] || '');
  set('pauseRealm', name);
  document.querySelectorAll('[data-realm]').forEach((b) => {
    const on = Number(b.dataset.realm) === preset;
    b.classList.toggle('on', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
}

function tutorialSetUI() {
  const card = document.getElementById('stepsCard');
  if (!card) return;
  card.hidden = !tutorialActive;
  if (!tutorialActive) return;
  const step = TUTORIAL_STEPS[tutorialIdx];
  document.getElementById('stepsKey').textContent = step.cap;
  document.getElementById('stepsHint').textContent = IS_TOUCH ? step.touch : step.desktop;
  document.getElementById('stepsLabel').textContent = `Step ${tutorialIdx + 1} of ${TUTORIAL_STEPS.length}: ${IS_TOUCH ? step.touch : step.cap + ', ' + step.desktop}`;
}

function startTutorial() {
  tutorialActive = true; tutorialIdx = 0; tutorialLastCheck = 0;
  for (const k of Object.keys(TUTORIAL_FLAGS)) TUTORIAL_FLAGS[k] = false;
  tutorialSetUI();
}

function skipTutorial(persist = true) {
  tutorialActive = false;
  if (persist) { tutorialDone = true; try { localStorage.setItem(TUTORIAL_KEY, 'done'); } catch (_) { /* ignore */ } }
  tutorialSetUI();
}

function updateTutorial(now) {
  if (!tutorialActive) return;
  if (now - tutorialLastCheck < 80) return;
  tutorialLastCheck = now;
  if (isGuarding()) TUTORIAL_FLAGS.guard = true;
  if (gameState()[10] > 0.5) TUTORIAL_FLAGS.slay = true;
  let advanced = false;
  while (tutorialIdx < TUTORIAL_STEPS.length && TUTORIAL_FLAGS[TUTORIAL_STEPS[tutorialIdx].key]) { tutorialIdx++; advanced = true; }
  if (advanced && tutorialIdx >= TUTORIAL_STEPS.length) {
    tutorialActive = false; tutorialDone = true;
    try { localStorage.setItem(TUTORIAL_KEY, 'done'); } catch (_) { /* ignore */ }
    tutorialSetUI();
    showToast('That is everything. Drive the rest out', 'good');
    return;
  }
  if (advanced) tutorialSetUI();
}

function setPaused(on) {
  if (!GAME_UI || inLobby) return;
  paused = !!on;
  const pm = document.getElementById('pauseMenu');
  if (paused) {
    resetInputState();
    releasePointerLock();
    closeSettings(); closeWardrobe(); closeControls();
    if (pm) pm.hidden = false;
    document.body.classList.add('paused');
    pauseOpenedAt = performance.now();
    audio?.ui('click');
  } else {
    if (pm) pm.hidden = true;
    document.body.classList.remove('paused');
    clearHeldInput();
    audio?.ui('back');
    if (!IS_TOUCH) {
      try { const pl = canvas.requestPointerLock?.(); if (pl && pl.catch) pl.catch(() => {}); } catch (_) { /* drag look fallback */ }
    }
  }
}

function enterGame() {
  if (!GAME_UI) return;
  audio?.unlock(); audio?.ui('click');
  closeSettings(); closeWardrobe(); closeControls();
  const lobby = document.getElementById('lobby');
  if (lobby) lobby.classList.add('hide');
  inLobby = false; paused = false;
  landing = false; landingT = 0;
  document.body.classList.remove('paused');
  setMode('walk');
  if (!tutorialDone) startTutorial(); else { tutorialActive = false; tutorialSetUI(); }
}

function returnToLobby() {
  if (!GAME_UI) return;
  // Flip lobby state before releasing pointer lock so the lock-loss pause handler stays quiet.
  inLobby = true;
  paused = false;
  const pm = document.getElementById('pauseMenu');
  if (pm) pm.hidden = true;
  document.body.classList.remove('paused');
  closeSettings(); closeWardrobe(); closeControls();
  releasePointerLock();
  resetInputState();
  tutorialActive = false; tutorialSetUI();
  cam.mode = 'cine';
  landing = true; landingT = 0;
  sunTime = LANDING_HOUR; updateAtmosphere();
  document.body.dataset.mode = 'lobby';
  document.getElementById('lobby')?.classList.remove('hide');
  audio?.setScene(preset, nightFactor, 'cine');
  updateLobbyUI();
  overlayLast = 0; refreshOverlays();
}

function chooseRealm(i) {
  if (!GAME_UI || !(i >= 0 && i < PRESET_NAMES.length)) return;
  audio?.unlock(); audio?.ui('click');
  if (!inLobby || paused) returnToLobby();
  landing = true; landingT = 0;
  preset = i; seed = DEFAULT_SEEDS[i];
  rebuildScene(preset, seed);
}

function newSeedGo() {
  if (!GAME_UI) return;
  audio?.unlock(); audio?.ui('click');
  if (!inLobby || paused) returnToLobby();
  landing = true; landingT = 0;
  seed = (seed * 1664525 + 1013904223) >>> 0;
  rebuildScene(preset, seed);
}

function wireGameUI() {
  document.querySelectorAll('[data-realm]').forEach((b) => {
    b.addEventListener('click', () => chooseRealm(Number(b.dataset.realm)));
  });
  document.getElementById('lobbyReseed')?.addEventListener('click', newSeedGo);
  document.getElementById('newSeedBtn')?.addEventListener('click', newSeedGo);
  document.getElementById('lobbyShare')?.addEventListener('click', () => { audio?.unlock(); audio?.ui('click'); copyWorldLink(); });
  document.getElementById('shareLinkBtn')?.addEventListener('click', () => { audio?.unlock(); audio?.ui('click'); copyWorldLink(); });
  document.getElementById('playBtn')?.addEventListener('click', enterGame);
  document.getElementById('pauseBtn')?.addEventListener('click', () => { audio?.unlock(); setPaused(true); });
  document.getElementById('toLobbyBtn')?.addEventListener('click', returnToLobby);
  document.getElementById('resumeBtn')?.addEventListener('click', () => setPaused(false));
  document.getElementById('pauseViewBtn')?.addEventListener('click', (e) => { e.stopPropagation(); toggleView(); });
  document.getElementById('replayStepsBtn')?.addEventListener('click', () => {
    tutorialDone = false;
    try { localStorage.removeItem(TUTORIAL_KEY); } catch (_) { /* ignore */ }
    setPaused(false);
    startTutorial();
  });
  document.getElementById('stepsSkip')?.addEventListener('click', (e) => {
    e.stopPropagation(); audio?.ui('click'); skipTutorial(true);
  });
  document.querySelectorAll('[data-open-panel]').forEach((b) => {
    b.addEventListener('click', (e) => {
      e.stopPropagation(); audio?.unlock(); audio?.ui('click');
      const map = { wardrobe: 'wardrobeBtn', controls: 'controlsBtn', settings: 'settingsBtn' };
      document.getElementById(map[b.dataset.openPanel])?.click();
    });
  });
  // Esc pauses; pointer-lock loss (browser Esc / alt-tab) opens the same pause menu.
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'Escape' || e.repeat || inLobby) return;
    if (performance.now() - panelClosedAt < 160) return;
    if (paused && performance.now() - pauseOpenedAt < 260) return;
    const anyPanel = ['settingsPanel', 'wardrobePanel', 'controlsPanel'].some((id) => { const el = document.getElementById(id); return el && !el.hidden; });
    if (anyPanel) return;
    e.preventDefault();
    setPaused(!paused);
  });
  let wasLocked = false;
  document.addEventListener('pointerlockchange', () => {
    const locked = document.pointerLockElement === canvas;
    const had = wasLocked; wasLocked = locked;
    if (GAME_UI && had && !locked && cam.mode === 'walk' && !inLobby && !paused) setPaused(true);
  });
  updateLobbyUI();
  tutorialSetUI();
}

function applyViewportSize(cw, ch, rw, rh) {
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  ensureTargets(rw, rh);
}
let pendingSize = null, resizeTimer = 0;
function viewportBacking() {
  const base = Math.min(window.devicePixelRatio || 1, QCFG.dprCap);
  return [Math.max(320, Math.floor(window.innerWidth * base)), Math.max(200, Math.floor(window.innerHeight * base))];
}
function resize(immediate = false) {
  // Canvas backing store changes only with the window; adaptive quality scales the internal
  // render targets and the final FXAA pass upscales them. No compositor resize flashes.
  const [cw, ch] = viewportBacking();
  const rw = Math.max(240, Math.floor(cw * resScale));
  const rh = Math.max(160, Math.floor(ch * resScale));
  if (!renderTargets || immediate) {
    clearTimeout(resizeTimer); resizeTimer = 0; pendingSize = null;
    applyViewportSize(cw, ch, rw, rh);
    return;
  }
  if (canvas.width === cw && canvas.height === ch) {
    // Same canvas size: only an adaptive-quality step changed internal target size.
    if (renderTargets.w !== rw || renderTargets.h !== rh) ensureTargets(rw, rh);
    return;
  }
  // Window drag: let the CSS-stretched frame ride the drag, then reallocate once it settles.
  if (!pendingSize || pendingSize.cw !== cw || pendingSize.ch !== ch) {
    pendingSize = { cw, ch };
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      resizeTimer = 0; pendingSize = null;
      const [nw, nh] = viewportBacking();
      applyViewportSize(nw, nh, Math.max(240, Math.floor(nw * resScale)), Math.max(160, Math.floor(nh * resScale)));
      layoutHud();
    }, 90);
  }
}
window.addEventListener('resize', () => { resize(); layoutHud(); });
// iOS fires resize before/after the rotation animation settles, and the dynamic toolbar changes
// the visual viewport without a window resize; re-apply the backing store on all of them.
let orientTimer = 0;
function orientationResize() {
  clearTimeout(orientTimer);
  const pass = () => { resize(true); layoutHud(); };
  pass();
  setTimeout(pass, 140);
  setTimeout(pass, 420);
  orientTimer = setTimeout(pass, 760);
}
window.addEventListener('orientationchange', orientationResize);
window.visualViewport?.addEventListener('resize', () => { clearTimeout(orientTimer); orientTimer = setTimeout(() => { resize(true); layoutHud(); }, 120); });

let last = performance.now(), fpsAcc = 0, fpsN = 0, fps = 0, perfStart = 0;
let simMs = 0;
const SIM_DT = 1 / 60;
let simAcc = 0;
let playerPrev = [0, 0, 0], playerCur = [0, 0, 0];
function now_s() { return performance.now() / 1000; }

// Push a body circle out of oriented building boxes, fences, wells, rocks and tree trunks.
// Returns the resolved position plus the summed push normal so callers can slide velocity
// along the surface instead of sticking to it. Runs inside the fixed 60 Hz step.
const WALK_RADIUS = 0.45;
const ENEMY_RADII = [0.36, 0.46, 0.33];
const enemyPreX = new Float32Array(GAME_MAX_ENEMIES);
const enemyPreZ = new Float32Array(GAME_MAX_ENEMIES);
const EMPTY_COLLIDERS = [];
// Uniform grid over the 2.8k-prop world so per-body collision only tests nearby obstacles.
function buildColliderGrid(colliders, worldSize) {
  const cell = 8, pad = 0.62;
  const halfW = worldSize * 0.5 + 12;
  const n = Math.max(1, Math.ceil((halfW * 2) / cell));
  const grid = new Array(n * n);
  for (const c of colliders) {
    let ex, ez;
    if (c.t === 0) { ex = c.r + pad; ez = ex; }
    else {
      const co = Math.abs(Math.cos(c.rot)), si = Math.abs(Math.sin(c.rot));
      ex = c.hx * co + c.hz * si + pad;
      ez = c.hx * si + c.hz * co + pad;
    }
    const x0 = Math.max(0, Math.floor((c.x - ex + halfW) / cell));
    const x1 = Math.min(n - 1, Math.floor((c.x + ex + halfW) / cell));
    const z0 = Math.max(0, Math.floor((c.z - ez + halfW) / cell));
    const z1 = Math.min(n - 1, Math.floor((c.z + ez + halfW) / cell));
    for (let gz = z0; gz <= z1; gz++) for (let gx = x0; gx <= x1; gx++) {
      const i = gz * n + gx;
      (grid[i] || (grid[i] = [])).push(c);
    }
  }
  return { cell, halfW, n, grid };
}
function collidersNear(x, z) {
  const g = scene && scene.colliderGrid;
  if (!g) return scene && scene.colliders ? scene.colliders : EMPTY_COLLIDERS;
  const gx = Math.floor((x + g.halfW) / g.cell), gz = Math.floor((z + g.halfW) / g.cell);
  if (gx < 0 || gz < 0 || gx >= g.n || gz >= g.n) return EMPTY_COLLIDERS;
  return g.grid[gz * g.n + gx] || EMPTY_COLLIDERS;
}
function resolveCircleColliders(px, pz, radius) {
  let nx = 0, nz = 0, hit = false;
  if (!scene || !scene.colliders) return { x: px, z: pz, nx, nz, hit };
  for (let iter = 0; iter < 4; iter++) {
    let moved = false;
    for (const c of collidersNear(px, pz)) {
      const dx = px - c.x, dz = pz - c.z;
      if (c.t === 0) {
        const rr = c.r + radius, d2 = dx * dx + dz * dz;
        if (d2 >= rr * rr) continue;
        const d = Math.sqrt(d2);
        let ux = 1, uz = 0, pen = rr;
        if (d > 1e-5) { ux = dx / d; uz = dz / d; pen = rr - d; }
        px += ux * pen; pz += uz * pen;
        nx += ux * pen; nz += uz * pen;
        hit = true; moved = true;
      } else {
        const reach = Math.hypot(c.hx + radius, c.hz + radius) + 0.25;
        if (dx * dx + dz * dz >= reach * reach) continue;
        const co = Math.cos(c.rot), si = Math.sin(c.rot);
        let lx = dx * co + dz * si, lz = -dx * si + dz * co;
        const ex = c.hx + radius, ez = c.hz + radius;
        if (Math.abs(lx) >= ex || Math.abs(lz) >= ez) continue;
        const penX = ex - Math.abs(lx), penZ = ez - Math.abs(lz);
        let mx = 0, mz = 0;
        if (penX < penZ) { mx = lx >= 0 ? penX : -penX; lx += mx; }
        else { mz = lz >= 0 ? penZ : -penZ; lz += mz; }
        const wx = mx * co - mz * si, wz = mx * si + mz * co;
        px += wx; pz += wz;
        nx += wx; nz += wz;
        hit = true; moved = true;
      }
    }
    if (!moved) break;
  }
  return { x: px, z: pz, nx, nz, hit };
}
function resolveCollisions(px, pz) {
  const r = resolveCircleColliders(px, pz, WALK_RADIUS);
  return [r.x, r.z];
}

function enemyRadiusAt(variant) {
  return ENEMY_RADII[((Math.round(variant) % 3) + 3) % 3];
}

// Collider + body pass for raiders, run right after the Blood gameplay tick. Blood owns their AI
// and pathing; this layer keeps every living raider out of buildings/props, stops raiders stacking
// into one body, and stops them sharing the player's capsule. Walls also deflect chasers along
// the free tangent so they walk around a corner instead of grinding into it forever.
function settleEnemyBodies(px, pz, separatePlayer) {
  const gp = scene && scene.gameplay;
  if (!gp) return [px, pz];
  const en = f32view(gameEnemiesPtr, gp.enemyCount * GAME_ENEMY_WORDS);
  const n = gp.enemyCount;
  for (let i = 0; i < n; i++) {
    const o = i * GAME_ENEMY_WORDS;
    if (en[o + 6] < 0.5) continue;
    const r = enemyRadiusAt(en[o + 11]);
    const ai = Math.round(en[o + 12]);
    const bx = en[o], bz = en[o + 2];
    const mx = bx - enemyPreX[i], mz = bz - enemyPreZ[i];
    const ml = Math.hypot(mx, mz);
    let res = resolveCircleColliders(bx, bz, r);
    if (res.hit && ml > 1e-4 && ai === 1) {
      const nl = Math.hypot(res.nx, res.nz);
      if (nl > 1e-4) {
        const ux = res.nx / nl, uz = res.nz / nl;
        let best = null, bestD = Math.hypot(px - res.x, pz - res.z) - 0.0005;
        for (const sgn of [1, -1]) {
          const tx = enemyPreX[i] + (-uz * sgn) * ml, tz = enemyPreZ[i] + (ux * sgn) * ml;
          const cand = resolveCircleColliders(tx, tz, r);
          const d = Math.hypot(px - cand.x, pz - cand.z);
          if (d < bestD && (!cand.hit || Math.hypot(cand.nx, cand.nz) < 0.35 * ml)) { best = cand; bestD = d; }
        }
        if (best) res = best;
      }
    }
    en[o] = res.x; en[o + 2] = res.z;
  }
  // Pairwise body separation, then re-resolve against the world so nobody is pushed into a wall.
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < n; i++) {
      const oi = i * GAME_ENEMY_WORDS;
      if (en[oi + 6] < 0.5) continue;
      const ri = enemyRadiusAt(en[oi + 11]);
      for (let j = i + 1; j < n; j++) {
        const oj = j * GAME_ENEMY_WORDS;
        if (en[oj + 6] < 0.5) continue;
        const rj = enemyRadiusAt(en[oj + 11]);
        const minD = ri + rj + 0.08;
        let dx = en[oj] - en[oi], dz = en[oj + 2] - en[oi + 2];
        const d2 = dx * dx + dz * dz;
        if (d2 >= minD * minD) continue;
        let d = Math.sqrt(d2);
        if (d < 1e-4) { const a = i * 2.399 + j * 1.7; dx = Math.cos(a); dz = Math.sin(a); d = 1; }
        const push = (minD - d) * 0.5;
        const ux = dx / d, uz = dz / d;
        const a = resolveCircleColliders(en[oi] - ux * push, en[oi + 2] - uz * push, ri);
        const b = resolveCircleColliders(en[oj] + ux * push, en[oj + 2] + uz * push, rj);
        en[oi] = a.x; en[oi + 2] = a.z;
        en[oj] = b.x; en[oj + 2] = b.z;
      }
    }
  }
  let outX = px, outZ = pz;
  if (separatePlayer) {
    for (let i = 0; i < n; i++) {
      const o = i * GAME_ENEMY_WORDS;
      if (en[o + 6] < 0.5) continue;
      const r = enemyRadiusAt(en[o + 11]);
      const minD = WALK_RADIUS + r + 0.02;
      let dx = en[o] - outX, dz = en[o + 2] - outZ;
      let d = Math.hypot(dx, dz);
      if (d >= minD) continue;
      let ux, uz;
      if (d > 1e-4) { ux = dx / d; uz = dz / d; }
      else { ux = Math.sin(i * 2.1 + 0.4); uz = Math.cos(i * 2.1 + 0.4); d = 0; }
      const push = minD - d;
      const er = resolveCircleColliders(en[o] + ux * push, en[o + 2] + uz * push, r);
      const movedEnemy = Math.hypot(er.x - en[o], er.z - en[o + 2]);
      en[o] = er.x; en[o + 2] = er.z;
      const remain = push - movedEnemy;
      if (remain > 0.001) {
        const pr = resolveCircleColliders(outX - ux * remain, outZ - uz * remain, WALK_RADIUS);
        outX = pr.x; outZ = pr.z;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    const o = i * GAME_ENEMY_WORDS;
    if (en[o + 6] < 0.5) continue;
    en[o + 1] = groundAt(en[o], en[o + 2]);
    // Drive locomotion from real displacement after collisions: a raider held up by a wall or body
    // must not jog in place.
    const aiNow = Math.round(en[o + 12]);
    const realMove = Math.hypot(en[o] - enemyPreX[i], en[o + 2] - enemyPreZ[i]);
    en[o + 19] = (aiNow <= 1 && realMove > 0.0005) ? 1 : 0;
  }
  return [outX, outZ];
}

// Fixed 60 Hz Blood runtime tick (deterministic across 60/120 Hz displays).
function stepSim(fixedDt) {
  const t0 = performance.now();
  const timeS = now_s();
  wasm.vespera_wind(BigInt(preset), BigInt(seed), timeS, windOutPtr, 8);
  const wind = f32view(windOutPtr, 2);
  wasm.vespera_boids_step(BigInt(preset), BigInt(seed), boidsPtr, BOIDS_N * 8, BigInt(BOIDS_N), fixedDt, timeS, wind[0], wind[1]);
  if (cam.mode === 'walk') {
    playerPrev = playerCur.slice();
    const gst = f32view(gameStatePtr, GAME_STATE_WORDS);
    const dead = gst[6] < 0.5;
    const pstate = f32view(playerPtr, 8);
    const wasGrounded = pstate[4] > 0.5;
    const fromX = playerCur[0], fromZ = playerCur[2];
    const inp = f32view(inputPtr, 8);
    // Jump buffer + short coyote window: a press just before landing or just after leaving a ledge still jumps.
    const groundedNow = pstate[4] > 0.5;
    const wantJump = !dead && jumpPulse > 0 && (groundedNow || coyoteTimer > 0.001);
    if (wantJump) { TUTORIAL_FLAGS.jump = true; jumpPulse = 0; coyoteTimer = 0; if (crouch) { crouch = false; syncCrouchUI(); } }
    const move = readMoveInput();
    // Blood only jumps from the ground, so a coyote-window jump has to report the player as grounded.
    if (wantJump) pstate[4] = 1;
    inp[0] = dead ? 0 : move.fwd;
    inp[1] = dead ? 0 : move.strafe;
    inp[2] = wantJump ? 1 : 0;
    inp[3] = dead ? 0 : (move.sprint ? 1 : 0);
    inp[4] = cam.yaw;
    inp[5] = fixedDt;
    inp[6] = dead ? 0 : (crouch ? 1 : 0);
    inp[7] = dead ? 0 : (isGuarding() ? 1 : 0);
    const vyBeforeLand = pstate[3];
    if (jumpPulse > 0) jumpPulse = Math.max(0, jumpPulse - fixedDt);
    wasm.vespera_player_step(BigInt(preset), BigInt(seed), playerPtr, 8, inputPtr, 8);
    const st = f32view(playerPtr, 8);
    const solved = resolveCircleColliders(st[0], st[2], WALK_RADIUS);
    if (!Number.isFinite(solved.x) || !Number.isFinite(solved.z) || !Number.isFinite(st[1])) {
      const r = pickWalkSpawn(world.sites[0], world.sites[1]);
      st[0] = r[0]; st[2] = r[1]; st[1] = groundAt(r[0], r[1]); st[3] = 0; st[4] = 1;
      st[6] = 0; st[7] = 0;
    } else {
      st[0] = solved.x; st[2] = solved.z;
      // Wall response: remove only the inward velocity component so the walker slides along walls.
      if (solved.hit) {
        const nl = Math.hypot(solved.nx, solved.nz);
        if (nl > 1e-5) {
          const ux = solved.nx / nl, uz = solved.nz / nl;
          const vn = st[6] * ux + st[7] * uz;
          if (vn < 0) { st[6] -= ux * vn; st[7] -= uz * vn; }
        }
      }
    }
    // Never leave the player below the terrain / wading floor even if a collider push nudged them.
    const minY = Math.max(groundAt(st[0], st[2]) - 0.05, world.info[1] - 1.05);
    if (st[1] < minY) { st[1] = minY; if (st[3] < 0) st[3] = 0; st[4] = 1; }
    playerCur = [st[0], st[1], st[2]];
    if (st[4] > 0.5) coyoteTimer = 0.11; else coyoteTimer = Math.max(0, coyoteTimer - fixedDt);
    // Surface-aware footsteps and landing thump (presentation only; driven by the fixed step).
    const moved = Math.hypot(st[0] - fromX, st[2] - fromZ);
    playerGrounded = st[4] > 0.5;
    playerMoving = !dead && moved > 0.0008;
    playerSprinting = !dead && move.sprint && !crouch && !isGuarding() && playerMoving;
    playerSpeed = dead ? 0 : moved / fixedDt;
    if (playerMoving) { playerAnimPhase += moved; TUTORIAL_FLAGS.move = true; }
    if (playerSprinting) TUTORIAL_FLAGS.sprint = true;
    viewBob += moved * 2.6;
    viewMove += (((!dead && moved > 0.0012) ? 1 : 0) - viewMove) * Math.min(1, fixedDt * 10);
    if (!dead && st[4] > 0.5) {
      if (!wasGrounded) {
        footAccum = 0;
        landDip = Math.min(0.16, 0.055 + Math.min(0.11, Math.abs(vyBeforeLand) * 0.014));
        if (st[1] > world.info[1] + 0.1) fxBurst(FX_BURST.DUST, st[0], st[1], st[2], 0, 0, Math.min(1.5, 0.6 + Math.abs(vyBeforeLand) * 0.08));
        audio?.playCue(CUE.LAND, { gain: 0.52, position: [st[0], st[1] + 1.2, st[2]] });
      }
      footAccum += moved;
      const stride = crouch ? 1.35 : (playerSprinting ? 2.55 : 1.85);
      if (footAccum > stride) {
        footAccum = 0;
        playFootstep(st[0], st[1], st[2], playerSprinting);
        if (playerSprinting && DUSTY_GROUND.has(surfaceCueAt(st[0], st[2], st[1]))) fxBurst(FX_BURST.DUST, st[0], st[1], st[2], 0, 0, 0.5);
      }
    }
    // Blood combat tick: raider AI/waves, player damage/death/respawn and guard state.
    const hpBeforeHit = gst[0];
    const enPre = f32view(gameEnemiesPtr, GAME_MAX_ENEMIES * GAME_ENEMY_WORDS);
    for (let i = 0; i < GAME_MAX_ENEMIES; i++) { enemyPreX[i] = enPre[i * GAME_ENEMY_WORDS]; enemyPreZ[i] = enPre[i * GAME_ENEMY_WORDS + 2]; }
    const gev = Number(wasm.vespera_game_step(BigInt(preset), BigInt(seed), gameStatePtr, GAME_STATE_WORDS,
      gameEnemiesPtr, GAME_MAX_ENEMIES * GAME_ENEMY_WORDS, BigInt(scene.gameplay.enemyCount), fixedDt, st[0], st[2], cam.yaw, isGuarding() ? 1n : 0n));
    const settled = settleEnemyBodies(st[0], st[2], true);
    if (Math.hypot(settled[0] - st[0], settled[1] - st[2]) > 1e-4) {
      st[0] = settled[0]; st[2] = settled[1];
      if (st[4] > 0.5) st[1] = groundAt(st[0], st[2]);
      playerCur = [st[0], st[1], st[2]];
    }
    if ((gev & 1) && gst[0] < hpBeforeHit - 0.01) {
      if (gst[17] > 0.5 && gst[4] < 0.2) { sparkGuard(st[0], st[1], st[2]); spawnFloatCenter('Blocked', 'guard', 0, 56); }
      showHitDirection();
      hurtShake = Math.min(1.2, hurtShake + 0.75);
    }
    if (gev & 4) {
      const r = pickWalkSpawn(world.sites[0], world.sites[1]);
      const gy = groundAt(r[0], r[1]);
      const pr = f32view(playerPtr, 8);
      pr.set([r[0], gy, r[1], 0, 1, 0, 0, 0]);
      playerPrev = [r[0], gy, r[1]]; playerCur = [r[0], gy, r[1]];
      cam.yaw = Math.atan2(-(world.sites[0] - r[0]), -(world.sites[1] - r[1]));
      cam.pitch = -0.04;
      for (let i = 0; i < GAME_MAX_ENEMIES; i++) {
        const o = i * GAME_ENEMY_WORDS;
        enemyPreX[i] = enPre[o]; enemyPreZ[i] = enPre[o + 2];
      }
      settleEnemyBodies(r[0], r[1], false);
      footAccum = 0; viewBob = 0; viewMove = 0; landDip = 0; hurtShake = 0; attackKick = 0;
      playerSpeed = 0; playerAnimPhase = 0;
      crouch = false; aimTouch = false; playerFacingYaw = null; playerSwing.remaining = 0; syncCrouchUI(); syncAimUI();
      hideSubtitle();
      showToast('You wake beside the village well');
    }
    if (gev & 16) callWave('Wave ' + (Math.round(gst[11]) + 1), raiderCount(raidersAlive()));
  }
  wasm.vespera_fx_step(BigInt(preset), BigInt(seed), fxPtr, GAME_FX_MAX * GAME_FX_WORDS, fixedDt);
  pumpGameEvents();
  simMs = performance.now() - t0;
}

function frame(now) {
  if (contextLost) { requestAnimationFrame(frame); return; }
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  resize();
  if (freezeAnim) {
    if (!freezeAnimSet) { frozenTime = now; freezeAnimSet = true; }
  } else if (!paused) {
    freezeAnimSet = false;
    simAcc += dt;
    let steps = 0;
    while (simAcc >= SIM_DT && steps < 4) { stepSim(SIM_DT); simAcc -= SIM_DT; steps++; }
    if (simAcc > SIM_DT * 4) simAcc = 0;
    updateCamera(dt);
    if (fireHeld && cam.mode === 'walk' && wasm) {
      const st = gameState();
      if (st[6] > 0.5 && st[3] <= 0.001) tryAttack();
    }
    if (GAME_UI) updateTutorial(now);
  }
  if (audio) audio.setListener(cam.pos, cam.yaw);
  syncGameplayProps();
  updateCharacters((freezeAnim || paused) ? 0 : dt);
  refreshGameTarget();
  refreshOverlays();
  if (cam.mode === 'walk') refreshHud();
  if (timerExt && gpuPending && gl.getQueryParameter(gpuPending, gl.QUERY_RESULT_AVAILABLE)) {
    if (!gl.getParameter(timerExt.GPU_DISJOINT_EXT)) { gpuMs = gl.getQueryParameter(gpuPending, gl.QUERY_RESULT) / 1e6; gpuSamples.push(gpuMs); if (gpuSamples.length > 600) gpuSamples.shift(); }
    gl.deleteQuery(gpuPending); gpuPending = null;
  }
  render(freezeAnim ? frozenTime : now);
  lastDraws = statDraws; lastTris = statTris; lastCulled = statCulled;
  fpsAcc += dt; fpsN++;
  if (fpsAcc > 0.5) {
    fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0;
    // Adaptive resolution: protect 60 fps with fast drops and slow, cautious recovery.
    const prev = resScale;
    const nowMs = performance.now();
    const windowMs = QUALITY === 'low' ? 900 : 1500;
    if (!forceFullRes && nowMs - perfStart > 1800 && nowMs - lastResChange > windowMs) {
      if (fps < 52 && resScale > QCFG.resFloor) {
        const step = fps < 38 ? 0.14 : 0.08;
        resScale = Math.max(QCFG.resFloor, Math.round((resScale - step) * 50) / 50);
      } else if (fps > 57.5 && resScale < QCFG.resCeil && nowMs - lastResChange > 2600) {
        resScale = Math.min(QCFG.resCeil, Math.round((resScale + 0.06) * 50) / 50);
      }
      if (Math.abs(resScale - prev) > 0.001) { lastResChange = nowMs; resize(); }
    }
    const gpuTxt = timerExt ? ` · gpu ${gpuMs.toFixed(1)} ms` : '';
    const statsEl = document.getElementById('stats');
    if (statsEl) {
      if (IS_TOUCH) {
        statsEl.textContent = `${Math.round(fps)} fps · ${Math.round(resScale * 100)}% · ${QCFG.label}\n${lastDraws} draws · ${(lastTris / 1000).toFixed(0)}k tris`;
      } else {
        statsEl.textContent =
          `${Math.round(fps)} fps${gpuTxt} · ${Math.round(resScale * 100)}% res · ${(lastTris / 1000).toFixed(0)}k tris · ${lastDraws} draws · ${lastCulled} culled\n` +
          `${QCFG.label} quality · Blood tick ${simMs.toFixed(2)} ms · ${BOIDS_N} boids · ${world.count} props · ${GRID}² heightfield`;
      }
    }
  }
  requestAnimationFrame(frame);
}


// Build the third-person sword once: all vertices are weighted 100% to the right-hand joint, so the
// existing skinned character shader poses it with whatever clip is playing. A 4×1 palette texture
// colours steel blade, gold guard and leather grip in a single draw call per character.
function buildWeaponMesh() {
  // Centre of the closed right fist in bind space: just below the knuckles, not the wrist joint.
  const hp = WEAPON_GRIP;
  const axX = [0.0, -0.99, 0.12], axY = [1.0, 0.0, 0.0], axZ = [0.0, 0.12, 0.99];
  const toBind = (x, y, z) => [
    hp[0] + axX[0] * x + axY[0] * y + axZ[0] * z,
    hp[1] + axX[1] * x + axY[1] * y + axZ[1] * z,
    hp[2] + axX[2] * x + axY[2] * y + axZ[2] * z,
  ];
  const toBindN = (x, y, z) => [
    axX[0] * x + axY[0] * y + axZ[0] * z,
    axX[1] * x + axY[1] * y + axZ[1] * z,
    axX[2] * x + axY[2] * y + axZ[2] * z,
  ];
  const pos = [], nor = [], uv = [], idx = [];
  const pushTri = (p0, p1, p2, u) => {
    const e1 = V3.sub(p1, p0), e2 = V3.sub(p2, p0);
    const n = V3.norm(V3.cross(e1, e2));
    const base = pos.length / 3;
    for (const p of [p0, p1, p2]) {
      const bp = toBind(p[0], p[1], p[2]); pos.push(bp[0], bp[1], bp[2]);
      const bn = toBindN(n[0], n[1], n[2]); nor.push(bn[0], bn[1], bn[2]);
      uv.push(u, 0.5);
    }
    idx.push(base, base + 1, base + 2);
  };
  const pushQuad = (p0, p1, p2, p3, u) => { pushTri(p0, p1, p2, u); pushTri(p0, p2, p3, u); };
  const addBox = (x0, x1, y0, y1, z0, z1, u) => {
    pushQuad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], u);
    pushQuad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], u);
    pushQuad([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0], u);
    pushQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], u);
    pushQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], u);
    pushQuad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], u);
  };
  const STEEL = 0.125, GOLD = 0.375, LEATHER = 0.625, DARK = 0.875;
  // Tapered blade + tip.
  const w0 = 0.03, t0 = 0.008, w1 = 0.022, t1 = 0.006, z0 = 0.12, z1 = 0.76, zt = 0.86;
  const A = [-w0, -t0, z0], B = [w0, -t0, z0], C = [w0, t0, z0], D = [-w0, t0, z0];
  const A2 = [-w1, -t1, z1], B2 = [w1, -t1, z1], C2 = [w1, t1, z1], D2 = [-w1, t1, z1];
  pushQuad(A, B, B2, A2, STEEL);
  pushQuad(B, C, C2, B2, STEEL);
  pushQuad(C, D, D2, C2, STEEL);
  pushQuad(D, A, A2, D2, STEEL);
  const T = [0, 0, zt];
  pushTri(A2, B2, T, STEEL); pushTri(B2, C2, T, STEEL);
  pushTri(C2, D2, T, STEEL); pushTri(D2, A2, T, STEEL);
  // Guard, wrapped grip and pommel.
  addBox(-0.085, 0.085, -0.018, 0.018, 0.085, 0.125, GOLD);
  addBox(-0.024, 0.024, -0.024, 0.024, -0.16, 0.085, LEATHER);
  addBox(-0.036, 0.036, -0.036, 0.036, -0.21, -0.16, GOLD);
  addBox(-0.012, 0.012, -0.038, 0.038, -0.215, -0.205, DARK);
  const jointIdx = WEAPON_JOINT;
  const verts = pos.length / 3;
  const stride = 16;
  const data = new Float32Array(verts * stride);
  for (let i = 0; i < verts; i++) {
    const o = i * stride;
    data[o] = pos[i * 3]; data[o + 1] = pos[i * 3 + 1]; data[o + 2] = pos[i * 3 + 2];
    data[o + 3] = nor[i * 3]; data[o + 4] = nor[i * 3 + 1]; data[o + 5] = nor[i * 3 + 2];
    data[o + 6] = uv[i * 2]; data[o + 7] = uv[i * 2 + 1];
    data[o + 8] = jointIdx; data[o + 9] = 0; data[o + 10] = 0; data[o + 11] = 0;
    data[o + 12] = 1; data[o + 13] = 0; data[o + 14] = 0; data[o + 15] = 0;
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
  const BS = stride * 4;
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, BS, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, BS, 12);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, BS, 24);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, BS, 32);
  gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 4, gl.FLOAT, false, BS, 48);
  gl.bindVertexArray(null);
  const mkTex = (w, h, data, filter) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(data));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  weaponAlbedoTex = mkTex(4, 1, [
    112, 120, 134, 255,  132, 98, 46, 255,  96, 60, 38, 255,  52, 48, 50, 255,
  ], gl.NEAREST);
  weaponOrmTex = mkTex(4, 1, [
    255, 118, 255, 255,  255, 140, 235, 255,  255, 196, 0, 255,  255, 220, 20, 255,
  ], gl.NEAREST);
  weaponNormalTex = mkTex(1, 1, [128, 128, 255, 255], gl.NEAREST);
  weaponMesh = { vao, count: idx.length };
}

async function start() {
  gl.getExtension('EXT_color_buffer_float');
  gl.getExtension('EXT_color_buffer_half_float');
  gl.getExtension('OES_texture_float_linear');
  await initWasm();
  propGeos = buildPropGeos();
  buildViewmodelMesh();
  buildWeaponMesh();
  detailTex = makeDetailTexture();
  patternTex[0] = makePatternTexture(0);
  patternTex[1] = makePatternTexture(1);
  cloudTex = makeCloudTexture();
  foliageTex[0] = makeFoliageTexture(0);
  foliageTex[1] = makeFoliageTexture(1);
  fernTex = makeFernTexture();
  foliageTex[2] = makeFoliageTexture(2);
  treeTex = bakeTreeTexture();
  grassClumpTex = makeGrassClumpTexture();
  grassTuftTex = makeGrassTuftTexture();
  waterPlantTex = makeWaterPlantTexture();
  birdAtlasTex = makeBirdAtlasTexture();
  puffTex = makePuffTexture();
  glowTex = makeGlowTexture();
  if (!location.search.includes('notex')) {
    loadTexturePack(gl).then((pack) => { if (pack) texPack = pack; }).catch(() => {});
  }
  if (!location.search.includes('nomodels')) {
    loadCharacterPack(gl).then((pack) => {
      charPack = pack;
      document.body.dataset.models = 'on';
      syncViewUI();
    }).catch((err) => {
      console.warn('Character pack unavailable, using procedural villagers:', err && err.message);
      document.body.dataset.models = 'off';
      syncViewUI();
    });
  } else {
    document.body.dataset.models = 'off';
    syncViewUI();
  }
  for (const t of [detailTex, patternTex[0], patternTex[1], foliageTex[0], foliageTex[1], foliageTex[2], fernTex, grassClumpTex, grassTuftTex, waterPlantTex, birdAtlasTex]) setAniso(t);
  buildBirdMesh();
  resize();
  rebuildScene(preset, seed);
  if (location.search.includes('stats=1')) document.body.classList.add('show-stats');
  if (GAME_UI) wireGameUI(); else wireHud();
  wireSettings();
  wireWardrobe();
  wireControls();
  wireTouchControls();
  setSkin(selectedSkin, true);
  syncCrouchUI(); syncAimUI(); syncViewUI(); updateHintText();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(layoutHud).catch(() => {});
  document.getElementById('loading').classList.add('hide');
  perfStart = performance.now(); lastResChange = perfStart;
  requestAnimationFrame(frame);
}
start().catch((e) => {
  console.error(e);
  document.getElementById('loadingText').textContent = 'The world did not load. Refresh the page to try again.';
});
