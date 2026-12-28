// VESPERA // DUALITY — GPU retina.
// The Blood WASM brain generates terrain heights, scatter instances and environment
// parameters; this file only turns those buffers into light.

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
if (!gl) { document.getElementById('loadingText').textContent = 'WebGL2 is not available in this browser.'; throw new Error('no webgl2'); }
const multDrawExt = gl.getExtension('WEBGL_multi_draw');
const timerExt = location.search.includes('gpu') ? gl.getExtension('EXT_disjoint_timer_query_webgl2') : null;
let gpuQuery = null, gpuPending = null, gpuMs = 0;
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
float fbm(vec2 p){ float s = 0., a = .5; for (int i = 0; i < 5; i++) { s += a * vnoise(p); p *= 2.03; a *= .5; } return s; }
`;

const GLSL_SKY = `
uniform vec3 uSunDir, uSunColor, uZenith, uHorizon;
uniform float uClouds, uTime;
uniform sampler2D uCloudTex;
vec3 skyColor(vec3 d) {
  float y = max(d.y, 0.0);
  vec3 col = mix(uHorizon, uZenith, pow(1.0 - y, 2.2));
  float sd = max(dot(d, uSunDir), 0.0);
  float sunUp = smoothstep(-0.08, 0.02, uSunDir.y);
  col += uSunColor * (pow(sd, 1400.0) * 34.0 + pow(sd, 40.0) * 0.5 + pow(sd, 5.0) * 0.22) * sunUp;
  if (d.y > 0.03) {
    float cover = uClouds;
    if (cover > 0.01) {
      vec2 base = d.xz / (d.y + 0.16);
      vec2 uv = base * 0.34 + vec2(uTime * 0.004, uTime * 0.0015);
      vec4 c1 = texture(uCloudTex, uv * 0.11);
      vec4 c2 = texture(uCloudTex, uv * 0.23 + 0.31);
      float n = c1.r * 0.6 + c1.g * 0.4;
      float m = c2.r;
      float cov = smoothstep(0.90 - cover, 1.10 - cover + 0.10, n + m * 0.16) * smoothstep(0.02, 0.16, d.y);
      float lit = smoothstep(0.25, 0.85, m + 0.25 * n);
      vec3 ccol = mix(uHorizon * 0.46, uSunColor * 0.82 + 0.22, 0.32 + 0.68 * lit);
      ccol += uSunColor * pow(sd, 8.0) * 0.45 * sunUp;
      col = mix(col, ccol, cov * 0.92);
    }
  }
  vec3 below = mix(uHorizon * 0.62, vec3(0.015, 0.02, 0.026), smoothstep(0.0, 0.30, -d.y));
  col = mix(below, col, smoothstep(-0.02, 0.02, d.y));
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
  // Rotated 10-tap Vogel disk: smooth penumbra without per-fragment blocker-search shimmer.
  float ang = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831;
  float ca = cos(ang), sa = sin(ang);
  float s = 0.0;
  for (int i = 0; i < 10; i++) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / 10.0) * 2.4;
    float a = fi * 2.39996323;
    vec2 o = vec2(cos(a), sin(a)) * r;
    o = vec2(o.x * ca - o.y * sa, o.x * sa + o.y * ca);
    float d = texture(uShadow, proj.xy + o * texel).r;
    s += proj.z - bias <= d ? 1.0 : 0.0;
  }
  return s / 10.0;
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
  vec3 amb = mix(groundAmb, skyAmb, N.y * 0.5 + 0.5) * albedo * 0.26;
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
in vec3 vPos, vNormal;
in float vSurfaceH;
in vec4 vShadow;
out vec4 o;
uniform sampler2D uHeightTex, uDetail, uMeadowTex, uRockTex;
uniform vec3 uSkyAmb, uGroundAmb;
uniform vec3 uGrass, uRock, uSand, uSnow, uWaterCol;
uniform float uWaterLevel, uSnowLine, uRockSlope, uSize;
uniform float uFogDensity, uFogHeight;
${GLSL_NOISE}
${GLSL_SKY}
${GLSL_CLOUD_SHADOW}
${GLSL_SHADOW}
${GLSL_PBR}
void main(){
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vPos);
  float h = vSurfaceH;
  // Fine procedural detail normals: strata on rock, ripples on sand.
  float n1 = vnoise(vPos.xz * 0.045) * 0.6 + vnoise(vPos.xz * 0.09 + 3.1) * 0.4;
  float n2 = vnoise(vPos.xz * 0.22 + 3.7);
  float slope = 1.0 - N.y;
  float grain = (vnoise(vPos.xz * 1.7) - 0.5) * 2.0;
  float nearDist = length(vPos - uCamPos);
  float nearK = 1.0 - smoothstep(8.0, 60.0, nearDist);

  float wSand = 1.0 - smoothstep(uWaterLevel + 0.15, uWaterLevel + 1.05, h + (n2 - 0.5) * 0.5);
  float wRock = smoothstep(uRockSlope - 0.10, uRockSlope + 0.10, slope + (n1 - 0.5) * 0.12);
  float wSnow = smoothstep(uSnowLine - 9.0 + (n1 - 0.5) * 12.0, uSnowLine + 4.0, h) * (1.0 - smoothstep(0.40, 0.78, slope) * 0.92);
  // High peaks turn to bare rock before snow.
  wRock = max(wRock, smoothstep(uSnowLine - 22.0, uSnowLine - 4.0, h) * 0.55);
  float wGrass = clamp(1.0 - wSand - wRock - wSnow, 0.0, 1.0);
  float sum = wSand + wRock + wSnow + wGrass + 1e-5;
  wSand /= sum; wRock /= sum; wSnow /= sum; wGrass /= sum;

  // PBR-style pattern maps: tiled meadow (grass/soil/blades) and fractured rock.
  vec4 m1 = texture(uMeadowTex, vPos.xz * 0.16);
  vec4 m2 = texture(uMeadowTex, vPos.xz * 0.62 + 0.37);
  vec4 r1 = texture(uRockTex, vPos.xz * 0.11);
  vec4 r2 = texture(uRockTex, vPos.xz * 0.45 + 0.19);
  float patchN = vnoise(vPos.xz * 0.045 + 11.0);
  vec3 grass = uGrass * (0.42 + 1.15 * m1.r) * (0.72 + 0.56 * m2.r);
  grass = mix(grass, grass * vec3(1.30, 1.14, 0.64), smoothstep(0.45, 0.8, patchN));
  float rn = vnoise(vPos.xz * 0.22 + vPos.y * 0.13);
  float strata = 0.5 + 0.5 * sin(vPos.y * 0.42 + rn * 5.0 + n1 * 4.0);
  vec3 rock = uRock * (0.55 + 0.85 * r1.r) * (0.72 + 0.56 * r2.r) * (0.80 + 0.36 * strata);
  vec3 sand = uSand * (0.82 + 0.25 * n2);
  vec3 snow = uSnow * (0.93 + 0.07 * grain);
  vec3 albedo = grass * wGrass + rock * wRock + sand * wSand + snow * wSnow;
  float rough = 0.92 * wGrass + 0.80 * wRock + 0.86 * wSand + 0.50 * wSnow;
  // Slope cavity darkening grounds crevices.
  float cavity = mix(1.0, 0.72, smoothstep(0.15, 0.7, slope));
  albedo *= cavity;

  // Wet shoreline darkening.
  float wet = 1.0 - smoothstep(uWaterLevel, uWaterLevel + 0.55, h);
  albedo *= (1.0 - wet * 0.35);
  rough = mix(rough, 0.35, wet * 0.6);

  // Soil / dry-grass breaks and mottling.
  float soil = smoothstep(0.58, 0.82, vnoise(vPos.xz * 0.55 + 3.1));
  albedo = mix(albedo, albedo * vec3(1.22, 1.12, 0.82), soil * 0.5 * wGrass);

  // Tiled procedural detail: three scales of height/normal grain break up flat faces.
  vec4 dA = texture(uDetail, vPos.xz * 0.085);
  vec4 dB = texture(uDetail, vPos.xz * 0.37 + 0.37);
  vec4 dC = texture(uDetail, vPos.xz * 1.35 + 0.71);
  vec2 dn = (dA.xy * 2.0 - 1.0) * 0.9 + (dB.xy * 2.0 - 1.0) * 0.55 + (dC.xy * 2.0 - 1.0) * (0.9 * nearK);
  float detA = mix(1.0, 0.70 + 0.60 * dA.a, 0.55) * mix(1.0, 0.76 + 0.48 * dB.a, 0.45);
  detA *= mix(1.0, 0.62 + 0.76 * dC.a, 0.75 * nearK);
  albedo *= detA;

  // Pattern map normals (meadow blades/clumps, rock fractures) + occlusion in A.
  vec2 mn = (m1.gb * 2.0 - 1.0) * 0.75 + (m2.gb * 2.0 - 1.0) * (0.85 * nearK);
  vec2 rkn = (r1.gb * 2.0 - 1.0) * 0.95 + (r2.gb * 2.0 - 1.0) * (0.85 * nearK);
  vec2 pnrm = mn * wGrass + rkn * wRock + (dn * 0.5) * (wSand + wSnow);
  float patAO = mix(1.0, mix(m1.a, r1.a, wRock), 0.65);
  albedo *= mix(0.78, 1.12, patAO);
  // Micro normal perturbation from pattern maps, detail map and grain.
  N = normalize(N + vec3(pnrm.x, 0.0, pnrm.y) * (0.42 + 0.22 * wRock) + vec3(dn.x, 0.0, dn.y) * (0.20 + 0.12 * wRock) + vec3(grain, 0.0, -grain) * 0.05);

  float sh = shadowFactor(vShadow, N, uSunDir) * cloudShadow(vPos);
  vec3 col = pbrLight(albedo, rough, N, V, uSunDir, uSunColor, sh, uSkyAmb, uGroundAmb);

  // Height + distance fog with sun in-scattering.
  float dist = length(vPos - uCamPos);
  float hf = exp(-max(h - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyColor(vdir);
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

const VS_PROPS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in float aMat;
layout(location=5) in vec2 aUv;
layout(location=6) in vec3 iPos;
layout(location=7) in vec4 iParams; // scale, rotY, kind, variation
uniform mat4 uViewProj, uLightVP;
uniform float uTime;
out vec3 vPos, vNormal;
out vec4 vShadow;
out float vMat, vVar, vLocalY;
out vec2 vUv;
void main(){
  float scale = iParams.x, rot = iParams.y, kind = iParams.z, variation = iParams.w;
  float c = cos(rot), s = sin(rot);
  vec3 lp = vec3(aPos.x * c - aPos.z * s, aPos.y, aPos.x * s + aPos.z * c);
  vec3 ln = vec3(aNormal.x * c - aNormal.z * s, aNormal.y, aNormal.x * s + aNormal.z * c);
  // Wind sway on foliage and grass: taller parts move more.
  float foliage = (aMat < 0.5 || (aMat > 2.5 && aMat < 3.5)) ? 0.0 : 1.0;
  float hLocal = max(aPos.y, 0.0);
  float wave = sin(uTime * 1.7 + iPos.x * 0.35 + iPos.z * 0.27) * 0.045 + sin(uTime * 3.1 + iPos.z * 0.7) * 0.015;
  lp.x += wave * foliage * hLocal * 0.5;
  lp.z += wave * 0.6 * foliage * hLocal * 0.5;
  vec3 world = iPos + lp * scale;
  vPos = world; vNormal = normalize(ln); vMat = aMat; vVar = variation; vLocalY = aPos.y;
  vUv = aUv;
  vShadow = uLightVP * vec4(world + normalize(ln) * 0.12, 1.0);
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const VS_PROPS_DEPTH = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=2) in float aMat;
layout(location=5) in vec2 aUv;
layout(location=6) in vec3 iPos;
layout(location=7) in vec4 iParams;
uniform mat4 uLightVP;
out vec2 vUv;
out float vMat;
void main(){
  float c = cos(iParams.y), s = sin(iParams.y);
  vec3 lp = vec3(aPos.x * c - aPos.z * s, aPos.y, aPos.x * s + aPos.z * c);
  vUv = aUv; vMat = aMat;
  gl_Position = uLightVP * vec4(iPos + lp * iParams.x, 1.0);
}`;

const FS_DEPTH_ALPHA = `#version 300 es
precision highp float;
in vec2 vUv;
in float vMat;
uniform sampler2D uFoliage0, uFoliage1;
void main(){
  if (vMat > 0.5 && vMat < 1.5) { if (texture(uFoliage0, vUv).a < 0.45) discard; }
  else if (vMat > 1.5 && vMat < 2.5) { if (texture(uFoliage1, vUv).a < 0.45) discard; }
}`;

const FS_PROPS = `#version 300 es
precision highp float;
in vec3 vPos, vNormal;
in vec4 vShadow;
in float vMat, vVar, vLocalY;
in vec2 vUv;
out vec4 o;
uniform sampler2D uDetail, uFoliage0, uFoliage1, uRockPattern;
uniform vec3 uSkyAmb, uGroundAmb, uTreeCol, uRockCol, uGrassCol, uSnowCol;
uniform float uSnowLine, uFogDensity, uFogHeight, uWaterLevel;
${GLSL_NOISE}
${GLSL_SKY}
${GLSL_CLOUD_SHADOW}
${GLSL_SHADOW}
${GLSL_PBR}
void main(){
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vPos);
  if (!gl_FrontFacing) N = -N;
  vec3 albedo; float rough; float alpha = 1.0;
  if (vMat < 0.5) { // bark
    albedo = vec3(0.13, 0.09, 0.06) * (0.7 + 0.6 * vVar); rough = 0.95;
  } else if (vMat < 1.5) { // conifer needle card
    vec4 tx = texture(uFoliage0, vUv);
    if (tx.a < 0.45) discard;
    albedo = uTreeCol * (0.55 + 0.85 * tx.r) * (0.72 + 0.5 * vVar);
    rough = 0.88;
  } else if (vMat < 2.5) { // broadleaf cluster card
    vec4 tx = texture(uFoliage1, vUv);
    if (tx.a < 0.45) discard;
    albedo = uTreeCol * vec3(1.22, 1.18, 0.85) * (0.55 + 0.9 * tx.r) * (0.72 + 0.5 * vVar);
    rough = 0.86;
  } else if (vMat < 3.5) { // rock
    vec4 rp = texture(uRockPattern, vPos.xz * 0.28 + vPos.y * 0.17);
    float strata = 0.55 + 0.55 * vnoise(vPos.xz * 0.9 + vPos.y * 0.4) + 0.18 * sin(vPos.y * 1.6 + vVar * 9.0);
    albedo = mix(uRockCol * 0.72, uRockCol * vec3(0.95, 0.9, 0.82), vVar) * (0.5 + 0.95 * rp.r) * strata;
    rough = 0.80;
  } else {
    albedo = uGrassCol * (0.6 + 0.4 * vVar); rough = 0.95;
  }
  // Procedural detail texture adds surface grain to rocks and foliage.
  vec3 dTex = texture(uDetail, vPos.xz * 0.30 + vPos.y * 0.17).xyz * 2.0 - 1.0;
  float dGrain = texture(uDetail, vPos.xz * 0.9 + vPos.y * 0.4).a;
  if (vMat > 2.5 && vMat < 3.5) {
    vec4 rp2 = texture(uRockPattern, vPos.xz * 0.28 + vPos.y * 0.17);
    albedo *= 0.78 + 0.44 * rp2.a;
    N = normalize(N + vec3(rp2.gb * 2.0 - 1.0, 0.0).xzy * 0.85 + dTex * 0.45);
  }
  // Snow settles on upward faces above the snow line.
  float snowW = smoothstep(uSnowLine - 6.0, uSnowLine + 2.0, vPos.y) * smoothstep(0.15, 0.55, N.y);
  if (vMat < 0.5 || (vMat > 0.5 && vMat < 2.5)) snowW = 0.0;
  albedo = mix(albedo, uSnowCol * 0.95, snowW * 0.85);
  rough = mix(rough, 0.5, snowW * 0.8);

  float sh = shadowFactor(vShadow, N, uSunDir) * cloudShadow(vPos);
  vec3 col = pbrLight(albedo, rough, N, V, uSunDir, uSunColor, sh, uSkyAmb, uGroundAmb);
  if (vMat > 0.5 && vMat < 2.5) {
    // Leaves transmit light: add a backlit glow and extra sky ambient.
    col += albedo * uSunColor * pow(max(dot(-V, uSunDir), 0.0), 2.0) * 0.45 * sh;
    col += albedo * uSkyAmb * 0.30;
  }
  float dist = length(vPos - uCamPos);
  float hf = exp(-max(vPos.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyColor(vdir);
  col = mix(col, fogCol, clamp(fog, 0.0, 0.92));
  o = vec4(col, 1.0);
}`;

const VS_BIRDS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 iPos;
layout(location=2) in vec3 iVel;
layout(location=3) in vec2 iMisc; // flap phase, kind
uniform mat4 uViewProj;
uniform float uTime;
out vec3 vWorld;
out float vKind;
void main(){
  float phase = iMisc.x, kind = iMisc.y;
  vec3 v = iVel; v.y = 0.0;
  float vl = length(v);
  v = vl > 0.01 ? v / vl : vec3(0.0, 0.0, -1.0);
  float c = v.z, s = v.x; // yaw so local +z aligns with velocity
  // wing flap: tips rise and fall; glide gaps by phase
  float flap = sin(uTime * (8.5 + kind * 1.5) + phase) * 0.55 + 0.15;
  float wing = abs(aPos.x);
  vec3 lp = vec3(aPos.x, aPos.y + flap * wing, aPos.z);
  float scale = 1.25 + kind * 0.35;
  vec3 rp = vec3(lp.x * c + lp.z * s, lp.y, -lp.x * s + lp.z * c) * scale;
  vec3 world = iPos + rp;
  // gentle vertical bob from the velocity
  world.y += iVel.y * 0.3;
  vWorld = world; vKind = kind;
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FS_BIRDS = `#version 300 es
precision highp float;
in vec3 vWorld;
in float vKind;
out vec4 o;
uniform vec3 uCamPos, uSkyAmb;
uniform float uFogDensity, uFogHeight, uWaterLevel;
${GLSL_NOISE}
${GLSL_SKY}
void main(){
  vec3 base = mix(vec3(0.10, 0.10, 0.12), vec3(0.72, 0.74, 0.80), step(0.5, vKind));
  vec3 col = base * (uSkyAmb * 1.1 + uSunColor * 0.35);
  float dist = length(vWorld - uCamPos);
  float hf = exp(-max(vWorld.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  col = mix(col, skyColor(normalize(vWorld - uCamPos)), clamp(fog, 0.0, 0.95));
  o = vec4(col, 1.0);
}`;

const VS_GRASS = `#version 300 es
layout(location=0) in vec3 aBlade;
uniform mat4 uViewProj, uLightVP;
uniform sampler2D uHeightTex;
uniform vec3 uCamPos;
uniform float uSize, uWaterLevel, uSnowLine, uTime;
out vec3 vWorld, vNormal;
out float vH, vVar;
out vec4 vShadow;
float h11(float n){ return fract(sin(n) * 43758.5453); }
void main(){
  float id = float(gl_InstanceID);
  float cell = 0.19;
  float gx = mod(id, 140.0);
  float gz = floor(id / 140.0);
  vec2 camCell = floor(uCamPos.xz / cell);
  vec2 ccell = camCell + vec2(gx - 70.0, gz - 70.0); // integer world cell, stable per location
  vec2 wpos2 = (ccell + 0.5) * cell;
  float seed = ccell.x * 127.1 + ccell.y * 311.7;
  float r1 = h11(seed + 0.7), r2 = h11(seed + 3.1), r3 = h11(seed + 5.3), r4 = h11(seed + 9.7);
  wpos2 += (vec2(r1, r2) - 0.5) * cell * 0.9;
  vec2 d = wpos2 - uCamPos.xz;
  float dist = length(d);
  float inside = step(dist, 13.1);
  vec2 huv = wpos2 / uSize + 0.5;
  float ground = textureLod(uHeightTex, clamp(huv, 0.001, 0.999), 0.0).r;
  float inWorld = step(0.002, huv.x) * step(huv.x, 0.998) * step(0.002, huv.y) * step(huv.y, 0.998);
  float ok = inside * inWorld
    * smoothstep(uWaterLevel + 0.05, uWaterLevel + 0.5, ground)
    * (1.0 - smoothstep(uSnowLine - 2.0, uSnowLine + 1.0, ground));
  float fade = 1.0 - smoothstep(10.0, 13.1, dist);
  float clump = h11(floor(wpos2.x * 0.35) * 7.1 + floor(wpos2.y * 0.35) * 13.7);
  float height = (0.10 + 0.28 * r3 + 0.14 * clump) * ok * fade;
  float width = (0.011 + 0.011 * r4) * ok;
  float ang = r1 * 6.2831;
  float lean = 0.25 + 0.55 * r2;
  float wind = sin(uTime * 1.9 + wpos2.x * 0.35 + wpos2.y * 0.28) * 0.5 + sin(uTime * 3.3 + wpos2.x * 0.9 + wpos2.y * 0.5) * 0.25;
  float h = aBlade.y;
  float bend = h * h;
  vec3 up = vec3(sin(ang) * lean * (0.25 + 0.75 * bend) + wind * (0.15 + 0.35 * bend), 1.0, cos(ang) * lean * (0.25 + 0.75 * bend) + wind * (0.08 + 0.22 * bend));
  vec3 side = vec3(cos(ang), 0.0, -sin(ang)) * width * (1.0 - h * 0.85);
  vec3 world = vec3(wpos2.x, ground - 0.02, wpos2.y) + side * aBlade.x + up * h * height;
  vWorld = world; vH = h; vVar = r4;
  vNormal = normalize(vec3(cos(ang) * 0.35, 1.0, -sin(ang) * 0.35));
  vShadow = uLightVP * vec4(world + vec3(0.0, 0.06, 0.0), 1.0);
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FS_GRASS = `#version 300 es
precision highp float;
in vec3 vWorld, vNormal;
in float vH, vVar;
in vec4 vShadow;
out vec4 o;
uniform sampler2D uShadow;
uniform vec3 uSkyAmb, uGroundAmb, uGrassCol, uCamPos;
uniform float uFogDensity, uFogHeight, uWaterLevel;
${GLSL_NOISE}
${GLSL_SKY}
${GLSL_CLOUD_SHADOW}
void main(){
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorld);
  vec3 proj = vShadow.xyz / vShadow.w * 0.5 + 0.5;
  float sh = 1.0;
  if (proj.x > 0.0 && proj.x < 1.0 && proj.y > 0.0 && proj.y < 1.0 && proj.z < 1.0) {
    sh = proj.z - 0.0014 <= texture(uShadow, proj.xy).r ? 1.0 : 0.0;
  }
  sh *= cloudShadow(vWorld);
  vec3 base = uGrassCol * (0.55 + 0.40 * vVar);
  base = mix(base, base * vec3(1.22, 1.14, 0.78), vH * 0.65);
  base *= 0.72 + 0.5 * vnoise(vWorld.xz * 2.3 + vVar * 9.0);
  float ndl = max(dot(N, uSunDir), 0.0) * 0.6 + 0.4;
  vec3 col = base * (uSunColor * ndl * sh * 0.85 + uSkyAmb * 0.45 + uGroundAmb * 0.35);
  col += base * uSunColor * pow(max(dot(-V, uSunDir), 0.0), 2.0) * 0.25 * sh;
  float dist = length(vWorld - uCamPos);
  float hf = exp(-max(vWorld.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  col = mix(col, skyColor(normalize(vWorld - uCamPos)), clamp(fog, 0.0, 0.9));
  o = vec4(col, 1.0);
}`;

const VS_WATER = `#version 300 es
layout(location=0) in vec2 aXZ;
uniform mat4 uViewProj;
uniform float uWaterLevel, uTime, uSize;
out vec3 vPos;
void main(){
  float span = uSize * 14.0;
  float x = aXZ.x * span, z = aXZ.y * span;
  float w = sin(x * 0.09 + uTime * 0.9) * 0.10 + sin(z * 0.13 - uTime * 1.1) * 0.08 + sin((x + z) * 0.05 + uTime * 0.6) * 0.12;
  vPos = vec3(x, uWaterLevel + w, z);
  gl_Position = uViewProj * vec4(vPos, 1.0);
}`;

const FS_WATER = `#version 300 es
precision highp float;
in vec3 vPos;
out vec4 o;
uniform sampler2D uHeightTex, uShadow, uReflTex;
uniform mat4 uReflVP;
uniform float uSize, uWaterLevel, uFogDensity, uFogHeight;
uniform vec3 uWaterCol, uCamPos, uSkyAmb;
${GLSL_NOISE}
${GLSL_SKY}
vec3 waterNormal(vec2 p, float t){
  float e = 0.35;
  float h0 = sin(p.x * 0.22 + t * 1.4) * 0.14 + sin(p.y * 0.27 - t * 1.7) * 0.11 + vnoise(p * 0.28 + t * 0.2) * 0.26;
  float hx = sin((p.x + e) * 0.22 + t * 1.4) * 0.14 + sin(p.y * 0.27 - t * 1.7) * 0.11 + vnoise((p + vec2(e, 0.0)) * 0.28 + t * 0.2) * 0.26;
  float hz = sin(p.x * 0.22 + t * 1.4) * 0.14 + sin((p.y + e) * 0.27 - t * 1.7) * 0.11 + vnoise((p + vec2(0.0, e)) * 0.28 + t * 0.2) * 0.26;
  return normalize(vec3(-(hx - h0) * 1.7, 1.0, -(hz - h0) * 1.7));
}
void main(){
  vec3 V = normalize(uCamPos - vPos);
  vec3 N = waterNormal(vPos.xz, uTime);
  // Terrain depth below this point (heightmap texture is 257x257 over uSize).
  vec2 huv = vPos.xz / uSize + 0.5;
  float inside = step(0.0, huv.x) * step(huv.x, 1.0) * step(0.0, huv.y) * step(huv.y, 1.0);
  float ground = mix(uWaterLevel - 40.0, texture(uHeightTex, clamp(huv, 0.001, 0.999)).r, inside);
  float depth = max(uWaterLevel - ground, 0.0);

  float dcam = length(vPos - uCamPos);
  vec3 R = reflect(-V, N);
  R.y = max(R.y, 0.02);
  vec3 refl = skyColor(R);
  // Planar reflection of the real scene (mirrored half-res pass), distorted by waves.
  vec4 rp = uReflVP * vec4(vPos.x, uWaterLevel, vPos.z, 1.0);
  vec2 ruv = rp.xy / max(abs(rp.w), 0.001) * 0.5 + 0.5;
  float distort = 0.05 / (1.0 + dcam * 0.012);
  vec2 suv = clamp(ruv + N.xz * distort, 0.002, 0.998);
  float rvalid = step(0.0, rp.w) * smoothstep(0.0, 0.07, ruv.x) * smoothstep(1.0, 0.93, ruv.x)
               * smoothstep(0.0, 0.06, ruv.y) * smoothstep(1.0, 0.94, ruv.y);
  vec3 sceneRefl = texture(uReflTex, suv).rgb;
  refl = mix(refl, sceneRefl, rvalid * 0.88);
  float fres = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);

  // Sun specular streak (GGX-ish tight lobe).
  vec3 H = normalize(V + uSunDir);
  float ndh = max(dot(N, H), 0.0);
  float spec = pow(ndh, 1200.0) * 26.0 + pow(ndh, 420.0) * 0.05 + pow(ndh, 90.0) * 0.012;

  vec3 shallow = uWaterCol * 1.15 + vec3(0.012, 0.045, 0.045);
  vec3 deep = uWaterCol * 0.35 + vec3(0.008, 0.028, 0.038);
  vec3 body = mix(shallow, deep, smoothstep(0.0, 4.0, depth));
  body *= mix(0.5, 1.0, max(uSunDir.y, 0.0)) * (uSunColor * 0.42 + uSkyAmb * 0.55);

  vec3 col = mix(body, refl, fres) + uSunColor * spec * smoothstep(0.0, 0.15, uSunDir.y) * clamp(0.25 + 2.2 * fres, 0.25, 1.0);
  // Shore foam.
  float foamLine = 1.0 - smoothstep(0.0, 0.16, depth);
  float foam = foamLine * smoothstep(0.70, 0.97, vnoise(vPos.xz * 1.6 + uTime * 0.4)) * 0.16;
  col = mix(col, vec3(0.80, 0.86, 0.88) * (uSunColor * 0.35 + 0.45), foam);

  float dist = dcam;
  float hf = exp(-max(vPos.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyColor(vdir);
  col = mix(col, fogCol, clamp(fog, 0.0, 0.96));
  // Blend to opaque at the far rim so the ocean merges into the horizon.
  float alpha = mix(0.94, 1.0, smoothstep(150.0, 600.0, dist));
  o = vec4(col, alpha);
}`;

const FS_AO = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uDepth;
uniform mat4 uInvViewProj, uViewProj;
uniform vec3 uCamPos;
float h21(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 wpos(vec2 uv){
  vec4 p = uInvViewProj * vec4(uv * 2.0 - 1.0, texture(uDepth, uv).r * 2.0 - 1.0, 1.0);
  return p.xyz / p.w;
}
void main(){
  // Sky pixels (cleared depth) have no occlusion; skip the hemisphere taps and blur input.
  if (texture(uDepth, vUv).r >= 0.99999) { o = vec4(1.0); return; }
  vec3 P = wpos(vUv);
  vec3 Pr = wpos(vUv + vec2(0.0025, 0.0));
  vec3 Pu = wpos(vUv + vec2(0.0, 0.0025));
  vec3 N = normalize(cross(Pu - P, Pr - P));
  float ground = 1.0 - smoothstep(0.25, 0.55, abs(N.y)); // fade AO on open flat ground
  float radius = 1.6;
  float ang = h21(gl_FragCoord.xy) * 6.2831;
  float occ = 0.0;
  vec3 up = abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 T = normalize(cross(up, N));
  vec3 B = cross(N, T);
  for (int i = 0; i < 8; i++) {
    float fi = float(i);
    float a = ang + fi * 2.399963;
    float r = sqrt((fi + 0.5) / 8.0);
    float z = sqrt(max(0.0, 1.0 - r * r));
    vec3 dir = T * cos(a) * r + B * sin(a) * r + N * z;
    vec3 S = P + dir * radius * (0.35 + 0.65 * r);
    vec4 clip = uViewProj * vec4(S, 1.0);
    vec2 suv = clip.xy / clip.w * 0.5 + 0.5;
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;
    vec3 SP = wpos(suv);
    float sampleDist = distance(SP, uCamPos);
    float pointDist = distance(S, uCamPos);
    float range = smoothstep(0.0, 1.0, radius / max(abs(sampleDist - pointDist), 0.001));
    occ += sampleDist < pointDist - 0.12 ? range : 0.0;
  }
  float ao = 1.0 - clamp(occ / 8.0 * 1.35, 0.0, 0.85) * (0.45 + 0.55 * ground);
  o = vec4(ao, ao, ao, 1.0);
}`;

const FS_BRIGHT = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
void main(){
  vec3 c = texture(uTex, vUv).rgb;
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float k = smoothstep(1.1, 2.6, l);
  o = vec4(c * k, 1.0);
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
uniform vec2 uSunPos, uViewport;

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
    for (int i = 0; i < 5; i++) {
      float fi = float(i);
      float a = fi * 2.39996323;
      float r = sqrt((fi + 0.5) / 5.0);
      vec2 uv = vUv + vec2(cos(a), sin(a)) * r * radUV;
      // Keep sharp foreground from bleeding into the blur.
      float sampleDepth = texture(uDepth, clamp(uv, 0.001, 0.999)).r;
      vec4 swp = uInvViewProj * vec4(clamp(uv, 0.001, 0.999) * 2.0 - 1.0, sampleDepth * 2.0 - 1.0, 1.0);
      float sdist = length(swp.xyz / swp.w - uCamPos);
      float wgt = 1.0 - clamp((sdist - uFocus) * uAperture / max(sdist, 0.5) * 0.9, 0.0, 0.85);
      acc += texture(uScene, clamp(uv, 0.001, 0.999)).rgb * wgt;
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
    float g = 0.62;
    float hg = (1.0 - g * g) / (12.566 * pow(1.0 + g * g - 2.0 * g * cosSun, 1.5));
    vec3 scatterColor = uSunColor * (0.22 + hg * 1.5) + uHorizon * 0.25;
    float dens = uFogDensity * 3.2;
    for (int i = 0; i < 5; i++) {
      float t = startT + float(i) * stepLen;
      if (t > maxDist) break;
      vec3 p = uCamPos + rayDir * t;
      float d = dens * exp(-max(p.y - uWaterLevel, 0.0) / uFogHeight);
      optical += d * stepLen;
    }
    float T = exp(-optical);
    col = col * mix(1.0, T, 0.55) + scatterColor * (1.0 - T) * 0.22;
  }

  col *= mix(0.48, 1.0, texture(uAO, vUv).r);
  col += texture(uBloomA, vUv).rgb * 0.28 + texture(uBloomB, vUv).rgb * 0.22;

  // --- Screen-space sun shafts ---
  if (uSunVis > 0.001) {
    vec2 stepDir = (uSunPos - vUv) / 5.0;
    vec2 uv = vUv;
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    for (int i = 0; i < 5; i++) {
      uv += stepDir;
      float wgt = 1.0 - float(i) / 5.0;
      acc += texture(uBloomA, clamp(uv, 0.002, 0.998)).rgb * wgt;
      wsum += wgt;
    }
    col += (acc / wsum) * uSunVis * 0.30;
  }

  col = aces(col * uExposure);
  // Filmic grade: cool shadows, warm highlights, gentle contrast S-curve.
  float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
  col = mix(col, col * vec3(0.92, 0.97, 1.08), (1.0 - l) * 0.24);
  col = mix(col, col * vec3(1.05, 1.00, 0.93), l * 0.18);
  col = col * col * (3.0 - 2.0 * col) * 0.35 + col * 0.65;
  float sat = 1.08;
  col = mix(vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), col, sat);
  col = pow(max(col, 0.0), vec3(1.0 / 2.2));
  vec2 q = vUv - 0.5;
  col *= 1.0 - dot(q, q) * 0.6;
  col += (hash12(vUv * vec2(1920.0, 1080.0) + fract(uTime)) - 0.5) * 0.016;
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
const progDepthProps = program(VS_PROPS_DEPTH, FS_DEPTH_ALPHA);
const progBirds = program(VS_BIRDS, FS_BIRDS);
const progGrass = program(VS_GRASS, FS_GRASS);
const progWater = program(VS_WATER, FS_WATER);
const progAO = program(VS_FULL, FS_AO);
const progBright = program(VS_FULL, FS_BRIGHT);
const progBlur = program(VS_FULL, FS_BLUR);
const progComposite = program(VS_FULL, FS_COMPOSITE);
const progFxaa = program(VS_FULL, FS_FXAA);

const emptyVAO = gl.createVertexArray();

// ---------------------------------------------------------------------------------------------
// World loading (Blood WASM brain)
// ---------------------------------------------------------------------------------------------
const PRESET_NAMES = ['ALPINE DAWN', 'DUNE SEA', 'COASTAL ISLES', 'SNOW BASIN'];

// Procedural foliage cards (conifer needles, broadleaf cluster) drawn once on a canvas.
let foliageTex = [null, null];
function makeFoliageTexture(kind) {
  const size = 256;
  const cv = document.createElement('canvas'); cv.width = cv.height = size;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, size, size);
  let seed = kind === 0 ? 987654321 : 123456789;
  const rnd = () => { seed = (Math.imul(seed, 16807)) % 2147483647; return (seed & 0x7fffffff) / 2147483647; };
  if (kind === 0) {
    // Conifer bough: drooping side branches with needle tufts, translucent gaps between layers.
    const boughs = 7;
    for (let b = 0; b < boughs; b++) {
      const y0 = 0.08 + b * 0.125;
      const dir = b % 2 === 0 ? 1 : -1;
      const reach = 0.30 + b * 0.025;
      // main branch stroke
      ctx.strokeStyle = 'rgba(190,190,190,0.95)';
      ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.moveTo(128, y0 * size);
      ctx.quadraticCurveTo(128 + dir * reach * 0.55 * size, y0 * size + 4, 128 + dir * reach * size, (y0 + 0.075) * size);
      ctx.stroke();
      // needle tufts along the bough
      for (let i = 0; i < 240; i++) {
        const t = Math.pow(rnd(), 0.8);
        const px = 0.5 + dir * reach * t + (rnd() - 0.5) * 0.045;
        const py = y0 + 0.075 * t + 0.02 * Math.sin(t * 6.0) + (rnd() - 0.5) * 0.03;
        const ang = Math.PI * 0.5 + dir * (0.35 + rnd() * 0.9);
        const len = 0.018 + rnd() * 0.035;
        const g = 150 + Math.floor(rnd() * 105);
        ctx.strokeStyle = `rgba(${g},${g},${g},${0.5 + rnd() * 0.5})`;
        ctx.lineWidth = 0.9 + rnd() * 1.3;
        ctx.beginPath(); ctx.moveTo(px * size, py * size);
        ctx.lineTo((px + Math.cos(ang) * len) * size, (py + Math.sin(ang) * len) * size);
        ctx.stroke();
      }
    }
  } else {
    // Broadleaf cluster: distinct leaf clumps around the crown.
    for (let c = 0; c < 9; c++) {
      const ca = rnd() * Math.PI * 2, cr = Math.pow(rnd(), 0.6) * 0.30;
      const cx = 0.5 + Math.cos(ca) * cr, cy = 0.5 + Math.sin(ca) * cr * 0.9;
      for (let i = 0; i < 150; i++) {
        const r = Math.pow(rnd(), 0.6) * 0.16;
        const a = rnd() * Math.PI * 2;
        const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r * 0.9;
        const ang = rnd() * Math.PI;
        const g = 130 + Math.floor(rnd() * 120);
        ctx.fillStyle = `rgba(${g},${g},${g},${0.7 + rnd() * 0.3})`;
        ctx.beginPath();
        ctx.ellipse(x * size, y * size, 4 + rnd() * 5, 1.8 + rnd() * 2.0, ang, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cv);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

// Tileable cloud density texture (256²): R = low, G = mid detail, B = high detail.
let cloudTex = null;
function makeCloudTexture(size = 256) {
  const data = new Uint8Array(size * size * 4);
  const hash = (x, y, sd) => {
    x = ((x % 256) + 256) % 256; y = ((y % 256) + 256) % 256;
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
    const low = pn(u, v, 4, 51) * 0.55 + pn(u, v, 8, 52) * 0.3 + pn(u, v, 16, 53) * 0.15;
    const mid = pn(u, v, 12, 61) * 0.6 + pn(u, v, 24, 62) * 0.4;
    const hi = pn(u, v, 32, 71) * 0.55 + pn(u, v, 64, 72) * 0.45;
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
function makePatternTexture(kind, size = 512) {
  const data = new Uint8Array(size * size * 4);
  const hash = (x, y, sd) => {
    x = ((x % 256) + 256) % 256; y = ((y % 256) + 256) % 256;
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
      const clump = pn(u, v, 14, 1) * 0.45 + pn(u, v, 42, 2) * 0.35 + pn(u, v, 120, 3) * 0.2;
      const fine = hash(x, y, 99) * 0.5 + hash(x >> 1, y, 17) * 0.5;
      const strand = pn(u, v * 4.0, 256, 5) * 0.5 + fine * 0.5;
      const soil = pn(u, v, 7, 23);
      hgt = clump * 0.72 + strand * 0.28;
      a = 0.52 + (strand - 0.5) * 0.9 + (clump - 0.5) * 0.7;
      if (soil < 0.40) { a *= 0.60; hgt *= 0.55; }
    } else {
      const base = pn(u, v, 7, 31) * 0.5 + pn(u, v, 26, 32) * 0.3 + pn(u, v, 90, 33) * 0.2;
      const crackN = Math.abs(pn(u, v, 11, 37) - 0.5) * 2.0;
      const crack = Math.pow(1.0 - Math.min(1.0, crackN), 3.0);
      const strata = Math.sin((v * 13.0 + base * 4.0) * 6.2831) * 0.5 + 0.5;
      hgt = base * 0.7 + strata * 0.15 - crack * 0.45;
      a = 0.55 + (base - 0.5) * 0.8 + (strata - 0.5) * 0.28 - crack * 0.35;
    }
    height[y * size + x] = hgt;
    alb[y * size + x] = Math.max(0, Math.min(1, a));
  }
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = (y * size + x) * 4;
    const l = height[y * size + ((x - 1 + size) % size)], r = height[y * size + ((x + 1) % size)];
    const up = height[((y - 1 + size) % size) * size + x], dn = height[((y + 1) % size) * size + x];
    const nx = (l - r) * 6.0, ny = (up - dn) * 6.0, nz = 1.0, nl = Math.hypot(nx, ny, nz) || 1;
    data[i] = Math.round(alb[y * size + x] * 255);
    data[i + 1] = Math.round((nx / nl * 0.5 + 0.5) * 255);
    data[i + 2] = Math.round((ny / nl * 0.5 + 0.5) * 255);
    data[i + 3] = Math.round(Math.max(0, Math.min(1, height[y * size + x])) * 255);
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
function makeDetailTexture(size = 256) {
  const data = new Uint8Array(size * size * 4);
  const hash = (x, y) => { let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263)) >>> 0; h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0; return ((h ^ (h >>> 16)) >>> 0) / 4294967295; };
  const hgt = new Float32Array(size * size);
  const oct = [[4, 0.55], [8, 0.28], [16, 0.17]];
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
    const nx = (l - r) * 4.5, ny = (u - dn) * 4.5, nz = 1.0, nl = Math.hypot(nx, ny, nz) || 1;
    const i = (y * size + x) * 4;
    data[i] = Math.round((nx / nl * 0.5 + 0.5) * 255);
    data[i + 1] = Math.round((ny / nl * 0.5 + 0.5) * 255);
    data[i + 2] = Math.round((nz / nl * 0.5 + 0.5) * 255);
    data[i + 3] = Math.round(Math.min(1, Math.max(0, hgt[y * size + x])) * 255);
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
let boidsPtr = 0, playerPtr = 0, inputPtr = 0, sunOutPtr = 0, windOutPtr = 0;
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
  return { heights, instances: inst, count, info };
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

function buildPropGeos() {
  const geos = {};
  // Conifer: trunk + five tiers of crossed needle cards (mat 1).
  let g = [];
  cylinderGeo(g, 0, 2.8, 0.24, 0.11, 7, 0);
  const tiers = 5;
  for (let t = 0; t < tiers; t++) {
    const frac = t / (tiers - 1);
    const cy = 1.5 + frac * 6.3;
    const halfW = 2.7 * (1 - frac * 0.70);
    const halfH = 1.45 - frac * 0.22;
    for (let k = 0; k < 3; k++) {
      const a = (k / 3) * Math.PI + t * 0.35;
      const px = -Math.sin(a) * halfW, pz = Math.cos(a) * halfW;
      pushQuad(g, [-px, cy - halfH, -pz], [px, cy - halfH, pz], [px, cy + halfH, pz], [-px, cy + halfH, -pz], 1,
        [0, 1], [1, 1], [1, 0], [0, 0]);
    }
  }
  geos[0] = makeGeo(g);

  // Broadleaf: short trunk + clustered leaf cards (mat 2).
  g = [];
  cylinderGeo(g, 0, 1.8, 0.22, 0.13, 7, 0);
  const clusters = [[0, 3.0, 0, 2.0], [1.25, 2.5, 0.45, 1.55], [-1.15, 2.6, -0.4, 1.5], [0.15, 3.85, -0.35, 1.45], [-0.2, 2.2, 1.2, 1.3]];
  for (let c = 0; c < clusters.length; c++) {
    const [cx, cy, cz, rr] = clusters[c];
    for (let k = 0; k < 2; k++) {
      const a = k * Math.PI * 0.5 + c * 0.7;
      const dx = Math.cos(a) * rr, dz = Math.sin(a) * rr;
      pushQuad(g, [cx - dx, cy - rr, cz - dz], [cx + dx, cy - rr, cz + dz], [cx + dx, cy + rr, cz + dz], [cx - dx, cy + rr, cz - dz], 2,
        [0, 1], [1, 1], [1, 0], [0, 0]);
    }
  }
  geos[1] = makeGeo(g);

  // Rocks: faceted icosahedra (mat 3)
  g = []; icosphereGeo(g, 1.0, 3, 1, 0.28);
  geos[2] = makeGeo(g);
  g = []; icosphereGeo(g, 1.0, 3, 2, 0.34);
  geos[3] = makeGeo(g);

  // Kind 4 kept as an empty placeholder (near grass is the shader field).
  geos[4] = new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 0]);

  // Far-distance LODs: two crossed foliage cards with a thin trunk (16 tris vs 44).
  g = [];
  cylinderGeo(g, 0, 2.6, 0.22, 0.10, 6, 0);
  for (let k = 0; k < 2; k++) {
    const a = k * Math.PI * 0.5;
    const dx = Math.cos(a) * 2.6, dz = Math.sin(a) * 2.6;
    pushQuad(g, [-dx, 1.0, -dz], [dx, 1.0, dz], [dx, 8.4, dz], [-dx, 8.4, -dz], 1, [0, 1], [1, 1], [1, 0], [0, 0]);
  }
  geos[5] = makeGeo(g);
  g = [];
  cylinderGeo(g, 0, 1.8, 0.2, 0.12, 6, 0);
  for (let k = 0; k < 2; k++) {
    const a = k * Math.PI * 0.5;
    const dx = Math.cos(a) * 1.9, dz = Math.sin(a) * 1.9;
    pushQuad(g, [-dx, 1.2, -dz], [dx, 1.2, dz], [dx, 5.4, dz], [-dx, 5.4, -dz], 2, [0, 1], [1, 1], [1, 0], [0, 0]);
  }
  geos[6] = makeGeo(g);
  return geos;
}

let propGeos = null;
let grassVAO = null;
let grassCount = 0;
let birdVAO = null, birdCount = 0, birdInstBuf = null;
const birdTmp = new Float32Array(BOIDS_N * 8);
function buildBirdMesh() {
  // Two triangle wings (local +z is forward).
  const verts = new Float32Array([
    0, 0, 0.45,   0, 0, -0.35,   -1.15, 0, -0.1,
    0, 0, 0.45,   1.15, 0, -0.1,  0, 0, -0.35,
  ]);
  birdCount = 6;
  birdVAO = gl.createVertexArray();
  gl.bindVertexArray(birdVAO);
  buffer(verts); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
  birdInstBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, birdInstBuf);
  gl.bufferData(gl.ARRAY_BUFFER, BOIDS_N * 8 * 4, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 0); gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 32, 12); gl.vertexAttribDivisor(2, 1);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 32, 24); gl.vertexAttribDivisor(3, 1);
  gl.bindVertexArray(null);
}
function buildGrassBlade() {
  // Curved blade: 4 rows x 2 sides, tapered to the tip; local x across [-1,1], y 0..1.
  const rows = [0, 0.34, 0.68, 1.0];
  const widths = [1.0, 0.84, 0.55, 0.0];
  const verts = [];
  for (let i = 0; i < rows.length; i++) verts.push(-widths[i], rows[i], 0, widths[i], rows[i], 0);
  const idx = [];
  for (let i = 0; i < rows.length - 1; i++) {
    const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
    idx.push(a, b, d, a, d, c);
  }
  grassVAO = gl.createVertexArray();
  gl.bindVertexArray(grassVAO);
  buffer(new Float32Array(verts)); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
  buffer(new Uint16Array(idx), gl.ELEMENT_ARRAY_BUFFER);
  gl.bindVertexArray(null);
  grassCount = idx.length;
}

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

function buildInstanceVAOs(instances, count) {
  // Group by kind; each pass compacts visible instances (frustum culling + far LOD) into one upload per kind.
  const byKind = new Map();
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    const kind = Math.round(instances[o + 5]);
    if (kind === 4) continue; // replaced by the shader grass field
    if (!byKind.has(kind)) byKind.set(kind, []);
    const a = byKind.get(kind);
    a.push(instances[o], instances[o + 1], instances[o + 2], instances[o + 3], instances[o + 4], kind, instances[o + 6]);
  }
  const out = [];
  for (const [kind, arr] of byKind) {
    const n = arr.length / 7;
    const inst = new Float32Array(arr);
    const geoH = propGeos[kind] || propGeos[0];
    const bufH = dynamicInstBuffer(n);
    const high = { vao: makeInstVAO(geoH, bufH), buf: bufH, verts: geoH.length / 9, tmp: new Float32Array(n * 7) };
    const lowKind = kind === 0 ? 5 : kind === 1 ? 6 : -1;
    let low = null;
    if (lowKind >= 0) {
      const geoL = propGeos[lowKind];
      const bufL = dynamicInstBuffer(n);
      low = { vao: makeInstVAO(geoL, bufL), buf: bufL, verts: geoL.length / 9, tmp: new Float32Array(n * 7) };
    }
    out.push({ kind, inst, n, high, low });
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Render targets
// ---------------------------------------------------------------------------------------------
const SHADOW_SIZE = 2048;
const shadowTex = texture2D(SHADOW_SIZE, SHADOW_SIZE, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
const shadowFBO = framebuffer(null, shadowTex);
gl.bindTexture(gl.TEXTURE_2D, shadowTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.NONE);

let renderTargets = null;
let heightTex = null;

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
  const sceneColor = texture2D(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const sceneDepth = texture2D(w, h, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  const sceneFBO = framebuffer(sceneColor, sceneDepth);
  const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1);
  const qw = Math.max(1, w >> 2), qh = Math.max(1, h >> 2);
  const reflTex = texture2D(qw, qh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const reflDepth = texture2D(qw, qh, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  const reflFBO = framebuffer(reflTex, reflDepth);
  const ldrTex = texture2D(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const ldrFBO = framebuffer(ldrTex, null);
  const aoA = texture2D(hw, hh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const aoB = texture2D(hw, hh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const aoAFBO = framebuffer(aoA, null);
  const aoBFBO = framebuffer(aoB, null);
  const bloomA = texture2D(hw, hh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const bloomB = texture2D(hw, hh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const bloom2A = texture2D(qw, qh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const bloom2B = texture2D(qw, qh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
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
  const dayZen = [0.04, 0.135, 0.40], dayHor = [0.58, 0.70, 0.86];
  const setZen = [0.14, 0.18, 0.40], setHor = [1.02, 0.50, 0.24];
  zenith = lerp3(setZen, dayZen, day);
  horizon = lerp3(setHor, dayHor, day);
  if (night > 0) {
    zenith = lerp3(zenith, [0.012, 0.016, 0.04], night);
    horizon = lerp3(horizon, [0.05, 0.06, 0.10], night);
  }
  // Sun colour warms as it lowers.
  const warm = 1 - smoothstep(0.05, 0.34, ev);
  const baseSun = [info[7], info[8], info[9]];
  sunColor = V3.scale(lerp3(lerp3(baseSun, [1.0, 0.5, 0.26], warm * 0.6), [1.0, 0.96, 0.9], smoothstep(0.3, 0.7, ev) * 0.4), info[6] * (0.4 + 0.75 * smoothstep(0.0, 0.45, ev)));
  skyAmb = V3.add(V3.scale(zenith, 0.85), V3.scale(horizon, 0.35));
  groundAmb = V3.scale(V3.add(V3.scale(info.slice(13, 16), 0.8), [0.05, 0.05, 0.05]), 0.65);
  exposure = 1.05 + night * 0.25;
}

// ---------------------------------------------------------------------------------------------
// Camera and input
// ---------------------------------------------------------------------------------------------
const cam = { pos: [0, 40, 120], yaw: 0, pitch: -0.15, fov: 58 * Math.PI / 180, mode: 'cine', vy: 0, onGround: false };
const keys = {};
let pointerLocked = false;
let cineT = 0;

function terrainAt(x, z) {
  return sampleHeight(world.heights, x, z, world.info[0]);
}

function groundAt(x, z) {
  const h = terrainAt(x, z);
  return Math.max(h, world.info[1] - 0.35);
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

canvas.addEventListener('click', () => {
  if (cam.mode !== 'cine' && !pointerLocked) canvas.requestPointerLock?.();
});
document.addEventListener('pointerlockchange', () => { pointerLocked = document.pointerLockElement === canvas; });
document.addEventListener('mousemove', (e) => {
  if (!pointerLocked) return;
  cam.yaw -= e.movementX * 0.0022;
  cam.pitch = Math.max(-1.45, Math.min(1.45, cam.pitch - e.movementY * 0.0022));
});
window.addEventListener('keydown', (e) => { keys[e.code] = true; });
window.addEventListener('keyup', (e) => { keys[e.code] = false; });

function updateCamera(dt) {
  const size = world.info[0];
  if (cam.mode === 'cine') {
    cineT += dt;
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
  } else {
    const fwd = [-Math.sin(cam.yaw) * Math.cos(cam.pitch), Math.sin(cam.pitch), -Math.cos(cam.yaw) * Math.cos(cam.pitch)];
    const flatFwd = V3.norm([fwd[0], 0, fwd[2]]);
    const right = V3.norm(V3.cross(flatFwd, [0, 1, 0]));
    let mx = 0, mz = 0;
    if (keys.KeyW) { mx += flatFwd[0]; mz += flatFwd[2]; }
    if (keys.KeyS) { mx -= flatFwd[0]; mz -= flatFwd[2]; }
    if (keys.KeyD) { mx += right[0]; mz += right[2]; }
    if (keys.KeyA) { mx -= right[0]; mz -= right[2]; }
    const ml = Math.hypot(mx, mz);
    if (ml > 0) { mx /= ml; mz /= ml; }
    if (cam.mode === 'walk') {
      // Smooth render interpolation between fixed 60 Hz Blood physics states.
      const a = Math.min(1, simAcc / SIM_DT);
      cam.pos = [
        playerPrev[0] + (playerCur[0] - playerPrev[0]) * a,
        playerPrev[1] + (playerCur[1] - playerPrev[1]) * a + 1.7,
        playerPrev[2] + (playerCur[2] - playerPrev[2]) * a,
      ];
    } else { // fly
      const speed = (keys.ShiftLeft || keys.ShiftRight) ? 75 : 22;
      cam.pos[0] += (mx * Math.cos(cam.pitch) + fwd[0] * 0) * speed * dt;
      cam.pos[2] += mz * speed * dt;
      cam.pos[0] += fwd[0] * speed * dt * 0;
      if (keys.Space) cam.pos[1] += speed * dt;
      if (keys.ControlLeft || keys.ControlRight || keys.KeyC) cam.pos[1] -= speed * dt;
      // Forward/back also follow pitch in fly mode.
      if (keys.KeyW) { cam.pos[0] += fwd[0] * speed * dt * 0.0; cam.pos[1] += fwd[1] * speed * dt * 0.6; }
      if (keys.KeyS) { cam.pos[1] -= fwd[1] * speed * dt * 0.6; }
      cam.pos[1] = Math.max(cam.pos[1], world.info[1] + 1.0);
    }
    // Keep walk/fly user inside the world.
    const half = size * 0.5 - 2;
    cam.pos[0] = Math.max(-half, Math.min(half, cam.pos[0]));
    cam.pos[2] = Math.max(-half, Math.min(half, cam.pos[2]));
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
  const look = cam.mode === 'cine' ? scene.peak : null;
  let fx = cam.mode === 'cine' ? (cam.pos[0] * 0.3 + look.x * 0.7) : camPos[0] - Math.sin(cam.yaw) * 70;
  let fz = cam.mode === 'cine' ? (cam.pos[2] * 0.3 + look.z * 0.7) : camPos[2] - Math.cos(cam.yaw) * 70;
  fx = Math.max(-230, Math.min(230, fx));
  fz = Math.max(-230, Math.min(230, fz));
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

  computeShadow(cam.pos);
  const occMain = occEnabled && !location.search.includes('nocull');
  if (occMain) updateHorizon(cam.pos);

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
    }
    const planes = cullPlanes || frustumPlanes(vp);
    const mainView = !shadowPass && !reflPass;
    const gCounts = [[], [], []], gOffsets = [[], [], []], gDist = [[], [], []];
    for (const ch of scene.terrain.chunks) {
      if (!location.search.includes('nocull') && !sphereVisible(planes, ch.center, ch.radius)) continue;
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

  const drawPropBuckets = (vp, eye, shadowPass, reflPass, maxDist, cullPlanes) => {
    const planes = cullPlanes || frustumPlanes(vp);
    const pxPerUnit = h / (2 * tanHalf);
    if (shadowPass) {
      gl.useProgram(progDepthProps.p);
      gl.uniformMatrix4fv(progDepthProps.u.uLightVP, false, vp);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, foliageTex[0]);
      gl.uniform1i(progDepthProps.u.uFoliage0, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, foliageTex[1]);
      gl.uniform1i(progDepthProps.u.uFoliage1, 1);
    } else {
      gl.useProgram(progProps.p);
      setAtmosphereUniforms(progProps.u);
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
    }
    for (const k of scene.props) {
      let hc = 0, lc = 0;
      const hi = k.high.tmp, lo = k.low ? k.low.tmp : null;
      const inst = k.inst;
      for (let i = 0; i < k.n; i++) {
        const o = i * 7;
        const x = inst[o], y = inst[o + 1], z = inst[o + 2], sc = inst[o + 3];
        const cy = y + 5 * sc, r = 9.5 * sc;
        let vis = true;
        for (let p = 0; p < 6; p++) {
          const pl = planes[p];
          if (pl[0] * x + pl[1] * cy + pl[2] * z + pl[3] < -r) { vis = false; break; }
        }
        if (!vis) continue;
        const d = Math.hypot(x - eye[0], z - eye[2]);
        if (maxDist > 0 && d > maxDist) continue;
        // Sub-pixel props: if the instance's screen footprint is under ~0.35 px in every pass, skip it.
        const dCam = Math.hypot(x - cam.pos[0], z - cam.pos[2]);
        if (dCam > 1 && (r * pxPerUnit) / dCam < 0.35) continue;
        // Horizon occlusion: trees/rocks hidden behind nearer ridges cost no vertex or fragment work.
        if (!shadowPass && !reflPass && occMain && occludedProp(x, y + 10.5 * sc, z, r, eye)) { statCulled++; continue; }
        if (lo && d > 240) { lo.set(inst.subarray(o, o + 7), lc * 7); lc++; }
        else { hi.set(inst.subarray(o, o + 7), hc * 7); hc++; }
      }
      if (hc > 0) {
        gl.bindVertexArray(k.high.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, k.high.buf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, hi, 0, hc * 7);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, k.high.verts, hc);
        statDraws++;
        if (!shadowPass) statTris += (k.high.verts / 3) * hc;
      }
      if (lc > 0) {
        gl.bindVertexArray(k.low.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, k.low.buf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, lo, 0, lc * 7);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, k.low.verts, lc);
        statDraws++;
        if (!shadowPass) statTris += (k.low.verts / 3) * lc;
      }
    }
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
    drawPropBuckets(shadowVP, shadowFocus, true, false, 170);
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
  if (showWater && !location.search.includes('noreflect')) drawReflection();

  // ---- 2. Scene pass --------------------------------------------------------------------
  gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.sceneFBO);
  gl.viewport(0, 0, w, h);
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const mainPlanes = frustumPlanes(viewProj);
  drawSky(fwd, right, up, aspect, cam.pos);
  drawTerrain(viewProj, cam.pos, false, false, mainPlanes);
  drawPropBuckets(viewProj, cam.pos, false, false, 0, mainPlanes);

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

  // Near-field grass field: wind-blown blades wrapped around the camera (skipped when far above ground).
  if (!location.search.includes('nograss') && (cam.pos[1] - terrainAt(cam.pos[0], cam.pos[2])) < 14 && (cam.pitch - cam.fov * 0.5) < 0.12) {
    gl.useProgram(progGrass.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, heightTex);
    gl.uniform1i(progGrass.u.uHeightTex, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, shadowTex);
    gl.uniform1i(progGrass.u.uShadow, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, cloudTex);
    gl.uniform1i(progGrass.u.uCloudTex, 2);
    gl.uniformMatrix4fv(progGrass.u.uViewProj, false, viewProj);
    gl.uniformMatrix4fv(progGrass.u.uLightVP, false, shadowVP);
    gl.uniform3fv(progGrass.u.uCamPos, cam.pos);
    gl.uniform1f(progGrass.u.uSize, size);
    gl.uniform1f(progGrass.u.uWaterLevel, info[1]);
    gl.uniform1f(progGrass.u.uSnowLine, info[2]);
    gl.uniform3fv(progGrass.u.uGrassCol, info.slice(13, 16));
    gl.uniform3fv(progGrass.u.uSunDir, sunDir);
    gl.uniform3fv(progGrass.u.uSunColor, sunColor);
    gl.uniform3fv(progGrass.u.uSkyAmb, skyAmb);
    gl.uniform3fv(progGrass.u.uGroundAmb, groundAmb);
    gl.uniform3fv(progGrass.u.uHorizon, horizon);
    gl.uniform3fv(progGrass.u.uZenith, zenith);
    gl.uniform1f(progGrass.u.uClouds, info[12]);
    gl.uniform1f(progGrass.u.uFogDensity, info[10]);
    gl.uniform1f(progGrass.u.uFogHeight, info[11]);
    gl.uniform1f(progGrass.u.uTime, time / 1000);
    gl.bindVertexArray(grassVAO);
    gl.drawElementsInstanced(gl.TRIANGLES, grassCount, gl.UNSIGNED_SHORT, 0, 140 * 140);
  }

  // Water (transparent pass last)
  if (showWater) {
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.useProgram(progWater.p);
    setAtmosphereUniforms(progWater.u);
    gl.uniformMatrix4fv(progWater.u.uViewProj, false, viewProj);
    gl.uniformMatrix4fv(progWater.u.uReflVP, false, reflVP);
    gl.uniform1f(progWater.u.uSize, size);
    gl.uniform1f(progWater.u.uWaterLevel, info[1]);
    gl.uniform1f(progWater.u.uFogDensity, info[10]);
    gl.uniform1f(progWater.u.uFogHeight, info[11]);
    gl.uniform3fv(progWater.u.uWaterCol, info.slice(25, 28));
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

  // ---- 2.5 SSAO pass + bilateral-ish blur at half res --------------------------------
  gl.disable(gl.DEPTH_TEST);
  gl.bindVertexArray(emptyVAO);
  if (!location.search.includes('noao')) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.aoAFBO);
    gl.viewport(0, 0, renderTargets.hw, renderTargets.hh);
    gl.useProgram(progAO.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneDepth);
    gl.uniform1i(progAO.u.uDepth, 0);
    gl.uniformMatrix4fv(progAO.u.uInvViewProj, false, M4.invert(viewProj));
    gl.uniformMatrix4fv(progAO.u.uViewProj, false, viewProj);
    gl.uniform3fv(progAO.u.uCamPos, cam.pos);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const blurAO = (src, fbo, dx, dy) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, renderTargets.hw, renderTargets.hh);
      gl.useProgram(progBlur.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src);
      gl.uniform1i(progBlur.u.uTex, 0);
      gl.uniform2f(progBlur.u.uDir, dx / renderTargets.hw, dy / renderTargets.hh);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    blurAO(renderTargets.aoA, renderTargets.aoBFBO, 1.4, 0);
    blurAO(renderTargets.aoB, renderTargets.aoAFBO, 0, 1.4);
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
  blurPass(renderTargets.bloomA, renderTargets.blur2AFBO, renderTargets.qw, renderTargets.qh, 1.6, 0);
  blurPass(renderTargets.bloom2A, renderTargets.blur2BFBO, renderTargets.qw, renderTargets.qh, 0, 1.6);
  blurPass(renderTargets.bloom2B, renderTargets.blur2AFBO, renderTargets.qw, renderTargets.qh, 2.4, 0);
  blurPass(renderTargets.bloom2A, renderTargets.blur2BFBO, renderTargets.qw, renderTargets.qh, 0, 2.4);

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
  if (cam.mode === 'cine') {
    dofFocus = Math.hypot(target[0] - cam.pos[0], target[1] - cam.pos[1], target[2] - cam.pos[2]);
    dofAperture = 0.22; dofMaxBlur = 5.0;
  } else if (cam.mode === 'walk') {
    dofFocus = 7.0; dofAperture = 0.26; dofMaxBlur = 3.5;
  } else {
    dofFocus = 22.0; dofAperture = 0.30; dofMaxBlur = 4.0;
  }
  gl.uniform1f(progComposite.u.uFocus, dofFocus);
  gl.uniform1f(progComposite.u.uAperture, dofAperture);
  gl.uniform1f(progComposite.u.uMaxBlur, dofMaxBlur);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneColor);
  gl.uniform1i(progComposite.u.uScene, 0);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, renderTargets.bloomA);
  gl.uniform1i(progComposite.u.uBloomA, 1);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, renderTargets.bloom2B);
  gl.uniform1i(progComposite.u.uBloomB, 2);
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneDepth);
  gl.uniform1i(progComposite.u.uDepth, 3);
  gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, renderTargets.aoA);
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
  if (gpuQuery) { gl.endQuery(timerExt.TIME_ELAPSED_EXT); gpuPending = gpuQuery; gpuQuery = null; }
}

// ---------------------------------------------------------------------------------------------
// World rebuild + HUD
// ---------------------------------------------------------------------------------------------
function rebuildScene(preset, seed) {
  world = generateWorld(preset, seed);
  updateAtmosphere();
  let peakH = -1e9, peakX = 0, peakZ = 0;
  for (let gx = 0; gx < GRID; gx++) for (let gz = 0; gz < GRID; gz++) {
    const h = world.heights[gx * GRID + gz];
    if (h > peakH) { peakH = h; peakX = (gx / (GRID - 1) - 0.5) * world.info[0]; peakZ = (gz / (GRID - 1) - 0.5) * world.info[0]; }
  }
  scene = {
    peak: { x: peakX, z: peakZ, h: peakH },
    terrain: buildTerrain(world.heights),
    water: buildWater(world.info[0]),
    props: buildInstanceVAOs(world.instances, world.count),
  };
  shadowCached = false;
  if (!heightTex) heightTex = texture2D(GRID, GRID, gl.R32F, gl.RED, gl.FLOAT, gl.NEAREST);
  gl.bindTexture(gl.TEXTURE_2D, heightTex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, GRID, GRID, 0, gl.RED, gl.FLOAT, world.heights);
  // Start above the terrain at the scenic centre.
  cineT = 0;
  cam.mode = 'cine';
  cam.pos = [0, groundAt(0, 0) + 24, 120];
  // Reset lighting to the preset's own time of day.
  const baseElev = world.info[4];
  sunTime = 7.2;
  wasm.vespera_boids_init(BigInt(preset), BigInt(seed), boidsPtr, BOIDS_N * 8, BigInt(BOIDS_N));
  document.getElementById('worldName').textContent = PRESET_NAMES[preset] || 'REALM';
  document.getElementById('time').value = String(sunTime);
  window.VESPERA = {
    cam, get world() { return world; },
    heightAt: terrainAt,
    setTime: (h) => { sunTime = h; updateAtmosphere(); },
    occlusion: (on) => { occEnabled = !!on; },
    freeze: (on) => { freezeAnim = !!on; freezeAnimSet = false; },
    stats: () => ({ culled: lastCulled, tris: lastTris, draws: lastDraws }),
  };
}

const DEFAULT_SEEDS = [42, 3, 1, 1337];
function setAniso(tex) {
  const ext = gl.getExtension('EXT_texture_filter_anisotropic');
  if (!ext) return;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
}

let seed = DEFAULT_SEEDS[0];
let preset = 0;
let resScale = 1.0;
let lastResChange = 0;
const forceFullRes = location.search.includes('res=1');

function wireHud() {
  const presetsEl = document.getElementById('presets');
  PRESET_NAMES.forEach((name, i) => {
    const b = document.createElement('button');
    b.textContent = name.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
    b.dataset.preset = String(i);
    if (i === preset) b.classList.add('on');
    b.addEventListener('click', () => {
      preset = i;
      seed = DEFAULT_SEEDS[i];
      [...presetsEl.children].forEach((c) => c.classList.toggle('on', Number(c.dataset.preset) === i));
      rebuildScene(preset, seed);
    });
    presetsEl.appendChild(b);
  });
  const modesEl = document.getElementById('modes');
  const setMode = (m) => {
    cam.mode = m;
    [...modesEl.children].forEach((c) => c.classList.toggle('on', c.dataset.mode === m));
    if (m === 'walk') {
      const x = 0, z = 0;
      const st = f32view(playerPtr, 8);
      const gy = groundAt(x, z);
      st.set([x, gy, z, 0, 1, 0, 0, 0]);
      playerPrev = [x, gy, z]; playerCur = [x, gy, z];
      cam.pos = [x, gy + 1.7, z];
      cam.pitch = -0.05;
    } else if (m === 'fly') {
      cam.pos[1] = Math.max(cam.pos[1], groundAt(cam.pos[0], cam.pos[2]) + 12);
    }
    document.getElementById('hint').textContent = m === 'cine' ? 'Cinematic camera · switch to Walk or Fly to explore' : 'Click to capture mouse · WASD move · Shift sprint · Space jump/up · Esc release';
  };
  [...modesEl.children].forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  document.getElementById('time').addEventListener('input', (e) => { sunTime = Number(e.target.value); updateAtmosphere(); });
  document.getElementById('reseed').addEventListener('click', () => { seed = (seed * 1664525 + 1013904223) >>> 0; rebuildScene(preset, seed); });
}

function applyViewportSize(cw, ch, rw, rh) {
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  ensureTargets(rw, rh);
}
let pendingSize = null, resizeTimer = 0;
function resize(immediate = false) {
  // Canvas backing store changes only with the window; adaptive quality scales the internal
  // render targets and the final FXAA pass upscales them. No compositor resize flashes.
  const base = Math.min(window.devicePixelRatio || 1, 1.75);
  const cw = Math.max(320, Math.floor(window.innerWidth * base));
  const ch = Math.max(200, Math.floor(window.innerHeight * base));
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
      const b = Math.min(window.devicePixelRatio || 1, 1.75);
      const nw = Math.max(320, Math.floor(window.innerWidth * b));
      const nh = Math.max(200, Math.floor(window.innerHeight * b));
      applyViewportSize(nw, nh, Math.max(240, Math.floor(nw * resScale)), Math.max(160, Math.floor(nh * resScale)));
    }, 90);
  }
}
window.addEventListener('resize', () => resize());

let last = performance.now(), fpsAcc = 0, fpsN = 0, fps = 0;
let simMs = 0;
const SIM_DT = 1 / 60;
let simAcc = 0;
let playerPrev = [0, 0, 0], playerCur = [0, 0, 0];
function now_s() { return performance.now() / 1000; }
// Fixed 60 Hz Blood runtime tick (deterministic across 60/120 Hz displays).
function stepSim(fixedDt) {
  const t0 = performance.now();
  const timeS = now_s();
  wasm.vespera_wind(BigInt(preset), BigInt(seed), timeS, windOutPtr, 8);
  const wind = f32view(windOutPtr, 2);
  wasm.vespera_boids_step(BigInt(preset), BigInt(seed), boidsPtr, BOIDS_N * 8, BigInt(BOIDS_N), fixedDt, timeS, wind[0], wind[1]);
  if (cam.mode === 'walk') {
    playerPrev = playerCur.slice();
    const inp = f32view(inputPtr, 8);
    inp[0] = (keys.KeyW ? 1 : 0) - (keys.KeyS ? 1 : 0);
    inp[1] = (keys.KeyD ? 1 : 0) - (keys.KeyA ? 1 : 0);
    inp[2] = keys.Space ? 1 : 0;
    inp[3] = (keys.ShiftLeft || keys.ShiftRight) ? 1 : 0;
    inp[4] = cam.yaw;
    inp[5] = fixedDt;
    wasm.vespera_player_step(BigInt(preset), BigInt(seed), playerPtr, 8, inputPtr, 8);
    const st = f32view(playerPtr, 8);
    playerCur = [st[0], st[1], st[2]];
  }
  simMs = performance.now() - t0;
}
function frame(now) {
  if (contextLost) { requestAnimationFrame(frame); return; }
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  resize();
  if (freezeAnim) {
    if (!freezeAnimSet) { frozenTime = now; freezeAnimSet = true; }
  } else {
    freezeAnimSet = false;
    simAcc += dt;
    let steps = 0;
    while (simAcc >= SIM_DT && steps < 4) { stepSim(SIM_DT); simAcc -= SIM_DT; steps++; }
    if (simAcc > SIM_DT * 4) simAcc = 0;
    updateCamera(dt);
  }
  if (timerExt && gpuPending && gl.getQueryParameter(gpuPending, gl.QUERY_RESULT_AVAILABLE)) {
    if (!gl.getParameter(timerExt.GPU_DISJOINT_EXT)) gpuMs = gl.getQueryParameter(gpuPending, gl.QUERY_RESULT) / 1e6;
    gl.deleteQuery(gpuPending); gpuPending = null;
  }
  render(freezeAnim ? frozenTime : now);
  lastDraws = statDraws; lastTris = statTris; lastCulled = statCulled;
  fpsAcc += dt; fpsN++;
  if (fpsAcc > 0.5) {
    fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0;
    // Adaptive resolution: protect 60 fps, scale up toward 120 fps when frames are cheap.
    const prev = resScale;
    const nowMs = performance.now();
    if (!forceFullRes && nowMs - lastResChange > 1500) {
      if (fps < 50 && resScale > 0.75) resScale = Math.max(0.75, Math.round((resScale - 0.08) * 20) / 20);
      else if (fps > 68 && resScale < 1) resScale = Math.min(1, Math.round((resScale + 0.05) * 20) / 20);
      if (Math.abs(resScale - prev) > 0.005) { lastResChange = nowMs; resize(); }
    }
    const gpuTxt = timerExt ? ` · gpu ${gpuMs.toFixed(1)} ms` : '';
    document.getElementById('stats').textContent =
      `${Math.round(fps)} fps${gpuTxt} · ${Math.round(resScale * 100)}% res · ${(lastTris / 1000).toFixed(0)}k tris · ${lastDraws} draws · ${lastCulled} culled\n` +
      `Blood tick ${simMs.toFixed(2)} ms · ${BOIDS_N} boids · ${world.count} props · ${GRID}² heightfield`;
  }
  requestAnimationFrame(frame);
}

async function start() {
  gl.getExtension('EXT_color_buffer_float');
  gl.getExtension('OES_texture_float_linear');
  await initWasm();
  propGeos = buildPropGeos();
  detailTex = makeDetailTexture();
  patternTex[0] = makePatternTexture(0);
  patternTex[1] = makePatternTexture(1);
  cloudTex = makeCloudTexture();
  foliageTex[0] = makeFoliageTexture(0);
  foliageTex[1] = makeFoliageTexture(1);
  for (const t of [detailTex, patternTex[0], patternTex[1], foliageTex[0], foliageTex[1]]) setAniso(t);
  buildGrassBlade();
  buildBirdMesh();
  resize();
  rebuildScene(0, seed);
  wireHud();
  document.getElementById('loading').classList.add('hide');
  requestAnimationFrame(frame);
}
start().catch((e) => {
  console.error(e);
  document.getElementById('loadingText').textContent = 'Failed to start: ' + e.message;
});
