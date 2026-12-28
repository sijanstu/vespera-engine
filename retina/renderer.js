// VESPERA // DUALITY — GPU retina.
// The Blood WASM brain generates terrain heights, scatter instances and environment
// parameters; this file only turns those buffers into light.

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
if (!gl) { document.getElementById('loadingText').textContent = 'WebGL2 is not available in this browser.'; throw new Error('no webgl2'); }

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
      vec2 warp = vec2(fbm(uv * 0.6 + 1.7), fbm(uv * 0.6 + 9.2)) - 0.5;
      float n = fbm(uv + warp * 0.9);
      float m = fbm(uv * 3.1 + warp * 0.5 + 7.3);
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
  float n = fbm(uv + 3.7);
  return 1.0 - smoothstep(0.42, 0.66, n) * 0.55 * smoothstep(0.05, 0.3, uClouds);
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
  return direct + amb;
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
uniform mat4 uViewProj, uLightVP;
out vec3 vPos, vNormal;
out vec4 vShadow;
void main(){
  vPos = aPos; vNormal = aNormal;
  vShadow = uLightVP * vec4(aPos + aNormal * 0.35, 1.0);
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const FS_TERRAIN = `#version 300 es
precision highp float;
in vec3 vPos, vNormal;
in vec4 vShadow;
out vec4 o;
uniform sampler2D uShadow, uHeightTex, uDetail;
uniform vec3 uSkyAmb, uGroundAmb;
uniform vec3 uGrass, uRock, uSand, uSnow, uWaterCol;
uniform float uWaterLevel, uSnowLine, uRockSlope, uSize;
uniform float uFogDensity, uFogHeight;
${GLSL_NOISE}
${GLSL_SKY}
${GLSL_CLOUD_SHADOW}
${GLSL_PBR}
float shadowFactor(vec4 sp, vec3 N, vec3 L){
  vec3 proj = sp.xyz / sp.w * 0.5 + 0.5;
  if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) return 1.0;
  float bias = max(0.0009 * (1.0 - dot(N, L)), 0.00035);
  float s = 0.0;
  vec2 texel = 1.0 / vec2(textureSize(uShadow, 0));
  for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) {
    float d = texture(uShadow, proj.xy + vec2(x, y) * texel * 1.35).r;
    s += proj.z - bias <= d ? 1.0 : 0.0;
  }
  return s / 9.0;
}
void main(){
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vPos);
  float h = vPos.y;
  // Fine procedural detail normals: strata on rock, ripples on sand.
  float n1 = fbm(vPos.xz * 0.045);
  float n2 = fbm(vPos.xz * 0.22 + 3.7);
  float slope = 1.0 - N.y;
  vec3 bx = dFdx(vPos), by = dFdy(vPos);
  float grain = (vnoise(vPos.xz * 1.7) - 0.5) * 2.0;

  float wSand = 1.0 - smoothstep(uWaterLevel + 0.15, uWaterLevel + 1.05, h + (n2 - 0.5) * 0.5);
  float wRock = smoothstep(uRockSlope - 0.10, uRockSlope + 0.10, slope + (n1 - 0.5) * 0.12);
  float wSnow = smoothstep(uSnowLine - 9.0 + (n1 - 0.5) * 12.0, uSnowLine + 4.0, h) * (1.0 - smoothstep(0.40, 0.78, slope) * 0.92);
  // High peaks turn to bare rock before snow.
  wRock = max(wRock, smoothstep(uSnowLine - 22.0, uSnowLine - 4.0, h) * 0.55);
  float wGrass = clamp(1.0 - wSand - wRock - wSnow, 0.0, 1.0);
  float sum = wSand + wRock + wSnow + wGrass + 1e-5;
  wSand /= sum; wRock /= sum; wSnow /= sum; wGrass /= sum;

  // Per-material albedo with natural detail variation.
  float patchN = vnoise(vPos.xz * 0.045 + 11.0);
  vec3 grass = uGrass * (0.58 + 0.5 * n2 + 0.22 * grain + 0.18 * vnoise(vPos.xz * 0.9));
  grass = mix(grass, grass * vec3(1.35, 1.18, 0.62), smoothstep(0.45, 0.8, patchN));
  float rn = fbm(vPos.xz * 0.22 + vPos.y * 0.13);
  float strata = 0.5 + 0.5 * sin(vPos.y * 0.42 + rn * 5.0 + n1 * 4.0);
  vec3 rock = uRock * (0.58 + 0.46 * rn + 0.16 * strata + 0.12 * grain);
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

  // Tiled procedural detail: two scales of height/normal grain break up flat faces.
  vec4 dA = texture(uDetail, vPos.xz * 0.085);
  vec4 dB = texture(uDetail, vPos.xz * 0.37 + 0.37);
  vec2 dn = (dA.xy * 2.0 - 1.0) * 0.9 + (dB.xy * 2.0 - 1.0) * 0.55;
  float detA = mix(1.0, 0.70 + 0.60 * dA.a, 0.55) * mix(1.0, 0.76 + 0.48 * dB.a, 0.45);
  albedo *= detA;

  // Micro normal perturbation from detail map and grain.
  N = normalize(N + vec3(dn.x, 0.0, dn.y) * (0.24 + 0.16 * wRock + 0.10 * wSand) + vec3(grain, 0.0, -grain) * 0.05);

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
layout(location=3) in vec3 iPos;
layout(location=4) in vec4 iParams; // scale, rotY, kind, variation
uniform mat4 uViewProj, uLightVP;
uniform float uTime;
out vec3 vPos, vNormal;
out vec4 vShadow;
out float vMat, vVar, vLocalY;
void main(){
  float scale = iParams.x, rot = iParams.y, kind = iParams.z, variation = iParams.w;
  float c = cos(rot), s = sin(rot);
  vec3 lp = vec3(aPos.x * c - aPos.z * s, aPos.y, aPos.x * s + aPos.z * c);
  vec3 ln = vec3(aNormal.x * c - aNormal.z * s, aNormal.y, aNormal.x * s + aNormal.z * c);
  // Wind sway on foliage and grass: taller parts move more.
  float foliage = (kind < 1.5 || kind > 3.5) ? 1.0 : 0.0;
  float hLocal = max(aPos.y, 0.0);
  float wave = sin(uTime * 1.7 + iPos.x * 0.35 + iPos.z * 0.27) * 0.06 + sin(uTime * 3.1 + iPos.z * 0.7) * 0.02;
  lp.x += wave * foliage * hLocal * hLocal;
  lp.z += wave * 0.6 * foliage * hLocal * hLocal;
  vec3 world = iPos + lp * scale;
  vPos = world; vNormal = normalize(ln); vMat = aMat; vVar = variation; vLocalY = aPos.y;
  vShadow = uLightVP * vec4(world + normalize(ln) * 0.12, 1.0);
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const VS_PROPS_DEPTH = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=3) in vec3 iPos;
layout(location=4) in vec4 iParams;
uniform mat4 uLightVP;
void main(){
  float c = cos(iParams.y), s = sin(iParams.y);
  vec3 lp = vec3(aPos.x * c - aPos.z * s, aPos.y, aPos.x * s + aPos.z * c);
  gl_Position = uLightVP * vec4(iPos + lp * iParams.x, 1.0);
}`;

const FS_PROPS = `#version 300 es
precision highp float;
vec3 growGrass(vec3 c, float v, float h) { vec3 tip = mix(c, c * vec3(1.6, 1.45, 0.85), 0.55); return mix(c * 0.55, tip, clamp(h, 0.0, 1.0)) * (0.75 + 0.5 * v); }
in vec3 vPos, vNormal;
in vec4 vShadow;
in float vMat, vVar, vLocalY;
out vec4 o;
uniform sampler2D uShadow, uDetail;
uniform vec3 uSkyAmb, uGroundAmb, uTreeCol, uRockCol, uGrassCol, uSnowCol;
uniform float uSnowLine, uFogDensity, uFogHeight, uWaterLevel;
${GLSL_NOISE}
${GLSL_SKY}
${GLSL_CLOUD_SHADOW}
${GLSL_PBR}
float shadowFactor(vec4 sp, vec3 N, vec3 L){
  vec3 proj = sp.xyz / sp.w * 0.5 + 0.5;
  if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) return 1.0;
  float bias = max(0.0011 * (1.0 - dot(N, L)), 0.0004);
  float s = 0.0;
  vec2 texel = 1.0 / vec2(textureSize(uShadow, 0));
  for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) {
    float d = texture(uShadow, proj.xy + vec2(x, y) * texel * 1.4).r;
    s += proj.z - bias <= d ? 1.0 : 0.0;
  }
  return s / 9.0;
}
void main(){
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vPos);
  if (!gl_FrontFacing) N = -N;
  vec3 albedo; float rough;
  if (vMat < 0.5) { // bark
    albedo = vec3(0.15, 0.10, 0.065) * (0.75 + 0.5 * vVar); rough = 0.95;
  } else if (vMat < 1.5) { // foliage
    vec3 c = uTreeCol * (0.72 + 0.55 * vVar);
    float needle = vnoise(vPos.xz * 2.4 + vPos.y * 1.7);
    albedo = c * (0.75 + 0.5 * needle); rough = 0.86;
  } else if (vMat < 3.5) { // rock
    float strata = 0.72 + 0.5 * vnoise(vPos.xz * 0.9 + vPos.y * 0.4) + 0.15 * sin(vPos.y * 1.6 + vVar * 9.0);
    albedo = mix(uRockCol, uRockCol * vec3(1.15, 1.08, 0.98), vVar) * strata; rough = 0.82;
  } else { // grass tuft
    albedo = growGrass(uGrassCol, vVar, vLocalY);
    rough = 0.95;
  }
  // Procedural detail texture adds surface grain to rocks and foliage.
  vec3 dTex = texture(uDetail, vPos.xz * 0.30 + vPos.y * 0.17).xyz * 2.0 - 1.0;
  float dGrain = texture(uDetail, vPos.xz * 0.9 + vPos.y * 0.4).a;
  if (vMat > 1.5 && vMat < 3.5) {
    albedo *= 0.76 + 0.48 * dGrain;
    N = normalize(N + dTex * 0.55);
  } else if (vMat > 0.5 && vMat < 1.5) {
    albedo *= 0.80 + 0.40 * dGrain;
  }
  // Snow settles on upward faces above the snow line.
  float snowW = smoothstep(uSnowLine - 6.0, uSnowLine + 2.0, vPos.y) * smoothstep(0.15, 0.55, N.y);
  if (vMat < 0.5) snowW = 0.0;
  albedo = mix(albedo, uSnowCol * 0.95, snowW * 0.85);
  rough = mix(rough, 0.5, snowW * 0.8);

  float sh = shadowFactor(vShadow, N, uSunDir) * cloudShadow(vPos);
  vec3 col = pbrLight(albedo, rough, N, V, uSunDir, uSunColor, sh, uSkyAmb, uGroundAmb);
  float dist = length(vPos - uCamPos);
  float hf = exp(-max(vPos.y - uWaterLevel, 0.0) / uFogHeight);
  float fog = 1.0 - exp(-dist * uFogDensity * (0.45 + 0.85 * hf));
  vec3 vdir = normalize(vPos - uCamPos);
  vec3 fogCol = skyColor(vdir);
  col = mix(col, fogCol, clamp(fog, 0.0, 0.92));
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

  vec3 shallow = uWaterCol * 1.35 + vec3(0.02, 0.075, 0.07);
  vec3 deep = uWaterCol * 0.35 + vec3(0.008, 0.028, 0.038);
  vec3 body = mix(shallow, deep, smoothstep(0.0, 4.0, depth));
  body *= mix(0.5, 1.0, max(uSunDir.y, 0.0)) * (uSunColor * 0.42 + uSkyAmb * 0.55);

  vec3 col = mix(body, refl, fres) + uSunColor * spec * smoothstep(0.0, 0.15, uSunDir.y) * clamp(0.25 + 2.2 * fres, 0.25, 1.0);
  // Shore foam.
  float foamLine = 1.0 - smoothstep(0.0, 0.16, depth);
  float foam = foamLine * smoothstep(0.62, 0.95, vnoise(vPos.xz * 1.6 + uTime * 0.4)) * 0.28;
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
uniform sampler2D uScene, uBloomA, uBloomB;
uniform float uExposure, uTime, uSunVis;
uniform vec2 uSunPos;
vec3 aces(vec3 x){
  const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
float hash12(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
void main(){
  vec3 col = texture(uScene, vUv).rgb;
  col += texture(uBloomA, vUv).rgb * 0.28 + texture(uBloomB, vUv).rgb * 0.22;
  // Screen-space sun shafts: radial march of the bright pass toward the sun.
  if (uSunVis > 0.001) {
    vec2 stepDir = (uSunPos - vUv) / 10.0;
    vec2 uv = vUv;
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    for (int i = 0; i < 10; i++) {
      uv += stepDir;
      float wgt = 1.0 - float(i) / 10.0;
      acc += texture(uBloomA, clamp(uv, 0.002, 0.998)).rgb * wgt;
      wsum += wgt;
    }
    col += (acc / wsum) * uSunVis * 0.32;
  }
  col = aces(col * uExposure);
  // Gentle filmic grade: cool shadows, warm highlights.
  float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
  col = mix(col, col * vec3(0.94, 0.98, 1.06), (1.0 - l) * 0.20);
  col = mix(col, col * vec3(1.04, 1.00, 0.95), l * 0.16);
  col = pow(col, vec3(1.0 / 2.2));
  // Vignette + subtle grain.
  vec2 q = vUv - 0.5;
  col *= 1.0 - dot(q, q) * 0.55;
  col += (hash12(vUv * vec2(1920.0, 1080.0) + fract(uTime)) - 0.5) * 0.018;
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
const progDepthProps = program(VS_PROPS_DEPTH, FS_DEPTH);
const progWater = program(VS_WATER, FS_WATER);
const progBright = program(VS_FULL, FS_BRIGHT);
const progBlur = program(VS_FULL, FS_BLUR);
const progComposite = program(VS_FULL, FS_COMPOSITE);
const progFxaa = program(VS_FULL, FS_FXAA);

const emptyVAO = gl.createVertexArray();

// ---------------------------------------------------------------------------------------------
// World loading (Blood WASM brain)
// ---------------------------------------------------------------------------------------------
const PRESET_NAMES = ['ALPINE DAWN', 'DUNE SEA', 'COASTAL ISLES', 'SNOW BASIN'];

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
const GRID = 257;
let wasm = null;
let world = null; // { heights, store, info, instances }

async function initWasm() {
  const bytes = await (await fetch('./world.wasm')).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes);
  wasm = instance.exports;
  wasm.__wasm_call_ctors();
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
  const verts = new Float32Array(GRID * GRID * 6);
  const size = world.info[0];
  const cell = size / (GRID - 1);
  // The grid in Blood is indexed [gx * GRID + gz] with x = (gx/(N-1)-0.5)*size, z likewise.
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
      verts.set([x, h, z, nx / nl, ny / nl, nz / nl], i * 6);
    }
  }
  const idx = new Uint32Array((GRID - 1) * (GRID - 1) * 6);
  let k = 0;
  for (let gx = 0; gx < GRID - 1; gx++) for (let gz = 0; gz < GRID - 1; gz++) {
    const a = gx * GRID + gz, b = (gx + 1) * GRID + gz, c = gx * GRID + gz + 1, d = (gx + 1) * GRID + gz + 1;
    idx[k++] = a; idx[k++] = c; idx[k++] = b;
    idx[k++] = b; idx[k++] = c; idx[k++] = d;
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  buffer(verts); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
  buffer(idx, gl.ELEMENT_ARRAY_BUFFER);
  gl.bindVertexArray(null);
  return { vao, count: idx.length, size };
}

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

// Geometry format: interleaved pos(3), normal(3), mat(1) -> 7 floats per vertex.
function makeGeo(tris) {
  return new Float32Array(tris.flat());
}
function pushTri(out, a, b, c, mat) {
  const n = V3.norm(V3.cross(V3.sub(b, a), V3.sub(c, a)));
  for (const p of [a, b, c]) out.push(p[0], p[1], p[2], n[0], n[1], n[2], mat);
}
function pushQuad(out, a, b, c, d, mat) { pushTri(out, a, b, c, mat); pushTri(out, a, c, d, mat); }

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
  // Conifer: trunk + three stacked cones (mat 0 bark, 1 foliage)
  let g = [];
  cylinderGeo(g, 0, 2.4, 0.24, 0.14, 7, 0);
  coneGeo(g, 1.6, 2.15, 3.4, 9, 1);
  coneGeo(g, 3.7, 1.7, 3.2, 9, 1);
  coneGeo(g, 5.5, 1.15, 3.0, 9, 1);
  geos[0] = makeGeo(g);

  // Broadleaf bush: short trunk + clustered blobs
  g = [];
  cylinderGeo(g, 0, 1.3, 0.2, 0.14, 7, 0);
  const blob = (cx, cy, cz, r) => {
    const tmp = []; icosphereGeo(tmp, r, 1, 1);
    for (let i = 0; i < tmp.length; i += 7) { tmp[i] += cx; tmp[i + 1] += cy; tmp[i + 2] += cz; }
    g.push(...tmp);
  };
  blob(0, 2.4, 0, 1.5); blob(1.1, 2.1, 0.4, 1.1); blob(-0.9, 2.2, -0.5, 1.15); blob(0.1, 3.3, -0.2, 1.05);
  geos[1] = makeGeo(g);

  // Rocks: faceted icosahedra (flat face normals give crisp mineral planes)
  g = []; icosphereGeo(g, 1.0, 2, 1, 0.28);
  geos[2] = makeGeo(g);
  g = []; icosphereGeo(g, 1.0, 2, 2, 0.34);
  geos[3] = makeGeo(g);

  // Grass tuft: three crossed tapered blades, local y in 0..1
  g = [];
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI;
    const dx = Math.cos(a), dz = Math.sin(a);
    const w = 0.26;
    const p0 = [-dx * w, 0, -dz * w], p1 = [dx * w, 0, dz * w], p2 = [dx * w * 0.25, 1, dz * w * 0.25], p3 = [-dx * w * 0.25, 1, -dz * w * 0.25];
    pushQuad(g, p0, p1, p2, p3, 4);
  }
  for (let i = 0; i < g.length; i += 7) { g[i + 3] = 0; g[i + 4] = 1; g[i + 5] = 0; }
  geos[4] = makeGeo(g);
  return geos;
}

let propGeos = null;

function buildInstanceVAOs(instances, count) {
  // Bucket instances by kind, each with its own VAO + instance buffer.
  const buckets = new Map();
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    const kind = Math.round(instances[o + 5]);
    if (!buckets.has(kind)) buckets.set(kind, []);
    buckets.get(kind).push([instances[o], instances[o + 1], instances[o + 2], instances[o + 3], instances[o + 4], kind, instances[o + 6]]);
  }
  const out = [];
  for (const [kind, list] of buckets) {
    const geo = propGeos[kind] || propGeos[0];
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = buffer(geo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
    const instData = new Float32Array(list.length * 7);
    list.forEach((it, i) => instData.set([it[0], it[1], it[2], it[3], it[4], it[5], it[6]], i * 7));
    const ibo = buffer(instData);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 28, 0); gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 28, 12); gl.vertexAttribDivisor(4, 1);
    gl.bindVertexArray(null);
    out.push({ kind, vao, verts: geo.length / 7, instances: list.length });
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Render targets
// ---------------------------------------------------------------------------------------------
const SHADOW_SIZE = 4096;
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
    gl.deleteFramebuffer(renderTargets.reflFBO);
    gl.deleteFramebuffer(renderTargets.sceneFBO); gl.deleteFramebuffer(renderTargets.brightFBO);
    gl.deleteFramebuffer(renderTargets.blurAFBO); gl.deleteFramebuffer(renderTargets.blurBFBO);
    gl.deleteFramebuffer(renderTargets.blur2AFBO); gl.deleteFramebuffer(renderTargets.blur2BFBO);
  }
  const sceneColor = texture2D(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const sceneDepth = texture2D(w, h, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  const sceneFBO = framebuffer(sceneColor, sceneDepth);
  const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1);
  const reflTex = texture2D(hw, hh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const reflDepth = texture2D(hw, hh, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  const reflFBO = framebuffer(reflTex, reflDepth);
  const ldrTex = texture2D(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const ldrFBO = framebuffer(ldrTex, null);
  const qw = Math.max(1, w >> 2), qh = Math.max(1, h >> 2);
  const bloomA = texture2D(hw, hh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const bloomB = texture2D(hw, hh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const bloom2A = texture2D(qw, qh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const bloom2B = texture2D(qw, qh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const brightFBO = framebuffer(bloomA, null);
  const blurAFBO = framebuffer(bloomA, null);
  const blurBFBO = framebuffer(bloomB, null);
  const blur2AFBO = framebuffer(bloom2A, null);
  const blur2BFBO = framebuffer(bloom2B, null);
  renderTargets = { w, h, hw, hh, qw, qh, sceneColor, sceneDepth, sceneFBO, reflTex, reflDepth, reflFBO, ldrTex, ldrFBO, bloomA, bloomB, bloom2A, bloom2B, brightFBO, blurAFBO, blurBFBO, blur2AFBO, blur2BFBO };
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
  const baseElev = info[4] * Math.PI / 180;
  const azim = info[5] * Math.PI / 180;
  // Slider shifts the sun; preset elevation is the default at sunTime = 7.2.
  const shift = (sunTime - 7.2) * (Math.PI / 180) * 12.0;
  const elev = Math.max(0.03, baseElev + shift);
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
    const radius = 430 + Math.sin(t * 0.5) * 55;
    const cx = pk.x + Math.cos(t) * radius, cz = pk.z + Math.sin(t) * radius;
    const y = Math.max(terrainAt(cx, cz) + 34, world.info[1] + 26, pk.h * 0.30) + Math.sin(t * 1.1) * 5;
    cam.pos = [cx, y, cz];
    const target = [pk.x, Math.max(pk.h * 0.44, world.info[1] + 10), pk.z];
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
      const sprint = keys.ShiftLeft || keys.ShiftRight;
      const speed = sprint ? 9.5 : 5.2;
      cam.pos[0] += mx * speed * dt;
      cam.pos[2] += mz * speed * dt;
      const half = size * 0.5 - 4;
      cam.pos[0] = Math.max(-half, Math.min(half, cam.pos[0]));
      cam.pos[2] = Math.max(-half, Math.min(half, cam.pos[2]));
      const gy = groundAt(cam.pos[0], cam.pos[2]);
      const eye = world.info[1] > gy + 0.2 ? gy + 1.7 : gy + 1.7;
      if (keys.Space && cam.onGround) { cam.vy = 5.4; cam.onGround = false; }
      cam.vy -= 15 * dt;
      cam.pos[1] += cam.vy * dt;
      const floor = Math.max(terrainAt(cam.pos[0], cam.pos[2]), world.info[1] - 1.1) + 1.7;
      if (cam.pos[1] <= floor) { cam.pos[1] = floor; cam.vy = 0; cam.onGround = true; }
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
const lightRight = [1, 0, 0], lightUp = [0, 1, 0];

function computeShadow(camPos) {
  // Focus the shadow frustum ahead of the camera, snapped to texels to stop shimmer.
  const fx = cam.mode === 'cine' ? cam.pos[0] * 0.55 : camPos[0] - Math.sin(cam.yaw) * 28;
  const fz = cam.mode === 'cine' ? cam.pos[2] * 0.55 : camPos[2] - Math.cos(cam.yaw) * 28;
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
}

function setAtmosphereUniforms(u) {
  if (u.uSunDir) gl.uniform3fv(u.uSunDir, sunDir);
  if (u.uSunColor) gl.uniform3fv(u.uSunColor, sunColor);
  if (u.uZenith) gl.uniform3fv(u.uZenith, zenith);
  if (u.uHorizon) gl.uniform3fv(u.uHorizon, horizon);
  if (u.uClouds) gl.uniform1f(u.uClouds, world.info[12]);
  if (u.uTime) gl.uniform1f(u.uTime, performance.now() / 1000);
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
    gl.bindVertexArray(emptyVAO);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
  };

  const drawTerrain = (vp) => {
    gl.useProgram(progTerrain.p);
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
    gl.bindVertexArray(scene.terrain.vao);
    gl.drawElements(gl.TRIANGLES, scene.terrain.count, gl.UNSIGNED_INT, 0);
  };

  const drawProps = (vp, skipGrass) => {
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
    for (const b of scene.props) {
      if (skipGrass && b.kind === 4) continue;
      gl.bindVertexArray(b.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, b.verts, b.instances);
    }
  };

  // ---- 1. Shadow depth pass -------------------------------------------------------------
  gl.bindFramebuffer(gl.FRAMEBUFFER, shadowFBO);
  gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
  gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
  gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
  gl.colorMask(false, false, false, false);
  gl.clear(gl.DEPTH_BUFFER_BIT);
  gl.useProgram(progDepthTerrain.p);
  gl.uniformMatrix4fv(progDepthTerrain.u.uLightVP, false, shadowVP);
  gl.bindVertexArray(scene.terrain.vao);
  gl.drawElements(gl.TRIANGLES, scene.terrain.count, gl.UNSIGNED_INT, 0);
  gl.useProgram(progDepthProps.p);
  gl.uniformMatrix4fv(progDepthProps.u.uLightVP, false, shadowVP);
  for (const b of scene.props) {
    gl.bindVertexArray(b.vao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, b.verts, b.instances);
  }
  gl.colorMask(true, true, true, true);
  gl.bindVertexArray(null);

  // ---- 1.5 Planar reflection pass (mirrored across the water plane, half res) -----------
  const wl = info[1];
  const reflEye = [cam.pos[0], 2 * wl - cam.pos[1], cam.pos[2]];
  const reflTarget = [target[0], 2 * wl - target[1], target[2]];
  const reflView = M4.lookAt(reflEye, reflTarget, [0, 1, 0]);
  const reflVP = M4.mul(proj, reflView);
  const drawReflection = () => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.reflFBO);
    gl.viewport(0, 0, renderTargets.hw, renderTargets.hh);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const rf = V3.norm(V3.sub(reflTarget, reflEye));
    const rr = V3.norm(V3.cross(rf, [0, 1, 0]));
    const ru = V3.cross(rr, rf);
    drawSky(rf, rr, ru, renderTargets.hw / renderTargets.hh, reflEye);
    drawTerrain(reflVP);
    drawProps(reflVP, true);
  };

  if (!location.search.includes('noreflect')) drawReflection();

  // ---- 2. Scene pass --------------------------------------------------------------------
  gl.bindFramebuffer(gl.FRAMEBUFFER, renderTargets.sceneFBO);
  gl.viewport(0, 0, w, h);
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  drawSky(fwd, right, up, aspect, cam.pos);
  drawTerrain(viewProj);
  drawProps(viewProj, false);

  // Water (transparent pass last)
  if (!location.search.includes('nowater')) {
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
    gl.bindVertexArray(scene.water.vao);
    gl.drawElements(gl.TRIANGLES, scene.water.count, gl.UNSIGNED_INT, 0);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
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
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.sceneColor);
  gl.uniform1i(progComposite.u.uScene, 0);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, renderTargets.bloomA);
  gl.uniform1i(progComposite.u.uBloomA, 1);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, renderTargets.bloom2B);
  gl.uniform1i(progComposite.u.uBloomB, 2);
  gl.uniform1f(progComposite.u.uExposure, exposure * 0.9);
  gl.uniform1f(progComposite.u.uTime, time / 1000);
  gl.uniform1f(progComposite.u.uSunVis, sunVis);
  gl.drawArrays(gl.TRIANGLES, 0, 3);

  // ---- 5. FXAA to screen -----------------------------------------------------------------
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, w, h);
  gl.useProgram(progFxaa.p);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, renderTargets.ldrTex);
  gl.uniform1i(progFxaa.u.uTex, 0);
  gl.uniform2f(progFxaa.u.uTexel, 1 / w, 1 / h);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.enable(gl.DEPTH_TEST);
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
  document.getElementById('worldName').textContent = PRESET_NAMES[preset] || 'REALM';
  document.getElementById('time').value = String(sunTime);
  window.VESPERA = {
    cam, get world() { return world; },
    heightAt: terrainAt,
    setTime: (h) => { sunTime = h; updateAtmosphere(); },
  };
}

const DEFAULT_SEEDS = [42, 3, 1, 1337];
let seed = DEFAULT_SEEDS[0];
let preset = 0;
let resScale = 1.0;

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
      cam.pos = [x, groundAt(x, z) + 1.7, z];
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

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2) * resScale;
  const w = Math.max(320, Math.floor(window.innerWidth * dpr));
  const h = Math.max(200, Math.floor(window.innerHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  ensureTargets(w, h);
}
window.addEventListener('resize', resize);

let last = performance.now(), fpsAcc = 0, fpsN = 0, fps = 0;
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  resize();
  updateCamera(dt);
  render(now);
  fpsAcc += dt; fpsN++;
  if (fpsAcc > 0.5) {
    fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0;
    // Adaptive resolution: protect 60 fps, scale up toward 120 fps when frames are cheap.
    const prev = resScale;
    if (fps < 54) resScale = Math.max(0.5, resScale * 0.90);
    else if (fps > 75 && resScale < 1) resScale = Math.min(1, resScale * 1.06);
    else if (fps > 105 && resScale < 1) resScale = Math.min(1, resScale * 1.10);
    if (Math.abs(resScale - prev) > 0.005) resize();
    let tris = Math.round(scene.terrain.count / 3);
    for (const b of scene.props) tris += b.verts / 3 * b.instances;
    document.getElementById('stats').textContent =
      `${Math.round(fps)} fps · ${Math.round(resScale * 100)}% res · ${(tris / 1000).toFixed(0)}k tris · ${world.count} props\n` +
      `Blood world ${world.info[0].toFixed(0)}m² · WASM ${GRID}² heightfield`;
  }
  requestAnimationFrame(frame);
}

async function start() {
  gl.getExtension('EXT_color_buffer_float');
  gl.getExtension('OES_texture_float_linear');
  await initWasm();
  propGeos = buildPropGeos();
  detailTex = makeDetailTexture();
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
