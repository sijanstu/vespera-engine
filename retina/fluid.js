/* Vespera — raw WebGL2 blood-ink fluid for the landing hero.
   A compact stable-fluids solver (semi-Lagrangian advection, vorticity confinement,
   pressure projection) with a luminous crimson/ember dye pass and pointer splats.
   No libraries. Pauses offscreen, degrades to a CSS gradient if WebGL2 float FBOs fail. */
(() => {
  const canvas = document.getElementById('bloodFluid');
  const host = canvas && canvas.closest('.hero');
  if (!canvas || !host) return;
  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false, powerPreference: 'low-power' });
  if (!gl) { host.classList.add('fluid-fallback'); return; }
  gl.getExtension('EXT_color_buffer_float');
  gl.getExtension('OES_texture_float_linear');

  const VS = `#version 300 es
  layout(location=0) in vec2 aPos;
  out vec2 vUv;
  void main(){ vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;
  const HEAD = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 outColor;
  `;
  const FS_ADVECT = HEAD + `
  uniform sampler2D uVelocity, uSource;
  uniform vec2 uTexel;
  uniform float uDt, uDissipation;
  uniform float uIsDye;
  void main(){
    vec2 vel = texture(uVelocity, vUv).xy;
    vec2 coord = vUv - uDt * vel;
    vec4 src = texture(uSource, coord);
    outColor = src * uDissipation;
  }`;
  const FS_SCALE = HEAD + `
  uniform sampler2D uSource;
  uniform float uScale;
  void main(){ outColor = texture(uSource, vUv) * uScale; }`;
  const FS_SPLAT = HEAD + `
  uniform sampler2D uTarget;
  uniform vec2 uPoint, uAspect;
  uniform vec3 uColor;
  uniform float uRadius;
  void main(){
    vec2 p = vUv - uPoint;
    p.x *= uAspect.x;
    float f = exp(-dot(p, p) / max(uRadius, 1e-5));
    vec4 base = texture(uTarget, vUv);
    outColor = vec4(base.rgb + uColor * f, 1.0);
  }`;
  const FS_CURL = HEAD + `
  uniform sampler2D uVelocity;
  uniform vec2 uTexel;
  void main(){
    float L = texture(uVelocity, vUv - vec2(uTexel.x, 0.0)).y;
    float R = texture(uVelocity, vUv + vec2(uTexel.x, 0.0)).y;
    float T = texture(uVelocity, vUv + vec2(0.0, uTexel.y)).x;
    float B = texture(uVelocity, vUv - vec2(0.0, uTexel.y)).x;
    float omega = 0.5 * (R - L - T + B);
    outColor = vec4(omega, 0.0, 0.0, 1.0);
  }`;
  const FS_VORTICITY = HEAD + `
  uniform sampler2D uVelocity, uCurl;
  uniform vec2 uTexel;
  uniform float uDt, uStrength;
  void main(){
    float L = abs(texture(uCurl, vUv - vec2(uTexel.x, 0.0)).r);
    float R = abs(texture(uCurl, vUv + vec2(uTexel.x, 0.0)).r);
    float T = abs(texture(uCurl, vUv + vec2(0.0, uTexel.y)).r);
    float B = abs(texture(uCurl, vUv - vec2(0.0, uTexel.y)).r);
    float C = texture(uCurl, vUv).r;
    vec2 grad = vec2(R - L, T - B);
    vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(L) - abs(R));
    force /= length(force) + 1e-4;
    force *= uStrength * C;
    vec2 vel = texture(uVelocity, vUv).xy + force * uDt;
    vel = clamp(vel, vec2(-3.0), vec2(3.0));
    outColor = vec4(vel, 0.0, 1.0);
  }`;
  const FS_DIV = HEAD + `
  uniform sampler2D uVelocity;
  uniform vec2 uTexel;
  void main(){
    float L = texture(uVelocity, vUv - vec2(uTexel.x, 0.0)).x;
    float R = texture(uVelocity, vUv + vec2(uTexel.x, 0.0)).x;
    float T = texture(uVelocity, vUv + vec2(0.0, uTexel.y)).y;
    float B = texture(uVelocity, vUv - vec2(0.0, uTexel.y)).y;
    outColor = vec4(0.5 * (R - L + T - B), 0.0, 0.0, 1.0);
  }`;
  const FS_PRESSURE = HEAD + `
  uniform sampler2D uPressure, uDiv;
  uniform vec2 uTexel;
  void main(){
    float L = texture(uPressure, vUv - vec2(uTexel.x, 0.0)).r;
    float R = texture(uPressure, vUv + vec2(uTexel.x, 0.0)).r;
    float T = texture(uPressure, vUv + vec2(0.0, uTexel.y)).r;
    float B = texture(uPressure, vUv - vec2(0.0, uTexel.y)).r;
    float div = texture(uDiv, vUv).r;
    outColor = vec4((L + R + T + B - div) * 0.25, 0.0, 0.0, 1.0);
  }`;
  const FS_GRAD = HEAD + `
  uniform sampler2D uPressure, uVelocity;
  uniform vec2 uTexel;
  void main(){
    float L = texture(uPressure, vUv - vec2(uTexel.x, 0.0)).r;
    float R = texture(uPressure, vUv + vec2(uTexel.x, 0.0)).r;
    float T = texture(uPressure, vUv + vec2(0.0, uTexel.y)).r;
    float B = texture(uPressure, vUv - vec2(0.0, uTexel.y)).r;
    vec2 vel = texture(uVelocity, vUv).xy - 0.5 * vec2(R - L, T - B);
    outColor = vec4(vel, 0.0, 1.0);
  }`;
  const FS_DISPLAY = HEAD + `
  uniform sampler2D uDye;
  uniform vec2 uTexel;
  uniform float uTime;
  float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  void main(){
    vec3 d = texture(uDye, vUv).rgb;
    // soft bloom from a wide 8-tap ring
    vec3 b = vec3(0.0);
    b += texture(uDye, vUv + uTexel * vec2( 5.0,  0.0)).rgb;
    b += texture(uDye, vUv + uTexel * vec2(-5.0,  0.0)).rgb;
    b += texture(uDye, vUv + uTexel * vec2( 0.0,  5.0)).rgb;
    b += texture(uDye, vUv + uTexel * vec2( 0.0, -5.0)).rgb;
    b += texture(uDye, vUv + uTexel * vec2( 3.5,  3.5)).rgb;
    b += texture(uDye, vUv + uTexel * vec2(-3.5,  3.5)).rgb;
    b += texture(uDye, vUv + uTexel * vec2( 3.5, -3.5)).rgb;
    b += texture(uDye, vUv + uTexel * vec2(-3.5, -3.5)).rgb;
    b *= 0.125;
    // deep arterial body + hot rim; Reinhard-ish rolloff keeps bright splats silky
    vec3 base = vec3(0.017, 0.021, 0.032);
    vec3 col = base + d * 0.86 + b * vec3(0.72, 0.36, 0.30);
    // rich warm bloom where the dye pools
    col += pow(max(b, 0.0), vec3(1.35)) * vec3(1.5, 0.7, 0.46) * 0.72;
    col = col / (1.0 + col * 0.46);
    // vignette + grain
    vec2 q = vUv - 0.5;
    float vig = smoothstep(0.92, 0.2, length(q * vec2(1.12, 1.0)));
    col *= mix(0.58, 1.0, vig);
    col += (hash(vUv * 917.0 + fract(uTime) * 17.0) - 0.5) * 0.018;
    outColor = vec4(max(col, 0.0), 1.0);
  }`;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) || 'shader compile');
    return sh;
  }
  function program(fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, 'aPos');
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link');
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const info = gl.getActiveUniform(p, i); u[info.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, info.name); }
    return { p, u };
  }

  let progs;
  try {
    progs = {
      advect: program(FS_ADVECT), scale: program(FS_SCALE), splat: program(FS_SPLAT), curl: program(FS_CURL),
      vorticity: program(FS_VORTICITY), div: program(FS_DIV), pressure: program(FS_PRESSURE),
      grad: program(FS_GRAD), display: program(FS_DISPLAY),
    };
  } catch (err) {
    console.warn('Vespera fluid unavailable:', err && err.message);
    host.classList.add('fluid-fallback');
    return;
  }

  // fullscreen triangle
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  function makeTarget(w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return ok ? { tex, fbo, w, h } : null;
  }
  function makeDouble(w, h) {
    const a = makeTarget(w, h), b = makeTarget(w, h);
    if (!a || !b) return null;
    return { read: a, write: b, w, h };
  }
  function swap(d) { const t = d.read; d.read = d.write; d.write = t; }
  function destroy(d) {
    if (!d) return;
    for (const t of [d.read, d.write]) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); }
  }
  function bind(t) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, t ? t.fbo : null);
    gl.viewport(0, 0, t ? t.w : canvas.width, t ? t.h : canvas.height);
  }
  function tex(p, name, target, unit) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, target.tex);
    gl.uniform1i(p.u[name], unit);
  }
  function drawQuad(p) {
    gl.useProgram(p.p);
    gl.bindVertexArray(vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  let dye, vel, pressure, divergence, curl;
  let W = 0, H = 0, simW = 0, simH = 0;
  let last = 0, elapsed = 0, raf = 0, visible = true;
  const queue = [];
  let emitClock = 0, emitIndex = 0;
  let pointer = { x: 0, y: 0, px: 0, py: 0, down: false, moved: 0 };

  function init() {
    destroy(dye); destroy(vel); destroy(pressure);
    if (divergence) { gl.deleteTexture(divergence.tex); gl.deleteFramebuffer(divergence.fbo); }
    if (curl) { gl.deleteTexture(curl.tex); gl.deleteFramebuffer(curl.fbo); }
    const rect = canvas.getBoundingClientRect();
    const aspect = Math.max(0.5, rect.width / Math.max(1, rect.height));
    const dw = Math.min(720, Math.max(480, Math.round(rect.width * 0.62)));
    W = Math.max(2, dw);
    H = Math.max(2, Math.round(dw / aspect));
    simW = Math.max(24, Math.round(W / 4));
    simH = Math.max(24, Math.round(H / 4));
    canvas.width = W; canvas.height = H;
    dye = makeDouble(W, H); vel = makeDouble(simW, simH); pressure = makeDouble(simW, simH);
    divergence = makeTarget(simW, simH); curl = makeTarget(simW, simH);
    if (!dye || !vel || !pressure || !divergence || !curl) {
      host.classList.add('fluid-fallback');
      return false;
    }
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 1);
    for (const d of [dye, vel, pressure]) { bind(d.read); gl.clear(gl.COLOR_BUFFER_BIT); bind(d.write); gl.clear(gl.COLOR_BUFFER_BIT); }
    seed();
    return true;
  }

  const palette = [
    [0.62, 0.035, 0.075],  // oxblood
    [0.86, 0.075, 0.10],   // arterial crimson
    [0.55, 0.02, 0.045],   // dark venous
    [1.0, 0.32, 0.14],     // ember accent
    [0.42, 0.025, 0.08],   // mulberry
    [0.95, 0.52, 0.26],    // hot gold accent
  ];
  function hue(i, jitter = 0) {
    const c = palette[(i + (jitter * palette.length | 0)) % palette.length];
    return [c[0], c[1], c[2]];
  }
  function splat(x, y, dx, dy, c, radius) {
    queue.push({ x, y, dx, dy, c, radius: radius || 0.0016 });
  }
  function seed() {
    // Pre-fill with a few flowing ribbons so the first frame already feels alive.
    const rnd = (() => { let s = 1337; return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296; })();
    for (let i = 0; i < 11; i++) {
      const x = 0.12 + rnd() * 0.78, y = 0.18 + rnd() * 0.64;
      const a = rnd() * Math.PI * 2;
      splat(x, y, Math.cos(a) * 0.24, Math.sin(a) * 0.24, hue(i, rnd() * 0.2), 0.0012 + rnd() * 0.0018);
    }
    queue.push({ ...queue[0], x: 0.5, y: 0.5, radius: 0.005 });
  }

  function applySplat(s, isDye) {
    const p = progs.splat;
    bind(isDye ? dye.write : vel.write);
    const target = isDye ? dye.read : vel.read;
    gl.useProgram(p.p);
    tex(p, 'uTarget', target, 0);
    gl.uniform2f(p.u.uPoint, s.x, s.y);
    gl.uniform2f(p.u.uAspect, W / H, 1);
    gl.uniform1f(p.u.uRadius, s.radius * (isDye ? (W / H) : 1));
    if (isDye) gl.uniform3f(p.u.uColor, s.c[0] * 1.0, s.c[1] * 1.0, s.c[2] * 1.0);
    else gl.uniform3f(p.u.uColor, s.dx, s.dy, 0.0);
    drawQuad(p);
    if (isDye) swap(dye); else swap(vel);
  }

  function step(dt) {
    const aspect = W / H;
    // velocity advection
    let p = progs.advect;
    bind(vel.write);
    gl.useProgram(p.p);
    tex(p, 'uVelocity', vel.read, 0); tex(p, 'uSource', vel.read, 1);
    gl.uniform2f(p.u.uTexel, 1 / simW, 1 / simH);
    gl.uniform1f(p.u.uDt, dt); gl.uniform1f(p.u.uDissipation, Math.exp(-dt * 0.28));
    drawQuad(p); swap(vel);
    // curl + vorticity confinement
    p = progs.curl; bind(curl);
    gl.useProgram(p.p); tex(p, 'uVelocity', vel.read, 0);
    gl.uniform2f(p.u.uTexel, 1 / simW, 1 / simH);
    drawQuad(p);
    p = progs.vorticity; bind(vel.write);
    gl.useProgram(p.p); tex(p, 'uVelocity', vel.read, 0); tex(p, 'uCurl', curl, 1);
    gl.uniform2f(p.u.uTexel, 1 / simW, 1 / simH);
    gl.uniform1f(p.u.uDt, dt); gl.uniform1f(p.u.uStrength, 17.0);
    drawQuad(p); swap(vel);
    // divergence
    p = progs.div; bind(divergence);
    gl.useProgram(p.p); tex(p, 'uVelocity', vel.read, 0);
    gl.uniform2f(p.u.uTexel, 1 / simW, 1 / simH);
    drawQuad(p);
    // pressure decay + Jacobi
    p = progs.scale;
    bind(pressure.write); gl.useProgram(p.p);
    tex(p, 'uSource', pressure.read, 0);
    gl.uniform1f(p.u.uScale, 0.72);
    drawQuad(p); swap(pressure);
    p = progs.pressure;
    gl.useProgram(p.p);
    tex(p, 'uDiv', divergence, 1);
    gl.uniform2f(p.u.uTexel, 1 / simW, 1 / simH);
    for (let i = 0; i < 16; i++) {
      bind(pressure.write);
      tex(p, 'uPressure', pressure.read, 0);
      drawQuad(p); swap(pressure);
    }
    // subtract pressure gradient
    p = progs.grad; bind(vel.write);
    gl.useProgram(p.p); tex(p, 'uPressure', pressure.read, 0); tex(p, 'uVelocity', vel.read, 1);
    gl.uniform2f(p.u.uTexel, 1 / simW, 1 / simH);
    drawQuad(p); swap(vel);
    // dye advection
    p = progs.advect; bind(dye.write);
    gl.useProgram(p.p);
    tex(p, 'uVelocity', vel.read, 0); tex(p, 'uSource', dye.read, 1);
    gl.uniform2f(p.u.uTexel, 1 / W, 1 / H);
    gl.uniform1f(p.u.uDt, dt); gl.uniform1f(p.u.uDissipation, Math.exp(-dt * 0.19));
    drawQuad(p); swap(dye);
    // display
    p = progs.display; bind(null);
    gl.useProgram(p.p); tex(p, 'uDye', dye.read, 0);
    gl.uniform2f(p.u.uTexel, 1 / W, 1 / H);
    gl.uniform1f(p.u.uTime, elapsed);
    drawQuad(p);
  }

  function emit(dt) {
    emitClock -= dt;
    if (emitClock > 0) return;
    emitClock = 0.16 + 0.12 * Math.abs(Math.sin(elapsed * 0.7));
    const t = elapsed * 0.22;
    const orbit = emitIndex++;
    // slow flowing emitters mostly in the right/upper field, plus occasional left wisps
    const side = orbit % 3;
    let x, y;
    if (side === 0) { x = 0.72 + 0.2 * Math.sin(t * 1.7 + 0.4); y = 0.22 + 0.56 * (0.5 + 0.5 * Math.sin(t * 1.1 + 1.3)); }
    else if (side === 1) { x = 0.5 + 0.34 * Math.sin(t * 0.9 + 2.1); y = 0.12 + 0.12 * Math.cos(t * 1.6); }
    else { x = 0.08 + 0.16 * (0.5 + 0.5 * Math.sin(t * 1.3)); y = 0.55 + 0.32 * Math.cos(t * 0.8 + 0.5); }
    const c = hue(orbit % 6, 0.12 * Math.sin(elapsed * 0.3));
    const a = elapsed * 1.4 + orbit * 1.7;
    splat(x, y, Math.cos(a) * 0.34, Math.sin(a) * 0.34 - 0.08, c.map((v) => v * 0.82), 0.0013 + 0.0006 * Math.abs(Math.sin(elapsed * 0.4 + orbit)));
  }

  function frame(now) {
    raf = 0;
    if (!visible) return;
    const dt = Math.min(0.033, Math.max(0.001, (now - last) / 1000 || 0.016));
    last = now; elapsed += dt;
    if (!queue.length) emit(dt);
    // apply queued splats (max 6 per frame for stable stepping)
    let n = 0;
    while (queue.length && n < 6) {
      const s = queue.shift();
      if (Math.hypot(s.dx, s.dy) > 0.001 || s.c) applySplat(s, true);
      if (s.dx || s.dy) applySplat(s, false);
      n++;
    }
    step(dt);
    if (!reduced) raf = requestAnimationFrame(frame);
  }

  function start() {
    if (raf || reduced) return;
    last = performance.now();
    raf = requestAnimationFrame(frame);
  }
  function stop() { if (raf) cancelAnimationFrame(raf); raf = 0; }

  // Pointer interaction: draw blood-ink plumes with the pointer inside the hero.
  const toUv = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: (e.clientX - r.left) / Math.max(1, r.width), y: 1 - (e.clientY - r.top) / Math.max(1, r.height) };
  };
  host.addEventListener('pointermove', (e) => {
    if (e.pointerType === 'touch' || reduced) return;
    const pos = toUv(e);
    if (!pointer.down) { pointer.px = pos.x; pointer.py = pos.y; pointer.down = true; }
    const dx = pos.x - pointer.px, dy = pos.y - pointer.py;
    pointer.px = pos.x; pointer.py = pos.y;
    const d = Math.hypot(dx, dy);
    if (d < 0.0006) return;
    pointer.moved++;
    const c = hue(pointer.moved, 0.4 * Math.sin(elapsed));
    splat(pos.x, pos.y, dx * 8.5, dy * 8.5, c.map((v) => v * 0.9), 0.0008 + Math.min(0.0035, d * 0.55));
  });
  host.addEventListener('pointerleave', () => { pointer.down = false; });
  host.addEventListener('pointerdown', (e) => {
    if (reduced) return;
    const pos = toUv(e);
    splat(pos.x, pos.y, (Math.random() - 0.5) * 0.5, (Math.random() - 0.5) * 0.5, hue((Math.random() * 6) | 0), 0.0045);
  });

  // Resize (debounced) and visibility gating.
  let resizeTimer = 0;
  function resize() {
    const r = canvas.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    const wantW = Math.min(720, Math.max(480, Math.round(r.width * 0.62)));
    if (Math.abs(wantW - W) < 64 && W > 0) return;
    if (init()) { if (reduced) { elapsed = 0; step(0.016); } else start(); }
  }
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(resize, 150); }, { passive: true });

  if ('IntersectionObserver' in window) {
    new IntersectionObserver((entries) => {
      visible = entries[0].isIntersecting;
      if (visible) { last = performance.now(); if (!reduced) start(); }
      else stop();
    }, { threshold: 0.01 }).observe(host);
  }
  document.addEventListener('visibilitychange', () => {
    visible = !document.hidden;
    if (visible) { last = performance.now(); if (!reduced) start(); } else stop();
  });

  if (!init()) return;
  if (reduced) { elapsed = 0.4; step(0.016); }
  else {
    // let a few swirls evolve before the first paint so it looks alive immediately
    for (let i = 0; i < 10; i++) { while (queue.length) { const s = queue.shift(); if (s.c) applySplat(s, true); applySplat(s, false); } step(0.016); }
    start();
  }
})();
