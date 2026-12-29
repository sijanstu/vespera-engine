// Raw WebGL2 glTF 2.0 character pack loader + CPU animation sampler.
// Supports the subset Vespera's optional pack uses: GLB (JSON + BIN), KHR_mesh_quantization,
// EXT_texture_webp, embedded textures, skins/joints/inverse bind matrices and LINEAR animation
// clips. No 3D libraries, no runtime dependencies.

const COMP = {
  5120: { size: 1, gl: 0x1400, name: Int8Array }, // BYTE -> gl.BYTE
  5121: { size: 1, gl: 0x1401, name: Uint8Array }, // UNSIGNED_BYTE
  5122: { size: 2, gl: 0x1402, name: Int16Array },
  5123: { size: 2, gl: 0x1403, name: Uint16Array },
  5125: { size: 4, gl: 0x1405, name: Uint32Array },
  5126: { size: 4, gl: 0x1406, name: Float32Array },
};
const NCOMP = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

function parseGLB(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('not a GLB');
  const version = dv.getUint32(4, true);
  if (version !== 2) throw new Error('unsupported glTF version ' + version);
  const total = dv.getUint32(8, true);
  let off = 12, gltf = null, bin = null;
  while (off < total) {
    const len = dv.getUint32(off, true);
    const type = dv.getUint32(off + 4, true);
    const start = off + 8;
    if (type === 0x4e4f534a) gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(arrayBuffer, start, len)));
    else if (type === 0x004e4942) bin = arrayBuffer.slice(start, start + len);
    off = start + len;
  }
  if (!gltf || !bin) throw new Error('incomplete GLB');
  return { gltf, bin };
}

// Copy an accessor into a tight Float32Array (animations + inverse bind matrices).
function readFloatAccessor(gltf, bin, index) {
  const a = gltf.accessors[index];
  const bv = gltf.bufferViews[a.bufferView];
  const comp = COMP[a.componentType];
  const n = NCOMP[a.type];
  const stride = bv.byteStride || comp.size * n;
  const start = (bv.byteOffset || 0) + (a.byteOffset || 0);
  const count = a.count;
  const out = new Float32Array(count * n);
  const dv = new DataView(bin);
  if (stride === comp.size * n) {
    const arr = new comp.name(bin, start, count * n);
    for (let i = 0; i < count * n; i++) out[i] = arr[i];
  } else {
    for (let i = 0; i < count; i++) {
      const o = start + i * stride;
      for (let c = 0; c < n; c++) {
        if (a.componentType === 5126) out[i * n + c] = dv.getFloat32(o + c * 4, true);
        else if (a.componentType === 5120) out[i * n + c] = dv.getInt8(o + c);
        else if (a.componentType === 5121) out[i * n + c] = dv.getUint8(o + c);
        else if (a.componentType === 5123) out[i * n + c] = dv.getUint16(o + c * 2, true);
        else out[i * n + c] = dv.getInt16(o + c * 2, true);
      }
    }
  }
  if (a.normalized && a.componentType !== 5126) {
    const k = { 5121: 255, 5123: 65535, 5120: 127, 5122: 32767 }[a.componentType];
    for (let i = 0; i < out.length; i++) out[i] /= k;
  }
  return { data: out, count, n };
}

function uploadAccessor(gl, gltf, bin, index, target) {
  const a = gltf.accessors[index];
  const bv = gltf.bufferViews[a.bufferView];
  const comp = COMP[a.componentType];
  const n = NCOMP[a.type];
  const stride = bv.byteStride || comp.size * n;
  const start = (bv.byteOffset || 0) + (a.byteOffset || 0);
  const count = a.count;
  const elem = comp.size * n;
  let bytes;
  if (stride === elem) {
    bytes = new Uint8Array(bin, start, count * elem).slice();
  } else {
    bytes = new Uint8Array(count * stride);
    const end = start + (count - 1) * stride + elem;
    bytes.set(new Uint8Array(bin, start, Math.min(bin.byteLength, end) - start));
  }
  const buffer = gl.createBuffer();
  gl.bindBuffer(target, buffer);
  gl.bufferData(target, bytes, gl.STATIC_DRAW);
  return { buffer, compType: comp.gl, ncomp: n, normalized: !!a.normalized, stride, count, type: a.type };
}

async function uploadTexture(gl, gltf, bin, texIndex, srgb, anisoExt) {
  const tex = gltf.textures[texIndex];
  let src = tex.source;
  if (tex.extensions && tex.extensions.EXT_texture_webp && tex.extensions.EXT_texture_webp.source !== undefined) {
    src = tex.extensions.EXT_texture_webp.source;
  }
  const img = gltf.images[src];
  const bv = gltf.bufferViews[img.bufferView];
  const bytes = new Uint8Array(bin, bv.byteOffset || 0, bv.byteLength).slice();
  const blob = new Blob([bytes], { type: img.mimeType || 'image/png' });
  let bitmap;
  if (typeof createImageBitmap === 'function') bitmap = await createImageBitmap(blob);
  else {
    bitmap = await new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const el = new Image();
      el.onload = () => { URL.revokeObjectURL(url); resolve(el); };
      el.onerror = (e) => { URL.revokeObjectURL(url); reject(e); };
      el.src = url;
    });
  }
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.generateMipmap(gl.TEXTURE_2D);
  if (anisoExt) {
    const max = gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4;
    gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(4, max));
  }
  if (bitmap.close) bitmap.close();
  return t;
}

function solidTexture(gl, rgba) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(rgba));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return t;
}

function parseClipLibrary(arrayBuffer) {
  const { gltf, bin } = parseGLB(arrayBuffer);
  const nodeName = (i) => (gltf.nodes[i] && gltf.nodes[i].name) || '';
  const clips = {};
  for (const a of gltf.animations || []) {
    const channels = [];
    let duration = 0;
    for (const ch of a.channels) {
      const smp = a.samplers[ch.sampler];
      const path = ch.target.path;
      if (path !== 'translation' && path !== 'rotation' && path !== 'scale') continue;
      const inp = readFloatAccessor(gltf, bin, smp.input);
      const out = readFloatAccessor(gltf, bin, smp.output);
      const n = path === 'rotation' ? 4 : 3;
      duration = Math.max(duration, inp.data[inp.count - 1] || 0);
      channels.push({ node: nodeName(ch.target.node), path, times: inp.data, count: inp.count, values: out.data });
    }
    clips[a.name] = { name: a.name, duration, channels };
  }
  return clips;
}

async function buildModel(gl, buf, meta, fallback, anisoExt) {
  const { gltf, bin } = parseGLB(buf);
  const skin = gltf.skins[0];
  const jointNames = skin.joints.map((i) => gltf.nodes[i].name);
  const jointCount = jointNames.length;
  const jointByName = new Map();
  jointNames.forEach((n, i) => jointByName.set(n, i));
  const parentNode = new Int32Array(gltf.nodes.length).fill(-1);
  gltf.nodes.forEach((n, i) => { for (const c of n.children || []) parentNode[c] = i; });
  const jointParents = new Int16Array(jointCount).fill(-1);
  for (let j = 0; j < jointCount; j++) {
    let p = parentNode[skin.joints[j]];
    while (p >= 0 && !jointByName.has(gltf.nodes[p].name)) p = parentNode[p];
    if (p >= 0) jointParents[j] = jointByName.get(gltf.nodes[p].name);
  }
  // Depth-sorted evaluation order (skeletons are mostly parent-first, but do not rely on it).
  const order = [];
  {
    const depth = new Int16Array(jointCount);
    const calc = (j) => {
      if (depth[j] > 0 || jointParents[j] < 0) return depth[j];
      depth[j] = calc(jointParents[j]) + 1;
      return depth[j];
    };
    for (let j = 0; j < jointCount; j++) calc(j);
    for (let j = 0; j < jointCount; j++) order.push(j);
    order.sort((a, b) => depth[a] - depth[b]);
  }
  const restT = new Float32Array(jointCount * 3);
  const restR = new Float32Array(jointCount * 4);
  const restS = new Float32Array(jointCount * 3);
  jointNames.forEach((nm, j) => {
    const node = gltf.nodes[skin.joints[j]];
    const t = node.translation || [0, 0, 0];
    const r = node.rotation || [0, 0, 0, 1];
    const s = node.scale || [1, 1, 1];
    restT.set(t, j * 3); restR.set(r, j * 4); restS.set(s, j * 3);
  });
  const ibmRes = readFloatAccessor(gltf, bin, skin.inverseBindMatrices);
  const ibm = ibmRes.data;

  // Textures: uploaded once per (texture index, colour space).
  const texCache = new Map();
  const textureFor = async (index, srgb) => {
    if (index === undefined || index === null) return null;
    const key = index + ':' + (srgb ? 1 : 0);
    if (!texCache.has(key)) texCache.set(key, await uploadTexture(gl, gltf, bin, index, srgb, anisoExt));
    return texCache.get(key);
  };
  const matCache = new Map();
  const resolveMaterial = async (mi) => {
    if (matCache.has(mi)) return matCache.get(mi);
    const m = gltf.materials[mi] || {};
    const pbr = m.pbrMetallicRoughness || {};
    const out = {
      name: m.name || 'material',
      albedo: await textureFor(pbr.baseColorTexture ? pbr.baseColorTexture.index : null, true),
      normal: await textureFor(m.normalTexture ? m.normalTexture.index : null, false),
      orm: await textureFor(pbr.metallicRoughnessTexture ? pbr.metallicRoughnessTexture.index : null, false),
      factor: pbr.baseColorFactor || [1, 1, 1, 1],
      roughness: pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 1,
      metallic: pbr.metallicFactor !== undefined ? pbr.metallicFactor : 1,
      doubleSided: !!m.doubleSided,
      alphaMode: m.alphaMode || 'OPAQUE',
    };
    out.albedo = out.albedo || fallback.albedo;
    out.normal = out.normal || fallback.normal;
    out.orm = out.orm || fallback.orm;
    matCache.set(mi, out);
    return out;
  };

  // Primitives: one VAO each (outfit, head, eyes, hair).
  const prims = [];
  for (const mesh of gltf.meshes) {
    for (const prim of mesh.primitives) {
      const A = prim.attributes;
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const attribs = [];
      const bind = (name, loc) => {
        const up = uploadAccessor(gl, gltf, bin, A[name], gl.ARRAY_BUFFER);
        gl.bindBuffer(gl.ARRAY_BUFFER, up.buffer);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, up.ncomp, up.compType, up.normalized, up.stride, 0);
        attribs.push(up.buffer);
      };
      bind('POSITION', 0);
      bind('NORMAL', 1);
      bind('TEXCOORD_0', 2);
      bind('JOINTS_0', 3);
      bind('WEIGHTS_0', 4);
      const idx = uploadAccessor(gl, gltf, bin, prim.indices, gl.ELEMENT_ARRAY_BUFFER);
      gl.bindVertexArray(null);
      const colorways = prim.extras && Array.isArray(prim.extras.colorways) ? prim.extras.colorways : [prim.material];
      const variants = [];
      for (const mi of colorways) variants.push(await resolveMaterial(mi));
      prims.push({
        vao, indexType: idx.compType, indexCount: idx.count,
        variants, isOutfit: !!prim.extras && Array.isArray(prim.extras.colorways),
        doubleSided: variants[0].doubleSided,
      });
    }
  }

  const model = {
    key: meta.key, meta, jointNames, jointCount, jointByName, jointParents, order,
    restT, restR, restS, ibm, prims, compiled: null,
    tris: prims.reduce((s, p) => s + p.indexCount / 3, 0),
  };
  return model;
}

function compileClips(model, clips) {
  const out = {};
  for (const [name, clip] of Object.entries(clips)) {
    const tracks = [];
    for (const ch of clip.channels) {
      const j = model.jointByName.get(ch.node);
      if (j === undefined) continue;
      tracks.push({ joint: j, path: ch.path, times: ch.times, values: ch.values, count: ch.count });
    }
    // Group single-key tracks as constants too; keep everything in one flat list.
    out[name] = { name, duration: clip.duration, tracks };
  }
  model.compiled = out;
  return out;
}

// --- matrix helpers (column-major, same layout as WebGL) ---
function composeTRS(out, o, t, r, s) {
  const x = r[0], y = r[1], z = r[2], w = r[3];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  const sx = s[0], sy = s[1], sz = s[2];
  out[o] = (1 - (yy + zz)) * sx; out[o + 1] = (xy + wz) * sx; out[o + 2] = (xz - wy) * sx; out[o + 3] = 0;
  out[o + 4] = (xy - wz) * sy; out[o + 5] = (1 - (xx + zz)) * sy; out[o + 6] = (yz + wx) * sy; out[o + 7] = 0;
  out[o + 8] = (xz + wy) * sz; out[o + 9] = (yz - wx) * sz; out[o + 10] = (1 - (xx + yy)) * sz; out[o + 11] = 0;
  out[o + 12] = t[0]; out[o + 13] = t[1]; out[o + 14] = t[2]; out[o + 15] = 1;
}
function mulMat(out, ao, b, bo) {
  // out (may alias ao) = a * b, both column-major 4x4.
  const a0 = out[ao], a1 = out[ao + 1], a2 = out[ao + 2], a3 = out[ao + 3];
  const a4 = out[ao + 4], a5 = out[ao + 5], a6 = out[ao + 6], a7 = out[ao + 7];
  const a8 = out[ao + 8], a9 = out[ao + 9], a10 = out[ao + 10], a11 = out[ao + 11];
  const a12 = out[ao + 12], a13 = out[ao + 13], a14 = out[ao + 14], a15 = out[ao + 15];
  for (let c = 0; c < 4; c++) {
    const b0 = b[bo + c * 4], b1 = b[bo + c * 4 + 1], b2 = b[bo + c * 4 + 2], b3 = b[bo + c * 4 + 3];
    out[ao + c * 4] = a0 * b0 + a4 * b1 + a8 * b2 + a12 * b3;
    out[ao + c * 4 + 1] = a1 * b0 + a5 * b1 + a9 * b2 + a13 * b3;
    out[ao + c * 4 + 2] = a2 * b0 + a6 * b1 + a10 * b2 + a14 * b3;
    out[ao + c * 4 + 3] = a3 * b0 + a7 * b1 + a11 * b2 + a15 * b3;
  }
}
function slerpInto(out, o, a, ai, b, bi, t) {
  let bx = b[bi], by = b[bi + 1], bz = b[bi + 2], bw = b[bi + 3];
  let d = a[ai] * bx + a[ai + 1] * by + a[ai + 2] * bz + a[ai + 3] * bw;
  if (d < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; d = -d; }
  if (d > 0.9995) {
    const x = a[ai] + (bx - a[ai]) * t, y = a[ai + 1] + (by - a[ai + 1]) * t;
    const z = a[ai + 2] + (bz - a[ai + 2]) * t, w = a[ai + 3] + (bw - a[ai + 3]) * t;
    const l = Math.hypot(x, y, z, w) || 1;
    out[o] = x / l; out[o + 1] = y / l; out[o + 2] = z / l; out[o + 3] = w / l;
    return;
  }
  const th0 = Math.acos(d), th = th0 * t, s0 = Math.sin(th0 - th) / Math.sin(th0), s1 = Math.sin(th) / Math.sin(th0);
  out[o] = a[ai] * s0 + bx * s1; out[o + 1] = a[ai + 1] * s0 + by * s1;
  out[o + 2] = a[ai + 2] * s0 + bz * s1; out[o + 3] = a[ai + 3] * s0 + bw * s1;
}

function sampleClip(model, clip, time, T, R, S) {
  T.set(model.restT); R.set(model.restR); S.set(model.restS);
  for (const tr of clip.tracks) {
    const times = tr.times, count = tr.count, vals = tr.values;
    let t = time;
    if (t > clip.duration) t = clip.duration;
    if (t < 0) t = 0;
    let i0 = 0, i1 = 0, u = 0;
    if (t <= times[0]) { i0 = i1 = 0; u = 0; }
    else if (t >= times[count - 1]) { i0 = i1 = count - 1; u = 0; }
    else {
      let lo = 0, hi = count - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (times[mid] <= t) lo = mid; else hi = mid; }
      i0 = lo; i1 = hi; u = (t - times[lo]) / Math.max(1e-9, times[hi] - times[lo]);
    }
    if (tr.path === 'rotation') {
      const o = tr.joint * 4;
      if (i0 === i1) { R[o] = vals[i0 * 4]; R[o + 1] = vals[i0 * 4 + 1]; R[o + 2] = vals[i0 * 4 + 2]; R[o + 3] = vals[i0 * 4 + 3]; }
      else slerpInto(R, o, vals, i0 * 4, vals, i1 * 4, u);
    } else {
      const dst = tr.path === 'translation' ? T : S;
      const o = tr.joint * 3;
      if (i0 === i1) { dst[o] = vals[i0 * 3]; dst[o + 1] = vals[i0 * 3 + 1]; dst[o + 2] = vals[i0 * 3 + 2]; }
      else {
        dst[o] = vals[i0 * 3] + (vals[i1 * 3] - vals[i0 * 3]) * u;
        dst[o + 1] = vals[i0 * 3 + 1] + (vals[i1 * 3 + 1] - vals[i0 * 3 + 1]) * u;
        dst[o + 2] = vals[i0 * 3 + 2] + (vals[i1 * 3 + 2] - vals[i0 * 3 + 2]) * u;
      }
    }
  }
}

export class CharacterInstance {
  constructor(pack, modelKey = 'peasant_m') {
    this.pack = pack;
    this.n = pack.models[modelKey].jointCount;
    this.joints = new Float32Array(this.n * 16);
    this.local = new Float32Array(this.n * 16);
    this.world = new Float32Array(this.n * 16);
    this.tmp = new Float32Array(this.n * 16);
    this.T = new Float32Array(this.n * 3);
    this.R = new Float32Array(this.n * 4);
    this.S = new Float32Array(this.n * 3);
    this.pT = new Float32Array(this.n * 3);
    this.pR = new Float32Array(this.n * 4);
    this.pS = new Float32Array(this.n * 3);
    this.prevT = new Float32Array(this.n * 3);
    this.prevR = new Float32Array(this.n * 4);
    this.prevS = new Float32Array(this.n * 3);
    this.colorway = 0;
    this.clip = null;
    this.prevClip = null;
    this.time = 0;
    this.prevTime = 0;
    this.fade = 0;
    this.fadeDur = 0;
    this.setModel(modelKey);
  }

  setModel(modelKey) {
    if (this.model && this.model.key === modelKey) return;
    const m = this.pack.models[modelKey];
    if (!m) return;
    this.model = m;
    if (!m.compiled) compileClips(m, this.pack.clips);
    this.clip = null; this.prevClip = null; this.time = 0; this.prevTime = 0; this.fade = 0;
  }

  setClip(name, { time = 0, fade = 0.24 } = {}) {
    const clips = this.model.compiled;
    if (!clips || !clips[name] || this.clip === name) return false;
    if (this.clip && fade > 0) {
      this.prevClip = this.clip; this.prevTime = this.time; this.fade = 0; this.fadeDur = fade;
    } else {
      this.prevClip = null; this.fade = 0; this.fadeDur = 0;
    }
    this.clip = name; this.time = time;
    return true;
  }

  update(dt, clipName, opts = {}) {
    const clips = this.model.compiled;
    if (!clips || !clips[clipName]) return;
    if (this.clip !== clipName) {
      const duration = clips[clipName].duration || 1;
      const hint = opts.time !== undefined ? ((opts.time % duration) + duration) % duration : 0;
      this.setClip(clipName, { time: hint, fade: opts.fade !== undefined ? opts.fade : 0.24 });
    }
    const step = dt * (opts.speed !== undefined ? opts.speed : 1);
    if (this.clip) {
      const dur = clips[this.clip].duration || 1;
      this.time += step;
      if (opts.loop === false) { if (this.time > dur) this.time = dur; }
      else this.time %= dur;
    }
    let weight = 1;
    if (this.prevClip && this.fadeDur > 0) {
      this.fade += dt;
      weight = Math.min(1, this.fade / this.fadeDur);
      if (weight >= 1) { this.prevClip = null; this.fadeDur = 0; }
      else {
        const pc = clips[this.prevClip];
        this.prevTime += step;
        if (pc.duration > 0) this.prevTime %= pc.duration;
        sampleClip(this.model, pc, this.prevTime, this.prevT, this.prevR, this.prevS);
      }
    }
    sampleClip(this.model, clips[this.clip], this.time, this.T, this.R, this.S);
    if (this.prevClip && weight < 1) {
      const w = weight;
      for (let i = 0; i < this.T.length; i++) this.T[i] += (this.prevT[i] - this.T[i]) * (1 - w);
      for (let i = 0; i < this.S.length; i++) this.S[i] += (this.prevS[i] - this.S[i]) * (1 - w);
      for (let j = 0; j < this.n; j++) {
        const o = j * 4;
        let ax = this.R[o], ay = this.R[o + 1], az = this.R[o + 2], aw = this.R[o + 3];
        let bx = this.prevR[o], by = this.prevR[o + 1], bz = this.prevR[o + 2], bw = this.prevR[o + 3];
        if (ax * bx + ay * by + az * bz + aw * bw < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; }
        const x = ax * w + bx * (1 - w), y = ay * w + by * (1 - w), z = az * w + bz * (1 - w), qw = aw * w + bw * (1 - w);
        const l = Math.hypot(x, y, z, qw) || 1;
        this.R[o] = x / l; this.R[o + 1] = y / l; this.R[o + 2] = z / l; this.R[o + 3] = qw / l;
      }
    }
    this.compose();
  }

  compose() {
    const m = this.model, n = m.jointCount;
    for (let j = 0; j < n; j++) {
      composeTRS(this.local, j * 16, this.T.subarray(j * 3, j * 3 + 3), this.R.subarray(j * 4, j * 4 + 4), this.S.subarray(j * 3, j * 3 + 3));
    }
    for (const j of m.order) {
      const p = m.jointParents[j];
      if (p < 0) this.world.set(this.local.subarray(j * 16, j * 16 + 16), j * 16);
      else {
        this.tmp.set(this.world.subarray(p * 16, p * 16 + 16), j * 16);
        mulMat(this.tmp, j * 16, this.local.subarray(j * 16, j * 16 + 16), 0);
        this.world.set(this.tmp.subarray(j * 16, j * 16 + 16), j * 16);
      }
    }
    for (let j = 0; j < n; j++) {
      this.tmp.set(this.world.subarray(j * 16, j * 16 + 16), j * 16);
      mulMat(this.tmp, j * 16, m.ibm.subarray(j * 16, j * 16 + 16), 0);
      this.joints.set(this.tmp.subarray(j * 16, j * 16 + 16), j * 16);
    }
  }
}

export async function loadCharacterPack(gl, baseUrl) {
  const base = baseUrl || new URL('./models/', import.meta.url).href;
  const manifestRes = await fetch(base + 'manifest.json');
  if (!manifestRes.ok) throw new Error('character pack manifest missing');
  const manifest = await manifestRes.json();
  const keys = Object.keys(manifest.models);
  const fetchBuf = (file) => fetch(base + file).then((r) => {
    if (!r.ok) throw new Error('missing ' + file);
    return r.arrayBuffer();
  });
  const [animBuf, ...modelBufs] = await Promise.all([
    fetchBuf(manifest.animations.file),
    ...keys.map((k) => fetchBuf(manifest.models[k].file)),
  ]);
  const clips = parseClipLibrary(animBuf);
  const anisoExt = gl.getExtension('EXT_texture_filter_anisotropic');
  const fallback = {
    albedo: solidTexture(gl, [255, 255, 255, 255]),
    normal: solidTexture(gl, [128, 128, 255, 255]),
    orm: solidTexture(gl, [255, 200, 0, 255]),
  };
  const models = {};
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    models[k] = await buildModel(gl, modelBufs[i], { key: k, ...manifest.models[k] }, fallback, anisoExt);
  }
  gl.bindTexture(gl.TEXTURE_2D, null);
  return { manifest, models, clips, fallback, base };
}
