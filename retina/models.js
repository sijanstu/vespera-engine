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
        attribs.push({ loc, up });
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
        vao, attribs, indexType: idx.compType, indexCount: idx.count,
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

// The male peasant outfit ends at the rolled sleeves and has no arms of its own. Both male outfits
// share one skeleton and bind pose, so the ranger's bracers and gloves fit it without any offset.
function graftForearms(gl, donorBuf, donor, target) {
  const { gltf, bin } = parseGLB(donorBuf);
  const src = gltf.meshes.flatMap((m) => m.primitives);
  const at = donor.prims.findIndex((p) => p.isOutfit);
  if (at < 0) return;
  const read = (index) => readFloatAccessor(gltf, bin, index).data;
  const joints = read(src[at].attributes.JOINTS_0);
  const weights = read(src[at].attributes.WEIGHTS_0);
  const indices = read(src[at].indices);
  const onForearm = donor.jointNames.map((n) => /^(lowerarm|hand|thumb|index|middle|ring|pinky)_/.test(n));
  const keep = (v) => {
    let best = v * 4;
    for (let k = best + 1; k < v * 4 + 4; k++) if (weights[k] > weights[best]) best = k;
    return onForearm[joints[best]];
  };
  const picked = [];
  for (let i = 0; i < indices.length; i += 3) {
    if (keep(indices[i]) && keep(indices[i + 1]) && keep(indices[i + 2])) picked.push(indices[i], indices[i + 1], indices[i + 2]);
  }
  const outfit = donor.prims[at];
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  for (const { loc, up } of outfit.attribs) {
    gl.bindBuffer(gl.ARRAY_BUFFER, up.buffer);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, up.ncomp, up.compType, up.normalized, up.stride, 0);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(picked), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  target.prims.push({ ...outfit, vao, indexType: gl.UNSIGNED_SHORT, indexCount: picked.length });
  target.tris += picked.length / 3;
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

// Metres one full left-right cycle covers in each travel clip, and where in the clip the left foot leads.
const GAITS = {
  Walk_Loop: { stride: 1.28, lead: 0 },
  Crouch_Fwd_Loop: { stride: 1.36, lead: 0 },
  Jog_Fwd_Loop: { stride: 5.5, lead: 0.96 },
  Sprint_Loop: { stride: 6.0, lead: 0.85 },
};
// The spine untwists the hips in thirds, so the chest keeps facing where the character looks.
const UNTWIST = { spine_01: 0.45, spine_02: 0.33, spine_03: 0.22 };
const MAX_TWIST = 1.2;
const MAX_JOINTS = 128;
const makePose = () => ({ T: new Float32Array(MAX_JOINTS * 3), R: new Float32Array(MAX_JOINTS * 4), S: new Float32Array(MAX_JOINTS * 3) });
const layerPose = makePose(), gaitPose = makePose();
const ramp = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

function mixQuat(out, o, src, w) {
  const dot = out[o] * src[o] + out[o + 1] * src[o + 1] + out[o + 2] * src[o + 2] + out[o + 3] * src[o + 3];
  const k = dot < 0 ? -w : w, r = 1 - w;
  let l = 0;
  for (let i = 0; i < 4; i++) { out[o + i] = out[o + i] * r + src[o + i] * k; l += out[o + i] * out[o + i]; }
  l = Math.sqrt(l) || 1;
  for (let i = 0; i < 4; i++) out[o + i] /= l;
}

function mixPose(out, src, w, joints) {
  if (w <= 0) return;
  for (let j = 0; j < joints; j++) {
    for (let i = j * 3; i < j * 3 + 3; i++) {
      out.T[i] += (src.T[i] - out.T[i]) * w;
      out.S[i] += (src.S[i] - out.S[i]) * w;
    }
    mixQuat(out.R, j * 4, src.R, w);
  }
}

// out[o] = a * b, conjugating a first when asked.
function mulQuat(out, o, a, ai, b, bi, conjugateA = false) {
  const s = conjugateA ? -1 : 1;
  const ax = a[ai] * s, ay = a[ai + 1] * s, az = a[ai + 2] * s, aw = a[ai + 3];
  const bx = b[bi], by = b[bi + 1], bz = b[bi + 2], bw = b[bi + 3];
  out[o] = aw * bx + ax * bw + ay * bz - az * by;
  out[o + 1] = aw * by - ax * bz + ay * bw + az * bx;
  out[o + 2] = aw * bz + ax * by - ay * bx + az * bw;
  out[o + 3] = aw * bw - ax * bx - ay * by - az * bz;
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
    // The pose on screen, and what is left of its distance from the current animation after a change.
    this.shownT = new Float32Array(this.n * 3);
    this.shownR = new Float32Array(this.n * 4);
    this.offT = new Float32Array(this.n * 3);
    this.offR = new Float32Array(this.n * 4);
    this.colorway = 0;
    this.reset();
    this.setModel(modelKey);
  }

  reset() {
    this.clip = null;
    this.serial = 0;
    this.time = 0;
    this.fade = 0;
    this.fadeDur = 0;
    this.phase = 0;
    this.twist = 0;
    this.reverse = false;
  }

  setModel(modelKey) {
    if (this.model && this.model.key === modelKey) return;
    const m = this.pack.models[modelKey];
    if (!m) return;
    this.model = m;
    if (!m.compiled) compileClips(m, this.pack.clips);
    this.untwist = new Float32Array(m.jointCount);
    this.legs = [];
    for (const [name, j] of m.jointByName) {
      if (UNTWIST[name]) this.untwist[j] = -UNTWIST[name];
      if (/^(thigh|calf|foot|ball)_/.test(name)) this.legs.push(j);
    }
    this.pelvis = m.jointByName.get('pelvis');
    this.spine = m.jointByName.get('spine_01');
    this.untwist[this.pelvis] = 1;
    this.reset();
  }

  sampleAt(name, cycles, pose) {
    const clip = this.model.compiled[name];
    sampleClip(this.model, clip, (cycles - Math.floor(cycles)) * clip.duration, pose.T, pose.R, pose.S);
  }

  // Walk, jog and sprint share one stride phase. The mix is picked so that step length times step rate
  // equals the ground speed, which keeps the feet planted at every pace.
  sampleTravel(dt, gait, pose) {
    const slow = gait.crouch ? 'Crouch_Fwd_Loop' : 'Walk_Loop';
    const v = gait.speed;
    const sprint = gait.crouch ? 0 : ramp(5.2, 7.0, v);
    const short = GAITS[slow].stride;
    const long = GAITS.Jog_Fwd_Loop.stride + (GAITS.Sprint_Loop.stride - GAITS.Jog_Fwd_Loop.stride) * sprint;
    const run = Math.min(1, Math.max(0, (v / (0.55 + 0.36 * Math.sqrt(v)) - short) / (long - short)));
    this.phase += dt * Math.max(v, 0.35) / (short + (long - short) * run) * (this.reverse ? -1 : 1);
    this.phase -= Math.floor(this.phase);
    this.sampleAt(slow, this.phase + GAITS[slow].lead, pose);
    if (run > 0.01) {
      const name = sprint > 0.5 ? 'Sprint_Loop' : 'Jog_Fwd_Loop', other = sprint > 0.5 ? 'Jog_Fwd_Loop' : 'Sprint_Loop';
      const rest = sprint > 0.5 ? 1 - sprint : sprint;
      this.sampleAt(name, this.phase + GAITS[name].lead, layerPose);
      mixPose(pose, layerPose, run * (1 - rest * run), this.n);
      if (rest > 0.01) {
        this.sampleAt(other, this.phase + GAITS[other].lead, layerPose);
        mixPose(pose, layerPose, run * rest, this.n);
      }
    }
  }

  // Turn the hips toward the direction of travel; past a right angle the character steps backwards instead.
  steer(dt, gait, weight) {
    const a = gait.angle;
    if (Math.abs(a) > 1.95) this.reverse = true;
    else if (Math.abs(a) < 1.35) this.reverse = false;
    const hips = this.reverse ? a - Math.sign(a) * Math.PI : a;
    const want = Math.max(-MAX_TWIST, Math.min(MAX_TWIST, hips)) * weight;
    this.twist += (want - this.twist) * (1 - Math.exp(-dt * 10));
  }

  // Play `clipName`. With opts.gait = { speed, angle, crouch }, opts.travel blends that idle clip into walking and
  // running; otherwise the legs keep stepping underneath the action whenever the character is on the move.
  update(dt, clipName, opts = {}) {
    const clips = this.model.compiled;
    if (!clips || !clips[clipName]) return;
    const { gait = null, travel = false, serial = 0, loop = true, fade = 0.2, speed = 1 } = opts;
    const changed = this.clip !== clipName || this.serial !== serial;
    const first = this.clip === null;
    const duration = clips[clipName].duration || 1;
    if (changed) { this.clip = clipName; this.serial = serial; this.time = opts.time ? opts.time % duration : 0; }
    else this.time += dt * speed;
    this.time = loop ? this.time % duration : Math.min(this.time, duration);

    sampleClip(this.model, clips[clipName], this.time, this.T, this.R, this.S);
    const moving = gait ? (travel ? ramp(0.08, 0.75, gait.speed) : ramp(0.5, 1.5, gait.speed)) : 0;
    if (gait) this.steer(dt, gait, ramp(0.2, 0.8, gait.speed));
    else this.twist *= Math.exp(-dt * 10);
    if (moving > 0) {
      this.sampleTravel(dt, gait, gaitPose);
      if (travel) mixPose(this, gaitPose, moving, this.n);
      else this.stepUnderAction(gaitPose, moving);
    } else if (!gait || gait.speed < 0.05) this.phase = 0;

    this.settle(dt, changed && !first, fade);
    this.compose();
  }

  // Legs and hips follow the gait while the chest keeps the orientation the action gave it.
  stepUnderAction(pose, w) {
    const hip = this.pelvis * 4, back = this.spine * 4;
    const chest = new Float32Array(4);
    mulQuat(chest, 0, this.R, hip, this.R, back);
    mixQuat(this.R, hip, pose.R, w);
    mulQuat(this.R, back, this.R, hip, chest, 0, true);
    for (let i = this.pelvis * 3; i < this.pelvis * 3 + 3; i++) this.T[i] += (pose.T[i] - this.T[i]) * w;
    for (const j of this.legs) mixQuat(this.R, j * 4, pose.R, w);
  }

  // Changing animation never cuts: the gap between the pose on screen and the new one is carried over and eased out.
  settle(dt, changed, fade) {
    const { T, R, offT, offR, shownT, shownR, n } = this;
    if (changed) {
      const inv = new Float32Array(4);
      for (let i = 0; i < T.length; i++) offT[i] = shownT[i] - T[i];
      for (let o = 0; o < n * 4; o += 4) {
        inv[0] = -R[o]; inv[1] = -R[o + 1]; inv[2] = -R[o + 2]; inv[3] = R[o + 3];
        mulQuat(offR, o, shownR, o, inv, 0);
        if (offR[o + 3] < 0) for (let i = o; i < o + 4; i++) offR[i] = -offR[i];
      }
      this.fade = 0; this.fadeDur = fade;
    }
    if (this.fadeDur > 0) {
      this.fade += dt;
      const k = 1 - ramp(0, this.fadeDur, this.fade);
      if (k <= 0) this.fadeDur = 0;
      else {
        const q = new Float32Array(4);
        for (let i = 0; i < T.length; i++) T[i] += offT[i] * k;
        for (let o = 0; o < n * 4; o += 4) {
          q[0] = offR[o] * k; q[1] = offR[o + 1] * k; q[2] = offR[o + 2] * k; q[3] = 1 - k + offR[o + 3] * k;
          const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
          for (let i = 0; i < 4; i++) q[i] /= l;
          mulQuat(R, o, q, 0, R, o);
        }
      }
    }
    shownT.set(T); shownR.set(R);
  }

  // Rotate a joint's world orientation about the vertical through the joint itself.
  turnJoint(j, angle) {
    const w = this.world, c = Math.cos(angle), s = Math.sin(angle);
    for (let o = j * 16; o < j * 16 + 12; o += 4) {
      const x = w[o], z = w[o + 2];
      w[o] = c * x - s * z; w[o + 2] = s * x + c * z;
    }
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
      if (this.untwist[j] !== 0 && Math.abs(this.twist) > 0.001) this.turnJoint(j, this.untwist[j] * this.twist);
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
  if (models.ranger_m && models.peasant_m) graftForearms(gl, modelBufs[keys.indexOf('ranger_m')], models.ranger_m, models.peasant_m);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return { manifest, models, clips, fallback, base };
}
