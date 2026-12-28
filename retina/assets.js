// Optional CC0 PBR texture pack (Poly Haven) loaded into two WebGL2 TEXTURE_2D_ARRAYs:
//   albedo: 17 sRGB layers, 1024² each (photographic surface detail, luminance-matched into presets)
//   mat:    packed 512² layers — R,G = OpenGL normal XY, B = roughness, A = ambient occlusion
// Built in parallel by scripts/pack-textures.py (make textures).
// The renderer stays fully procedural when this fails or when ?notex=1 is used.
// Layer order must match the indices used in renderer.js and docs/ASSETS.md.

export const TEX_LAYERS = [
  { id: 'leafy_grass', role: 'grass' },              // 0
  { id: 'rock_face_03', role: 'rock' },              // 1
  { id: 'coast_sand_01', role: 'sand' },             // 2
  { id: 'snow_02', role: 'snow' },                   // 3
  { id: 'cobblestone_floor_08', role: 'cobble' },    // 4
  { id: 'brown_mud_02', role: 'dirt' },              // 5
  { id: 'white_plaster_02', role: 'plaster' },       // 6
  { id: 'stone_wall_04', role: 'stone' },            // 7
  { id: 'roof_09', role: 'roof' },                   // 8
  { id: 'thatch_roof_angled', role: 'thatch' },      // 9
  { id: 'dark_wood', role: 'wood' },                 // 10
  { id: 'bark_brown_02', role: 'bark' },             // 11
  { id: 'forest_ground_04', role: 'forest' },        // 12
  { id: 'brown_mud_leaves_01', role: 'marsh' },      // 13
  { id: 'mossy_rock', role: 'mossrock' },            // 14
  { id: 'aerial_beach_01', role: 'dunesand' },       // 15
  { id: 'rough_wood', role: 'timber' },              // 16
];

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('failed to load ' + url));
    img.src = url;
  });
}
async function loadRetry(url, tries = 3) {
  for (let i = 0; i < tries; i++) {
    try { return await loadImage(url); } catch (e) { if (i === tries - 1) throw e; await new Promise((r) => setTimeout(r, 120 * (i + 1))); }
  }
}
// Small bounded queue: 32 simultaneous requests overwhelm simple static servers and stall the page.
async function loadBatch(urls, limit = 5) {
  const out = new Array(urls.length);
  let next = 0;
  const worker = async () => {
    while (next < urls.length) { const i = next++; out[i] = await loadRetry(urls[i]); }
  };
  await Promise.all(Array.from({ length: Math.min(limit, urls.length) }, worker));
  return out;
}

function makeArray(gl, images, size, internal, mipLevels) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
  gl.texStorage3D(gl.TEXTURE_2D_ARRAY, mipLevels, internal, size, size, images.length);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);
  const anisoExt = gl.getExtension('EXT_texture_filter_anisotropic');
  if (anisoExt) {
    const max = gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4;
    gl.texParameterf(gl.TEXTURE_2D_ARRAY, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, max));
  }
  for (let i = 0; i < images.length; i++) {
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, images[i]);
  }
  gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
  return tex;
}

export async function loadTexturePack(gl, baseUrl) {
  try {
    const base = baseUrl || new URL('./textures/', import.meta.url).href;
    const layers = TEX_LAYERS.length;
    const albImgs = await loadBatch(TEX_LAYERS.map((l) => `${base}${l.id}_diff.webp`), 5);
    const matImgs = await loadBatch(TEX_LAYERS.map((l) => `${base}${l.id}_mat.webp`), 5);
    const size = albImgs[0].width || 1024;
    const matSize = matImgs[0].width || 512;
    const albedo = makeArray(gl, albImgs, size, gl.SRGB8_ALPHA8, Math.floor(Math.log2(size)) + 1);
    const mat = makeArray(gl, matImgs, matSize, gl.RGBA8, Math.floor(Math.log2(matSize)) + 1);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    return { albedo, mat, size, matSize, layers };
  } catch (err) {
    console.warn('VESPERA texture pack unavailable, using procedural materials:', err && err.message);
    return null;
  }
}
