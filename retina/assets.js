// Optional CC0 PBR albedo texture pack (Poly Haven) loaded into one WebGL2 TEXTURE_2D_ARRAY.
// The renderer stays fully procedural when this fails or when ?notex=1 is used.
// Layer order must match the layer indices used in renderer.js and docs/ASSETS.md.

export const TEX_LAYERS = [
  { id: 'leafy_grass', role: 'grass' },
  { id: 'rock_face', role: 'rock' },
  { id: 'coast_sand_01', role: 'sand' },
  { id: 'snow_02', role: 'snow' },
  { id: 'cobblestone_floor_08', role: 'cobble' },
  { id: 'brown_mud_02', role: 'dirt' },
  { id: 'clay_plaster', role: 'plaster' },
  { id: 'byzantine_stone_wall', role: 'stone' },
  { id: 'clay_roof_tiles_02', role: 'roof' },
  { id: 'thatch_roof_angled', role: 'thatch' },
  { id: 'dark_planks', role: 'wood' },
  { id: 'bark_brown_01', role: 'bark' },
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

export async function loadTexturePack(gl, baseUrl) {
  try {
    const base = baseUrl || new URL('./textures/', import.meta.url).href;
    const layers = TEX_LAYERS.length;
    const imgs = await Promise.all(TEX_LAYERS.map((l) => loadImage(`${base}${l.id}_diff.webp`)));
    const size = imgs[0].width || 512;
    const albedo = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, albedo);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, Math.floor(Math.log2(size)) + 1, gl.SRGB8_ALPHA8, size, size, layers);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);
    const anisoExt = gl.getExtension('EXT_texture_filter_anisotropic');
    if (anisoExt) {
      const max = gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4;
      gl.texParameterf(gl.TEXTURE_2D_ARRAY, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(4, max));
    }
    for (let i = 0; i < layers; i++) {
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, imgs[i]);
    }
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    return { albedo, size, layers };
  } catch (err) {
    console.warn('VESPERA texture pack unavailable, using procedural materials:', err && err.message);
    return null;
  }
}
