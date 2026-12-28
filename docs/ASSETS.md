# Asset sources & licensing

VESPERA ships a compact 16-set CC0 PBR texture pack (see `retina/textures/README.md`) and loads it at runtime,
falling back to its fully procedural materials when the pack is absent. If you add or replace assets, follow these rules:

- **Only permissive licenses** (CC0 / public domain preferred; CC-BY allowed with attribution in this file and in a
  nearby `CREDITS`/`README`). No paid or redistribution-restricted assets (e.g. GameTextures or Textures.com
  subscriptions, Mixamo characters) in this repo.
- **Record** source URL, author, license and any modifications next to the files.
- **Keep it light**: 1K WebP for environment textures, 512–1K for props; run `cwebp`/`oxipng`; no multi-hundred-MB
  packs in git.
- **Don't break the fallback**: shaders must still compile and look good without the external files.

## Texture / PBR sources

| Site | License | Best for | Notes |
|---|---|---|---|
| [Poly Haven](https://polyhaven.com/textures) | CC0 | PBR textures, HDRIs, models | Clean 1K–8K sets with diffuse / GL normal / ARM maps; direct API (`api.polyhaven.com/files/<id>`) |
| [ambientCG](https://ambientcg.com) | CC0 | PBR materials, HDRIs, 3D models | Huge library, direct zips via API; `Grass001`, `Ground037`, `Rock023`, `Snow004`, `RoofingTiles*`, `PavingStones*` |
| [ShareTextures](https://www.sharetf.com) | CC0 | Seamless PBR materials | Large scan-like library, 1K–4K |
| [3DTextures.me](https://3dtextures.me) | CC0 | Tiling PBR materials | Good bricks, wood, plaster, paving |
| [cgbookcase](https://www.cgbookcase.com/textures) | CC0 | PBR materials | Curated tileable sets |
| [OpenGameArt](https://opengameart.org) | CC0 / CC-BY / GPL | 2D, textures, audio, sprites | Check each item's license before use |
| [Kenney](https://kenney.nl/assets) | CC0 | UI, icons, prototypes, audio | Great for HUD/UI and placeholder assets |
| [Quaternius](https://quaternius.com) | CC0 | Low-poly models, animations | Useful for NPC/prop prototypes |
| [Poly Pizza](https://poly.pizza) | CC0 / CC-BY | Low-poly 3D models | Filter by CC0, check attribution |
| [Freesound](https://freesound.org) | CC0 / CC-BY | Sound effects and ambiences | Filter by license; log attribution per sound |
| [Sonat / Pixabay Audio](https://pixabay.com/sound-effects/) | Pixabay license | SFX, music | Free for commercial use, no redistribution as standalone files |

**About GameTextures.com**: it is a paid subscription library — a great reference for scan quality, but its files
cannot be redistributed inside an open-source repo. For this project use CC0 equivalents above (Poly Haven and
ambientCG cover ground, rock, snow, sand, plaster, stone, roofing, wood and bark at comparable 1K–8K quality).

## Tools (free)

- **Material Maker** — node-based procedural PBR material authoring (MIT)
- **Blender** — baking, UVs, model preparation (GPL)
- **Substance 3D Painter / Designer** — commercial, optional
- **Krita / GIMP / Inkscape** — textures and UI (GPL)
- **cwebp / oxipng / ffmpeg** — asset compression (BSD / MIT / LGPL)
- **Poly Haven API, ambientCG API** — scriptable asset metadata

## How this repo uses Poly Haven

`retina/assets.js` loads the 16 texture sets listed in `retina/textures/README.md` through a small retry queue into
two WebGL2 `TEXTURE_2D_ARRAY`s:

| Array | Internal format | Contents |
|---|---|---|
| `uAlbArr` | `SRGB8_ALPHA8` | 1024² albedo per material layer (16 layers, ~3.6 MB on disk) |
| `uMatArr` | `RGBA8` | 512² packed map per layer: R,G = OpenGL normal XY, B = roughness, A = AO (~3.6 MB on disk) |

Terrain samples the dominant ground layer (grass / rock / sand / snow, with Dense Sand for the Dune Sea) and adds
forest-floor, mossy-rock and swamp-peat overlays from layers 12–14. Buildings and trees sample plaster (White Plaster
Rough 01), stone wall, roof tiles, thatch, wood and bark layers over the procedural materials.

The real material maps drive roughness, baked AO and normal perturbation in the terrain and prop shaders; the
procedural bump maps, colour variation, snow/dusk lighting and biome tints stay on top. If the files are missing or
`?notex=1` is used, the engine renders with the fully procedural fallback (a 1×1 neutral fallback array keeps every
shader branch valid).

**About Textures.com (`textures.com/library`)**: like GameTextures, it is a credit/subscription library. Its scans
are useful as quality references, but the licence does not allow redistributing the files inside an open-source
repo, so none are bundled here. Poly Haven, ambientCG, ShareTextures, 3DTextures and cgbookcase cover the same
categories (terrain, rock, snow, sand, plaster, stone, roofs, wood, bark, forest floor, moss, marsh mud) under CC0.
