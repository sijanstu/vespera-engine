# Asset sources & licensing

VESPERA ships a compact 17-set CC0 PBR texture pack (see `retina/textures/README.md`), an optional CC0 skinned
character pack (`retina/models/`, see `retina/models/CREDITS.md`) and loads both lazily at runtime, falling back to its
fully procedural materials and procedural villager cast when either pack is absent (`?notex=1`, `?nomodels=1`). If you
add or replace assets, follow these rules:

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
| [Quaternius](https://quaternius.com) | CC0 | Rigged characters, outfits, animation libraries | Bundled in `retina/models/` (Universal Base Characters, Modular Character Outfits – Fantasy, Universal Animation Library 1 & 2 Standard) |
| [Poly Pizza](https://poly.pizza) | CC0 / CC-BY | Low-poly 3D models | Filter by CC0, check attribution |
| [Freesound](https://freesound.org) | CC0 / CC-BY | Sound effects and ambiences | Filter by license; log attribution per sound |
| [Sonat / Pixabay Audio](https://pixabay.com/sound-effects/) | Pixabay license | SFX, music | Free for commercial use, no redistribution as standalone files |

**About GameTextures.com**: it is a paid subscription library — a great reference for scan quality, but its files
cannot be redistributed inside an open-source repo. For this project use CC0 equivalents above (Poly Haven and
ambientCG cover ground, rock, snow, sand, plaster, stone, roofing, wood and bark at comparable 1K–8K quality).

## Web fonts

The site self-hosts **IBM Plex Mono** (400/500) and **Anton** under the SIL Open Font License 1.1 in
`retina/media/fonts/` (license texts alongside the `.woff2` files). They give the landing and guide pages the same
technical mono + condensed display voice as blood-lang.org without any external font requests.

## Tools (free)

- **Material Maker** — node-based procedural PBR material authoring (MIT)
- **Blender** — baking, UVs, model preparation (GPL)
- **Substance 3D Painter / Designer** — commercial, optional
- **Krita / GIMP / Inkscape** — textures and UI (GPL)
- **cwebp / oxipng / ffmpeg** — asset compression (BSD / MIT / LGPL)
- **Poly Haven API, ambientCG API** — scriptable asset metadata

## How this repo uses Poly Haven

`retina/assets.js` loads the 17 texture sets listed in `retina/textures/README.md` through a small retry queue into
two WebGL2 `TEXTURE_2D_ARRAY`s:

| Array | Internal format | Contents |
|---|---|---|
| `uAlbArr` | `SRGB8_ALPHA8` | 1024² albedo per material layer (17 layers, ~3.7 MB on disk) |
| `uMatArr` | `RGBA8` | 512² packed map per layer: R,G = OpenGL normal XY, B = roughness, A = AO (~3.8 MB on disk) |

Terrain samples the dominant ground layer (grass / rock / sand / snow, with Aerial Beach 01 for the Dune Sea) and adds
forest-floor, mossy-rock and swamp-peat overlays from layers 12–14. Buildings and trees sample plaster (White
Plaster 02), stone wall, Roof 09 tiles, thatch, Dark Wood/Rough Wood and Bark Brown 02 layers over the procedural
materials.

The real material maps drive roughness, baked AO and normal perturbation in the terrain and prop shaders; the
procedural bump maps, colour variation, snow/dusk lighting and biome tints stay on top. If the files are missing or
`?notex=1` is used, the engine renders with the fully procedural fallback (a 1×1 neutral fallback array keeps every
shader branch valid).

### Poly Haven audit (December 2026)

Poly Haven's public catalogue (`api.polyhaven.com/assets?t=textures|models|hdris`) lists **878 textures, 522 models and
1,088 HDRIs**, all **CC0 1.0** — free to use, modify and redistribute without attribution (we still credit every
author in `retina/textures/README.md`). The bundled 17-set pack uses the highest-value sets matched to our existing
material roles, preferring higher-detail, higher-download replacements where they visibly improved the engine:

| Role | Bundled set | Why it won |
|---|---|---|
| Plaster | `white_plaster_02` (replaced `white_plaster_rough_01`) | Cleaner 8K white plaster with fine micro-roughness; old set was a 1 m scan with heavy green staining |
| Roof | `roof_09` (replaced `clay_roof_tiles_02`) | Weathered clay tiles with faded terracotta and grey staining — reads lived-in rather than toy-orange |
| Rock / cliffs | `rock_face_03` (replaced `rock_face`) | 16K rugged 2.7 m cliff scan with stronger cracks and normal detail |
| Bark | `bark_brown_02` (replaced `bark_brown_01`) | Deeper furrows plus subtle moss; works across alpine, Mire and swamp willows |
| Dune sand | `aerial_beach_01` (replaced `dense_sand`) | Wind-sculpted ripples that read at distance in Dune Sea; 1 m `dense_sand` broke up into noise |
| Structural timber | `rough_wood` (new layer 16) | Weathered cracked beams and soffits; Dark Wood (layer 10) stays on smoother doors, crates and shutters |

The removed sets (`white_plaster_rough_01`, `clay_roof_tiles_02`, `rock_face`, `bark_brown_01`, `dense_sand`) were
also the lowest-downloaded sets in the old pack; the replacements are all CC0 and documented with source URLs in
`retina/textures/_sources.json`.

**Good CC0 candidates we are not bundling yet (reference or future layers):**

- **Textures** — `medieval_blocks_03` / `rustic_stone_wall_02` / `stone_wall` (alternate masonry for watchtowers and
  plinths), `painted_plaster_wall` (older stained walls), `reed_roof_04` (variant thatch), `cobblestone_floor_04`
  (mossy plaza variant), `aerial_rocks_02` / `aerial_rocks_04` (macro cliff/mossy rock), `forrest_ground_01` (richer
  forest floor), `sand_01` (compacted desert sand), `bark_willow_02` (swamp-willow bark), `oak_veneer_01` (lighter
  furniture/trim wood). Each adds ~0.45 MB to the pack, so add them as new layers only when a biome or material role
  needs them.
- **3D models** — all CC0, but often multi-million polygons (e.g. `fir_tree_01` ~7.8M, `tree_small_02` ~4.6M); the
  engine's glTF 2.0 skinning loader (`retina/models.js`) handles skinned/animated characters, not static megascans, so
  these remain **art direction references** for procedural proportions and silhouettes: `tree_small_02`,
  `jacaranda_tree`, `island_tree_01`, `fir_tree_01`, `pine_tree_01`, `fern_02`, `celandine_01`, `dandelion_01`,
  `rock_moss_set_01`/`02`, `boulder_01`, `dead_tree_trunk_02`, `wooden_crate_01`, `wine_barrel_01`, `Lantern_01`,
  `street_lamp_01`, `large_castle_door`, `ornate_medieval_dagger`, `wooden_handle_saber`. Low-poly exceptions
  (`wooden_crate_01` 6.5k, `wine_barrel_01` 10.8k, `Lantern_01` 34k) are the best first candidates for a static prop
  pack later.
**HDRI picks (reference / future image-based lighting):**

Poly Haven's **1,088 HDRIs** are CC0, unclipped 16K–24K equirectangular captures (`.hdr` and `.exr`, 1K–16K tiers;
`https://api.polyhaven.com/files/<id>` → `hdri.1k.hdr.url`, e.g.
`https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/cape_hill_1k.hdr`). They are not bundled: the engine's sky, sun
arc and fog are procedural, so these are **lighting/colour references** for calibrating presets and the first place to
look if an optional HDRI/IBL mode is added (convert to 1K–2K `.hdr` or sample it for ambient/reflection probes).

| Realm / moment | Poly Haven HDRI | Lighting reference |
|---|---|---|
| Alpine Dawn | `kiara_1_dawn` | Pastel pink-purple dawn over a rocky valley; soft low key light, cool ambient fill |
| Alpine midday | `alps_field`, `golden_gate_hills` | Clear high sun, bright meadow bounce, crisp sun-star and shadows |
| Alpine / coast sunset | `cape_hill`, `kloppenheim_06` | Low sun over ocean; sunset rays breaking through partly cloudy sky over rock |
| Coastal dusk (hero) | `the_sky_is_on_fire`, `venice_sunset`, `qwantani_dusk_2_puresky` | Fiery twilight horizon; clear golden sunset; pure soft dusk sky for gradient calibration |
| Dune Sea midday | `goegap` | Hard high-contrast desert sun, warm sand bounce |
| Dune Sea golden hour | `kiara_8_sunset`, `quarry_04` | Golden sunset over ridges; soft low-contrast sunset over a sandy quarry |
| Snow Basin afternoon | `snowy_field`, `snowy_hillside` | Bright winter sun, deep blue sky, cold snow bounce |
| Snow Basin low sun | `winter_lake_01` | Frozen-lake sunrise, cool low-contrast light |
| Misty Mire dawn / day | `spruit_sunrise`, `misty_pines`, `je_gray_02` | Golden low mist over grass; misty pines; sunlit conifer forest with long shadows |
| Misty Mire night | `satara_night_no_lamps`, `rogland_clear_night` | Clear Milky Way sky, dim natural starlight and warm village-lamp accents |
| Forest / meadow | `meadow_2`, `lilienstein` | Morning meadow clearing; sunlit meadow at sunset |

For green-world ambient tinting and overcast/storm variants, pair the picks with `snow_field`, `forest_slope`,
`autumn_forest_04`, `rainforest_trail` and `dikhololo_night`; browse the full library at
<https://polyhaven.com/hdris>.

## Character pack — Quaternius CC0 (December 2026)

`retina/models/` ships **4 real textured, skinned and animated characters** and **16 shared animation clips** — all
built from four **CC0 1.0** Quaternius Standard packs (no generative AI content; attribution not required, recorded in
`retina/models/CREDITS.md`):

| Pack | Source | Used for |
|---|---|---|
| Universal Base Characters | <https://quaternius.itch.io/universal-base-characters> | Male/female heads, eyes, brows, hairstyles, skin PBR maps |
| Modular Character Outfits – Fantasy | <https://quaternius.itch.io/modular-character-outfits-fantasy> | Peasant & Ranger outfits, 3 colourways each, outfit PBR maps |
| Universal Animation Library | <https://quaternius.itch.io/universal-animation-library> | Idle, talk, walk, interact, pick-up, Yes clips |
| Universal Animation Library 2 | <https://quaternius.itch.io/universal-animation-library-2> | Fold-arms/lantern idles, harvest, chopping clips |

**Bundled output** (`scripts/build_character_pack.py` / `make models`):
- `peasant_m.glb` (606 KB), `peasant_f.glb` (825 KB), `ranger_m.glb` (1.27 MB), `ranger_f.glb` (1.15 MB) —
  each has outfit + sliced head + eyes + hair/eyebrows primitives, one 65-joint skin with inverse bind matrices,
  3 outfit colourways as glTF materials, and embedded WebP textures (1024² outfit albedo ×3, 512² normal + ORM;
  512² skin albedo/normal/ORM; 512² hair albedo + 256² normal; 128² eyes).
- `anim.glb` (335 KB) — 16 clips: `Idle_Loop`, `Idle_FoldArms_Loop`, `Idle_Lantern_Loop`, `Idle_Talking_Loop`,
  `Walk_Loop`, `Jog_Fwd_Loop`, `Sprint_Loop`, `Crouch_Idle_Loop`, `Crouch_Fwd_Loop`, `Jump_Loop`,
  `Sword_Regular_A`, `Interact`, `PickUp_Table`, `Yes`, `Farm_Harvest`, `TreeChopping_Loop` (channels pruned against
  rest pose and keyframes decimated).
- Total **≈ 4.08 MB on disk (≈ 2.33 MB gzipped)**. Format: standard glTF 2.0 with `KHR_mesh_quantization`
  (float positions, int8 normals, uint16 UVs, uint8 joints/weights) and `EXT_texture_webp`.

**Runtime** (`retina/models.js`, raw WebGL2, no 3D libraries): parses GLB JSON+BIN, accessors, skins/joints/IBMs,
embedded WebP textures and LINEAR animation clips; a CPU sampler crossfades clips and composes 65 joint matrices per
NPC, uploaded as an RGBA32F joint texture (260×N) and read with `texelFetch` in `VS_CHARACTER` (no uniform-array
limit). Near villagers (< 70 m) draw 4 skinned primitives with PBR albedo/normal/ORM, shadow-map + cloud + horizon
lighting, lamps, soft rim, per-NPC hair/skin tints and role→outfit/colourway mapping; farther villagers stay on the
instanced procedural proxy. The original procedural cast stays as the zero-file fallback; `?nomodels=1` disables the
pack, and a missing/failed fetch silently falls back.

**Licensing note:** PUBG/Krafton mummy or other tagged fan assets on Sketchfab/Meshy are not used. See
`docs/AUDIO_CHARACTERS.md` for that audit and the CC0-only rule for this pack.

**About Textures.com (`textures.com/library`)**: like GameTextures, it is a credit/subscription library. Its scans
are useful as quality references, but the licence does not allow redistributing the files inside an open-source
repo, so none are bundled here. Poly Haven, ambientCG, ShareTextures, 3DTextures and cgbookcase cover the same
categories (terrain, rock, snow, sand, plaster, stone, roofs, wood, bark, forest floor, moss, marsh mud) under CC0.
