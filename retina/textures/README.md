# Texture pack — Poly Haven (CC0)

These 17 PBR texture sets are from [Poly Haven](https://polyhaven.com/textures) and are licensed **CC0 1.0
Universal (public domain)**. They ship in two compact WebP sets:

- `*_diff.webp` — 1024² sRGB albedo, loaded into one `TEXTURE_2D_ARRAY` (`uAlbArr`).
- `*_mat.webp` — 512² packed material map, loaded into a second `TEXTURE_2D_ARRAY` (`uMatArr`):
  **R,G** = OpenGL tangent-space normal XY, **B** = roughness, **A** = ambient occlusion.

Total on disk is about 7.5 MB for all 34 files, and the pack loads through a small retry queue so a slow static
server never fails it. If any file is missing or `?notex=1` is passed, every shader falls back to the procedural
materials with no external files required.

| Layer | Asset | Author(s) | Source |
|---|---|---|---|
| 0 | Leafy Grass | Charlotte Baglioni | https://polyhaven.com/a/leafy_grass |
| 1 | Rock Face 03 | Dario Barresi, Rico Cilliers | https://polyhaven.com/a/rock_face_03 |
| 2 | Coast Sand 01 | Rob Tuytel | https://polyhaven.com/a/coast_sand_01 |
| 3 | Snow 02 | Rob Tuytel | https://polyhaven.com/a/snow_02 |
| 4 | Cobblestone Floor 08 | Rob Tuytel | https://polyhaven.com/a/cobblestone_floor_08 |
| 5 | Brown Mud 02 | Rob Tuytel | https://polyhaven.com/a/brown_mud_02 |
| 6 | White Plaster 02 | Rob Tuytel | https://polyhaven.com/a/white_plaster_02 |
| 7 | Stone Wall 04 | Amal Kumar | https://polyhaven.com/a/stone_wall_04 |
| 8 | Roof 09 | Rob Tuytel | https://polyhaven.com/a/roof_09 |
| 9 | Thatch Roof Angled | Rob Tuytel, Dimitrios Savva | https://polyhaven.com/a/thatch_roof_angled |
| 10 | Dark Wood | Dario Barresi, Dimitrios Savva, Rico Cilliers | https://polyhaven.com/a/dark_wood |
| 11 | Bark Brown 02 | Rob Tuytel | https://polyhaven.com/a/bark_brown_02 |
| 12 | Forest Ground 04 | Rob Tuytel, Rico Cilliers | https://polyhaven.com/a/forest_ground_04 |
| 13 | Brown Mud Leaves 01 | Rob Tuytel | https://polyhaven.com/a/brown_mud_leaves_01 |
| 14 | Mossy Rock | Rob Tuytel | https://polyhaven.com/a/mossy_rock |
| 15 | Aerial Beach 01 | Rob Tuytel | https://polyhaven.com/a/aerial_beach_01 |
| 16 | Rough Wood | Rob Tuytel | https://polyhaven.com/a/rough_wood |

Exact source URLs (diffuse, normal and ARM maps) are recorded in `_sources.json`. Rebuild the pack in parallel with
`make textures PH_SRC=/path/to/1k-jpgs` (runs `scripts/pack-textures.py` across all CPU cores). The engine blends albedo into each
preset's palette by luminance matching and feeds the packed material map into real lambert/GGX roughness, baked AO
and tangent-space normal perturbation (terrain uses a world-up approximation; props derive a tangent frame from UV
derivatives). Layer 16 (Rough Wood) drives structural timber beams/frames; layer 10 (Dark Wood) drives doors,
crates and shutters. Extra layers 12–15 drive forest floors, swamp peat, mossy rock, and desert dune sand.

See **[docs/ASSETS.md](../../docs/ASSETS.md)** for the wider list of free/CC0 asset sites and how to contribute
assets.
