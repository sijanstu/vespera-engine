# Texture pack — Poly Haven (CC0)

These 12 texture sets are from [Poly Haven](https://polyhaven.com/textures) and are licensed **CC0 1.0
Universal (public domain)**. Each source set's 1K diffuse/albedo map is downsampled to 512² WebP (804 KB total)
so the whole pack loads in one sRGB `TEXTURE_2D_ARRAY` without hurting frame rate.

| Layer | Asset | Author(s) | Source |
|---|---|---|---|
| 0 | Leafy Grass | Charlotte Baglioni | https://polyhaven.com/a/leafy_grass |
| 1 | Rock Face | Greg Zaal, Dario Barresi | https://polyhaven.com/a/rock_face |
| 2 | Coast Sand 01 | Rob Tuytel | https://polyhaven.com/a/coast_sand_01 |
| 3 | Snow 02 | Rob Tuytel | https://polyhaven.com/a/snow_02 |
| 4 | Cobblestone Floor 08 | Rob Tuytel | https://polyhaven.com/a/cobblestone_floor_08 |
| 5 | Brown Mud 02 | Rob Tuytel | https://polyhaven.com/a/brown_mud_02 |
| 6 | Clay Plaster | Amal Kumar | https://polyhaven.com/a/clay_plaster |
| 7 | Byzantine Stone Wall | Dimitrios Savva | https://polyhaven.com/a/byzantine_stone_wall |
| 8 | Clay Roof Tiles 02 | Amal Kumar | https://polyhaven.com/a/clay_roof_tiles_02 |
| 9 | Thatch Roof Angled | Rob Tuytel, Dimitrios Savva | https://polyhaven.com/a/thatch_roof_angled |
| 10 | Dark Planks | Rob Tuytel | https://polyhaven.com/a/dark_planks |
| 11 | Bark Brown 01 | Rob Tuytel | https://polyhaven.com/a/bark_brown_01 |

Exact source URLs (diffuse, normal and ARM maps) are recorded in `_sources.json`. The engine loads the diffuse maps
into one WebGL2 `TEXTURE_2D_ARRAY` and blends them with the procedural materials and bump maps; if the pack is
missing or `?notex=1` is passed, every shader falls back to the fully procedural look with no external files
required. Normal/roughness detail remains procedural (derivative bump maps and authored roughness) to keep the
shader light at 60+fps.

See **[docs/ASSETS.md](../docs/ASSETS.md)** for the wider list of free/CC0 asset sites and how to contribute assets.
