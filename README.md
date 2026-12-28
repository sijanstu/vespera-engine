<div align="center">

# VESPERA ENGINE

### A dual-core game engine — **Blood is the brain, the GPU is the retina.**

**Deterministic Blood simulation compiled to WebAssembly · WebGL2 PBR renderer · procedural worlds + CC0 PBR texture pack**

[![Blood](https://img.shields.io/badge/Blood-0.0.25-ff5a3c?style=for-the-badge&logo=rust&logoColor=white)](#blood-is-the-brain)
[![WebGL2](https://img.shields.io/badge/WebGL2-PBR%20Retina-38bdf8?style=for-the-badge&logo=webgl2&logoColor=white)](#retina-is-the-retina)
[![Tests](https://img.shields.io/badge/tests-37%20passing-3fb950?style=for-the-badge&logo=checkmarx&logoColor=white)](#testing)
[![Assets](https://img.shields.io/badge/textures-CC0%20Poly%20Haven-f59e0b?style=for-the-badge)](#assets--credits)
[![FPS](https://img.shields.io/badge/100%25%20res-60--120%20fps-8b5cf6?style=for-the-badge)](#performance)
[![License](https://img.shields.io/badge/license-MIT-9ca3af?style=for-the-badge)](LICENSE)

<img src="docs/media/hero-dusk.webp" alt="VESPERA Realms — alpine village at dusk with lit windows, chimney smoke and lantern glow" width="100%" />

*Real-time capture from the live engine — Alpine Dawn plaza at dusk, 100% resolution.*

</div>

---

**VESPERA** is a complete, original, from-scratch game engine experiment. Its simulation core is written in
Blood (a deterministic systems language) and compiled to WebAssembly; its renderer is a raw
WebGL2 pipeline with no third-party 3D libraries. The Blood side grows worlds, carves rivers, grades village pads,
scatters forests and settlements, runs physics/flocking/sun/wind at a fixed 60 Hz, and streams typed buffers straight
to the GPU. The GPU side paints them with PBR lighting, shadows, atmospheric skies, reflections, volumetric fog,
cinematic post-processing and an engineered visibility stack.

**Geometry, worlds and details are generated procedurally** — every tree, house, roof, chimney, cloud, drop of water,
snowflake and star is built by code at startup. A **CC0 PBR texture pack** from
[Poly Haven](https://polyhaven.com) (16 sets: 1024² albedo WebPs plus packed 512² normal/roughness/AO WebPs, ~7 MB)
layers real photographic surface detail, roughness, AO and normal maps over the procedural materials via two WebGL2
`TEXTURE_2D_ARRAY`s, and falls back seamlessly to the fully procedural look when absent (`?notex=1`). See
**[docs/ASSETS.md](docs/ASSETS.md)** for the curated list of CC0 asset sites we recommend.

---

## Tour

<div align="center">

<img src="docs/media/tour.gif" alt="Guided tour: dusk village, midday alpine valley, snow basin, dune hamlet with birds, Misty Mire pool with lily pads and reeds, mire village at dusk with fireflies, and the coast at sunset" width="560" />

*Guided tour — dusk plaza, midday alpine valley, Snow Basin, Dune Sea, Misty Mire by day and dusk, and the coast at sunset. Rendered live in the engine.*

</div>

## Screenshots

<table>
<tr>
<td width="50%"><img src="docs/media/alpine-village.webp" alt="Alpine village at midday with limewash cottages, clean framed windows and shutters, cobbled plaza and a thatched longhouse" /></td>
<td width="50%"><img src="docs/media/snow-village.webp" alt="Snow Basin village with snow-capped roofs, frosted pines and birds wheeling in a cloud-dotted sky" /></td>
</tr>
<tr>
<td><img src="docs/media/coastal-lighthouse.webp" alt="Coastal Isles outpost with a stone lighthouse, plaza, pines and the open sea behind" /></td>
<td><img src="docs/media/dune-village.webp" alt="Dune Sea hamlet with adobe walls, terracotta roofs, sunlit grass and a mixed flock of birds overhead" /></td>
</tr>
<tr>
<td><img src="docs/media/misty-mire.webp" alt="Misty Mire swamp pool: dark green water, reflections, lily pads, cattails, buttressed swamp trees and morning mist" /></td>
<td><img src="docs/media/misty-mire-dusk.webp" alt="Misty Mire village at dusk with glowing windows, campfire-like firefly lights drifting between mossy trunks and low fog" /></td>
</tr>
<tr>
<td><img src="docs/media/alpine-island.webp" alt="Cinematic orbit of Alpine Dawn showing the island, snow peak, forests and mirrored sea reflection" /></td>
<td><img src="docs/media/coast-sunset.webp" alt="Sunset over the coast with a warm halo, purple-to-peach sky, calm sea and swifts, gulls and raptors soaring over the ridge" /></td>
</tr>
<tr>
<td><img src="docs/media/hud-stats.webp" alt="In-engine HUD over the dusk village showing frame rate, resolution scale, triangle and draw-call counts and Blood tick time" /></td>
<td><img src="docs/media/hero-dusk.webp" alt="Alpine village at dusk with lit windows, lantern glow and birds against a violet sky" /></td>
</tr>
</table>

---

## What makes it different

- **Two languages, two cores.** Blood owns simulation, world generation and gameplay truth; WebGL2 owns only
  presentation. Same seed → byte-identical world, layout and physics on every run.
- **Worlds with places, not just terrain.** Every preset generates three terrain-graded settlements: a main village,
  a hamlet and an outpost with a watchtower or coastal lighthouse — connected by curved dirt lanes and cobbled plazas.
- **Rivers you can trace to the sea.** Carved meandering channels cut lowland valleys below the water plane, filled
  naturally by the water surface and edged with pebbled banks.
- **Living light.** A full Blood-driven solar arc moves the sun from warm dawn through high noon to dusk. At dusk
  windows glow behind linen curtains, lanterns warm up and the two nearest lamps cast real point light onto cobbles,
  plaster and timber, while soft-capped bloom and halos stay rich without blowing out the frame.
- **Engineered visibility.** Horizon-map occlusion culling, per-kind far LODs, sub-pixel and distance culling,
  front-to-back early-Z ordering, shadow-map caching and pass skipping keep the scene light at 100% resolution.
- **Procedural core + real PBR material maps.** Startup generates 1024² terrain pattern maps, seamless cloud density,
  foliage cards, tree impostors, grass clump cards, wetland atlas, smoke sprites and bump maps in code; **16 CC0 Poly
  Haven sets** load as 1024² albedo layers plus packed 512² normal/roughness/AO maps that drive real shading, with a
  seamless procedural fallback (`?notex=1`) and zero visual dependency on them.
- **Biomes with character.** A Blood forest-density field carves dense woods against open meadows and plains; the fifth
  realm, **Misty Mire**, floods lowlands into peat pools dotted with lily pads, cattail beds, dead snags and swollen
  swamp willows under low mist and drifting fireflies.
- **Grounded camera & player.** Oriented-box and cylinder colliders keep walkers out of houses, fences, trunks, rocks
  and lamps; the fly camera lands on roofs or slides around walls instead of clipping inside them, and no camera mode
  can drop below terrain or water.
- **Sun that respects mountains.** A heightfield horizon marcher shades terrain, props and grass toward the sun, so
  low dawn/dusk light no longer leaks through distant ridges outside the local shadow map.

---

## Worlds

| Preset | Character | What you will see |
|---|---|---|
| **Alpine Dawn** | Golden-hour mountain valley | Snow peak, conifer forests, mossy ridges, a lake, carved river and three hillside/lowland villages |
| **Dune Sea** | Wind-carved desert coast | Sand ripples, sandstone crags, olive/broadleaf trees, adobe cottages with terracotta roofs |
| **Coastal Isles** | Lush island archipelago | Bright beaches, dense mixed forest, river, dirt roads, watchtower hamlets and a **coastal lighthouse** |
| **Snow Basin** | Frozen mountain basin | Snow-capped roofs, frosted pines, packed-snow lanes, cold mist and a watchtower outpost |
| **Misty Mire** | Flooded lowland swamp | Peat-dark pools with reflections, lily pads and cattails, buttressed swamp willows, dead snags, morning mist and fireflies at dusk |

Every world is seeded — press **New world** in the HUD for a fresh island, settlement layout, road network and forest.

---

## Feature tour

### World generation (Blood → WASM)
- **513² heightfield** with domain-warped ridged crags, lakes, island/rim falloff, **carved rivers**, swamp shelf/pool
  shaping (`marsh`) and graded **settlement pads** (all folded into one pure `height_at`).
- **Terrain-aware site selection** picks three gentle lowland sites per seed with a deterministic search and
  best-candidate reserve.
- **Scatter** emits settlements first — timber cottages, thatched longhouses, wells, fence runs, lantern posts,
  crate stacks, watchtowers and coastal lighthouses — then clusters conifer/broadleaf/bush forests by a forest-density
  field so dense woods alternate with open meadows and plains. Forest floors get fern clumps, fallen logs and dead
  snags; **Misty Mire** adds ~700 swamp willows plus cattail beds, lily pads and snags; rocks, boulders and grass
  tufts fill the rest, keeping pads and future road corridors clear.
- **Road mask** (513² RGBA) is built from the Blood sites in JS: terrain-cost-routed lanes between villages, short
  lanes toward the shore, and cobbled village plazas.
- **Live runtime** (fixed 60 Hz): 140-bird three-species flocking around the main village, first-person player
  physics against the heightfield, solar arc and wind; all streamed to the GPU every frame.

### Rendering (retina — raw WebGL2)
- **Terrain**: 1024² tileable meadow/rock pattern maps + 512² detail map at multiple scales, **16 CC0 Poly Haven
  albedo layers (1K) and packed normal/roughness/AO maps (512²)** luminance-matched into each preset palette, with
  extra forest-floor, mossy-rock and swamp-peat overlays; triplanar cliff grain, sand wind ripples, snow glints, wet
  pebble banks, irregular Voronoi cobblestones, dirt lanes, road-aware snow and per-vertex splatting (grass / stratified
  rock / sand / snow) with PBR lighting and real roughness/AO.
- **Villages**: fully procedural geometry and materials — rough **White Plaster** limewash with soft trowel mottling
  and damp stains, irregular stone masonry with moss, timber framing with knots, staggered beveled roof shingles,
  layered thatch, plank doors with iron bands and studs, framed two-tier windows with linen curtains, slatted shutters
  hung clear of the joinery, chimneys; **real normal maps + roughness/AO** combined with procedural bump mapping;
  desert adobe tinting; snow caps in winter; emissive windows and lanterns at dusk. Buildings switch to box/gable far
  LODs beyond ~135 m.
- **Nature & biomes**: 10-tier conifers built from 30 crossed needle-bough cards, branching broadleaf crowns with 24
  leaf-spray cards, buttressed **swamp willows** with drooping olive sprays, dead snags, fern undergrowth, fallen mossy
  logs, cattail/reeds and lily pads with a water-lily flower; smooth noise-displaced boulders/rocks; **silhouette-card
  tree impostors** past ~150–200 m; **two-ring grass** (dense 96² multi-row blades with wildflowers + cheaper 88² far
  ring) and scattered hillside grass clumps. Dunes use the 1K Dense Sand set; winter worlds get frosted trees, snow
  caps and sparkle.
- **Water**: multi-wave normals, Fresnel sky reflection, GGX sun glint + twinkling sparkle layer, layered shoreline
  foam, depth-based opacity (clear shallows → opaque deep), water depth writes, **clipped, softened planar
  reflections** that fade to analytic sky with distance.
- **Sky & atmosphere**: corrected zenith-to-horizon gradient, sun disk with a tight warm corona, an equirectangular
  cloud dome (360° seamless wrap, no planar projection pinch or flat zenith), sparse puffy clouds with shaded cores
  and sunlit edges sampled from a seamless 512² multi-channel density texture, moving cloud shadows, height fog with
  Henyey-Greenstein scattering, and sun shafts gated by real depth occlusion.
- **Post**: depth-of-field bokeh, volumetric height fog, half-res SSAO, energy-clamped soft-capped bloom chain, ACES
  filmic tonemap, cool-shadow/warm-highlight grade, vignette, subtle film grain, 2-tap crispness unsharp and FXAA.
- **Effects**: wispy **chimney smoke** eroded by noise, additive **lantern/lighthouse halos** and drifting, pulsing
  **fireflies** over marsh pools at dusk, a mixed Blood flock of **swifts, gulls and soaring raptors** with
  glide/flutter wing cycles, per-card **leaf flutter** and sway on foliage (main + shadow passes), wind on grass and
  reeds, wildflower variation, drifting clouds and moving water reflections.
- **Physics & camera safety**: fixed 60 Hz Blood heightfield movement with sprint and jump, plus oriented-box
  building/fence/log and cylinder tree/rock/lamp collision resolved inside the fixed step and written back to the
  Blood player state. Spawn picks a clear plaza spot every visit. The fly camera uses a collision sphere that slides
  around buildings and trunks and lands on roofs; cinematic and walk cameras are clamped above terrain and water, so
  the view never ends up inside a wall, trunk, roof or the ground.
- **Stability**: LOD hysteresis, shared shader clock, WebGL context-loss recovery, debounced window resize, fixed
  canvas backing store with FXAA upscale, one free `?gpu=1` GPU timer and `?res=1` full-resolution pin. The desktop
  launcher keeps browser vsync on (disabling it causes partial-frame tears on macOS).

### Visibility & performance engineering
| Technique | What it saves |
|---|---|
| **Conservative terrain-horizon occlusion culling** (64-bin horizon map from radial heightfield rings) | Culls 400–800 hidden chunks + props; ~50% of triangles in ridge views; verified pixel-identical vs culling off |
| **Frustum culling** per pass + **front-to-back** ordering inside each terrain LOD | Draws only what is in view; early-Z rejects hidden terrain fragments |
| **Per-kind prop metadata** (cull bounds, far-LOD mesh + distance, hard draw distance, shadow flag) | Trees → silhouette cards at 200 m, buildings → box/gable LOD at 135 m, small props dropped at 115–165 m |
| **Sub-pixel prop culling** (<0.35 px footprint) | Removes tiny distant instances with no visible effect |
| **Water-plane frustum test** | Skips water shading and the planar reflection pass entirely when water is out of view |
| **Seabed chunk culling + reflection clipping** | Skips fully submerged chunks and keeps underwater geometry out of reflections |
| **Shadow-map caching + caster range** | Skips the depth pass when the light matrix and sun are unchanged; drops far/non-casting props |
| **Sky-pixel early-outs** in SSAO / DOF / fog | Skips expensive loops on empty sky |
| **Two-ring grass LOD + horizon/road culling** | Dense blades only near the camera, cheap quads further out, nothing on roads, plazas, snow or water |
| **Boid compaction** | Uploads and draws only on-screen birds |
| **Adaptive resolution (safety net)** | Internal targets scale 100% → 75% floor only on genuinely slow GPUs; canvas never resizes |

**Measured on an M3 Pro (Retina 1622×1889, 100% resolution, single tab):**

| View | FPS | Triangles | Draw calls | Culled |
|---|---|---|---|---|
| Cinematic orbit (Alpine Dawn) | **120** | 69k | 21 | 415 |
| Alpine village (midday) | **98** | 112k | 29 | 79 |
| Alpine village (dusk + lamps) | **89** | 112k | 30 | 79 |
| Misty Mire (midday, textured) | **106** | 100k | 45 | 38 |
| Misty Mire (dusk + fireflies + lamps) | **60** | 100k | 44 | 38 |

All five presets hold 60+ fps at 100% resolution (measured on a quiet 120 Hz Retina display, vsync-capped at 120 fps);
the Blood runtime tick stays around **0.1–0.2 ms** with 6,029 props in Misty Mire.

---

## Architecture

```text
┌───────────────────────────── BLOOD (brain, compiled to WASM) ─────────────────────────────┐
│  math → ecs → sim → physics → particles → render   (deterministic organs, property-tested) │
│                                                                                            │
│  world:  f32 noise → heightfield → rivers → village pads → scatter → presets               │
│  runtime: 60 Hz flock + player physics + solar arc + wind                                  │
│  bridge:  @export world_generate / height_at / preset_info / sites / boids / player / sun  │
└───────────────────────────────────────────┬────────────────────────────────────────────────┘
                                            │ typed buffers in WASM linear memory
┌───────────────────────────────────────────▼────────────────────────────────────────────────┐
│  retina (GPU backend, WebGL2)                                                              │
│  world.wasm → heightfield mesh + terrain LODs + instanced props + roads + FX + preset      │
│  shadow depth → planar reflection → HDR scene (sky, terrain, props, grass, FX, water)      │
│  → SSAO → bloom → composite (DOF, volumetric fog, shafts, grade) → FXAA → canvas           │
└────────────────────────────────────────────────────────────────────────────────────────────┘
```

Why two cores? Blood's own `pkg/ui` canvas rasteriser is capped at 128 triangles / 256 strokes per frame — ideal
for the native `studio` vector host, physically impossible for realistic 3D. Letting Blood own simulation and world
truth while WebGL2 paints gives full GPU capability with deterministic, testable gameplay logic.

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for internals and **[AGENTS.md](AGENTS.md)** for the AI/contributor cookbook.

---

## Packages

| Package | Language | Purpose |
|---|---|---|
| `math` | Blood | Q8 fixed-point math, `Vec3`, SplitMix64 `Rng`, deterministic noise / fbm |
| `ecs` | Blood | Generational `Entity`/`Registry`, O(1) sparse-set `Storage<T>` |
| `sim` | Blood | Fixed-step `Clock`, deterministic event `Bus`, commands, input, timelines |
| `physics` | Blood | Q8 bodies, spatial-hash broadphase, sphere/AABB/ray collision, impulses |
| `particles` | Blood | SoA dense particle pool, deterministic emitters, packed sprites |
| `render` | Blood | Q8 camera/projection, Gouraud frame, primitives, 5×7 vector font |
| `world` | Blood | Terrain, rivers, settlement sites, presets, scatter, biomes |
| `runtime` | Blood | Live 60 Hz flocking, player physics, solar arc, wind |
| `bridge` | Blood | WASM exports for world + runtime |
| `retina` | WebGL2 / JS | GPU backend: terrain, props, water, sky, FX, post, HUD |
| `studio` | Blood | Native `pkg/ui` host + vector showcase scene |

---

## Quick start

```sh
# 1. Blood toolchain (requires the Blood compiler on PATH)
export PATH="/opt/homebrew/opt/lld/bin:$HOME/.blood/bin:$PATH"

# 2. Build the WASM brain and verify the organs
blood check && blood test && blood lint
blood build bridge --target wasm32-unknown-unknown --emit cdylib -o retina/world.wasm

# 3. Play — or simply run `make desktop` for a vsynced Chrome/Brave app window
cd retina && python3 -m http.server 5181
# open http://localhost:5181/index.html
```

```sh
make desktop   # dedicated GPU app window; opens straight into a village-ready world
make check test lint world
make run-studio   # native Blood pkg/ui vector showcase
```

### Controls
- **Presets** — Alpine Dawn · Dune Sea · Coastal Isles · Snow Basin
- **Cinematic** — automatic orbit camera with focus-pull DOF
- **Walk** — spawns on the village plaza; click to capture mouse, `WASD` + `Shift` + `Space`
- **Fly** — free camera, `WASD` + `Space` / `Ctrl`, `Shift` boost
- **Time** — drag the sun across the day (4h–21h solar arc)
- **New world** — reseed terrain, settlements, roads and forests
- Debug: `?res=1` pin 100%, `?gpu=1` GPU timer, `?noocclusion`, `?nocull`, `?nowater`, `?noreflect`, `?nograss`, `?noao`
- Console: `window.VESPERA` exposes camera/world/heightAt/freeze/occlusion helpers

---

## Blood is the brain

The simulation core is ordinary Blood (not a custom runtime): fixed-point Q8 math and integer hashing in
`math`/`sim`/`physics`/`ecs` it is property-tested (`37` tests), and the world/runtime code is compiled by the
standard Blood compiler to a WebAssembly cdylib. The bridge exposes bounds-checked slices so the backend cannot read
or write out of range.

```blood
@export("vespera_sites")
pub fn sites(preset_id: i64, seed: u64, mut out: [f32]) -> u64 { ... }
```

## Testing

```sh
make check   # blood check
make test    # 37 tests — math, ECS, sim, physics, particles, render, world property tests, runtime
make lint    # 0 findings
```

## Assets & credits

- **Texture pack**: 16 CC0 materials from [Poly Haven](https://polyhaven.com) — Leafy Grass, Rock Face, Coast Sand 01,
  Snow 02, Cobblestone Floor 08, Brown Mud 02, White Plaster Rough 01, Byzantine Stone Wall, Clay Roof Tiles 02, Thatch
  Roof Angled, Dark Planks, Bark Brown 01, Forest Ground 04, Brown Mud Leaves 01, Mossy Rock, Dense Sand. Ships as
  1024² albedo WebPs plus packed 512² normal/roughness/AO WebPs (~7 MB total). Authors and source URLs:
  [`retina/textures/README.md`](retina/textures/README.md).
- **Full asset-source guide**: [`docs/ASSETS.md`](docs/ASSETS.md) — where to get more CC0 PBR textures, models,
  HUD/audio assets (Poly Haven, ambientCG, ShareTextures, 3DTextures, OpenGameArt, Kenney, Quaternius, Freesound…)
  and the licensing rules for contributing them. Paid libraries such as **GameTextures.com** and
  **Textures.com/library** are quality references only and cannot be redistributed in an open-source repo — use the
  CC0 equivalents above.
- Everything else (geometry, shaders, textures generated at startup, HUD, audio-free FX) is original MIT code.

## Status & honest limits

This is a serious, complete engine foundation and a genuinely playable world showcase — not a finished AAA title.
It already delivers deterministic procedural worlds, clustered forests and plains, a full swamp realm, villages,
roads, rivers, snow, deserts, wildflowers, a solar day cycle, horizon-accurate low sun, dusk lighting, water
reflections, fireflies, effects and 60–120 fps at full resolution.
The art direction is **stylised-realistic procedural with real CC0 PBR materials**: trees, rocks, buildings, birds and
props are still original generated geometry and painted sprites, so it is not photoreal AAA. Reaching that last mile
needs hero meshes, 4K texture sets, rigged characters, animation, audio, gameplay systems and netcode — the dual-core
split is designed so each can be added without touching the simulation or renderer core.

## Roadmap
- [ ] Cascaded sun shadows + screen-space global illumination / reflections for buildings
- [ ] Character controller with skeletal animation (Blood-driven)
- [x] PBR material maps for terrain and buildings + heightfield horizon sun shadows
- [x] Forest/plains clustering, Misty Mire swamp realm, understory props and fireflies
- [ ] Weather system (rain, wet surfaces, snow accumulation over time)
- [ ] Gameplay layer: interaction, inventory, quests, combat prototype
- [ ] Headless deterministic replay + netcode transport

## Contributing

Issues and PRs are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Keep the dual-core rule: simulation truth lives
in Blood, presentation in `retina`; third-party binary assets must be CC0/CC-BY, documented in `docs/ASSETS.md`, and
optional (the `?notex=1` procedural path must always work).

## License

MIT © VESPERA Engine contributors — see [LICENSE](LICENSE).

<div align="center">

**If you find this interesting, a ⭐ helps more people discover it.**

</div>
