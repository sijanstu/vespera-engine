# VESPERA ENGINE

A dual-core game engine: **Blood is the brain, the GPU is the retina**.

- **Blood organs** (`math`, `ecs`, `sim`, `physics`, `particles`, `render`) are a deterministic fixed-point simulation core.
- **`world` + `bridge`** (Blood) grow complete environments — terrain, biomes, scatter, sun/fog/climate params — and export them as typed buffers through WASM.
- **`retina`** (WebGL2) is the GPU backend: PBR direct lighting, 2048² PCF shadows, atmospheric sky with seamless procedural clouds, **planar-reflected water** with Fresnel/depth shore, **procedural detail normal mapping**, **SSAO**, **rotated Vogel-disk soft shadows**, **analytic specular IBL**, **moving cloud shadows**, **cinematic depth of field**, **ray-marched volumetric height fog**, **screen-space sun shafts**, **procedural alpha-tested foliage trees** (needle/leaf cards with translucency), a **shader-driven near-field grass field** (~20k wind-blown blades wrapped around the camera), GPU-instanced rocks, reflection-mapped water, HDR scene pass, bloom, ACES tonemapping, film grade and FXAA. **Living worlds**: Blood generates terrain-graded village sites, **procedural cottages, thatched longhouses, wells, fences, lanterns, watchtowers and a coastal lighthouse**, a spline network of **dirt roads and cobbled plazas**, **carved rivers** that fill from the water plane, wildflower meadow grass, two-ring grass LODs, silhouette-card far trees, and snow-capped roofs/foliage in winter presets; windows and lanterns glow with bloom at dusk along a full Blood-driven solar arc. Zero external assets: every texture, normal and colour is procedural. **Visibility is engineered**: conservative terrain-horizon occlusion culling (chunks + props), frustum and sub-pixel prop culling, front-to-back terrain ordering for early-Z, water-plane visibility tests that skip the reflection pass and water shading, texel-snapped shadow-map caching with caster range culling, boid compaction, and sky-pixel early-outs in SSAO/DOF/fog.
- **Full-resolution rendering by default** (100% res holds 60–120 fps on an M3 Pro Retina display across all presets and village views); adaptive resolution only steps down toward a 75% floor on slow GPUs and scales back up toward 120 fps on fast displays (shown live in the HUD as `NN% res`).
- **`studio`** is a native Blood `pkg/ui` host (fixed-step loop, 3D frame painter, built-in 5×7 vector font, showcase scene).

## Run the realistic worlds (retina)

```sh
make desktop      # dedicated Chrome/Brave GPU app window (vsynced presentation; opens a village-ready world)
```

```sh
export PATH="/opt/homebrew/opt/lld/bin:/Users/bhand/.blood/bin:$PATH"
cd ~/Documents/vespera-engine
blood check && blood test          # Blood organs + property tests
blood build bridge --target wasm32-unknown-unknown --emit cdylib -o retina/world.wasm
cd retina && python3 -m http.server 5181
# open http://localhost:5181/index.html
```

Controls: preset buttons switch worlds (Alpine Dawn, Dune Sea, Coastal Isles, Snow Basin), **Cinematic** orbit,
**Walk** (click to capture mouse, WASD + Shift + Space), **Fly** (WASD + mouse, Space/Ctrl), Time slider moves the sun,
New world changes the seed. `window.VESPERA` exposes camera/world for automation.

## Run the native Blood showcase

```sh
blood run studio.main
```
Renders through `pkg/ui` (note: Blood's canvas is capped at 128 triangles / 256 strokes per frame, so `studio`
is a stylised vector demo — `retina` is the path for realistic 3D).

## Packages

| Package | Purpose |
|---|---|
| `math` | Q8 fixed-point math, `Vec3`, SplitMix64 `Rng`, deterministic `noise2` / `fbm2` |
| `ecs` | Generational `Entity`/`Registry`, O(1) sparse-set `Storage<T>` |
| `sim` | Fixed-step `Clock`, deterministic `Bus`, `Command`/`InputState`, `Track`/`Timeline` |
| `physics` | Q8 bodies, spatial-hash broadphase, sphere/AABB/ray collision, impulse resolution |
| `particles` | SoA dense particle pool, deterministic emitters, packed render sprites |
| `render` | Q8 camera/projection, Gouraud triangle frame, procedural primitives, 5×7 vector font |
| `world` | f32 noise, terrain heightfield, biomes/presets, deterministic scatter |
| `runtime` | Live 60 Hz Blood simulation: deterministic boid flock, first-person player physics vs heightfield, sun clock, wind |
| `bridge` | WASM exports: world generation + runtime (`vespera_boids_*`, `vespera_player_step`, `vespera_sun`, `vespera_wind`) |
| `retina` | WebGL2 GPU backend: sky, PBR terrain, instanced props, water, shadows, bloom, ACES |
| `studio` | Native `pkg/ui` host + demo scene |

## Status and honest limits

This is a serious engine foundation, not a finished AAA title. It already delivers: 60-120 fps browser rendering of
~250k triangles, real-time shadowed directional sun, atmospheric sky, snow/rock/grass splat terrain, reflected water,
detail-mapped materials, cloud shadows, sun shafts, fog, instanced vegetation, day/time control and seeded worlds
generated in ~60 ms in Blood WASM on a **513²** heightfield with domain-warped crags.

To reach PUBG/Free Fire-level visual fidelity you still need the content layer on top of this architecture:
high-resolution authored textures (albedo/normal/roughness), scanned/hero assets and rigs, LOD/streaming,
animation, audio, gameplay systems and multiplayer netcode. The dual-core split is designed so each of those can
be added without touching the simulation or the renderer core.

See **`AGENTS.md`** for the AI cookbook and **`ARCHITECTURE.md`** for internals.
