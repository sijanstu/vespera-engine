# Architecture — VESPERA // DUALITY

## The split

```
┌───────────────────────────── BLOOD (brain, compiled to WASM) ─────────────────────────────┐
│  math → ecs → sim → physics → particles → render   (deterministic organs, property-tested) │
│                                                                                            │
│  world:  f32 noise → terrain heightfield → splat rules → deterministic scatter → presets   │
│  bridge: @export vespera_world_generate / vespera_height_at / vespera_preset_info          │
└───────────────────────────────────────────┬────────────────────────────────────────────────┘
                                            │ typed buffers in WASM linear memory
┌───────────────────────────────────────────▼────────────────────────────────────────────────┐
│  retina (GPU backend, WebGL2)                                                              │
│  world.wasm → heightfield mesh + heightmap texture + instanced props + preset descriptor   │
│  shadow depth pass (2048² PCF) → HDR scene pass (sky, PBR terrain, instanced props, water) │
│  → bloom chain → ACES composite → canvas                                                   │
└────────────────────────────────────────────────────────────────────────────────────────────┘
```

Why two cores:
- Blood's own `pkg/ui` canvas rasteriser is capped at **128 triangles / 256 strokes per frame** (`CTX_TRIS`,
  `CTX_STROKES`). That is perfect for tools, HUDs and stylised vector scenes (`studio`), and physically impossible
  for realistic 3D.
- The browser exposes **WebGL2 on Metal** (verified in this environment: ANGLE Metal, Apple GPU, float render
  targets, 16K textures). Letting Blood own the world and the GPU paint it gives full real-time graphics
  capability while keeping simulation, world generation and gameplay deterministic and testable in Blood.

## Determinism boundary

- Simulation (`math`, `ecs`, `sim`, `physics`, `particles`): integer Q8 fixed point, seeded RNG, fixed 60 Hz ticks.
  Replays are byte-identical.
- World generation (`world`): deterministic f32 noise on the integer hash from `math`; a seed fully defines terrain
  and every scattered prop. No external files or random state.
- Presentation (`render`, `retina`): floating point, screen space, resolution-dependent. Never feeds back into
  simulation.

## World pipeline (Blood)

1. **Preset** (`world/presets.blood`): size, island factor, base/mountain amplitudes and frequencies, lake carve,
   water/snow lines, slope threshold, sun elevation/azimuth/intensity/colour, fog density/height, cloud cover,
   five material colours + tree colour, scatter densities.
2. **Height** `height_at(p, x, z)`: rolling fbm floor + ridged mountain mask + medium/fine detail + lake carve +
   island/rim falloff to ocean.
3. **Scatter** (`world/scatter.blood`): deterministic SplitMix streams per category (conifer/bush, rock/boulder,
   grass tuft) filtered by height, slope and biome rules; each instance is 8 f32 words: x, y, z, scale, rotY, kind,
   variation, pad.
4. **Bridge** (`bridge/api.blood`): writes the 257×257 heightfield and instance buffer into JS-owned memory
   (bounds-checked Blood slices), returns the instance count; preset info written as 35 f32 words.

## Retina renderer (WebGL2)

- **Sky**: analytic gradient + sun disk/halo + clouds sampled from a seamless 256² procedural cloud-density
  texture (tileable lattice noise baked at startup, replacing per-pixel fbm); shared `skyColor()` also colours fog
  and water reflections so terrain/sea blend seamlessly into the horizon.
- **Terrain**: 512×512 grid mesh from a 513² Blood heightfield with domain-warped ridged crags, splat by
  height/slope/noise into grass / stratified rock / sand / snow, soil patches, three-scale detail normal/albedo
  mapping (stronger near the camera), wet shoreline darkening, slope cavity AO, PBR sun + hemisphere ambient.
- **Vegetation**: conifer and broadleaf trees are alpha-tested foliage cards using canvas-generated drooping-bough
  needle textures and clumped leaf textures with backlit translucency, wind sway and leafy shadows; near-field grass is a 19,600-instance shader
  field of curved, tapered four-row blades with wind bending, wrapped around the camera, sampling the heightmap,
  shadow map and cloud shadows.
- **Props**: GPU-instanced conifers, broadleaf bushes, faceted rocks/boulders, wind-swept grass tufts; per-instance
  rotation/scale/variation, snow settling on upward faces above the snow line.
- **Shadows**: 2048² directional depth map snapped to texels with a rotated 10-tap Vogel-disk PCF (smooth
  penumbra, no blocker-search shimmer); grass uses a single-tap shadow test.
- **Ambient occlusion**: half-res depth-reconstructed **SSAO** (8-sample hemisphere, world-space radius,
  spiral-rotated noise) blurred and multiplied into the composite for grounded contact shading.
- **Water**: animated multi-wave normals, Fresnel sky reflection, GGX sun glint, heightmap-driven depth colour,
  shoreline foam, fog blend to horizon, spans the horizon.
- **Planar reflections**: the scene is re-rendered from a camera mirrored across the water plane into a quarter-res
  target; water samples it projectively, distorted by the wave normal, fading to analytic sky reflection at the edges.
- **Materials**: 512² tileable pattern maps (meadow with clumps/soil/strands; fractured rock with cracks and
  strata; packed as albedo pattern + normal + occlusion) are sampled at two world scales on terrain and rocks,
  combined with a procedural detail normal map, triplanar-style rock mapping and wet-shoreline handling.
  Cloud shadows project the sky's cloud noise onto the ground.
- **Post**: depth-of-field bokeh from the depth buffer (5-tap, cinematic focus pull), 5-step ray-marched
  volumetric height fog with Henyey-Greenstein sun scattering, half-res bright pass + separable Gaussian bloom
  chain, 5-tap radial sun-shaft march toward the sun's screen position, ACES filmic tonemap, cool-shadow /
  warm-highlight grade with contrast S-curve and saturation, vignette, film grain, then an FXAA 3.11 pass cleans
  edges and upscales the internal render target to the fixed-size canvas.
- **Terrain LOD**: the 512×512 heightfield is split into 16×16 chunks; three index slices per chunk (vertex stride 1/2/4)
  live in one element buffer bound to one VAO, selected by camera distance, with frustum-plane culling and downward
  skirts on every chunk LOD to seal seams; skirt vertices carry the surface height attribute and normal of the top
  edge so they never show a colour/splat seam from far away. Visible slices are submitted with `WEBGL_multi_draw`
  (≤3 draws per pass). Near-field grass is skipped when the camera is more than 14 m above ground.
- **Prop batching**: props are grouped per kind; each pass compacts frustum-visible instances (with far LOD cards past
  240 m) into dynamic instance buffers, so all vegetation/rocks cost about six instanced draws per pass.
- **Live Blood runtime**: each frame calls into WASM for the boid flock (140 birds streamed to an instanced GPU buffer),
  player physics (Walk mode camera), sun elevation/azimuth and wind. The runtime tick is ~0.1 ms on an M3 Pro.
- **Visibility & culling**: a conservative terrain-horizon occlusion test (64-bin angular horizon built from
  radial heightfield rings; a chunk/prop is culled only when the minimum horizon across its whole azimuth span
  clears its highest point with a safety margin, using occluders strictly closer than its near edge) removes
  hidden terrain chunks and props — typical ridge views cull 400–600 items and ~50% of triangles with
  pixel-identical output. Frustum culling per pass, sub-pixel prop culling (<0.35 px screen footprint), front-to-back
  ordering inside each terrain LOD for early-Z, water-plane frustum testing that skips the planar-reflection pass
  and water shading when water is out of view, texel-snapped shadow-map caching (the depth pass is skipped when the
  light matrix and sun are unchanged, and casters beyond the shadow box are dropped), boid compaction to visible
  instances, grass skipped when the camera is high or looking above the horizon, and sky-pixel early-outs in SSAO,
  depth of field and volumetric fog.
- **Stability & frame pacing**: world-cell-anchored grass randomness (no shimmer when walking), static volumetric
  dither (no fog flicker), seamless tileable cloud/pattern textures (wrapped lattice noise, no repeat seams),
  LOD hysteresis bands on terrain chunks (no threshold flicker), one shared shader time per frame, WebGL
  context-loss recovery, debounced resize during window drags (no per-frame target reallocation), adaptive
  resolution scales only the internal render targets (the canvas backing store stays fixed and FXAA upscales, so
  no compositor resize tears), 1.5 s cooldown + hysteresis, 100% resolution by default with a 75% floor only for
  genuinely slow GPUs, anisotropic filtering on ground textures, opt-in GPU timer (`?gpu=1`), `?res=1` to pin full
  resolution. The launcher keeps browser vsync/frame pacing on (forcing `--disable-gpu-vsync` /
  `--disable-frame-rate-limit` on macOS shows partial composited frames), and the HUD avoids `backdrop-filter`
  blur over the live canvas.
- **Performance**: 60–120 fps at 100% resolution (1622×1889 Retina) on an M3 Pro; cinematic ~10 ms GPU/frame,
  ridge views 60k–100k triangles and 6–14 draw calls after culling; fixed 60 Hz Blood runtime with render
  interpolation keeps movement identical on 60 and 120 Hz displays.

## Extending

- **New world**: add a `Preset` branch in `world/presets.blood`; nothing in `retina` changes.
- **New prop kind**: add geometry in `retina/renderer.js` `buildPropGeos()` and scatter rules in `world/scatter.blood`.
- **Gameplay**: add a Blood package that imports `math/ecs/sim/physics`, compile with the bridge, export a
  `vespera_tick(input)` entry; the retina loop calls it in the fixed-step accumulator.
- **Author art pipeline**: replace procedural shader details with sampled albedo/normal/roughness maps fed as
  textures — the PBR lighting model already consumes roughness and normal.
