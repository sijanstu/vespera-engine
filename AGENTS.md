# AI Agent Guide — VESPERA ENGINE (Duality)

Two cores:
1. **Blood organs + `world` + `bridge`** — deterministic brain: fixed-point sim, ECS, physics, particles, procedural
   terrain/biome/scatter generation, compiled to `retina/world.wasm`.
2. **`retina`** — WebGL2 GPU backend: turns the Blood world buffers into realistic PBR scenes (sky, shadows, water,
   fog, instancing, bloom, ACES). No third-party 3D libraries; official maps/worlds are generated in Blood.

To build a realistic world: add a preset in `world/presets.blood`, rebuild the WASM:
```sh
blood build bridge --target wasm32-unknown-unknown --emit cdylib -o retina/world.wasm
cd retina && python3 -m http.server 5181   # open index.html
```
The older pure-Blood native `studio` (macOS `pkg/ui` window, Gouraud canvas) remains for tools/HUDs; remember its
canvas budget is 128 triangles / 256 strokes per frame, so it is for stylised/vector scenes, not realistic 3D.

Key ABI (`bridge/api.blood`, `bridge/runtime_api.blood`):
- `vespera_grid_size() -> u64` (513)
- `vespera_preset_count() -> u64` (5: Alpine Dawn, Dune Sea, Coastal Isles, Snow Basin, Misty Mire)
- `vespera_world_generate(seed: u64, preset: i64, mut heights: [f32], mut inst: [f32], max_inst: u64) -> u64`
  — writes 513² heights and `count × 8` f32 instance words `(x, y, z, scale, rotY, kind, variation, pad)`
  (`kind`: 0 conifer, 1 broadleaf, 2 rock, 3 boulder, 4 grass tuft, 7 house, 8 hall, 9 watchtower, 10 well,
  11 fence, 12 lantern, 13 crates, 14 lighthouse, 15 bush, 20 dead snag, 22 swamp willow, 24 reeds, 25 lily pads,
  26 ferns, 27 fallen log, 28 lush static grass tussock; 5/6 and 16–19/21/23 are renderer-only LOD or material ids). JS passes
  u64/i64 as BigInt, slice as `(ptr, len)`.
- `vespera_sites(preset: i64, seed: u64, mut out: [f32]) -> u64` — writes 3 settlement records
  `(x, z, pad_height, pad_radius)` chosen on terrain-graded gentle lowland; the renderer builds roads/cobbles
  and walk colliders from them. `height_at` includes carved rivers and flattened pads.
- `vespera_height_at(x: f32, z: f32, seed: u64, preset: i64) -> f32`
- `vespera_preset_info(preset: i64, mut out: [f32]) -> u64` — 35 floats: size, water, snowLine, rockSlope,
  sunElev, sunAzim, sunIntensity, sunRGB, fogDensity, fogHeight, clouds, grassRGB, rockRGB, sandRGB, snowRGB,
  waterRGB, treeRGB, treeDensity, rockDensity, grassDensity, island.
- `vespera_boids_init(preset: i64, seed: u64, mut out: [f32], n: u64) -> u64` — 8 f32 per boid
  (`x, y, z, vx, vy, vz, phase, kind`).
- `vespera_boids_step(preset, seed, mut boids: [f32], n, dt: f32, time_s: f32, wind_x: f32, wind_z: f32) -> u64`
- `vespera_player_step(preset, seed, mut state: [f32], input: [f32]) -> u64` — state `x, y, z, vy, on_ground`;
  input `forward, strafe, jump, sprint, yaw, dt`.
- `vespera_sun(preset, seed, hour: f32, mut out: [f32]) -> u64` — elevation/azimuth degrees.
- `vespera_wind(preset, seed, time_s: f32, mut out: [f32]) -> u64` — wind x/z.
- `vespera_game_init(mut state: [f32]) -> u64` — resets the 32-word gameplay state (`hp=100`, `alive=1`, empty bag).
- `vespera_game_nodes(preset, seed, mut out: [f32], max_nodes) -> u64` — writes `n × 6` node words
  `(x, y, z, kind, variant, site)`; 8 herb clumps per settlement (24 max) around each plaza well.
- `vespera_game_enemies_init(preset, seed, mut out: [f32], max_n) -> u64` — writes `n × 12` enemy words
  `(x, y, z, yaw, hp, max_hp, alive, hurt_timer, attack_cd, anim_phase, respawn_timer, variant)`; 5 slimes per site (15).
- `vespera_game_step(preset, seed, mut state, mut enemies, n, dt, px, pz) -> i64` — fixed-tick timers, slime
  AI/chase/leash/attacks, player death/respawn. Returns bitmask `1 damaged, 2 died, 4 respawned`.
- `vespera_game_attack(mut state, mut enemies, n, px, pz, yaw) -> i64` — melee cone (`0.42 s` cd, `3 m`, `34` dmg,
  `60 HP` slimes, `0.22 s` hit flash, `24 s` respawn). Returns bitmask `1 hit, 2 killed, 4 ember looted, 8 cooldown`.
- `vespera_game_gather(node_id: u64, mut state) -> i64` — `1` gathered, `2` + quest complete, `8` bag full, `9` taken.
- `vespera_game_select(slot: u64, mut state) -> i64`, `vespera_game_use(mut state) -> i64` — bag selection and item use.
- `vespera_game_interact(kind: u64, site: u64, mut state) -> i64` — `0` crate (`10/11/12`), `1` well (`20/21`),
  `2` hall board (`30/31`). State layout is documented at the top of `gameplay/gameplay.blood`; state words 22–30 are
  the sound-event ring (word 22 = sequence, words 23..30 = 8 cue slots) drained by `retina/audio.js`.
- `vespera_audio_samples(cue: u64, variant: u64, mut out: [f32]) -> u64` — renders a 48 kHz mono cue (`1..26`) from
  `audio/audio.blood` into `out`; returns sample count. `vespera_audio_ambience(kind: u64, variant: u64, mut out: [f32])`
  fills a seamless 8 s loop (kind 0 wind, 1 modal pad/music, 2 night/mire; variant = realm 0..4). Needs
  `(AMB_SECONDS + 0.5) * 48000 = 408000` f32 scratch. `vespera_audio_voice(role: u64, variant: u64, mut out: [f32])`
  renders a formant gibberish bark for role 0..5.
- `vespera_fx_init(mut fx: [f32], max_slots) -> u64`, `vespera_fx_burst(preset, seed, mut fx, x, y, z, dx, dz, kind, power) -> u64`,
  `vespera_fx_step(preset, seed, mut fx, dt) -> u64` — 10 words/slot `(x, y, z, vx, vy, vz, age, life, size, kind)`;
  up to 160 slots. `kind` 0 = sword hit (8 droplets), 1 = kill/cleanse (20 droplets + 3 puddles); droplets become
  ground stains on terrain impact.
- `vespera_npc_init(preset, seed, mut out, max_n) -> u64`, `vespera_npc_step(preset, seed, mut npcs, n, dt, px, pz, player_alive: u64) -> u64`,
  `vespera_npc_talk(index, quest_stage, mut npcs, n) -> u64` — 18 villagers, 16 words each `(x, y, z, yaw, role, variant,
  site, clock, state, line_id, talk_timer, talk_count, gesture, gesture_timer, greet_cooldown, reserved)`. `state` 0 talk /
  1 stroll / 2 attentive; `gesture` 0 none / 1 greet wave / 2 talk. Near players trigger one 1.6 s wave (7 s cooldown) and
  villagers back out to 2.6 m personal space. `talk` returns `line_id + 1` (line = `role * 8 + slot`).

Local dev on this Mac may use every core: `JOBS ?= sysctl -n hw.ncpu`, `make dev-check` runs check → WASM build →
test + lint in parallel (never run concurrent Blood builds: its incremental cache is single-owner), and
`scripts/pack-textures.py` (via `make textures PH_SRC=...`) encodes the texture pack in parallel.
Keep interactive GPU benchmarking to one foreground tab (`?res=1&gpu=1`) so background browsers do not skew it.

Runtime model: Blood owns the simulation at 60 Hz (worldgen, flock, player physics, sun/wind, gameplay layer:
interaction, inventory, bounty quests, slime AI/combat, villagers/dialogue timers, ichor FX, and PCM audio synthesis +
sound events); `retina` only uploads the live WASM buffers to the GPU (instanced birds, player camera, 24 herb + 15
slime + 18 villager + droplet/stain dynamic gameplay buckets) and paints the DOM HUD / plays Web Audio. Runtime cost is
typically 0.5–1.6 ms/tick including the 140 boids, 15 slimes, 18 villagers and FX on an M3. Sun follows a full solar
arc (elevation + rotating azimuth) across the 4h–21h slider. Terrain renders as 16×16 chunks with 3 index LODs
(stride 1/2/4) and per-frame frustum + horizon culling; props use per-kind far LODs, draw distances, sub-pixel culling
and shadow-caster flags.

Debug hook: `window.VESPERA = { cam, world, heightAt, setTime, occlusion(on), freeze(on), stats(), sun(), player(),
teleport(x, z, yaw?), boids(), game(), audio(), wardrobe(), setSkin(i) }`; `game()` returns `{ state, enemies, nodes,
npcs, fx, target }` (copies), `audio()` returns the Web Audio engine debug state and `wardrobe()` / `setSkin(i)` expose
the selected first-person outfit/blade skin (0 Wayfarer, 1 Ember Warden, 2 Frostwatch, 3 Gilded Hall).
`occlusion(false)` / `?noocc` disables horizon culling, `freeze(true)` pauses sim + shader time for exact A/B frame
diffs, and the HUD reports `N culled` (chunks + props removed by frustum/horizon/sub-pixel tests) and draw calls.

Renderer visibility stack (keep these when adding geometry):
- Frustum-cull per pass (`sphereVisible`); the main view also runs conservative terrain-horizon occlusion culling
  (`updateHorizon`/`occludedChunk`/`occludedProp`) — any new occluder system must stay conservative (never cull a
  silhouette that could peek out).
- Skip whole passes when they cannot contribute: water-plane frustum test skips reflection + water, texel-snapped
  shadow map is cached and only re-rendered when light transform/sun changes, casters outside the shadow box drop.
- Sub-pixel props (<0.35 px), off-frustum boids, high-altitude/above-horizon grass, and sky pixels in SSAO/DOF/fog
  are skipped. Terrain chunks draw front-to-back inside each LOD for early-Z and hysteresis avoids LOD flicker.
- Visual quality: textures are generated at startup (1024² terrain patterns, 1024² leaf/needle + 3-variant lush grass
  atlas, 512² detail/cloud/fern/sparse grass-clump/wetland/bird/puff/glow, 256×512 tree impostors); optional CC0 Poly
  Haven arrays (`retina/assets.js`: 1K albedo + packed 512² normal/roughness/AO, `?notex=1` disables) add
  photographic surface detail; prop materials use `bumpNormal()` plus real material maps.
- Grass is world-fixed (no camera-following ring/blade passes — they popped in and were removed). Kind 28 (`material
  30`) are lush static tussocks around settlements (950/480/320 tries, max radius 30/26/24 m, `maxDist` 52 m)
  sampling `grassTuftTex` on unit 14; kind 4 are cheap sparse stroke clumps (`maxDist` 125 m) sampling
  `grassClumpTex` on unit 8. Keep the lush atlas out of wide-area props; `?nograss=1` skips both.
- Foliage: leaf cards are double-sided with bent normals (`vLeafN`), crown-depth AO and proximity light bounce;
  canopy geometry uses 13 clusters × 3 planes (broadleaf and swamp willow). Birds use a feathered wing atlas (unit 1
  on the bird pass) and per-species formation rings in `runtime/boids.blood`.
- Sky: `skyFog()` (no sun disk/corona) is for ALL fog/aerial perspective; only sky pixels/reflections use
  `skyColor()`. Cloud sampling azimuth scales must stay integers (2×, 5×) to keep the equirect wrap seamless.
- Grass/fern scatter is skipped when `snow_line < 80`; static tussocks are world-fixed, so never reintroduce a
  camera-locked grass grid. Tree/canopy summaries: 10-tier ×4-card conifers, 13×3 broadleaf & swamp willows.
- Proximity scatter: in `world/scatter.blood`, accepted trees are in emit order `[tree_start, tree_end)`; snags,
  ferns, logs and rocks compare squared distances against those ranges. Keep new scatter kinds in that chain.
- FX: `buildFxVAOs` derives chimney smoke (kinds 7/8) and lantern/lighthouse glow (12/14) from instances; drawn with
  alpha blend (smoke) and additive blend (glow) before water, depth test on, no depth write. Fireflies were removed.
- Material UVs: building/wood/stone/plaster/roof/thatch use `projUV(vLocal, vLocalN, scale)` (local-space per-facet
  projection; `vLocalN` is passed from VS_PROPS) — never revert material texture sampling to raw face `vUv`, which
  stretches one 0..1 tile across walls/beams and makes wood/walls blurry. Bark wraps cylindrically; layout details
  (door bands, shutter slats, windows, roof rows) still use `vUv`. Layer 10 is Dark Wood (doors/crates/shutters);
  layer 16 is Rough Wood (structural timber beams/frames, material 6). Keep their luminance means (0.043 / 0.129) in
  sync if the wood sets change.
- Gameplay props: kind 29 (material 31, herb cards) and kind 30 (material 32, bramble slime blob + ember-eye vertices
  with `uv.x = 1`). They live in two dynamic buckets appended to `scene.props` with `shadow: false`; `syncGameplayProps()`
  rebuilds their 7-word instance arrays each frame from Blood state (`iParams.z` = hit flash read as `vAux` for slime).
  Never put gameplay enemies into the static `world.instances` buffer or enable shadows on them (would invalidate the
  cached shadow pass). HUD is inside `.hud` and shown only when `body[data-mode="walk"]`; keep `?notex=1` working
  (gameplay materials are fully procedural). Slime scale/bob and herb geometry must stay small/natural (herbs ~0.3–0.4 m,
  not oversized blossom cards). Interaction priority: hall board overrides nearby well-ring herbs when within 3.85 m;
  villagers share the nearest-target prompt within 3 m (label `Talk to <role>`).
- Villagers / droplets / stains are dynamic buckets kinds 31/32/33 with materials 33/34/35 and `shadow:false`.
  Material 33 encodes `(part + 10 * limb)` in `aUv.x` and the costume mask in `aUv.y`; limbs are 0 torso, 1/2 thighs,
  3/4 upper arms, 5 head, 6/7 forearms, 8/9 shins+boots, 10 cloak, 11 tunic/robe hem. VS_PROPS hides mismatched costumes,
  poses the hierarchical rig before yaw rotation, and passes the part code in `vAux`; `vVar` packs
  `role + 8*variant + 16*gesture + 64*state + 0.45*gestureAmount` (decode with `floor(vVar+0.5)` and the fractional
  part). FS_PROPS selects role palettes from `role = mod(floor(vVar+0.5), 8)` and `variant` and adds a skin rim. Do not
  let materials 32–35 enter the foliage `leaf` branch (it stops at 31.5). Stains use `vUv` radial coords; droplets are
  origin-centred beads. Ichor FX comes only from Blood `fx.burst`; never mutate `fxPtr` from JS.
- Skinned character pack: `retina/models.js` loads `retina/models/*.glb` (Quaternius CC0 glTF 2.0, quantized +
  WebP, 65 joints) into VAOs/textures and samples LINEAR clips on the CPU (`CharacterInstance`). `renderer.js`
  maps role/variant to `peasant_m/f` or `ranger_m/f` + 3 colourways in `npcLook()`, picks clips in `npcClip()`, packs
  joint matrices into `charJointTex` (RGBA32F 260×24) and draws `progCharacter` for near NPCs (< 70 m); far NPCs stay
  in the instanced procedural bucket. Row 0 is reserved for the third-person player avatar (`PLAYER_LOOKS` mapped from
  the Wardrobe skin). `?nomodels=1` must keep the procedural cast; never touch the cached static shadow
  map for characters. `VESPERA.models()` exposes loaded rows for browser checks.
- Combat game: `gameplay/gameplay.blood` is combat-only (waves of 8 raiders, combo attack, guard, death/respawn,
  sound ring); `ENEMY_WORDS = 24` and `GAME_ENEMY_WORDS` in `renderer.js` must stay in sync. Raider visuals are
  skinned characters from the enemy buffer (`charNear`), with clips Death01/Hit_Chest/Hit_Knockback/Sword_* and a
  hand-joint-skinned sword VAO. Do not reintroduce herbs, items, villagers, prompts or slots into the game loop. The
  iOS wrapper lives in `ios/VesperaRealms` (XcodeGen; `web/` is synced at build time; landscape only).
- Front ends & quality: `play.html` (`data-experience="game"`) is the actual game (lobby, First steps tutorial, compact
  HUD, pause menu, landscape-only touch); `demo.html` is the showcase bar HUD used for demos/regression checks. Both
  share `renderer.js`; keep `window.VESPERA.experience()` returning `game`/`demo`, and keep demo IDs working. `QCFG`
  tiers (`?q=high|med|low|auto`; touch/iOS default `low`) control shadow size, reflection/AO/bloom, draw distances,
  DPR cap and adaptive resolution. Never hard-code DPR 1.75 or SHADOW_SIZE again; always go through `QCFG`.
- Controls & person views: Walk defaults to `viewMode = 'tpp'` (third-person shoulder camera `resolveTppCamera`, wall/
  terrain collision; viewmodel only drawn when `effectiveView() === 'fpp'`). `viewMode` persists in
  `localStorage` `vespera.view.v1`; `V`, `#viewBtn`, `#btnView` toggle it. Desktop mapping: WASD, mouse look
  (pointer lock or drag), LMB fire (hold auto-swings), RMB aim, Space jump, Shift sprint, C crouch, F/E interact,
  R item, 1–3/Q/wheel slots. Touch (`body[data-touch="on"]`, `?touch=1|0`): `#joy` joystick (edge = sprint),
  canvas drag look, `#btnFire/#btnJump/#btnCrouch/#btnAim/#btnUse/#btnItem/#btnView`, tappable slots/prompt. Blood
  `runtime/player.blood` input words: forward, strafe, jump, sprint, yaw, dt, crouch, pad; state[5] = crouch. Collider
  `top` values are absolute world Y (not relative heights) — keep them that way for TPP/fly collision. `VESPERA.view()`
  / `controls()` / `setView()` expose state for browser checks.
- Viewmodel & contact shadows: `buildViewmodelMesh()` is one static merged VAO drawn after FXAA in Walk mode
  (`progViewmodel`), with part ids 0 sleeve, 1 glove, 2 blade, 3 guard, 4 rune, 5 trim; `uHoriz` shrinks the horizontal
  offset on narrow screens. Contact shadows use one instanced quad batch (`progContact`, `CONTACT_MAX 56`) drawn after
  props with alpha blend + depthMask(false), fed by `contactTmp` in `syncGameplayProps`; never re-render the cached
  shadow map for dynamic characters. HUD overlays (`nameplates`, `mob-bars`, `float-layer`, `kill-flash`) are pooled,
  throttled to ~12.5 Hz by `refreshOverlays()`, transform-only, and projected through a cached camera basis.
- Audio: `retina/audio.js` is an ES module created after WASM init (`AudioEngine`, Web Audio gain buses sfx/ambience/
  music/voice + compressor, `StereoPanner` spatialisation, `localStorage` settings). One-shots and voice barks are
  rendered on demand via `vespera_audio_*` and cached as `AudioBuffer`s; ambience loops render once on first gesture
  (3 × 8 s PCM, ~64 ms) and are crossfaded to the preset/night scene via `audio.setScene`. Blood only appends cue ids
  to gameplay state words 22..30; `pumpGameEvents()` drains them. Keep `?noaudio=1` silent (no AudioContext) and never
  let audio block the fixed 60 Hz tick. Sound settings live in `play.html` (`#settingsPanel`, `#settingsBtn`, sliders
  `setMaster/setSfx/setAmbience/setMusic/setVoice`, `setSubtitles`, `setMuted`); the Wardrobe panel (`#wardrobePanel`,
  `#wardrobeBtn`, `.skin-card[data-skin]`, `localStorage` key `vespera.wardrobe.v1`) switches the first-person
  outfit/blade skin and `body[data-skin]` slash tint; panels are mutually exclusive, `M` toggles mute, `Escape` closes
  both. HUD bottom overlays use CSS `--bar-h` from `layoutHud()` (called on resize, fonts, and setMode hint changes) so
  they stay clear of the wrapping control bar.
- Post DOF: cinematic uses aperture 0.22 / maxBlur 5; walk uses 0.012 / 1.2 and fly 0.045 / 1.8 so inspection stays sharp;
  the first-open `landing` vista uses 0.05 / 1.8 focused on the village.
- First-open landing: `landing = true` starts Alpine Dawn at `LANDING_HOUR = 10.4` with a terrain-anchored low vista
  around site 0 (gentle drift) and crisp DOF; `setMode`, preset click and New world clear `landing`. `rebuildScene`
  sets `sunTime = landing ? LANDING_HOUR : 7.2` **before** `updateAtmosphere()` — keep that order.
- Safety: `resolveCamera` keeps fly/cine/walk cameras above terrain/water and out of building/tree/rock colliders;
  `pickWalkSpawn` picks a clear plaza spot; player collision is resolved in the fixed step and written back to WASM.
- Lighting: `terrainHorizon` marches the heightmap toward the sun (4 steps, skips above ~21° sun elevation, early-out
  when blocked) so far ridges shade valleys; keep any new sun-lit shader in sync. Shadow focus is quantized to 8 m
  cells (12 m cinematic) so the cached shadow pass survives small camera moves — preserve that quantization.
- Runtime caches: horizon map rebuilds only after moving >1.5 m horizontally or >1 m vertically (`horizonValid`,
  `horizonEye`); invalidated in `rebuildScene`. Tree LOD switches: conifer 125 m, broadleaf 110 m, swamp willow 90 m.
  Hero media: `docs/media/hero-island-sun.gif` (animated 800×500, 9 fps, 36 frames), `.mp4` (1600×1000 H.264),
  `.webp` poster; regenerated from the Coastal Isles island camera with time sweeping 18.1h → 20.05h.
- Water: opacity ramps with depth (opaque past ~0.85 m), water writes depth for AO/DOF/fog, the reflection pass
  clips below-water geometry and only samples a fresh reflection (`uReflOn`), and seabed chunks deeper than 1 m
  are culled. Never let submerged terrain geometry show through deep water.
- Presentation: never disable browser vsync/frame pacing in launchers (tears/partial frames on macOS), avoid
  `backdrop-filter` over the live canvas, and keep the canvas backing store fixed (FXAA upscales internal targets).
- Website: `retina/index.html` is **generated by Blood** from `site/app/main.blood` using the pinned
  `anomalyco/blood-web` checkout in `site/.blood-web` (fetched by `site/build.sh`, ignored by git). Never hand-edit
  `retina/index.html`; edit `site/app/main.blood` and run `make site` (writes `retina/index.html` + `retina/assets/`).
  `retina/guides/*.html`, `changelog.html`, `site.css`, `fluid.js`, `media/` and `play.html` are static source files
  still deployed from `retina/`. The landing uses blood-web Tier 1 ops (`client_tab`, `client_copy`) and a standalone
  WebGL2 blood-ink canvas (`fluid.js`); guides keep `site.js`. Root `blood check` does not include the nested `site/`
  workspace, but `make site` and the Pages workflow do — run `make site` after landing changes. Design system mirrors
  blood-lang.org: `#0a0a0a` ground with ink grain, `#dc1f3a` red accent, self-hosted IBM Plex Mono + Anton
  (`retina/media/fonts/`, OFL), stamped `.stamp` highlights, 260px rail + wide stage bands, flat hairline rows/tables
  (no rounded cards), underlined red tabs, striped crimson perf bars and a centered masthead hero behind the WebGL2
  blood-ink canvas.


## Blood rules (learn these first)

- No `let mut`: `let` is mutable. Shadow with `let s = s` to make an owned parameter locally mutable.
- No `String`, no format strings: use `str` and `"${x}"`; integer math only in simulation.
- Passing `mut x` at a call site means the callee writes to `x`; `move x` transfers ownership.
- A function returning a `mut` parameter must take it as `move` instead (e.g. `fn f(move p: Pool) -> Pool`).
- `std.Vec.replace`, `remove`, `pop`, `take` fail `{ std.NotFound }` — handle with `?? fallback` or `try/catch`.
- Hashes and SplitMix64 need `@overflow(wrap)` on the `fn`; checked arithmetic traps by default.
- Doc comments `///` must sit directly on the item (no blank line between).
- Arrays/Vecs: `for x in vec` borrows, `for x in mut vec` edits in place, `let owned = std.mem.take(mut v)` then `for x in move owned` drains.
- `blood check`, `blood test`, `blood lint` after every change; `blood map --sig 'pkg.*'` lists exact signatures.

## API cookbook

### 1. Deterministic fixed-step loop
```blood
pub struct State { pub clock: sim.Clock, pub bus: sim.Bus, ... }
let steps = sim.Clock.advance(mut s.clock, dt_ms)
for _ in 0..steps {
    sim.Bus.tick(mut s.bus, s.clock.tick)
    // update physics, particles, game rules; emit sim.Event { kind, a, b, c, entity }
}
ui.Cmds.after(mut cmds, std.time.millis(16i64), Msg.Tick { dt_ms: 16u64 })
```

### 2. Entities and components
```blood
let r = ecs.Registry.new()
let e = ecs.Registry.create(mut r)                 // generational handle
let mut pos = ecs.Storage.new<Pos>()               // Pos is a plain struct
ecs.Storage.attach(mut pos, e, Pos { x: 0i64, y: 0i64 })
ecs.Storage.with(mut pos, e, { mut p => p.x = p.x + 256i64 })
ecs.Storage.detach(mut pos, e)                     // Option<Pos>, O(1) swap-remove
ecs.Registry.destroy(mut r, e)                     // stale `e` never matches a recycled slot
```

### 3. 2D or 3D physics
```blood
let mut g = physics.Grid.new(20_000i64)            // Q8 cell size (~78 units)
let b = physics.Body { id: 1u64, pos: math.Vec3.from_int(0,0,0),
                       vel: math.Vec3.zero(), radius: 256i64, inv_mass: math.ONE, flags: 0u32 }
let moved = physics.integrate(b, math.Vec3.of(0i64, 0i64, -math.ONE), 254i64)  // gravity, drag
let hits = physics.broadphase(20_000i64, bodies)  // Vec<Contact>
let (a2, b2) = physics.resolve(a, b, contact, math.ONE, math.ONE)  // restitution, mass_scale
let hit = physics.ray_sphere(origin, unit_dir, center, radius, max_dist)  // Option<i64> Q8 distance
```

### 4. Particles (thousands, one dense SoA pool)
```blood
let mut p = particles.Pool.new(4096u64, seed)
let e = particles.Emitter.new(51_200i64, 640i64, 130i64, 2200u64, 1024i64, 0x7ce0e0u32)
// rate & speed in Q8: 256 = 1 particle/sec, 1 Q8 unit/tick
let (e2, p2) = particles.Emitter.emit(e, move p, origin, math.Vec3.of(0i64, 0i64, math.ONE), 16u64)
particles.Pool.step(mut p2, 16u64, gravity, 252i64)
let sprites = particles.Pool.pack(p2)             // Vec<Sprite> { pos, size_fp, alpha_fp, color }
```

### 5. 3D scene + cinematic camera
```blood
let cam = render.Camera.look_at(pos, target, 55i64)   // fov degrees, near 32, far 1_000_000 Q8
let f = render.Frame.new(1280.0, 720.0, 0x05070eu32)
let light = math.Vec3.of(100i64, -140i64, 220i64)
render.Frame.grid3(mut f, cam, z, extent, step, 0x344b80u32, 0.35)
render.Frame.box3(mut f, cam, center, half, 0x4f64a6u32, light, 1.0)   // backface-culled
render.Frame.crystal(mut f, cam, center, radius, height, 6u64, phase, 0x9db4ffu32, light, 1.0)
render.Frame.ring3(mut f, cam, center, radius, 32u64, phase, 0x7ce0e0u32, 2.0, 0.8)
render.Frame.sort(mut f)                          // painter's order, farthest first
studio.paint_frame(mut ctx, f)                    // or consume f.tris / f.lines in your own painter
```
Animate any integer channel with `sim.Track`: `add(mut t, at_ms, value, smooth)` + `sample(t, ms)`.
Trigger story beats with `sim.Timeline.fire(mut tl, from_ms, to_ms, mut bus)`.

## Host / input pattern (`ui.app.run`)

```blood
@derive(Copy, Eq) pub enum Msg { Tick { dt_ms: u64 } Toggle Quit }
fn draw(s: State, mut v: ui.View<Msg>) {
    v.key(ui.KeyIn.Space, ui.Mods {}, Msg.Toggle)
    v.canvas("scene", ui.Size { w: 1280.0, h: 720.0 }, { mut c, t => /* paint_background + paint_frame */ })
    let st = v.style(ui.Style.plain().with_font(ui.Font.sized(12.0, ui.FACE_MEDIUM)).with_color(studio.rgb(0xc8d4f4u32, 1.0)))
    v.text("hud", "score ${s.score}", st)
}
fn on(mut s: State, move msg: Msg, mut cmds: ui.Cmds<Msg>) { /* step + Cmds.after */ }
pub fn main() -> u8 { provide { ui.WindowHost } { ui.app.run("My Game", 1280.0, 760.0, initial(), draw, on) } }
```

## Recipes for new games

- **2D arcade**: use `math.from_int` for screen-like Q8 units, `physics.Body` with z = 0, `physics.Grid`,
  `sim.Clock(60)` and `sim.InputState`; draw with `render.Frame.tri3` (z = 0) or `ui.canvas` lines/rings directly.
- **3D action / shooter**: `render.Camera` + `Frame.{box3,crystal,ring3}` for world; `physics.ray_sphere` for hitscan;
  `particles.Pool` for muzzle flash, sparks and smoke; `sim.Bus` for damage events; `sim.Track` for kill-cam.
- **Cinematic / movie**: script `sim.Timeline` cues + `sim.Track` camera keyframes; interpolate camera position
  and `target` per frame in `camera()`; fire events on cue ticks.
- **Procedural world**: `math.Rng.new(seed)` + `math.noise2` / `math.fbm2` for terrain, spawn tables and palettes.

## Verification checklist

```sh
blood check && blood test && blood lint
blood run studio.main   # visually verify the scene
```
Add `*_tests.blood` beside any new module using `verify.property(seed:, trials:) { mut t => ... }` to prove
invariants (bounds, conservation, determinism), and keep simulation math integer-only.
