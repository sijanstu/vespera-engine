# Architecture — VESPERA // DUALITY

## The split

```
┌───────────────────────────── BLOOD (brain, compiled to WASM) ─────────────────────────────┐
│  math → ecs → sim → physics → particles → render   (deterministic organs, property-tested) │
│                                                                                            │
│  world:  f32 noise → terrain heightfield → splat rules → deterministic scatter → presets   │
│  runtime: boids + player physics + sun/wind · gameplay: interaction/inventory/quests/combat │
│  bridge: @export world / runtime / gameplay typed buffers (state, nodes, enemies, actions)  │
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
- Gameplay (`gameplay`): fixed 60 Hz deterministic rules over flat f32 state/enemy/node buffers — harvest masks,
  inventory, bounty stages, melee cone hits, slime chase/leash/attack cooldowns, player damage/death/respawn timers.
  Same inputs + dt sequence produce identical state, enemy positions and quest progress on every run.
- Presentation (`render`, `retina`): floating point, screen space, resolution-dependent. Never feeds back into
  simulation.

## World pipeline (Blood)

1. **Preset** (`world/presets.blood`): five realms — Alpine Dawn, Dune Sea, Coastal Isles, Snow Basin and Misty Mire.
   Fields: size, island factor, base/mountain amplitudes and frequencies, lake carve, water/snow lines, slope
   threshold, sun elevation/azimuth/intensity/colour, fog density/height, cloud cover, five material colours + tree
   colour, scatter densities, `marsh` strength, river parameters and three terrain-graded settlement sites (chosen
   once per seed on gentle lowland ground with a deterministic candidate search and best-candidate reserve; stored in
   the preset as `sx/sz/sh`).
2. **Height** `height_at(p, x, z)`: rolling fbm floor + ridged mountain mask + medium/fine detail + lake carve +
   island/rim falloff to ocean + **swamp shelf shaping** (`marsh` floods lowlands into shallow pools separated by
   mossy hummocks) + **carved meandering river channels** (lowland/valley floors cut below the water plane so the
   global water surface fills a winding river) + **flattened village pads** blended over 20 m so buildings sit level
   on a graded terrace.
3. **Scatter** (`world/scatter.blood`): settlements first (main village, hamlet, outpost: houses, longhouse/hall,
   well, lantern posts, fence runs, crates, and a watchtower or coastal lighthouse), then deterministic SplitMix
   streams:
   - **Trees/bushes** are accepted against a fractal forest-density field so dense woods alternate with open
     meadows and plains (desert favours broadleaf/olive, temperate/alpine conifers, Misty Mire swamp willows).
   - **Proximity scattering**: every accepted tree is kept in the emit order; each candidate is rejected if its squared
     distance to any earlier tree is below `(1.75 + 0.48*(scale+prevScale))²` (smaller for bushes). Snags, ferns,
     logs and rocks apply the same proximity test against trees, snags, ferns/logs and earlier rocks, so root flares,
     trunks and boulders never intersect.
   - **Understory**: dead snags, fern clumps and fallen mossy logs cluster in forests; Misty Mire adds cattail beds
     along wet margins and floating lily pads on shallow pools.
   - Rocks, boulders and lightweight grass tufts fill the rest, all excluded from village pads and road corridors.
   - **Static lush grass** (kind 28): 950 / 480 / 320 tries on rings around the main village, hamlet and outpost
     (max radius 30 / 26 / 24 m), rejected under water/snow and inside the plaza; ferns and grass are skipped in Snow
     Basin (`snow_line < 80`) so winter villages stay clean.
   Each instance is 8 f32 words: x, y, z, scale, rotY, kind, variation, pad. Kinds: 0 conifer, 1 broadleaf, 2 rock,
   3 boulder, 4 grass tuft, 5/6 far tree LODs (runtime-only), 7 house, 8 hall, 9 watchtower, 10 well, 11 fence,
   12 lantern, 13 crates, 14 lighthouse, 15 bush, 20 dead snag, 22 swamp willow, 24 reeds/cattails, 25 lily pads,
   26 ferns, 27 fallen log; 16–19/21/23 are runtime-only LOD or material ids.
4. **Bridge** (`bridge/api.blood`): writes the 513² heightfield and instance buffer into JS-owned memory
   (bounds-checked Blood slices), returns the instance count; preset info written as 35 f32 words; `vespera_sites`
   returns the three `(x, z, pad_height, pad_radius)` site records.

## Gameplay pipeline (Blood → HUD/props)

- **Package** `gameplay/` (added to the workspace and bridge deps): pure functions over bounds-checked slices, no
  wall-clock or DOM access. Exports in `bridge/gameplay_api.blood`:
  `vespera_game_init`, `vespera_game_nodes`, `vespera_game_enemies_init`, `vespera_game_step`, `vespera_game_attack`,
  `vespera_game_gather`, `vespera_game_select`, `vespera_game_use`, `vespera_game_interact`.
- **State** (`STATE_WORDS` 32 f32): `hp, max_hp, selected_slot, attack_cd, hurt_flash, swing, alive, respawn_timer,
  herb_count, tonic_count, ember_count, quest_index (0 herbs/1 slimes/2 well/3 done), quest_progress, quest_loop, kills,
  herbs_total, crates_opened, wells_used, elapsed_s, harvested_mask (24 bits), crate_mask (3 bits), score, event_seq
  (word 22), then the 8-slot sound-event ring in words 23..30. Actions call one `emit()` helper; playback lives in
  `retina/audio.js`.
- **Nodes** (`NODE_WORDS` 6): 8 herb clumps per settlement (`24` total) placed in a deterministic ring around each
  plaza well (`2.55–3.4 m`), clear of houses/fences; `gather` flips the node bit, adds a Herb, advances bounty 0 and
  rewards a Tonic. **Crates** (`kind 13`) give one Tonic per site once; **wells** (`kind 10`) full-heal and turn in
  bounty 2 for `+25 max HP`; the **hall board** (`kind 8`, site 0) takes priority near the hall wall and posts a new
  bounty loop, resetting herb/crate masks while keeping upgrades/bag.
- **Enemies** (`ENEMY_WORDS` 12): 5 bramble slimes per settlement (`15` total) with deterministic home rings at
  `15.15–15.7 m` (`SLIME_HP 60`). AI: aggro inside `9.5 m` with a `22 m` leash, chase at `2.7 m/s`, stop at `1.65 m`,
  strike for `7` damage on a `1.8 s` cooldown, soft-separate from packmates and respawn `24 s` after death. Player
  melee (`attack`) has a `0.42 s` cooldown, `3.0 m` reach, facing cone (`dot > 0.15` or `<1.5 m`), `34` damage,
  knockback and `0.22 s` hit flash; kills drop a Wisp Ember.
- **Renderer integration**: `makeGameplayBucket` creates five dynamic prop buckets appended to `scene.props`:
  kind 29 herb cards (material 31: procedural serrated leaves + tiny pale blossoms), kind 30 slime blobs
  (material 32: glossy moss body + ember-eye vertices marked by `uv.x = 1`, hit-flash in `iParams.z`/`vAux`, bob and
  squash in `VS_PROPS`), kind 31 villagers (material 33: one merged sculpted humanoid carrying all six role costumes
  via a `uv.y` mask plus natural role palettes in `FS_PROPS`; hierarchical thigh/shin, upper-arm/forearm, head, cloak
  and hem poses in `VS_PROPS`, including walking gait, greeting wave and talk gestures), kind 32 ichor droplets
  (material 34: glossy crimson beads) and kind 33 ground stains (material 35: wet dark irregular puddles). `syncGameplayProps()` rewrites compact instance
  arrays each frame from Blood state (no WASM allocation, no shadow-cache invalidation since all five buckets have
  `shadow: false`). `stepSim` runs `vespera_game_step`, `vespera_npc_step`, `vespera_fx_step` and `pumpGameEvents()`
  in the fixed 60 Hz tick, gates movement while dead and respawns the player on the plaza spawn when Blood returns the
  respawn event. HUD updates are throttled to ~11 Hz; interaction/crosshair updates run per frame. `?notex=1` only
  disables the Poly Haven arrays — gameplay props are procedural and work identically.
- **Villagers, dialogue & audio** (`npc/`, `fx/`, `audio/`): 18 villagers (16 words each: position, yaw, role, variant,
  site, clock, state, line id, talk timer, talk count, gesture, gesture timer, greet cooldown, reserved) orbit plaza
  anchors, stop for a live player within 3.5 m, back out to 2.6 m personal space, trigger a timed greeting wave and
  hold a 4.6 s speech state (two-handed talk gesture) after `vespera_npc_talk`. Blood returns `line_id + 1`; `retina/npc_data.js` maps the 48
  ids to localized strings and `audio/audio.blood` renders six formant voice archetypes. `fx/` holds 160 × 10-word
  slots: melee snapshots detect real damage/kill and call `vespera_fx_burst` (8 hit droplets or 20 kill droplets + 3
  puddles); `fx.step` integrates gravity, terrain/water impact and ageing into stains. Audio: 26 cues, 3 seamless 8 s
  loops (wind, modal pad, night/mire) and voice barks rendered to 48 kHz PCM in Blood; `retina/audio.js` builds a
  Web Audio graph with sfx/ambience/music/voice buses, spatial panning, distance low-pass, cached `AudioBuffer`s,
  scene-aware loop gains, persisted settings and `?noaudio=1` hard disable.
- **HUD, Wardrobe & game-feel**: DOM/CSS overlay inside `.hud` in the shared Blood design system: quest card,
  vitality bar, 3 item slots, crosshair target/combat rings, prompt, toast, hit marker, SVG slash sweep, hurt vignette,
  death card, subtitle strip, a Sound & accessibility panel (five sliders, subtitles, mute; `M`), and a **Wardrobe**
  panel with four original first-person outfit + blade skins (Wayfarer, Ember Warden, Frostwatch, Gilded Hall;
  `localStorage` key `vespera.wardrobe.v1`; `body[data-skin]` tints the slash trail). World overlays: villager
  nameplates, damaged/near slime health bars, pooled floating damage/heal/loot text and a kill flash. `layoutHud()`
  writes the measured bar height to `--bar-h` whenever the hint or wrap changes, so overlays clear the control bar on
  mobile. Gameplay HUD shows only in Walk mode (`body[data-mode="walk"]`), no `backdrop-filter` over the canvas.
- **Combat loop**: `gameplay/gameplay.blood` owns the pure melee hunt: state words (hp, attack_cd, combo, guard,
  wave, kills, wave timer, sound ring), 24-word raider buffer (position, hp, AI state 0 patrol / 1 chase / 2 wind-up /
  3 recover / 4 stagger, variant, timers, home, hit kind, moving) and 8 raiders per wave with scaled hp/damage.
  `bridge/gameplay_api.blood` exports init/enemies_init/attack/step (step takes player yaw + guard). Renderer draws
  raiders through the skinned character pass (23 clips), third-person weapons via a hand-joint-skinned VAO + 4×1
  palette textures, and enemy health bars/nameplates. Herbs/villagers/items are no longer referenced by the game.
- **iOS app**: `ios/VesperaRealms` (XcodeGen project) wraps `retina/play.html` in a landscape-only `WKWebView`;
  `WebSchemeHandler` serves bundled files under `web/` over `app://local/` with MIME types (including wasm/glb/webp);
  a pre-build script copies only play assets (not guides/site) into the app bundle. Team `TNR236MWJP`, bundle
  `np.sijanbhandari.vesperarealms`.
- **Game vs showcase front ends**: `retina/play.html` (`body[data-experience="game"]`) is the actual game: live lobby
  with realm picker/New seed, `Enter the realm` → Walk with The First Steps tutorial, compact game HUD and a pause menu
  (`#pauseMenu`, `Esc` or pointer-lock loss). State lives in `inLobby` / `paused` / `tutorialActive`; `GAME_UI` gates
  game-only wiring (`wireGameUI`, `setMode`, `enterGame`, `returnToLobby`, `chooseRealm`, `updateLobbyUI`).
  `retina/demo.html` keeps the original showcase HUD (bar/presets/modes/fly/time) for demos and tests; both pages load
  the same `renderer.js`. Portrait touch in game mode is blocked by `#rotateGate`; the game pad is landscape-first.
- **Quality tiers**: `QUALITY`/`QCFG` select `high` (desktop: 2048 shadow, reflection, SSAO, 2-mip bloom, DPR cap 1.75),
  `med` or `low` (touch/iOS default: 1024 shadow, no planar reflection or SSAO, single-mip bloom, DPR cap 1.5, smaller
  prop/NPC distances, adaptive internal `resScale` floor 0.50 / ceiling 0.85). Override with `?q=`. `HDR_OK` falls back
  to RGBA8 targets when neither float color-buffer extension exists. `resize()` handles `resize`, `orientationchange`
  and `visualViewport` changes; iOS Safari needs the viewport-fit/viewport meta, `100dvh`, safe-area padding and
  `touchmove`/gesture guards in both pages.
- **Battle-royale controls & 1P/3P view**: Walk mode defaults to a third-person shoulder camera (`resolveTppCamera`
  marches from the player pivot to the desired shoulder position against terrain/colliders; colliders store absolute
  world `top` now, which also fixes fly-camera wall clipping). `viewMode` persists in `localStorage`
  (`vespera.view.v1`); FPP draws the arm/blade viewmodel, TPP hides it and renders the player through the same skinned
  character pass (Wardrobe → `PLAYER_LOOKS` outfit/colourway/tint + `Idle_Loop`/`Jog_Fwd_Loop`/`Sprint_Loop`/
  `Crouch_*`/`Jump_Loop`/`Sword_Regular_A`). Input is unified in `readMoveInput()` (keyboard + joystick), `applyLook()`
  (pointer lock / drag / touch look, ADS sensitivity), and `crouch`/`aimMouse`/`aimTouch`/`fireHeld`/`jumpPulse` state;
  Blood `runtime/player.blood` gets `input[6]` crouch (2.6 m/s, blocks jump) and analog magnitude, exposing crouch in
  `state[5]`. Touch controls (`wireTouchControls`) wire the joystick, Fire/Jump/Crouch/Aim/Use/Item/View buttons and
  tappable slots/prompt; `?touch=1`/`?touch=0` forces the UI; `V` toggles view on desktop.
- **Optional CC0 skinned characters**: `retina/models.js` loads `retina/models/{peasant_m,peasant_f,ranger_m,ranger_f}.glb`
  and `anim.glb` (glTF 2.0 GLB with `KHR_mesh_quantization`, `EXT_texture_webp`, embedded textures, skins/IBMs and
  16 LINEAR clips) with no 3D library. `updateCharacters()` maps Blood NPC state → role/colourway/clip, CPU-samples
  keyframes with 0.26 s crossfades, composes 65 joint matrices and packs them into an RGBA32F joint texture
  (260 × visible rows, `texelFetch` in `VS_CHARACTER`). Near NPCs (< 70 m) draw 4 PBR primitives each (albedo + normal
  + ORM, static shadow map, clouds, horizon, lamps, soft rim, per-NPC hair/skin tints); far NPCs remain on the
  instanced procedural bucket. `?nomodels=1` or a load failure keeps the procedural cast; `VESPERA.models()` reports
  pack state for tests.
- **First-person viewmodel & contact shadows**: `buildViewmodelMesh()` is a single static merged VAO (beveled blade,
  guard, gloved fingers, forearm sleeve, emissive rune) drawn once after FXAA in Walk mode through `progViewmodel` when
  `effectiveView() === 'fpp'`,
  animated by swing timer state word 5, walk bob and aspect-compensated horizontal offset (`uHoriz`). It bypasses FBO
  depth/post-processing and needs no per-frame uploads. Contact shadows are one instanced quad batch (`progContact`,
  up to 56 quads for nearby villagers/slimes/third-person player) drawn after props with alpha blending and
  `depthMask(false)`, so dynamic characters are grounded without invalidating the cached static shadow map. Overlay updates run at ~12.5 Hz, only
  touch visible elements, use transforms/opacity, cull by distance and screen bounds, and cache the projection basis.

## Retina renderer (WebGL2)

- **Sky**: analytic zenith→horizon gradient (fixed blend order), sun disk with tight warm corona, and clouds sampled
  from a seamless 512² procedural cloud-density texture (tileable lattice noise baked at startup) through an
  equirectangular sky-dome mapping: 360° wrap, no planar pinch or flat pole looking straight up. Cloud azimuth scales
  are integers (2× / 5×) so the 360° texture wrap is seamless (non-integer u offsets produced a hard vertical sky
  seam). Coverage thresholds scale with the preset's cloud value and cloud colour separates shaded cores from sunlit
  edges. `skyFog()` returns the gradient + clouds **without** the sun disk/corona and is used for all fog/aerial
  perspective; `skyColor()` adds the direct sun disk/corona (attenuated by cloud cover) only for real sky pixels and
  water reflections. This prevents a sun spot bleeding through fog onto distant mountains, snow or roofs.
- **Terrain**: 512×512 grid mesh from a 513² Blood heightfield with domain-warped ridged crags, splat by
  height/slope/noise into grass / stratified rock / sand / snow, soil patches, 1024² tileable meadow/rock pattern
  maps (clumps, strands, cracks, strata, flecks) plus a 512² six-octave detail map at multiple scales, triplanar
  cliff grain, sand wind-ripple normals, wet pebble riverbanks, snow glints, slope cavity AO, PBR sun + hemisphere
  ambient. A CC0 PBR pack (17 Poly Haven sets: 1024² albedo in one `TEXTURE_2D_ARRAY`, packed 512² normal XY /
  roughness / AO in a second; `?notex=1` disables) is luminance-matched into the palette and supplies real normal
  perturbation, roughness and baked AO. Extra layers overlay forest-floor litter, mossy rock and swamp peat; the Dune
  Sea uses the Aerial Beach 01 wind-ripple set. A 513² road/plaza mask (R = dirt lanes with pebbles, G = village cobble, generated in JS from the Blood
  sites via terrain-cost-routed splines and shore lanes) blends packed dirt, Voronoi-jittered cobblestones and packed-snow lanes into the terrain
  splat; the heightmap texture is uploaded transposed so GPU ground queries match `terrainAt` exactly.
- **Vegetation**: conifers are bark trunks with root flare plus ten tiers of four crossed needle-bough cards (40
  cards); broadleaf crowns use 13 leaf-spray clusters with three planes each (39 cards) on a sturdy tapered trunk with
  root flare and radial boughs; bushes have their own card clusters. Swamp willows add buttressed trunks and drooping
  olive canopy cards; dead snags, fallen logs, a 512² arching **fern atlas**, cattail beds and lily pads (from a
  1024×512 wetland atlas) round out the biomes. Leaf and needle atlases are 1024² painted with distinct leaves/sprays.
  Beyond the near LOD (~150–200 m) trees switch to **three crossed silhouette-card impostors** with canvas-painted
  conifer/broadleaf silhouettes (6 tris, alpha-tested). Foliage cards are double-sided with **bent canopy normals**
  computed in the vertex shader (radial around each crown), wrap sun lighting, crown-depth AO and **proximity
  scattering**: inner leaves pass extra sky fill between neighbours, while outer leaves and tips carry bright backlit
  translucency and rim light. Per-card wind flutter runs in both colour and shadow passes; winter adds a dusting.
- **Grass (world-fixed, no camera-following passes)**: grass is scattered once by Blood and rendered with ordinary
  prop buckets, so it never appears to follow the player:
  - **Lush tussocks (kind 28, material 30)**: ~1,400 static two-card trapezoid tussocks around the three settlements
    (13.6 m to 24–30 m from each site), sampling a 3-variant medium-density 1024×512 tuft atlas (variant picked per
    instance; seed heads, wildflowers), wind sway, root shading and backlit foliage lighting. `maxDist` 52 m, cleared
    from dirt/cobble lanes by the road-mask filter, skipped in Snow Basin.
  - **Hillside stroke clumps (kind 4, material 17)**: lightweight 512² sparse stroke atlas, two crossed trapezoid cards,
    low alpha coverage, `maxDist` 125 m; skipped in Snow Basin.
  The old camera-locked tuft-card ring and curved-blade shader field were removed (they visibly popped in around the
  player and the dense ring cost 20–40 ms GPU per frame). `?nograss=1` skips both grass buckets.
- **Villages & landmarks**: timber-frame cottages and thatched longhouses built from procedural geometry (stone
  plinths, plaster infill, timber posts/beams, gabled tile/thatch roofs with overhang, ridge beam and **timber
  soffit boards** under every eave, chimneys, framed doors with iron bands/studs/handles, framed windows with
  mullions and **slatted shutters**) plus wells,
  fence runs, street lanterns, crate/barrel stacks, a stone watchtower and a coastal lighthouse. Materials are
  fully procedural in the prop shader (softly mottled limewash plaster without contour-line cracks, irregular stone
  masonry with moss, timber grain and knots, staggered beveled shingles with moss, layered thatch, plank doors, iron,
  curtained leaded glass, painted shutters) with **screen-space derivative bump mapping** from procedural height
  fields plus real normal/roughness/AO samples from the packed Poly Haven material array (tangent frame derived from
  UV derivatives; Stone Wall 04 drives plinths, masonry and foundations; Rough Wood drives structural timber
  beams/frames/soffits, Dark Wood drives doors, crates and shutters),
  PBR lighting, snow caps on roofs and foliage in winter worlds, desert adobe tinting for Dune Sea,
  and warm emissive windows/lanterns at dusk. Front façades use clean layered joinery: door centred with
  jambs/lintel/step, windows spaced clear of the door, shutters hung outside the frame. The two nearest lamps
  (lanterns, lit homes or the lighthouse) feed a small point-light loop in the terrain and prop shaders at dusk. Each
  building has a far LOD (box + gable roof, ~20 tris) past ~135 m.
- **Shadows**: 2048² directional depth map snapped to texels with a rotated 10-tap Vogel-disk PCF (smooth
  penumbra, no blocker-search shimmer); grass uses a single-tap shadow test. A **heightfield horizon marcher**
  (`terrainHorizon`, 4 steps toward the sun up to ~170–185 m with early-out once fully blocked) multiplies terrain and
  prop sun visibility, so distant ridges shade valleys and villages even outside the local shadow-map frustum. It
  early-outs above ~21° sun elevation (`uSunDir.y > 0.36`), so only genuine low-sun frames pay for it. The shadow
  focus is quantized to an 8 m grid (12 m in cinematic) so the texel-snapped shadow depth pass stays cached while
  walking/turning inside a cell instead of re-rendering every frame.
- **Ambient occlusion**: half-res depth-reconstructed **SSAO** (8-sample hemisphere, world-space radius,
  spiral-rotated noise) blurred and multiplied into the composite for grounded contact shading.
- **Water**: animated multi-wave normals (sines + noise), Fresnel sky reflection, GGX sun glint with a twinkling
  sparkle layer, layered animated shoreline foam bands, shallow-water caustic tint, heightmap-driven depth colour,
  fog blend to horizon; spans the horizon. Opacity is depth-based (clear shallows under ~0.85 m,
  fully opaque deep water) and water writes depth, so submerged terrain never shows through opaque ocean and the
  composite's SSAO/DOF/volumetric fog treat the water surface as the visible surface.
- **Planar reflections**: the scene is re-rendered from a camera mirrored across the water plane into a quarter-res
  target; underwater geometry is clipped from that pass, the water samples it with a soft 3-tap vertical smear and
  stronger distance-scaled wave ripple, melts toward analytic sky reflection with distance, and falls back to the
  analytic sky when no reflection pass ran (no stale-texture reads).
- **Materials**: 512² tileable pattern maps (meadow with clumps/soil/strands; fractured rock with cracks and
  strata; packed as albedo pattern + normal + occlusion) are sampled at two world scales on terrain and rocks,
  combined with a procedural detail normal map, packed PBR normal/roughness/AO maps, triplanar-style rock mapping and
  wet-shoreline handling. Cloud shadows project the sky's cloud noise onto the ground. **Material UVs are projected
  per facet in local space** (`projUV(vLocal, vLocalN, scale)`): wood grain, limewash, scanned masonry, roof tiles
  and thatch tile at physical texel density on every wall, beam, door, crate, soffit and curved well/lighthouse
  surface; bark uses a cylindrical trunk/log wrap; face-0..1 UVs remain only for layout-driven details (window
  curtains, door bands/studs, shutter slats, roof rows). Swamp water stills its waves
  and darkens body/reflection toward peat-green.
- **Sun & time**: Blood's `sun_for` drives a full **solar arc** across the time slider (4h–21h): low warm dawn,
  high noon, low dusk with rotating azimuth (east to west), driving lighting, sky, shadows, water glint and the
  dusk lamp/window glow. Sky ambient is lifted with the horizon and sun colour so shaded plaster stays readable.
  Misty Mire uses a light, low-lying cool-blue mist (fog density 0.0017, height 9 m) and blue-gray sky palette so its
  cinematic orbit stays readable instead of turning into a flat gray washout.
- **Effects**: instanced billboard **chimney smoke** rises and drifts from every cottage/longhouse, eroded by a detail
  layer into ragged wisps lit by sun/sky and fogged; additive **lantern and lighthouse glow halos** fade in as the sun
  drops; the Blood flock mixes **swifts, gulls and soaring raptors** on separate species orbits around the main
  village, each bird holding a slot on a slowly rotating formation ring (spread across the sky instead of swarming).
  Wings are feather-textured three-segment cards (512×256 alpha atlas of secondary fans and fingered primaries, species
  tinted dark-slate/grey/warm-brown), with species glide ratios (raptors soar most, swifts flutter most), banked
  turns, clamped climb angles and tail fans. Wind sways tussocks, reeds and foliage with per-card flutter. Fireflies
  and their dotted glow were removed. Camera safety: the fly camera uses a collision sphere against oriented
  boxes/cylinders (sliding around walls/trunks or landing on roofs), walk/cinematic cameras clamp above terrain/water,
  and walk spawns are chosen clear of every collider.
- **Camera intro**: first load uses a curated late-morning (10.4h) forest-village vista orbiting the Alpine Dawn main site
  with a small breathing drift and crisp focus; any mode button, preset or reseed clears the landing flag and hands the
  camera to the normal Cinematic/Walk/Fly controller.
- **Post**: depth-of-field bokeh from the depth buffer (5-tap, cinematic focus pull; walk/fly use tiny apertures so
  close-up walls and timber stay crisp), 5-step ray-marched
  volumetric height fog with Henyey-Greenstein sun scattering, half-res bright pass + separable Gaussian bloom
  chain (bright pass energy clamped, bloom soft-capped before compositing), 6-step radial sun-shaft march toward the
  sun's screen position that turns off when depth at the sun is occluded, gentle in-scatter volume fog, ACES tonemap, cool-shadow /
  warm-highlight grade with contrast S-curve and saturation, vignette, film grain, then an FXAA 3.11 pass cleans
  edges and upscales the internal render target to the fixed-size canvas.
- **Terrain LOD**: the 512×512 heightfield is split into 16×16 chunks; three index slices per chunk (vertex stride 1/2/4)
  live in one element buffer bound to one VAO, selected by camera distance, with frustum-plane culling and downward
  skirts on every chunk LOD to seal seams; skirt vertices carry the surface height attribute and normal of the top
  edge so they never show a colour/splat seam from far away. Visible slices are submitted with `WEBGL_multi_draw`
  (≤3 draws per pass). Near-field grass is skipped when the camera is more than 14 m above ground.
- **Prop batching & LODs**: props are grouped per kind with per-kind metadata (cull centre/radius, top height,
  far-LOD mesh + switch distance, hard draw distance, shadow-caster flag). Each pass compacts only visible
  instances into dynamic instance buffers: trees switch to silhouette cards past ~200 m, buildings to box/gable
  far LODs past ~135 m (tower 220 m, lighthouse 250 m), bushes past 95 m, small props (well 130 m, fence 115 m,
  lantern 165 m, crates 115 m, grass tufts 150 m) are dropped entirely past their kind distance, and buildings
  beyond 420–460 m or inside the reflection pass beyond 150 m are skipped.
- **Live Blood runtime**: each fixed 60 Hz tick calls into WASM for the mixed-species boid flock (140 birds around the
  main village, streamed to an instanced GPU buffer), player physics (Walk mode camera), sun/wind and the gameplay
  layer (interaction, inventory, bounties, slime AI/combat); the renderer only compacts gameplay state into two
  dynamic prop buckets and updates the DOM HUD. The full Blood tick is typically 0.4–1.5 ms on an M3 Pro including
  world queries; gameplay itself adds 15 slimes + 24 herb nodes per tick.
- **Visibility & culling**: fully submerged seabed chunks (>1 m deep) are skipped in every pass, and lanes are
  routed between settlements by a terrain-cost search so roads follow low ground. A conservative terrain-horizon occlusion test (64-bin angular horizon built from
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
- **Performance**: 60–120 fps at 100% resolution (1622×1889 Retina) on an M3 Pro. The final optimization pass adds
  quantized shadow-focus caching, horizon-map caching, a 4-step low-sun-only horizon march, earlier tree LOD switches
  (conifer 125 m, broadleaf 110 m, swamp willow 90 m) and trims static tussocks to ~1,400 with a 52 m draw distance,
  bringing props to 2,830 (Alpine Dawn) and 5,221 (Misty Mire). Measured on the preceding clean pass: cinematic orbit
  120 fps (80k tris, 16 draws, 425 culled), Alpine village midday 89 fps (114k tris, 31 draws), Alpine dusk 60+ fps,
  Misty Mire midday/dusk/walk 60+ fps (109k / 109k / 42k tris). All five presets hold 60+ fps at 100%. Quick readings
  swing with background GPU load from other browser windows; measure with one foreground tab and `?res=1&gpu=1`.

## Website (Blood-built landing)

- `site/` is a separate nested Blood workspace: `.blood-web/pkg/web` + `web_build` (pinned `anomalyco/blood-web` commit,
  fetched by `site/build.sh`), and `site/app` (`vespera_site.main`). The native build binary renders the landing page's
  document/view with Blood helpers and `web_build.Site`, writing `retina/index.html` and content-hashed
  `retina/assets/site.<hash>.css` + `fluid.<hash>.js` while leaving guides, media and `play.html` in place.
- Tier 1 declarative Blood client ops (`client_tab`/`client_tab_panel`, `client_copy`) power the terminal/code tabs and
  copy buttons with `blood-dom.js` (no WASM island on the landing). The hero blood-ink fluid is a standalone raw
  WebGL2 stable-fluids module (`retina/fluid.js`: advection, vorticity confinement, 16-iteration Jacobi pressure,
  crimson/ember dye, pointer splats, offscreen pause) loaded through `Head.module_script`.
- `make site` rebuilds; `.github/workflows/pages.yml` builds both `world.wasm` and the Blood site before uploading
  `retina/` to GitHub Pages. Guides/changelog remain static HTML for low-friction editing, sharing `site.css`.

## Extending

- **New world**: add a `Preset` branch in `world/presets.blood` (plus entry in the `k` modulo and `preset_count`) and
  register its label/seed in `PRESET_NAMES` / `DEFAULT_SEEDS` in `retina/renderer.js`; palette, lighting, weather and
  props come from the preset descriptor.
- **New prop kind**: add geometry in `retina/renderer.js` `buildPropGeos()`, metadata in `PROP_META`, collider/lamps
  in `rebuildScene()` and scatter rules in `world/scatter.blood`.
- **Gameplay**: extend `gameplay/gameplay.blood` and `bridge/gameplay_api.blood`, keeping all rules in Blood and
  adding matching assertions in `gameplay/gameplay_tests.blood`. New interactables only need an entry in
  `scene.gameplay.interactables` and a prompt/label branch in `findGameTarget`; new enemy/item behaviours belong in
  the fixed `vespera_game_step` tick, never in renderer-only code. HUD elements live in `retina/index.html`.
- **Author art pipeline**: replace procedural shader details with sampled albedo/normal/roughness maps fed as
  textures — the PBR lighting model already consumes roughness and normal. Skinned characters/future Meshy GLBs can be
  processed with `scripts/build_character_pack.py` (1K/512 WebP maps, quantised attributes, pruned clips) and loaded by
  `retina/models.js`; keep `?nomodels=1` working and total pack ≤ 4 MB compressed (currently 2.33 MB gzipped).

## Local development on this machine

`JOBS` defaults to `sysctl -n hw.ncpu` (11 logical cores on the Apple M3 Pro). `make dev-check` runs `blood check`, the
WASM build, then `blood test` and `blood lint` in parallel (Blood's incremental cache is single-owner, so builds must
not race). `make textures PH_SRC=...` runs `scripts/pack-textures.py`, which uses a `ProcessPoolExecutor` with
`--jobs` workers to encode all 32 WebP maps in parallel; image/GIF/MP4 encodes and preview captures can also run
concurrently. Do performance measurements with a single foreground tab and `?res=1&gpu=1` so background browsers do not
pollute the timer.
