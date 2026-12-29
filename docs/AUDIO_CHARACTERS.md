# Adding sound, voices, characters & more

A practical plan and implementation record for the next layers of Vespera Engine: **what is already built, where it
plugs into the Blood + WebGL2 architecture, which free/CC0 assets to use next, what to avoid, and in what order.**

## 0. Implemented foundation (zero audio files · optional CC0 character pack)

The first three phases of this plan now ship in the engine (51 Blood tests, 0 lint findings):

- **`audio/` — procedural Blood synth.** 48 kHz mono PCM rendered directly in WASM: 26 one-shot cues (UI, 8 surface
  footsteps, jump/land, swing/hit/kill, slime bite, hurt, death, respawn, gather, tonic, well, crate, board, quest
  fanfare, slot, empty), three seamless 8 s loops (wind per realm, modal pad/music, night/mire crickets + frogs) and
  six formant-synthesised voice archetypes (Elder, Herbalist, Smith, Wayfarer, Child, Villager with vowel formants,
  pitch contour, breath and consonant puffs). No audio files ship.
- **`gameplay` sound-event ring.** State words 22..30 hold a sequence counter and an 8-slot ring of cue ids; every
  action (gather/select/use/interact/attack/step) emits through one `emit()` helper without changing its rules or
  return codes. `retina/audio.js` drains the ring each tick.
- **`retina/audio.js` — Web Audio graph.** Lazy `AudioContext` unlocked on the first pointer/key/touch gesture, four
  gain buses feeding a compressor + master, dynamic `StereoPanner` + distance low-pass + distance gain spatialisation
  (drop beyond 48 m), cached cue/voice `AudioBuffer`s, on-demand voice barks, 3-loop crossfade by preset and night
  factor, 28-voice cap, visibility suspend/resume, `localStorage` persistence and `?noaudio=1` hard disable.
- **Surface footsteps & jump/land.** Walk mode detects terrain/water/road-mask surface (grass, dirt, cobble, water,
  sand, snow) and triggers Blood footsteps at stride distance with sprint gain, plus jump and landing cues.
- **`npc/` — 18 deterministic villagers.** Six per settlement across all three sites (Elder, Herbalist, Smith,
  Wayfarer, Child, Villager; two role rotations per site), gentle plaza orbit, stop/turn when the player is within
  3.5 m, timed speech state, per-NPC talk count and context-aware line selection (herbs → slime hunt → well turn-in →
  chain complete), 48 original lines localized in `retina/npc_data.js`. `E` near a villager talks, plays a formant
  bark and shows a subtitle strip; subtitles can be turned off in settings.
- **`retina` procedural humanoids (upgraded).** One merged sculpted mesh carries every role costume (Elder robe/stole/
  wide hat/beard/staff, Herbalist apron/straw hat/satchel, Smith leather apron/bracers/shoulder pad/hammer/moustache,
  Wayfarer open hood/scarf/pack/bedroll, Child cap/neckerchief/pack, Villager headscarf/apron/basket) with two palettes
  per role. A `uv.y` mask collapses unworn outfits in VS_PROPS, so all 18 villagers remain one instanced draw call.
  The hierarchical procedural rig throws thighs/shins, upper arms/forearms, head nod/tilt, torso bob, cloak and hem
  secondary motion, with a walking gait, a timed greeting wave and two-handed talk gestures driven by new `npc/` state
  (16 words: gesture, gesture timer, greet cooldown). Greeting villagers back out to a 2.6 m personal bubble.
  FS_PROPS adds natural skin/fabric/leather/hair/eye/metal shading, high-frequency fabric bump and a soft skin rim.
- **Optional CC0 skinned character pack (implemented).** `retina/models/` holds four real textured, skinned GLB
  characters (Quaternius Peasant/Ranger × male/female, 3 colourways each) and a shared 16-clip animation GLB, built by
  `scripts/build_character_pack.py` from the CC0 Universal Base Characters, Modular Character Outfits – Fantasy and
  Universal Animation Library 1 & 2 Standard packs (≈ 4.08 MB on disk, ≈ 2.33 MB gzipped). `retina/models.js` is a
  raw-WebGL2 glTF 2.0 loader (GLB, accessors, skins/joints/IBMs, embedded WebP textures, LINEAR animation tracks,
  `KHR_mesh_quantization` + `EXT_texture_webp`) with a CPU clip sampler, 0.26 s crossfades and 65 joint matrices per NPC
  uploaded to an RGBA32F texture (`VS_CHARACTER`/`FS_CHARACTER`, PBR albedo/normal/ORM, static shadow map, clouds,
  lamps, rim, per-NPC hair/skin tints). Near villagers (< 70 m) use role→outfit/colourway mapping and animated idle /
  walk / talk / greet clips; far ones stay on the instanced procedural proxy. `?nomodels=1` or a failed fetch keeps the
  original procedural cast. The same loader drives the third-person player avatar (Wardrobe-mapped outfit + jog/sprint/
  crouch/jump/`Sword_Regular_A` clips) in the 1P/3P view system. Credits and rebuild steps:
  `retina/models/CREDITS.md`; asset audit: `docs/ASSETS.md`.
- **First-person arm, blade skins & Wardrobe.** A single static merged VAO (glove with fingers, forearm sleeve, beveled
  diamond-section blade, guard/pommel, emissive rune inlay) renders after FXAA, animated by breath/walk bob and the
  0.42 s swing arc. The Wardrobe panel offers four original outfit + blade skins (Wayfarer, Ember Warden, Frostwatch,
  Gilded Hall), persisted in `localStorage`; the HUD slash trail follows the skin.
- **Illusion-of-realism overlays & grounding.** Dynamic contact shadows for nearby villagers/slimes use one instanced
  alpha quad batch (no shadow-map invalidation). Projected DOM overlays add villager nameplates, slime health bars,
  floating damage/heal/loot numbers and a kill flash, throttled to ~12.5 Hz with pooled transform-only elements and a
  cached camera basis. Procedural fallback stays dependency-free (`?nomodels=1`); `?notex=1` still works.
- **`fx/` — deterministic ichor splatter.** Melee hits launch 8 droplets and cleanses launch 20 droplets + 3 puddles;
  droplets integrate at 60 Hz with gravity, terrain/water impact and settle into stains that shrink out after ~6–11 s.
  Rendered as two dynamic prop buckets (glossy crimson beads and wet dark pools).
- **Play HUD.** Restyled to the site's Blood design system (black/crimson, IBM Plex Mono + Anton, flat hairline panels)
  with a Sound & accessibility panel (master/effects/ambience/music/voice sliders, subtitles, mute; `M` mutes),
  dialogue subtitles, responsive bar-aware layout (`--bar-h`) and demo hooks in `window.VESPERA`.

What follows is the original plan for **optional next layers** — recorded/CC0 sound packs, TTS/human voices, rigged
skeletal characters, weather, gamepad and save/replay — kept current with what already exists. Each can land as an
optional pack with a procedural fallback, without disturbing the deterministic Blood core or the 60–120 fps renderer.

---

## 1. Sound & music

### Architecture that fits the engine

Two layers, both optional:

1. **Procedural audio in Blood (implemented — zero files, always available)**
   - Add `audio/` Blood package that synthesises short PCM (f32 mono 48 kHz) from pure functions — footsteps (filtered
     noise bursts with per-surface decay), melee whoosh/thud, slime squelch, herb chime, UI ticks, lantern crackle,
     wind bed. The same idea already exists in blood-web's `pkg/web/audio.blood` (`synth_tone`, `synth_click`,
     `synth_noise_burst`, BWAU command buffer + 4 KB gzipped `blood-audio.js` adapter).
   - Export a small sound-event ring from gameplay/runtime: Blood writes `(cue_id, x, y, z, gain, pitch)` words into a
     flat buffer; `retina/audio.js` reads it each fixed tick and plays through Web Audio. Simulation stays
     deterministic; playback is presentation only.
   - Result: the engine makes noise on first click with **0 KB of audio assets**, and the `?noaudio=1` path is silent.
2. **Optional CC0 audio pack (next layer — lazy-loaded, hashed files)**
   - `retina/audio/` with an `index.json` manifest (id, file, gain, loop, pitch range) and compact
     `.webm` (Opus) + `.m4a` (AAC) fallbacks for Safari; decode with `AudioContext.decodeAudioData` on first gesture
     (autoplay rules forbid starting before click/tap).
   - Web Audio graph: `source → gain → StereoPanner/PannerNode (HRTF or equal-power) → sfx bus → DynamicsCompressor →
     master`; separate `music`, `ambience`, `voice`, `sfx`, `ui` buses. Persist volumes + mute + subtitles in
     `localStorage`; suspend context on `visibilitychange` / when leaving Walk mode if desired.
   - Budget: ≤ 6 MB total optional audio, lazy by mode; ≤ 24 simultaneous voices; pool short SFX; cap long loops at 1
     ambience bed + 2 crossfaded layers + 1 music bed; drop far SFX (`>45 m` or offscreen); no decoding on first paint.

### Sound list (small, high-impact first)

| Group | Cues | Source plan |
|---|---|---|
| UI | hover/click, tab, prompt open, toast, quest accept/complete, error | Blood-synth clicks + Kenney *Interface Sounds* / *UI Audio* (CC0) |
| Player | footsteps on grass / dirt / cobble / stone / wood / sand / snow / shallow water, jump, land, attack whoosh, hit thud, hurt, death, respawn, herb pick, tonic drink, slot select | Procedural noise/formant synthesis (surface detected in JS from terrain height/slope/road mask/material) + optional CC0 layers |
| Combat | slime idle wobble, aggro, attack squelch, hit, death splat, respawn; bramble rustle | Blood-synth squelch/thump + Freesound CC0 filter or Kenney *Impact Sounds* |
| Ambience | wind by elevation, birds (day, forest/meadow/coast), insects/frogs/crickets (Mire + night), waves/shore, river, forest rustle, snow-muffled wind, desert wind, village fire/lantern crackle | Layered loops from Freesound CC0 / OpenGameArt CC0; procedural filtered noise fallback |
| Villages | lantern hum, distant hammer, cart creak, well rope, hall board creak | Optional CC0 one-shots / synth |
| Music | 3–4 quiet 45–90 s loops: dawn/forest, daytime coast, dusk, night/Mire; crossfade by preset + sun elevation | Original generated composition or CC0/CC-BY tracks; one bed at a time |

**Event hooks already present:** `vespera_game_gather`, `_select`, `_use`, `_interact` return codes; `_attack` returns
`hit / kill / loot / cooldown` bits; `_step` returns `damaged / died / respawned`; `VESPERA.stats()` exposes frame
timing. Add a `sound_events` buffer in the same `bridge/gameplay_api.blood` update and emit cues from those paths rather
than sprinkling `Audio()` calls in renderer code.

### CC0 / free audio sources

| Source | License | Best for | How to use safely |
|---|---|---|---|
| [Kenney Audio packs](https://kenney.nl/assets/category:Audio) — *Interface Sounds, Impact Sounds, UI Audio, RPG Audio, Digital Audio, Music Jingles, Voiceover Pack (Fighter)* | **CC0** | UI, impacts, jingles, placeholder RPG SFX | Download, trim/loudness-normalise, keep a credits note (not required but good practice) |
| [Freesound](https://freesound.org) | each item CC0 or CC-BY | real recordings: wind, birds, water, footsteps, doors, fire | Filter **CC0**; record `(title, author, URL, license)` per file in `audio/CREDITS.md`; CC-BY requires attribution |
| [OpenGameArt](https://opengameart.org) | mixed: CC0 / CC-BY / CC-BY-SA / GPL | ambience, music, creature sounds | Check each pack's license; avoid GPL/SA if the repo must stay MIT/CC0-compatible |
| [Poly Haven](https://polyhaven.com) | CC0 | — (no audio today) | Already used for textures/models references |
| [Sonniss GDC bundles](https://sonniss.com/gameaudiogdc) | royalty-free for games, not redistributable | huge reference library | **Do not commit raw files to a public repo**; use only as reference or check license per release |
| [Pixabay Audio](https://pixabay.com/sound-effects/) | Pixabay Content License (not CC0) | quick SFX/music | Allowed in projects, not standalone redistribution; keep separate credits, don't mix with CC0 claims |
| [FreePD](https://freepd.com/) / [Kevin MacLeod](https://incompetech.com/) | CC0 / CC-BY | music beds | Verify per track; CC-BY needs attribution in credits + site |

Normalise with `ffmpeg` (`loudnorm` to about −18 LUFS for loops, −14 LUFS for one-shots), trim silence, keep mono for
3D SFX and stereo only for music/ambience; target 96–128 kbps Opus/WebM (~12–16 KB/s) and AAC/M4A fallback for Safari.

---

## 2. Voices & dialogue

Three tiers, weakest to strongest:

1. **Procedural "gibberish" voice barks** — instant, zero assets, 100% original: short syllable babble played through
   Web Audio (saw/square oscillator or formant-filtered noise, 2–3 formant band-passes, pitch contour + vowel
   envelopes), with a different base pitch/formant set per NPC archetype. Pair every bark with a real subtitle line
   (screen-reader friendly, i18n keys). This is the same approach as Animal Crossing / Splatoon — readable, charming,
   and no voice licensing or file weight.
2. **Local TTS-rendered lines (optional pack)** — for actual English/Nepali voice lines in the browser, generate short
   WAVs locally from open-source TTS and encode to WebM/M4A:
   - **Piper** (`rhasspy/piper`, MIT, fast local VITS; voices are per-model — check each voice's model card/license)
   - **Kokoro** (`hexgrad/kokoro`, Apache-2.0, 82M params; check voice-weight licenses)
   - Browser `speechSynthesis` only as a dev/fallback convenience — device voices vary and cannot be shipped in a repo.
   - Avoid cloning real people without consent; avoid cloud TTS services whose terms limit redistribution of generated
     audio; log voice id, model, license and prompt for every generated line in `audio/VO_LINES.md`.
3. **Human recordings** — best character and emotion. Record short barks (20–40 lines, 1–4 s each) with contributors who
   sign a simple release; keep raw WAVs out of git and commit only compressed clips + credits. Write natural lines with
   personality and local flavour, not lore dumps.

**Dialogue system (Blood-owned):**
- Add `gameplay/dialogue.blood`: dialogue graph/state in flat words — `node_id`, `speaker_id`, `line_id`, `next_id`,
  `choices`, quest hook. Subtitle strings live in `retina/locale/en.json` + `ne.json` (keys, never hard-coded in
  renderer).
- UI: a compact bottom dialogue strip in the existing HUD language (speaker label, subtitle line, `[E] continue`,
  choice list), plus a settings toggle for subtitles + voice volume. Quest state already exists in the 32-word gameplay
  buffer; dialogue nodes can accept/turn in bounties.
- NPC barks by context: greeting near village, bounty accepted/complete, low health/potion hint, entering Mire/Coast.

**Script/voice casting sheet (starter set):** Elder/hall keeper (bounty board), Herbalist (herbs & tonics), Smith
(weapons), Fisher (Coast), Guard (slimes), Child (flavour), plus player effort/hurt/respawn grunts. Each gets a pitch,
formant preset, colour cue and 4–8 short lines.

---

## 3. Characters

**Implemented today:** Option A below — 18 procedural villagers, flat Blood buffers, role costumes, a hierarchical
procedural rig (gait, wave and talk gestures, cloak/hem sway), contextual dialogue, and a first-person arm + blade
viewmodel with four Wardrobe skins, plus contact shadows and game-feel DOM overlays.
The next level is Option B; there is still **no glTF loader or skeleton/skinning** in the repo.

### Option A — procedural characters (fastest, fits the current engine)

- Build low-poly humanoids from primitives in `buildPropGeos()` (bootstrap: head, torso, arms, legs, cloak/hat variants),
  using 5–7 new PBR material branches in `FS_PROPS` (skin, linen, leather, wool, iron, straw) that reuse the existing
  texture arrays and snow/lighting path. **No external models.**
- Rigid-part or small vertex-shader skinning: a `uBone`/pivot approach batches limbs into a dedicated instanced draw
  call; the vertex shader rotates limbs by joint matrices (max 16–32 joints) while the prop pass keeps shadows and fog.
- Animation state comes from Blood: `idle / walk / talk / work / flee` driven by simple sinusoidal phase + state, with
  deterministic positions/NPC schedules. Reuse the existing dynamic-bucket pattern (`makeGameplayBucket`) so props follow
  the same culling/LOD path.
- Spawn 6–12 villagers per settlement (farmer, herbalist, fisher, guard, child) + a first-person player hand/weapon
  view-model (club/sickle) with a swing animation. Colliders are simple capsules in the JS collision list; interaction
  reuses `findGameTarget()` and the HUD prompt.
- **Pros:** zero assets, instant load, consistent art direction, tiny memory, works with `?notex=1`.
- **Cons:** stylised low-poly, limited animation nuance; best as the default/fallback and for crowds.

### Option B — CC0 rigged glTF characters + minimal skinning loader (recommended next level)

- Add a small **raw WebGL2 glTF 2.0 `.glb` loader** in `retina/` (no libraries): parse JSON + BIN chunks, accessors,
  bufferViews, images → existing texture path, meshes → VAOs, nodes/joints, inverse bind matrices, skin weights/joints,
  animation channels (translation/rotation/scale). Vertex shader computes `skinMatrix = Σ weight_i * jointMatrix_i`
  (uniform array for ≤ 64 joints or a float texture for more); duplicate in shadow/depth pass. ~400–600 lines.
- **Quaternius CC0 packs** are the best first fit (verified on pack pages: *Universal Base Characters* — 6 rigged
  humanoids, 26 models, 20 hairstyles, FBX/OBJ/Blend/glTF, License CC0; *Universal Animation Library* — 120+ humanoid
  animations, CC0; check the license file inside the downloaded pack and keep it with the assets):
  - <https://quaternius.com/packs/universalbasecharacters.html>
  - <https://quaternius.com/packs/universalanimationlibrary.html>
  - Note: Quaternius' general license page now shows a house QAL v1.0; the pack pages explicitly say **CC0** — keep the
    pack's own license file and re-verify before committing raw model files. If any pack is not CC0, ship only an
    optional download/convert step instead of committing raw files.
- **Kenney** (CC0) has low-poly character/prop kits useful as stylised fallbacks; Poly Haven models (CC0) are mostly
  high-poly static props — the pragmatic low-poly ones for decor are `wooden_crate_01` (6.5k), `wine_barrel_01` (10.8k)
  and `Lantern_01` (34k); everything else is reference only.
- **Blood still owns movement/AI/quests/collision** (capsules + world heightfield); JS only selects/clamps animation clips
  and skins them. Keep a strict fallback: `?nomodels=1` or missing pack → procedural characters from Option A.
- Budget: ≤ 2–4 MB compressed character pack; 1 shared skeleton/atlas; LOD to billboard/procedural silhouette beyond
  60–80 m; max 24 skinned characters visible; animation update once per frame, not per instance if shared.

### Option C — 2D/billboard characters (only if style changes)

Pre-rendered sprite sheets or canvas-painted characters (animated billboard planes) are cheap for distant crowds and
stylised talk-heads, but clash with the 3D PBR world and lack real turning/occlusion. Keep as a fallback/LOD, not the main
path.

### External character sourcing audit — Sketchfab PUBG collection (Dec 2026)

Checked [`arhamtaqi79/collections/pubg-39ad153c830f47dd92e4f4294c4b7c21`](https://sketchfab.com/arhamtaqi79/collections/pubg-39ad153c830f47dd92e4f4294c4b7c21)
via the public Sketchfab API (snapshot: 20 models, 55 subscribers).

| Check | Result |
|---|---|
| Contents | PUBG Mobile cosmetic suits (Blood Raven X, Ocean Archlord X, Pharaoh X, Mummy Character, Pro League), UAZ/crate/airdrop models, a house/bridge, logo/box and fan animation clips |
| Licences shown | 19 uploader-set **CC BY**, 1 non-downloadable (Sketchfab Standard). Several descriptions call them PUBG packs; Ocean Archlord explicitly says *“THIS IS A COPYRIGHTED PACK. USE IT FOR YOUR PERSONAL USE.”* |
| Geometry | 143 to **1,385,436 faces** (median 20,305); suits are 20k–45k faces; Pro League is a 1.38M-face statue |
| Animation | Only 4 of 20 models report any animation; the character suits are static showcase meshes, not game-ready walk/talk rigs |
| Verdict | **Do not import, bundle or reference as source geometry.** Uploaders cannot re-licence Krafton/PUBG intellectual property; the CC-BY label only covers their own upload, not the underlying game designs, logos or characters. Also poor technical fit: exotic mobile-game armor, A/T-pose static meshes, heavy textures and polycounts. |

**Legally usable alternatives (verified Dec 2026):**

| Source | Licence | Model / format | Fit for Vespera |
|---|---|---|---|
| [Quaternius — Universal Base Characters](https://quaternius.com/packs/universalbasecharacters.html) + [Universal Animation Library](https://quaternius.com/packs/universalanimationlibrary.html) | **CC0** per pack pages (free portion; check bundled licence) | 6 rigged humanoids, 20 hairstyles, 26 models; 120+ humanoid animations; FBX/OBJ/glTF/GLB/Blend | Best legal first pack: zero attribution, standard glTF, plenty of animations. Stylised low-poly, not photoreal. |
| [DanlyVostok — Military tactical suit (LowPolyGameReady)](https://sketchfab.com/3d-models/military-tactical-suit-lowpolygameready-ef698ce36b1545a78ce592dd3db4c7ed) / [Game Ready low poly character tactical](https://sketchfab.com/3d-models/game-ready-low-poly-character-tactical-342501b0c84843a3a418319c31ea26fa) / [Jumpsuit Striker14](https://sketchfab.com/3d-models/jumpsuit-low-poly-game-ready-striker14-da288adbddf949aa85962968732f0999) | **CC BY** (attribution) | 12.5k–31.8k faces, rigged, animated, game-ready | Best tested CC-BY tactical/guard look; needs an attribution note in `docs/ASSETS.md`. Modern not medieval. |
| [DM-913 — Armored Guard Knight Rig](https://sketchfab.com/3d-models/armored-guard-knight-rig-b7bba7eddb13470b88eb8b24531cb6b3) | **CC BY** | 25.5k faces, rigged, 1 animation | Fits a fantasy village guard/captain; heavy armour silhouette, may need 1K texture downscale. |
| [Ferocious Industries — PBR Shadowkin Mage (Rigged)](https://sketchfab.com/3d-models/pbr-shadowkin-mage-rigged-7aab96637055455297d158584b1602cd) | **CC BY** | 16k faces, humanoid rig, 2 animations, 3–4K PBR maps | Good rigged dark-mage/elder variant; downscale textures to 1K/512 for the web budget. |
| [ardhanaputra — Cool Man](https://sketchfab.com/3d-models/cool-man-ad14b71697dd4ea7836c1f06c75e5f72) | **CC BY** | 16.7k faces, rigged, 6 animations, stylised | Usable stylised townsfolk/merchant; not photoreal. |
| Blender Studio open-movie characters | CC BY 4.0 (per production) | High-fidelity rigs, 100k+ faces, Blend | Reference/offline only unless decimated heavily; too heavy for 60 fps directly. |
| Adobe Mixamo | Adobe terms / account required | Rigged humanoids + large animation library | Useful as an **authoring tool**; do not commit raw Mixamo files or rely on them at runtime. |

Avoid models whose description says “inspired by” a film/game character or resembles a real person (personality/IP rights),
and anything ripped from a commercial game. Always verify the licence on the model page/API, save the licence file with
any downloaded pack, and record title, author, URL and modifications in `docs/ASSETS.md`.

**If we adopt an external pack, the missing engineering piece is a glTF 2.0 skinning loader** (parse `.glb` JSON/BIN,
accessors/bufferViews, joints + inverse bind matrices, vertex weights/joints, animation channels; skin in the vertex
shader for both colour and depth/contact-shadow buckets; 1K/512 textures; ≤ 4 MB compressed; LOD/billboard beyond 60–80 m;
`?nomodels=1` falls back to the current procedural cast). Keep the procedural cast as the default/offline/`?notex=1` path
because it is original, zero-file, 70k tris total and already animated with Blood-driven gestures. For “PUBG/Free Fire-style”
flair, the safer route is to keep creating original flashy Wardrobe and role costumes with the techniques already in
place: strong silhouettes, layered materials, emissive rune inlays, contrast palettes and animation flourishes.

### Meshy.ai PUBG tag + AI-generated character audit (Dec 2026)

The live `https://www.meshy.ai/tags/pubg` page is behind Cloudflare for our tooling; reviewed the archived
2026-10-09 snapshot plus Meshy's current help-centre policies.

- **What the tag page lists:** 15 community models, headed by *PUBG Soldier*, *PUBG-Inspired Tactical Kurta Character
  Sheet*, *Stealth Operative*, *Taktiksel Zırhlı Operatör*, *Pink Winged Helmet*, *PUBG Customization Screen*,
  *Gentleman in Period Attire*, *Yellow Camo Shark Hoodie*, *Colorful Shark Hoodie Outfit* and several *Q-version PUBG*
  male/female characters. Exports are listed as STL/3MF/FBX/GLB/OBJ/USDZ; the page labels the collection “License: Free
  for Commercial Use”.
- **Meshy's actual licence rules (help.meshy.ai, Dec 2026):**
  - Community-published **3D models are shared under CC0**; the images used to make them are CC BY-NC 4.0.
  - Models generated on the **Free plan are CC BY 4.0** (commercial use allowed with “Model created with Meshy – CC BY
    4.0 License” credit). Paid/private outputs are owned by the creator; API output belongs to the caller.
  - **The copyright checklist explicitly forbids** generating assets based on copyrighted characters, logos, branded
    designs or fan art, even when the tool allows it. IP filtering is **off by default**; uploading unlicensed references
    gives no rights to the result. The licence you get from Meshy never overrides third-party IP.
- **Verdict:** PUBG-named/tagged Meshy models (helmet + shirt + tie “PUBG Soldier”, “PUBG Customization Screen”, Q-version
  PUBG characters) carry the same Krafton IP/trademark risk as the Sketchfab collection — do not ship them. Generic
  original community models (e.g. *Stealth Operative*, *Tactical Operator*, *Gentleman in Period Attire*) may be usable
  under CC0 **after** checking each model page, asset lineage, likeness/brand marks and mesh/rig quality. They are real
  textured meshes, but AI output is usually a static A/T-pose mesh with uneven topology, so auto-rig + animation and
  polygon/texture cleanup are required.
- **Agreed direction (implemented with Quaternius CC0):** stop trying to recreate hero characters from primitive
  geometry — the procedural blocky look is below the visual bar for realistic characters. Use actual textured, skinned
  GLB characters behind an optional glTF-skinning pack. `retina/models/` now ships four Quaternius CC0 outfits + shared
  animation clips and `retina/models.js` loads/skins/animates them; the existing procedural cast stays as the
  zero-file/offline fallback and `?nomodels=1` disables the pack. Meshy originals (non-infringing prompts only) or
  CC-BY rigged models can still be processed the same way later.
- **Pipeline needed for any Meshy/GLB character:** generate/export `.glb` (auto-rig + animation clips), verify the model
  page licence/prompt, keep credit records, downscale textures to 1K albedo + 512 packed normal/roughness/AO, keep
  ≤ 4 MB compressed per pack, add a raw-WebGL2 glTF 2.0 skinning loader (joints, weights, inverse bind matrices,
  animation samplers/channels, shadow/depth skinning), LOD to billboard past 60–80 m and test in the 60 Hz engine.

### Character-related extras

- **First-person presence:** gloved hand + wooden club/sickle view-model bobbing with steps, swing arc synced to the
  gameplay 0.42 s cooldown; optional body shadow. Add footsteps, effort breaths, hurt grunts.
- **NPC schedules & dialogue:** villagers around the well/hall by time of day; guards patrol fences; interact prompts
  reuse the HUD.
- **Enemies:** current bramble slime gets audio + ichor-fluid splash/death; next add a ranged bramble-wisp and a
  boar-like forest creature with stock CC0 rig or procedural parts.
- **Slime combat FX in Blood (implemented):** deterministic droplets and ground stains spawned from Blood on real
  hit/kill events, integrated at 60 Hz and rendered as instanced glossy crimson droplets/puddles; additive spark
  bursts or slime mist are optional polish.

---

## 4. Other high-value additions

| Area | What to add | Notes |
|---|---|---|
| Weather | rain / wet surfaces / puddle reflections / snow accumulation over time + rain, wind, thunder audio | Roadmap item; reuse sky/water/PBR shaders; weather state in Blood, presentation in retina |
| Settings & accessibility | audio sliders/mute, subtitles on/off + size, reduce motion, quality preset, FOV; persisted | Needed before voice/music ships; keyboard/gamepad focus |
| Save & profile | localStorage for settings/slot; deterministic save of gameplay state + seed + time | Blood state is already flat f32 — snapshot is trivial |
| Gamepad / touch | controller mapping; touch look/move + buttons; mobile audio unlock | Helps demo conversion on phones/tablets |
| Dialogue & quests | dialogue graph, 3–4 side bounties, NPC barks, quest log page | Builds on existing 3-stage bounty loop |
| Lighting/FX | cascaded sun shadows, SSGI/reflections, weather VFX, embers/leaves/pollens, fluid blood splats | Roadmap performance-sensitive; keep quantization/caches |
| Models/HDRI | optional low-poly CC0 prop pack; 1K–2K HDRI reference/IBL experiment | Keep procedural default; Poly Haven audit in `docs/ASSETS.md` |
| Engineering | deterministic replay + netcode transport, screenshot/photo mode, localization (en/ne) | Replay can record Blood input/fixed-step commands |

---

## 5. Suggested delivery order

1. **[Done] Audio foundation:** `retina/audio.js` Web Audio graph + procedural Blood synth/event ring + UI/combat/
   footstep/ambient cues + mute/volume/subtitles settings. Zero binary assets; works with `?noaudio=1`.
2. **[Done] Procedural voices + dialogue:** formant babble barks, 18 villagers, plain-barks + subtitles + dialogue strip,
   contextual 48-line script, speech timers.
3. **[Done] Procedural NPCs + combat FX:** instanced villager archetypes driven by Blood, plaza stroll/attention/talk
   animation, HUD prompts, deterministic ichor droplets/stains.
4. **Next — CC0 sound pack:** Kenney UI/impact + CC0 Freesound ambience layers per realm/time; lazy manifest loader,
   WebM/M4A; credited files; keep the Blood synth as the offline fallback.
5. **Next — recorded/TTS voices & richer dialogue:** optional Piper/Kokoro generated or human-recorded lines with
   license log, branching quest dialogue and NPC schedules by time of day (the first-person hand/weapon viewmodel now ships).
6. **[Done] Optional skeletal glTF pack:** raw-WebGL2 glTF 2.0 skinning/animation loader (`retina/models.js`) +
   Quaternius CC0 Peasant/Ranger outfits, base heads/hair, 16 clips (`retina/models/`), 65-joint RGBA32F joint texture,
   role mapping/tints, distance LOD to procedural proxy, `?nomodels=1` fallback; 4.08 MB on disk / 2.33 MB gzipped.
7. **Polish / launch content:** more music beds, weather, accessibility audit, short voiced trailer, performance
   check `?res=1&gpu=1` single tab.

## 6. Rules & licensing checklist

- Only **CC0 / CC-BY / OFL / MIT** assets in the repo; log source URL, author, license and modifications in
  `docs/ASSETS.md` + per-folder `CREDITS.md`.
- Never commit paid libraries (GameTextures, Textures.com, Mixamo raw files, Sonniss raw bundles) or unclear TTS outputs;
  reference-only use must be labelled.
- Voices: consent/release for human recordings; verify per-voice model licenses for Piper/Kokoro; always show subtitles;
  never clone a real person without permission.
- Keep **all binary media optional**: procedural fallback + `?noaudio=1` / `?nomodels=1`; lazy-load after user gesture;
  total optional media budget ≤ 10 MB.
- Simulation remains Blood truth; audio/animation are presentation-side and must never block the 60 Hz tick or change
  determinism. Re-run `make dev-check`, browser checks (textured + `?notex=1` + silent) and single-tab performance
  measurements after each phase.
