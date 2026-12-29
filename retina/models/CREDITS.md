# Vespera character pack — sources & credits

Optional, lazily loaded CC0 skinned characters for the villagers in `retina/play.html`. Disable with
`?nomodels=1` to use the original procedural cast instead.

| Source pack | Author | License | Used for |
|---|---|---|---|
| [Universal Base Characters — Standard](https://quaternius.itch.io/universal-base-characters) | Quaternius | **CC0 1.0** | Male/female heads, eyes, eyebrows, skin PBR maps, hairstyles |
| [Modular Character Outfits — Fantasy — Standard](https://quaternius.itch.io/modular-character-outfits-fantasy) | Quaternius | **CC0 1.0** | Peasant & Ranger outfits, 3 colourways, outfit PBR maps |
| [Universal Animation Library — Standard](https://quaternius.itch.io/universal-animation-library) | Quaternius | **CC0 1.0** | Idle, talk, walk, jog, sprint, crouch, jump, interaction clips |
| [Universal Animation Library 2 — Standard](https://quaternius.itch.io/universal-animation-library-2) | Quaternius | **CC0 1.0** | Fold-arms / lantern idles, `Yes`, farm harvest, chopping, `Sword_Regular_A` |

All four packs are **CC0 1.0 Universal** (public domain dedication); attribution is not required, credited here
anyway. Quaternius: <https://quaternius.com> · <https://www.patreon.com/quaternius>. The packs state no generative AI
content was used.

## Bundled files

| File | Contents | Approx. size |
|---|---|---|
| `peasant_m.glb` | Male Peasant outfit (3 colourways) + male head/hair/eyes, 65-joint skin | 606 KB |
| `peasant_f.glb` | Female Peasant outfit (3 colourways) + female head/hair/eyes | 825 KB |
| `ranger_m.glb` | Male Ranger (hooded) outfit (3 colourways) + male head/eyes | 1.27 MB |
| `ranger_f.glb` | Female Ranger (hooded) outfit (3 colourways) + female head/eyes | 1.15 MB |
| `anim.glb` | Shared 65-joint clips (16): `Idle_Loop`, `Idle_FoldArms_Loop`, `Idle_Lantern_Loop`, `Idle_Talking_Loop`, `Walk_Loop`, `Jog_Fwd_Loop`, `Sprint_Loop`, `Crouch_Idle_Loop`, `Crouch_Fwd_Loop`, `Jump_Loop`, `Sword_Regular_A`, `Interact`, `PickUp_Table`, `Yes`, `Farm_Harvest`, `TreeChopping_Loop` | 335 KB |
| `manifest.json` | File list, clip names, byte sizes | 1 KB |

Total ≈ 4.08 MB on disk (≈ 2.33 MB gzipped). Textures are embedded as WebP/SRGB: 1024² outfit albedo ×3 colourways,
512² outfit normal + packed ORM, 512² head skin/normal/ORM, 512² hair albedo + 256² hair normal, 128² eyes.

## Modifications (via `scripts/build_character_pack.py`)

- Merged outfit primitives, sliced the head/neck from the base character body using skin weights, attached matching
  eyes/eyebrows/hairstyle, remapped all joint indices by bone name into one 65-joint skeleton.
- Quantised vertices with `KHR_mesh_quantization` (float positions, int8 normals, uint16 UVs, uint8 joints/weights);
  dropped vertex colours and unused UV sets.
- Downscaled and repacked all textures to WebP (`EXT_texture_webp`); packed roughness into ORM (R=AO, G=roughness,
  B=metallic). Outfit colourways stay standard glTF materials sharing the normal/ORM maps.
- Selected 16 of 86 animation clips (villager idle/talk/greet/work + player jog/sprint/crouch/jump/attack), pruned
  channels equal to the rest pose, decimated keyframes and packed the animation data into one GLB.
- No PUBG / Krafton / Meshy assets are included; see `docs/AUDIO_CHARACTERS.md` for the licensing audit.

## Rebuild

Download the four Standard zips from itch.io, extract them into one folder, then:

```sh
python3 scripts/build_character_pack.py --packs /path/to/extracted --out retina/models
```

Requires Python 3 with Pillow and NumPy. The runtime loader (`retina/models.js`) is dependency-free raw WebGL2.
