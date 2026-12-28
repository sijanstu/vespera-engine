#!/usr/bin/env python3
"""Parallel Poly Haven texture pack builder.

Usage:
    python3 scripts/pack-textures.py [--src /path/to/phdl] [--jobs 11]

Expects <id>_diff.jpg, <id>_nor.jpg and <id>_arm.jpg (1K Poly Haven downloads) in --src and writes:
    retina/textures/<id>_diff.webp   1024² sRGB albedo
    retina/textures/<id>_mat.webp     512² RGBA: R,G = OpenGL normal XY, B = roughness, A = AO
    retina/textures/_sources.json

Uses ProcessPoolExecutor so all CPU cores encode the 32 WebPs concurrently.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

LAYERS = [
    ("leafy_grass", "grass"),
    ("rock_face_03", "rock"),
    ("coast_sand_01", "sand"),
    ("snow_02", "snow"),
    ("cobblestone_floor_08", "cobble"),
    ("brown_mud_02", "dirt"),
    ("white_plaster_02", "plaster"),
    ("stone_wall_04", "stone"),
    ("roof_09", "roof"),
    ("thatch_roof_angled", "thatch"),
    ("dark_wood", "wood"),
    ("bark_brown_02", "bark"),
    ("forest_ground_04", "forest"),
    ("brown_mud_leaves_01", "marsh"),
    ("mossy_rock", "mossrock"),
    ("aerial_beach_01", "dunesand"),
    ("rough_wood", "timber"),
]


def build_layer(job):
    idx, (ident, role), src, out, tmp = job
    diff = os.path.join(src, f"{ident}_diff.jpg")
    nor = os.path.join(src, f"{ident}_nor.jpg")
    arm = os.path.join(src, f"{ident}_arm.jpg")
    for path in (diff, nor, arm):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    diff_out = os.path.join(out, f"{ident}_diff.webp")
    mat_out = os.path.join(out, f"{ident}_mat.webp")
    subprocess.run(
        ["cwebp", "-quiet", "-q", "82", "-m", "6", "-mt", "-resize", "1024", "1024", diff, "-o", diff_out],
        check=True,
    )
    n = np.asarray(Image.open(nor).convert("RGB").resize((512, 512), Image.LANCZOS), dtype=np.float32)
    a = np.asarray(Image.open(arm).convert("RGB").resize((512, 512), Image.LANCZOS), dtype=np.float32)
    packed = np.empty((512, 512, 4), dtype=np.uint8)
    packed[..., 0] = np.clip(n[..., 0], 0, 255)
    packed[..., 1] = np.clip(n[..., 1], 0, 255)
    packed[..., 2] = np.clip(a[..., 1], 0, 255)
    packed[..., 3] = np.clip(a[..., 0], 0, 255)
    tmp_png = os.path.join(tmp, f"{ident}_mat.png")
    Image.fromarray(packed).save(tmp_png)
    subprocess.run(
        ["cwebp", "-quiet", "-q", "88", "-m", "6", "-mt", "-alpha_q", "90", tmp_png, "-o", mat_out],
        check=True,
    )
    return idx, ident, role, os.path.getsize(diff_out), os.path.getsize(mat_out)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("PH_SRC", ""))
    ap.add_argument("--out", default=os.path.join(here, "retina", "textures"))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", os.cpu_count() or 4)))
    args = ap.parse_args()
    if not args.src or not os.path.isdir(args.src):
        sys.exit("pass --src /path/to/polyhaven-jpgs or set PH_SRC")
    os.makedirs(args.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="vespera-tex-")
    try:
        jobs = [(i, layer, args.src, args.out, tmp) for i, layer in enumerate(LAYERS)]
        with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            for idx, ident, role, dsize, msize in sorted(pool.map(build_layer, jobs)):
                print(f"{idx:2d} {ident:<24} {role:<9} albedo {dsize // 1024:4d} KB · mat {msize // 1024:4d} KB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sets = {}
    for ident, role in LAYERS:
        sets[ident] = {
            "role": role,
            "diff": f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{ident}/{ident}_diff_1k.jpg",
            "nor": f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{ident}/{ident}_nor_gl_1k.jpg",
            "arm": f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{ident}/{ident}_arm_1k.jpg",
        }
    meta = {
        "generatedFrom": "Poly Haven (CC0)",
        "layerOrder": [ident for ident, _ in LAYERS],
        "packedMat": "R,G = OpenGL tangent-space normal XY; B = roughness; A = ambient occlusion",
        "sets": sets,
    }
    with open(os.path.join(args.out, "_sources.json"), "w") as f:
        json.dump(meta, f, indent=2)
    total = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out) if f.endswith(".webp"))
    print(f"done · {len(LAYERS)} layers · {total / 1048576:.1f} MB · {args.jobs} workers")


if __name__ == "__main__":
    main()
