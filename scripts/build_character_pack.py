#!/usr/bin/env python3
"""Build the optional Vespera character pack from Quaternius CC0 sources.

Usage:
    python3 scripts/build_character_pack.py --packs /path/to/extracted --out retina/models

Sources (all CC0 1.0, downloaded from quaternius.itch.io):
    Universal Base Characters[Standard]      0.1.0  — heads, eyes, brows, hairstyles, skin PBR maps
    Modular Character Outfits - Fantasy[Standard]     — Peasant / Ranger outfits + 3 colourways
    Universal Animation Library[Standard]            — locomotion, idle, talk, interaction clips
    Universal Animation Library 2[Standard]          — extra idles and hand-work clips

Outputs:
    retina/models/{peasant_m,peasant_f,ranger_m,ranger_f}.glb   skinned, textured, 3 colourways
    retina/models/anim.glb                                      shared 65-joint clips
    retina/models/manifest.json                                 file list + credits

The GLBs use standard glTF 2.0 with KHR_mesh_quantization (normals int8, UVs uint16, weights uint8) and
embedded JPEG textures; the raw-WebGL2 loader in retina/models.js decodes them without any 3D library.
"""
import argparse
import base64
import io
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------------------------
# Source clip selection (shared 65-joint Quaternius humanoid rig)
# ---------------------------------------------------------------------------------------------
CLIPS = [
    ("Idle_Loop", 1), ("Idle_FoldArms_Loop", 2), ("Idle_Lantern_Loop", 2),
    ("Idle_Talking_Loop", 1), ("Walk_Loop", 1), ("Jog_Fwd_Loop", 1),
    ("Sprint_Loop", 1), ("Crouch_Idle_Loop", 1), ("Crouch_Fwd_Loop", 1),
    ("Jump_Loop", 1), ("Sword_Idle", 1), ("Sword_Regular_A", 2),
    ("Sword_Regular_B", 2), ("Sword_Regular_C", 2), ("Sword_Block", 2),
    ("Death01", 1), ("Hit_Chest", 1), ("Hit_Knockback", 2),
    ("Interact", 1), ("PickUp_Table", 1), ("Yes", 2),
    ("Farm_Harvest", 2), ("TreeChopping_Loop", 2),
]

MODELS = [
    # key, outfit file, base gender, hair file, hair texture index
    ("peasant_m", "Male_Peasant.gltf", "Male", "Hair_SimpleParted.gltf", 1),
    ("peasant_f", "Female_Peasant.gltf", "Female", "Hair_Long.gltf", 2),
    ("ranger_m", "Male_Ranger.gltf", "Male", "Hair_Buzzed.gltf", 1),
    ("ranger_f", "Female_Ranger.gltf", "Female", "Hair_BuzzedFemale.gltf", 1),
]

# ---------------------------------------------------------------------------------------------
# glTF / GLB reading
# ---------------------------------------------------------------------------------------------
COMP = {5120: ("i1", np.int8), 5121: ("u1", np.uint8), 5122: ("i2", np.int16),
        5123: ("u2", np.uint16), 5125: ("u4", np.uint32), 5126: ("f4", np.float32)}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def load_glb(path):
    raw = open(path, "rb").read()
    magic, ver, length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        raise ValueError("not a GLB: " + path)
    o = 12
    j = None
    binc = b""
    while o < length:
        clen, ctype = struct.unpack_from("<II", raw, o)
        chunk = raw[o + 8:o + 8 + clen]
        if ctype == 0x4E4F534A:
            j = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            binc = chunk
        o += 8 + clen
    return j, [binc]


def load_gltf(path):
    j = json.load(open(path, "r", encoding="utf-8"))
    base = os.path.dirname(path)
    bufs = []
    for b in j.get("buffers", []):
        uri = b.get("uri", "")
        if uri.startswith("data:"):
            bufs.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            bufs.append(open(os.path.join(base, uri), "rb").read())
    return j, bufs


def read_acc(j, bufs, idx):
    a = j["accessors"][idx]
    bv = j["bufferViews"][a["bufferView"]]
    buf = bufs[bv["buffer"]]
    dt, _ = COMP[a["componentType"]]
    n = NCOMP[a["type"]]
    isz = np.dtype(dt).itemsize
    stride = bv.get("byteStride", isz * n)
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    count = a["count"]
    raw = np.frombuffer(buf, dtype=np.uint8, count=count * stride, offset=off)
    if stride == isz * n:
        arr = raw.view(np.dtype(dt)).reshape(count, n).copy()
    else:
        arr = np.zeros((count, n), dtype=np.dtype(dt))
        for i in range(count):
            arr[i] = np.frombuffer(buf, dtype=dt, count=n, offset=off + i * stride)
    if n == 1:
        arr = arr[:, 0]
    return arr


def read_float_acc(j, bufs, idx):
    a = j["accessors"][idx]
    arr = read_acc(j, bufs, idx).astype(np.float64)
    if a.get("normalized") and a["componentType"] != 5126:
        arr /= {5121: 255.0, 5123: 65535.0, 5120: 127.0, 5122: 32767.0}[a["componentType"]]
    return arr


def joint_names(j, bufs):
    skin = j["skins"][0]
    return [j["nodes"][i].get("name") for i in skin["joints"]]


# ---------------------------------------------------------------------------------------------
# Geometry extraction / merging
# ---------------------------------------------------------------------------------------------
def extract_prim(j, bufs, prim, master_joints, joint_map=None):
    A = prim["attributes"]
    pos = read_float_acc(j, bufs, A["POSITION"]).astype(np.float32)
    nor = read_float_acc(j, bufs, A["NORMAL"]).astype(np.float32) if "NORMAL" in A else np.zeros_like(pos)
    uv = read_float_acc(j, bufs, A["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in A else np.zeros((len(pos), 2), np.float32)
    if joint_map is None:
        joint_map = list(range(len(master_joints)))
    J = read_acc(j, bufs, A["JOINTS_0"]).astype(np.int32).reshape(len(pos), 4)
    W = read_float_acc(j, bufs, A["WEIGHTS_0"]).astype(np.float64).reshape(len(pos), 4)
    if "indices" in prim:
        idx = read_acc(j, bufs, prim["indices"]).astype(np.uint32).reshape(-1)
    else:
        idx = np.arange(len(pos), dtype=np.uint32)
    # Remap joints by name into master order and drop zero-weight junk joints.
    Jm = np.zeros_like(J)
    for c in range(4):
        col = J[:, c]
        Jm[:, c] = np.array([joint_map[x] if 0 <= x < len(joint_map) and joint_map[x] >= 0 else 0 for x in col], dtype=np.int32)
    wsum = W.sum(axis=1, keepdims=True)
    W = np.where(wsum > 1e-6, W / np.maximum(wsum, 1e-6), np.array([1.0, 0.0, 0.0, 0.0]))
    return {"pos": pos, "nor": nor, "uv": uv, "joints": Jm, "weights": W, "idx": idx, "src_weights": W}


def concat_parts(parts):
    pos, nor, uv, joints, weights, idx = [], [], [], [], [], []
    off = 0
    for p in parts:
        pos.append(p["pos"]); nor.append(p["nor"]); uv.append(p["uv"])
        joints.append(p["joints"]); weights.append(p["weights"])
        idx.append(p["idx"].astype(np.uint32) + off)
        off += len(p["pos"])
    return {
        "pos": np.concatenate(pos, 0), "nor": np.concatenate(nor, 0), "uv": np.concatenate(uv, 0),
        "joints": np.concatenate(joints, 0), "weights": np.concatenate(weights, 0),
        "idx": np.concatenate(idx, 0),
    }


def collect_outfit(path, master_joints):
    j, bufs = load_gltf(path)
    jn = joint_names(j, bufs)
    jmap = [master_joints.index(nm) if nm in master_joints else 0 for nm in jn]
    parts = []
    for m in j["meshes"]:
        for prim in m["primitives"]:
            parts.append(extract_prim(j, bufs, prim, master_joints, jmap))
    return concat_parts(parts)


def collect_node_mesh(path, master_joints, material_contains=None, head_split=False, node_name=None):
    j, bufs = load_gltf(path)
    jn = joint_names(j, bufs)
    jmap = [master_joints.index(nm) if nm in master_joints else 0 for nm in jn]
    parts = []
    head_i = master_joints.index("Head")
    neck_i = master_joints.index("neck_01")
    for ni, n in enumerate(j["nodes"]):
        if "mesh" not in n:
            continue
        if node_name is not None and n.get("name") != node_name:
            continue
        m = j["meshes"][n["mesh"]]
        for prim in m["primitives"]:
            mi = prim.get("material")
            mname = j["materials"][mi].get("name", "") if mi is not None else ""
            if material_contains is not None and material_contains not in mname:
                continue
            p = extract_prim(j, bufs, prim, master_joints, jmap)
            if head_split:
                hw = np.zeros(len(p["pos"]))
                for c in range(4):
                    hw += p["weights"][:, c] * ((p["joints"][:, c] == head_i) | (p["joints"][:, c] == neck_i))
                tri = p["idx"].reshape(-1, 3)
                keep_tri = (hw[tri].min(axis=1) >= 0.45) & (p["pos"][tri, 1].min(axis=1) > 1.47)
                tri = tri[keep_tri]
                used = np.unique(tri.reshape(-1))
                remap = np.full(len(p["pos"]), -1, dtype=np.int64)
                remap[used] = np.arange(len(used))
                p = {
                    "pos": p["pos"][used], "nor": p["nor"][used], "uv": p["uv"][used],
                    "joints": p["joints"][used], "weights": p["weights"][used],
                    "idx": remap[tri].reshape(-1).astype(np.uint32),
                }
            parts.append(p)
    return concat_parts(parts) if parts else None


# ---------------------------------------------------------------------------------------------
# Textures
# ---------------------------------------------------------------------------------------------
def encode_image(path, size, quality=82, mode="RGB"):
    im = Image.open(path)
    if mode == "RGB":
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (0, 0, 0) if im.mode != "P" else (0, 0, 0))
            im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
    if im.width != size or im.height != size:
        im = im.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    if mode == "RGBA":
        im.save(buf, "PNG", optimize=True)
        return buf.getvalue(), "image/png"
    im.save(buf, "WEBP", quality=quality, method=6)
    return buf.getvalue(), "image/webp"


def make_orm(rough_path, out_size):
    im = Image.open(rough_path).convert("L").resize((out_size, out_size), Image.LANCZOS)
    r = np.asarray(im, dtype=np.uint8)
    orm = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    orm[:, :, 0] = 255          # AO (unused)
    orm[:, :, 1] = r            # roughness
    orm[:, :, 2] = 0            # metallic
    buf = io.BytesIO()
    Image.fromarray(orm).save(buf, "WEBP", quality=82, method=6)
    return buf.getvalue(), "image/webp"


# ---------------------------------------------------------------------------------------------
# GLB writing
# ---------------------------------------------------------------------------------------------
class Glb:
    def __init__(self):
        self.bin = bytearray()
        self.j = {
            "asset": {"version": "2.0", "generator": "vespera build_character_pack.py (Quaternius CC0)"},
            "extensionsUsed": ["KHR_mesh_quantization"],
            "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [], "meshes": [], "skins": [], "materials": [],
            "textures": [], "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
            "accessors": [], "bufferViews": [], "buffers": [],
        }
        self._node_keys = {}

    def align(self):
        while len(self.bin) % 4:
            self.bin.append(0)

    def view(self, data, target=None):
        self.align()
        off = len(self.bin)
        self.bin.extend(data)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        self.j["bufferViews"].append(bv)
        return len(self.j["bufferViews"]) - 1

    def acc(self, arr, atype, comp=5126, normalized=False, minmax=False, stride=None, target=34962):
        arr = np.asarray(arr)
        if arr.ndim == 1 and atype == "SCALAR":
            pass
        elif arr.ndim == 1:
            arr = arr.reshape(-1, NCOMP[atype])
        raw = arr.astype({5126: "<f4", 5123: "<u2", 5121: "u1", 5120: "i1", 5125: "<u4"}[comp]).tobytes()
        bv = self.view(raw, target)
        if stride is not None:
            self.j["bufferViews"][bv]["byteStride"] = stride
        a = {"bufferView": bv, "componentType": comp, "count": int(arr.shape[0]), "type": atype}
        if normalized:
            a["normalized"] = True
        if minmax:
            if arr.ndim == 1:
                a["min"] = [float(arr.min())]
                a["max"] = [float(arr.max())]
            else:
                a["min"] = [float(x) for x in arr.min(axis=0)]
                a["max"] = [float(x) for x in arr.max(axis=0)]
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def acc_packed(self, arr, atype, comp=5126, minmax=False):
        arr = np.asarray(arr)
        if arr.ndim == 1 and atype != "SCALAR":
            arr = arr.reshape(-1, NCOMP[atype])
        raw = arr.astype({5126: "<f4", 5123: "<u2", 5121: "u1", 5120: "i1", 5125: "<u4"}[comp]).tobytes()
        off = len(self.bin)
        self.bin.extend(raw)
        a = {"componentType": comp, "count": int(arr.shape[0]), "type": atype, "_off": off}
        if minmax:
            if arr.ndim == 1:
                a["min"] = [float(arr.min())]; a["max"] = [float(arr.max())]
            else:
                a["min"] = [float(x) for x in arr.min(axis=0)]; a["max"] = [float(x) for x in arr.max(axis=0)]
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def pack_packed_accessors(self):
        while len(self.bin) % 4:
            self.bin.append(0)
        self.j["bufferViews"].append({"buffer": 0, "byteOffset": 0, "byteLength": len(self.bin)})
        for a in self.j["accessors"]:
            if "_off" in a:
                a["bufferView"] = len(self.j["bufferViews"]) - 1
                a["byteOffset"] = a.pop("_off")

    def texture(self, img_bytes, mime, name):
        bv = self.view(img_bytes)
        self.j["images"].append({"bufferView": bv, "mimeType": mime, "name": name})
        src = len(self.j["images"]) - 1
        tex = {"sampler": 0, "source": src}
        if mime == "image/webp":
            if "EXT_texture_webp" not in self.j["extensionsUsed"]:
                self.j["extensionsUsed"].append("EXT_texture_webp")
            tex["extensions"] = {"EXT_texture_webp": {"source": src}}
        self.j["textures"].append(tex)
        return len(self.j["textures"]) - 1

    def add_node(self, key, node):
        self.j["nodes"].append(node)
        idx = len(self.j["nodes"]) - 1
        self._node_keys[key] = idx
        return idx

    def write(self, path):
        self.j["buffers"] = [{"byteLength": len(self.bin)}]
        jb = json.dumps(self.j, separators=(",", ":")).encode("utf-8")
        while len(jb) % 4:
            jb += b" "
        self.align()
        total = 12 + 8 + len(jb) + 8 + len(self.bin)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total))
            f.write(struct.pack("<II", len(jb), 0x4E4F534A))
            f.write(jb)
            f.write(struct.pack("<II", len(self.bin), 0x004E4942))
            f.write(self.bin)


def build_character_glb(model_key, outfit_path, outfit_colorways, base_path, base_tex_dir, hair_path, hair_tex_idx, master_joints, ibm, out_path):
    # Outfit + head + eyes + brows + hair
    outfit = collect_outfit(outfit_path, master_joints)
    head = collect_node_mesh(base_path, master_joints, material_contains="Superhero", head_split=True)
    eyes = collect_node_mesh(base_path, master_joints, material_contains="Eyes")
    brows = collect_node_mesh(base_path, master_joints, material_contains="Hair_")
    hair = collect_node_mesh(hair_path, master_joints)
    hair_all = concat_parts([brows, hair]) if hair is not None else brows

    g = Glb()
    # --- nodes: Armature at index 0; joints 1..65; one skinned mesh node ---
    jnodes = load_gltf(outfit_path)[0]
    arm_src = next(n for n in jnodes["nodes"] if n.get("name") == "Armature")
    j_by_name = {n.get("name"): n for n in jnodes["nodes"]}
    g.add_node("Armature", {"name": "Armature", "children": []})
    joint_idx = {}
    for nm in master_joints:
        joint_idx[nm] = g.add_node("j:" + nm, {"name": nm})
    for nm in master_joints:
        src = j_by_name[nm]
        dst = g.j["nodes"][joint_idx[nm]]
        for k in ("translation", "rotation", "scale"):
            if k in src:
                dst[k] = src[k]
        kids = [joint_idx[jnodes["nodes"][c].get("name")] for c in src.get("children", []) if jnodes["nodes"][c].get("name") in joint_idx]
        if kids:
            dst["children"] = kids
    root_joint = joint_idx.get("root")
    mesh_node = g.add_node("Mesh", {"name": model_key + "_Mesh", "mesh": 0, "skin": 0})
    g.j["nodes"][0]["children"] = ([root_joint] if root_joint is not None else []) + [mesh_node]
    g.j["skins"].append({"name": "Armature", "joints": [joint_idx[nm] for nm in master_joints], "inverseBindMatrices": g.acc(ibm.astype(np.float32), "MAT4", 5126)})

    # --- materials + textures ---
    def mat(name, alb_t, nrm_t, orm_t, factor=(1, 1, 1, 1), rough=1.0, metal=0.0, double=False):
        m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": list(factor), "roughnessFactor": rough, "metallicFactor": metal}}
        if alb_t is not None:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": alb_t}
        if orm_t is not None:
            m["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": orm_t}
        if nrm_t is not None:
            m["normalTexture"] = {"index": nrm_t}
        if double:
            m["doubleSided"] = True
        g.j["materials"].append(m)
        return len(g.j["materials"]) - 1

    # Outfit normal / ORM (shared)
    t_on = g.texture(*encode_image(outfit_colorways["normal"], 512, 88), "outfit_normal")
    t_oo = g.texture(*encode_image(outfit_colorways["orm"], 512, 82), "outfit_orm")
    outfit_mats = []
    for i, alb_path in enumerate(outfit_colorways["albedo"]):
        t_a = g.texture(*encode_image(alb_path, 1024, 82), f"outfit_albedo_{i}")
        outfit_mats.append(mat(f"outfit_{i}", t_a, t_on, t_oo, double=True))
    # Skin (base character head)
    gender = "Male" if "Male" in base_path else "Female"
    skin_alb = base_tex_dir["skin_%s" % gender.lower()]
    skin_nrm = base_tex_dir["skin_nrm_%s" % gender.lower()]
    skin_rgh = base_tex_dir["skin_rgh_%s" % gender.lower()]
    t_sa = g.texture(*encode_image(skin_alb, 512, 82), "skin_albedo")
    t_sn = g.texture(*encode_image(skin_nrm, 512, 88), "skin_normal")
    t_so = g.texture(*make_orm(skin_rgh, 512), "skin_orm")
    skin_mat = mat("skin", t_sa, t_sn, t_so, metal=0.0)
    # Eyes
    t_eye = g.texture(*encode_image(base_tex_dir["eye"], 128, 88), "eye")
    eye_mat = mat("eyes", t_eye, None, None, rough=0.22, double=True)
    # Hair (+ brows)
    hc = "T_Hair_1" if hair_tex_idx == 1 else "T_Hair_2"
    t_ha = g.texture(*encode_image(os.path.join(base_tex_dir["hair_dir"], hc + "_BaseColor.png"), 512, 82), "hair_albedo")
    t_hn = g.texture(*encode_image(os.path.join(base_tex_dir["hair_dir"], hc + "_Normal.png"), 256, 88), "hair_normal")
    hair_mat = mat("hair", t_ha, t_hn, None, rough=0.72, double=True)

    # --- primitives ---
    prims = []
    for part, mat_idx, nm in [(outfit, outfit_mats[0], "outfit"), (head, skin_mat, "head"), (eyes, eye_mat, "eyes"), (hair_all, hair_mat, "hair")]:
        if part is None:
            continue
        pos = part["pos"].astype(np.float32)
        nor = part["nor"].astype(np.float32)
        nl = np.linalg.norm(nor, axis=1, keepdims=True)
        nor = nor / np.maximum(nl, 1e-6)
        uv = np.mod(part["uv"].astype(np.float64), 1.0)
        W = part["weights"].astype(np.float64)
        # uint8 weights sum to 255
        W8 = np.floor(W * 255.0 + 0.5).astype(np.int32)
        diff = 255 - W8.sum(axis=1)
        for r in range(len(W8)):
            if diff[r] != 0:
                idxm = int(np.argmax(W8[r]))
                W8[r, idxm] += diff[r]
        W8 = np.clip(W8, 0, 255).astype(np.uint8)
        J = part["joints"].astype(np.uint8)
        # normal: int8 VEC3 in a 4-byte stride
        N8 = np.clip(np.round(nor * 127.0), -127, 127).astype(np.int8)
        nbuf = np.zeros((len(pos), 4), dtype=np.int8)
        nbuf[:, :3] = N8
        n_view = g.view(nbuf.tobytes(), 34962)
        g.j["bufferViews"][n_view]["byteStride"] = 4
        g.j["accessors"].append({"bufferView": n_view, "componentType": 5120, "normalized": True, "count": len(pos), "type": "VEC3"})
        a_nor = len(g.j["accessors"]) - 1
        a_pos = g.acc(pos, "VEC3", 5126, minmax=True)
        u16 = np.clip(np.round(uv * 65535.0), 0, 65535).astype(np.uint16)
        a_uv = g.acc(u16, "VEC2", 5123, normalized=True)
        a_j = g.acc(J, "VEC4", 5121)
        a_w = g.acc(W8, "VEC4", 5121, normalized=True)
        idx = part["idx"].astype(np.uint32)
        if len(pos) <= 65535:
            a_i = g.acc(idx.astype(np.uint16), "SCALAR", 5123, target=34963)
        else:
            a_i = g.acc(idx, "SCALAR", 5125, target=34963)
        prim = {"attributes": {"POSITION": a_pos, "NORMAL": a_nor, "TEXCOORD_0": a_uv, "JOINTS_0": a_j, "WEIGHTS_0": a_w},
                "indices": a_i, "material": mat_idx, "mode": 4}
        if nm == "outfit":
            prim["extras"] = {"colorways": outfit_mats}
        prims.append(prim)
    g.j["meshes"].append({"name": model_key, "primitives": prims})
    g.write(out_path)
    return {"prims": [(p["attributes"]["POSITION"],) for p in prims], "meshes": len(prims),
            "verts": sum(g.j["accessors"][p["attributes"]["POSITION"]]["count"] for p in prims),
            "tris": sum(g.j["accessors"][p["indices"]]["count"] // 3 for p in prims)}


# ---------------------------------------------------------------------------------------------
# Animation GLB
# ---------------------------------------------------------------------------------------------
def slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1
        d = -d
    if d > 0.9995:
        r = q0 + t * (q1 - q0)
        return r / np.linalg.norm(r)
    th0 = math.acos(max(-1.0, min(1.0, d)))
    th = th0 * t
    s0 = math.sin(th0 - th) / math.sin(th0)
    s1 = math.sin(th) / math.sin(th0)
    return q0 * s0 + q1 * s1


def simplify_track(times, vals, is_rot, tol):
    n = len(times)
    if n <= 2:
        return times, vals
    if is_rot:
        vals = vals.copy()
        for i in range(1, n):
            if np.dot(vals[i - 1], vals[i]) < 0:
                vals[i] = -vals[i]
    keep = [0]
    i = 0
    while i < n - 1:
        best = i + 1
        j = min(n - 1, i + 64)
        # grow window while error stays within tolerance
        while j > i + 1:
            ok = True
            for k in range(i + 1, j):
                u = (times[k] - times[i]) / max(1e-9, times[j] - times[i])
                if is_rot:
                    q = slerp(vals[i], vals[j], u)
                    d = abs(float(np.dot(q, vals[k])))
                    err = 2 * math.acos(max(-1.0, min(1.0, d)))
                else:
                    v = vals[i] + (vals[j] - vals[i]) * u
                    err = float(np.linalg.norm(v - vals[k]))
                if err > tol:
                    ok = False
                    break
            if ok:
                best = j
                break
            j -= 1
        # ensure at least i+1
        if best <= i:
            best = i + 1
        keep.append(best)
        i = best
    keep = sorted(set(keep))
    return times[keep], vals[keep]


def build_anim_glb(ual1_path, ual2_path, master_joints, out_path):
    libs = {1: load_glb(ual1_path), 2: load_glb(ual2_path)}
    g = Glb()
    # Nodes: Armature + 65 joints (rest pose from UAL1)
    j1, b1 = libs[1]
    j_by_name = {n.get("name"): n for n in j1["nodes"]}
    g.add_node("Armature", {"name": "Armature", "children": []})
    joint_idx = {}
    for nm in master_joints:
        joint_idx[nm] = g.add_node("j:" + nm, {"name": nm})
    for nm in master_joints:
        src = j_by_name[nm]
        dst = g.j["nodes"][joint_idx[nm]]
        for k in ("translation", "rotation", "scale"):
            if k in src:
                dst[k] = src[k]
        kids = [joint_idx[j1["nodes"][c].get("name")] for c in src.get("children", []) if j1["nodes"][c].get("name") in joint_idx]
        if kids:
            dst["children"] = kids
    if "root" in joint_idx:
        g.j["nodes"][0]["children"] = [joint_idx["root"]]
    g.j["meshes"] = []
    g.j["skins"] = []
    g.j["materials"] = []
    g.j["textures"] = []
    g.j["images"] = []
    g.j["samplers"] = []
    g.j["animations"] = []

    rest_t = {nm: np.array(j_by_name[nm].get("translation", [0, 0, 0]), dtype=np.float64) for nm in master_joints}
    rest_r = {nm: np.array(j_by_name[nm].get("rotation", [0, 0, 0, 1]), dtype=np.float64) for nm in master_joints}
    rest_r = {nm: v / max(1e-9, np.linalg.norm(v)) for nm, v in rest_r.items()}

    stats = []
    for lname, libno in CLIPS:
        # find clip in either library
        found = None
        for lib in ([1, 2] if libno == 0 else [libno, 3 - libno]):
            jl, bl = libs[lib]
            for a in jl["animations"]:
                if a.get("name") == lname:
                    found = (jl, bl, a)
                    break
            if found:
                break
        if not found:
            raise RuntimeError("missing clip " + lname)
        jl, bl, a = found
        node_names = [n.get("name") for n in jl["nodes"]]
        channels = []
        samplers = []
        raw_bytes = 0
        for ch in a["channels"]:
            nm = node_names[ch["target"]["node"]]
            if nm not in joint_idx:
                continue
            path = ch["target"]["path"]
            smp = a["samplers"][ch["sampler"]]
            times = read_float_acc(jl, bl, smp["input"]).astype(np.float64).reshape(-1)
            vals = read_float_acc(jl, bl, smp["output"]).astype(np.float64)
            interp = smp.get("interpolation", "LINEAR")
            if interp != "LINEAR":
                # convert or fall back: keep as LINEAR only if safe; these libs are LINEAR
                raise RuntimeError("unsupported interpolation " + interp)
            if path == "scale":
                if np.max(np.abs(vals - 1.0)) < 1e-4:
                    continue
                times2, vals2 = simplify_track(times, vals, False, 0.002)
            elif path == "translation":
                rest = rest_t[nm]
                if np.max(np.linalg.norm(vals - rest, axis=1)) < 2e-4:
                    continue
                if np.max(np.ptp(vals, axis=0)) < 1e-4:
                    times2, vals2 = times[:1], vals[:1]
                else:
                    times2, vals2 = simplify_track(times, vals, False, 0.003)
            elif path == "rotation":
                # Skip channels that hold the node's rest rotation for the whole clip.
                dots = np.abs(vals @ rest_r[nm])
                if np.max(1.0 - np.clip(dots, 0.0, 1.0)) < 2e-6 and np.max(np.ptp(vals, axis=0)) < 1e-4:
                    continue
                if np.max(np.ptp(vals, axis=0)) < 1e-5:
                    times2, vals2 = times[:1], vals[:1]
                else:
                    times2, vals2 = simplify_track(times, vals, True, 0.014)
            else:
                continue
            if len(times2) == 0:
                continue
            a_in = g.acc_packed(times2.astype(np.float32), "SCALAR", 5126, minmax=True)
            a_out = g.acc_packed(vals2.astype(np.float32), "VEC4" if path == "rotation" else "VEC3", 5126)
            samplers.append({"input": a_in, "output": a_out, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": joint_idx[nm], "path": path}})
            raw_bytes += len(times2) * 4 + vals2.size * 4
        g.j["animations"].append({"name": lname, "channels": channels, "samplers": samplers})
        stats.append((lname, len(channels), raw_bytes // 1024))
    g.pack_packed_accessors()
    g.write(out_path)
    return stats


# ---------------------------------------------------------------------------------------------
# Source discovery
# ---------------------------------------------------------------------------------------------
def find_file_contains(root, parts):
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            if all(s in p for s in parts):
                return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", required=True, help="folder with extracted Quaternius Standard packs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "retina", "models"))
    args = ap.parse_args()
    packs = os.path.abspath(args.packs)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    outfit_gltf_dir = None
    for dp, dn, fn in os.walk(packs):
        if "/Legacy/" in dp:
            continue
        if dp.endswith("Exports/glTF (Godot-Unreal)/Outfits") and "Male_Peasant.gltf" in fn:
            outfit_gltf_dir = dp
            break
    if not outfit_gltf_dir:
        raise SystemExit("outfits glTF folder not found under " + packs)
    outfit_pack_root = outfit_gltf_dir.rsplit("/Exports/", 1)[0]
    outfits_pack_dir = os.path.dirname(outfit_pack_root)
    tex_peasant = os.path.join(outfit_pack_root, "Textures", "Peasant")
    tex_ranger = os.path.join(outfit_pack_root, "Textures", "Ranger")

    base_dir = None
    for dp, dn, fn in os.walk(packs):
        if dp.endswith("Base Characters/Godot - UE") and "Superhero_Male_FullBody.gltf" in fn:
            base_dir = dp
            break
    base_root = base_dir.rsplit("/Base Characters/", 1)[0] + "/Base Characters"
    hair_dir = None
    for dp, dn, fn in os.walk(packs):
        if dp.endswith("Hairstyles/Rigged to Head Bone/glTF (Godot -Unreal)") and "Hair_Long.gltf" in fn:
            hair_dir = dp
            break
    hair_tex_dir = os.path.join(os.path.dirname(base_root), "Hairstyles", "Textures")

    ual1 = find_file_contains(packs, ["UAL1_Standard.glb"])
    ual2 = find_file_contains(packs, ["UAL2_Standard.glb"])
    print("outfits:", outfit_gltf_dir)
    print("base:", base_dir)
    print("hair:", hair_dir)
    print("anim:", ual1, ual2)

    master_j, master_bufs = load_gltf(os.path.join(outfit_gltf_dir, "Male_Peasant.gltf"))
    master_joints = joint_names(master_j, master_bufs)
    ibm = read_float_acc(master_j, master_bufs, master_j["skins"][0]["inverseBindMatrices"]).astype(np.float32)
    ibm = ibm.reshape(-1, 16)

    base_tex_dir = {
        "skin_male": os.path.join(base_root, "Textures", "T_Superhero_Male_Ligh.png"),
        "skin_female": os.path.join(base_root, "Textures", "T_Superhero_Female_Light_BaseColor.png"),
        "skin_nrm_male": os.path.join(base_dir, "T_Superhero_Male_Normal.png"),
        "skin_nrm_female": os.path.join(base_dir, "T_Superhero_Female_Normal.png"),
        "skin_rgh_male": os.path.join(base_dir, "T_Superhero_Male_Roughness.png"),
        "skin_rgh_female": os.path.join(base_dir, "T_Superhero_Female_Roughness.png"),
        "eye": os.path.join(base_dir, "T_Eye_Brown.png"),
        "hair_dir": hair_tex_dir,
    }

    manifest = {"version": 1, "rig": "Quaternius universal humanoid (65 joints)", "models": {}, "animations": {}}
    total = 0
    for key, outfit_file, gender, hair_file, hair_idx in MODELS:
        is_ranger = "Ranger" in outfit_file
        tex_dir = tex_ranger if is_ranger else tex_peasant
        base_name = "Peasant" if not is_ranger else "Ranger"
        colorways = {
            "albedo": [
                os.path.join(outfit_gltf_dir, f"T_{base_name}_BaseColor.png"),
                os.path.join(tex_dir, f"T_{base_name}_2_BaseColor.png"),
                os.path.join(tex_dir, f"T_{base_name}_3_BaseColor.png"),
            ],
            "normal": os.path.join(outfit_gltf_dir, f"T_{base_name}_Normal.png"),
            "orm": os.path.join(outfit_gltf_dir, f"T_{base_name}_ORM.png"),
        }
        out_path = os.path.join(out, key + ".glb")
        info = build_character_glb(
            key, os.path.join(outfit_gltf_dir, outfit_file), colorways,
            os.path.join(base_dir, "Superhero_%s_FullBody.gltf" % gender), base_tex_dir,
            os.path.join(hair_dir, hair_file), hair_idx, master_joints, ibm, out_path,
        )
        sz = os.path.getsize(out_path)
        total += sz
        manifest["models"][key] = {"file": key + ".glb", "outfit": base_name.lower(), "gender": gender.lower(),
                                   "colorways": 3, "bytes": sz, "tris": info["tris"]}
        print(f"{key}.glb  {sz // 1024} KB  tris={info['tris']} verts={info['verts']} prims={info['meshes']}")

    anim_path = os.path.join(out, "anim.glb")
    stats = build_anim_glb(ual1, ual2, master_joints, anim_path)
    asz = os.path.getsize(anim_path)
    total += asz
    manifest["animations"] = {"file": "anim.glb", "bytes": asz, "clips": [s[0] for s in stats]}
    print(f"anim.glb {asz // 1024} KB clips={len(stats)}")
    for nm, chans, kb in stats:
        print(f"   {nm:24} {chans:3} channels {kb:4} KB raw")
    manifest["totalBytes"] = total
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2)
    print(f"total {total / 1024:.0f} KB ({total / 1048576:.2f} MB)")


if __name__ == "__main__":
    main()
