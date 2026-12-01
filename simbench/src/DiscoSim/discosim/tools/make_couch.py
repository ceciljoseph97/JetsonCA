"""Procedural 3-seat couch (CC0, made here) -> assets/props/couch_3seat.glb (flat PBR colours, no textures).

    python -m discosim.tools.make_couch [--out assets/props/couch_3seat.glb]
Local frame (DiscoSim, z-up): floor at z 0, centred, seat facing +x, backrest at -x, 2.0 m wide (y), 0.9 m deep (x)."""
from __future__ import annotations
import argparse, json, struct
from pathlib import Path
import numpy as np

FABRIC, CUSHION, WOOD = (0.24, 0.29, 0.37, 1.0), (0.30, 0.36, 0.45, 1.0), (0.33, 0.21, 0.12, 1.0)


def box(lo, hi):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    V = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float32)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.uint32)
    return V, F


def parts():
    P = {"fabric": [], "cushion": [], "wood": []}
    P["fabric"] += [box([-0.45, -1.0, 0.10], [0.45, 1.0, 0.40]), box([-0.45, -1.0, 0.40], [-0.25, 1.0, 0.86]),
                    box([-0.45, -1.0, 0.40], [0.45, -0.85, 0.62]), box([-0.45, 0.85, 0.40], [0.45, 1.0, 0.62])]
    for k in range(3):
        y0 = -0.85 + k * 0.5667; P["cushion"].append(box([-0.25, y0 + 0.01, 0.40], [0.44, y0 + 0.5567, 0.49]))
        P["cushion"].append(box([-0.26, y0 + 0.02, 0.49], [-0.12, y0 + 0.5467, 0.80]))
    for x in (-0.40, 0.40):
        for y in (-0.95, 0.95): P["wood"].append(box([x - 0.03, y - 0.03, 0.0], [x + 0.03, y + 0.03, 0.10]))
    return P


def write_glb(path, P):
    to_gltf = lambda V: V[:, [0, 2, 1]] * np.array([1, 1, -1], np.float32)        # z-up (x, y, z) -> glTF y-up (x, z, -y)
    blob = b""; views, accs, prims, mats = [], [], [], []
    for mi, (name, col) in enumerate((("fabric", FABRIC), ("cushion", CUSHION), ("wood", WOOD))):
        Vs, Fs, n = [], [], 0
        for V, F in P[name]: Vs.append(V); Fs.append(F + n); n += len(V)
        V = to_gltf(np.concatenate(Vs)).astype(np.float32); F = np.concatenate(Fs).astype(np.uint32).ravel()
        for arr, target, comp, typ in ((V, 34962, 5126, "VEC3"), (F, 34963, 5125, "SCALAR")):
            while len(blob) % 4: blob += b"\0"
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes, "target": target}); blob += arr.tobytes()
            a = {"bufferView": len(views) - 1, "componentType": comp, "count": len(arr) if typ == "VEC3" else arr.size, "type": typ}
            if typ == "VEC3": a.update(min=V.min(0).tolist(), max=V.max(0).tolist())
            accs.append(a)
        prims.append({"attributes": {"POSITION": len(accs) - 2}, "indices": len(accs) - 1, "material": mi})
        mats.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": list(col), "metallicFactor": 0.0, "roughnessFactor": 0.9}})
    while len(blob) % 4: blob += b"\0"
    j = {"asset": {"version": "2.0", "generator": "DiscoSim make_couch"}, "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"mesh": 0, "name": "couch_3seat"}], "meshes": [{"primitives": prims}], "materials": mats,
         "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(j).encode(); js += b" " * ((4 - len(js) % 4) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js \
        + struct.pack("<II", len(blob), 0x004E4942) + blob
    Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_bytes(out); return path


def main(argv=None):
    from discosim import ROOT
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "assets" / "props" / "couch_3seat.glb")); a = ap.parse_args(argv)
    print("couch ->", write_glb(a.out, parts()))


if __name__ == "__main__":
    main()
