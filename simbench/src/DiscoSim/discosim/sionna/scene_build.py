"""Build a lab-like room + walker meshes + sensor rig for Sionna RT and Blender.

Output folder (default scenes/lab_walk):
  meshes/*.ply   static room boxes + one ellipsoid per body segment (local frame)
  scene.xml      Mitsuba/Sionna scene (radio materials at 60.75 GHz)
  rig.json       radar + camera poses, chirp config, material table

Geometry mirrors the recorded lab: camera + radar at desk height looking down
the room, metal cabinets on the right, desk on the left, person walking along
the boresight between ~0.9 m and ~4.3 m.
"""
from __future__ import annotations
import argparse, json, struct
from pathlib import Path
import numpy as np
from discosim.avatar.walker import Body, SEGMENTS, seg_axes, ellipsoid_mesh

C0 = 299_792_458.0
FC = 60.75e9
# skin at 60 GHz (Gabriel model): eps' ~ 8.0, eps'' ~ 10.9 -> sigma = eps'' * w * eps0
SKIN_EPS, SKIN_SIGMA = 8.0, 10.9 * 2 * np.pi * FC * 8.854e-12

# exact BGT60TR13C "safe" sequence (from ifxradarsdk sequence_from_metrics)
CHIRP_SAFE = dict(num_chirps=32, chirp_rep_s=503.5566e-6, num_samples=64, sample_rate_hz=1.0e6,
                  f0_hz=60.250346e9, f1_hz=61.249654e9, num_rx=3, frame_rate_hz=3.0)


def write_ply(path: Path, V: np.ndarray, F: np.ndarray):
    V = np.asarray(V, "<f4"); F = np.asarray(F, "<i4")
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(V.tobytes())
        for tri in F:
            f.write(struct.pack("<B3i", 3, *tri))


def box(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], np.float32)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int32)
    return V, F


ROOM = {  # name: (lo, hi, material)
    "floor":      ((-0.6, -3.1, -0.2), (6.7, 3.1, 0.0), "concrete"),
    "ceiling":    ((-0.6, -3.1, 3.0), (6.7, 3.1, 3.2), "ceiling_board"),
    "wall_back":  ((6.5, -3.1, 0.0), (6.7, 3.1, 3.0), "concrete"),
    "wall_front": ((-0.6, -3.1, 0.0), (-0.45, 3.1, 3.0), "plasterboard"),
    "wall_left":  ((-0.6, 2.95, 0.0), (6.7, 3.1, 3.0), "plasterboard"),
    "wall_right": ((-0.6, -3.1, 0.0), (6.7, -2.95, 3.0), "concrete"),
    "cabinets":   ((1.2, -2.95, 0.0), (6.0, -2.35, 2.1), "metal"),
    "desk":       ((3.6, 1.3, 0.70), (5.2, 2.6, 0.76), "wood"),
    "desk_block": ((4.8, 1.3, 0.0), (5.2, 2.6, 0.70), "wood"),
    "chair":      ((3.2, 1.0, 0.0), (3.65, 1.45, 0.95), "wood"),
    "table_sensors": ((-0.35, -0.6, 0.0), (0.25, 0.6, 0.72), "wood"),
}


def chair_mesh(seat_h=0.45):
    """Chair at the origin facing +x (backrest at -x): seat 0.45x0.45, backrest to 0.9 m, 4 legs."""
    parts = [box((-0.22, -0.22, seat_h - 0.04), (0.22, 0.22, seat_h)), box((-0.24, -0.22, seat_h), (-0.20, 0.22, 0.9)),
             box((-0.22, -0.22, 0), (-0.18, -0.18, seat_h - 0.04)), box((0.18, -0.22, 0), (0.22, -0.18, seat_h - 0.04)),
             box((-0.22, 0.18, 0), (-0.18, 0.22, seat_h - 0.04)), box((0.18, 0.18, 0), (0.22, 0.22, seat_h - 0.04))]
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v); F.append(f + n); n += len(v)
    return np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32)


def write_character_parts(out: Path, topo_npz: Path):
    """Split a skinned character (verts at t0, tris, per-vertex part label) into per-part PLYs."""
    d = np.load(topo_npz, allow_pickle=False)
    V0, tris, labels = d["verts"][0], d["tris"], d["labels"].astype(str)
    tri_lab = np.array([max(set(labels[t]), key=list(labels[t]).count) for t in tris])
    parts, save = [], {}
    for p in sorted(set(tri_lab)):
        T = tris[tri_lab == p]
        vidx, inv = np.unique(T.ravel(), return_inverse=True)
        write_ply(out / "meshes" / f"human_{p}.ply", V0[vidx], inv.reshape(-1, 3))
        parts.append(p); save[f"vidx_{p}"] = vidx.astype(np.int32)
    np.savez(out / "human_parts.npz", parts=np.array(parts), **save)
    return parts


def build(out: Path, body: Body, wall_scatter: float = 0.2, character: Path | None = None):
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    mats = {m for *_, m in ROOM.values()}
    xml = ['<scene version="2.1.0">',
           '  <integrator type="path"/>']
    for m in sorted(mats):
        xml.append(f'  <bsdf type="itu-radio-material" id="mat-{m}"><string name="type" value="{m}"/>'
                   f'<float name="thickness" value="0.1"/><float name="scattering_coefficient" value="{wall_scatter}"/></bsdf>')
    xml.append(f'  <bsdf type="radio-material" id="mat-skin"><float name="relative_permittivity" value="{SKIN_EPS}"/>'
               f'<float name="conductivity" value="{SKIN_SIGMA:.3f}"/><float name="scattering_coefficient" value="0.5"/>'
               f'<float name="thickness" value="0.05"/></bsdf>')
    for name, (lo, hi, m) in ROOM.items():
        V, F = box(lo, hi); write_ply(out / "meshes" / f"{name}.ply", V, F)
        xml.append(f'  <shape type="ply" id="{name}"><string name="filename" value="meshes/{name}.ply"/>'
                   f'<ref id="mat-{m}" name="bsdf"/></shape>')
    # movable props (parked under the floor until a scenario places them)
    cv, cf = chair_mesh()
    write_ply(out / "meshes" / "prop_chair.ply", cv + np.array([0, 0, -10.0], np.float32), cf)
    xml.append('  <shape type="ply" id="prop_chair"><string name="filename" value="meshes/prop_chair.ply"/>'
               '<ref id="mat-wood" name="bsdf"/></shape>')
    if character is not None:
        segs = write_character_parts(out, character)
    else:
        segs = SEGMENTS
        axes = seg_axes(body)
        for s in SEGMENTS:
            V, F = ellipsoid_mesh(axes[s]); write_ply(out / "meshes" / f"human_{s}.ply", V, F)
    for s in segs:
        xml.append(f'  <shape type="ply" id="human_{s}"><string name="filename" value="meshes/human_{s}.ply"/>'
                   f'<ref id="mat-skin" name="bsdf"/></shape>')
    xml.append('</scene>')
    (out / "scene.xml").write_text("\n".join(xml))

    lam = C0 / FC
    rig = {
        "fc_hz": FC, "chirp": CHIRP_SAFE, "radar_profile": "safe",
        "radars": {
            # BGT60TR13C: 1 TX, 3 RX in an L (lambda/2). Boresight = look_at.
            "radar1": {"position": [0.0, 0.0, 0.80], "look_at": [3.0, 0.15, 1.05]},
            "radar2": {"position": [0.35, -1.9, 0.90], "look_at": [2.6, 0.15, 1.0]},
        },
        "rx_offsets_m": [[0, 0, 0], [0, lam / 2, 0], [0, 0, lam / 2]],
        "camera": {"position": [0.0, 0.06, 0.86], "look_at": [3.0, 0.1, 1.65], "hfov_deg": 64.0,
                   "width": 224, "height": 224},
        "room": {k: {"lo": v[0], "hi": v[1], "material": v[2]} for k, v in ROOM.items()},
        "body": {"height": body.height, "girth": body.girth},
        "segments": list(segs),
        "human": "character" if character is not None else "ellipsoids",
        "props": ["prop_chair"],
    }
    (out / "rig.json").write_text(json.dumps(rig, indent=1))
    return rig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scenes/lab_walk")
    ap.add_argument("--height", type=float, default=1.75)
    ap.add_argument("--girth", type=float, default=1.15)
    ap.add_argument("--wall-scatter", type=float, default=0.2)
    ap.add_argument("--character", default=None, help="topology npz exported by rig_character (verts, tris, labels)")
    a = ap.parse_args()
    build(Path(a.out), Body(a.height, a.girth), a.wall_scatter, Path(a.character) if a.character else None)
    print("built", a.out)
