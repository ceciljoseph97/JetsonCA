"""Microsoft Rocketbox avatars (MIT) -> DiscoSim rig file (.npz), keeping the artist's skin weights.

The Rocketbox FBX (3ds Max Biped, 'Bip01 ...' bones, one hi-poly skinned mesh, body / head / opacity materials)
is mapped onto DiscoSim's template skeleton (Mixamo names): every Biped bone's weights go to its template bone
(face, eye and jaw bones merge into Head). The template is posed onto the Biped joints (bind_R / bind_p) and its
bone lengths are replaced by the Biped's (rest_p), so mocap, foot IK and the gesture arm IK drive this body with
its own proportions and the mesh deforms with its original weights (no auto-rig, no surface fit).

    python -m discosim.avatar.rocketbox <Rocketbox root or avatar folder or .fbx> [--name rb_business_male_01]
        [--out assets/characters/<name>/rig.npz] [--tile 1024]
    python -m discosim.avatar.rocketbox <Rocketbox root> --list
"""
from __future__ import annotations
import argparse, io, json, re, time
from pathlib import Path
import numpy as np

from discosim.avatar import fbx as fbxio

TEMPLATE = "assets/dad_bod/dad_bod.glb"
CREDIT = ("Microsoft Rocketbox Avatar Library (MIT), github.com/microsoft/Microsoft-Rocketbox; "
          "Gonzalez-Franco et al., Front. Virtual Real. 2020, doi:10.3389/frvir.2020.561558")

FINGERS = {"0": "Thumb", "1": "Index", "2": "Middle", "3": "Ring", "4": "Pinky"}


def template_name(bip):
    """'Bip01 L Finger21' -> 'LeftHandMiddle2'; None for bones without a template counterpart."""
    n = bip.replace("Bip01", "").strip()
    fixed = {"Pelvis": "Hips", "Spine": "Spine", "Spine1": "Spine1", "Spine2": "Spine2", "Spine3": "Spine2",
             "Neck": "Neck", "Neck1": "Neck", "Head": "Head"}
    if n in fixed: return fixed[n]
    m = re.match(r"([LR]) (.+)$", n)
    if not m: return None
    side = "Left" if m.group(1) == "L" else "Right"; part = m.group(2)
    simple = {"Clavicle": "Shoulder", "UpperArm": "Arm", "Forearm": "ForeArm", "Hand": "Hand", "Thigh": "UpLeg",
              "Calf": "Leg", "Foot": "Foot", "Toe0": "ToeBase", "UpArmTwist": "Arm", "ForeTwist": "ForeArm",
              "ForeTwist1": "ForeArm", "Toe01": "ToeBase", "HorseLink": "Leg"}
    if part in simple: return side + simple[part]
    m = re.match(r"Finger(\d)(\d?)$", part)
    if m: return f"{side}Hand{FINGERS[m.group(1)]}{int(m.group(2) or 0) + 1}"
    return None


def _zup(M):
    """FBX global (Y-up, cm) -> DiscoSim (z-up, m)."""
    C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    return C @ M[:3, :3], C @ M[:3, 3] / 100.0


def _rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if c < -0.999999: 
        ax = np.cross(a, [1, 0, 0]); ax = ax if np.linalg.norm(ax) > 1e-6 else np.cross(a, [0, 1, 0])
        ax /= np.linalg.norm(ax); return 2 * np.outer(ax, ax) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _kabsch(P, Q):
    """rotation A minimising sum |A p - q|^2 (rows of P, Q)."""
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def read_fbx(path):
    """-> dict(verts [N,3] m z-up, tris, corner uv [T,3,2], face material, mats, weights {bone: (idx, w)},
    joints {bone: (R, p)}, parent {bone: bone})"""
    s = fbxio.Scene(path)
    if abs(s.unit_cm - 1.0) > 1e-6: raise ValueError(f"unexpected unit scale {s.unit_cm}")
    g = next(o for o in s.obj.values() if o.name == "Geometry" and s.cls(o) == "Mesh")
    mm = s.parents_of(g.props[0], "Model")[0]
    V = g.find("Vertices").props[0].reshape(-1, 3)
    pi = g.find("PolygonVertexIndex").props[0].astype(np.int64)
    ends = np.where(pi < 0)[0]; starts = np.r_[0, ends[:-1] + 1]
    vid = np.where(pi < 0, -pi - 1, pi)
    uvl = g.find("LayerElementUV"); UV = uvl.find("UV").props[0].reshape(-1, 2)
    uvi = uvl.find("UVIndex").props[0] if uvl.find("UVIndex") is not None else np.arange(len(pi))
    assert uvl.find("MappingInformationType").props[0] == "ByPolygonVertex"
    ml = g.find("LayerElementMaterial"); mat_map = ml.find("MappingInformationType").props[0]
    fm = ml.find("Materials").props[0]
    tris, cuv, fmat = [], [], []
    for p, (a, b) in enumerate(zip(starts, ends)):
        for k in range(a + 1, b):                                   # fan
            c = (a, k, k + 1); tris.append(vid[list(c)]); cuv.append(UV[uvi[list(c)]])
            fmat.append(fm[p] if mat_map == "ByPolygon" else fm[0])
    mats = [s.name(m) for m in s.kids_of(mm.props[0], "Material")]
    tex = {}
    for m in s.kids_of(mm.props[0], "Material"):
        for t in s.kids_of(m.props[0], "Texture"):
            fn = t.find("RelativeFilename") or t.find("FileName")
            tex.setdefault(s.name(m), []).append(fn.props[0] if fn else "")
    weights, joints, parent, mesh_M = {}, {}, {}, []
    for c in (o for o in s.obj.values() if o.name == "Deformer" and s.cls(o) == "Cluster"):
        b = s.kids_of(c.props[0], "Model")
        if not b: continue
        name = s.name(b[0])
        TL = c.find("TransformLink").props[0].reshape(4, 4).T; joints[name] = _zup(TL)
        mesh_M.append(TL @ c.find("Transform").props[0].reshape(4, 4).T)     # Max exporter: Transform = TL^-1 @ mesh global
        if c.find("Indexes") is not None: weights[name] = (c.find("Indexes").props[0].astype(np.int64), c.find("Weights").props[0])
    for o in s.obj.values():
        if o.name == "Model" and s.cls(o) in ("LimbNode", "Root", "Null"):
            par = [p for p in s.parents_of(o.props[0], "Model")]
            parent[s.name(o)] = s.name(par[0]) if par else None
    M = np.median(np.array(mesh_M), 0)                          # same for every cluster (checked)
    if np.abs(np.array(mesh_M) - M).max() > 1e-3 * max(1.0, np.abs(M).max()): raise ValueError("clusters disagree on the mesh bind matrix")
    R, t = _zup(M); V = V @ R.T / 100.0 + t                         # mesh local (cm) -> z-up metres
    return dict(verts=V, tris=np.array(tris), cuv=np.array(cuv), fmat=np.array(fmat), mats=mats, tex=tex,
                weights=weights, joints=joints, parent=parent, mesh_name=s.name(mm))


def _atlas(avatar_dir, mats, tex, tile, log):
    """body / head / opacity colour maps -> one RGB atlas (2 x 2 tiles); opacity alpha comes back for face culling."""
    from PIL import Image
    tdir = avatar_dir / "Textures"
    imgs, alpha = [], None
    for m in mats:
        cand = [Path(f).name for f in tex.get(m, [])]
        cand = [c for c in cand if "color" in c.lower()] or cand
        f = next((tdir / c for c in cand if (tdir / c).exists()), None)
        if f is None:                                             # fall back on the naming scheme <id>_<part>_color.tga
            part = m.split("_")[-1]; f = next(iter(sorted(tdir.glob(f"*_{part}_color.*"))), None)
        if f is None: log(f"  no texture for material {m}"); imgs.append(Image.new("RGB", (tile, tile), (128, 128, 128))); continue
        im = Image.open(f)
        if im.mode == "RGBA" and "opacity" in m:
            alpha = np.asarray(im.split()[3].resize((tile, tile)), np.float32) / 255
            rgb = np.asarray(im.convert("RGB").resize((tile, tile)), np.float32)
            a = alpha[..., None]; mean = (rgb * a).sum((0, 1)) / max(a.sum(), 1)
            im = Image.fromarray((rgb * a + mean * (1 - a)).astype(np.uint8))   # bleed hair colour into the transparent texels
        imgs.append(im.convert("RGB").resize((tile, tile), Image.LANCZOS))
    A = Image.new("RGB", (2 * tile, 2 * tile), (0, 0, 0))
    for i, im in enumerate(imgs[:4]): A.paste(im, ((i % 2) * tile, (i // 2) * tile))
    b = io.BytesIO(); A.save(b, "JPEG", quality=90)
    return b.getvalue(), alpha


def build_rig(fbx_path, out, name=None, tile=1024, template=TEMPLATE, log=print, alpha_keep=0.35):
    from discosim import ROOT
    from discosim.avatar.skinned import Avatar
    fbx_path = Path(fbx_path); avatar_dir = fbx_path.parent.parent
    d = read_fbx(fbx_path)
    V, tris, cuv, fmat = d["verts"], d["tris"], d["cuv"], d["fmat"]
    log(f"{fbx_path.name}: {len(V)} points, {len(tris)} triangles, materials {d['mats']}, {len(d['joints'])} bones")
    # ---- texture atlas, UVs (wrap, tile offset), drop see-through opacity cards (eyelash / hair alpha planes)
    texb, alpha = _atlas(avatar_dir, d["mats"], d["tex"], tile, log)
    uv = np.mod(cuv, 1.0)
    keep = np.ones(len(tris), bool)
    op = [i for i, m in enumerate(d["mats"]) if "opacity" in m.lower()]
    if alpha is not None and op:
        for f in np.where(np.isin(fmat, op))[0]:
            c = uv[f]; pts = np.r_[c, c.mean(0, keepdims=True), (c + c.mean(0)) / 2]
            px = np.clip((pts[:, 0] * tile).astype(int), 0, tile - 1); py = np.clip(((1 - pts[:, 1]) * tile).astype(int), 0, tile - 1)
            keep[f] = alpha[py, px].mean() >= alpha_keep
        log(f"  opacity cards: kept {keep[np.isin(fmat, op)].sum()} / {np.isin(fmat, op).sum()} triangles")
    tris, uv, fmat = tris[keep], uv[keep], fmat[keep]
    col = fmat % 2; row = fmat // 2
    uv_at = np.stack([(uv[..., 0] + col[:, None]) / 2, (uv[..., 1] + (1 - row[:, None])) / 2], -1)   # glTF-style v up, row 0 = top
    # split points by UV seam: one vertex per (point, uv)
    key = np.c_[tris.reshape(-1), np.round(uv_at.reshape(-1, 2) * 2 ** 20).astype(np.int64)]
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    pid = uniq[:, 0]; T = inv.reshape(-1, 3)
    UVv = np.zeros((len(uniq), 2), np.float32); UVv[inv] = uv_at.reshape(-1, 2)
    UVv[:, 1] = 1.0 - UVv[:, 1]                          # store glTF convention (v down, like GLB / autorig rigs; render.py flips it)
    # ---- template skeleton and bone map
    av = Avatar(ROOT / template, 1.75)
    base, par_t = av.base, av.jparent; ti = av.index
    joints, parent = d["joints"], d["parent"]
    def mapped(b):                                       # nearest Biped ancestor with a template bone
        while b is not None and template_name(b) not in ti: b = parent.get(b)
        return template_name(b) if b is not None else "Hips"
    # weights -> template bones
    nP = len(V); Wfull = np.zeros((nP, len(base)))
    for b, (idx, w) in d["weights"].items(): np.add.at(Wfull, (idx, ti[mapped(b)]), w)
    unmapped = sorted({b for b in d["weights"] if template_name(b) not in ti and d["weights"][b][1].sum() > 0})
    log(f"  merged into ancestors: {', '.join(x.replace('Bip01 ', '') for x in unmapped) or '-'}")
    zero = Wfull.sum(1) < 1e-6
    if zero.any():                                       # stray unweighted points: copy the nearest weighted point
        ok = np.where(~zero)[0]
        for i in np.where(zero)[0]: Wfull[i] = Wfull[ok[np.argmin(((V[ok] - V[i]) ** 2).sum(1))]]
        log(f"  {zero.sum()} unweighted points took their nearest neighbour's weights")
    K = 4; order = np.argsort(-Wfull, 1)[:, :K]
    Wk = np.take_along_axis(Wfull, order, 1); Wk /= np.maximum(Wk.sum(1, keepdims=True), 1e-9)
    # joint positions of template bones on this body (Biped joint of the bone mapped to it; first one wins)
    q = {}
    for b, (R, p) in joints.items():
        t = template_name(b)
        if t in ti and t not in q: q[t] = p
    z0 = V[:, 2].min()
    # rotations A_k: template rest frame -> this body's bind frame
    n = len(base); A = [None] * n
    ratio = (V[:, 2].max() - z0) / 1.75
    qq = [None] * n
    for k in av.order:
        b = base[k]; pk = par_t[k]
        if b in q: qq[k] = q[b]
        elif pk >= 0: qq[k] = qq[pk] + (A[pk] if A[pk] is not None else np.eye(3)) @ (av.p_rest[k] - av.p_rest[pk]) * ratio
        else: qq[k] = av.p_rest[k] * ratio
        kids = [c for c in range(n) if par_t[c] == k and base[c] in q]
        Ap = A[pk] if pk >= 0 and A[pk] is not None else np.eye(3)
        if b not in q: A[k] = Ap; continue
        if len(kids) >= 2:
            Pm = np.array([av.p_rest[c] - av.p_rest[k] for c in kids]); Qm = np.array([q[base[c]] - q[b] for c in kids])
            Pm /= np.linalg.norm(Pm, axis=1, keepdims=True); Qm /= np.linalg.norm(Qm, axis=1, keepdims=True)
            A[k] = _kabsch(Pm, Qm)
        elif len(kids) == 1:
            c = kids[0]; A[k] = _rot_between(Ap @ (av.p_rest[c] - av.p_rest[k]), q[base[c]] - q[b]) @ Ap
        else: A[k] = Ap
    A = np.array(A); qq = np.array(qq)
    bind_R = np.einsum("kab,kbc->kac", A, av.R_rest)
    shift = np.array([0, 0, z0])
    v_bind = V[pid] - shift; bind_p = qq - shift
    rest_p = _rebuild(av.p_rest.copy(), base, par_t, av.order, A, bind_p)
    for k in range(n):                                   # weightless roots above Hips: bind where FK puts them
        if par_t[k] < 0 and base[k] != "Hips": bind_p[k] = rest_p[k]; bind_R[k] = av.R_rest[k]
    H = float(v_bind[:, 2].max())
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"source": fbx_path.name, "avatar": avatar_dir.name, "kind": "rocketbox", "height_m": H, "template": template,
            "texture_ext": ".jpg", "credit": CREDIT, "license": "MIT", "made": time.strftime("%Y-%m-%d"),
            "merged_bones": unmapped, "mesh": d["mesh_name"]}
    np.savez_compressed(out, v_bind=v_bind.astype(np.float32), bind_R=bind_R.astype(np.float32), bind_p=bind_p.astype(np.float32),
                        rest_p=rest_p.astype(np.float32), tris=T.astype(np.int32), uv=UVv, J=order.astype(np.int16)[pid],
                        Wt=Wk.astype(np.float32)[pid], texture=np.frombuffer(texb, np.uint8), meta=json.dumps(meta))
    log(f"  -> {out} ({len(v_bind)} vertices, {len(T)} triangles, height {H:.3f} m)")
    return out


def _rebuild(rest_p, base, par_t, order, A, qq):
    """rest_p[k] = rest_p[parent] + A_parent^T (q_k - q_parent): template rest orientations, this body's bone vectors."""
    out = rest_p.copy()
    for k in order:
        pk = par_t[k]
        if pk < 0: continue
        if base[k] == "Hips": out[k] = qq[k]; continue
        out[k] = out[pk] + A[pk].T @ (qq[k] - qq[pk])
    return out


def find_avatars(root):
    root = Path(root)
    if root.suffix.lower() == ".fbx": return [root]
    fs = sorted(p for p in root.rglob("*.fbx") if p.parent.name == "Export" and not p.stem.endswith("_facial")
                and "Animations" not in p.parts)
    return fs


def default_name(fbx_path):
    return "rb_" + Path(fbx_path).stem.lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", help="Rocketbox repo root, an avatar folder, or an avatar .fbx")
    ap.add_argument("--name", default=None, help="character name (default rb_<avatar>); folder under assets/characters")
    ap.add_argument("--out", default=None); ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--list", action="store_true", help="list the avatars found and exit")
    ap.add_argument("--all", action="store_true", help="convert every avatar found under src")
    a = ap.parse_args()
    from discosim import ROOT
    fs = find_avatars(a.src)
    if a.list or (len(fs) > 1 and not a.all and not a.name):
        for f in fs: print(f"{default_name(f):34s} {f.parent.parent.parent.name}/{f.parent.parent.name}")
        print(f"{len(fs)} avatars" + ("" if a.list else "; pick one folder / .fbx, or pass --all")); return
    for f in fs:
        nm = a.name or default_name(f)
        build_rig(f, a.out or ROOT / "assets" / "characters" / nm / "rig.npz", nm, a.tile)


if __name__ == "__main__":
    main()
