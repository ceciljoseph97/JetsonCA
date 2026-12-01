"""Auto-rig a static human mesh onto the DiscoSim (Mixamo) skeleton, numpy only.

Unrigged scans / sculpts (Sketchfab GLB, glTF) stand in their own pose (A-pose, arms down, a leg forward). The template
character (assets/dad_bod, Mixamo rig, T-pose bind) is used as the skeleton:
  1. the model is put in the DiscoSim frame (z up, metres, feet on the floor, facing like the template) at its height;
  2. the template is posed to match it: shoulder abduction / flexion, elbow, hip abduction / flexion, knee per side and a
     spine bend, by pattern search on the two-way nearest-surface distance between the posed template and the model;
  3. every model vertex takes the skin weights of its nearest posed-template vertices (inverse-distance blend, normals
     agreeing), top 4 bones;
  4. the model is un-posed with the inverse of its blended bone transforms -> the model in the template's T-pose.
The result is a rig file (.npz): the scanned vertices bound in the scan's own pose (fitted bone rotations / positions =
bind pose, so poses near the scanned one keep the scan's shape exactly; v_tpose = an un-posed copy for inspection), triangles, UVs, base-colour texture, joints + weights per vertex
(template bone indices), fit height, template path, licence / credit. skinned.Avatar loads a rig file wherever it
loads a GLB (character.glb in the config), on the template's skeleton scaled to the configured height.

  python -m discosim.avatar.autorig <model.glb|scene.gltf> --out assets/characters/<name>/rig.npz [--height 1.70]
      [--yaw 0] [--credit "..."]  -> also writes <name>/fit.png (model / fitted template / T-pose / a walk frame)
Limits: one closed body (no separate hair / clothing parts needed but allowed), roughly symmetric human proportions; loose
clothing and long hair follow the nearest bone; fingers follow the hand (no finger weights from the model)."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np

from discosim import ROOT

TEMPLATE = "assets/dad_bod/dad_bod.glb"
# pose parameters: (bone, axis in the template frame: f = forward, l = left, u = up), mirrored for the right side
PARAMS = [("Spine", "l"), ("LeftArm", "f"), ("LeftArm", "l"), ("LeftForeArm", "u"), ("RightArm", "f"), ("RightArm", "l"),
          ("RightForeArm", "u"), ("LeftUpLeg", "f"), ("LeftUpLeg", "l"), ("LeftLeg", "l"), ("RightUpLeg", "f"),
          ("RightUpLeg", "l"), ("RightLeg", "l"), ("LeftFoot", "l"), ("RightFoot", "l"),
          ("LeftToeBase", "l"), ("RightToeBase", "l")]
# joint limits (deg). Signs: + about l tilts up towards forward, so a hanging shank swings back (knee flexion > 0) and a
# leg swings forward for hip flexion < 0; arm abduction about f lowers the left arm for < 0, the right arm for > 0.
LIMITS = [(-25, 25), (-100, 30), (-60, 60), (-110, 110), (-30, 100), (-60, 60), (-110, 110), (-35, 35), (-60, 45), (0, 100),
          (-35, 35), (-60, 45), (0, 100), (-50, 40), (-50, 40), (-60, 40), (-60, 40)]
# pull towards the neutral pose (m^2 per rad^2) per parameter: a bend must pay for itself; shoulder abduction is free
# (arms down / A-pose is the main difference to the template's T-pose)
REG = np.array([8e-4, 0, 3e-4, 3e-4, 0, 3e-4, 3e-4, 8e-4, 8e-4, 8e-4, 8e-4, 8e-4, 8e-4, 3e-4, 3e-4, 3e-4, 3e-4])


def axis_angle(k, a):
    k = np.asarray(k, float); k = k / np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def load_model(path, parts=None):
    """-> V (z up, metres as stored), F, uv, base-colour texture file. Primitives merged; parts = node-name substrings to
    keep (e.g. the body and eyes of an export that also holds a floor or props)."""
    from discosim.env.gltf import GLTF
    cache = Path.home() / ".cache" / "discosim_autorig"; cache.mkdir(parents=True, exist_ok=True)
    sel = parts; parts = GLTF(path).static_meshes(cache)
    if sel: parts = [p for p in parts if any(s in p["node"] for s in sel)]
    if not parts: raise SystemExit(f"{path}: no static mesh (already skinned models load directly)")
    V, F, UV, off, tex = [], [], [], 0, None
    for p in parts:
        V.append(p["V"]); F.append(p["F"] + off); off += len(p["V"])
        UV.append(p["uv"] if p["uv"] is not None else np.zeros((len(p["V"]), 2), np.float32))
        tex = tex or p["material"].get("texture")
    return np.concatenate(V), np.concatenate(F), np.concatenate(UV).astype(np.float32), tex


def normals(V, F):
    n = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for c in range(3): np.add.at(n, F[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def nearest(A, B, chunk=2048):
    """For each row of A: index of and squared distance to the nearest row of B (brute force, chunked)."""
    idx = np.empty(len(A), np.int64); d2 = np.empty(len(A))
    bb = (B * B).sum(1)
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]; D = (a * a).sum(1)[:, None] + bb[None] - 2 * a @ B.T
        idx[s:s + chunk] = D.argmin(1); d2[s:s + chunk] = np.maximum(D[np.arange(len(a)), idx[s:s + chunk]], 0)
    return idx, d2


def knearest(A, B, k=4, chunk=1024):
    idx = np.empty((len(A), k), np.int64); d2 = np.empty((len(A), k)); bb = (B * B).sum(1)
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]; D = np.maximum((a * a).sum(1)[:, None] + bb[None] - 2 * a @ B.T, 0)
        ii = np.argpartition(D, k, axis=1)[:, :k]; dd = np.take_along_axis(D, ii, 1); o = np.argsort(dd, 1)
        idx[s:s + chunk] = np.take_along_axis(ii, o, 1); d2[s:s + chunk] = np.take_along_axis(dd, o, 1)
    return idx, d2


class Fitter:
    def __init__(self, av):
        self.av = av; self.f, self.l, self.u = av.F0[:, 0], av.F0[:, 1], np.array([0, 0, 1.0])
        self.ix = [av.index[b] for b, _ in PARAMS]

    def pose(self, theta):
        """theta (len PARAMS) -> joint world transforms (R, p) of the posed template (T-pose bind -> pose)."""
        av = self.av; L = {}
        for (b, ax), a in zip(PARAMS, theta):
            k = {"f": self.f, "l": self.l, "u": self.u}[ax]
            L[b] = axis_angle(k, a) @ L.get(b, np.eye(3))
        D = {}
        for k in av.order:
            b = av.base[k]; par = av.jparent[k]
            D[k] = (D[par] if par >= 0 else np.eye(3)) @ L.get(b, np.eye(3))
        rot = {av.base[k]: D[k] @ av.R_rest[k] for k in av.order if av.base[k] in L}
        return av.joint_world(rot, av.p_rest[av.index["Hips"]])

    def skin(self, theta):
        return self.av.skin(*self.pose(theta))


def frame_model(V, height=None, yaw_deg=0.0, av=None):
    """Model -> DiscoSim frame: z up (already), facing the template's forward, feet at z = 0, pelvis on the z axis, scaled
    to `height` (default: as modelled). Facing: glTF convention +Z forward -> after the z-up conversion -y; then yaw."""
    h0 = V[:, 2].max() - V[:, 2].min(); s = (height / h0) if height else 1.0
    if not height and h0 > 10: s = 0.001                                 # stored in millimetres
    V = (V - [0, 0, V[:, 2].min()]) * s
    fwd_model = np.array([0.0, -1.0, 0.0])                               # glTF +Z -> z-up frame -y
    fwd_t = av.F0[:, 0] if av is not None else np.array([1.0, 0, 0])
    yaw = math.atan2(fwd_t[1], fwd_t[0]) - math.atan2(fwd_model[1], fwd_model[0]) + math.radians(yaw_deg)
    V = V @ axis_angle([0, 0, 1], yaw).T
    band = (V[:, 2] > 0.45 * V[:, 2].max()) & (V[:, 2] < 0.6 * V[:, 2].max())
    V = V - [*V[band, :2].mean(0), 0]
    return V


def fit_pose(fit, Vm, n=2500, seed=0, inits=None, log=print):
    """Pattern search on the symmetric nearest-surface distance. -> theta, cost."""
    rng = np.random.default_rng(seed); Sm = Vm[rng.choice(len(Vm), min(n, len(Vm)), replace=False)]
    tsel = rng.choice(len(fit.av.v_rest), min(n, len(fit.av.v_rest)), replace=False)
    lo = np.radians([a for a, _ in LIMITS]); hi = np.radians([b for _, b in LIMITS])
    def cost(th):
        if np.any(th < lo - 1e-9) or np.any(th > hi + 1e-9): return 1e9
        P = fit.skin(th)[tsel]
        _, a = nearest(Sm, P); _, b = nearest(P, Sm)
        return float(np.mean(np.minimum(a, 0.02)) + np.mean(np.minimum(b, 0.02)) + float(np.sum(REG * th * th)))
    best = None
    for init in (inits or [np.zeros(len(PARAMS))]):
        th = np.clip(np.array(init, float), lo, hi); c = cost(th); step = math.radians(20)
        while step > math.radians(1.0):
            improved = False
            for i in range(len(th)):
                for sgn in (1, -1):
                    t2 = th.copy(); t2[i] += sgn * step; c2 = cost(t2)
                    if c2 < c - 1e-7: th, c, improved = t2, c2, True
            if not improved: step /= 2
        log(f"  fit from init {np.round(np.degrees(init)).astype(int).tolist()}: cost {c * 1e4:.2f} cm^2")
        if best is None or c < best[1]: best = (th, c)
    return best


def transfer(av, Rp, pp, Vm, Nm, F, k=4):
    """Skin weights for the model vertices from the posed template (nearest posed vertices, normals agreeing)."""
    Vt = av.skin(Rp, pp); Nt = normals(Vt, av.tris)
    idx, d2 = knearest(Vm, Vt, k=12)
    agree = (np.einsum("nkc,nc->nk", Nt[idx], Nm) > 0.0)
    w = 1.0 / (np.sqrt(d2) + 1e-3) * np.where(agree, 1.0, 0.05)
    nb = len(av.base); W = np.zeros((len(Vm), nb))
    for c in range(av.J.shape[1]):
        np.add.at(W, (np.repeat(np.arange(len(Vm)), idx.shape[1]), av.J[idx, c].ravel()), (w * av.Wt[idx, c]).ravel())
    # bones much farther from the vertex than its closest bone lose their weight (a coat side touching a hanging arm
    # stays with the spine)
    dB = bone_distance(av, pp, Vm); W *= np.exp(-np.maximum(0.0, dB - dB.min(1, keepdims=True)) / BONE_FALLOFF)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    W = smooth_weights(W, F, iters=2)
    top = np.argsort(-W, 1)[:, :k]; tw = np.take_along_axis(W, top, 1); tw /= np.maximum(tw.sum(1, keepdims=True), 1e-12)
    return top.astype(np.int64), tw


BONE_FALLOFF = 0.04                  # m


def bone_distance(av, p, V):
    """Distance of every vertex to every bone segment (joint -> mean of its children; leaves: the joint) -> (n, J)."""
    nb = len(av.base); kids = {}
    for k, par in enumerate(av.jparent):
        if par >= 0: kids.setdefault(par, []).append(k)
    D = np.empty((len(V), nb))
    for j in range(nb):
        a = p[j]; b = np.mean([p[c] for c in kids[j]], 0) if j in kids else a
        ab = b - a; L2 = float(ab @ ab)
        s = np.clip(((V - a) @ ab) / L2, 0, 1) if L2 > 1e-12 else np.zeros(len(V))
        D[:, j] = np.linalg.norm(V - (a + s[:, None] * ab), axis=1)
    return D


def smooth_weights(W, F, iters=2, keep=0.5):
    """A few rounds of averaging with the mesh neighbours (removes speckle from the nearest-vertex transfer)."""
    n = len(W); e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = np.r_[e, e[:, ::-1]]
    deg = np.bincount(e[:, 0], minlength=n).astype(float)[:, None]
    for _ in range(iters):
        S = np.zeros_like(W); np.add.at(S, e[:, 0], W[e[:, 1]]); W = keep * W + (1 - keep) * S / np.maximum(deg, 1)
    return W


def unpose(av, Rp, pp, Vm, J, Wt):
    """Inverse of the blended bone transforms -> model vertices in the template's bind (T-) pose."""
    K_R = np.einsum("jab,jcb->jac", Rp, av.R_rest); K_t = pp - np.einsum("jab,jb->ja", K_R, av.p_rest)
    A = np.einsum("nk,nkab->nab", Wt, K_R[J]); t = np.einsum("nk,nka->na", Wt, K_t[J])
    V = np.einsum("nab,nb->na", np.linalg.inv(A), Vm - t)
    bad = np.linalg.det(A) < 0.6                                        # weights mixing very different rotations: unstable
    if bad.any():                                                       # -> rigid inverse of the dominant bone there
        j = J[bad, 0]; V[bad] = np.einsum("nba,nb->na", K_R[j], Vm[bad] - K_t[j])
    return V


def autorig(src, out, height=None, yaw=0.0, credit="", template=TEMPLATE, log=print, parts=None):
    from discosim.avatar.skinned import Avatar
    t0 = time.time(); V, F, uv, tex = load_model(src, parts)
    Vf = frame_model(V, None, yaw, None); H = float(height or (Vf[:, 2].max()))
    av = Avatar(ROOT / template, H); Vm = frame_model(V, H, yaw, av); Nm = normals(Vm, F)
    log(f"{Path(src).name}: {len(Vm)} vertices, {len(F)} triangles, height {H:.2f} m")
    fit = Fitter(av)
    width = (np.ptp(Vm @ av.F0[:, 1])) / H                                  # arms down ~0.3, A-pose ~0.5, T-pose ~1
    a0 = math.radians(80 if width < 0.42 else 45 if width < 0.75 else 0)
    z = [0] * (len(PARAMS) - 7)
    inits = [np.zeros(len(PARAMS)), np.array([0, a0, 0, 0, -a0, 0, 0] + z), np.array([0, -a0, 0, 0, a0, 0, 0] + z)]
    th, c = fit_pose(fit, Vm, inits=inits, log=log)
    Rp, pp = fit.pose(th)
    J, Wt = transfer(av, Rp, pp, Vm, Nm, F)
    Vt = unpose(av, Rp, pp, Vm, J, Wt)
    # sanity: re-posing the T-pose model must give the model back
    back = np.einsum("nk,nka->na", Wt, np.einsum("jab,nb->nja", np.einsum("jab,jcb->jac", Rp, av.R_rest), Vt)[np.arange(len(Vt))[:, None], J]
                     + (pp - np.einsum("jab,jb->ja", np.einsum("jab,jcb->jac", Rp, av.R_rest), av.p_rest))[J])
    A = np.einsum("nk,nkab->nab", Wt, np.einsum("jab,jcb->jac", Rp, av.R_rest)[J]); ok = np.linalg.det(A) >= 0.6
    err = float(np.abs(back - Vm)[ok].max()); n_rigid = int((~ok).sum())
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    texb = Path(tex).read_bytes() if tex else b""; ext = Path(tex).suffix.lower() if tex else ""
    # bind pose = the scan's own pose (fitted bones): poses near the scan's (seated, arms down) reproduce the scan exactly;
    # the un-posed T-pose copy (v_tpose) is kept for inspection only
    np.savez_compressed(out, v_bind=Vm.astype(np.float32), bind_R=Rp.astype(np.float32), bind_p=pp.astype(np.float32),
                        v_tpose=Vt.astype(np.float32), tris=F.astype(np.int32), uv=uv, J=J.astype(np.int16), Wt=Wt.astype(np.float32),
                        texture=np.frombuffer(texb, np.uint8), meta=json.dumps({
                            "source": str(Path(src).name), "height_m": H, "template": template, "texture_ext": ext,
                            "pose_deg": dict(zip([f"{b}:{a}" for b, a in PARAMS], np.round(np.degrees(th), 1).tolist())),
                            "fit_cost_cm2": c * 1e4, "repose_err_m": err, "credit": credit, "made": time.strftime("%Y-%m-%d")}))
    log(f"  pose (deg): " + ", ".join(f"{b}:{a} {d:+.0f}" for (b, a), d in zip(PARAMS, np.degrees(th)) if abs(d) >= 3))
    log(f"  re-pose error {err * 1000:.2f} mm ({n_rigid} vertices un-posed rigidly); rig -> {out} ({time.time() - t0:.0f} s)")
    try: preview(av, fit, th, Vm, Vt, F, J, Wt, out.parent / "fit.png")
    except Exception as ex: log(f"  preview skipped: {ex}")
    return out


def preview(av, fit, th, Vm, Vt, F, J, Wt, png):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, l = av.F0[:, 0], av.F0[:, 1]
    tp = fit.skin(th)
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.6))
    s = slice(None, None, 4)
    for a, (title, X, c) in zip(ax, [("model (as scanned)", Vm, "C0"), ("template fitted to it", tp, "C1"), ("model un-posed (T-pose bind)", Vt, "C2")]):
        a.scatter(X[s] @ l, X[s, 2], s=0.3, c=c); a.set_title(title, fontsize=9); a.set_aspect("equal")
    # a walk frame: rig the T-pose model on the template and pose it with the walking clip
    from discosim.avatar import motion
    scn = motion.Scenario({"start": {"pos": [0, 0], "heading_deg": 0}, "steps": [{"action": "walk", "target": [3, 0]}]}, av.hips_h)
    R, p = av.pose_source(scn, 1.0, ik=False); Rb, pb = fit.pose(th)
    K_R = np.einsum("jab,jcb->jac", R, Rb); K_t = p - np.einsum("jab,jb->ja", K_R, pb)
    W = np.einsum("nk,nkab,nb->na", Wt, K_R[J], Vm) + np.einsum("nk,nka->na", Wt, K_t[J])
    fw = np.array([1.0, 0, 0]); lf = np.array([0, 1.0, 0])
    ax[3].scatter(W[s] @ lf, W[s, 2], s=0.3, c="C3"); ax[3].set_title("walking (t = 1 s), side", fontsize=9); ax[3].set_aspect("equal")
    ax[3].cla(); ax[3].scatter(W[s] @ fw, W[s, 2], s=0.3, c="C3"); ax[3].set_title("walking clip, t = 1 s (side view)", fontsize=9); ax[3].set_aspect("equal")
    fig.tight_layout(); fig.savefig(png, dpi=85); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="auto-rig a static human mesh on the DiscoSim skeleton")
    ap.add_argument("model"); ap.add_argument("--out", required=True); ap.add_argument("--height", type=float, default=None)
    ap.add_argument("--yaw", type=float, default=0.0, help="extra turn (deg) if the model does not face glTF +Z")
    ap.add_argument("--credit", default=""); ap.add_argument("--template", default=TEMPLATE)
    ap.add_argument("--parts", default="", help="comma-separated node-name parts to keep, e.g. H_DDS,_eye")
    a = ap.parse_args(argv)
    autorig(a.model, a.out, a.height, a.yaw, a.credit, a.template, parts=[x for x in a.parts.split(",") if x] or None)


if __name__ == "__main__":
    main()
