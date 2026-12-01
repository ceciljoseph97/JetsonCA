"""Session recording: everything about what was played / driven in the GUI, next to the synchronized clip.

<session>/                        outputs/recordings/<label>_<YYYYmmdd_HHMMSS>/
  radar/ camera/ depth/ thermal/ gt/ labels/ meta/ h5/ bundle/     the clip (engine.record over [t_start, t_stop])
  session/
    README.md                     this layout
    timeline.json                 t_start / t_stop (sim s), wall clock, frame counts per sensor, DiscoSim version
    config.json                   the full SimConfig (radars, cameras, timing, idle motion, character, environment ...)
    environment.json              environment spec as loaded (room, objects, doors, materials)
    world.json                    world-coordinate geometry: every object (bounds, centre / size / yaw, material, kappa,
                                  temperature), room, floor regions, seats and interaction zones
    sensors.json                  every sensor in world coordinates: position, look_at, forward / left / up axes, radar
                                  chirp / DSP config, camera intrinsics
    character.json                body: name, height, skeleton (joint names, parents, rest positions), mesh size
    motion.json                   the motion source: drive commands + actions (teleop) or the scenario spec, and the
                                  label segments inside the session
    idle_motion.json              idle micro-motion parameters actually used (avatar/idle.py) + the model description
    world_states.jsonl            one line per radar frame: t, GT track (pelvis, yaw, 3D box, label, idle state) and all
                                  joint positions in world coordinates [m]
Coordinates: right-handed, z up, metres, the environment's frame (same as the GUI)."""
from __future__ import annotations
import json, math, time
from pathlib import Path

import numpy as np


def _plain(x):
    if hasattr(x, "tolist"): return x.tolist()
    if isinstance(x, (set, tuple)): return list(x)
    return str(x)


def _dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=_plain))


def sensor_axes(pos, look_at):
    pos = np.asarray(pos, float); f = np.asarray(look_at, float) - pos; f /= max(np.linalg.norm(f), 1e-9)
    l = np.cross([0, 0, 1.0], f); l = l / np.linalg.norm(l) if np.linalg.norm(l) > 1e-6 else np.array([0, 1.0, 0])
    return {"forward": f.tolist(), "left": l.tolist(), "up": np.cross(f, l).tolist()}


def sensors_json(cfg):
    from dataclasses import asdict
    out = {"radars": [], "cameras": []}
    for r in cfg.radars:
        d = r.to_dict(); d["world"] = {"position": list(map(float, r.position)), "look_at": list(map(float, r.look_at)), **sensor_axes(r.position, r.look_at)}
        for k in ("range_res_m", "max_range_m"):
            if hasattr(r, k): d[k] = float(getattr(r, k))
        out["radars"].append(d)
    cam = cfg.camera; c = asdict(cam); c["intrinsics"] = cam.intrinsics(); c["world"] = sensor_axes(cam.position, cam.look_at); out["cameras"].append(c)
    for x in (cfg.depth, cfg.thermal):
        d = asdict(x); pos = x.position or cam.position; la = x.look_at or cam.look_at
        fx = (x.width / 2) / math.tan(math.radians(x.hfov_deg) / 2)
        d["intrinsics"] = {"fx": fx, "fy": fx, "cx": x.width / 2, "cy": x.height / 2}
        d["world"] = {"position": list(pos), "look_at": list(la), **sensor_axes(pos, la), "follows_camera_rgb": x.position is None}
        out["cameras"].append(d)
    return out


def world_json(env):
    objs = []
    for o in env.objects:
        sp = getattr(o, "spec", {}) or {}
        d = {"name": o.name, "kind": o.kind, "spec": sp, "radio_material": getattr(o, "radio_material", None),
             "kappa": getattr(o, "kappa", None), "temperature_c": getattr(o, "temperature_c", None),
             "hide_in_3d": getattr(o, "hide_in_3d", False)}
        if getattr(o, "radio_V", None) is not None and len(o.radio_V):
            V = np.asarray(o.radio_V, float); d["bounds"] = [V.min(0).tolist(), V.max(0).tolist()]
        try: d["occluders"] = [{"center": list(map(float, c)), "size": list(map(float, s)), "yaw_deg": float(y), "material": m} for c, s, y, m in o.occ]
        except Exception: pass
        objs.append(d)
    out = {"environment": env.name, "room": env.spec.get("room"), "objects": objs}
    try: out["walk_regions"] = [np.asarray(r).tolist() for r in env.walk_regions()]
    except Exception: pass
    try:
        from discosim.avatar.teleop import seats
        from discosim.avatar.interact import zones
        S = seats(env); out["seats"] = S; out["interaction_zones"] = [{k: v for k, v in z.items() if k != "seat"} for z in zones(env, S)]
    except Exception: pass
    return out


def character_json(engine):
    av = engine.avatar; c = engine.cfg
    keep = [i for i, b in enumerate(av.base) if not b.endswith("_end")]
    return {"character": c.character_glb, "height_m": c.character_height_m, "hips_height_m": float(av.hips_h),
            "joints": [av.base[i] for i in keep], "parents": [av.base[av.jparent[i]] if av.jparent[i] >= 0 else None for i in keep],
            "rest_positions_m": [av.p_rest[i].tolist() for i in keep], "n_vertices": int(len(av.v_rest)), "n_triangles": int(len(av.tris))}


def write_session(out, engine, t0, t1, meta_extra=None):
    """Write <out>/session/* for the sim interval [t0, t1] (call after engine.record into the same folder)."""
    import discosim
    from discosim.avatar import idle as idle_mod
    sd = Path(out) / "session"; sd.mkdir(parents=True, exist_ok=True)
    sd.joinpath("README.md").write_text("# DiscoSim session\n\n```\n" + (__doc__ or "") + "\n```\n")
    cfg = engine.cfg; src = engine.source
    _dump(sd / "config.json", cfg.to_dict())
    _dump(sd / "environment.json", engine.env.spec)
    _dump(sd / "world.json", world_json(engine.env))
    _dump(sd / "sensors.json", sensors_json(cfg))
    _dump(sd / "character.json", character_json(engine))
    segs = src.labels() if hasattr(src, "labels") else []
    segs = [{**l, "t0": max(l["t0"], round(t0, 3)), "t1": min(l["t1"], round(t1, 3))} for l in segs if l["t1"] > t0 and l["t0"] < t1]
    motion = {"kind": type(src).__name__, "segments": segs}
    if hasattr(src, "to_dict"): motion["source"] = src.to_dict()
    elif getattr(src, "spec", None) is not None: motion["scenario"] = src.spec
    _dump(sd / "motion.json", motion)
    _dump(sd / "idle_motion.json", {"params": engine.avatar.idle.params() if engine.avatar.idle is not None else None,
                                     "model": idle_mod.__doc__})
    fr = max(r.frame_rate_hz for r in cfg.radars) if cfg.radars else 10.0
    av = engine.avatar; keep = [i for i, b in enumerate(av.base) if not b.endswith("_end")]; n = 0
    with open(sd / "world_states.jsonl", "w") as fh:
        for t in np.arange(t0, t1 + 1e-9, 1.0 / fr):
            R, p = av.pose_source(src, float(t)); g = engine.actor_gt(float(t))
            g["joints"] = {av.base[i]: [round(float(v), 5) for v in p[i]] for i in keep}
            fh.write(json.dumps({"t": round(float(t), 6), "actors": [g]}, default=_plain) + "\n"); n += 1
    tl = {"t_start": float(t0), "t_stop": float(t1), "duration_s": float(t1 - t0), "world_state_rate_hz": fr, "world_states": n,
          "written": time.strftime("%Y-%m-%d %H:%M:%S"), "discosim_version": discosim.__version__}
    tl.update(meta_extra or {})
    _dump(sd / "timeline.json", tl)
    return sd
