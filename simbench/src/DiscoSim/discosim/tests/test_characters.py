"""Character registry + Rocketbox rigs (avatar/characters.py, avatar/rocketbox.py) + engine character switch.
numpy only. Rocketbox checks run on every rb_* rig found under assets/characters (skipped when none is installed)."""
import numpy as np
from discosim import ROOT
from discosim.avatar import characters, motion
from discosim.avatar.skinned import Avatar
from discosim.avatar.rocketbox import template_name
from discosim.avatar.gesture import HandIK

RIG = [([0.05, 0.09, 0.87], [1.0, 0.09, 0.92]), ([0.05, -0.09, 0.87], [1.0, -0.09, 0.92])]


def _rb():
    return [c for c in characters.available() if c["kind"] == "rocketbox"]


def test_registry_and_bone_map():
    names = [c["name"] for c in characters.available()]
    assert "dad_bod" in names and not set(names) & characters.HIDDEN
    assert characters.resolve("dad_bod") == ("assets/dad_bod/dad_bod.glb", 1.75)
    try: characters.resolve("no_such_body"); raise AssertionError("bad name accepted")
    except ValueError: pass
    m = {"Bip01 Pelvis": "Hips", "Bip01 Spine2": "Spine2", "Bip01 L Clavicle": "LeftShoulder", "Bip01 R Forearm": "RightForeArm",
         "Bip01 L Finger0": "LeftHandThumb1", "Bip01 R Finger21": "RightHandMiddle2", "Bip01 L Finger42": "LeftHandPinky3",
         "Bip01 R Toe0": "RightToeBase", "Bip01 L Calf": "LeftLeg", "Bip01 MJaw": None, "Bip01 Footsteps": None}
    for k, v in m.items(): assert template_name(k) == v, (k, template_name(k), v)
    return f"{len(names)} characters ({len(_rb())} Rocketbox); Biped -> template bone map ok"


def test_rocketbox_rigs():
    out = []
    for c in _rb():
        av = Avatar(ROOT / c["path"], c["height_m"]); I = av.index
        R, p = av.joint_world({b: av.bind_R[i] for i, b in enumerate(av.base)}, av.bind_p[I["Hips"]])
        body = [k for k in range(len(av.base)) if av.jparent[k] >= 0 or av.base[k] == "Hips"]
        e_fk = np.abs(p - av.bind_p)[body].max(); e_sk = np.abs(av.skin(R, p) - av.v_rest).max()
        assert e_fk < 0.003 and e_sk < 1e-3, (c["name"], e_fk, e_sk)          # bind pose reproduced (float32 storage)
        assert abs(av.v_rest[:, 2].max() - c["height_m"]) < 0.01 and abs(av.v_rest[:, 2].min()) < 0.01
        head = av.labels == "head"                                             # head texels sit in the head tile (atlas col 1, row 0;
        uvh = av.uv[np.unique(av.tris[np.isin(av.tris, np.where(head)[0]).all(1)])]  # glTF v-down convention, as render.py expects)
        inside = ((uvh[:, 0] >= 0.5) & (uvh[:, 1] <= 0.5)).mean()
        assert inside > 0.5, (c["name"], "UVs not in glTF convention / head not in the head tile", inside)
        scn = motion.Scenario({"start": {"pos": [0, 0], "heading_deg": 0}, "steps": [{"action": "walk", "target": [4, 0]}]}, av.hips_h)
        av.ground_scenario(scn); av.attach_footlock(scn)
        V = np.array([av.surface(scn, t) for t in np.arange(0.5, 2.5, 1 / 30)])
        z = V[:, :, 2].min(1); sp = np.linalg.norm(np.diff(V, axis=0), axis=2).max() * 30
        assert z.min() > -0.01 and z.max() < 0.07 and sp < 7.0, (c["name"], z.min(), z.max(), sp)
        out.append(f"{c['name']} feet {z.min() * 100:.1f}..{z.max() * 100:.1f} cm")
    return "; ".join(out) or "no Rocketbox rig installed (python -m discosim.avatar.rocketbox <folder>)"


def test_rocketbox_gesture_reach():
    rb = _rb()
    if not rb: return "skipped: no Rocketbox rig"
    c = rb[0]; av = Avatar(ROOT / c["path"], c["height_m"]); I = av.index
    steps = [{"action": "sit_stand_143_18", "target": [0.72, 0.0], "face": 180.0, "from_s": 2.067, "play_s": 0.05},
             {"action": "gestures", "target": None, "gestures": {"reps": 1, "seed": 0, "classes": ["Push", "Swipe_Left", "Hold"]}}]
    s = motion.Scenario({"start": {"pos": [0.72, 0.0], "heading_deg": 180.0}, "steps": steps}, av.hips_h, radar_xy=(0.05, 0.09), rig=RIG)
    av.ground_scenario(s); hk = HandIK(av); worst = 0.0
    for l in [l for l in s.labels() if l.get("gesture")]:
        for t in np.linspace(*l["stroke"], 5):
            h = s.hand(t); R, p = av.pose_source(s, t); f, n = hk.palm_frame(R[I["RightHand"]])
            worst = max(worst, float(np.linalg.norm(p[I["RightHand"]] + hk.palm_len * f - h["pos"])))
            assert f @ h["f"] > 0.98 and n @ h["n"] > 0.95, (l["label"], t)
    assert worst < 0.01, worst
    return f"{c['name']}: palm on target within {worst * 100:.1f} cm, palm towards the radars"


def test_engine_switch():
    from discosim.core.config import SimConfig
    from discosim.engine import SimEngine
    e = SimEngine(SimConfig()); n = e.cfg.radars[0].name
    names = ["professional_man"] + [c["name"] for c in _rb()[:1]] + ["dad_bod"]
    names = [x for x in names if x in [c["name"] for c in characters.available()]]
    out = []
    for nm in names:
        e.set_character(nm); v, dv = e.body(1.0, True); raw, sc = e.radars[n].frame(v, dv)
        assert len(v) == len(e.avatar.v_rest) and np.isfinite(raw).all()
        out.append(f"{nm} {len(v)} v")
    d = SimConfig().to_dict(); d.pop("character_glb"); d.pop("character_height_m"); d["character"] = {"name": "dad_bod", "height_m": 1.6}
    c = SimConfig.from_dict(d); assert c.character_glb.endswith("dad_bod.glb") and c.character_height_m == 1.6
    return "switched " + " -> ".join(out) + "; config `character: <name>` ok"


def test_teleop_drive():
    from discosim.avatar.teleop import Teleop
    from discosim.core.config import SimConfig
    from discosim.engine import SimEngine
    e = SimEngine(SimConfig()); tp = e.start_drive((2.0, 0.0), np.pi)
    plan = {1.0: (1.25, 0.0), 3.0: (1.25, 0.8), 4.5: (2.6, 0.0), 6.0: (0.0, 0.0), 7.0: (-0.7, 0.0), 8.0: (0.0, 0.0)}; tgt = (0.0, 0.0)
    for t in np.arange(0, 9.0, 0.1):
        tgt = plan.get(round(t, 1), tgt); tp.steer(t, *tgt)
    ts = np.arange(0, 9.0, 1 / 30); V = np.array([e.body(t)[0] for t in ts])
    sp = np.linalg.norm(np.diff(V, axis=0), axis=2).max() * 30; z = V[:, :, 2].min(1)
    assert sp < 8.0 and z.min() > -0.03 and z.max() < 0.2, (sp, z.min(), z.max())          # jog has a flight phase
    labs = {l["label"] for l in tp.labels()}; assert {"idle", "walk", "jog", "walk_back"} <= labs, labs
    cp = Teleop.from_dict(tp.to_dict()); cp.ground = dict(tp.ground)
    assert np.abs(e.avatar.surface(cp, 5.2) - e.avatar.surface(tp, 5.2)).max() < 1e-9          # process copies agree
    x0 = np.array(tp.state(8.5)[:2]); tp.freeze(8.5)
    assert not tp.live and abs(tp.duration - 9.5) < 1e-6 and np.allclose(tp.state(20)[:2], x0)
    e.set_character("dad_bod"); assert getattr(e.source, "cmds", None) is not None
    return f"{len(tp.cmds)} commands, labels {sorted(labs)}, vmax {sp:.1f} m/s, feet {z.min() * 100:.1f}..{z.max() * 100:.1f} cm"


def test_drive_actions_and_seats():
    import copy
    from discosim.avatar.teleop import Teleop, seats, seat_spot, sit_start
    from discosim.core.config import SimConfig
    from discosim.engine import SimEngine
    from discosim.env import editing as ed
    e = SimEngine(SimConfig()); spec = copy.deepcopy(e.env.spec); ed.add_furniture(spec, "couch", (2.0, 1.0), yaw_deg=90.0)
    e.set_environment(spec); av = e.avatar
    tp = e.start_drive((2.4, 2.4), -np.pi / 2)
    for t in np.arange(0, 1.6, 0.1): tp.steer(t, 1.0 if t < 1.0 else 0.0, 0.0)
    x, y, *_ = tp.state(2.0); cs = [s for s in seats(e.env) if s["couch"]]
    assert cs and abs(cs[0]["facing"] @ [0, 1]) > 0.99, "couch found, facing away from its backrest"
    pt, hd, dist = seat_spot(cs[0], (x, y)); assert dist < 1.0
    a = tp.action(2.0, "sit", pos=sit_start(tp.th, pt, hd), heading=hd, blend_in=0.6 + 0.5 * dist)
    hips = av.pose_source(e.source, a["t1"] + 1.0)[1][av.index["Hips"]]
    assert np.linalg.norm(hips[:2] - pt) < 0.05 and 0.4 < hips[2] < 0.65, hips
    assert tp.action(a["t1"] + 1.5, "wave") is None, "no other action while seated"
    u = tp.action(a["t1"] + 2.0, "up"); w = tp.action(u["t1"] + 1.0, "wave"); f = tp.action(w["t1"] + 1.0, "fall"); g = tp.action(f["t1"] + 1.0, "up")
    T = np.arange(1.5, g["t1"] + 1.0, 1 / 30); V = np.array([e.body(t)[0] for t in T])
    sp = np.linalg.norm(np.diff(V, axis=0), axis=2).max(1) * 30; z = V[:, :, 2].min(1)
    calm = ~((T[:-1] > f["t0"]) & (T[:-1] < f["t1"]))                    # the fall's impact is fast by nature
    assert np.percentile(sp[calm], 99) < 8.0 and z.min() > -0.04, (np.percentile(sp[calm], 99), z.min())
    m = (T > f["t1"] + 0.2) & (T < g["t0"]); assert z[m].max() < 0.03, "lying body on the floor"
    labs = [l["label"] for l in tp.labels()]
    assert all(k in labs for k in ("walk", "sit", "stand_up", "wave", "fall", "get_up")), labs
    cp = Teleop.from_dict(tp.to_dict())
    assert max(np.abs(av.surface(cp, t) - av.surface(tp, t)).max() for t in (3.0, a["t1"] + 1.0, w["t0"] + 1.0, f["t1"] + 0.5)) < 1e-9
    return f"couch seat {np.round(pt, 2)}: hips {np.round(hips, 2)}; sit / stand / wave / fall / get up; p99 vertex speed {np.percentile(sp[calm], 99):.1f} m/s (fall excluded), lowest {z.min() * 100:.1f} cm; process copy identical"


def test_drive_hand_gestures():
    """hand:<gesture> actions: the right hand reaches the gesture target, the fingers take the hand shape, label hand_<g>."""
    import numpy as np
    from discosim.avatar import characters
    from discosim.avatar.skinned import Avatar
    from discosim.avatar.teleop import Teleop
    from discosim.avatar.gesture import STAND_GESTURES, G_RAISE
    av = Avatar(characters.path_of("dad_bod"), 1.78); I = av.index
    rest_tip = None
    for g in ("fist", "point", "push"):
        tp = Teleop(av.hips_h, pos=(0, 0), heading=0.0); a = tp.action(0.0, "hand:" + g)
        assert a is not None and a["label"] == STAND_GESTURES[g][0] and tp.busy(1.0)
        R, p = av.pose_source(tp, G_RAISE + 0.4, ik=False)
        assert p[I["RightHand"]][0] > 0.15 and p[I["RightHand"]][2] > 1.1            # hand raised in front of the body
        tip, mcp = p[I["RightHandMiddle3"]], p[I["RightHandMiddle1"]]
        if g == "fist": assert np.linalg.norm(tip - p[I["RightHand"]]) < np.linalg.norm(mcp - p[I["RightHand"]]) * 1.25
        if g == "point": assert np.linalg.norm(p[I["RightHandIndex3"]] - p[I["RightHand"]]) > np.linalg.norm(tip - p[I["RightHand"]]) * 1.3
    assert any(l["label"] == "hand_push" for l in tp.labels())
    R, p = av.pose_source(tp, a["t1"] + 0.5, ik=False); assert p[I["RightHand"]][2] < 1.05      # lowered again
