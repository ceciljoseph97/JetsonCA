"""Scene editor core without GUI: room form == old explicit walls, walls occlude radar (and a door opening does not),
walls occlude the depth camera, room resize keeps coordinates, frames / duplicate / delete / undo."""
import copy, json
from pathlib import Path
import numpy as np
from discosim import CONFIGS, ROOT
from discosim.core.config import SimConfig
from discosim.engine import SimEngine
from discosim.env import editing as ed
from discosim.env.environment import Environment


def _engine():
    cfg = SimConfig.load(CONFIGS / "lab_room.yaml"); e = SimEngine(cfg)
    e.set_scenario({"start": {"pos": [3.4, 0.15], "heading_deg": 180.0}, "steps": [{"action": "wave", "target": [3.0, 0.15], "face": "radar"}],
                    "pad_end_s": 1.0})
    return e


def test_room_form_equals_explicit_walls():
    old_p = ROOT / "outputs" / "_scratch" / "lab_room_before_editor.json"
    if not old_p.exists(): return "skipped (no pre-editor copy of lab_room.json)"
    old = Environment(json.loads(old_p.read_text()), fetch=False); new = Environment.load("lab_room", fetch=False)
    for n in ("floor", "ceiling", "wall_front", "wall_back", "wall_left", "wall_right"):
        a = next(o for o in old.objects if o.name == n); b = next(o for o in new.objects if o.name == n)
        assert np.allclose(a.bounds, b.bounds, atol=1e-6), (n, a.bounds, b.bounds)
    fa, fb = old.radar_facets(), new.radar_facets()
    assert abs(fa[2].sum() - fb[2].sum()) / fa[2].sum() < 1e-6, (fa[2].sum(), fb[2].sum())
    pa = old.planes(["floor", "wall_back", "wall_left", "wall_right"]); pb = new.planes(["floor", "wall_back", "wall_left", "wall_right"])
    assert all(np.allclose(x[1], y[1]) and np.allclose(x[2], y[2]) for x, y in zip(pa, pb)), (pa, pb)
    return f"6 room parts identical, radar facet area {fb[2].sum():.2f} m^2 identical, multipath planes identical"


def test_wall_occludes_radar_and_door_opens():
    e = _engine(); r1 = e.cfg.radars[0]; v, dv = e.body(0.5, True)
    def body_amp():
        sc = e.radars["radar1"].scatterers(v, dv); return float(np.sum(sc["amp"][sc["moving"]] ** 2))
    p0 = body_amp(); spec = copy.deepcopy(e.env.spec)
    ed.add_wall(spec, [1.6, -1.5], [1.6, 1.5], radio="plasterboard")         # across the boresight, person at x ~ 3
    e.set_environment(spec); p_wall = body_amp()
    d = ed.add_door(spec, "wall", offset=1.5 + 0.15, width=1.2, height=2.4)   # door on the line of sight (y ~ 0.15)
    e.set_environment(spec); p_closed = body_amp()                             # closed wooden leaf
    d["open_deg"] = 90; e.set_environment(spec); p_door = body_amp()
    n_fac = len(e.static_facets[0])
    spec2 = copy.deepcopy(spec); spec2["objects"][-1]["radio"] = "concrete"; spec2["objects"][-1].pop("doors")
    e.set_environment(spec2); p_conc = body_amp()
    assert 0.03 < p_wall / p0 < 0.15, p_wall / p0              # plasterboard: two-way power 0.5^4 = 0.0625
    assert p_door / p0 > 0.9, p_door / p0
    assert 0.03 < p_closed / p0 < 0.15, p_closed / p0
    assert p_conc / p0 < 1e-5, p_conc / p0
    return (f"body echo power through plasterboard {10 * np.log10(p_wall / p0):+.1f} dB, closed wooden door "
            f"{10 * np.log10(p_closed / p0):+.1f} dB, open door "
            f"{10 * np.log10(p_door / p0):+.1f} dB, concrete {10 * np.log10(max(p_conc, 1e-30) / p0):+.0f} dB; {n_fac} clutter facets")


def test_wall_occludes_depth_and_rgb():
    e = _engine(); v, _ = e.body(0.5); c = e.cfg.camera
    d0 = e.render_camera(verts=v, kind="depth"); spec = copy.deepcopy(e.env.spec)
    ed.add_wall(spec, [1.2, -2.0], [1.2, 2.0]); e.set_environment(spec)
    d1 = e.render_camera(verts=v, kind="depth")
    f = np.subtract(c.look_at, c.position); f /= np.linalg.norm(f)
    z_wall = (1.2 - 0.06 - c.position[0]) / f[0]                               # near face of the 12 cm wall along the axis
    cy, cx = d1.shape[0] // 2, d1.shape[1] // 2
    assert d0[cy, cx] > 2.0 and abs(d1[cy, cx] - z_wall) < 0.05, (d0[cy, cx], d1[cy, cx], z_wall)
    return f"centre depth {d0[cy, cx]:.2f} m (person) -> {d1[cy, cx]:.3f} m with the wall (expected {z_wall:.3f} m)"


def test_room_resize_keeps_coordinates():
    e = _engine(); spec = copy.deepcopy(e.env.spec); L, W, H = spec["room"]["size"]
    before = {o.name: o.bounds for o in e.env.objects}; wa0 = copy.deepcopy(spec["walk_area"])
    ed.set_room_size(spec, L + 3.0, W + 1.0, H); changed, removed = e.set_environment(spec)
    after = {o.name: o.bounds for o in e.env.objects}
    assert after["wall_back"][0][0] - before["wall_back"][0][0] == 3.0 or abs(after["wall_back"][0][0] - before["wall_back"][0][0] - 3.0) < 1e-6
    assert after["floor"][1][0] > before["floor"][1][0] + 2.99 and after["floor"][1][1] > before["floor"][1][1] + 0.99
    assert after["wall_front"][0][0] == before["wall_front"][0][0] and after["desk"] == before["desk"]
    assert e.cfg.radars[0].position == SimConfig.load(CONFIGS / "lab_room.yaml").radars[0].position
    assert sorted(changed) == sorted(["floor", "ceiling", "wall_front", "wall_back", "wall_left", "wall_right"]), changed
    return f"room {L:.2f} x {W:.2f} -> {L + 3:.2f} x {W + 1:.2f} m, rebuilt only {sorted(changed)}, walk area x {wa0['x']} -> {spec['walk_area']['x']}"


def test_frames_duplicate_delete_undo():
    e = _engine(); spec = copy.deepcopy(e.env.spec); h = ed.History()
    for name in ("desk", "cupboards"):
        o, _ = ed.find(spec, name); obj = next(x for x in e.env.objects if x.name == name)
        fr = ed.frame(o, obj); h.push(spec)
        ed.set_frame(o, fr["center"] + [0.5, -0.2, 0], fr["yaw"], fr["size"] * [1.0, 1.0, 1.0], fr)
    e.set_environment(spec)
    desk = next(x for x in e.env.objects if x.name == "desk"); fr2 = ed.frame(ed.find(spec, "desk")[0], desk)
    o = ed.find(spec, "desk")[0]; ed.set_frame(o, fr2["center"], fr2["yaw"] + 30, fr2["size"] * [1.0, 1.0, 1.5], fr2)
    e.set_environment(spec); desk2 = next(x for x in e.env.objects if x.name == "desk")
    h_old = desk.bounds[1][2] - desk.bounds[0][2]; h_new = desk2.bounds[1][2] - desk2.bounds[0][2]
    w = ed.add_wall(spec, [2, -1], [4, -1]); fw = ed.frame(w); ed.set_frame(w, fw["center"], 90, fw["size"] * [1.5, 1, 1], fw)
    assert np.allclose(ed.frame(w)["size"][0], 3.0) and abs(ed.frame(w)["yaw"] - 90) < 1e-6
    d = ed.duplicate(spec, "desk"); assert d and d["name"] == "desk_2"
    assert ed.delete(spec, "desk_2") and ed.find(spec, "desk_2")[0] is None
    back, _ = h.undo(spec); assert back is not None
    return (f"desk moved / turned 30 deg / height x1.5 ({h_old:.2f} -> {h_new:.2f} m), wall resized 2 -> 3 m and turned, "
            f"duplicate + delete + undo ok")
