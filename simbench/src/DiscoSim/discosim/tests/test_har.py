"""Simulated HAR set (tools/har_clips.py): activity scenarios on the real mocap clips (numpy only, no rendering)."""
import math
import numpy as np


class _Stage:                                   # free floor 1.4-3.6 m in front of a radar at (2.7, 5.95) looking +y
    o = np.array([2.7, 5.95])
    def sample(self, rng, tries=0, r_max=None, r_min=None): return np.array([2.7 + rng.uniform(-1, 1), 5.95 + rng.uniform(r_min or 2.0, r_max or 4.2)])
    def face(self, p, rng, jitter_deg=25.0): v = self.o - p; return math.degrees(math.atan2(v[1], v[0])) + rng.uniform(-jitter_deg, jitter_deg)
    def path(self, rng, length_m, min_leg=1.0):
        pts = [self.sample(rng)]; tot = 0.0
        while tot < length_m:
            q = self.sample(rng)
            if np.linalg.norm(q - pts[-1]) >= min_leg: tot += np.linalg.norm(q - pts[-1]); pts.append(q)
        return pts


def _scn(act, seed=1, dur=12.0):
    from discosim.avatar import motion as mo
    from discosim.tools import har_clips as H
    return mo.Scenario(H.activity_spec(act, np.random.default_rng(seed), _Stage(), dur), 0.95, radar_xy=(2.7, 5.95))


def test_every_activity_long_enough_and_labelled():
    from discosim.tools import har_clips as H
    want = {"walk_slow": "walk_slow", "walk_fast": "walk", "sit_floor": "sit_floor", "stand_up": "stand_up", "wave": "wave",
            "exercise": "exercise", "stand_idle": "stand_idle"}
    for act in H.ACTIVITIES:
        s = _scn(act); labs = [l["label"] for l in s.labels()]
        assert s.duration >= 12.0, (act, s.duration)
        assert want[act] in labs, (act, labs)
        assert not s.props(), (act, s.props())                     # no chair: nobody sits on a chair here


def test_floor_sit_and_get_up_heights_and_continuity():
    s = _scn("sit_floor"); hz = [(0.95 + s.pose(t)[2]) / 0.95 for t in np.arange(0, 12, 0.25)]
    assert min(hz) < 0.45 and hz[0] > 0.9                         # starts standing, ends on the floor
    s = _scn("stand_up"); T = np.arange(0, s.duration, 0.05); z = np.array([s.pose(t)[2] for t in T])
    assert (0.95 + z[5]) / 0.95 < 0.45 and (0.95 + z[-1]) / 0.95 > 0.9    # starts on the floor, ends standing
    assert np.abs(np.diff(z)).max() < 0.06                        # reversed clip joins the held floor pose without a jump


def test_idle_micro_motion_on_held_poses():
    s = _scn("stand_idle"); w = [s.idle_mode(t) for t in np.arange(2, 12, 0.5)]
    assert all(m == "stand" and x > 0.9 for m, x in w)
    s = _scn("sit_floor"); m, x = s.idle_mode(11.5); assert m == "floor" and x > 0.9
    s = _scn("walk_slow"); assert s.idle_mode(3.0)[1] == 0.0       # no idle sway while walking


def test_reverse_clip_plays_backwards():
    from discosim.avatar import motion as mo
    sp = {"start": {"pos": [0, 0], "heading_deg": 0}, "steps": [{"action": "sit_stretch_114_16", "from_s": 8.8, "play_s": 8.8, "reverse": True}]}
    s = mo.Scenario(sp, 0.95); assert abs(s.segs[0]["t1"] - 8.8) < 0.02 and s.segs[0]["fe"] < s.segs[0]["fs"]


def test_gender_balance():
    from discosim.tools import har_clips as H
    assert H.gender("rb_female_adult_03") == "female" and H.gender("rb_male_adult_05") == "male" and H.gender("dad_bod") == "male"
    assert H.timing("sync", 3)["global_sync"] and H.timing("async", 3)["sensors"]["radar2"]["trigger"] is False


def test_har_jobs_args_parse():
    """the GUI's options give a command line har_clips accepts (shards split whole character blocks)"""
    import argparse
    from discosim.tools import har_jobs as J, har_clips as H
    o = J.Options(activities=["wave", "exercise"], characters="dad_bod,rb_female_adult_03", reps=3, shards=2, radar_preset="bgt60tr13c_balanced", bundle=False)
    seen = {}
    orig, orig_c = H.run_generate, H.run_check
    try:
        H.run_generate = lambda a: seen.setdefault(a.shard, a); H.run_check = lambda a: seen.setdefault("check", a)
        for args in J.shard_args(o): H.main(args)
        H.main(J.check_args(o))
        H.main(J.base_args(J.Options(vary=False, characters="dad_bod")) + ["--shard", "0/1"])
    finally:
        H.run_generate, H.run_check = orig, orig_c
    a = seen["0/2"]; assert a.activities == "wave,exercise" and a.reps == 3 and a.radar_preset == "bgt60tr13c_balanced" and not a.bundle
    assert a.scenes == "raum241,lab_room" and a.vary and a.occluder_p == 0.35 and seen["0/1"].vary is False
    assert "1/2" in seen and seen["check"].check and J.estimate(o, 2)["takes"] == 12
    assert "--shard" in J.command_line(o) and "--check" in J.command_line(o, check=True)


def test_floor_clips_cut_the_walk_and_wave_repeats():
    """verified sheets: the floor clip walks 1.3 m before sitting (to the camera), getting up must not walk backwards"""
    for act in ("sit_floor", "stand_up"):
        s = _scn(act); xy = np.array([s.pose(t)[1] for t in np.arange(0, 12, 0.1)])
        assert np.linalg.norm(xy.max(0) - xy.min(0)) < 0.5, (act, xy.max(0) - xy.min(0))
    s = _scn("wave"); assert sum(l["label"] == "wave" for l in s.labels()) >= 4


def test_scene_rotation_and_rig_jitter():
    """every person in both rooms with 2 repeats; the rig moves as one rigid body and comes back"""
    import types
    from discosim.tools import har_clips as H
    a = types.SimpleNamespace(scenes="raum241,lab_room", reps=2)
    P = H.plan_takes(a, ["m1", "f1"], ["wave"])
    assert [(c, r, sc) for c, r, _, sc in P] == [("m1", 0, "raum241"), ("m1", 1, "lab_room"), ("f1", 0, "lab_room"), ("f1", 1, "raum241")]
    R = lambda p, la: types.SimpleNamespace(position=list(p), look_at=list(la))
    cfg = types.SimpleNamespace(radars=[R([2.7, 5.95, 0.82], [2.7, 9.0, 1.0]), R([3.3, 5.95, 0.82], [3.3, 9.0, 1.0])], camera=R([3.0, 5.97, 0.9], [3.0, 9.0, 1.25]))
    eng = types.SimpleNamespace(cfg=cfg, rebuild_radars=lambda: None)
    rig = H.Rig(eng); d0 = np.linalg.norm(np.subtract(cfg.radars[0].position, cfg.radars[1].position))
    v = rig.apply(eng, np.random.default_rng(3), 1.0)
    assert abs(np.linalg.norm(np.subtract(cfg.radars[0].position, cfg.radars[1].position)) - d0) < 1e-9   # rigid
    assert abs(v["yaw_deg"]) <= 12 and abs(v["lateral_m"]) <= 0.35 and cfg.radars[0].position != [2.7, 5.95, 0.82]
    rig.reset(eng); assert np.allclose(cfg.radars[0].position, [2.7, 5.95, 0.82]) and np.allclose(cfg.camera.look_at, [3.0, 9.0, 1.25])
