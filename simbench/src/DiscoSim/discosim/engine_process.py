"""Sensor server process: its own OpenGL context, its own GIL, its own copy of the engine (environment, avatar,
scenario, radars). The GUI process only sends small messages; nothing heavy runs on the GUI thread.

request  ("render", tag, kind, t)           RGB / depth / thermal at sim time t (avatar posed here)
         ("radar", tag, names, t)           fast-radar frames + DSP for these radars at t (DSP state kept here)
         ("config", cfg_dict)               sensors changed (camera / depth / thermal / radars / foot IK)
         ("scenario", spec)                 scenario changed (same deterministic Scenario + foot IK as the GUI)
         ("env", name, material, kappa, temp_c)
         ("env_spec", spec)                 scene editor: edited environment (objects, walls, doors, room size)
         ("reset_dsp",)                     timeline jump: restart MTI / micro-Doppler state
         None                               quit
result   ("ready", info) | ("frame", tag, kind, t, image, ms, verts|None) | ("radar", tag, t, outs, label, ms) | ("error", text)
Render requests: newest per tag wins (monitors never queue up); radar requests are served in order."""
from __future__ import annotations
import queue, time, traceback


def serve(cfg_dict, req_q, res_q, return_verts=False, clock=None):
    """clock: optional shared mp.Value('d') with the GUI sim time. With ("auto", kind | (kinds...)) the server renders
    the 'monitor' tag on its own whenever the clock moves (each kind in turn) (no request round trip; frame rate = 1 / render time)."""
    import numpy as np
    from discosim.core.config import SimConfig
    from discosim.engine import SimEngine
    try:
        eng = SimEngine(SimConfig.from_dict(cfg_dict))
        if cfg_dict.get("_spec"): eng.set_scenario(cfg_dict["_spec"])
    except Exception:
        res_q.put(("error", traceback.format_exc())); return
    gl = None
    if return_verts is not None and clock is not None:                  # render servers: which GPU does OpenGL use here?
        try:
            import pyvista as pv; gl = pv.GPUInfo().renderer
        except Exception as ex:
            gl = f"unknown ({str(ex)[:40]})"
    res_q.put(("ready", {"verts": len(eng.avatar.v_rest), "gl": gl, "pid": __import__("os").getpid()}))

    def close(kinds):
        for k in kinds:
            if k == "rgb" and eng._camera is not None: eng._camera.close(); eng._camera = None
            elif k in eng._renderers: eng._renderers.pop(k).close()

    auto = None; last_auto = None; gen = 0; last_verts_t = 0.0
    while True:
        if auto is not None and clock is not None:
            key = (auto, round(clock.value, 6), gen)
            if key != last_auto:
                last_auto = key; t = key[1]
                try:
                    t0 = time.perf_counter(); v, _ = eng.body(t)
                    send_v = return_verts and time.perf_counter() - last_verts_t > 0.06       # verts for the 3D view <= ~15 Hz
                    if send_v: last_verts_t = time.perf_counter()
                    for i, kind in enumerate((auto,) if isinstance(auto, str) else auto):   # one kind, or several (All views tab)
                        img = eng.render_camera(verts=v, kind=kind)
                        res_q.put(("frame", "monitor", kind, t, img, (time.perf_counter() - t0) * 1e3,
                                   v.astype(np.float32) if send_v and i == 0 else None)); t0 = time.perf_counter()
                except Exception:
                    res_q.put(("error", traceback.format_exc()))
            try: msgs = [req_q.get(timeout=0.004)]
            except queue.Empty: continue
        else:
            msgs = [req_q.get()]
        while True:
            try: msgs.append(req_q.get_nowait())
            except queue.Empty: break
        renders = {}; radars = []
        for m in msgs:
            if m is None:
                close(["rgb", *list(eng._renderers)]); return
            op = m[0]
            try:
                if op == "render": renders[m[1]] = m
                elif op == "radar": radars.append(m)
                elif op == "config":
                    new = SimConfig.from_dict(m[1]); old = eng.cfg; stale = []
                    if new.camera != old.camera: stale += ["rgb", "rgb_fast", "depth", "thermal"]
                    if new.depth != old.depth: stale.append("depth")
                    if new.thermal != old.thermal: stale.append("thermal")
                    eng.cfg.camera, eng.cfg.depth, eng.cfg.thermal = new.camera, new.depth, new.thermal
                    close(sorted(set(stale)))
                    if [r.to_dict() for r in new.radars] != [r.to_dict() for r in old.radars]:
                        eng.cfg.radars = new.radars; eng.rebuild_radars()
                    if new.foot_ik != old.foot_ik: eng.cfg.foot_ik = new.foot_ik
                    if (new.idle_motion or {}) != (old.idle_motion or {}): eng.set_idle_motion(new.idle_motion)
                    gen += 1
                elif op == "drive":                                       # GUI drive mode: Teleop state (dict)
                    eng.set_drive(m[1]); gen += 1
                elif op == "drive_cmd":                                   # one more steering command
                    if getattr(eng.source, "cmds", None) is not None: eng.source.add(m[1]); gen += 1
                elif op == "drive_act":                                   # an action (sit, wave, fall, get up ...)
                    if getattr(eng.source, "cmds", None) is not None: eng.source.add_action(m[1]); gen += 1
                elif op == "character":                                   # GUI Character menu: swap the body
                    eng.set_character(m[1], m[2], m[3] if len(m) > 3 else True); gen += 1
                elif op == "scenario":
                    eng.footlock = None; eng.avatar._locks = {}; eng.set_scenario(m[1]); gen += 1
                elif op == "env":
                    _, name, mat, kappa, temp = m
                    o = next(x for x in eng.env.objects if x.name == name)
                    o.radio_material, o.kappa, o.temperature_c = mat, kappa, temp
                    eng.static_facets = eng.env.radar_facets(); eng.rebuild_radars(); close(["thermal"]); gen += 1
                elif op == "env_spec":                                    # scene editor: whole environment spec
                    eng.set_environment(m[1]); gen += 1
                elif op == "reset_dsp":
                    eng.reset_dsp()
                elif op == "auto":
                    auto = m[1]; gen += 1
                elif op == "poke":
                    gen += 1
            except Exception:
                res_q.put(("error", traceback.format_exc()))
        for _, tag, names, t in radars:
            t0 = time.perf_counter()
            try:
                v, dv = eng.body(t, True); outs = {}
                for n in names:
                    if n in eng.radars:
                        o = eng.radar_frame(n, t, v, dv); o["raw"] = o["raw"].astype(np.complex64 if np.iscomplexobj(o["raw"]) else np.float32); outs[n] = o
                res_q.put(("radar", tag, t, outs, eng.labels_at(t), (time.perf_counter() - t0) * 1e3))
            except Exception:
                res_q.put(("error", traceback.format_exc()))
        for tag, (_, _, kind, t) in renders.items():
            t0 = time.perf_counter()
            try:
                v, _ = eng.body(t); img = eng.render_camera(verts=v, kind=kind)
                res_q.put(("frame", tag, kind, t, img, (time.perf_counter() - t0) * 1e3,
                           v.astype(np.float32) if return_verts else None))
            except Exception:
                res_q.put(("error", traceback.format_exc()))
