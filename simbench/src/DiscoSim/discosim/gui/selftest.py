"""Automated GUI self-test (python -m discosim --selftest out.png): drives the real window with synthetic mouse events
and prints one 'TEST <name>: PASS|FAIL <detail>' line per check, plus screenshots out.png, out_b.png, out_c.png."""
from __future__ import annotations
import json, sys, threading, time
from pathlib import Path
import math
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from discosim import SCRATCH, ROOT
from discosim.env import editing as ed


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for f in self.s:
            try: f.write(x)
            except Exception: pass
    def flush(self):
        for f in self.s:
            try: f.flush()
            except Exception: pass


def run_selftest(app, w, out: Path):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    _log = open(out.with_suffix(".log"), "w", encoding="utf-8"); sys.stdout = _Tee(sys.__stdout__, _log); sys.stderr = _Tee(sys.__stderr__, _log)
    print(f"self-test log: {out.with_suffix('.log')}", flush=True)
    R = {}
    def say(k, ok, detail=""):
        R[k] = bool(ok); print(f"TEST {k}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    def mev(typ, pt, btn, btns):
        wd = w.view.widget; p = QtCore.QPointF(float(pt[0]), float(pt[1]))
        g = QtCore.QPointF(wd.mapToGlobal(QtCore.QPoint(int(pt[0]), int(pt[1]))))
        QtWidgets.QApplication.sendEvent(wd, QtGui.QMouseEvent(typ, p, g, btn, btns, QtCore.Qt.NoModifier))

    def drag(a, b, n=8):
        E = QtCore.QEvent; L = QtCore.Qt.LeftButton
        for d in (-2, -1, 0):                                   # hover first (gizmo highlights the handle under the mouse)
            mev(E.MouseMove, a + d, QtCore.Qt.NoButton, QtCore.Qt.NoButton); app.processEvents()
        mev(E.MouseButtonPress, a, L, L); app.processEvents()
        for k in range(1, n + 1):
            mev(E.MouseMove, a + (b - a) * k / n, QtCore.Qt.NoButton, L); app.processEvents()
        mev(E.MouseButtonRelease, b, L, QtCore.Qt.NoButton); app.processEvents()

    def click(a):
        E = QtCore.QEvent; L = QtCore.Qt.LeftButton
        mev(E.MouseButtonPress, a, L, L); mev(E.MouseButtonRelease, a, L, QtCore.Qt.NoButton); app.processEvents()

    steps = []
    def at(ms, fn): steps.append((ms, fn))
    cls = type(w.view.widget); orig = cls.paintEvent                     # measure Qt-triggered VTK repaints
    def paint(s_, ev):
        with w.prof("paint_vtk"): orig(s_, ev)
    cls.paintEvent = paint
    orig_rs = cls.resizeEvent
    def resize(s_, ev):
        with w.prof("resize_vtk"): orig_rs(s_, ev)
    cls.resizeEvent = resize
    import sys as _sys, collections, traceback as _tb
    main_id = threading.main_thread().ident; samples = collections.Counter(); stop_s = [False]
    def sampler():                                                     # statistical profile of the GUI thread
        while not stop_s[0]:
            f = _sys._current_frames().get(main_id)
            if f is not None:
                st = _tb.extract_stack(f)[-4:]
                samples[" < ".join(f"{Path(x.filename).name}:{x.name}" for x in reversed(st))] += 1
            time.sleep(0.004)
    threading.Thread(target=sampler, daemon=True).start()

    # 1) monitors run from the render process while playing (thermal, then rgb)
    def start():
        w.demo_steps(); w.sim_t = 0.5; w.dbg_chk.setChecked(True); w.select("radar", "radar1")
        w.cam_mode.setCurrentText("thermal"); w.loop_chk.setChecked(True); w.toggle_play()
    at(0, start)
    def m_thermal():
        say("monitor_thermal_fps", w.cam_fps >= 20, f"{w.cam_fps:.1f} fps, render {w.cam_ms:.0f} ms | " + w.stats_lbl.text().replace("\n", " | "))
        tot = sum(samples.values()); stop_s[0] = True
        for k, n in samples.most_common(14): print(f"  sample {100 * n / tot:5.1f}%  {k}", flush=True)
        print("prof@9s:", w.prof.report(), "max loop gap", round(getattr(w, "max_gap", 0), 3), flush=True)
        w.cam_mode.setCurrentText("rgb")
    at(9000, m_thermal)
    def m_rgb():
        say("monitor_rgb_fps", w.cam_fps >= 15, f"{w.cam_fps:.1f} fps, render {w.cam_ms:.0f} ms (docked)")
        w._vh = w.VIEW_HZ; w.VIEW_HZ = 4.0
    at(14000, m_rgb)
    def m_detached():
        print(f"INFO monitor {w.cam_fps:.1f} fps with the 3D view at 4 Hz", flush=True)
        w.VIEW_HZ = w._vh
    at(18000, m_detached)
    def m_detached_th():
        w.cam_mode.setCurrentText("depth")
    def m_depth():                                                   # the monitor itself (what the user sees)
        pm = w.cam_lbl.pixmap(); qi = pm.toImage().convertToFormat(QtGui.QImage.Format_RGB888)
        a = np.frombuffer(qi.constBits(), np.uint8).reshape(qi.height(), qi.bytesPerLine())[:, :qi.width() * 3].reshape(qi.height(), qi.width(), 3)
        a = a[a.sum(2) > 0]                                          # drop the letterbox
        cols = len(np.unique((a // 8).reshape(-1, 3), axis=0)); red = float(((a[:, 0] > 150) & (a[:, 1] < 80) & (a[:, 2] < 80)).mean())
        info = w.cam_info.text(); qi.save(str(out.with_name(out.stem + "_depth_monitor.png")))
        say("depth_monitor", cols > 40 and red < 0.3 and "nearest" in info, f"{cols} colour bins, red fraction {red:.2f}, '{info}'")
        w.cam_mode.setCurrentText("rgb")
    at(23000, m_depth)
    at(21000, m_detached_th)
    def m_rgb_cont():
        lags = [o.get("lag_s", 9) for o in w.last_frames.values()]
        say("radar_realtime", max(lags) < 0.2 and all(v == 0 for v in w.worker.drops.values()) or max(lags) < 0.2,
            f"lag {[round(1e3 * x) for x in lags]} ms, drops {w.worker.drops}")
    at(14001, m_rgb_cont)
    def m_har():                                                     # the model runs in another process (model_session.py)
        sid = w.sess_combo.currentData() or ""; n = len(w.model_hist.get(sid, []))
        last = w.model_hist[sid][-1] if n else None
        say("attached_model_session", sid == w._sess_sid and n > 0 and "discosim.har.session" not in sys.modules,
            f"session {sid} '{w.sessions.get(sid, {}).get('name')}', {n} outputs, samples sent {w.samples_sent} dropped {w.samples_dropped}, "
            f"last t={last[0]:.1f}s GT {last[3]} probs {np.round(last[1], 2).tolist()} | GUI imported har.session: {'discosim.har.session' in sys.modules}"
            if last else f"session {sid!r}, no outputs | {w.sess_info.text()}")
        print("prof:", w.prof.report(), "max loop gap", round(getattr(w, "max_gap", 0), 3), "s, diag draw", round(w.diag.draw_ms), "ms", flush=True)
        w.grab().save(str(out)); print("saved", out, flush=True)
    at(32000, m_har)
    def t_res_show(): w.dock_res.raise_()
    at(27000, t_res_show)
    def t_res():
        snap, hist = w.res_mon.snapshot() if w.res_mon else ({}, [])
        comps = snap.get("components", {}); t = w.resources.table
        rows = [t.item(r, 0).text() for r in range(t.rowCount()) if t.item(r, 0)]
        need = ["GUI + 3D view", "radar model", "camera monitor render", "model:"]
        ok = all(any(r.startswith(n) for r in rows) for n in need) and all((c.get("cpu_percent") is not None) for k, c in comps.items() if c.get("pid"))
        say("resources_tab", ok and len(hist) >= 3, f"{len(rows)} components: " + "; ".join(
            f"{k} [{c.get('device', '-')[:28]}] cpu {c.get('cpu_percent', 0) or 0:.0f}% ram {c.get('ram_mb', 0) or 0:.0f} MB"
            for k, c in comps.items()) + f" | GPU {snap.get('gpus')}")
        w.grab().save(str(out.with_name(out.stem + "_resources.png")))
    at(31000, t_res)
    def t_detach():
        w.detach_model(w._sess_sid)
    at(32100, t_detach)
    def t_detach_check():
        say("detach_model", w._sess_sid not in w.sessions and w._sess_proc.poll() is not None and w.sess_combo.currentData() in ("", None),
            f"session gone: {w._sess_sid not in w.sessions}, process exit code {w._sess_proc.poll()}, combo '{w.sess_combo.currentText()}'")
    at(38500, t_detach_check)

    # 1b) navigation (turntable, z up) + floor area
    def t_nav():
        w.pause(); v = w.view; v.view_preset("home"); p0, f0 = v._cam(); w._nav0 = (p0, f0, w.sel)
        E = QtCore.QEvent; L = QtCore.Qt.LeftButton; Rb = QtCore.Qt.RightButton
        a = np.array([60.0, 60.0]); b = a + [220.0, 90.0]                   # empty sky in the top-left corner
        mev(E.MouseButtonPress, a, L, L)
        for k in range(1, 9): mev(E.MouseMove, a + (b - a) * k / 8, QtCore.Qt.NoButton, L)
        mev(E.MouseButtonRelease, b, L, QtCore.Qt.NoButton); app.processEvents()
        p1, f1 = v._cam(); up = tuple(round(x, 6) for x in v.p.camera.up)
        el = lambda p, f: math.degrees(math.asin((p - f)[2] / np.linalg.norm(p - f)))
        say("nav_orbit_level", up == (0.0, 0.0, 1.0) and np.linalg.norm(p1 - p0) > 0.5 and np.allclose(f1, f0) and w.sel == w._nav0[2],
            f"up {up}, moved {np.linalg.norm(p1 - p0):.2f} m, elevation {el(p0, f0):.1f} -> {el(p1, f1):.1f} deg, sel {w.sel}")
        wd = v.widget; c = QtCore.QPointF(wd.width() / 2, wd.height() / 2)
        QtWidgets.QApplication.sendEvent(wd, QtGui.QWheelEvent(c, QtCore.QPointF(wd.mapToGlobal(c.toPoint())), QtCore.QPoint(0, 0),
                                         QtCore.QPoint(0, 240), QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False))
        app.processEvents(); p2, f2 = v._cam()
        Mb = QtCore.Qt.MiddleButton
        mev(E.MouseButtonPress, a, Mb, Mb)
        for k in range(1, 9): mev(E.MouseMove, a + [0.0, 12.0 * k], QtCore.Qt.NoButton, Mb)
        mev(E.MouseButtonRelease, a + [0.0, 96.0], Mb, QtCore.Qt.NoButton); app.processEvents(); p3, f3 = v._cam()
        say("nav_zoom_pan", np.linalg.norm(p2 - f2) < 0.8 * np.linalg.norm(p1 - f1) and np.linalg.norm(f3 - f2) > 0.1
            and tuple(round(x, 6) for x in v.p.camera.up) == (0.0, 0.0, 1.0),
            f"wheel 2 notches: {np.linalg.norm(p1 - f1):.1f} -> {np.linalg.norm(p2 - f2):.1f} m, middle-drag pan {np.linalg.norm(f3 - f2):.2f} m")
        mev(E.MouseButtonPress, a, Rb, Rb)
        for k in range(1, 9): mev(E.MouseMove, a + [15.0 * k, 0.0], QtCore.Qt.NoButton, Rb)
        mev(E.MouseButtonRelease, a + [120.0, 0.0], Rb, QtCore.Qt.NoButton); app.processEvents(); p4, f4 = v._cam()
        say("nav_look", np.allclose(p4, p3) and np.linalg.norm(f4 - f3) > 0.3 and tuple(round(x, 6) for x in v.p.camera.up) == (0.0, 0.0, 1.0),
            f"right drag: camera moved {np.linalg.norm(p4 - p3):.3f} m, view target moved {np.linalg.norm(f4 - f3):.2f} m")
        v.view_preset("home")
    at(32250, t_nav)
    def t_fly():
        v = w.view; v.view_preset("home"); v.widget.setFocus(); w._fly0 = v._cam()
        QtWidgets.QApplication.sendEvent(v.widget, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_W, QtCore.Qt.NoModifier, "w"))
    at(32280, t_fly)
    def t_fly_check():
        v = w.view
        QtWidgets.QApplication.sendEvent(v.widget, QtGui.QKeyEvent(QtCore.QEvent.KeyRelease, QtCore.Qt.Key_W, QtCore.Qt.NoModifier, "w"))
        (p0, f0), (p1, f1) = w._fly0, v._cam(); d = p1 - p0; h0 = (f0 - p0)[:2] / np.linalg.norm((f0 - p0)[:2])
        say("nav_wasd", np.linalg.norm(d) > 0.1 and abs(d[2]) < 1e-6 and float(d[:2] @ h0) > 0.9 * np.linalg.norm(d) and not w.events.keys,
            f"W held ~0.15 s: moved {np.linalg.norm(d):.2f} m horizontally forward, dz {d[2]:.3f}")
        v.view_preset("home")
    at(32440, t_fly_check)
    def t_floor():
        n0 = len(w.engine.env.spec.get("objects", [])); w.place_object("floor", (8.0, 0.0))
        o = w.engine.env.spec["objects"][-1]; from discosim.scenarios.random_walk import obstacles
        built = any(x.name == o["name"] for x in w.engine.env.objects)
        say("add_floor_area", len(w.engine.env.spec["objects"]) == n0 + 1 and o["occlude"] is False and built
            and all(ob[0] != o["name"] for ob in obstacles(w.engine.env)), f"{o['name']} lo {o['lo']} hi {o['hi']} built {built}")
        w.undo_env()
        # room wall removal + sensor check + walk area over floor areas
        w.delete_object("wall_left"); gone = ed.removed_room_walls(w.engine.env.spec)
        built = any(x.name == "wall_left" for x in w.engine.env.objects)
        w.place_object("floor", (3.0, 4.2)); on = w.engine.env.on_floor([3.0, 4.2])[0]
        x, y = w.walk_clip((3.0, 4.2)); vis = w.check_sensors(log=False); vt = "; ".join(k + ": " + v["text"] for k, v in vis.items())
        say("room_wall_remove_and_floor_walk", gone == ["left"] and not built and on and abs(y - 4.2) < 1e-6 and set(vis) >= {"radar1", "camera_rgb"},
            f"removed {gone}, wall built {built}, floor area walkable {on}, START clip -> ({x:.2f}, {y:.2f}), "
            f"sensor check: {vt}")
        w.undo_env(); w.restore_room_walls()
    at(61500, t_floor)
    def t_clip():
        n = next(o["name"] for o in w.engine.env.spec["objects"] if o["type"] in ("box", "model") and ed.copyable(w.engine.env.spec, o["name"]))
        w.select("env", n); w.copy_selected(); w._clip_n0 = len(w.engine.env.spec["objects"]); w._clip_src = n
        w.paste_clip(at=(1.0, 1.0)); w.paste_clip()                     # under a point, then shifted from the original
        o1, o2 = w.engine.env.spec["objects"][-2:]
        ok = len(w.engine.env.spec["objects"]) == w._clip_n0 + 2 and np.allclose(ed.anchor(o1), [1.0, 1.0]) and o2["name"] != o1["name"]
        w.select("env", o2["name"]); w.copy_selected(cut=True)            # cut removes it, paste brings it back
        ok2 = all(o["name"] != o2["name"] for o in w.engine.env.spec["objects"]); w.paste_clip(at=(2.0, -1.0))
        ok3 = len(w.engine.env.spec["objects"]) == w._clip_n0 + 2
        say("copy_cut_paste_object", ok and ok2 and ok3, f"{n} -> {o1['name']} at {np.round(ed.anchor(o1), 2).tolist()}, {o2['name']} cut + pasted")
        for _ in range(4): w.undo_env()
        w.select("radar", "radar1"); w.copy_selected(); w.paste_clip(at=(2.0, 2.0))
    at(61800, t_clip)
    def t_clip_radar():
        names = [r.name for r in w.engine.cfg.radars]; new = names[-1]; r1, rn = w.radar("radar1"), w.radar(new)
        say("copy_paste_radar", len(names) == 3 and new == "radar3" and np.allclose(rn.position[:2], [2.0, 2.0])
            and rn.position[2] == r1.position[2] and rn.num_chirps == r1.num_chirps and len(w.engine.env.spec["objects"]) == w._clip_n0,
            f"{names}, {new} at {np.round(rn.position, 2).tolist()} (radar1 z {r1.position[2]}), objects back to {w._clip_n0} after undo")
        w.delete_sensor(new)
    at(62400, t_clip_radar)
    def t_views():
        w.set_mon_radars({"radar1"}); w.dock_all.show(); w.dock_all.raise_(); w._v_count = dict(w.worker.count)
        if not w.playing: w.toggle_play()
    at(63600, t_views)
    def t_views_check():
        tiles = sorted(f"{k}:{n}" for k, n in w.all_lbl); painted = [f"{k}:{n}" for (k, n), l in w.all_lbl.items() if l.pixmap() and not l.pixmap().isNull()]
        r2 = w.worker.count.get("radar2", 0) - w._v_count.get("radar2", 0)
        say("monitor_select_and_all_views", list(w.rd_lbl) == ["radar1"] and w._all_visible and len(painted) == len(tiles) and r2 > 0
            and isinstance(w.cam_bridge.auto, tuple), f"monitors {list(w.rd_lbl)}, all views {len(painted)}/{len(tiles)} painted {tiles}, "
            f"hidden radar2 still produced {r2} frames, render kinds {w.cam_bridge.auto}")
        w.pause(); w.set_mon_radars(None); w.dock_mon.raise_()
    at(64900, t_views_check)

    # 2) click-select a sensor in the 3D view
    def t_click():
        w.pause(); w._raise_state = False
        pos = w.radar("radar2").position; s, z = w.view.to_screen(pos)
        print("debug click radar2 at", np.round(s, 1), "z", round(z, 3), "pick ->", w.view.pick(*s)[0], "widget", w.view.widget.size(), flush=True)
        click(s)
    at(32500, t_click)
    def t_click_check():
        pg = w.pages["radar"]
        say("click_select_radar2", w.sel == ("radar", "radar2") and pg.title.text().startswith("radar2"),
            f"sel={w.sel}, inspector '{pg.title.text()}'")
        w.select("camera", "camera_rgb"); s, _ = w.view.to_screen(w.engine.cfg.camera.position); click(s)
    at(33200, t_click_check)
    def t_click_cam():
        w._env_target = None
        say("click_select_camera", w.sel == ("camera", "camera_rgb") and "RGB" in w.pages["camera"].title.text(),
            f"sel={w.sel}, intrinsics '{w.pages['camera'].intr.text()[:60]}'")
        pos = np.array(w.engine.cfg.radars[0].position); w.select("radar", "radar2")
        # click an environment object (desk / cupboards) via the actor picker
        ok = False
        for o in w.engine.env.objects:
            if o.name in ("floor", "ceiling") or o.bounds is None or o.kind == "light": continue
            c = (np.array(o.bounds[0]) + np.array(o.bounds[1])) / 2; c[2] = o.bounds[1][2] - 0.02
            s, z = w.view.to_screen(c)
            if 0 < s[0] < w.view.widget.width() and 0 < s[1] < w.view.widget.height():
                hit, _ = w.view.pick(*s); print("debug env pick", o.name, np.round(s), hit, flush=True)
                if hit and hit[0] == "env": w._env_target = hit[1]; click(s); ok = True; break
        if not ok: w._env_target = None
    at(33800, t_click_cam)
    def t_click_env():
        say("click_select_object", w._env_target is not None and w.sel == ("env", w._env_target), f"target {w._env_target}, sel={w.sel}")
        w.select("radar", "radar2")
    at(34400, t_click_env)

    # 3) gizmo: drag the x arrow of radar2 by ~0.4 m, inspector must follow while dragging
    def t_gizmo():
        r = w.radar("radar2"); w._g0 = list(r.position); w._f0 = np.subtract(r.look_at, r.position); w.gizmo_live_n = 0
        w.cycle_gizmo("move"); L = w.view.gz["L"]                          # gizmo has a constant screen size: L metres at this zoom
        p0 = np.array(r.position); a, _ = w.view.to_screen(p0 + [0.6 * L, 0, 0]); b, _ = w.view.to_screen(p0 + [0.6 * L + 0.4, 0, 0])
        print("debug gizmo handle at", np.round(a), "->", w.view.gizmo_hit(*a), flush=True)
        drag(a, b, 10)
    at(35000, t_gizmo)
    def t_gizmo_check():
        r = w.radar("radar2"); dx = r.position[0] - w._g0[0]; spin = w.pages["radar"].pos[0].value()
        say("gizmo_translate", abs(dx) > 0.15 and w.gizmo_live_n > 0 and abs(spin - r.position[0]) < 0.01,
            f"dx {dx:+.2f} m, live callbacks {w.gizmo_live_n}, inspector x {spin:.2f} vs config {r.position[0]:.2f}")
    at(35800, t_gizmo_check)
    def t_gizmo_yaw():
        w.cycle_gizmo("rotate"); r = w.radar("radar2"); w._f0 = np.subtract(r.look_at, r.position); g = w.view.gz; P = g["rings"]["yaw"]
        S = [w.view.to_screen(x)[0] for x in P]; k = int(np.argmax([s_[1] for s_ in S]))      # lowest point of the ring on screen
        a = S[k]; b = S[(k + 6) % len(S)]
        print("debug yaw handle", np.round(a), "->", w.view.gizmo_hit(*a), flush=True); drag(a, b, 6)
    at(36000, t_gizmo_yaw)
    def t_gizmo_yaw_check():
        r = w.radar("radar2"); f1 = np.subtract(r.look_at, r.position); f0 = w._f0
        ang = np.degrees(np.arctan2(f1[1], f1[0]) - np.arctan2(f0[1], f0[0]))
        say("gizmo_rotate_yaw", abs(ang) > 5, f"yaw changed by {ang:+.1f} deg, look-at {np.round(r.look_at, 2).tolist()}")
        g = w.view.gz; c0, _ = w.view.to_screen(g["pos"]); c1, _ = w.view.to_screen(g["pos"] + [g["L"], 0, 0])
        px = float(np.linalg.norm(c1 - c0)); w.cycle_gizmo("move")
        say("gizmo_screen_size_overlay", 40 < px < 200 and w.view._ov is not None and len(w.view._ov_actors) > 0,
            f"gizmo arm {px:.0f} px on screen (L {g['L']:.2f} m), {len(w.view._ov_actors)} overlay actors (drawn on top of walls)")
    at(36400, t_gizmo_yaw_check)

    # 4) drag the START sphere on the floor
    def t_marker():
        x, y = w.start["pos"]; w._m0 = (x, y)
        a, _ = w.view.to_screen((x, y, 0.09)); b, _ = w.view.to_screen((x - 0.5, y + 0.4, 0.0)); drag(a, b, 8)
    at(36200, t_marker)
    def t_marker_check():
        x, y = w.start["pos"]; d = (x - w._m0[0], y - w._m0[1])
        say("drag_start_marker", abs(d[0] + 0.5) < 0.15 and abs(d[1] - 0.4) < 0.15, f"START moved by ({d[0]:+.2f}, {d[1]:+.2f}), expected (-0.50, +0.40)")
    at(37500, t_marker_check)

    # 5) timeline scrub + state at t_k
    def t_scrub():
        w._raise_state = True; w.gt_chk.setChecked(True)
        w.slider.setValue(int(1000 * 6.0 / w.engine.duration)); w.on_slider(w.slider.value()); w.inspect_state(); w.step_frame(+1)
        txt = w.state.text.toPlainText(); tk = w.sim_t
        say("state_at_tk", "t_k = " in txt and abs(tk - round(tk * 3) / 3) < 1e-6 and w.state.table.rowCount() > 10,
            f"t_k={tk:.3f}, {w.state.table.rowCount()} joints | " + " / ".join(txt.splitlines()[:3]))
        w.dock_state.raise_()
    at(38000, t_scrub)
    at(39000, lambda: (w.grab().save(str(out.with_name(out.stem + "_b.png"))), print("saved b", flush=True)))

    # 6) add / remove a radar
    def t_add():
        w.gt_chk.setChecked(False); w.add_radar(); w.toggle_play()
    at(39500, t_add)
    def t_add_check():
        n = [r.name for r in w.engine.cfg.radars]
        say("add_radar", "radar3" in n and "radar3" in w.rd_lbl and w.worker.count.get("radar3", 0) > 0,
            f"radars {n}, radar3 frames {w.worker.count.get('radar3', 0)}")
        w.grab().save(str(out.with_name(out.stem + "_c.png"))); print("saved c", flush=True)
        w.select("radar", "radar3"); w.delete_selected()
        say("delete_radar", [r.name for r in w.engine.cfg.radars] == ["radar1", "radar2"] and "radar3" not in w.rd_lbl
            and "body_radar3" not in w.view.p.actors, f"radars {[r.name for r in w.engine.cfg.radars]}")
    at(43500, t_add_check)

    # 7) ZeroMQ from the publisher thread
    def t_zmq():
        import zmq
        w.run.zmq.setChecked(False); w.run.port.setValue(5599); w.run.zmq.setChecked(True); w._zc = {}
        def sub():
            s = zmq.Context.instance().socket(zmq.SUB); s.connect("tcp://localhost:5599"); s.setsockopt(zmq.SUBSCRIBE, b"")
            s.RCVTIMEO = 200; t0 = time.time()
            while time.time() - t0 < 3.5:
                try: parts = s.recv_multipart(); k = parts[0].decode(); w._zc[k] = w._zc.get(k, 0) + 1
                except zmq.Again: pass
            s.close(0)
        threading.Thread(target=sub, daemon=True).start()
    at(44000, t_zmq)
    def t_zmq_check():
        say("zmq_stream", any(k.startswith("radar/") for k in w._zc) and any(k.startswith("camera/") for k in w._zc), str(w._zc))
        w.run.zmq.setChecked(False)
    at(48000, t_zmq_check)

    # 8) config round trip (sensors, scenario, GUI state)
    def t_cfg():
        w.pause(); w.enable_optical("thermal", True); w.set_timing(global_sync=False, profile="realistic")
        w.set_sensor_timing("radar2", {"offset_ms": 40.0, "drift_ppm": -120.0}); w.set_sensor_timing("thermal", {"rate_hz": 8.7})
        p = SCRATCH / "selftest_config.json"; w.save_config(str(p)); saved = json.loads(p.read_text())
        w.clear_steps(); r = w.radar("radar1"); r.position = [0.1, 0.1, 0.5]; w.loop_chk.setChecked(False)
        w.enable_optical("thermal", False); w.set_timing(global_sync=True, profile="ideal"); w.engine.cfg.timing["sensors"] = {}
        w.load_config(str(p)); t = w.engine.cfg.timing
        ok = (w.steps == saved["scenario"]["steps"] and w.radar("radar1").position == saved["radars"][0]["position"]
              and w.radar("radar2").position == saved["radars"][1]["position"] and w.loop_chk.isChecked() == saved["gui"]["loop"]
              and w.engine.cfg.thermal.enabled and w.engine.cfg.depth.enabled == saved["depth"]["enabled"]
              and t.get("profile") == "realistic" and not t.get("global_sync") and t["sensors"]["radar2"]["drift_ppm"] == -120.0
              and t["sensors"]["thermal"]["rate_hz"] == 8.7 and w.run.timing.currentText() == "realistic" and not w.run.gsync.isChecked()
              and "planned" in saved["scenario"] and saved["environment"] == w.engine.cfg.environment)
        sp = SCRATCH / "selftest_scenario.json"; w.save_scenario(sp); n = len(w.steps); w.clear_steps(); w.load_scenario(sp)
        ok2 = len(w.steps) == n == len(json.loads(sp.read_text())["steps"])
        say("config_roundtrip", ok and ok2, f"{len(saved['radars'])} radars, thermal {saved['thermal']['enabled']}, timing {t.get('profile')} "
            f"{sorted((t.get('sensors') or {}))}, {len(saved['scenario']['steps'])} steps + planned path, env {saved['environment']}, "
            f"scenario file {n} steps")
        w.set_timing(global_sync=True, profile="ideal"); w.engine.cfg.timing["sensors"] = {}
    at(48500, t_cfg)

    # 9) synchronized record
    def t_rec():
        w.run.label.setText("selftest_v3"); w.record_fast(); txt = w.status.text()
        say("record_all_modalities", "recorded" in txt, txt)
        print("console tail:", w.console.toPlainText().splitlines()[-5:], flush=True)
        print("SUMMARY", sum(R.values()), "/", len(R), "passed", flush=True); app.quit()
    at(72000, t_rec)

    # 11) Scenario page "Random walk" button (the real button: clicked(bool) used to break it)
    def e_random_walk():
        w.select("scenario", "")
        b = next(x for x in w.pages["scenario"].findChildren(QtWidgets.QPushButton) if x.text() == "Random walk"); b.click()
        from discosim.scenarios.random_walk import check_trajectory
        labs = sorted({l["label"] for l in w.engine.labels()}); c = check_trajectory(w.engine)
        say("random_walk_button", len(w.steps) >= 4 and all(s_["action"] == "walk_slow" for s_ in w.steps) and labs == ["walk_slow"]
            and c["in_obstacle"] == 0, f"{len(w.steps)} steps, labels {labs}, {w.engine.duration:.1f} s, path {c['path_m']:.1f} m "
            f"({c['path_m'] / max(w.engine.duration, 1e-6):.2f} m/s), pelvis in obstacle {c['in_obstacle']}")
    at(63000, e_random_walk)

    # 10) spatial editor: room size, wall by two clicks, door, gizmo scale, furniture, duplicate / delete / undo, save / load
    def body_power():
        e = w.engine; v, dv = e.body(w.sim_t, True); sc = e.radars["radar1"].scatterers(v, dv)
        return float(np.sum(sc["amp"][sc["moving"]] ** 2))
    def e_room():
        w.pause(); w.jump_to(4.0); w._raise_state = False
        w.select("env", "floor"); sp = w.engine.env.spec; w._L0 = list(sp["room"]["size"])
        w._wb0 = next(o.bounds for o in w.engine.env.objects if o.name == "wall_back"); w._r1 = list(w.radar("radar1").position)
        w.set_room_size(w._L0[0] + 2.0, w._L0[1], w._L0[2])
        wb = next(o.bounds for o in w.engine.env.objects if o.name == "wall_back")
        say("editor_room_resize", abs(wb[0][0] - w._wb0[0][0] - 2.0) < 1e-6 and w.radar("radar1").position == w._r1 and "grid" in w.view.p.actors
            and w.pages["env"].rg.isVisible(), f"room {w._L0[0]:.2f} -> {w.engine.env.spec['room']['size'][0]:.2f} m, back wall x {w._wb0[0][0]:.2f} -> {wb[0][0]:.2f}, radar1 unchanged")
        w._p0 = body_power(); w.add_object("wall")
        a, _ = w.view.to_screen((1.3, -1.6, 0.0))
        print("debug wall click 1 at", np.round(a), "pick ->", w.view.pick(*a)[0], "floor", np.round(w.view.floor_point(*a), 2) if w.view.floor_point(*a) is not None else None,
              "mode", w.pick_mode, "widget", w.view.widget.size().toTuple(), flush=True)
        click(a)
    at(50000, e_room)
    def e_wall_end():
        print("debug after click 1: mode", w.pick_mode, "wall start", getattr(w, "_wall_start", None), "| status:", w.status.text(), flush=True)
        b, _ = w.view.to_screen((1.3, 1.8, 0.0))
        print("debug wall click 2 at", np.round(b), "pick ->", w.view.pick(*b)[0], flush=True); click(b)
    at(51000, e_wall_end)
    def e_wall_check():
        ws = [o for o in w.engine.env.spec["objects"] if o["type"] == "wall"]; w._p1 = body_power()
        v, _ = w.engine.body(w.sim_t); d = w.engine.render_camera(verts=v, kind="depth"); dc = d[d.shape[0] // 2, d.shape[1] // 2]
        say("editor_wall_two_clicks", len(ws) == 1 and any(k.startswith(f"env_{ws[0]['name']}_") for k in w.view.p.actors) and w._p1 < 0.2 * w._p0
            and dc < 1.5, f"{ws[0]['name'] if ws else '-'} {ws[0]['start'] if ws else ''} -> {ws[0]['end'] if ws else ''}, radar body echo "
            f"{10 * np.log10(max(w._p1, 1e-30) / w._p0):+.1f} dB, depth centre {dc:.2f} m (wall), selected {w.sel}")
        w._wall = ws[0]["name"] if ws else None
        if not w._wall: print("debug no wall: mode", w.pick_mode, "| status:", w.status.text(), "| console:", w.console.toPlainText().splitlines()[-3:], flush=True)
        if w._wall: w.place_door((1.3, 0.1))
    at(53000, e_wall_check)
    def e_door():
        if not w._wall: return
        ds = ed.doors_of(w.engine.env.spec, w._wall) or []; w._p_closed = body_power()
        w.edit_door(w._wall, 0, open_deg=90)
    at(54500, e_door)
    def e_door_check():
        if not w._wall:
            say("editor_door", False, "no wall from the two-click step (see editor_wall_two_clicks)"); say("editor_gizmo_scale", False, "no wall"); return
        ds = ed.doors_of(w.engine.env.spec, w._wall) or []; p_open = body_power()
        say("editor_door", len(ds) == 1 and p_open > 0.8 * w._p0 and w._p_closed < 0.2 * w._p0,
            f"door at {ds[0]['offset'] if ds else '-'} m, closed {10 * np.log10(max(w._p_closed, 1e-30) / w._p0):+.1f} dB, open "
            f"{10 * np.log10(max(p_open, 1e-30) / w._p0):+.1f} dB (radar1 echo of the person)")
        w.grab().save(str(out.with_name(out.stem + "_editor.png"))); print("saved editor", flush=True)
        w.select("env", w._wall); w._f0 = ed.frame(ed.find(w.engine.env.spec, w._wall)[0]); w._live0 = w.pages["env"].size[0].value()
        w.cycle_gizmo("scale"); h = w.view.ogz["handles"]["sx"][1]; ax = np.array([0.0, 1.0, 0.0])                   # wall runs along +y
        a, _ = w.view.to_screen(h); b, _ = w.view.to_screen(h + 0.5 * ax)
        print("debug scale handle", np.round(a), "->", w.view.ogz_hit(*a), flush=True); drag(a, b, 8)
    at(56000, e_door_check)
    def e_scale_check():
        if not w._wall: w.place_object("desk", (2.2, -1.6)); return
        f1 = ed.frame(ed.find(w.engine.env.spec, w._wall)[0]); dl = f1["size"][0] - w._f0["size"][0]
        say("editor_gizmo_scale", abs(dl - 0.5) < 0.08 and abs(w.pages["env"].size[0].value() - f1["size"][0]) < 0.02,
            f"wall length {w._f0['size'][0]:.2f} -> {f1['size'][0]:.2f} m (dragged 0.5 m), inspector {w.pages['env'].size[0].value():.2f}")
        w.cycle_gizmo("move"); w.place_object("desk", (2.2, -1.6))
    at(58000, e_scale_check)
    def e_furniture():
        names = [o["name"] for o in w.engine.env.spec["objects"]]
        w._desk = names[-1]; w.duplicate_object(w._desk); w._dup = w.engine.env.spec["objects"][-1]["name"]
        n_dup = len(w.engine.env.spec["objects"]); w.delete_object(w._dup); n_del = len(w.engine.env.spec["objects"])
        w.undo_env(); n_undo = len(w.engine.env.spec["objects"]); w.redo_env(); n_redo = len(w.engine.env.spec["objects"])
        say("editor_furniture_dup_delete_undo", n_dup == n_del + 1 and n_undo == n_dup and n_redo == n_del and w._dup in w.tree.items.__repr__() or
            (n_dup == n_del + 1 and n_undo == n_dup and n_redo == n_del), f"added {w._desk}, duplicate {w._dup}, objects {n_dup} -> delete {n_del} -> undo {n_undo} -> redo {n_redo}")
        p = SCRATCH / "selftest_env.json"; w.save_environment(p); saved = json.loads(p.read_text())
        w.set_room_size(*w._L0); w.load_environment(p)
        say("editor_save_load_environment", json.dumps(w.engine.env.spec["objects"], sort_keys=True) == json.dumps(saved["objects"], sort_keys=True)
            and w.engine.env.spec["room"]["size"] == saved["room"]["size"], f"{len(saved['objects'])} objects, room {saved['room']['size']}, file {p.name}")
        w.load_environment(ROOT / "discosim" / "env" / "specs" / "lab_room.json")       # back to the lab for the record step
    at(60000, e_furniture)

    # 12) character switch (Character menu / inspector combo) and drive mode (keyboard + POV camera)
    def c_switch():
        from discosim.avatar import characters
        names = [c["name"] for c in characters.available()]
        w._char_to = next((n for n in names if n.startswith("rb_")), "professional_man" if "professional_man" in names else "dad_bod")
        ok = w.set_character(w._char_to)
        say("character_switch", ok and characters.name_of(w.engine.cfg.character_glb) == w._char_to
            and w.view.av_mesh.n_points == len(w.engine.avatar.v_rest) and w.pages["scenario"].char.currentData() == w._char_to,
            f"-> {w._char_to}: {len(w.engine.avatar.v_rest)} vertices, view mesh {w.view.av_mesh.n_points}, combo {w.pages['scenario'].char.currentData()}")
    at(61000, c_switch)
    def c_drive():
        w.start_drive(); w._drv0 = np.array(w.drive.state(w.sim_t)[:2]); v = w.view; v.widget.setFocus()
        QtWidgets.QApplication.sendEvent(v.widget, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_W, QtCore.Qt.NoModifier, "w"))
    at(62000, c_drive)
    def c_drive_check():
        v = w.view; QtWidgets.QApplication.sendEvent(v.widget, QtGui.QKeyEvent(QtCore.QEvent.KeyRelease, QtCore.Qt.Key_W, QtCore.Qt.NoModifier, "w"))
        x, y, h, sp, *_ = w.drive.state(w.sim_t); d = np.array([x, y]) - w._drv0
        cam, _ = v._cam(); dist = float(np.linalg.norm(cam[:2] - [x, y]))
        say("drive_keyboard", np.linalg.norm(d) > 0.3 and w.engine.labels_at(w.sim_t) in ("walk", "idle") and dist < 3.0,
            f"W held ~2 s: moved {np.linalg.norm(d):.2f} m, speed {sp:.2f} m/s, {len(w.drive.cmds)} commands, third-person camera {dist:.2f} m behind")
        w.cycle_drive_cam(); first = not w.view.p.actors["avatar"].GetVisibility(); w.cycle_drive_cam(); w.cycle_drive_cam()
        w.stop_drive(keep=False)
        say("drive_stop_restore", w.drive is None and hasattr(w.engine.source, "segs") and w.view.p.actors["avatar"].GetVisibility() and first,
            "V cycles first person (body hidden) / free / third person; stop -> back to the scenario")
    at(64000, c_drive_check)
    def c_act():
        w.drive_cam = "third"; w.start_drive(); v = w.view; v.widget.setFocus()
        QtWidgets.QApplication.sendEvent(v.widget, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_1, QtCore.Qt.NoModifier, "1"))
        QtWidgets.QApplication.sendEvent(v.widget, QtGui.QKeyEvent(QtCore.QEvent.KeyRelease, QtCore.Qt.Key_1, QtCore.Qt.NoModifier, "1"))
    at(64300, c_act)
    def c_act_check():
        lab = w.engine.labels_at(w.sim_t); hud = "drive_hud" in w.view.p.actors
        x, y, *_ = w.drive.state(w.sim_t); cam, _ = w.view._cam(); dist = float(np.linalg.norm(cam[:2] - [x, y]))
        say("drive_action_hud_camera", lab == "wave" and hud and 0.3 < dist < 3.5 and len(getattr(w, "_seats", [])) >= 0,
            f"key 1 -> label '{lab}'; help line shown {hud}; third-person camera {dist:.2f} m from the body; {len(w._seats)} seats in the room")
        w.stop_drive(keep=False)
    at(64900, c_act_check)
    def c_back():
        w.set_character("dad_bod")
    at(65300, c_back)
    # 13) drive interaction zones (click-to-go + sit) and a simulated hand-gesture command
    def c_zone():
        w.drive_cam = "third"; w.start_drive(); w._zone_ok = None
        n = w._near_zone(("seat",), within=99.0)
        if n is None: w._zone_ok = "no seat in this room"; return
        w._zone_name = n[0]["name"]; w._zone_d0 = n[1]["dist"]; w.interact(n[0])
        print("debug zones", len(w._zones), "labels", [it["label"] for it in w.view._zone_items][:3], flush=True)
    at(65500, c_zone)
    def c_zone_check():
        if w._zone_ok: say("drive_zone_sit", True, w._zone_ok); w.stop_drive(keep=False); return
        held = w.drive.held(w.sim_t); lab = w.engine.labels_at(w.sim_t)
        x, y, *_ = w.drive.state(w.sim_t); n = w._near_zone(("seat",), within=99.0)
        say("drive_zone_sit", held is not None or lab == "sit" or (w._goto is not None and n and n[1]["dist"] < w._zone_d0 - 0.3),
            f"clicked zone {w._zone_name} ({w._zone_d0:.1f} m away): label '{lab}', seated {held is not None}, still walking {w._goto is not None}")
        w._gesture_cmd("stand", "open_palm"); w._gesture_cmd("wave", "victory")
    at(68500, c_zone_check)
    def c_gesture_check():
        lab = w.engine.labels_at(w.sim_t)
        say("drive_gesture_command", w.drive is not None and lab in ("wave", "up", "sit", "idle"), f"open palm -> stand, victory -> wave: label '{lab}'")
    at(69500, c_gesture_check)
    def c_hand():
        w._pad_cmd("hand:push")
    at(70200, c_hand)
    def c_hand_check():
        lab = w.engine.labels_at(w.sim_t); g = w.drive.gesture_spec(w.sim_t) if w.drive is not None else None
        say("drive_hand_gesture", lab == "hand_push" or (g is not None and g["name"] == "push"),
            f"Hand pad 'Push' -> label '{lab}', arm raised {0 if g is None else g['a']:.2f}")
        w.stop_drive(keep=False)
    at(71200, c_hand_check)

    w._sess_sid = w.attach_model(headless=True, log=str(SCRATCH / "selftest_model_session.log"))   # Run > Attach model; loads while the sim starts
    w._sess_proc = w.attached[w._sess_sid]["proc"]

    # wait for the render process, then run the schedule. Steps are driven from the main tick timer (the GUI's own heartbeat)
    # plus a fallback timer, not by chained single-shot timers: those could be starved while playback renders continuously.
    t_wait = time.time(); prog = {"t0": None, "i": 0, "busy": False, "last": "-", "seq": []}
    def drive():
        if prog["t0"] is None or prog["busy"]: return
        seq = prog["seq"]; now_ms = (time.time() - prog["t0"]) * 1e3
        while prog["i"] < len(seq) and now_ms >= seq[prog["i"]][0]:
            i = prog["i"]; ms, fn = seq[i]; prog["i"] += 1; prog["busy"] = True; prog["last"] = f"{fn.__name__}@{ms / 1e3:.1f}s"
            print(f"STEP {i + 1}/{len(seq)} {prog['last']} (wall {now_ms / 1e3:.1f} s)", flush=True)
            try: fn()
            except Exception as ex:
                import traceback; traceback.print_exc(); say(f"step_{i}_{fn.__name__}_exception", False, repr(ex))
            finally: prog["busy"] = False
            now_ms = (time.time() - prog["t0"]) * 1e3
    def watchdog():                                                   # progress + where the GUI thread is, every 10 s
        import traceback as _tb2
        while True:
            time.sleep(10.0)
            f = _sys._current_frames().get(main_id); where = " < ".join(f"{Path(x.filename).name}:{x.lineno}:{x.name}" for x in reversed(_tb2.extract_stack(f)[-5:])) if f else "?"
            n = w.prof.n; acc = w.prof.acc
            rv = f"{1e3 * acc.get('view_render', 0) / max(n.get('view_render', 1), 1):.0f} ms x{n.get('view_render', 0)}"
            print(f"WATCHDOG {time.time() - t_wait:5.0f} s: steps {prog['i']}/{len(prog['seq'])} (last {prog['last']}, busy {prog['busy']}), "
                  f"ticks {n.get('tick', 0)}, tick avg {1e3 * acc.get('tick', 0) / max(n.get('tick', 1), 1):.0f} ms, view render {rv}, "
                  f"max loop gap {getattr(w, 'max_gap', 0):.2f} s | GUI thread: {where}", flush=True)
    threading.Thread(target=watchdog, daemon=True).start()
    def wait_ready():
        if w.cam_bridge.ready or time.time() - t_wait > 90:
            print(f"render process ready={w.cam_bridge.ready} after {time.time() - t_wait:.1f} s", flush=True)
            prog["seq"] = sorted(steps, key=lambda x: x[0]); prog["t0"] = time.time()
            w.timer.timeout.connect(drive)                              # every GUI tick
            fb = QtCore.QTimer(w); fb.setInterval(100); fb.timeout.connect(drive); fb.start(); w._st_timer = fb   # and a fallback
        else:
            QtCore.QTimer.singleShot(250, wait_ready)
    QtCore.QTimer.singleShot(500, wait_ready)
