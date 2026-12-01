"""3D viewport: environment, avatar, props, sensors (scaled frusta), selection highlight, transform gizmo,
step markers / path, radar point clouds and the scatterer / ray debug overlay."""
from __future__ import annotations
import math
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6 import QtCore
from vtkmodules.vtkRenderingCore import vtkCellPicker
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser

from discosim import SCRATCH
from discosim.env import geometry as geo
from discosim.sensors.render import add_environment, add_avatar, add_props
from discosim.gui import gizmo_geom as GG

COL = {"radar1": "#e8443a", "radar2": "#2f7fd8", "radar3": "#2ca02c", "radar4": "#9467bd", "camera_rgb": "#333333",
       "depth": "#00a0a0", "thermal": "#d07000"}


def _nopick(actor):
    try: actor.SetPickable(False)
    except Exception: pass


def sensor_frame(pos, look_at):
    pos = np.asarray(pos, float); f = np.asarray(look_at, float) - pos; f /= np.linalg.norm(f)
    l = np.cross([0, 0, 1.0], f); l = l / np.linalg.norm(l) if np.linalg.norm(l) > 1e-6 else np.array([0, 1.0, 0])
    u = np.cross(f, l); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = f, l, u, pos
    return M


def frustum_lines(M, hfov, vfov, length):
    th, tv = math.tan(math.radians(hfov) / 2), math.tan(math.radians(vfov) / 2)
    c = [np.array([1, sy * th, sz * tv]) * length for sy, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    P = [np.zeros(3)] + c
    P = [(M @ np.r_[p, 1])[:3] for p in P]
    lines = [[2, 0, i] for i in range(1, 5)] + [[2, 1, 2], [2, 2, 3], [2, 3, 4], [2, 4, 1]]
    return pv.PolyData(np.array(P), lines=np.hstack(lines))


class Viewport:
    def __init__(self, parent, engine):
        self.e = engine
        self.p = QtInteractor(parent); self.widget = self.p.interactor
        self.p.set_background("#e9edf1", top="#ffffff"); self.p.enable_anti_aliasing("fxaa")   # SSAA re-renders 4x per frame
        add_environment(self.p, engine.env, for_3d_view=True, cache_dir=SCRATCH)
        self.av_mesh = add_avatar(self.p, engine.avatar, SCRATCH)
        self.selected = None; self.gz = None; self.on_move = self.on_live = None; self._prop_actors = []; self.debug = False
        self.ogz = None; self.grid_on = True; self.gz_mode = "all"; self.gz_local = False; self.on_status = None; self.on_mode = None;
        self.snap = {"move": [False, 0.1], "rot": [False, 15.0], "scale": [False, 0.05]}; self._ov = None; self._ov_actors = []
        self._zone_sig = None; self._zone_text = []; self._zone_items = []
        self.markers = []; self.handlers = None; self._picker = vtkCellPicker(); self._picker.SetTolerance(0.002)
        # navigation is ours (ViewEvents -> orbit / pan / zoom): VTK's trackball rolls the camera off the vertical axis
        self.p.iren.interactor.SetInteractorStyle(vtkInteractorStyleUser())
        self.view_preset("home", render=False)
        self.draw_sensors()
        for o in engine.env.objects:
            if o.hide_in_3d and o.kind != "light": self._ghost(o)
        self.draw_grid()
        self.p.suppress_rendering = True

    # ------------------------------------------------------------ sensors
    def sensor_poses(self):
        out = {}
        for r in self.e.cfg.radars:
            out[r.name] = ("radar", r.position, r.look_at, r.fov_deg, r.fov_deg * 0.75, min(r.max_range_m, 8.0))
        c = self.e.cfg.camera; K = c.intrinsics()
        out["camera_rgb"] = ("camera", c.position, c.look_at, c.hfov_deg, K["vfov_deg"], 0.8)
        for k, cfg in (("depth", self.e.cfg.depth), ("thermal", self.e.cfg.thermal)):
            if not cfg.enabled: continue
            pos = cfg.position or c.position; la = cfg.look_at or c.look_at
            vf = math.degrees(2 * math.atan(math.tan(math.radians(cfg.hfov_deg) / 2) * cfg.height / cfg.width))
            out[k] = ("camera", pos, la, cfg.hfov_deg, vf, cfg.max_range_m if k == "depth" else 1.0)
        return out

    def draw_sensors(self):
        p = self.p; poses = self.sensor_poses()
        for key in list(p.actors):                                  # sensors that were removed / disabled
            for pre in ("fov_", "axis_", "body_", "lab_", "pc_"):
                if key.startswith(pre) and key[len(pre):] not in poses:
                    p.remove_actor(key, render=False); self.__dict__.get("_live", {}).pop(key, None)
        for name, (kind, pos, la, hf, vf, L) in poses.items():
            M = sensor_frame(pos, la); sel = self.selected == name; col = COL.get(name, "#777")
            if kind == "radar":
                cone = pv.Cone(center=(0, 0, 0), direction=(-1, 0, 0), height=L, angle=hf / 2, resolution=48)
                cone.translate((L / 2, 0, 0), inplace=True); cone.transform(M, inplace=True)
                p.add_mesh(cone, color=col, opacity=0.16 if sel else 0.05, name=f"fov_{name}", pickable=False, render=False)
                p.add_mesh(pv.Line(M[:3, 3], M[:3, 3] + M[:3, 0] * L), color=col, line_width=3 if sel else 1.5, name=f"axis_{name}",
                           pickable=False, render=False)
                body = pv.Cube(center=(0, 0, 0), x_length=0.06, y_length=0.14, z_length=0.14)
            else:
                p.add_mesh(frustum_lines(M, hf, vf, L), color="#ffcc00" if sel else col, line_width=3 if sel else 1.5, name=f"fov_{name}",
                           pickable=False, render=False)
                body = pv.Cube(center=(0, 0, 0), x_length=0.09, y_length=0.12, z_length=0.08) if name == "camera_rgb" else pv.Sphere(radius=0.045)
            a = p.add_mesh(body, color="#ffcc00" if sel else col, name=f"body_{name}", render=False)
            a.user_matrix = M
            lab = p.add_point_labels([M[:3, 3] + [0, 0, 0.13]], [name], name=f"lab_{name}", font_size=11, text_color=col,
                                     shape_opacity=0.0, show_points=False, always_visible=True, render=False)
            _nopick(lab)

    # ------------------------------------------------------------ transform gizmo (Unreal-style, discosim.gui.gizmo_geom)
    # Constant size on screen, drawn in an overlay renderer (layer 1) so walls never hide it. Modes: all (default: move + rotate +
    # scale at once), move (axis arrows, XY plane square, centre = free move on the horizontal plane), rotate (yaw ring, + pitch
    # ring for sensors), scale (local axes + uniform centre cube, objects only). Space cycles the mode; snapping per kind from
    # the viewport toolbar (self.snap) or Ctrl held; world / local axes for the arrows (self.gz_local).
    GZ_COL = GG.COL

    def _overlay(self):
        if self._ov is None:
            from vtkmodules.vtkRenderingCore import vtkRenderer
            ov = vtkRenderer(); ov.SetLayer(1); ov.InteractiveOff(); ov.AutomaticLightCreationOff()
            rw = getattr(self.p, "render_window", None) or self.p.ren_win; rw.SetNumberOfLayers(max(2, rw.GetNumberOfLayers())); rw.AddRenderer(ov)
            self._ov = ov
        self._ov.SetActiveCamera(self.p.renderer.GetActiveCamera())
        return self._ov

    def _ov_clear(self):
        if self._ov is not None:
            for a in self._ov_actors: self._ov.RemoveActor(a)
        self._ov_actors = []

    def _ov_add(self, mesh, color, opacity=1.0):
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor
        m = vtkPolyDataMapper(); m.SetInputData(mesh); m.ScalarVisibilityOff()
        a = vtkActor(); a.SetMapper(m); a.PickableOff(); pr = a.GetProperty()
        h = color.lstrip("#"); pr.SetColor(*(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))); pr.SetOpacity(opacity); pr.LightingOff()
        self._overlay().AddActor(a); self._ov_actors.append(a)

    def _gz_L(self, pivot):
        c = self.p.camera
        if c.GetParallelProjection():
            return GG.PX * 2.0 * c.GetParallelScale() / max(self.widget.height(), 1)
        return GG.screen_scale(c.position, c.focal_point, c.view_angle, self.widget.height(), pivot)

    def _cam_sig(self):
        c = self.p.camera
        return tuple(np.round(np.r_[c.position, c.focal_point, c.view_angle, self.widget.height()], 4))

    def _ov_draw(self, H, hot, L, pivot=None):
        """Draw handle dict H (gizmo_geom format) into the overlay, hot handle highlighted."""
        self._ov_clear()
        col = lambda k: GG.HOT if k == hot else GG.COL.get(k, "#ffffff")
        for k, h in H.items():
            kind = h[0]
            if kind == "seg":                                              # arrow
                a, b = np.asarray(h[1], float), np.asarray(h[2], float); d = b - a
                self._ov_add(pv.Arrow(start=a, direction=d, scale=float(np.linalg.norm(d)), tip_length=0.24, tip_radius=0.07,
                                      shaft_radius=0.022), col(k))
            elif kind == "quad":
                P = np.asarray(h[1], float); sq = pv.PolyData(P, faces=np.array([4, 0, 1, 2, 3]))
                self._ov_add(sq, col(k), 0.55 if k != hot else 0.8)
                self._ov_add(pv.lines_from_points(np.vstack([P, P[:1]])).tube(radius=0.012 * L), col(k))
            elif kind == "ring":
                self._ov_add(pv.lines_from_points(np.asarray(h[1], float), close=True).tube(radius=0.018 * L, n_sides=8), col(k))
            elif k in ("sx", "sy", "sz", "sx-", "sy-", "sz-"):             # scale handle: stem + cube
                p_ = np.asarray(h[1], float)
                c0 = np.asarray(H["s"][1] if "s" in H else H["c"][1] if "c" in H else (pivot if pivot is not None else p_), float)
                self._ov_add(pv.Line(c0, p_).tube(radius=0.016 * L), col(k))
                e = 0.13 * L; self._ov_add(pv.Cube(center=p_, x_length=e, y_length=e, z_length=e), col(k))
            elif k == "s":
                e = 0.15 * L; self._ov_add(pv.Cube(center=np.asarray(h[1], float), x_length=e, y_length=e, z_length=e), col(k))
            else:                                                          # centre of the move gizmo
                self._ov_add(pv.Sphere(radius=0.075 * L, center=np.asarray(h[1], float), theta_resolution=16, phi_resolution=12), col(k))

    def _gizmo_modes(self):
        if self.gz: return ("all", "move", "rotate")
        if self.ogz:
            fr = self.ogz["fr"]; av = tuple(m for m, k in (("move", "can_move"), ("rotate", "can_yaw"), ("scale", "can_scale")) if fr.get(k))
            return (("all",) + av) if len(av) > 1 else av
        return ()

    def _eff_mode(self):
        av = self._gizmo_modes(); return self.gz_mode if self.gz_mode in av else (av[0] if av else None)

    def set_gizmo_mode(self, mode=None):
        """mode 'move' | 'rotate' | 'scale', None cycles (Space). Returns the mode now shown, or None (nothing selected / n.a.)."""
        av = self._gizmo_modes()
        if not av:
            if mode in GG.MODES: self.gz_mode = mode
            if self.on_mode: self.on_mode(self.gz_mode)
            return None
        if mode is None:
            cur = self._eff_mode(); mode = av[(av.index(cur) + 1) % len(av)]
        elif mode not in av: return None
        self.gz_mode = mode
        self._gizmo_rebuild(); self.render()
        if self.on_mode: self.on_mode(mode)
        return mode

    def set_gizmo_local(self, on):
        """Move arrows along the object's / sensor's own axes (local) or the world axes."""
        self.gz_local = bool(on); self._gizmo_rebuild(); self.render()

    def _gizmo_rebuild(self):
        if self.gz: self._gz_build()
        if self.ogz: self._ogz_draw(*self.ogz.get("cur", (None, None, None)))

    def gizmo_hover(self, qx, qy):
        """Highlight the handle under the mouse (no button pressed). Returns its name or None."""
        g = self.gz or self.ogz
        if not g or g.get("handle"): return None
        h = GG.hit(g["handles"], lambda p: self.to_screen(p)[0], (qx, qy))
        if h != g.get("hot"):
            g["hot"] = h; self._ov_draw(g["handles"], h, g["L"], g.get("pivot")); self.render()
        return h

    def _gizmo_refresh(self):
        """Keep the gizmo at constant screen size when the camera moved (called from render)."""
        if (self.gz or self.ogz) and self._cam_sig() != (self.gz or self.ogz).get("sig"):
            self._gizmo_rebuild()

    def _snap(self, kind):
        """Snap step for 'move' | 'rot' | 'scale': toolbar toggle on, or Ctrl held (uses the toolbar step). 0 = off."""
        from PySide6 import QtGui
        on, step = self.snap[kind]
        return step if (on or QtGui.QGuiApplication.keyboardModifiers() & QtCore.Qt.ControlModifier) else 0.0

    def _say(self, txt):
        if self.on_status:
            try: self.on_status(txt)
            except Exception: pass

    def _plane_point(self, qx, qy, z0):
        p = self.floor_point(qx, qy, z0)
        return None if p is None else np.asarray(p, float)

    # ---- sensors
    def select(self, name, on_move=None, on_live=None):
        self.selected = name; self.on_move, self.on_live = on_move, on_live; self.ogz = None
        for k in [k for k in self.p.actors if k.startswith("ogz_") or k == "sel_box"]: self.p.remove_actor(k, render=False)
        self.draw_sensors(); self._gizmo_draw(name if on_move is not None else None)
        self.render()

    def _ring(self, o, a, b, r, n=64):
        th = np.linspace(0, 2 * np.pi, n); return o + r * (np.outer(np.cos(th), a) + np.outer(np.sin(th), b))

    def _gizmo_draw(self, name, pos=None, look_at=None):
        self.gz = None
        poses = self.sensor_poses()
        if name not in poses: self._ov_clear(); return
        _, p0, la0, *_ = poses[name]
        pos = np.array(pos if pos is not None else p0, float); la = np.array(look_at if look_at is not None else la0, float)
        self.gz = {"name": name, "pos": pos, "la": la, "dist": float(np.linalg.norm(la - pos)), "hot": None, "handle": None}
        self._gz_build()

    def _gz_build(self):
        g = self.gz; pos, la = g["pos"], g["la"]; L = self._gz_L(pos); mode = self._eff_mode()
        M = sensor_frame(pos, la); fz = M[:3, 0]
        R = GG.yaw_axes(math.degrees(math.atan2(fz[1], fz[0]))) if self.gz_local else None
        if mode == "rotate": H = GG.rotate_handles(pos, L, pitch_frame=(M[:3, 0], M[:3, 2]))
        elif mode == "all": H = GG.all_handles(pos, L, None, ("move", "rotate"), pitch_frame=(M[:3, 0], M[:3, 2]), R=R)
        else: H = GG.move_handles(pos, L, R=R)
        g.update(L=L, handles=H, rings={k: h[1] for k, h in H.items() if h[0] == "ring"}, mode=mode, sig=self._cam_sig())
        self._ov_draw(H, g.get("handle") or g.get("hot"), L)

    def gizmo_hit(self, qx, qy, tol=10):
        """Screen-space hit test -> 'x' | 'y' | 'z' | 'xy' | 'c' | 'yaw' | 'pitch' | None."""
        if not self.gz: return None
        return GG.hit(self.gz["handles"], lambda p: self.to_screen(p)[0], (qx, qy), tol)

    def gizmo_begin(self, handle, qx, qy):
        g = self.gz; g["handle"] = handle; g["q0"] = np.array([qx, qy]); g["p0"] = g["pos"].copy(); g["la0"] = g["la"].copy()
        g["M0"] = sensor_frame(g["p0"], g["la0"]); g["c0"], _ = self.to_screen(g["p0"])
        g["w0"] = self._plane_point(qx, qy, g["p0"][2]) if handle in ("xy", "c") else None
        if handle in ("x", "y", "z"): a, b = g["handles"][handle][1:3]; g["d"] = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        self._ov_draw(g["handles"], handle, g["L"]); self.render()

    def gizmo_update(self, qx, qy, final=False):
        g = self.gz
        if not g or not g.get("handle"): return
        h = g["handle"]; q = np.array([qx, qy]); p0, la0 = g["p0"], g["la0"]; f0 = (la0 - p0) / g["dist"]
        snap = self._snap("rot" if h in ("yaw", "pitch") else "move")
        pos, f = p0.copy(), f0
        if h in ("x", "y", "z"):
            i = "xyz".index(h); d = g["d"]
            sv = self.to_screen(p0 + d)[0] - g["c0"]                      # screen motion of 1 m along the axis
            s = float((q - g["q0"]) @ sv / max(sv @ sv, 1e-9)); pos = p0 + s * d
            if snap and abs(d[i]) > 0.999: pos[i] = GG.snap(pos[i], snap)  # world axis: snap the coordinate
            elif snap: pos = p0 + GG.snap(s, snap) * d                     # local axis: snap the distance
            txt = f"move {h}: {pos[i]:.2f} m" if abs(d[i]) > 0.999 else f"move local {h}: {float((pos - p0) @ d):+.2f} m"
        elif h in ("xy", "c"):
            w = self._plane_point(qx, qy, p0[2])
            if w is not None and g["w0"] is not None:
                pos = p0 + np.r_[(w - g["w0"])[:2], 0.0]
                if snap: pos[:2] = [GG.snap(v, snap) for v in pos[:2]]
            txt = f"move xy: ({pos[0]:.2f}, {pos[1]:.2f}) m"
        elif h == "yaw":
            a0 = np.arctan2(*(g["q0"] - g["c0"])[::-1]); a1 = np.arctan2(*(q - g["c0"])[::-1])
            th = -(a1 - a0); th = (th + np.pi) % (2 * np.pi) - np.pi
            if snap: th = math.radians(GG.snap(math.degrees(th), snap))
            c, s_ = np.cos(th), np.sin(th)
            f = np.array([c * f0[0] - s_ * f0[1], s_ * f0[0] + c * f0[1], f0[2]])
            txt = f"yaw {math.degrees(math.atan2(f[1], f[0])):.1f} deg ({math.degrees(th):+.1f})"
        else:                                                              # pitch: vertical mouse motion, 0.4 deg / px
            el = np.arcsin(np.clip(f0[2], -1, 1)) + np.radians(-0.4 * (q - g["q0"])[1])
            if snap: el = math.radians(GG.snap(math.degrees(el), max(snap / 3.0, 1.0)))
            el = np.clip(el, np.radians(-80), np.radians(80)); hz = f0[:2] / max(np.linalg.norm(f0[:2]), 1e-9)
            f = np.array([hz[0] * np.cos(el), hz[1] * np.cos(el), np.sin(el)])
            txt = f"pitch {math.degrees(el):.1f} deg"
        la = pos + f * g["dist"]; name = g["name"]
        M = sensor_frame(pos, la); D = M @ np.linalg.inv(g["M0"])
        a = self.p.actors.get(f"body_{name}")
        if a is not None: a.user_matrix = M
        for k in (f"fov_{name}", f"axis_{name}"):
            a = self.p.actors.get(k)
            if a is not None: a.user_matrix = D
        g["pos"], g["la"] = pos, la
        if final: g["handle"] = None
        self._gz_build(); self.render()
        self._say(f"{name}: {txt}" + ("  [snap]" if snap else "   (Ctrl: snap)"))
        if final:
            if self.on_move: self.on_move(name, pos.tolist(), la.tolist())
        elif self.on_live: self.on_live(name, pos.tolist(), la.tolist())

    # ------------------------------------------------------------ scene editing: per-object actors, ghosts, grid, object gizmo
    OGZ_COL = GG.COL

    def env_actor_keys(self, name):
        return [k for k in self.p.actors if (k.startswith("env_") and k[4:].rsplit("_", 1)[0] == name) or k == f"ghost_{name}"]

    def _ghost(self, o):
        """Objects hidden in the 3D view (room walls facing the camera, ceiling) are drawn as outlines so the room size and
        door gaps stay visible."""
        if o.radio_V is None: return
        m = pv.PolyData(o.radio_V, np.c_[np.full(len(o.radio_F), 3), o.radio_F].ravel()).extract_feature_edges(
            boundary_edges=True, feature_edges=True, manifold_edges=False, non_manifold_edges=False, feature_angle=30)
        _nopick(self.p.add_mesh(m, color="#7a8794", opacity=0.55, line_width=1, name=f"ghost_{o.name}", render=False, pickable=False))

    def update_env(self, changed, removed):
        """Re-draw only the environment objects that changed (scene editor)."""
        from discosim.sensors.render import add_part
        for n in list(changed) + list(removed):
            for k in self.env_actor_keys(n): self.p.remove_actor(k, render=False)
        objs = {o.name: o for o in self.e.env.objects}
        for n in changed:
            o = objs.get(n)
            if o is None or o.kind == "light": continue
            if o.hide_in_3d: self._ghost(o)
            else:
                for j, part in enumerate(o.visual): add_part(self.p, part, name=f"env_{n}_{j}")
        self.draw_grid()

    def draw_grid(self, step=1.0):
        from discosim.env.geometry import room_inner
        self.p.remove_actor("grid", render=False)
        if not self.grid_on: return
        sp = self.e.env.spec
        if sp.get("room"): lo, hi = room_inner(sp["room"])
        else:
            fl = next((o for o in self.e.env.objects if o.name == "floor"), None)
            if fl is None: return
            lo, hi = np.array(fl.bounds[0]), np.array(fl.bounds[1])
        xs = np.arange(np.ceil(lo[0] / step) * step, hi[0] + 1e-6, step); ys = np.arange(np.ceil(lo[1] / step) * step, hi[1] + 1e-6, step)
        P, L = [], []
        for x in xs: P += [[x, lo[1], 0.004], [x, hi[1], 0.004]]
        for y in ys: P += [[lo[0], y, 0.004], [hi[0], y, 0.004]]
        P += [[lo[0], lo[1], 0.005], [hi[0], lo[1], 0.005], [hi[0], hi[1], 0.005], [lo[0], hi[1], 0.005]]
        n = len(P) - 4; L = [[2, i, i + 1] for i in range(0, n, 2)] + [[2, n, n + 1], [2, n + 1, n + 2], [2, n + 2, n + 3], [2, n + 3, n]]
        _nopick(self.p.add_mesh(pv.PolyData(np.array(P, float), lines=np.hstack(L)), color="#5b6670", opacity=0.45, line_width=1,
                                name="grid", render=False, pickable=False))

    @staticmethod
    def obj_matrix(c, yaw, size):
        a = math.radians(yaw); M = np.eye(4)
        M[:3, :3] = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]) @ np.diag(size)
        M[:3, 3] = c; return M

    def select_object(self, name, fr=None, on_move=None, on_live=None):
        """Selection box + gizmo on an environment object (mode: move / rotate / scale). fr = editing.frame()."""
        self.selected = None; self.gz = None
        for k in [k for k in self.p.actors if k.startswith("gz_") or k.startswith("ogz_") or k == "sel_box"]: self.p.remove_actor(k, render=False)
        self.draw_sensors(); self.ogz = None; self._ov_clear()
        if fr is None: self.render(); return
        self.ogz = {"name": name, "fr": {k: (np.array(v, float) if k in ("center", "size") else v) for k, v in fr.items()},
                    "on_move": on_move, "on_live": on_live, "hot": None, "handle": None}
        self._ogz_draw(); self.render()

    def _ogz_draw(self, c=None, yaw=None, size=None):
        g = self.ogz; fr = g["fr"]
        c = fr["center"] if c is None else np.asarray(c, float); yaw = fr["yaw"] if yaw is None else yaw
        size = fr["size"] if size is None else np.asarray(size, float)
        g["cur"] = (c, yaw, size)
        self.p.remove_actor("sel_box", render=False)
        box = pv.Box(bounds=(-0.5, 0.5, -0.5, 0.5, -0.5, 0.5)).extract_all_edges(); box.transform(self.obj_matrix(c, yaw, size), inplace=True)
        _nopick(self.p.add_mesh(box, color="#ffcc00", line_width=2, name="sel_box", render=False, pickable=False))
        L = self._gz_L(c); mode = self._eff_mode(); R = GG.yaw_axes(yaw) if self.gz_local else None
        if mode == "move": H = GG.move_handles(c, L, R=R)
        elif mode == "all":
            can = tuple(m for m, k in (("move", "can_move"), ("rotate", "can_yaw"), ("scale", "can_scale")) if fr.get(k))
            H = GG.all_handles(c, L, yaw, can, R=R)
        elif mode == "rotate": H = GG.rotate_handles(c, L)
        elif mode == "scale": H = GG.scale_handles(c, yaw, L)
        else: H = {}
        g.update(L=L, handles=H, mode=mode, sig=self._cam_sig(), pivot=c)
        self._ov_draw(H, g.get("handle") or g.get("hot"), L, c)

    def ogz_hit(self, qx, qy, tol=10):
        if not self.ogz: return None
        return GG.hit(self.ogz["handles"], lambda p: self.to_screen(p)[0], (qx, qy), tol)

    def ogz_begin(self, handle, qx, qy):
        g = self.ogz; fr = g["fr"]; g["handle"] = handle; g["q0"] = np.array([qx, qy]); g["c0s"], _ = self.to_screen(fr["center"])
        g["hp"] = np.asarray(g["handles"][handle][1], float) if g["handles"][handle][0] == "pt" else None
        g["w0"] = self._plane_point(qx, qy, fr["center"][2]) if handle in ("xy", "c") else None
        if handle in ("x", "y", "z"): a, b = g["handles"][handle][1:3]; g["d"] = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        g["M0"] = self.obj_matrix(fr["center"], fr["yaw"], fr["size"])
        self._ov_draw(g["handles"], handle, g["L"], g.get("pivot")); self.render()

    def ogz_update(self, qx, qy, final=False):
        g = self.ogz
        if not g or not g.get("handle"): return
        fr = g["fr"]; h = g["handle"]; q = np.array([qx, qy])
        snap = self._snap("rot" if h == "yaw" else "scale" if h.startswith("s") else "move")
        c, yaw, size = fr["center"].copy(), float(fr["yaw"]), fr["size"].copy()
        if h in ("x", "y", "z"):
            i = "xyz".index(h); d = g["d"]; sv = self.to_screen(fr["center"] + d)[0] - g["c0s"]
            s = float((q - g["q0"]) @ sv / max(sv @ sv, 1e-9)); c = c + d * s
            if snap and abs(d[i]) > 0.999: c[i] = GG.snap(c[i], snap)
            elif snap: c = fr["center"] + d * GG.snap(s, snap)
            txt = f"move {h}: {c[i]:.2f} m" if abs(d[i]) > 0.999 else f"move local {h}: {float((c - fr['center']) @ d):+.2f} m"
        elif h in ("xy", "c"):
            w = self._plane_point(qx, qy, fr["center"][2])
            if w is not None and g["w0"] is not None:
                c[:2] = fr["center"][:2] + (w - g["w0"])[:2]
                if snap: c[:2] = [GG.snap(v, snap) for v in c[:2]]
            txt = f"move xy: ({c[0]:.2f}, {c[1]:.2f}) m"
        elif h == "yaw":
            a0 = np.arctan2(*(g["q0"] - g["c0s"])[::-1]); a1 = np.arctan2(*(q - g["c0s"])[::-1])
            dy = -math.degrees(a1 - a0); dy = (dy + 180.0) % 360.0 - 180.0
            if snap: dy = GG.snap(dy, snap)
            yaw = yaw + dy; txt = f"yaw {yaw:.1f} deg ({dy:+.1f})"
        elif h == "s":                                           # uniform scale, drag right / up = bigger; the bottom stays put
            dq = q - g["q0"]; k = math.exp((dq[0] - dq[1]) / 200.0)
            size = np.maximum(fr["size"] * k, 0.02)
            if snap: size = np.maximum(np.round(size / snap) * snap, snap)
            c[2] = fr["center"][2] - fr["size"][2] / 2 + size[2] / 2
            txt = f"scale x{float(size[0] / fr['size'][0]):.2f}: {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m"
        else:                                                    # scale along a local axis: the dragged face moves, the other stays
            i = ("sx", "sy", "sz").index(h[:2]); ax = GG.yaw_axes(fr["yaw"])[:, i] * (-1.0 if h.endswith("-") else 1.0); hp = g["hp"]
            sv = self.to_screen(hp + ax)[0] - self.to_screen(hp)[0]; s = float((q - g["q0"]) @ sv / max(sv @ sv, 1e-9))
            if snap: s = GG.snap(size[i] + s, snap) - size[i]
            s = max(s, 0.02 - size[i]); size[i] += s; c = c + ax * s / 2
            txt = f"size {'xyz'[i]}: {size[i]:.2f} m"
        D = self.obj_matrix(c, yaw, size) @ np.linalg.inv(g["M0"])
        for k in self.env_actor_keys(g["name"]):
            a = self.p.actors.get(k)
            if a is not None: a.user_matrix = D
        if final: g["handle"] = None
        self._ogz_draw(c, yaw, size); self.render()
        self._say(f"{g['name']}: {txt}" + ("  [snap]" if snap else "   (Ctrl: snap)"))
        cb = g["on_move"] if final else g["on_live"]
        if cb: cb(g["name"], c, yaw, size, fr)

    # ------------------------------------------------------------ drive-mode interaction zones
    ZONE_COL = {"far": "#8fb8e8", "near": "#4a9eff", "hot": "#ffd34a", "busy": "#ffd34a"}

    def set_zones(self, items):
        """Floor rings (scene, depth-tested) + always-on-top prompt labels (overlay). items: [{key, center xyz | None, r,
        anchor xyz, label, state far | near | hot}]. The labels follow the camera; zone_at() hit-tests them."""
        from vtkmodules.vtkRenderingCore import vtkTextActor
        sig = tuple((it["key"], it["state"], it["label"], None if it.get("center") is None else tuple(np.round(it["center"], 2)))
                    for it in items)
        if sig != self._zone_sig:
            for k in [k for k in self.p.actors if k.startswith("zone_")]: self.p.remove_actor(k, render=False)
            ov = self._overlay()
            for a in self._zone_text: ov.RemoveViewProp(a)
            self._zone_text = []
            for i, it in enumerate(items):
                col = self.ZONE_COL.get(it["state"], "#4a9eff"); rgb = [int(col[j:j + 2], 16) / 255.0 for j in (1, 3, 5)]
                if it.get("center") is not None:
                    r = float(it.get("r", 0.3))
                    disc = pv.Disc(center=tuple(map(float, it["center"])), inner=0.8 * r, outer=r, normal=(0, 0, 1), c_res=48)
                    _nopick(self.p.add_mesh(disc, color=col, opacity=0.9 if it["state"] != "far" else 0.5, lighting=False,
                                            name=f"zone_{i}", render=False, pickable=False))
                    if it["state"] != "far":
                        fill = pv.Disc(center=tuple(map(float, it["center"])), inner=0.0, outer=0.8 * r, normal=(0, 0, 1), c_res=48)
                        _nopick(self.p.add_mesh(fill, color=col, opacity=0.18, lighting=False, name=f"zone_{i}f", render=False, pickable=False))
                ta = vtkTextActor(); ta.SetInput(it["label"]); tp = ta.GetTextProperty()
                big = it["state"] != "far"; tp.SetFontSize(14 if big else 12); tp.SetBold(big)
                tp.SetColor(1.0, 1.0, 1.0) if big else tp.SetColor(0.85, 0.89, 0.95)
                tp.SetBackgroundColor(0.09, 0.11, 0.14); tp.SetBackgroundOpacity(0.82 if big else 0.6)
                tp.SetJustificationToCentered(); tp.SetVerticalJustificationToCentered()
                try: tp.SetFrame(True); tp.SetFrameColor(*rgb); tp.SetFrameWidth(2 if big else 1)
                except Exception: pass
                ta.PickableOff(); ov.AddViewProp(ta); self._zone_text.append(ta)
            self._zone_sig = sig
        self._zone_items = items
        c = self.p.camera; cp = np.array(c.position); f = np.array(c.focal_point) - cp; dpr = self._dpr(); h = self.widget.height()
        for it, ta in zip(items, self._zone_text):
            q, _ = self.to_screen(it["anchor"]); it["screen"] = q
            front = float((np.asarray(it["anchor"], float) - cp) @ f) > 0.05
            ta.SetVisibility(front); ta.SetPosition(float(q[0] * dpr), float((h - q[1]) * dpr))
            it["visible"] = front

    def zone_at(self, qx, qy):
        """key of the prompt label (or zone ring centre) under the mouse, or None."""
        best = None
        for it in self._zone_items:
            if not it.get("visible") or "screen" not in it: continue
            dx, dy = abs(qx - it["screen"][0]), abs(qy - it["screen"][1])
            if dx < max(40.0, 3.8 * len(it["label"])) and dy < 15:
                d = dx + dy
                if best is None or d < best[0]: best = (d, it["key"])
            if it.get("center") is not None:
                c, _ = self.to_screen(it["center"]); d = float(np.hypot(qx - c[0], qy - c[1]))
                if d < 28 and (best is None or d < best[0]): best = (d, it["key"])
        return best[1] if best else None

    # ------------------------------------------------------------ navigation (turntable: z always up, no roll)
    def set_cam(self, pos, focal, render=True):
        c = self.p.camera
        c.position = tuple(float(x) for x in pos); c.focal_point = tuple(float(x) for x in focal); c.up = (0.0, 0.0, 1.0)
        self.p.renderer.ResetCameraClippingRange()
        if render: self.render()

    def _cam(self):
        c = self.p.camera; return np.array(c.position, float), np.array(c.focal_point, float)

    def orbit(self, dx, dy):
        """Drag in pixels -> turn around the focal point: horizontal = around the vertical axis, vertical = elevation."""
        p, f = self._cam(); v = p - f; r = max(np.linalg.norm(v), 1e-6)
        az = math.atan2(v[1], v[0]) - math.radians(0.35 * dx)
        el = float(np.clip(math.asin(np.clip(v[2] / r, -1, 1)) + math.radians(0.3 * dy), math.radians(-15), math.radians(89.5)))
        self.set_cam(f + r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]), f)

    def pan(self, dx, dy):
        """Drag in pixels -> move camera and focal point in the view plane (the scene follows the mouse)."""
        p, f = self._cam(); d = f - p; r = max(np.linalg.norm(d), 1e-6); d /= r
        right = np.cross(d, [0.0, 0.0, 1.0]); n = np.linalg.norm(right)
        right = right / n if n > 1e-6 else np.array([1.0, 0.0, 0.0]); up = np.cross(right, d)
        s = 2 * r * math.tan(math.radians(self.p.camera.view_angle) / 2) / max(self.widget.height(), 1)
        m = (-dx * right + dy * up) * s; self.set_cam(p + m, f + m)

    def look(self, dx, dy):
        """Right drag: turn the camera in place (first person) - the focal point moves, the camera stays."""
        p, f = self._cam(); d = f - p; r = max(np.linalg.norm(d), 1e-6)
        az = math.atan2(d[1], d[0]) - math.radians(0.25 * dx)
        el = float(np.clip(math.asin(np.clip(d[2] / r, -1, 1)) - math.radians(0.25 * dy), math.radians(-89), math.radians(89)))
        self.set_cam(p, p + r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))

    def fly(self, fwd, right, up, dist):
        """WASD / QE: move camera and focal point; forward / right stay horizontal, up is world z."""
        p, f = self._cam(); d = f - p; h = np.array([d[0], d[1], 0.0]); n = np.linalg.norm(h)
        h = h / n if n > 1e-6 else np.array([1.0, 0.0, 0.0]); rv = np.cross(h, [0.0, 0.0, 1.0])
        m = (fwd * h + right * rv + up * np.array([0.0, 0.0, 1.0])) * dist
        if np.any(m): self.set_cam(p + m, f + m)

    def surface_point(self, qx, qy):
        """Point under the cursor on the scene (room, objects, person) or on the floor plane; sensor outlines are ignored."""
        d = self._dpr(); self._picker.Pick(qx * d, (self.widget.height() - qy) * d, 0, self.p.renderer)
        a = self._picker.GetActor()
        if a is not None:
            key = next((k for k, x in self.p.actors.items() if x is a), "")
            if key.startswith("env_") or key == "avatar": return np.array(self._picker.GetPickPosition(), float)
        return self.floor_point(qx, qy)

    def zoom(self, steps, qx=None, qy=None):
        """Wheel: steps > 0 zooms in towards the point under the cursor (or the focal point)."""
        p, f = self._cam(); r = np.linalg.norm(p - f); k = 0.85 ** steps
        if (k < 1 and r * k < 0.3) or (k > 1 and r * k > 80): return
        t = self.surface_point(qx, qy) if qx is not None else None
        if t is None: t = f
        dt = np.linalg.norm(t - p)
        if dt > 3 * r: t = p + (t - p) * (3 * r / dt)                  # grazing rays: don't fly to the horizon
        self.set_cam(t + (p - t) * k, t + (f - t) * k)

    def focus(self, qx, qy):
        """Double-click: orbit around the clicked point from now on (camera keeps its direction and distance)."""
        t = self.surface_point(qx, qy)
        if t is None: return False
        p, f = self._cam(); self.set_cam(p + (t - f), t); return True

    def scene_bounds(self):
        room = self.e.env.spec.get("room")
        if room: return geo.room_inner(room)
        B = [o.bounds for o in self.e.env.objects if getattr(o, "bounds", None) is not None]
        if B: return np.min([b[0] for b in B], 0), np.max([b[1] for b in B], 0)
        return np.array([-1.0, -1.0, 0.0]), np.array([5.0, 5.0, 2.5])

    VIEWS = {"home": (-130, 35), "top": (-90, 89.5), "front": (180, 12), "back": (0, 12), "side": (-90, 12)}

    def view_preset(self, name="home", render=True):
        """Fit the room (not the sensor field-of-view outlines) from a fixed direction: home / top / front / back / side."""
        lo, hi = map(lambda a: np.asarray(a, float), self.scene_bounds()); c = (lo + hi) / 2; c[2] = min(c[2], 1.0)
        R = 0.5 * np.linalg.norm(hi - lo)
        vf = math.radians(self.p.camera.view_angle); asp = max(self.widget.width(), 1) / max(self.widget.height(), 1)
        hf = 2 * math.atan(math.tan(vf / 2) * asp); r = 0.8 * R / math.sin(min(vf, hf) / 2)
        az, el = map(math.radians, self.VIEWS[name])
        self.set_cam(c + r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]), c, render)

    # ------------------------------------------------------------ picking (screen <-> world)
    def _dpr(self):
        return self.widget.devicePixelRatioF()

    def to_screen(self, xyz):
        r = self.p.renderer; r.SetWorldPoint(*map(float, xyz), 1.0); r.WorldToDisplay(); x, y, z = r.GetDisplayPoint()
        d = self._dpr(); return np.array([x / d, self.widget.height() - y / d]), z

    def floor_point(self, qx, qy, z0=0.0):
        r = self.p.renderer; d = self._dpr(); x, y = qx * d, (self.widget.height() - qy) * d; P = []
        for zz in (0.0, 1.0):
            r.SetDisplayPoint(x, y, zz); r.DisplayToWorld(); w = np.array(r.GetWorldPoint()); P.append(w[:3] / w[3])
        a, b = P; dz = b[2] - a[2]
        if abs(dz) < 1e-9: return None
        s = (z0 - a[2]) / dz
        return a + s * (b - a) if s > 0 else None

    def pick(self, qx, qy, px_tol=16):
        """-> ('sensor', name) | ('marker', idx) | ('avatar', '') | ('env', obj) | ('prop', '') | None, plus the world point."""
        q = np.array([qx, qy])
        best = None
        for name, (kind, pos, *_r) in self.sensor_poses().items():
            s, z = self.to_screen(pos)
            if 0 <= z <= 1 and np.linalg.norm(s - q) < px_tol and (best is None or np.linalg.norm(s - q) < best[0]):
                best = (np.linalg.norm(s - q), ("sensor", name))
        for i, (x, y) in enumerate(self.markers):
            s, z = self.to_screen((x, y, 0.06))
            if 0 <= z <= 1 and np.linalg.norm(s - q) < px_tol and (best is None or np.linalg.norm(s - q) < best[0]):
                best = (np.linalg.norm(s - q), ("marker", i))
        d = self._dpr(); self._picker.Pick(qx * d, (self.widget.height() - qy) * d, 0, self.p.renderer)
        world = np.array(self._picker.GetPickPosition()); actor = self._picker.GetActor()
        if best: return best[1], world
        if actor is None: return None, self.floor_point(qx, qy)
        key = next((k for k, a in self.p.actors.items() if a is actor), "")
        if key == "avatar": return ("avatar", ""), world
        if key.startswith("body_"): return ("sensor", key[5:]), world
        if key.startswith("mk_"): return ("marker", int(key[3:])), world
        if key.startswith("viewprop_"): return ("prop", ""), world
        if key.startswith("env_"): return ("env", key[4:].rsplit("_", 1)[0]), world
        return None, world

    def nearest_sensor(self, point, tol=0.4):
        best = None
        for name, (kind, pos, *_r) in self.sensor_poses().items():
            d = np.linalg.norm(np.asarray(pos) - np.asarray(point))
            if d < tol and (best is None or d < best[0]): best = (d, name)
        return best[1] if best else None

    # ------------------------------------------------------------ scenario visuals
    def set_scenario_visuals(self, scn, start, steps):
        p = self.p
        pts = scn.path_points(0.1)
        if len(pts) > 1:
            p.add_mesh(pv.lines_from_points(np.c_[pts, np.full(len(pts), 0.02)]), color="#ff8c00", line_width=4, name="path",
                       pickable=False, render=False)
        self.set_markers([start["pos"]] + [[s["x"], s["y"]] for s in steps],
                         ["START"] + [f"{i + 1} {s['action']}" for i, s in enumerate(steps)])
        for n in self._prop_actors: p.remove_actor(n)
        self._prop_actors = add_props(p, self.e.env, self.e.props, prefix="viewprop")

    def set_markers(self, xy, names=None):
        """Draggable spheres for START (index 0) and the steps."""
        p = self.p; self.markers = [list(map(float, m)) for m in xy]
        for k in [k for k in p.actors if k.startswith("mk_")]: p.remove_actor(k, render=False)
        for i, (x, y) in enumerate(self.markers):
            p.add_mesh(pv.Sphere(radius=0.09, center=(x, y, 0.09)), color="#2ca02c" if i == 0 else "#ff8c00", name=f"mk_{i}", render=False)
        if names is not None: self._marker_names = names
        _nopick(p.add_point_labels(np.c_[np.array(self.markers), np.full(len(self.markers), 0.25)], self._marker_names[:len(self.markers)],
                                   name="markers", font_size=11, shape_opacity=0.6, show_points=False, always_visible=True, render=False))

    def move_marker(self, i, x, y):
        x0, y0 = self.markers[i]; self.markers[i] = [x, y]
        a = self.p.actors.get(f"mk_{i}")
        if a is not None:                                           # translate the existing sphere (cheap while dragging)
            px, py, _ = a.GetPosition(); a.SetPosition(px + x - x0, py + y - y0, 0)
        self.render()

    # ------------------------------------------------------------ ground-truth state overlay (t_k)
    def set_state_overlay(self, joints=None, parents=None, keep=None, bbox=None):
        p = self.p
        if joints is None:
            self._hide("gt_skel", "gt_joints", "gt_bbox"); return
        idx = [i for i in range(len(joints)) if keep is None or keep[i]]
        segs = [[2, i, parents[i]] for i in idx if parents[i] >= 0 and (keep is None or keep[parents[i]])]
        self._live_mesh("gt_skel", pv.PolyData(joints, lines=np.hstack(segs)) if segs else pv.PolyData(joints),
                        color="#00c8ff", line_width=4, pickable=False)
        self._live_mesh("gt_joints", pv.PolyData(joints[idx]), color="#00c8ff", point_size=9, render_points_as_spheres=True, pickable=False)
        lo, hi = bbox; box = pv.Box(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])).extract_all_edges()
        self._live_mesh("gt_bbox", box, color="#ff00aa", line_width=2, pickable=False)

    def set_body(self, verts):
        if verts is None or len(verts) != self.av_mesh.n_points: return      # frame of the previous character (in flight)
        self.av_mesh.points = verts

    def set_avatar(self, avatar):
        """Character switch: replace the body mesh (same actor name) and its texture."""
        self.av_mesh = add_avatar(self.p, avatar, SCRATCH); self.render()

    # ------------------------------------------------------------ radar overlays
    def _live_mesh(self, key, poly, **kw):
        """Persistent overlay actor: first call adds it, later calls update the data in place (no re-add, no render)."""
        store = self.__dict__.setdefault("_live", {})
        if key in store and key in self.p.actors:
            store[key].copy_from(poly); self.p.actors[key].SetVisibility(poly.n_points > 0); return
        store[key] = poly.copy()
        kw.setdefault("pickable", False)
        self.p.add_mesh(store[key], name=key, render=False, **kw)
        self.p.actors[key].SetVisibility(poly.n_points > 0)

    def _hide(self, *keys):
        for k in keys:
            a = self.p.actors.get(k)
            if a is not None: a.SetVisibility(False)

    def set_points(self, name, pts):
        poly = pv.PolyData(pts[:, :3].astype(float)) if len(pts) else pv.PolyData(np.zeros((1, 3)))
        self._live_mesh(f"pc_{name}", poly, color=COL.get(name, "k"), point_size=11, render_points_as_spheres=True)
        if not len(pts): self._hide(f"pc_{name}")

    def set_debug(self, name, o, top=40):
        keys = ("dbg_pts", "dbg_rays", "dbg_norm", "dbg_mp")
        if not self.debug or o is None or o.get("sc") is None:
            self._hide(*keys); return
        sc = o["sc"]
        if "amp" not in sc or not len(sc["amp"]):                         # radar sees no body facet: nothing to draw
            self._hide(*keys); return
        r = next(x for x in self.e.cfg.radars if x.name == name); rp = np.array(r.position)
        amp = 20 * np.log10(np.maximum(sc["amp"], 1e-20)); kind = sc["kind"]; pos = sc["pos"]
        cloud = pv.PolyData(pos); cloud["dB"] = (amp - amp.max()).astype(np.float32)
        self._live_mesh("dbg_pts", cloud, scalars="dB", cmap="plasma", clim=(-40, 0), point_size=4,
                        render_points_as_spheres=True, show_scalar_bar=False)
        d = np.nonzero(kind == 0)[0]; d = d[np.argsort(-amp[d])][:top]
        if len(d):
            P = np.vstack([np.repeat(rp[None], len(d), 0), pos[d]]); lines = np.hstack([[2, i, i + len(d)] for i in range(len(d))])
            self._live_mesh("dbg_rays", pv.PolyData(P, lines=lines), color=COL.get(name, "k"), opacity=0.5, line_width=1)
            Q = np.vstack([pos[d], pos[d] + 0.12 * sc["normal"][d]])                      # surface normals as short segments
            self._live_mesh("dbg_norm", pv.PolyData(Q, lines=lines.copy()), color="#22aa22", line_width=2)
        m = np.nonzero(kind > 0)[0]
        if len(m) and "bounce" in sc:
            m = m[np.argsort(-amp[m])][:top // 2]; q = sc["bounce"][m]; n = len(m)
            P = np.vstack([np.repeat(rp[None], n, 0), q, pos[m]]); lines = np.hstack([[3, i, i + n, i + 2 * n] for i in range(n)])
            self._live_mesh("dbg_mp", pv.PolyData(P, lines=lines), color="#8a2be2", opacity=0.6, line_width=1)
        else:
            self._hide("dbg_mp")

    def render(self):
        """The only place the 3D view renders: pyvista's auto-render on every mesh / actor change is suppressed."""
        try: self._gizmo_refresh()
        except Exception: pass
        self.p.suppress_rendering = False
        try: self.p.render()
        finally: self.p.suppress_rendering = True
