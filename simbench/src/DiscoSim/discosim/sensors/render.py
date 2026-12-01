"""PyVista scene building shared by the camera sensor and the GUI 3D view: textured PBR environment,
avatar (skinned, textured), props. Normal maps are applied when VTK supports them (tangents computed)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pyvista as pv

_TEX = {}


def tri_faces(F):
    return np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64).ravel()


def texture(path, srgb=True):
    key = (str(path), srgb)
    if key not in _TEX:
        t = pv.read_texture(str(path)); t.repeat = True; t.mipmap = True; t.interpolate = True
        try:
            t.SetUseSRGBColorSpace(bool(srgb))
        except Exception:
            pass
        _TEX[key] = t
    return _TEX[key]


def _set_pbr_textures(actor, base=None, normal=None, orm=None):
    """VTK PBR reads textures from the property slots (actor.SetTexture is ignored in PBR mode)."""
    prop = actor.GetProperty()
    if base is not None:
        if hasattr(prop, "SetBaseColorTexture"): prop.SetBaseColorTexture(base)
        else: prop.SetTexture("albedoTex", base)
    if orm is not None:
        if hasattr(prop, "SetORMTexture"): prop.SetORMTexture(orm)
        else: prop.SetTexture("materialTex", orm)
    if normal is not None:
        if hasattr(prop, "SetNormalTexture"): prop.SetNormalTexture(normal)
        else: prop.SetTexture("normalTex", normal)


def part_mesh(p):
    m = pv.PolyData(np.asarray(p.V, float), tri_faces(p.F))
    if p.uv is not None:
        uv = np.asarray(p.uv, np.float32).copy(); uv[:, 1] = 1 - uv[:, 1]       # glTF / image origin top-left
        m.active_texture_coordinates = uv
    return m


def add_part(plotter, p, name=None, normal_maps=True):
    m = part_mesh(p)
    if p.emissive:
        return plotter.add_mesh(m, color=p.color, lighting=False, name=name)
    use_nm = normal_maps and p.normal is not None and p.uv is not None
    if p.smooth or use_nm:
        m = m.compute_normals(split_vertices=False, auto_orient_normals=False, consistent_normals=False)
    if use_nm:
        try:
            import vtk
            tg = vtk.vtkPolyDataTangents(); tg.SetInputData(m); tg.Update(); m = pv.wrap(tg.GetOutput())
        except Exception:
            use_nm = False
    actor = plotter.add_mesh(m, smooth_shading=p.smooth, pbr=True, metallic=float(p.metallic), roughness=float(p.roughness),
                             color=p.color if p.texture is None else (1.0, 1.0, 1.0), name=name)
    has_tex = p.texture is not None and p.uv is not None
    if has_tex and p.color != (1.0, 1.0, 1.0):
        actor.GetProperty().SetColor(*p.color)          # tint multiplies the base-colour texture
    _set_pbr_textures(actor, base=texture(p.texture) if has_tex else None,
                      normal=texture(p.normal, srgb=False) if use_nm else None,
                      orm=texture(p.rough_tex, srgb=False) if (p.rough_tex is not None and p.uv is not None and p.smooth) else None)
    return actor


def ambient_texture(env, cache_dir):
    """Equirectangular sky-dome gradient used as image-based lighting (soft indoor ambient for PBR)."""
    a = env.ambient; p = Path(cache_dir) / f"ambient_{a['top']}_{a['horizon']}_{a['bottom']}.png"
    if not p.exists():
        from PIL import Image
        h, w = 128, 256; el = np.linspace(1, -1, h)[:, None]                 # +1 = straight up
        v = np.where(el > 0, a["horizon"] + (a["top"] - a["horizon"]) * el, a["horizon"] + (a["horizon"] - a["bottom"]) * el)
        img = np.repeat(np.clip(v, 0, 1), w, 1)[:, :, None] * np.array([1.0, 0.99, 0.96])
        Path(cache_dir).mkdir(parents=True, exist_ok=True); Image.fromarray((img * 255).astype(np.uint8)).save(p)
    t = pv.read_texture(str(p)); t.mipmap = True; t.interpolate = True
    return t


def add_environment(plotter, env, for_3d_view=False, lights=True, prefix="env", cache_dir=None):
    actors = []
    if cache_dir is not None:
        try:
            plotter.set_environment_texture(ambient_texture(env, cache_dir), is_srgb=True)
        except TypeError:
            plotter.set_environment_texture(ambient_texture(env, cache_dir))
        except Exception:
            pass
    for i, (name, p) in enumerate(env.visual_parts(for_3d_view)):
        actors.append(add_part(plotter, p, name=f"{prefix}_{name}_{i}"))
    if lights:
        for x, y, z in env.lights:
            plotter.add_light(pv.Light(position=(x, y, z), focal_point=(x, y, 0), intensity=0.55, positional=True,
                                       cone_angle=85, light_type="scene light", attenuation_values=(1, 0.05, 0.02)))
        plotter.add_light(pv.Light(light_type="headlight", intensity=0.25))
    return actors


def add_avatar(plotter, avatar, cache_dir, name="avatar"):
    mesh = pv.PolyData(avatar.v_rest.copy(), tri_faces(avatar.tris))
    if avatar.uv is not None:
        uv = avatar.uv.copy(); uv[:, 1] = 1 - uv[:, 1]; mesh.active_texture_coordinates = uv
        actor = plotter.add_mesh(mesh, color=(1.0, 1.0, 1.0), smooth_shading=True, pbr=True, roughness=0.8, metallic=0.0, name=name)
        _set_pbr_textures(actor, base=texture(avatar.texture_file(cache_dir)))
    else:
        plotter.add_mesh(mesh, color="#c8a080", smooth_shading=True, name=name)
    return mesh


def add_props(plotter, env, props, prefix="prop"):
    names = []
    for k, pr in enumerate(props):
        if pr["name"] not in env.props: continue
        parts, _, _ = env.prop_instance(pr["name"], pr["pos"], pr["yaw"])
        for i, p in enumerate(parts):
            n = f"{prefix}_{k}_{i}"; add_part(plotter, p, name=n); names.append(n)
    return names


class CameraRenderer:
    """Offscreen RGB camera (pinhole, square or not) over the shared scene."""
    def __init__(self, env, avatar, cam_cfg, cache_dir, ssao=True, aa=True):
        self.cfg = cam_cfg
        self.p = pv.Plotter(off_screen=True, window_size=(cam_cfg.width, cam_cfg.height), lighting="none")
        self.p.set_background("#cfcfcf")
        add_environment(self.p, env, for_3d_view=False, cache_dir=cache_dir)
        self.avatar_mesh = add_avatar(self.p, avatar, cache_dir)
        self.env = env; self._props = []
        if ssao:
            try: self.p.enable_ssao(radius=0.3, bias=0.01, kernel_size=64)
            except Exception: pass
        if aa:
            try: self.p.enable_anti_aliasing("ssaa")
            except Exception: pass

    def set_props(self, props):
        for n in self._props: self.p.remove_actor(n)
        self._props = add_props(self.p, self.env, props, prefix="camprop")

    def render(self, verts=None):
        if verts is not None: self.avatar_mesh.points = verts
        c = self.cfg; cam = self.p.camera
        cam.position = c.position; cam.focal_point = c.look_at; cam.up = (0, 0, 1)
        cam.view_angle = c.hfov_deg * c.height / c.width; cam.clipping_range = (0.05, 30)
        self.p.render()
        return np.ascontiguousarray(self.p.screenshot(return_img=True)[:, :, :3])

    def close(self):
        self.p.close()


def _pose(cfg, cam_cfg):
    pos = cfg.position if getattr(cfg, "position", None) is not None else cam_cfg.position
    la = cfg.look_at if getattr(cfg, "look_at", None) is not None else cam_cfg.look_at
    return pos, la


def _set_view(plotter, pos, look_at, hfov, w, h, clip=(0.05, 30)):
    cam = plotter.camera; cam.position = pos; cam.focal_point = look_at; cam.up = (0, 0, 1)
    cam.view_angle = hfov * h / w; cam.clipping_range = clip


class DepthRenderer:
    """Z-depth image [m] (float32, 0 = no return) with range-dependent noise; same geometry as the camera."""
    def __init__(self, env, avatar, cfg, cam_cfg, seed=0):
        self.cfg, self.cam_cfg = cfg, cam_cfg
        self.p = pv.Plotter(off_screen=True, window_size=(cfg.width, cfg.height))
        for name, part in env.visual_parts(False):
            if part.emissive: continue
            self.p.add_mesh(part_mesh(part), color="white")
        self.avatar_mesh = pv.PolyData(avatar.v_rest.copy(), tri_faces(avatar.tris)); self.p.add_mesh(self.avatar_mesh, color="white")
        self.env = env; self._props = []; self.rng = np.random.default_rng(seed)
        self.p.show(auto_close=False)                     # offscreen: initialise the render window once

    def set_props(self, props):
        for n in self._props: self.p.remove_actor(n)
        self._props = []
        for k, pr in enumerate(props):
            if pr["name"] not in self.env.props: continue
            parts, _, _ = self.env.prop_instance(pr["name"], pr["pos"], pr["yaw"])
            for i, part in enumerate(parts):
                n = f"dprop_{k}_{i}"; self.p.add_mesh(part_mesh(part), color="white", name=n); self._props.append(n)

    def render(self, verts=None):
        if verts is not None: self.avatar_mesh.points = verts
        c = self.cfg; pos, la = _pose(c, self.cam_cfg)
        _set_view(self.p, pos, la, c.hfov_deg, c.width, c.height, (0.05, c.max_range_m * 1.5))
        self.p.render()
        # z-buffer -> metric z with the SAME near/far the frame was rendered with. pyvista's default
        # (reset_camera_clipping_range=True) re-fits near/far after the render and then linearises the stored
        # z-buffer with the new planes -> depth-dependent scale error (about -1 % at 5 m). Keep the render planes.
        d = np.abs(np.asarray(self.p.get_image_depth(fill_value=np.nan, reset_camera_clipping_range=False), np.float32))
        d = np.where(np.isfinite(d) & (d <= c.max_range_m), d, 0.0)
        if c.noise_k > 0:
            d = np.where(d > 0, d + self.rng.normal(0, 1, d.shape).astype(np.float32) * c.noise_k * d * d, 0.0)
        return d.astype(np.float32)

    def close(self): self.p.close()


class ThermalRenderer:
    """Radiometric LWIR image [deg C]: unlit render of surface temperatures (environment per object / material,
    body per region), then optics blur and NETD noise."""
    def __init__(self, env, avatar, cfg, cam_cfg, seed=0):
        from discosim.env.environment import BODY_TEMPERATURE
        self.cfg, self.cam_cfg, self.env = cfg, cam_cfg, env
        self.p = pv.Plotter(off_screen=True, window_size=(cfg.width, cfg.height))
        self.p.set_background(self._gray(cfg.ambient_c))
        for o in env.objects:
            for part in o.visual:
                self.p.add_mesh(part_mesh(part), color=self._gray(o.temperature_c), lighting=False)
        self.avatar_mesh = pv.PolyData(avatar.v_rest.copy(), tri_faces(avatar.tris))
        t = np.array([BODY_TEMPERATURE.get(l, 30.0) for l in avatar.labels], np.float32)
        self.avatar_mesh.point_data["temp"] = t
        self.p.add_mesh(self.avatar_mesh, scalars="temp", cmap="gray", clim=(cfg.t_min_c, cfg.t_max_c), lighting=False,
                        show_scalar_bar=False, interpolate_before_map=True)
        self._props = []; self.rng = np.random.default_rng(seed)

    def _gray(self, t):
        g = float(np.clip((t - self.cfg.t_min_c) / (self.cfg.t_max_c - self.cfg.t_min_c), 0, 1)); return (g, g, g)

    def set_props(self, props):
        for n in self._props: self.p.remove_actor(n)
        self._props = []
        for k, pr in enumerate(props):
            if pr["name"] not in self.env.props: continue
            parts, _, _ = self.env.prop_instance(pr["name"], pr["pos"], pr["yaw"])
            for i, part in enumerate(parts):
                n = f"tprop_{k}_{i}"; self.p.add_mesh(part_mesh(part), color=self._gray(self.cfg.ambient_c), lighting=False, name=n)
                self._props.append(n)

    def render(self, verts=None):
        if verts is not None: self.avatar_mesh.points = verts
        c = self.cfg; pos, la = _pose(c, self.cam_cfg)
        _set_view(self.p, pos, la, c.hfov_deg, c.width, c.height)
        self.p.render()
        img = self.p.screenshot(return_img=True)[:, :, 0].astype(np.float32) / 255.0
        t = c.t_min_c + img * (c.t_max_c - c.t_min_c)
        if c.blur_px > 0:
            from scipy.ndimage import gaussian_filter
            t = gaussian_filter(t, c.blur_px)
        if c.netd_k > 0:
            t = t + self.rng.normal(0, c.netd_k, t.shape).astype(np.float32)
        return t.astype(np.float32)

    def close(self): self.p.close()


def colorize(img, kind, cfg=None):
    """Display helper: depth -> turbo, thermal -> inferno (ironbow-like), rgb unchanged."""
    from matplotlib import cm
    if kind == "rgb": return img
    if kind == "depth":
        x = np.where(img > 0, 1 - np.clip(img / (cfg.max_range_m if cfg else 6.0), 0, 1), 0)
        out = (cm.turbo(x)[:, :, :3] * 255).astype(np.uint8); out[img <= 0] = 0; return out
    lo, hi = (cfg.t_min_c, cfg.t_max_c) if cfg else (15, 40)
    return (cm.inferno(np.clip((img - lo) / (hi - lo), 0, 1))[:, :, :3] * 255).astype(np.uint8)


from discosim.sensors.projection import project_bbox          # noqa: E402,F401  (moved: no pyvista needed)
