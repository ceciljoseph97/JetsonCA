"""Environment = list of objects, each with a VISUAL part (textured mesh for cameras / GUI) and a RADIO part
(triangle mesh + radio material for the radar models). One JSON spec (env/specs/*.json) feeds:
  - the camera renderer and 3D view   -> visual_parts()
  - the fast live radar               -> radar_facets()
  - the Sionna RT scene builder       -> radio_meshes()
Object types: "box" (lo/hi, or center/size/yaw_deg; tiled PBR texture), "wall" (start/end/height/thickness with door
openings and leaves), "model" (Poly Haven glTF: position, z, yaw_deg, target_height_m | scale, scale_xyz), "mesh" (imported
.glb/.gltf/.obj/.stl/.ply file, same placement keys), "cabinet_row", "light_panels". An optional "room" block generates
floor, ceiling and the four perimeter walls (env/geometry.py) so the room can be resized and doors put into its walls.
Environment.apply(spec) rebuilds only the objects whose spec changed (scene editor).
Props (e.g. the chair for sitting) are templates at the origin, facing +x (backrest at -x)."""
from __future__ import annotations
import json, math
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from discosim import PKG, SCRATCH
from discosim.env import assets
from discosim.env.gltf import GLTF
from discosim.env import geometry as geo

SPECS = PKG / "env" / "specs"
# radar backscatter strength per radio material for the fast model (relative, Lambertian-like)
KAPPA = {"metal": 0.6, "concrete": 0.25, "plasterboard": 0.2, "ceiling_board": 0.15, "wood": 0.3, "glass": 0.35, "skin": 1.0}
# surface temperatures [deg C] for the thermal camera (override per object with "temperature_c")
TEMPERATURE = {"concrete": 20.0, "plasterboard": 21.0, "ceiling_board": 22.0, "metal": 21.0, "wood": 21.0, "glass": 20.0, "none": 21.0}
LIGHT_TEMPERATURE = 36.0
BODY_TEMPERATURE = {"head": 34.5, "farm_l": 33.0, "farm_r": 33.0, "uarm_l": 30.5, "uarm_r": 30.5, "torso": 31.0, "pelvis": 30.0,
                    "thigh_l": 29.0, "thigh_r": 29.0, "shin_l": 28.5, "shin_r": 28.5, "foot_l": 25.5, "foot_r": 25.5}
BOX_FACES = [  # (axis, side, uv axes)
    (0, 0, (1, 2)), (0, 1, (1, 2)), (1, 0, (0, 2)), (1, 1, (0, 2)), (2, 0, (0, 1)), (2, 1, (0, 1))]


@dataclass
class VisualPart:
    V: np.ndarray; F: np.ndarray; uv: np.ndarray | None = None
    texture: Path | None = None; normal: Path | None = None; rough_tex: Path | None = None
    color: tuple = (0.8, 0.8, 0.8); roughness: float = 0.7; metallic: float = 0.0; smooth: bool = False
    emissive: bool = False


@dataclass
class EnvObject:
    name: str; kind: str; radio_material: str
    visual: list = field(default_factory=list)
    radio_V: np.ndarray | None = None; radio_F: np.ndarray | None = None
    hide_in_3d: bool = False
    bounds: tuple | None = None
    temperature_c: float = 21.0
    kappa: float | None = None          # radar backscatter override for the fast model (None = material default)
    occ: list = field(default_factory=list)     # radar occluders: [(center, size, yaw_deg, material)] (walls, doors, boxes)
    spec: dict = field(default_factory=dict)    # the object spec it was built from
    room: str | None = None                     # floor / ceiling / front / back / left / right for generated room parts


def _yaw(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def box_mesh(lo, hi, tile_m=1.0):
    """Box with per-face UVs in world metres / tile (textures tile seamlessly across objects)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); V, F, UV = [], [], []
    for ax, side, (a, b) in BOX_FACES:
        val = hi[ax] if side else lo[ax]
        q = np.array([[lo[a], lo[b]], [hi[a], lo[b]], [hi[a], hi[b]], [lo[a], hi[b]]])
        P = np.zeros((4, 3)); P[:, a] = q[:, 0]; P[:, b] = q[:, 1]; P[:, ax] = val
        n0 = sum(len(x) for x in V)
        # outward winding
        nrm = np.zeros(3); nrm[ax] = 1 if side else -1
        f = np.array([[0, 1, 2], [0, 2, 3]])
        if np.dot(np.cross(P[1] - P[0], P[2] - P[0]), nrm) < 0: f = f[:, ::-1]
        V.append(P); F.append(f + n0); UV.append(q / tile_m)
    return np.concatenate(V), np.concatenate(F), np.concatenate(UV).astype(np.float32)


class Environment:
    _gltf_cache = {}                                   # asset path -> static meshes (rebuilding a moved model is cheap)

    def __init__(self, spec: dict, fetch=True):
        self.spec = spec; self.name = spec["name"]; self.objects: list[EnvObject] = []; self.fetch = fetch
        self.cache = SCRATCH / "env_cache"; self.cache.mkdir(parents=True, exist_ok=True)
        for o in self.object_specs(spec):
            self.objects.append(self._make(o))
        self.props = {k: self._build_prop(k, v, fetch) for k, v in spec.get("props", {}).items()}
        self._globals(spec)

    def _globals(self, spec):
        self.walk_area = spec.get("walk_area", {"x": [-0.3, 6.3], "y": [-2.8, 2.8]})
        self.lights = spec.get("lights", [])
        self.ambient = spec.get("ambient", {"top": 1.0, "horizon": 0.8, "bottom": 0.4, "strength": 1.0})

    @staticmethod
    def object_specs(spec):
        """Room-generated objects (floor, ceiling, wall_<side>) + the spec's own objects (boxes with swapped lo / hi fixed)."""
        for o in spec.get("objects", []):
            if "lo" in o and "hi" in o and any(a > b for a, b in zip(o["lo"], o["hi"])):
                lo, hi = list(o["lo"]), list(o["hi"]); o["lo"] = [min(a, b) for a, b in zip(lo, hi)]; o["hi"] = [max(a, b) for a, b in zip(lo, hi)]
        return (geo.room_objects(spec["room"]) if spec.get("room") else []) + list(spec.get("objects", []))

    def _make(self, o):
        obj = self._build(o, self.fetch); obj.spec = json.loads(json.dumps(o)); obj.room = o.get("_room")
        if "temperature_c" in o: obj.temperature_c = float(o["temperature_c"])
        elif obj.radio_material in TEMPERATURE: obj.temperature_c = TEMPERATURE[obj.radio_material]
        if o.get("kappa") is not None: obj.kappa = float(o["kappa"])
        if o.get("occlude", obj.kind in ("box", "wall")) and not obj.occ and obj.bounds is not None and obj.kind == "box":
            if "size" in o: obj.occ = [(np.array(o["center"], float), np.array(o["size"], float), float(o.get("yaw_deg", 0)), obj.radio_material)]
            else:
                lo, hi = np.array(obj.bounds[0]), np.array(obj.bounds[1]); obj.occ = [((lo + hi) / 2, hi - lo, 0.0, obj.radio_material)]
        if o.get("occlude") is False: obj.occ = []
        return obj

    def apply(self, spec):
        """Scene editor: take a new spec, rebuild only objects whose spec changed. -> (changed names, removed names)."""
        old = {o.name: o for o in self.objects}; new_objs, changed = [], []
        for o in self.object_specs(spec):
            prev = old.get(o["name"])
            if prev is not None and json.dumps(prev.spec, sort_keys=True) == json.dumps(o, sort_keys=True, default=float):
                new_objs.append(prev)
            else:
                new_objs.append(self._make(o)); changed.append(o["name"])
        removed = [n for n in old if n not in {o.name for o in new_objs}]
        self.objects = new_objs; self.spec = spec; self.name = spec["name"]
        if json.dumps(spec.get("props", {}), sort_keys=True) != json.dumps(getattr(self, "_props_spec", spec.get("props", {})), sort_keys=True):
            self.props = {k: self._build_prop(k, v, self.fetch) for k, v in spec.get("props", {}).items()}
        self._props_spec = spec.get("props", {}); self._globals(spec)
        return changed, removed

    # ---------------------------------------------------------------- walkable floor
    @staticmethod
    def is_floor_area(o):
        """Floor slab added with Add object > Floor area (or any flat non-occluding box whose top is at floor level)."""
        if o.get("type") != "box" or o.get("occlude", True) is not False or o.get("_room"): return False
        top = o["hi"][2] if "hi" in o else o["center"][2] + o["size"][2] / 2
        return -0.05 <= top <= 0.05

    def walk_regions(self):
        """Walkable floor as oriented rectangles [(center xy, half sizes xy, yaw rad)]: the walk area (room) + floor areas."""
        from discosim.env.editing import frame
        wa = self.walk_area; c = np.array([sum(wa["x"]) / 2, sum(wa["y"]) / 2]); h = np.array([wa["x"][1] - wa["x"][0], wa["y"][1] - wa["y"][0]]) / 2
        out = [(c, h, 0.0)]
        for o in self.spec.get("objects", []):
            if self.is_floor_area(o):
                f = frame(o); out.append((np.asarray(f["center"][:2], float), np.abs(np.asarray(f["size"][:2], float)) / 2, math.radians(f["yaw"])))
        return out

    def on_floor(self, pts, margin=0.0):
        """Boolean per xy point: on the walkable floor (inside a region shrunk by `margin`)."""
        pts = np.atleast_2d(np.asarray(pts, float))[:, :2]; ok = np.zeros(len(pts), bool)
        for c, h, yaw in self.walk_regions():
            d = pts - c; ca, sa = math.cos(yaw), math.sin(yaw)
            u = d[:, 0] * ca + d[:, 1] * sa; v = -d[:, 0] * sa + d[:, 1] * ca
            ok |= (np.abs(u) <= h[0] - margin) & (np.abs(v) <= h[1] - margin)
        return ok

    def walk_bounds(self):
        """xy bounding box of the walkable floor -> (lo, hi)."""
        P = []
        for c, h, yaw in self.walk_regions():
            ca, sa = math.cos(yaw), math.sin(yaw)
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                P.append(c + [sx * h[0] * ca - sy * h[1] * sa, sx * h[0] * sa + sy * h[1] * ca])
        P = np.array(P); return P.min(0), P.max(0)

    def occluders(self):
        """[(name, center, size, yaw_deg, material)] slabs that attenuate radar paths (walls incl. lintels / door leaves,
        boxes, cabinet rows); doors openings are gaps. Floor / ceiling and furniture models do not occlude by default."""
        return [(o.name, c, s, y, m) for o in self.objects for c, s, y, m in o.occ]

    @staticmethod
    def load(name_or_path="lab_room", fetch=True):
        from discosim import resolve
        p = Path(name_or_path)
        if not p.suffix:                                                  # a scene name: must be part of this build
            from discosim.core import features
            features.require_content("scenes", name_or_path)
        p = SPECS / f"{name_or_path}.json" if not p.suffix else resolve(p)
        return Environment(json.loads(p.read_text()), fetch)

    # ------------------------------------------------------------------ builders
    def _texture_maps(self, v):
        if not v.get("texture"): return {}
        try:
            return assets.texture(v["texture"])
        except Exception as ex:
            print(f"[env] texture {v['texture']} unavailable ({ex}); using flat colour"); return {}

    def _build(self, o, fetch):
        v = o.get("visual", {})
        if o["type"] == "cabinet_row":
            return self._cabinet_row(o, v)
        if o["type"] == "light_panels":
            parts = []
            w, d = o.get("size", [1.2, 0.6]); z = o.get("z", 2.995)
            for x, y in o["positions"]:
                V, F, UV = box_mesh([x - w / 2, y - d / 2, z - 0.004], [x + w / 2, y + d / 2, z])
                parts.append(VisualPart(V, F, None, color=(1.0, 0.98, 0.94), emissive=True))
            return EnvObject(o["name"], "light", "none", parts, None, None, o.get("hide_in_3d", False), None)
        if o["type"] == "wall":
            return self._wall(o, v)
        if o["type"] == "box":
            if "size" in o:                                              # oriented box (editor form)
                V, F, UV = geo.obox_mesh(o["center"], o["size"], o.get("yaw_deg", 0.0), v.get("tile_m", 1.0))
            else:
                V, F, UV = box_mesh(o["lo"], o["hi"], v.get("tile_m", 1.0))
            maps = self._texture_maps(v) if fetch else {}
            part = VisualPart(V, F, UV, maps.get("diff"), maps.get("nor_gl"), maps.get("rough"), tuple(v.get("tint", v.get("color", (0.85, 0.85, 0.85)))),
                              v.get("roughness", 0.7), v.get("metallic", 0.0))
            return EnvObject(o["name"], "box", o.get("radio", "concrete"), [part], V, F, o.get("hide_in_3d", False),
                             (tuple(V.min(0)), tuple(V.max(0))))
        parts, RV, RF = self._model_parts(o.get("asset") or o["file"], o.get("position", [0, 0]), o.get("yaw_deg", 0),
                                          o.get("target_height_m"), o.get("scale"), z=o.get("z", 0.0), scale_xyz=o.get("scale_xyz"),
                                          color=o.get("color"))
        lo, hi = RV.min(0), RV.max(0)
        obj = EnvObject(o["name"], "model", o.get("radio", "wood"), parts, RV, RF, o.get("hide_in_3d", False),
                        (tuple(lo), tuple(hi)))
        if o.get("occlude"):                                             # opt-in: furniture as a solid slab
            obj.occ = [((lo + hi) / 2, hi - lo, 0.0, obj.radio_material)]
        return obj

    def _wall(self, o, v):
        """Wall segment with door openings: one visual part per piece (door leaves in their own colour), one radio mesh."""
        maps = self._texture_maps(v) if self.fetch else {}
        tint = tuple(v.get("tint", v.get("color", (0.92, 0.92, 0.9)))); parts, RV, RF, occ, n = [], [], [], [], 0
        mat = o.get("radio", "plasterboard")
        for role, c, size, yaw in geo.wall_pieces(o):
            V, F, UV = geo.obox_mesh(c, size, yaw, v.get("tile_m", 1.0))
            if role == "leaf":
                parts.append(VisualPart(V, F, None, color=tuple(o.get("door_color", (0.55, 0.38, 0.22))), roughness=0.6))
                occ.append((c, size, yaw, o.get("door_radio", "wood")))
            else:
                parts.append(VisualPart(V, F, UV, maps.get("diff"), maps.get("nor_gl"), maps.get("rough"), tint, v.get("roughness", 0.9), 0.0))
                occ.append((c, size, yaw, mat))
            RV.append(V); RF.append(F + n); n += len(V)
        RV = np.concatenate(RV); RF = np.concatenate(RF)
        obj = EnvObject(o["name"], "wall", mat, parts, RV, RF, o.get("hide_in_3d", False), (tuple(RV.min(0)), tuple(RV.max(0))))
        obj.occ = occ if o.get("occlude", True) else []
        return obj

    def _cabinet_row(self, o, v):
        """Row of cupboard doors with gaps and handles (visual); one box for the radio model."""
        lo, hi = np.array(o["lo"], float), np.array(o["hi"], float); gap = o.get("gap", 0.008)
        col = tuple(v.get("color", (0.94, 0.94, 0.93))); hcol = tuple(v.get("handle_color", (0.6, 0.6, 0.62)))
        front_y = hi[1] if o.get("front", "+y") == "+y" else lo[1]; sgn = 1 if o.get("front", "+y") == "+y" else -1
        parts = [VisualPart(*box_mesh(lo, [hi[0], hi[1] - 0.02, hi[2]] if sgn > 0 else [hi[0], hi[1], hi[2]]), color=(0.75, 0.75, 0.74),
                            roughness=0.6)]
        n = max(1, int(round((hi[0] - lo[0]) / o.get("door_w", 0.6)))); w = (hi[0] - lo[0]) / n
        for k in range(n):
            x0, x1 = lo[0] + k * w + gap / 2, lo[0] + (k + 1) * w - gap / 2
            for z0, z1 in ((lo[2] + 0.08, 0.9), (0.9 + gap, hi[2] - 0.01)):          # lower + upper door
                y0, y1 = (front_y - 0.02, front_y) if sgn > 0 else (front_y, front_y + 0.02)
                parts.append(VisualPart(*box_mesh([x0, y0, z0], [x1, y1, z1]), color=col, roughness=v.get("roughness", 0.35),
                                        metallic=v.get("metallic", 0.05)))
                hx = x1 - 0.06 if k % 2 == 0 else x0 + 0.04; hz = z1 - 0.12 if z0 < 0.5 else z0 + 0.12
                hy0, hy1 = (y1, y1 + 0.025) if sgn > 0 else (y0 - 0.025, y0)
                parts.append(VisualPart(*box_mesh([hx, hy0, hz - 0.08], [hx + 0.015, hy1, hz + 0.08]), color=hcol, roughness=0.25, metallic=0.9))
        parts.append(VisualPart(*box_mesh([lo[0], front_y - 0.02 if sgn > 0 else front_y, lo[2]], [hi[0], front_y if sgn > 0 else front_y + 0.02, lo[2] + 0.08]),
                                color=(0.2, 0.2, 0.2), roughness=0.8))                                   # plinth
        V, F, _ = box_mesh(lo, hi)
        return EnvObject(o["name"], "box", o.get("radio", "metal"), parts, V, F, o.get("hide_in_3d", False), (tuple(lo), tuple(hi)))

    def _meshes(self, asset):
        """Static meshes of a Poly Haven asset id or a model file (.glb / .gltf via the glTF reader, .obj / .stl / .ply via
        pyvista, flat colour). Cached per file."""
        from discosim import resolve
        p = Path(asset) if any(str(asset).lower().endswith(x) for x in (".glb", ".gltf", ".obj", ".stl", ".ply")) else None
        path = resolve(p) if p is not None else assets.model(asset)
        key = str(path)
        if key not in Environment._gltf_cache:
            if path.suffix.lower() in (".glb", ".gltf"):
                Environment._gltf_cache[key] = GLTF(path).static_meshes(self.cache)
            else:
                import pyvista as pv
                m = pv.read(str(path)).triangulate().extract_surface()
                F = m.faces.reshape(-1, 4)[:, 1:].astype(np.int64); V = np.asarray(m.points, float)
                if path.suffix.lower() == ".obj": V = V[:, [0, 2, 1]] * [1, -1, 1]       # OBJ is y-up by convention
                Environment._gltf_cache[key] = [{"V": V, "F": F, "uv": None, "material": {"texture": None, "normal_texture": None,
                                                 "orm_texture": None, "base_color": [0.7, 0.7, 0.72, 1.0], "roughness": 0.6, "metallic": 0.0}}]
        return Environment._gltf_cache[key]

    def _model_parts(self, asset_id, pos, yaw_deg, target_h=None, scale=None, orient_back=False, z=0.0, scale_xyz=None, color=None):
        meshes = self._meshes(asset_id)
        allV = np.concatenate([m["V"] for m in meshes])
        s = scale or 1.0
        if target_h: s = target_h / (allV[:, 2].max() - allV[:, 2].min())
        c = 0.5 * (allV.min(0) + allV.max(0)); c[2] = allV[:, 2].min()
        S = np.asarray(scale_xyz if scale_xyz else [1.0, 1.0, 1.0], float) * s
        R = _yaw(yaw_deg)
        if orient_back:   # rotate so the backrest (tall part) points to -x
            top = allV[allV[:, 2] > allV[:, 2].min() + 0.75 * (allV[:, 2].max() - allV[:, 2].min())]
            b = (top.mean(0) - c)[:2]
            R = _yaw(math.degrees(math.pi - math.atan2(b[1], b[0]))) @ R
        parts, RV, RF, n = [], [], [], 0
        for m in meshes:
            V = ((m["V"] - c) * S) @ R.T + [pos[0], pos[1], z]
            mat = m["material"]
            parts.append(VisualPart(V, m["F"], m["uv"], mat["texture"], mat["normal_texture"], mat["orm_texture"],
                                    tuple(color or mat["base_color"][:3]), float(mat["roughness"]), float(mat["metallic"]), smooth=True))
            RV.append(V); RF.append(m["F"] + n); n += len(V)
        return parts, np.concatenate(RV), np.concatenate(RF)

    def _build_prop(self, name, p, fetch):
        parts, RV, RF = self._model_parts(p["asset"], [0, 0], 0, p.get("target_height_m"), p.get("scale"), orient_back=True)
        return EnvObject(name, "prop", p.get("radio", "wood"), parts, RV, RF, False, (tuple(RV.min(0)), tuple(RV.max(0))))

    # ------------------------------------------------------------------ consumers
    def visual_parts(self, for_3d_view=False):
        for o in self.objects:
            if for_3d_view and o.hide_in_3d: continue
            for p in o.visual: yield o.name, p

    def radio_meshes(self):
        return [(o.name, o.radio_V, o.radio_F, o.radio_material) for o in self.objects if o.radio_V is not None]

    def radar_facets(self, step=0.15, include_props=False):
        """Static reflectors for the fast model: big triangles subdivided to ~step, small ones -> centroid."""
        C, N, A, K = [], [], [], []
        for o in self.objects:
            if o.radio_V is None: continue
            V, F = o.radio_V, o.radio_F
            v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            cr = np.cross(v1 - v0, v2 - v0); area = 0.5 * np.linalg.norm(cr, axis=1)
            ok = area > 1e-8; v0, v1, v2, cr, area = v0[ok], v1[ok], v2[ok], cr[ok], area[ok]
            nrm = cr / (2 * area[:, None])
            k = np.maximum(1, np.ceil(np.sqrt(area) / step)).astype(int)
            for kk in np.unique(k):
                sel = k == kk
                i, j = np.meshgrid(np.arange(kk), np.arange(kk), indexing="ij"); m = (i + j) < kk
                a_ = (i[m] + 1 / 3) / kk; b_ = (j[m] + 1 / 3) / kk                     # barycentric sub-cell centres
                P = (v0[sel][:, None] + a_[None, :, None] * (v1 - v0)[sel][:, None] + b_[None, :, None] * (v2 - v0)[sel][:, None])
                C.append(P.reshape(-1, 3)); N.append(np.repeat(nrm[sel], len(a_), 0))
                A.append(np.repeat(area[sel] / len(a_), len(a_)))
                K.append(np.full(P.shape[0] * P.shape[1], o.kappa if o.kappa is not None else KAPPA.get(o.radio_material, 0.25)))
        return np.concatenate(C), np.concatenate(N), np.concatenate(A), np.concatenate(K)

    def prop_instance(self, name, pos, yaw):
        """World-space copy of a prop (visual parts + radio mesh) at pos (x, y), yaw [rad]."""
        p = self.props[name]; R = _yaw(math.degrees(yaw)); t = np.array([pos[0], pos[1], 0.0])
        parts = [VisualPart(vp.V @ R.T + t, vp.F, vp.uv, vp.texture, vp.normal, vp.rough_tex, vp.color, vp.roughness, vp.metallic, vp.smooth, vp.emissive)
                 for vp in p.visual]
        return parts, p.radio_V @ R.T + t, p.radio_F

    def planes(self, names):
        """Inner face of the named boxes (the face whose normal points to the room centre): list of (name, point, normal)."""
        allb = [o.bounds for o in self.objects if o.bounds is not None and o.kind in ("box", "wall")]
        lo = np.min([b[0] for b in allb], 0); hi = np.max([b[1] for b in allb], 0); centre = 0.5 * (lo + hi)
        out = []
        for o in self.objects:
            if o.name not in names or o.bounds is None: continue
            blo, bhi = np.array(o.bounds[0]), np.array(o.bounds[1]); best = None
            for ax in range(3):
                for val, sgn in ((blo[ax], -1.0), (bhi[ax], 1.0)):
                    n = np.zeros(3); n[ax] = sgn
                    p = 0.5 * (blo + bhi); p[ax] = val
                    area = np.prod(np.delete(bhi - blo, ax))
                    if (centre - p) @ n > 0 and (best is None or area > best[0]):
                        best = (area, p, n)
            if best: out.append((o.name, best[1], best[2]))
        return out

    def footprint(self):
        """Top-view rectangles for plots: name -> (lo, hi, material)."""
        return {o.name: {"lo": list(map(float, o.bounds[0])), "hi": list(map(float, o.bounds[1])), "material": o.radio_material}
                for o in self.objects if o.bounds is not None}
