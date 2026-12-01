"""Scene editing on the environment spec (pure dict operations, no GUI): frames (center / yaw / size) of any object,
spawning boxes, wall segments, doors, furniture and imported meshes, delete / duplicate, room resize, undo history.
The GUI (gizmo, inspector, menus) only calls these; Environment.apply(spec) rebuilds what changed."""
from __future__ import annotations
import copy, json, math, shutil
from pathlib import Path
import numpy as np

from discosim.env import geometry as geo

FURNITURE = {   # Poly Haven CC0 models (fetched on first use) with a sensible height and radio material
    "desk": {"asset": "metal_office_desk", "radio": "metal"},
    "chair": {"asset": "SchoolChair_01", "radio": "wood"},
    "shelf": {"asset": "steel_frame_shelves_01", "radio": "metal", "target_height_m": 1.9},
    "table": {"asset": "small_wooden_table_01", "radio": "wood", "target_height_m": 0.72},
    "couch": {"asset": "assets/props/couch_3seat.glb", "radio": "wood"},     # procedural 3-seater (tools/make_couch.py)
}
LOCKED = ("light_panels",)


def unique_name(spec, base):
    names = {o["name"] for o in spec.get("objects", [])} | {"floor", "ceiling", *(f"wall_{s}" for s in geo.ROOM_SIDES)}
    if base not in names: return base
    k = 2
    while f"{base}_{k}" in names: k += 1
    return f"{base}_{k}"


def find(spec, name):
    """-> (object spec, where) ; where = 'objects' or a room side / 'floor' / 'ceiling'."""
    for o in spec.get("objects", []):
        if o["name"] == name: return o, "objects"
    if spec.get("room"):
        for o in geo.room_objects(spec["room"]):
            if o["name"] == name: return o, o["_room"]
    return None, None


def editable(spec, name):
    """The dict to change for properties of `name` (object spec, or the room's floor / ceiling / wall entry)."""
    o, where = find(spec, name)
    if where == "objects": return o
    if where in ("floor", "ceiling"): return spec["room"].setdefault(where, {})
    if where in geo.ROOM_SIDES: return spec["room"].setdefault("walls", {}).setdefault(where, {})
    raise KeyError(name)


# ------------------------------------------------------------------ frames
def frame(o, env_obj=None):
    """Editable frame of an object spec: {center [x,y,z], yaw, size [sx,sy,sz], can_yaw, can_scale, can_move}.
    For models the size comes from the built object (env_obj) in its own yaw frame."""
    t = o["type"]
    if t == "box" or t == "cabinet_row":
        if "size" in o: c, sz, yaw = np.array(o["center"], float), np.array(o["size"], float), float(o.get("yaw_deg", 0))
        else:
            lo, hi = np.array(o["lo"], float), np.array(o["hi"], float); c, sz, yaw = (lo + hi) / 2, hi - lo, 0.0
        return {"center": c, "yaw": yaw, "size": sz, "can_yaw": t == "box" and not o.get("_room"), "can_scale": True,
                "can_move": not o.get("_room")}
    if t == "wall":
        s, e, L, yaw = geo.wall_frame(o); h = float(o.get("height", 2.5)); z0 = float(o.get("z0", 0.0))
        c = np.r_[(s + e) / 2, z0 + h / 2]
        return {"center": c, "yaw": yaw, "size": np.array([L, float(o.get("thickness", 0.15)), h]), "can_yaw": not o.get("_room"),
                "can_scale": not o.get("_room"), "can_move": not o.get("_room")}
    if t in ("model", "mesh"):
        yaw = float(o.get("yaw_deg", 0)); pos = o.get("position", [0, 0]); z = float(o.get("z", 0.0))
        if env_obj is not None and env_obj.radio_V is not None:
            V = (env_obj.radio_V - [pos[0], pos[1], z]) @ geo.yaw_matrix(yaw)        # back to the model frame
            sz = V.max(0) - V.min(0)
        else:
            sz = np.array([1.0, 1.0, 1.0])
        return {"center": np.array([pos[0], pos[1], z + sz[2] / 2]), "yaw": yaw, "size": sz, "can_yaw": True, "can_scale": True,
                "can_move": True}
    return {"center": np.zeros(3), "yaw": 0.0, "size": np.ones(3), "can_yaw": False, "can_scale": False, "can_move": False}


def set_frame(o, center, yaw, size, old=None):
    """Write a new frame into the object spec (in place). `old` = frame() before the edit (needed for model scaling)."""
    c = np.asarray(center, float); sz = np.maximum(np.asarray(size, float), 0.01); t = o["type"]
    if t in ("box", "cabinet_row"):
        if t == "box" and abs(yaw) > 1e-6:
            o.pop("lo", None); o.pop("hi", None); o["center"] = r(c); o["size"] = r(sz); o["yaw_deg"] = round(float(yaw), 3)
        else:
            for k in ("center", "size", "yaw_deg"): o.pop(k, None)
            o["lo"] = r(c - sz / 2); o["hi"] = r(c + sz / 2)
    elif t == "wall":
        u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        old_L = float(np.linalg.norm(np.subtract(o["end"], o["start"])))
        o["start"] = r(c[:2] - u * sz[0] / 2); o["end"] = r(c[:2] + u * sz[0] / 2)
        o["thickness"] = round(float(sz[1]), 4); o["height"] = round(float(sz[2]), 4); o["z0"] = round(float(c[2] - sz[2] / 2), 4)
        if not o["z0"]: o.pop("z0")
        if old_L > 1e-6 and abs(sz[0] - old_L) > 1e-6:                  # keep doors where they were (clip to the wall)
            for d in o.get("doors", []): d["offset"] = round(float(np.clip(d["offset"] * 1.0, d.get("width", 0.9) / 2, sz[0] - d.get("width", 0.9) / 2)), 4)
    elif t in ("model", "mesh"):
        o["position"] = r(c[:2]); o["yaw_deg"] = round(float(yaw), 3)
        osz = np.asarray(old["size"] if old else sz, float)
        o["z"] = round(float(c[2] - sz[2] / 2), 4)
        if abs(o["z"]) < 1e-4: o.pop("z")
        f = sz / np.maximum(osz, 1e-6)
        if np.allclose(f, 1.0, atol=1e-4): return o
        prev = np.asarray(o.get("scale_xyz", [1.0, 1.0, 1.0]), float)
        if np.allclose(f, f[0], atol=1e-3):                              # uniform: keep the model's own height parameter
            if o.get("target_height_m"): o["target_height_m"] = round(float(o["target_height_m"] * f[0]), 4)
            else: o["scale"] = round(float(o.get("scale", 1.0) * f[0]), 5)
        else:
            o["scale_xyz"] = r(prev * f)
    return o


def r(a, n=4):
    return [round(float(x), n) for x in a]


# ------------------------------------------------------------------ spawning / deleting
def add_box(spec, at, size=(0.6, 0.6, 0.75), radio="wood", name="box"):
    o = {"name": unique_name(spec, name), "type": "box", "lo": r([at[0] - size[0] / 2, at[1] - size[1] / 2, 0.0]),
         "hi": r([at[0] + size[0] / 2, at[1] + size[1] / 2, size[2]]), "radio": radio,
         "visual": {"color": [0.72, 0.62, 0.5] if radio == "wood" else [0.8, 0.8, 0.8], "roughness": 0.6}}
    spec.setdefault("objects", []).append(o); return o


def add_floor(spec, at, size=(2.0, 2.0), thickness=0.2, radio="concrete", name="floor_area"):
    """Walkable floor slab (corridor behind a door, a platform, a rug zone): top 4 mm above z = 0 so it never z-fights
    the room floor, not an occluder (radar and random walks ignore it). Resize with the object gizmo / inspector."""
    room_fl = (spec.get("room") or {}).get("floor", {})
    vis = copy.deepcopy(room_fl.get("visual") or {"texture": "large_grey_tiles", "tile_m": 2.4, "roughness": 0.6})
    o = {"name": unique_name(spec, name), "type": "box", "lo": r([at[0] - size[0] / 2, at[1] - size[1] / 2, -thickness]),
         "hi": r([at[0] + size[0] / 2, at[1] + size[1] / 2, 0.004]), "radio": room_fl.get("radio", radio), "occlude": False,
         "visual": vis}
    spec.setdefault("objects", []).append(o); return o


def add_wall(spec, start, end, height=None, thickness=0.12, radio="plasterboard", name="wall"):
    H = height or (spec.get("room", {}).get("size", [0, 0, 2.6])[2])
    o = {"name": unique_name(spec, name), "type": "wall", "start": r(start[:2]), "end": r(end[:2]), "height": H, "thickness": thickness,
         "radio": radio, "visual": {"texture": "painted_plaster_wall", "tile_m": 2.5, "roughness": 0.9, "tint": [0.95, 0.95, 0.93]}}
    spec.setdefault("objects", []).append(o); return o


def add_furniture(spec, kind, at, yaw_deg=0.0):
    f = FURNITURE[kind]
    o = {"name": unique_name(spec, kind), "type": "model", **copy.deepcopy(f), "position": r(at[:2]), "yaw_deg": yaw_deg}
    spec.setdefault("objects", []).append(o); return o


def add_mesh(spec, file, at, yaw_deg=0.0, target_height_m=None, radio="wood", copy_to=None):
    """Imported model (.glb / .gltf / .obj / .stl / .ply). copy_to: folder inside the repo the file is copied to (portable spec)."""
    src = Path(file)
    if copy_to:
        dst = Path(copy_to) / src.name; dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve(): shutil.copy2(src, dst)
        for side in src.parent.glob(src.stem + ".bin"): shutil.copy2(side, dst.parent / side.name)   # gltf buffers
        file = dst
    o = {"name": unique_name(spec, src.stem.lower().replace(" ", "_")), "type": "mesh", "file": str(file).replace("\\", "/"),
         "position": r(at[:2]), "yaw_deg": yaw_deg, "radio": radio}
    if target_height_m: o["target_height_m"] = target_height_m
    spec.setdefault("objects", []).append(o); return o


def walls(spec):
    """All wall segments (room walls + free walls): [(name, spec, where)]."""
    out = [(o["name"], o, o["_room"]) for o in (geo.room_objects(spec["room"]) if spec.get("room") else []) if o["type"] == "wall"]
    return out + [(o["name"], o, "objects") for o in spec.get("objects", []) if o["type"] == "wall"]


def nearest_wall(spec, p):
    """-> (name, offset along the wall [m from start], distance [m]) of the wall closest to point p (x, y)."""
    best = None; p = np.asarray(p[:2], float)
    for name, w, _ in walls(spec):
        s, e, L, yaw = geo.wall_frame(w)
        if L < 1e-6: continue
        u = (e - s) / L; t = float(np.clip((p - s) @ u, 0, L)); d = float(np.linalg.norm(s + u * t - p))
        if best is None or d < best[2]: best = (name, t, d)
    return best


def add_door(spec, wall_name, offset, width=0.9, height=2.05, open_deg=0.0, hinge="start", swing=1):
    o, where = find(spec, wall_name)
    if o is None or o["type"] != "wall": raise ValueError(f"'{wall_name}' is not a wall")
    s, e, L, _ = geo.wall_frame(o)
    if L < width + 0.05: raise ValueError(f"wall {wall_name} ({L:.2f} m) is too short for a {width:.2f} m door")
    d = {"offset": round(float(np.clip(offset, width / 2 + 0.02, L - width / 2 - 0.02)), 4), "width": width, "height": height,
         "open_deg": open_deg, "hinge": hinge, "swing": swing}
    target = o if where == "objects" else spec["room"].setdefault("walls", {}).setdefault(where, {})
    target.setdefault("doors", []).append(d); return d


def doors_of(spec, wall_name):
    o, where = find(spec, wall_name)
    if o is None: return None
    return o.setdefault("doors", []) if where == "objects" else spec["room"].setdefault("walls", {}).setdefault(where, {}).setdefault("doors", [])


def delete(spec, name):
    """Delete an object; a room wall (wall_front / back / left / right) is removed from the room (opens that side,
    e.g. to join an extension built from floor areas and free walls). Floor / ceiling stay."""
    o, where = find(spec, name)
    if where in geo.ROOM_SIDES:
        spec["room"].setdefault("walls", {}).setdefault(where, {})["removed"] = True; return True
    n = len(spec.get("objects", [])); spec["objects"] = [o for o in spec.get("objects", []) if o["name"] != name]
    return len(spec["objects"]) < n


def removed_room_walls(spec):
    return [s for s, w in ((spec.get("room") or {}).get("walls") or {}).items() if w.get("removed")]


def restore_room_walls(spec):
    for w in ((spec.get("room") or {}).get("walls") or {}).values(): w.pop("removed", None)


def translate(o, dx, dy):
    """Move an object spec in xy (in place)."""
    for k in ("start", "end", "position"):
        if k in o: o[k] = r([o[k][0] + dx, o[k][1] + dy])
    if "center" in o: o["center"] = r([o["center"][0] + dx, o["center"][1] + dy, o["center"][2]])
    if "lo" in o: o["lo"] = r([o["lo"][0] + dx, o["lo"][1] + dy, o["lo"][2]]); o["hi"] = r([o["hi"][0] + dx, o["hi"][1] + dy, o["hi"][2]])
    return o


def anchor(o):
    """xy point of an object spec that paste places at the cursor."""
    if "center" in o: return np.array(o["center"][:2], float)
    if "lo" in o: return (np.array(o["lo"][:2], float) + np.array(o["hi"][:2], float)) / 2
    if "position" in o: return np.array(o["position"][:2], float)
    if "start" in o: return (np.array(o["start"][:2], float) + np.array(o["end"][:2], float)) / 2
    return np.zeros(2)


def copyable(spec, name):
    """Deep copy of an object spec for the clipboard (None for room parts: floor / ceiling / room walls)."""
    o, where = find(spec, name)
    return copy.deepcopy(o) if o is not None and where == "objects" and o.get("type") not in LOCKED else None


def paste(spec, clip, at=None, offset=(0.4, 0.4)):
    """Insert a clipboard object: centred at `at` (xy) or shifted by `offset` from where it was copied. -> new spec."""
    c = copy.deepcopy(clip); base = c["name"].rsplit("_", 1)
    c["name"] = unique_name(spec, base[0] if len(base) == 2 and base[1].isdigit() else c["name"])
    d = (np.asarray(at[:2], float) - anchor(c)) if at is not None else np.asarray(offset, float)
    translate(c, float(d[0]), float(d[1])); spec.setdefault("objects", []).append(c); return c


def duplicate(spec, name, offset=(0.4, 0.4)):
    clip = copyable(spec, name)
    return paste(spec, clip, offset=offset) if clip is not None else None


def set_room_size(spec, L, W, H):
    """Resize the room keeping its origin (front-right inner corner): sensors, avatar and objects keep their coordinates.
    The walk area grows / shrinks with walls it was touching; doors stay where they are (clipped to the new walls)."""
    room = spec["room"]; lo0, hi0 = geo.room_inner(room)
    room["size"] = [round(float(L), 4), round(float(W), 4), round(float(H), 4)]
    lo1, hi1 = geo.room_inner(room); wa = spec.get("walk_area")
    if wa:
        def follow(v, old, new): return float(v + (new - old) if abs(v - old) < 0.6 else min(v, new - 0.15) if new < old else v)
        wa["x"] = [wa["x"][0], round(follow(wa["x"][1], hi0[0], hi1[0]), 3)]
        wa["y"] = [wa["y"][0], round(follow(wa["y"][1], hi0[1], hi1[1]), 3)]
    for side, w in room.get("walls", {}).items():
        Lw = (room["size"][1] if side in ("front", "back") else room["size"][0]) + 0.3
        for d in w.get("doors", []): d["offset"] = round(float(np.clip(d["offset"], d.get("width", 0.9) / 2, Lw - d.get("width", 0.9) / 2)), 4)
    return room


class History:
    """Undo / redo over spec snapshots."""
    def __init__(self, limit=100): self.undo_stack, self.redo_stack, self.limit = [], [], limit
    def push(self, spec, label=""):
        self.undo_stack.append((json.dumps(spec), label)); self.undo_stack = self.undo_stack[-self.limit:]; self.redo_stack.clear()
    def undo(self, current):
        if not self.undo_stack: return None, None
        s, label = self.undo_stack.pop(); self.redo_stack.append((json.dumps(current), label)); return json.loads(s), label
    def redo(self, current):
        if not self.redo_stack: return None, None
        s, label = self.redo_stack.pop(); self.undo_stack.append((json.dumps(current), label)); return json.loads(s), label
