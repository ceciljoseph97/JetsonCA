"""Two more rooms for the simulated HAR set (camera variety for room-disjoint tests): env specs har_room_a / har_room_b
(discosim/env/specs/) and their configs (configs/har_room_a.yaml / har_room_b.yaml), derived from the lab room so the
sensor rig keeps its pose (desk at x ~ 0 looking +x): other size, wall / floor textures and tints, furniture, lights,
ambient. Furniture stands along the walls, outside the area where the person acts (2-4.2 m in front of the rig, +-22 deg).

    python -m discosim.tools.make_har_rooms            # writes / overwrites the 2 specs + 2 configs
  har_room_a  small office 5.4 x 4.6 x 2.8 m, painted concrete floor, warm walls, couch, shelf, side table, dimmer light
  har_room_b  large room 8.5 x 6.8 x 3.2 m, dark tiles, cool walls, cabinet row, desk + chair, shelves, brighter light"""
from __future__ import annotations
import copy, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _walls(spec, tint, texture="painted_plaster_wall"):
    for w in spec["room"]["walls"].values():
        w["visual"] = {**w.get("visual", {}), "texture": texture, "tint": tint}


def _lights(spec, xs, ys, z):
    pos = [[x, y] for x in xs for y in ys]
    for o in spec["objects"]:
        if o["type"] == "light_panels": o["positions"] = pos; o["z"] = round(z - 0.005, 3)
    spec["lights"] = [[x, y, round(z - 0.1, 2)] for x, y in pos]


def room(base, name, desc, origin, size, floor, floor_tint, wall_tint, objects, lights, ambient):
    s = copy.deepcopy(base); s["name"] = name; s["description"] = desc
    s["room"]["origin"] = origin; s["room"]["size"] = size
    s["room"]["floor"]["visual"] = {**s["room"]["floor"]["visual"], "texture": floor, "tint": floor_tint}
    _walls(s, wall_tint)
    L, W = size[0], size[1]
    s["walk_area"] = {"x": [-0.3, round(origin[0] + L - 0.4, 2)], "y": [round(origin[1] + 0.4, 2), round(origin[1] + W - 0.4, 2)]}
    keep = [o for o in s["objects"] if o["name"] in ("sensor_table", "ceiling_lights")]
    s["objects"] = keep + objects
    _lights(s, *lights); s["ambient"] = {**s.get("ambient", {}), **ambient}
    return s


def main():
    base = json.loads((ROOT / "discosim/env/specs/lab_room.json").read_text())
    A = room(base, "har_room_a", "HAR variety room A: small office, couch and shelf along the walls (tools/make_har_rooms.py)",
             [-0.45, -2.3], [5.4, 4.6, 2.8], "concrete_floor_painted", [0.92, 0.9, 0.86], [0.93, 0.86, 0.76],
             [{"name": "couch", "type": "model", "asset": "assets/props/couch_3seat.glb", "radio": "wood", "position": [2.6, -1.8], "yaw_deg": 0},
              {"name": "shelf", "type": "model", "asset": "steel_frame_shelves_01", "radio": "metal", "target_height_m": 1.9, "position": [4.6, 1.75], "yaw_deg": 0},
              {"name": "side_table", "type": "model", "asset": "small_wooden_table_01", "radio": "wood", "target_height_m": 0.72, "position": [1.6, 1.85], "yaw_deg": 0}],
             ([1.2, 3.2], [-1.0, 1.0], 2.8), {"strength": 0.8, "horizon": 0.75})
    B = room(base, "har_room_b", "HAR variety room B: large room, cabinet row, desk and shelves along the walls (tools/make_har_rooms.py)",
             [-0.45, -3.4], [8.5, 6.8, 3.2], "large_grey_tiles", [0.62, 0.62, 0.66], [0.8, 0.86, 0.95],
             [{"name": "cupboards", "type": "cabinet_row", "lo": [1.5, -3.4, 0.0], "hi": [6.5, -2.8, 2.1], "radio": "metal", "front": "+y", "door_w": 0.6, "gap": 0.008,
               "visual": {"color": [0.55, 0.6, 0.68], "roughness": 0.35, "metallic": 0.05, "handle_color": [0.6, 0.6, 0.62]}},
              {"name": "desk", "type": "model", "asset": "metal_office_desk", "radio": "metal", "position": [5.6, 2.85], "yaw_deg": 0},
              {"name": "desk_chair", "type": "model", "asset": "SchoolChair_01", "radio": "wood", "position": [5.5, 2.05], "yaw_deg": 90},
              {"name": "shelves", "type": "model", "asset": "steel_frame_shelves_01", "radio": "metal", "target_height_m": 1.9, "position": [7.65, -1.2], "yaw_deg": 90},
              {"name": "table", "type": "model", "asset": "small_wooden_table_01", "radio": "wood", "target_height_m": 0.72, "position": [2.0, 2.9], "yaw_deg": 0}],
             ([1.5, 3.5, 5.5, 7.0], [-1.7, 0.0, 1.7], 3.2), {"strength": 1.15, "horizon": 0.88})
    cfg = (ROOT / "configs/lab_room.yaml").read_text()
    for s in (A, B):
        (ROOT / "discosim/env/specs" / f"{s['name']}.json").write_text(json.dumps(s, indent=1))
        c = cfg.replace("environment: lab_room", f"environment: {s['name']}", 1)
        c = f"# HAR variety room ({s['name']}, tools/make_har_rooms.py): the lab-room rig in another room.\n" + c
        (ROOT / "configs" / f"{s['name']}.yaml").write_text(c)
        print("wrote", s["name"])


if __name__ == "__main__":
    main()
