"""Raum 241 sample: three rooms (x 0..RW) stacked along y + a hallway (x RW..RW+HALL) along the full length, a door from each
room into the hallway (middle of the room), an entrance in the bottom room's outer wall. Furniture against the walls so the
middle of every room is free for walking. Run:  python discosim/env/specs/builders/build_raum241_sample.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from discosim.env import editing as ed

RW, HALL, H = 6.0, 1.5, 4.0                        # room width (x), hallway width, wall height [m]
DEPTH = {"bottom": 5.0, "main": 7.0, "top": 5.0}   # room depth along y [m]; main: radar range 4.8 m covers ~5 m in front of the desk
y0 = {"bottom": 0.0}; y0["main"] = DEPTH["bottom"]; y0["top"] = y0["main"] + DEPTH["main"]; L = y0["top"] + DEPTH["top"]
mid = {r: y0[r] + DEPTH[r] / 2 for r in DEPTH}; cx = RW / 2
T_IN = 0.12                                        # inner wall thickness

PLASTER = {"texture": "painted_plaster_wall", "tile_m": 2.5, "roughness": 0.9, "tint": [0.97, 0.97, 0.96]}
wall_vis = lambda radio, hide=False: {"radio": radio, **({"hide_in_3d": True} if hide else {}), "visual": dict(PLASTER)}
spec = {
    "name": "raum241_sample",
    "description": f"Raum 241 sample: {RW + HALL:g} x {L:g} m, {H:g} m high. Three {RW:g} m wide rooms along y: bottom y 0..{y0['main']:g} "
                   f"(table + chair at the outer wall), main y {y0['main']:g}..{y0['top']:g} (table sensor assembly at the partition wall, "
                   f"avatar start, chair), top y {y0['top']:g}..{L:g} (table + chair at the outer wall); a cupboard in every room; hallway "
                   f"x {RW:g}..{RW + HALL:g}. Each room has a 0.9 m door into the hallway (x = {RW:g}, middle of the room); entrance door "
                   f"in the bottom room's outer wall (y = 0).",
    "walk_area": {"x": [0.3, RW + HALL - 0.3], "y": [0.3, L - 0.3]},
    "room": {"origin": [0.0, 0.0], "size": [RW + HALL, L, H],
             "thickness": {"front": 0.15, "back": 0.15, "left": 0.15, "right": 0.15}, "floor_thickness": 0.2,
             "floor": {"radio": "concrete", "visual": {"texture": "large_grey_tiles", "tile_m": 2.4, "roughness": 0.6, "tint": [1, 1, 1]}},
             "ceiling": {"radio": "ceiling_board", "hide_in_3d": True, "visual": {"color": [0.93, 0.93, 0.92], "roughness": 0.95}},
             "walls": {"front": wall_vis("concrete", True), "back": wall_vis("concrete"), "left": wall_vis("concrete"),
                       "right": wall_vis("concrete", True)}},
    "objects": [], "props": {"chair": {"asset": "SchoolChair_01", "radio": "wood", "role": "sit",
                                         "note": "placed under sit_stand / sit_stretch / stand_up, facing the body"}},
    "lights": [], "ambient": {"top": 1.0, "horizon": 0.82, "bottom": 0.45, "strength": 1.0}}

# inner walls: hallway partition (full length) and the two room partitions
ed.add_wall(spec, [RW, 0.0], [RW, L], height=H, thickness=T_IN, name="hallway_wall")
ed.add_wall(spec, [0.0, y0["main"]], [RW - T_IN / 2, y0["main"]], height=H, thickness=T_IN, name="partition_bottom_main")
ed.add_wall(spec, [0.0, y0["top"]], [RW - T_IN / 2, y0["top"]], height=H, thickness=T_IN, name="partition_main_top")
for r in ("bottom", "main", "top"):      # open 90 deg, swinging into the room (swing 1): the hallway stays clear
    d = ed.add_door(spec, "hallway_wall", mid[r], width=0.9, height=2.1, open_deg=90.0, hinge="start", swing=1); d["name"] = f"door_{r}_room"
d = ed.add_door(spec, "wall_right", RW - 0.6 + 0.15, width=0.9, height=2.1, open_deg=0.0); d["name"] = "door_entrance"   # wall_right = y 0 side

face = lambda r: y0[r] + T_IN / 2 if r != "bottom" else 0.0          # inner face of a room's lower wall
top_face = lambda r: y0[r] + DEPTH[r] - (T_IN / 2 if r != "top" else 0.0)
cup = lambda name, c: {"name": name, "type": "box", "lo": [c[0] - 0.3, c[1] - 0.6, 0.0], "hi": [c[0] + 0.3, c[1] + 0.6, 2.5], "radio": "wood",
                       "visual": {"color": [0.94, 0.94, 0.93], "roughness": 0.4}, "note": f"cupboard 0.6 x 1.2 x 2.5 m at ({c[0]:g}, {c[1]:g})"}
desk_y = face("main") + 0.45 + 0.04                                   # metal_office_desk: 1.9 x 0.9 m footprint
spec["objects"] += [
    # main room: sensor desk against the lower partition, chair (sit target) facing the sensors, cupboard by the hallway wall
    {"name": "main_table_sensor_assembly", "type": "model", "asset": "metal_office_desk", "position": [cx, round(desk_y, 3)], "yaw_deg": 0,
     "target_height_m": 0.75, "radio": "metal", "note": "against the partition wall; radars + camera on its +y edge facing the room"},
    {"name": "main_chair", "type": "model", "asset": "SchoolChair_01", "position": [cx, round(desk_y + 0.45 + 3.2, 3)], "yaw_deg": 270,
     "target_height_m": 0.85, "radio": "wood"},
    cup("cupboard_main_room", (RW - 0.7, top_face("main") - 0.75)),
    # bottom room: table + chair at the outer wall (y = 0), cupboard at the outer wall x = 0
    {"name": "bottom_table", "type": "model", "asset": "small_wooden_table_01", "position": [1.5, 0.38], "yaw_deg": 0,
     "target_height_m": 0.75, "radio": "wood"},
    {"name": "bottom_chair", "type": "model", "asset": "SchoolChair_01", "position": [1.5, 1.05], "yaw_deg": 270, "target_height_m": 0.85, "radio": "wood"},
    cup("cupboard_bottom_room", (0.36, top_face("bottom") - 0.75)),
    # top room: table + chair at the outer wall (y = L), cupboard by the hallway wall
    {"name": "top_table", "type": "model", "asset": "small_wooden_table_01", "position": [1.5, L - 0.38], "yaw_deg": 0,
     "target_height_m": 0.75, "radio": "wood"},
    {"name": "top_chair", "type": "model", "asset": "SchoolChair_01", "position": [1.5, L - 1.05], "yaw_deg": 90, "target_height_m": 0.85, "radio": "wood"},
    cup("cupboard_top_room", (RW - 0.7, L - 0.8)),
]
panels = [[cx, mid[r]] for r in ("bottom", "main", "top")] + [[RW + HALL / 2, L * 0.25], [RW + HALL / 2, L * 0.75]]
spec["objects"].append({"name": "ceiling_lights", "type": "light_panels", "size": [1.2, 0.6], "z": H - 0.005, "radio": None,
                        "positions": panels, "hide_in_3d": True})
spec["lights"] = [[x, y, H - 0.1] for x, y in panels]
out = Path(__file__).resolve().parents[1] / "raum241_sample.json"
json.dump(spec, open(out, "w"), indent=1)
print(f"written: {out.name}, {len(spec['objects'])} objects; rooms {RW:g} x {DEPTH}, hallway {HALL:g} m; desk y {desk_y:.2f}, "
      f"sensor edge y {desk_y + 0.45:.2f}, main chair y {desk_y + 0.45 + 3.2:.2f}, building {RW + HALL:g} x {L:g} m")
