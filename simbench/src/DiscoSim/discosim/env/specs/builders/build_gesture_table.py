"""gesture_table: simple 4 x 4 x 2.8 m room for near-field hand gestures. Table 0.6 m deep x 1.2 m wide, top at 0.75 m,
its front edge at x = 0 (the radars sit there on a 12 cm stand, looking along +x); the operator sits at x = 1.0 facing
them, hand zone 20-60 cm in front of the radars (x 0.25-0.65, above the table).
Run:  python discosim/env/specs/builders/build_gesture_table.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

PLASTER = {"texture": "painted_plaster_wall", "tile_m": 2.5, "roughness": 0.9, "tint": [0.97, 0.97, 0.96]}
WOOD = {"color": [0.72, 0.6, 0.46], "roughness": 0.6}
wall = lambda radio, hide=False: {"radio": radio, **({"hide_in_3d": True} if hide else {}), "visual": dict(PLASTER)}
spec = {
    "name": "gesture_table",
    "description": "Gesture table: 4 x 4 x 2.8 m room, table 0.6 x 1.2 m (top 0.75 m), radar stand 12 cm at the table edge x = 0 "
                   "(two BGT60TR13C 18 cm apart, looking +x), seated operator at x = 1.0, hand zone 20-60 cm in front of the radars.",
    "walk_area": {"x": [-0.7, 2.7], "y": [-1.7, 1.7]},
    "room": {"origin": [-1.0, -2.0], "size": [4.0, 4.0, 2.8], "thickness": {"front": 0.15, "back": 0.15, "left": 0.15, "right": 0.15},
             "floor_thickness": 0.2,
             "floor": {"radio": "concrete", "visual": {"texture": "large_grey_tiles", "tile_m": 2.4, "roughness": 0.6, "tint": [1, 1, 1]}},
             "ceiling": {"radio": "ceiling_board", "hide_in_3d": True, "visual": {"color": [0.93, 0.93, 0.92], "roughness": 0.95}},
             "walls": {"front": wall("plasterboard", True), "back": wall("plasterboard"), "left": wall("plasterboard"),
                       "right": wall("plasterboard", True)}},
    "objects": [
        {"name": "table_top", "type": "box", "lo": [0.0, -0.6, 0.71], "hi": [0.6, 0.6, 0.75], "radio": "wood", "visual": dict(WOOD)},
        *[{"name": f"table_leg_{i}", "type": "box", "lo": [x - 0.02, y - 0.02, 0.0], "hi": [x + 0.02, y + 0.02, 0.71], "radio": "wood",
           "visual": dict(WOOD)} for i, (x, y) in enumerate(((0.03, -0.57), (0.57, -0.57), (0.03, 0.57), (0.57, 0.57)))],
        {"name": "radar_stand", "type": "box", "lo": [-0.02, -0.16, 0.75], "hi": [0.08, 0.16, 0.86], "radio": "wood", "occlude": False,
         "visual": {"color": [0.25, 0.25, 0.27], "roughness": 0.5}, "note": "12 cm stand under the two radars (not an occluder: below them)"},
        {"name": "ceiling_lights", "type": "light_panels", "size": [1.2, 0.6], "z": 2.795, "radio": None, "positions": [[0.5, 0.0], [1.8, 0.0]],
         "hide_in_3d": True}],
    "props": {"chair": {"asset": "SchoolChair_01", "radio": "wood", "role": "sit", "note": "placed under the seated operator"}},
    "lights": [[0.5, 0.0, 2.7], [1.8, 0.0, 2.7]], "ambient": {"top": 1.0, "horizon": 0.82, "bottom": 0.45, "strength": 1.0}}
out = Path(__file__).resolve().parents[1] / "gesture_table.json"; json.dump(spec, open(out, "w"), indent=1); print("written:", out.name)
