"""Random-walk scenarios: waypoints and the walked pelvis path stay clear of walls / furniture and inside the walk area,
also after the scene editor adds a wall with a door (the person must use the door)."""
import copy
import numpy as np
from discosim import CONFIGS
from discosim.core.config import SimConfig
from discosim.engine import SimEngine
from discosim.env import editing as ed
from discosim.scenarios.random_walk import random_walk_spec, check_trajectory


def test_random_walk_avoids_obstacles():
    e = SimEngine(SimConfig.load(CONFIGS / "lab_room.yaml")); rng = np.random.default_rng(3); res = []
    for _ in range(4):
        e.set_scenario(random_walk_spec(e.env, rng, 4)); c = check_trajectory(e); res.append(c)
        assert c["in_obstacle"] == 0 and c["outside_walk_area"] == 0, c
    spec = copy.deepcopy(e.env.spec); ed.add_wall(spec, [3.0, -2.95], [3.0, 2.95]); ed.add_door(spec, "wall", 2.95, width=1.0)
    ed.find(spec, "wall")[0]["doors"][0]["open_deg"] = 90; e.set_environment(spec)
    crossed = 0
    for _ in range(4):
        sp = random_walk_spec(e.env, rng, 4); e.set_scenario(sp); c = check_trajectory(e)
        assert c["in_obstacle"] == 0, c
        xs = [sp["start"]["pos"][0]] + [s["target"][0] for s in sp["steps"]]; crossed += sum((a - 3) * (b - 3) < 0 for a, b in zip(xs, xs[1:]))
    assert crossed > 0, "no walk used the door"
    return (f"8 scenarios, 0 pelvis samples in obstacles, mean path {np.mean([r['path_m'] for r in res]):.1f} m; "
            f"with a dividing wall: {crossed} crossings, all through the door")

