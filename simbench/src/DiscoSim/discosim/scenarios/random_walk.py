"""Random-walk scenarios for dataset capture: the person walks from a random start to K random positions in the current
environment. Positions and the straight paths between them keep `margin` metres from every obstacle (walls incl. their
door leaves, boxes, cabinets, furniture models) and stay inside the walk area, so the person walks through door openings
but never through furniture or walls.

    python -m discosim.scenarios.random_walk --clips 20 --waypoints 4 --seed 0          # record a dataset (headless)
    python -m discosim.scenarios.random_walk --clips 1 --dry-run                          # only print the scenarios"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np


def obstacles(env, margin=0.35):
    """2D obstacles as oriented rectangles (centre xy, half sizes + margin, yaw) from the occluder slabs and furniture."""
    out = []
    for name, c, size, yaw, mat in env.occluders():
        if size[2] < 0.05 or (c[2] - size[2] / 2) > 1.6: continue                 # thin decals / things above head height
        out.append((name, np.asarray(c[:2], float), np.asarray(size[:2], float) / 2 + margin, math.radians(yaw)))
    for o in env.objects:
        if o.kind == "model" and o.bounds is not None and not o.occ:                # furniture: footprint box
            lo, hi = np.array(o.bounds[0]), np.array(o.bounds[1])
            if hi[2] - lo[2] < 0.05: continue
            out.append((o.name, (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2 + margin, 0.0))
    return out


def blocked(pts, obs):
    """Boolean per point (N, 2): inside any obstacle rectangle."""
    pts = np.atleast_2d(pts); hit = np.zeros(len(pts), bool)
    for _, c, h, yaw in obs:
        d = pts - c; ca, sa = math.cos(yaw), math.sin(yaw)
        u = d[:, 0] * ca + d[:, 1] * sa; v = -d[:, 0] * sa + d[:, 1] * ca
        hit |= (np.abs(u) <= h[0]) & (np.abs(v) <= h[1])
    return hit


def path_free(a, b, obs, step=0.05, floor=None):
    """Segment clear of obstacles (and, with floor(pts) -> bool array, entirely on the walkable floor)."""
    n = max(2, int(np.linalg.norm(np.subtract(b, a)) / step) + 1); P = np.linspace(a, b, n)
    return not blocked(P, obs).any() and (floor is None or bool(floor(P).all()))


def door_passages(env, depth=0.9):
    """For every door in every wall: the two points `depth` m in front of / behind the opening centre
    (0.9 m: beyond the tip of an open 0.9 m leaf, so a passage point is reachable from the side)."""
    from discosim.env.editing import walls
    from discosim.env.geometry import wall_frame
    out = []
    for name, w, _ in walls(env.spec):
        s, e, L, yaw = wall_frame(w)
        if L < 1e-6: continue
        u = (e - s) / L; nrm = np.array([-u[1], u[0]])
        for d in w.get("doors", []):
            c = s + u * d["offset"]; out.append((name, c - nrm * depth, c + nrm * depth))
    return out


def route(a, b, obs, passages, max_doors=2, floor=None, vias=None, n_via=40):
    """Path a -> b: straight, else around furniture through one via point (free floor grid `vias`), else through up to
    `max_doors` door passages (each room leg again straight or with one via). -> list of points after a (ending in b) or None."""
    def free(p, q): return path_free(p, q, obs, floor=floor)
    def reach(p, q):
        if free(p, q): return [q]
        if vias is not None and len(vias):
            d = np.linalg.norm(vias - p, axis=1) + np.linalg.norm(vias - q, axis=1)
            for i in np.argsort(d)[:n_via]:
                if free(p, vias[i]) and free(vias[i], q): return [vias[i], q]
        return None
    r = reach(a, b)
    if r is not None: return r
    frontier = [(a, [])]
    for _ in range(max_doors):
        nxt = []
        for p, via in frontier:
            for _, p1, p2 in passages:
                for q1, q2 in ((p1, p2), (p2, p1)):
                    if any(np.allclose(q1, v) for v in via) or not free(q1, q2): continue
                    leg = reach(p, q1)
                    if leg is None: continue
                    pts = via + leg + [q2]; end = reach(q2, b)
                    if end is not None: return pts + end
                    nxt.append((q2, pts))
        frontier = nxt
    return None


def free_grid(env, obs, margin=0.35, step=0.5):
    """Detour candidates for route(): grid points on the walkable floor, clear of obstacles."""
    lo, hi = env.walk_bounds()
    X, Y = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    P = np.c_[X.ravel(), Y.ravel()]
    return P[~blocked(P, obs) & env.on_floor(P, margin)]


class Planner:
    """Collision-free legs for hand-made scenarios (the character has no physics: it follows its path exactly).
    route(a, b): points to walk through (around furniture, through doors), None if b cannot be reached.
    free(p): p, or the nearest free floor point if p is inside furniture / a wall / off the floor."""
    def __init__(self, env, margin=0.3):
        self.env = env; self.obs = obstacles(env, margin); self.passages = door_passages(env); self.margin = margin
        self.vias = free_grid(env, self.obs, margin, step=0.25)
        self.floor = (lambda P: env.on_floor(P, 0.1)) if len(env.walk_regions()) > 1 else None

    def is_free(self, p):
        p = np.asarray(p, float)[:2]
        return not blocked(p, self.obs)[0] and (self.floor is None or bool(self.floor(p)[0]))

    def free(self, p):
        p = np.asarray(p, float)[:2]
        if self.is_free(p) or not len(self.vias): return p
        return self.vias[int(np.argmin(np.linalg.norm(self.vias - p, axis=1)))]

    def route(self, a, b, max_doors=3):
        return route(np.asarray(a, float)[:2], np.asarray(b, float)[:2], self.obs, self.passages, max_doors=max_doors,
                     floor=self.floor, vias=self.vias, n_via=200)


def random_walk_spec(env, rng, waypoints=4, margin=0.35, min_leg=1.0, max_leg=None, tries=4000, radar_xy=(0.0, 0.0), gait="walk_slow"):
    """-> scenario spec {start, steps: [{action: walk, target}], pad_end_s} or raises RuntimeError if the room is too full."""
    lo, hi = env.walk_bounds()                                           # room walk area + floor areas
    obs = obstacles(env, margin); passages = door_passages(env)
    floor = (lambda P: env.on_floor(P, 0.15)) if len(env.walk_regions()) > 1 else None
    vias = free_grid(env, obs, margin)
    def sample():
        for _ in range(tries):
            p = lo + rng.random(2) * (hi - lo)
            if not blocked(p, obs)[0] and (floor is None or env.on_floor(p, margin)[0]): return p
        raise RuntimeError("no free position in the walk area")
    start = sample(); pts = [start]
    for _ in range(waypoints):
        for _ in range(tries):
            q = sample(); L = np.linalg.norm(q - pts[-1])
            if L < min_leg or (max_leg is not None and L > max_leg): continue
            r = route(pts[-1], q, obs, passages, floor=floor, vias=vias)   # straight, around furniture, or through doors
            if r is not None: pts += r; break
        else:
            raise RuntimeError(f"could not find waypoint {len(pts)} (room too cluttered for margin {margin} m?)")
    head = math.degrees(math.atan2(*(pts[1] - pts[0])[::-1]))
    return {"start": {"pos": [round(float(start[0]), 3), round(float(start[1]), 3)], "heading_deg": round(head, 1)},
            "steps": [{"action": gait, "target": [round(float(p[0]), 3), round(float(p[1]), 3)]} for p in pts[1:]],
            "pad_end_s": 0.5}


def check_trajectory(engine, margin=0.15, dt=0.1):
    """Pelvis xy along the scenario vs obstacles (smaller margin: the mocap swing is wider than the planned line)."""
    obs = obstacles(engine.env, margin); hips = engine.avatar.index["Hips"]; T = np.arange(0, engine.duration, dt)
    P = np.array([engine.avatar.pose_source(engine.source, t)[1][hips][:2] for t in T])
    bad = blocked(P, obs); out = ~engine.env.on_floor(P, -0.3)
    return {"samples": len(T), "in_obstacle": int(bad.sum()), "outside_walk_area": int(out.sum()), "path_m": float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))}


def main():
    ap = argparse.ArgumentParser(description="Random-walk dataset capture (headless)")
    ap.add_argument("--config", default=None, help="simulation config (default configs/simulation_config.yaml)")
    ap.add_argument("--clips", type=int, default=10); ap.add_argument("--waypoints", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--margin", type=float, default=0.35)
    ap.add_argument("--out", default=None, help="output folder (default <out_root>/random_walk)")
    ap.add_argument("--modalities", default="rgb,depth,thermal", help="optical modalities to record ('' = radar only)")
    ap.add_argument("--no-hdf5", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gait", default="walk_slow", choices=["walk_slow", "walk", "jog"])
    a = ap.parse_args()
    from discosim import CONFIGS, resolve
    from discosim.core.config import SimConfig
    from discosim.engine import SimEngine
    cfg = SimConfig.load(a.config or CONFIGS / "simulation_config.yaml"); eng = SimEngine(cfg)
    out = Path(a.out) if a.out else resolve(cfg.out_root) / "random_walk"
    mods = [m for m in a.modalities.split(",") if m]; rng = np.random.default_rng(a.seed)
    idx0 = 0
    while (out / "meta" / f"{idx0:02d}.json").exists(): idx0 += 1
    print(f"random walk dataset: {a.clips} clips x {a.waypoints} waypoints, seed {a.seed}, environment '{eng.env.name}', "
          f"radars {[r.name for r in cfg.radars]}, modalities {mods or 'radar only'} -> {out} (from #{idx0:02d})", flush=True)
    log = []
    for k in range(a.clips):
        spec = random_walk_spec(eng.env, rng, a.waypoints, a.margin, radar_xy=cfg.radars[0].position[:2], gait=a.gait)
        eng.set_scenario(spec); chk = check_trajectory(eng)
        line = f"clip {k + 1}/{a.clips}: {eng.duration:.1f} s, path {chk['path_m']:.1f} m, start {spec['start']['pos']} -> " + \
               " -> ".join(str(s["target"]) for s in spec["steps"]) + f" | pelvis in obstacle {chk['in_obstacle']}/{chk['samples']}"
        if a.dry_run: print(line, flush=True); continue
        t0 = time.time()
        o, stem = eng.record(out, idx0 + k, label=a.gait, camera=bool(mods), modalities=mods, hdf5=not a.no_hdf5)
        print(line + f" | recorded #{stem} in {time.time() - t0:.1f} s", flush=True)
        log.append({"index": idx0 + k, "seed": a.seed, "scenario": spec, "check": chk, "duration_s": eng.duration})
    if log:
        (out / "random_walk_log.json").write_text(json.dumps({"config": str(a.config or "configs/simulation_config.yaml"),
                                                              "environment": eng.env.name, "clips": log}, indent=1))
        print(f"done: {len(log)} clips in {out}", flush=True)


if __name__ == "__main__":
    main()
