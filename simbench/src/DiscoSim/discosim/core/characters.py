"""Character registry: one name per body, usable everywhere (config `character: <name>`, `main.py --character`,
GUI Character menu, `gesture_clips.py --character`, `SimEngine.set_character`).

Names: 'dad_bod' (the Mixamo template), or a folder under assets/characters/ holding rig.npz (auto-rigged scans,
avatar/autorig.py; Rocketbox avatars, avatar/rocketbox.py, named rb_*). A path to a .glb / .npz works too.

    python -m discosim.core.characters            # list them
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from discosim import ROOT

BUILTIN = {"dad_bod": ("assets/dad_bod/dad_bod.glb", 1.75, "Mixamo template (Sketchfab, CC-BY-4.0)")}
CHAR_DIR = ROOT / "assets" / "characters"
HIDDEN = {"realistic_woman", "old_russian_man",       # on hold (clothing deforms badly); still loadable by name
          "rb_female_adult_14", "rb_male_adult_19",     # Rocketbox imports whose legs do not follow the rig (body floats 0.5 m)
          "rb_female_adult_16"}                         # import took a partial mesh (f204_hipoly_64_bones, 2785 v): head UVs outside the head tile; re-import needed


def _meta(p):
    try: return json.loads(str(np.load(p)["meta"]))
    except Exception: return {}


def available(include_hidden=False):
    """-> [{name, path (relative to the repo), height_m, kind, credit}] sorted: built-in, then by name."""
    out = [{"name": n, "path": p, "height_m": h, "kind": "template", "credit": c} for n, (p, h, c) in BUILTIN.items()]
    from discosim.core import features
    for d in sorted(CHAR_DIR.glob("*")) if CHAR_DIR.exists() else []:
        f = d / "rig.npz"
        if not f.exists() or (d.name in HIDDEN and not include_hidden) or not features.in_build("characters", d.name): continue
        m = _meta(f)
        out.append({"name": d.name, "path": str(f.relative_to(ROOT)).replace("\\", "/"), "height_m": float(m.get("height_m", 1.75)),
                    "kind": m.get("kind", "autorig"), "credit": m.get("credit", "")})
    return out


def resolve(name_or_path):
    """name | path -> (path relative to the repo when inside it, default height in m)."""
    s = str(name_or_path)
    if s in BUILTIN: return BUILTIN[s][0], BUILTIN[s][1]
    p = CHAR_DIR / s / "rig.npz"
    if "/" not in s and "\\" not in s and not Path(s).suffix:                # a registry name: must be part of this build
        from discosim.core import features
        features.require_content("characters", s)
    if not p.exists():
        p = Path(s) if Path(s).is_absolute() else ROOT / s
    if not p.exists():
        raise ValueError(f"character '{s}' not found; have: " + ", ".join(c["name"] for c in available()))
    h = float(_meta(p).get("height_m", 1.75)) if p.suffix.lower() == ".npz" else 1.75
    try: rel = str(p.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        try: rel = str(p.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        except ValueError: rel = str(p)
    return rel, h


def name_of(path):
    """repo path -> registry name (for menus / logs)."""
    s = str(path).replace("\\", "/")
    for n, (p, _, _) in BUILTIN.items():
        if s.endswith(p): return n
    pp = Path(s)
    return pp.parent.name if pp.name == "rig.npz" else pp.stem


def path_of(name_or_path):
    """absolute path for Avatar(): accepts a registry name or a path."""
    from discosim import resolve as res
    s = str(name_or_path)
    if s in BUILTIN or (CHAR_DIR / s / "rig.npz").exists(): s = resolve(s)[0]
    return res(s)


def _main():
    for c in available(include_hidden=True):
        print(f"{c['name']:26s} {c['height_m']:.2f} m  {c['kind']:9s} {'(hidden) ' if c['name'] in HIDDEN else ''}{c['path']}")


if __name__ == "__main__":
    _main()
