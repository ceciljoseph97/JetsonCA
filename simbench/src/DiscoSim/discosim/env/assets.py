"""Asset fetching with a local cache. Source: Poly Haven (CC0, public domain) - textures and models.
Each asset lands in assets/polyhaven/<id>/ with an ASSET.json (source, license, files)."""
from __future__ import annotations
import json, time, urllib.error, urllib.request
from pathlib import Path
from discosim import ASSETS

PH_API = "https://api.polyhaven.com"
UA = {"User-Agent": "DiscoSim/0.2 (AI-DISCO research)"}
PH_DIR = ASSETS / "polyhaven"
TEX_MAPS = {"Diffuse": "diff", "nor_gl": "nor_gl", "Rough": "rough", "arm": "arm"}


RETRIES = (2, 5, 15, 30)                          # s between attempts: Poly Haven occasionally resets connections


def _get(url, binary=False):
    """GET with retries on transient network errors (connection reset, timeout, HTTP 429 / 5xx)."""
    for i, wait in enumerate((0,) + RETRIES):
        time.sleep(wait)
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            return r if binary else json.loads(r)
        except urllib.error.HTTPError as ex:
            if ex.code != 429 and ex.code < 500 or i == len(RETRIES):
                raise
            err = ex
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as ex:
            if i == len(RETRIES):
                raise
            err = ex
        print(f"   retry {i + 1}/{len(RETRIES)} in {RETRIES[i]} s: {url} ({err})", flush=True)


def _save(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(_get(url, True))
    return path


def texture(asset_id, res="1k"):
    """-> dict map -> local jpg path (diff, nor_gl, rough, arm when available)."""
    d = PH_DIR / asset_id; man = d / "ASSET.json"
    if man.exists():                               # fresh git clone: manifest tracked, images not -> download again
        got = {k: d / v for k, v in json.loads(man.read_text())["files"].items()}
        if all(f.exists() for f in got.values()): return got
    files = _get(f"{PH_API}/files/{asset_id}"); info = _get(f"{PH_API}/info/{asset_id}")
    got = {}
    for key, short in TEX_MAPS.items():
        if key in files and res in files[key] and "jpg" in files[key][res]:
            name = f"{asset_id}_{short}_{res}.jpg"
            _save(files[key][res]["jpg"]["url"], d / name); got[short] = name
    man.write_text(json.dumps({"id": asset_id, "type": "texture", "name": info.get("name"), "license": "CC0 1.0 (public domain)",
                               "source": f"https://polyhaven.com/a/{asset_id}", "authors": info.get("authors"),
                               "dimensions_mm": info.get("dimensions"), "files": got}, indent=1))
    return {k: d / v for k, v in got.items()}


def model(asset_id, res="1k"):
    """-> local path of the .gltf (with its .bin and textures next to it)."""
    d = PH_DIR / asset_id; man = d / "ASSET.json"
    if man.exists() and (d / json.loads(man.read_text())["files"]["gltf"]).exists():
        return d / json.loads(man.read_text())["files"]["gltf"]
    files = _get(f"{PH_API}/files/{asset_id}"); info = _get(f"{PH_API}/info/{asset_id}")
    g = files["gltf"][res]["gltf"]
    main = Path(g["url"].split("/")[-1])
    _save(g["url"], d / main)
    for rel, inc in g.get("include", {}).items():
        _save(inc["url"], d / rel)
    man.write_text(json.dumps({"id": asset_id, "type": "model", "name": info.get("name"), "license": "CC0 1.0 (public domain)",
                               "source": f"https://polyhaven.com/a/{asset_id}", "authors": info.get("authors"),
                               "files": {"gltf": str(main)}}, indent=1))
    return d / main


def fetch_all(spec):
    """Download everything an environment spec references."""
    done = []
    for o in spec["objects"]:
        v = o.get("visual", {})
        if v.get("texture"): texture(v["texture"]); done.append(v["texture"])
        if o.get("asset"): model(o["asset"]); done.append(o["asset"])
    for p in spec.get("props", {}).values():
        if p.get("asset"): model(p["asset"]); done.append(p["asset"])
    return done


if __name__ == "__main__":                         # python -m discosim.env.assets [lab_room]
    import sys
    from discosim import PKG
    name = sys.argv[1] if len(sys.argv) > 1 else "lab_room"
    spec = json.loads((PKG / "env" / "specs" / f"{name}.json").read_text())
    print("fetched / present:", fetch_all(spec))
