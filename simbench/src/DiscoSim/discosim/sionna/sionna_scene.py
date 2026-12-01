"""Build a Sionna RT scene directory (meshes/*.ply + scene.xml + rig.json) from an Environment + Avatar,
in the format sim_radar.py reads. Radio materials: ITU names at the radar frequency + custom skin."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

from discosim import ROOT as SIM_DIR, SCENES
from discosim.core.config import SimConfig, C0

ITU = {"concrete", "brick", "plasterboard", "wood", "glass", "ceiling_board", "chipboard", "plywood", "marble",
       "floorboard", "metal", "very_dry_ground", "medium_dry_ground", "wet_ground"}
SKIN_EPS = 8.0


def build(env, avatar, cfg: SimConfig, out_dir=None, wall_scatter=0.2, force=False):
    import sys
    from discosim.sionna.scene_build import write_ply, write_character_parts
    out = Path(out_dir or SCENES / f"{env.name}_char")
    stamp = out / "BUILD.json"
    key = {"env": env.spec, "height": cfg.character_height_m, "glb": cfg.character_glb}
    if stamp.exists() and not force and json.loads(stamp.read_text()).get("key") == json.loads(json.dumps(key)):
        return out
    (out / "meshes").mkdir(parents=True, exist_ok=True); (out / "props").mkdir(exist_ok=True)
    r0 = cfg.radars[0]; fc = r0.fc_hz
    skin_sigma = 10.9 * 2 * math.pi * fc * 8.854e-12
    xml = ['<scene version="2.1.0">', '  <integrator type="path"/>']
    mats = sorted({m for _, _, _, m in env.radio_meshes()} | {p.radio_material for p in env.props.values()})
    for m in mats:
        if m in ITU:
            xml.append(f'  <bsdf type="itu-radio-material" id="mat-{m}"><string name="type" value="{m}"/>'
                       f'<float name="thickness" value="0.1"/><float name="scattering_coefficient" value="{wall_scatter}"/></bsdf>')
        else:
            xml.append(f'  <bsdf type="radio-material" id="mat-{m}"><float name="relative_permittivity" value="3.0"/>'
                       f'<float name="conductivity" value="0.01"/><float name="scattering_coefficient" value="{wall_scatter}"/></bsdf>')
    xml.append(f'  <bsdf type="radio-material" id="mat-skin"><float name="relative_permittivity" value="{SKIN_EPS}"/>'
               f'<float name="conductivity" value="{skin_sigma:.3f}"/><float name="scattering_coefficient" value="0.5"/>'
               f'<float name="thickness" value="0.05"/></bsdf>')
    for name, V, F, m in env.radio_meshes():
        write_ply(out / "meshes" / f"{name}.ply", V, F)
        xml.append(f'  <shape type="ply" id="{name}"><string name="filename" value="meshes/{name}.ply"/><ref id="mat-{m}" name="bsdf"/></shape>')
    prop_ids = []
    for pname, p in env.props.items():
        np.savez(out / "props" / f"{pname}.npz", V=p.radio_V.astype(np.float32), F=p.radio_F.astype(np.int32))
        write_ply(out / "meshes" / f"prop_{pname}.ply", p.radio_V + [0, 0, -10.0], p.radio_F)
        xml.append(f'  <shape type="ply" id="prop_{pname}"><string name="filename" value="meshes/prop_{pname}.ply"/>'
                   f'<ref id="mat-{p.radio_material}" name="bsdf"/></shape>')
        prop_ids.append(f"prop_{pname}")
    topo = out / "human_topology.npz"; avatar.topology_npz(topo)
    segs = write_character_parts(out, topo)
    for s in segs:
        xml.append(f'  <shape type="ply" id="human_{s}"><string name="filename" value="meshes/human_{s}.ply"/><ref id="mat-skin" name="bsdf"/></shape>')
    xml.append("</scene>"); (out / "scene.xml").write_text("\n".join(xml))
    lam = C0 / fc
    rig = {"fc_hz": fc, "chirp": r0.sionna_chirp(), "radar_profile": r0.profile,
           "radars": {r.name: {"position": r.position, "look_at": r.look_at} for r in cfg.radars},
           "rx_offsets_m": [[0, 0, 0], [0, lam / 2, 0], [0, 0, lam / 2]],
           "camera": {"position": cfg.camera.position, "look_at": cfg.camera.look_at, "hfov_deg": cfg.camera.hfov_deg,
                      "width": cfg.camera.width, "height": cfg.camera.height},
           "room": env.footprint(),
           "slabs": [[n, [float(x) for x in c], [float(x) for x in s], float(y), m] for n, c, s, y, m in env.occluders()],   # top view
           "body": {"height": cfg.character_height_m, "girth": 1.15}, "segments": list(segs),
           "human": "character", "props": prop_ids, "environment": env.name}
    (out / "rig.json").write_text(json.dumps(rig, indent=1))
    stamp.write_text(json.dumps({"key": key}))
    return out
