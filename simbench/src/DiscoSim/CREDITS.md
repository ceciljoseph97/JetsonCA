# Credits and licences

| Asset | Source | Licence | Where |
| --- | --- | --- | --- |
| Character "Dad-bod Animation Producer" | trever.stewart, Sketchfab | CC-BY-4.0 (attribution required) | `assets/dad_bod/` (`license.txt`) |
| Characters `rb_*` (Microsoft Rocketbox Avatar Library) | Microsoft Research / Rocketbox, github.com/microsoft/Microsoft-Rocketbox; cite Gonzalez-Franco et al., "The Rocketbox library and the utility of freely available rigged avatars", Front. Virtual Real. 2020, doi:10.3389/frvir.2020.561558 | MIT | `assets/characters/rb_*/` (credit in each rig's meta) |
| Motion capture clips (25 BVH) | CMU Graphics Lab Motion Capture Database, mocap.cs.cmu.edu | free for research and commercial use | `assets/mocap_cmu/` |
| Floor, wall, ceiling textures; desk, chairs, shelves, table models | Poly Haven, polyhaven.com | CC0 1.0 | `assets/polyhaven/<id>/ASSET.json` |

Required CMU acknowledgement: "The data used in this project was obtained from mocap.cs.cmu.edu.
The database was created with funding from NSF EIA-0196217."

The BGT60TR13C signal processing in `discosim/sensors/radar/bgt_dsp.py` is copied from the AI-DISCO live pipeline
(`4_code/Crossattention`: range_doppler.py, preprocessing.py, radar_utils.py) and kept bit-identical (test_dsp_parity).
Chirp sequences: Infineon Radar SDK (`ifxradarsdk`), read from the device API.

Related work: the Blender / Sionna RT radar synthesis approach follows AuRaSim (arXiv 2610.37403); no AuRaSim code is used.
