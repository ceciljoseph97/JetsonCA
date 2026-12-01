# DiscoSim

DiscoSim is a multimodal sensor simulator for human activity and gesture recognition (AI-DISCO). An animated person
(mocap, procedural gestures or keyboard-driven) moves through a textured indoor scene. Around them sit **FMCW radars**
(Infineon BGT60TR13C with SDK-exact chirps, TI IWR6843 / AWR1843 / AWR1642, speculative BGT60ATR24C / AWR2188), an **RGB
camera**, a **depth camera** and a **radiometric thermal camera**.

DiscoSim provides:

- a live GUI with a scene editor and sensor inspectors
- synchronized dataset export (npy layout + HDF5)
- a discrete sim API (`reset` / `step` / `observe`) for capture and RL
- a ray-traced radar backend (Sionna RT)
- ZeroMQ streaming
- external model sessions (PyTorch / TorchScript / ONNX) attached over a model link
- CI smoke tests

![GUI](docs/img/gui.png)

Version 0.15.2. Shipped changes: `docs/CHANGELOG.md`. Design: `docs/ARCHITECTURE.md`. Plan: `docs/REQUIREMENTS_1.md`,
`docs/ROADMAP.md`. Character details: `docs/CHARACTER.md`.

---


## Download (no Python needed)

Windows and Linux executables of every release are on the GitHub Releases page, one per build scope (`full`, `gesture`, `multimodal`, `radar-only`), with window (`-gui`: `DiscoSim` GUI + `discosim-cli`) or headless (`discosim-cli` only): `DiscoSim-<version>-<scope>[-gui]-<os>-x64`, with `SHA256SUMS.txt` and build attestations. List, download and verify one with `scripts/release/get_discosim.ps1` / `get_discosim.sh` (`--scope gesture --headless`, `--cuda`). Build one yourself: `python scripts/release/build_release.py --scope <s> --window|--headless`. To rebuild any version, run the *DiscoSim release binaries* workflow by hand. Details: [docs/RELEASES.md](docs/RELEASES.md). The CI Docker image is described in [docs/RUNTIME_IMAGE.md](docs/RUNTIME_IMAGE.md).

## Contents

1. [Quick start](#1-quick-start)
2. [Repository layout](#2-repository-layout)
   - [Technology](#technology) (viewport, radar, live visibility, ray tracing, AuRaSim, vision, GUI, packages)
3. [The GUI](#3-the-gui)
4. [Presets](#4-presets)
5. [Radars: how they are simulated](#5-radars-how-they-are-simulated)
6. [Cameras: RGB, depth, thermal](#6-cameras-rgb-depth-thermal)
7. [Characters](#7-characters)
8. [Environments: use, edit, create](#8-environments-use-edit-create)
9. [Scenarios and motion](#9-scenarios-and-motion)
10. [Python API](#10-python-api)
11. [Datasets and output layout](#11-datasets-and-output-layout)
12. [Model sessions and streaming](#12-model-sessions-and-streaming)
13. [Tests, CI / CD](#13-tests-ci--cd)
14. [Devices and performance](#14-devices-and-performance)
15. [Limits, credits](#15-limits-credits)

---

## 1. Quick start

```bat
cd "C:\CecilPersonal\Work\NextCloud\Gemeinsame Dateien\forschung\AI-DISCO\4_code\DiscoSim"
powershell -ExecutionPolicy Bypass -File scripts\dev\bootstrap.ps1   :: once: .venv (uv, pyproject.toml) + scene assets + checks (-Cuda: CUDA torch)
run_discosim.bat                                 :: GUI  (= uv run discosim-gui = python main.py; uses .venv, else the old conda env)
python main.py --config configs/presets/raum241.yaml               :: start from a preset / any config
python main.py --character rb_female_adult_05 --height 1.68        :: pick the body
python main.py --attach configs/model_config.yaml                  :: start with a model session attached
```

| check | command |
| --- | --- |
| install (Linux / macOS) | `sh scripts/dev/bootstrap.sh [--cuda] [--extras render]` |
| CLI (headless tools) | `discosim --help` / `python -m discosim --help`: `verify`, `seed`, `smoke`, `gesture-clips`, `assets`, `gui`, ... |
| unit / integration tests | `python -m discosim.tests [--slow]` |
| CI seed (registry, every radar, fast tests) | `run_ci_seed.bat` or `python -m discosim.ci.seed` |
| CI smoke (headless end-to-end, report) | `run_ci_smoke.bat [--matrix]` or `python -m discosim.ci.smoke` |
| GUI self-test (drives the real window) | `python main.py --selftest outputs/inspect/selftest.png` |

Notes for a fresh clone:

- Poly Haven textures and models (CC0) download on first use (`python -m discosim.env.assets <env>` fetches them up front).
- The mocap cache `assets/mocap_cmu/_cache/` is tracked. Every scenario needs it.
- Sionna RT (`sionna-rt==2.2.0`) is only needed for `engine.export_sionna` / the Sionna CLI ([Raytracing](#raytracing)); the GUI no longer has an export button.

---

## 2. Repository layout

```text
DiscoSim/
├── main.py / run_discosim.bat     GUI entry point
├── model_session.py               external model session (own process or machine)
├── run_ci_seed.bat / run_ci_smoke.bat
├── configs/
│   ├── simulation_config.yaml     default scene + sensors + scenario + GUI state
│   ├── presets/*.yaml             building / session setups (Presets tab)
│   ├── sensors/*.json             extra sensor entries (radar presets beyond the built-ins)
│   ├── environments/*.json        environments saved from the scene editor
│   ├── drives/*.json              saved keyboard drives
│   └── model_config.yaml          HAR model session (framework, weights, inputs, labels)
├── discosim/
│   ├── core/       config.py (RadarConfig, CameraConfig, ..., SimConfig), registry.py (sensor knowledge base),
│   │               timing.py (per-sensor clocks, USB transport), devices.py (CPU / GPU per component)
│   ├── env/        environment.py (Environment from specs/*.json), editing.py (scene editor ops), geometry.py,
│   │               assets.py (Poly Haven fetch), gltf.py, specs/ (lab_room, raum241_sample, gesture_table)
│   ├── avatar/     skinned.py (numpy LBS), motion.py (mocap Scenario), gesture.py (hand gestures + arm IK), ik.py,
│   │               teleop.py (keyboard drive + actions + seats), characters.py (registry), rocketbox.py + fbx.py
│   │               (Rocketbox import), autorig.py (static scans)
│   ├── sensors/    registry.json, radar/ (fast.py FMCW model, dsp.py, bgt_dsp.py vendored BGT DSP, Sionna scene),
│   │               render.py (RGB / depth / thermal), projection.py (2D boxes, no OpenGL), process.py (sensor processes)
│   ├── sionna/     ray-traced FMCW synthesis (sim_radar), scene builder, result plots
│   ├── engine.py   SimEngine: continuous + discrete (reset / step / observe) API, record(), export_sionna()
│   ├── io/         recorder.py (clip writer), hdf5.py, streaming.py (ZeroMQ), model_link.py, ros2_bridge.py
│   ├── scenarios/  random_walk.py (collision-free random walks, path planner)
│   ├── har/        model side only: HarSession, session app
│   ├── gui/        PySide6 + PyVista + pyqtgraph: main window, viewport, panels, workers, self-test
│   ├── tools/      gesture_clips / gesture_batch (gesture datasets), clip_sheet, timing_check, fit_timing,
│   │               bench_devices, export_har_model, make_couch, ...
│   ├── ci/         seed.py (Phase 1 CI), smoke.py (Phase 2.0 smoke)
│   └── tests/      python -m discosim.tests
├── assets/         dad_bod/ (CC-BY), characters/ (Rocketbox rb_* MIT, auto-rigged), mocap_cmu/ (BVH + cache),
│                   polyhaven/ (manifests; files fetched), props/ (couch)
├── scripts/        analysis, hardware probes, dev/ (bootstrap), release/ (Windows / Linux bundles)
├── .github/workflows/ci.yml       GitHub Actions: seed + smoke matrix
└── outputs/        caches, logs, screenshots, CI reports (git-ignored)
```

---

## Technology

How the live application is wired: which process owns each loop, how simulation state reaches the view and the
sensors, and which libraries do the work. The FMCW signal model is [section 5](#5-radars-how-they-are-simulated).
Camera outputs and the thermal numbers are [section 6](#6-cameras-rgb-depth-thermal). What the panels do is
[section 3](#3-the-gui). Which device each part runs on is [section 14](#14-devices-and-performance). The layer
diagram is `docs/ARCHITECTURE.md`. Offline ray tracing and the AuRaSim citation are [Raytracing](#raytracing) and [AuRaSim](#aurasim).

There is no C++ in this repository. The native code is what PySide6, VTK, PyTorch and (optionally) Sionna / Dr.Jit
ship. There is no rigid-body engine. The person is a kinematic skinned mesh.

### Shared core

`SimEngine` (`discosim/engine.py`) is the simulation. It owns an `Environment` (`discosim/env/environment.py`), an
`Avatar` (`discosim/avatar/skinned.py`: glTF/GLB load, linear blend skinning in numpy on the Mixamo rig) and a motion
source (mocap `Scenario` in `avatar/motion.py`, keyboard `Teleop` in `avatar/teleop.py`, or the legacy walker).
`body(t)` returns world-space vertices and, when asked, per-vertex velocities. Radars and cameras consume that mesh.
One environment JSON is the visual mesh, the radio mesh and the Sionna scene.

Configs are dataclasses in `discosim/core/config.py` (YAML via `pyyaml`, or JSON). The sensor knowledge base is
`discosim/core/registry.py`.

Headless calls (`record`, `reset` / `step` / `observe`) run in the calling process, including OpenGL when a camera
image is requested. The GUI keeps one `SimEngine` for the timeline, the scene editor and scrubbed ground truth, and
it spawns more processes that each construct their own `SimEngine` from the same config. Those copies stay aligned
by queue messages (`config`, `scenario`, `env` / `env_spec`, `drive`, `drive_cmd`, `character`, `reset_dsp`) handled in
`discosim/engine_process.py` (`serve`). The spawn context is `multiprocessing` `"spawn"`
(`discosim/gui/workers.py`). The GUI thread posts small messages and paints results. VTK is not driven from a
`QThread`; camera images are rendered in their own process.

Sim time in the GUI is `MainWindow.sim_t`. A `QTimer` (`PreciseTimer`, 15 ms) calls `MainWindow.tick` on the GUI
thread. While Play is on, `sim_t` advances by the wall-clock gap. The same value is copied onto the radar worker
and into a shared `multiprocessing.Value("d")` that the camera process reads.

### Viewport

The 3D view is `Viewport` in `discosim/gui/viewport.py`. It embeds a `pyvistaqt.QtInteractor` (a VTK render window)
as the centre of the `QMainWindow`. PyVista's trackball style is replaced with `vtkInteractorStyleUser`. Mouse and
keys are `ViewEvents` in `discosim/gui/main_window.py`, which call `Viewport.orbit`, `pan`, `look`, `zoom` and
`fly`. The plotter camera keeps world +z as up (turntable: azimuth around z, elevation clamped). `vtkCellPicker`
hits `env_*` actors and the avatar for click-to-place and zoom-to-cursor. `view_preset` (`home`, `top`, `front`,
`side`, `back`) fits the room bounds from a fixed direction.

The scene is named VTK actors, built with the same helpers as the cameras (`discosim/sensors/render.py`):

- `add_environment` adds textured PBR meshes (`pbr=True`; base, normal and ORM textures on the VTK property), an
  equirectangular ambient texture (a Pillow PNG of the sky-dome gradient, used as image-based light) and VTK scene
  lights plus a headlight. Objects with `hide_in_3d` are omitted from that mesh and drawn as edge ghosts
  (`extract_feature_edges` of the radio mesh).
- `add_avatar` builds one PBR `pv.PolyData` from the rest pose (base colour texture, roughness 0.8). Skinning is a
  point write: `mesh.points = verts`.
- Sensor bodies, FOV cones and frusta, the 1 m floor grid, path markers, the ground-truth
  skeleton and the radar point clouds are further actors on the same plotter. The transform gizmo is in a second
  renderer on layer 1 with the same camera (always on top), rebuilt at constant screen size when the camera moves.

`suppress_rendering` stays true, so actor edits do not each redraw. `Viewport.render` is the only
`plotter.render()` on this window. Anti-aliasing on the view is FXAA (`enable_anti_aliasing("fxaa")`).

Redraws happen on the GUI thread from `MainWindow.refresh_pose`, which the 15 ms tick calls while Play is on.
The rate limit is the *3D view Hz* spin box (`VIEW_HZ`, default 12, range 2-60). Drive mode uses at least 30 Hz.
One redraw does this:

1. **Vertices.** While a scenario is playing, the monitor render process attaches the posed mesh to its frames (at
   most about 15 Hz: `serve` sends vertices when 60 ms have passed). If that mesh is within 0.25 s of `sim_t`,
   `Viewport.set_body` copies it onto the avatar actor. Drive mode, scrubbing and any forced refresh call
   `engine.body(sim_t)` in the GUI process (numpy LBS) and use that mesh instead.
2. **Overlay.** With *Skeleton / 3D box* on, `avatar.pose_source` supplies joints and `set_state_overlay` updates
   the skeleton and box actors.
3. **`view.render()`.**

Radar points are a different actor. `Viewport.set_points` / `set_debug` keep a persistent mesh and replace its
points in place (`_live_mesh`). `show_radar` fills them from the latest radar frame on the 15 ms tick; they show up
on the next `view.render()`. The cones and frusta come from `SimConfig` poses (`draw_sensors`), not from a
framebuffer read.

A scene-editor edit calls `engine.set_environment`, then `Viewport.update_env`, which deletes and re-adds only the
named environment actors (`add_part`).

### Radar

Live sensing is `FastRadar` (`discosim/sensors/radar/fast.py`) and `RadarDSP` (`discosim/sensors/radar/dsp.py`).
Each avatar triangle and each pre-sampled room facet (`Environment.radar_facets`, cached) is a point scatterer.
The IF cube is a per-receiver sum over the facets that pass [Live visibility](#live-visibility): a PyTorch complex
einsum in `FastRadar._synth` on CUDA or CPU when `torch` imports (`devices: {radar: auto|cuda|cpu}`, resolved in
`core/devices.py`), and the same sum in numpy when it does not. Static room clutter is computed once and scaled per frame. The chirp
model, materials and the Sionna comparison are [section 5](#5-radars-how-they-are-simulated).

`RadarDSP.process` turns the cube into `rd_db`, range and Doppler profiles, an optional `rd32` tensor and a peak
point cloud (phase AoA). Real-IF BGT60 runs the vendored live chain in `bgt_dsp.py` (`DopplerAlgo`: MTI with alpha
0.8, Blackman-Harris windows, zero-padded numpy FFTs). `rd32` is per-RX magnitude, min-max, then
`cv2.resize(..., INTER_AREA)` to 32×32 (`do_preprocessing`). `do_inference_processing` wraps that in a torch
tensor; `RadarDSP.process` stores `rd32` as float32 numpy. Complex-IF radars (TI presets) take the generic numpy
FFT chain in `dsp.py` (chirp-mean MTI, windowed range and Doppler FFTs) and do not produce `rd32`.

With the GUI open, two engines run this model:

- **Live.** `RadarWorker` (`gui/workers.py`) is a `QThread` for the life of the window. It computes only while Play is on and *Live radar* is checked.
  It posts `("radar", "live", names, t)` for every radar whose next frame time is due; radars that share a
  timestamp go out as one batch. The `discosim-radar` process poses its own avatar (`body(t)`), calls
  `engine.radar_frame` (fast model + DSP; MTI history stays in that process) and returns the products. The worker
  emits a Qt signal. The GUI thread queues the dict and the next `tick` paints it: range-Doppler `QLabel`s
  (`to_qimage`, matplotlib `magma`), the pyqtgraph diagnostics, and `Viewport.set_points`. If the schedule falls
  more than 0.5 s behind `sim_t`, those frames are counted as drops and `next_t` jumps to `sim_t`.
- **Scrub and State @ t_k.** `engine.state_at` on the GUI process recomputes ground truth and one radar frame per
  radar at the slider time (DSP warmed with the previous frames). That path does not use the radar process.

`record()` and `observe()` call the same `radar_frame` in the calling process.

The ray tracer is not this live path. Entry points, the Mitsuba scene, what `PathSolver` returns and the DSP after the rays: [Raytracing](#raytracing).

The cones, boresight lines, detection spheres and scatterer rays in the 3D view are VTK actors filled from the
config and from the point list. The sensor does not read the viewport framebuffer.

### Live visibility

Play, scrub, `record()` and `observe()` do not ray-trace. `FastRadar` (`discosim/sensors/radar/fast.py`) builds the
IF cube; `RadarDSP` (`discosim/sensors/radar/dsp.py`) processes it. Sionna is the offline export only
([Raytracing](#raytracing)).

What gets into the cube, and the angle printed on a detection, are three different things:

```mermaid
flowchart LR
  facet[facet] --> gates["front face and ±85° cone"]
  gates --> bins["1.5° azimuth x elevation bins"]
  bins --> cube[IF cube]
  slab["wall or door slab"] -.->|"body amplitude x tr^2"| cube
  cube --> rd[range-Doppler map]
  rd --> aoa["points: RX phase difference"]
```

**Cone, 85°.** `FastRadar.scatterers` drops a patch when `u · forward <= cos(85°)`, where `forward` is the look
direction (`look_at` minus `position`, from `radar_frame_axes`) and `u` points from the radar to the patch. The
cutoff is hardcoded (`math.radians(85)`). `RadarConfig.fov_deg` does not set it: that field only draws the cone in
the 3D view (`gui/viewport.py`; the drawn vertical opening is `0.75 * fov_deg`). The live cone is the full 170°
(±85°). Patches closer than 10 cm are dropped in the same test (`R > 0.1`). Inside the cone the amplitude still
falls as `cos^beam_exponent` (`RadarConfig.beam_exponent`; `G` in `scatterers`).

**Bins, 1.5°.** Patches that pass the cone and the front-face test go into a 2D angular z-buffer. The nearest range
in each azimuth-elevation bin wins, plus 5 cm (`R <= rmin + 0.05`). Azimuth is `arctan2(u · right, u · forward)`,
elevation is `arcsin(u · up)`, and each axis is floored by `vis_bin_deg` (default 1.5° on `FastRadar`, not a config
field). This is occlusion, the same idea as a depth buffer. The bins tile the inside of the cone in both angles.
They are not one row of 85/1.5 cells.

**Front face and walls.** A facet facing away is dropped (`cos_inc > 0.02`: minus the facet normal dotted with `u`).
A body ray that crosses a wall, door or box slab stays in the cube; its amplitude is multiplied by `TRANSMISSION`
squared for each slab (`discosim/env/geometry.py`, `FastRadar.transmission`). Room clutter is the cached static cube
(`static_cached`). That cube is built with the same cone and bins and with no body in the buffer, so the body does
not occlude the room.

**Reported angle.** `RadarDSP.points` runs after the range-Doppler map. A peak's angle is the phase difference
between RX antennas (`ph[1] - ph[0]` on the x baseline, `ph[2] - ph[0]` on the y baseline), turned into a direction
and a world point. That angle is not read from the 1.5° bins.

`bgt_dsp.py` is vendored from AI-DISCO Crossattention (`DopplerAlgo`, the 32×32 tensor). The Infineon SDK supplied
the BGT60 chirp numbers only, not this live DSP. `FastRadar` (raw cube, cone, bins) and `RadarDSP.points` are DiscoSim.

### Raytracing

Ray tracing is the offline radar export. Play, scrub, `record()` and `observe()` stay on `FastRadar` and `RadarDSP`
(`sensors/radar/fast.py`, `dsp.py`, `bgt_dsp.py`), in the calling process or in the `discosim-radar` worker. Those
calls do not import Sionna.

`SimEngine.export_sionna` (`engine.py`) is the API. It samples `avatar.surface_and_velocity` at every radar-frame time
into `motion/<index>.npz` (vertices, per-vertex velocity, triangles, part labels, root (hips joint)) and writes the scenario,
prop, rig and per-radar chirp JSON next to it. It then starts `sys.executable -m discosim.sionna.sim_radar` and logs
to `outputs/_scratch/sionna_*.log`. The `--rays` default on this call is `1e6`. (The GUI export button was removed in 0.12; `MainWindow.export_sionna` remains for scripts.) When the child exits, `poll_sionna`
runs `python -m discosim.sionna.plot_result` (matplotlib PNG: path, range-Doppler frames) and shows it. The same module
is the CLI (`--scene`, `--motion`, `--rays`, `--backend`, …). `legacy/blender/discosim_blender_studio.py`
(*Simulate radar + camera*) and `python -m discosim.tools.bench_devices --sionna` launch it too.
`scripts/probes/probe_env.py` solves Sionna's bundled `simple_street_canyon` (28 GHz) and probes the Infineon SDK;
it does not write a DiscoSim clip. The export subprocess is not the `discosim-radar` worker.

`--scene` is `SimEngine.sionna_scene_dir()`. `sionna/sionna_scene.build` writes `scenes/<env>_char/` from the
current `Environment` and avatar, and skips the write when `BUILD.json` still matches the env spec, height and GLB.
`Environment.radio_meshes()` and each prop radio mesh become PLY. `sionna/scene_build.write_character_parts` splits the
skinned body into one mesh per part. `scene.xml` is a Mitsuba scene file (version 2.1.0): ITU radio materials, a skin
radio-material (relative permittivity 8, conductivity scaled to the first radar's centre frequency) and
`<integrator type="path"/>`. `rig.json` stores radar and camera poses, the first radar's chirp
(`RadarConfig.sionna_chirp`) and `"human": "character"`. `sionna/scene_build.py` `build()` can also write the older
ellipsoid lab (`scenes/lab_walk`) on its own. The app path uses `sionna_scene.py`.

`sim_radar` sets the Mitsuba variant from `core/devices.resolve("sionna")` (`devices.sionna`: `auto`, `cuda` or `llvm`,
Dr.Jit) before `import sionna.rt`, then `load_scene` on `scene.xml` and one `Transmitter` / `Receiver` per radar. A
character scene requires `--motion`: each frame copies those vertices onto the part meshes and sets the mean per-part
velocity. A character scene without `--motion` exits. An ellipsoid scene is posed by `avatar/walker.py`. `PathSolver` runs with `max_depth` 2,
`los=False`, specular and diffuse reflection, refraction off, `synthetic_array=True`, and `samples_per_src` /
`max_num_paths_per_src` equal to `--rays` (CLI default `3e5`). Those radio paths are the solver output. The values used afterwards are `paths.a` (complex amplitude),
`paths.tau` and `paths.doppler` for that radar's TX/RX pair. Zero-amplitude paths and non-positive delays are dropped.
`synth_if` sums the rest into a real IF cube with 3 RX (BGT60 layout), plus leakage, thermal noise and the SNR cap.
`bgt_dsp.process_raw_frame` (`DopplerAlgo`, called with `radar_profile="safe"`) then builds the 32×32 min-max tensor.
That is the same BGT chain `RadarDSP` uses for real IF. `sim_radar` does not call `FastRadar` or `RadarDSP`, so this
export has no angle-of-arrival point cloud. Per index it writes `<name>/<index>.npy` (the `rd32` stack),
`raw_<name>/<index>.npy` (float16 IF), `radar/<index>.npy` (first radar, training layout), `gt/<index>.json` and
`meta/<index>.json` (`"simulator": "sionna-rt 2.2 + walker.py"`).

`sionna-rt==2.2.0` is optional: the `sionna` extra (it brings Mitsuba 3 and Dr.Jit). CI
(`ci/requirements-ci.txt`) does not install it, so seed and smoke do not ray-trace. The fast-model comparison is
[section 5.5](#55-sionna-rt-offline-high-fidelity).

### AuRaSim

AuRaSim (arXiv 2610.37403) is not a component of this repository. No module imports it, there is no git submodule, and
it is not a dependency in `pyproject.toml`. No dataset or environment is loaded from it.
`CREDITS.md` and [section 15](#15-limits-credits) cite it as related work: the Blender / Sionna RT radar synthesis
follows that approach, and no AuRaSim code is used.

The name appears in two legacy files, and neither executes AuRaSim:

- `legacy/blender/blender_scene.py` creates the collections `static_world`, `dynamic_deformable`, `SENSORS` and
  `SIM_IGNORE`, and comments that AuRaSim's `export_frame(s)_glb.py` could read that layout. DiscoSim never calls
  that script.
- `legacy/blender/discosim_blender_studio.py` defines `AuraSimStep` and `AuraSimSettings` as Blender property groups
  for the studio scenario steps (`Scene.discosim`). The operators are `discosim.*`. *Simulate radar + camera* starts
  `discosim.sionna.sim_radar`, which is the export in [Raytracing](#raytracing).

### Vision

RGB, depth and thermal are offscreen `pyvista.Plotter`s in `discosim/sensors/render.py`, created on first use by
`SimEngine.renderer` / `render_camera`. They share `add_environment` / `add_avatar` / `add_props` with the
viewport. A frame writes `avatar_mesh.points`, aims the plotter camera (pinhole: position, focal point, up = +z,
`view_angle` from the horizontal FOV and the aspect) and calls `plotter.render()`.

| kind | class | how the image is read back |
| --- | --- | --- |
| `rgb` | `CameraRenderer` | `screenshot()` → uint8 H×W×3. PBR, image-based ambient (Pillow), scene lights, SSAO (`enable_ssao`), SSAA (`enable_anti_aliasing("ssaa")`) |
| `rgb_fast` | `CameraRenderer` at 112×112, SSAO and SSAA off | `render_camera(..., kind="rgb_fast")`. GUI monitors, `record()` and model samples request `rgb` |
| `depth` | `DepthRenderer` | `get_image_depth(reset_camera_clipping_range=False)` linearised with the planes used for that frame, metres, then numpy noise `sigma = noise_k * z^2`. White untextured meshes |
| `thermal` | `ThermalRenderer` | unlit grey render of per-vertex / per-object temperature, `screenshot` red channel mapped back to °C, `scipy.ndimage.gaussian_filter` (`blur_px`), then NETD noise |

2D boxes skip OpenGL. `discosim/sensors/projection.py` `project_bbox` projects the vertices with the pinhole
intrinsics, so recordings and `observe()` can store boxes in a headless process. An image needs the offscreen
plotter's OpenGL context.

Colour maps are display-only. `render.colorize` (matplotlib `turbo` for depth, `inferno` for thermal) and
`main_window.to_qimage` (`magma` for a 2D array such as `rd_db`) build the pixmaps. The arrays written to disk are
the sensor values (uint8 RGB, metres, °C).

Live pictures come from a spawn process, `discosim-render-monitor`, fronted by `SensorBridge` (`gui/workers.py`,
a `QThread`). While *Live camera* is checked, `refresh_pose` sets `auto` to the monitor kind (or every optical
kind when the *All views* dock is visible) and writes `sim_t` into the shared clock. The process renders on its
own whenever that clock changes (`serve`: pose, then `render_camera` per kind) and returns
`("frame", "monitor", kind, t, image, ms, verts|None)`. The bridge emits a Qt signal; the GUI thread keeps the
latest image per kind and `tick` paints the `QLabel`s. Frame rate is one over the render time. The monitor does not
queue frames: with `auto` set, the process re-renders when the shared clock changes.

A second bridge, `discosim-render-samples`, starts when a model session announces an optical input. It serves
`request(tag, kind, t)` at the trigger-radar time. The newest request per tag wins; one render is in flight per
tag. Those frames are the sample payload, not the monitor.

No network runs in this path. A session that wants RGB (`model_session.py`, `discosim/har/session.py`) receives
the array over ZeroMQ and runs PyTorch, TorchScript or ONNX Runtime in its own process
([section 12](#12-model-sessions-and-streaming)).

`discosim/core/visibility.py` is a separate numpy segment test (occluder slabs and FOV). The GUI uses it for
"view blocked" warnings. It does not produce the depth image.

### GUI

`python main.py` is `discosim.gui.main_window.main`. The window is a PySide6 `QMainWindow`.

- **Centre:** the viewport interactor, a view-preset toolbar, and the playback toolbar (Play, time slider, Loop,
  3D view Hz, *Live radar*, *Live camera*, scatterer and skeleton toggles).
- **Right docks:** scene tree and the inspector for the current selection (`gui/panels.py`: `SceneTree`,
  `ScenarioPage`, `RadarPage`, `CameraPage`, `EnvPage`, `RunBox`), plus Models and Presets. The tree is a
  `QTreeWidget` rebuilt from `engine.cfg` and `engine.env.objects`.
- **Bottom docks:** Monitors (one `QLabel` per radar range-Doppler map, plus the camera label), All views,
  Diagnostics, State @ t_k (`gui/state_panel.py`), the log, and Resources (`gui/resources_panel.py`).

Editing a spin box or the scene writes the GUI `SimEngine` (`SimConfig`, or `env/editing.py` on the environment
spec), then a control message (`push_sensor_config`, `scenario`, `env_spec`, `drive`, `character`) updates every
sensor process. Playback, picking and gizmos stay on the GUI thread.

Moving plots that are not pixmaps use pyqtgraph. `gui/diagnostics.py` is a `GraphicsLayoutWidget`: raw ADC, range
profile before and after MTI, range-Doppler `ImageItem`, Doppler profile, scrolling micro-Doppler. Plots are
built once per radar shape and then `setData` / `setImage` (capped at 5 Hz, and only while the dock is visible).
The Resources history is a `PlotWidget`. Monitor images stay `QLabel` + `QImage`.

| piece | runs as | job |
| --- | --- | --- |
| `MainWindow.tick` | GUI thread, 15 ms `QTimer` | advance `sim_t` while playing; paint queued camera and radar frames |
| `ViewEvents` fly timer | GUI thread, 16 ms | WASD / QE camera motion while those keys are down (off in drive mode; those keys move the body) |
| drive timer | GUI thread, 33 ms | keyboard character (`avatar/teleop.py`); commands are also sent to the sensor processes |
| `RadarWorker` | `QThread` + spawn process `discosim-radar` | schedule live radar frames and run fast model + DSP |
| `SensorBridge` | `QThread` + spawn process | monitor process from startup (images while *Live camera* is on); a second process when a session asks for an optical input |
| `ZmqWorker` | `QThread` | ZeroMQ PUB from a bounded queue (`io/streaming.py`) |
| `ModelLinkServer` | thread; events cross via `_LinkBus` (`QtCore.Signal`) | session hello / heartbeat / results (`io/model_link.py`) |
| `ResourceMonitor` | thread, 1 s | CPU, RAM, GPU (`core/resources.py`: `psutil`, `nvidia-smi`, optional `torch.cuda`) |

`psutil` is imported at startup (`_start_resources`). It is a core dependency (`pyproject.toml`). Without it the
Resources numbers stay empty and the rest of the window still runs. `gui/selftest.py` drives the real window
(`python main.py --selftest`).

### Packages

All dependencies are defined in `pyproject.toml` (tested on Python 3.12). Extras are the build options:

| extra | adds | for |
| --- | --- | --- |
| *(core)* | numpy, scipy, opencv (headless), pyyaml, pillow, matplotlib, h5py, pyzmq, psutil, **torch** (required: accelerated radar synthesis, rd32) | headless engine, radar, recording, streaming |
| `render` | pyvista, VTK | optical sensors (RGB / depth / thermal, offscreen OpenGL) |
| `gui` | `render` + PySide6-Essentials, pyvistaqt, pyqtgraph | the simulator window |
| `har` | onnxruntime, onnx | model sessions / ONNX export (full builds) |
| `sionna` | sionna-rt 2.2.0 | ray-traced radar (CUDA) |
| `webcam` | mediapipe | webcam hand-gesture control |
| `dev`, `release` | pytest, import-linter / PyInstaller | tests, compartment check / release bundles |
| `cpu` \| `cu124` | torch from the PyTorch CPU or CUDA 12.4 index (uv; pick one) | |

`scripts/dev/bootstrap.ps1` / `.sh` creates `.venv` with uv (`uv sync --extra cpu|cu124 --extra gui --extra har`) and fetches the scene assets. With pip: `pip install -r requirements.txt` (GUI + model sessions, CUDA torch). Build profiles, compartments and the release matrix: [docs/BUILD_PROFILES.md](docs/BUILD_PROFILES.md).

| area | libraries | code |
| --- | --- | --- |
| shared sim | `numpy` (skinning, geometry, radar facets, DSP FFTs), `pyyaml` (configs). `scipy` is used for the thermal blur only | `engine.py`, `avatar/skinned.py`, `env/`, `core/config.py`, `sensors/radar/dsp.py` |
| viewport | `pyvista`, `pyvistaqt`, VTK (`vtkmodules`, imported directly for the picker and the interactor style; VTK comes with PyVista), `numpy` | `gui/viewport.py`, `sensors/render.py` |
| radar, live | `numpy`, `torch` (IF einsum in `FastRadar._synth`; missing torch → numpy path), `opencv-python` (`cv2.resize` for the 32×32 BGT tensor) | `sensors/radar/fast.py`, `dsp.py`, `bgt_dsp.py` |
| radar, offline | `sionna-rt==2.2.0`, which brings Mitsuba 3 and Dr.Jit, plus `torch`. The `sionna` extra (not in any default install) | `sionna/sim_radar.py`, `sionna/scene_build.py`, `sionna/sionna_scene.py` |
| vision | `pyvista` / VTK, `numpy`, `pillow` (equirectangular ambient PNG for image-based light), `scipy`, `matplotlib` (monitor colour maps only) | `sensors/render.py`, `sensors/projection.py` (numpy, no GL) |
| GUI | `PySide6`, `pyvistaqt`, `pyqtgraph`, `matplotlib` | `gui/main_window.py`, `panels.py`, `diagnostics.py`, `resources_panel.py`, `workers.py` |
| next to these four | `h5py` (clip export), `pyzmq` (streaming and the model link), `onnx` and `onnxruntime` (optional HAR export and ONNX sessions), `psutil` (core) | `io/`, `har/`, `core/resources.py` |

CI (`ci/requirements-ci.txt` = core + `render` + `dev`, CPU torch) is the headless set for seed and smoke. No PySide6 and
no Sionna, so that job does not open the GUI and does not ray-trace.

---

## 3. The GUI

**Stack.** Processes, the 3D render loop and the widget set: [Technology](#technology).

**3D view navigation**

| input | action |
| --- | --- |
| left drag | orbit (z stays up) |
| right drag | look around |
| middle drag, or Shift + left drag | pan |
| wheel | zoom to the cursor |
| double-click | orbit around that point |
| W A S D, Q / E | fly (Shift: faster) |
| Home / 0 7 1 3 9 | view presets |
| Ctrl+C / X / V | copy / cut / paste objects and radars under the mouse |

**Viewport toolbar** (above the 3D view, left to right): *Perspective* (camera presets) | **TRANSFORM** All / Move / Rotate /
Scale and World / Local | **SNAP** grid, angle and size (click = on / off, arrow = step) | camera (fly speed, field of view) |
**Drive** (F) | **Actions** (the *Actions* panel) | **?** (all controls). While driving, TRANSFORM / SNAP give way to an
**ACTIONS** strip: Sit / Stand, Wave, Drink, Pick up, Point, Exercise, Fall, Floor, More, Hand (gestures).

**Transform gizmo** (click a sensor or an object; it keeps the same size on screen and is drawn on top of walls)

| input | action |
| --- | --- |
| toolbar All / Move / Rotate / Scale, or Space | gizmo mode (All = every handle at once, the default; scale: objects only) |
| toolbar World / Local | move arrows along world axes or the object's own axes |
| all: light red / light green cube, blue cube on the z arrow | stretch local x / y (that face moves) / height |
| move: red / green / blue arrow | move along world x / y / z |
| move: yellow square, white ball | move on the horizontal plane |
| rotate: orange ring / purple ring | yaw / pitch (pitch: sensors) |
| scale: coloured cube / white cube | stretch one local axis (the far face stays) / uniform (bottom stays on the floor) |
| toolbar snap buttons + steps, or hold Ctrl while dragging | snap moves / angles / sizes (default 0.1 m / 15 deg / 0.05 m) |
| toolbar cam / FOV | WASD fly speed, field of view |

The handle under the mouse turns yellow; the status bar shows the value while dragging.

**Panels**

- Scene tree + inspector: click a sensor, object or the person.
- Scenario page: start, steps, random walk, character, Drive, Import.
- Monitors: RGB / depth / thermal and range-Doppler per radar; the *All views* tab shows every sensor at once.
- Models tab and diagnostics: raw ADC, range profiles before / after MTI, RD map, Doppler profile, micro-Doppler.
- Resources tab: process, device, CPU / GPU load and timings per component.
- **State @ t_k** opens on pause: ground-truth action, joints, 3D and 2D boxes, scatterers, detections, model output.

**Run controls**

- Play / scrub / step one radar frame.
- **● REC** (toolbar, or *Start recording* in the Record box): records what you play or drive from the moment you press it
  until you press it again - radar, cameras, ground truth, labels, plus a `session/` folder with the full config, world
  geometry, sensor poses, the motion and per-frame world state ([section 11](#11-datasets-and-output-layout)).
- **Record whole timeline** writes the classic clip of the full scenario / drive from t = 0.
- **Run > Attach model** attaches a model session.

**Character menu**

- Switch body; set height.
- Import a Rocketbox avatar or a static GLB.
- Drive the character; save / load a drive.

**Drive mode** (press **F** in the 3D view):

| key | action |
| --- | --- |
| mouse drag | look, and set forward (the body turns that way) |
| W / S | walk forward / backward |
| A / D | turn the aim |
| Shift | run |
| E | use the zone in reach: sit on a chair / couch (within 1.6 m), pick up at a table; E again stands up |
| click a zone label or ring | walk there (around furniture, through doors) and sit / pick up; any move key cancels |
| Tab / right-click | action menu: stand up, nearby zones, actions 1-7, hand gestures, camera |
| G | hand-gesture menu (fist, point, victory, thumb up, rock, push, pull, swipe, circle) |
| 1-7 | wave, drink, pick up, point, exercise, fall, sit on the floor (E / W gets up) |
| V | camera: third person (drag = orbit, wheel = distance; pulled in before walls), first person, free |
| F / Esc | stop |

**Interaction zones.** While driving, chairs and couches (sit) and desks, tables, shelves, cupboards (pick up, drink) within
4.5 m get a floor ring and a label that stays on top. Blue: in reach; yellow: the one E uses; pale: click to walk there.
Seated, a *Stand up* label shows over the body (`avatar/interact.py`).

**Hand gestures (the character).** Key **G**, the toolbar *Hand* menu (while driving) or the *Actions* panel: the body
stops, raises the right hand in front of the chest, makes the gesture and lowers the hand (right-arm IK + finger shapes,
`avatar/gesture.py` `STAND_GESTURES`; action `hand:<name>`, clip label `hand_<name>`, recorded like the other actions).

| gesture | what the hand does |
| --- | --- |
| wave (also key 1) | hand beside the head, open, forearm swings +-22 deg at 2.1 Hz for 1.9 s (label `wave`) |
| open palm, fist, victory, rock | in front of the right shoulder, palm to the front, fingers up (tilted 22 deg forward), held ~1.3 s |
| point | arm forward at shoulder height, index finger out |
| thumb up | fist with the knuckles forward, thumb up |
| push / pull | open palm 20 cm away from / towards the body and back |
| swipe left / right | open palm 36 cm sideways |
| circle CW / CCW | open palm, one 12 cm loop |

**Actions panel** (toolbar *Actions*): body-action pad, hand-gesture pad (a button starts driving if needed) and one
table with every drive control (keyboard, mouse / buttons).

Radars and cameras see the driven body (tick *live* for live radar). After stopping, the drive is the current motion:
scrub it, Record it, or save it (`configs/drives/`).

**Scene editor**

- Room size; 1 m grid.
- Add box / wall (two clicks) / door / desk / chair / shelf / table / couch / imported mesh.
- Object gizmo (Unreal-style, Space = move / rotate / scale): move on an axis or the floor plane, yaw, per-axis or uniform scale.
- Delete, Duplicate, Undo / Redo.
- Save / load environment.

See [section 8](#8-environments-use-edit-create).

---

## 4. Presets

`configs/presets/*.yaml` are full configs plus a title and description: environment, sensors, character, scenario and
GUI state. Open one from the **Presets** tab, or with `python main.py --config <file>`.

| preset | environment | sensors | scenario | use |
| --- | --- | --- | --- | --- |
| `raum241.yaml` | Raum 241 (3 rooms + hallway) | 2 x BGT60TR13C safe (3 Hz), RGB-D, thermal | walk + wave / pick up / drink / sit-stand | HAR demo (B-HAR) |
| `241randomwalk.yaml` | Raum 241 | 2 x BGT60TR13C safe, RGB-D, thermal | random walks | HAR datasets, CI smoke B-HAR |
| `241randomwalk_iwr6843.yaml` | Raum 241 | TI IWR6843ISK (people counting), RGB-D, thermal | random walks | TI vs BGT, CI smoke B-PEOPLE |
| `gesture_table_colocated.yaml` | gesture table (4 x 4 m) | 2 x BGT60 gesture (33 Hz live), camera at the radars | seated gestures | gesture scene (B-GESTURE) |
| `gesture_table_overhead.yaml` | gesture table | as above, camera overhead | seated gestures | gesture ground truth view |

For the gesture study the paper domain is the **5 Hz `bgt60tr13c_gesture`** profile with the **sweep** protocol.
`tools/gesture_clips.py` uses this by default. The 33 Hz GUI profile is a live demo.

---

## 5. Radars: how they are simulated

Live process, DSP libraries and the 3D detection overlay: [Technology](#technology) ([Radar](#radar), [Live visibility](#live-visibility)). The offline tracer: [Raytracing](#raytracing). This
section is the signal model.

### 5.1 The fast model (live and datasets): `sensors/radar/fast.py`

1. **Geometry**: every frame the skinned body (5-23k triangles) gives facet centroids, normals, areas and velocities. The
   room and furniture are pre-sampled into facets (`Environment.radar_facets()`; cached, so walls do not move).
2. **Visibility** ([Live visibility](#live-visibility)): a hardcoded ±85° cone around boresight, a front-face test,
   then a 1.5° angular z-buffer. `fov_deg` is not this cutoff. Walls, doors and boxes between the radar and the
   body scale the body amplitude by `TRANSMISSION` squared:

   | material | two-way transmission |
   | --- | --- |
   | plasterboard | -12 dB |
   | closed wooden door | -12 dB |
   | glass | -6 dB |
   | concrete | ~ -68 dB |
   | metal | opaque |
   | open door | no attenuation |

3. **Scattering**: each facet is a point scatterer with a Lambertian-like RCS `sigma = kappa * area * cos^n` (kappa per
   material; body 1.0) and a fixed random phase. The radar equation gives the amplitude; inside the ±85° cone the element pattern is
   `cos^beam_exponent` (`beam_exponent`). Optional first-order planar multipath (image method, floor and walls).
4. **IF synthesis**: for every scatterer, range delay `tau` and Doppler `fd`, summed per RX:
   `x[rx, chirp, sample] = sum A exp(j 2 pi (S tau - fd) t_n) exp(-j 2 pi fd t_m) exp(j phase_rx)`.
   - Real IF (BGT60) keeps the real part; complex IF (TI, `if_mode: complex1x`) keeps I/Q.
   - TX leakage, static clutter (scaled / flickering), thermal noise from the noise figure and an SNR cap are added.
   - Torch GEMM on CUDA when available, numpy otherwise.
5. **DSP** (`sensors/radar/dsp.py`):
   - BGT60 radars run the live BGT pipeline bit-identically (MTI alpha 0.8, Blackman-Harris, range / Doppler FFT), giving
     `rd_db` and **rd32** (3 x 32 x 32 min-max tensor, the HAR / gesture model input).
   - Complex-IF radars run a generic chain: chirp-mean MTI, windowed range FFT over all samples, Doppler FFT. This gives the
     full range-Doppler map `rd`.
   - Both produce a point cloud: peaks + angle of arrival from the RX phases (`RadarDSP.points`, after the range-Doppler map, not the 1.5° bins).

### 5.2 Chirp model (`RadarConfig`, `core/config.py`)

| field | meaning |
| --- | --- |
| `f0_hz`, `f1_hz` | **sampled** band (start of the ADC window to its end) -> bandwidth, range resolution |
| `num_samples`, `sample_rate_hz` | ADC samples per chirp, rate -> ramp time, slope |
| `num_chirps`, `chirp_rep_s` | chirps **per TX**, one chirp slot |
| `num_tx`, `tx_layout`, `rx_layout` | TDM MIMO (same-TX period = `num_tx x chirp_rep_s` sets vmax / dv), antenna positions [m] |
| `if_mode` | `real` (Rmax = fs/2 c / 2S) or `complex1x` (Rmax = fs c / 2S) |
| `frame_rate_hz` | frames per second |
| `tx_power_dbm`, `nf_db`, `snr_cap_db`, `leak_db` | link budget, effective noise figure, SNR cap, TX leakage |
| `beam_exponent` | element pattern inside the ±85° cone (`cos^n` off boresight) |
| `fov_deg` | cone drawn in the 3D view; the live model does not read it |
| `multipath`, `multipath_gamma`, `multipath_planes` | first-order multipath |
| `clutter_scale`, `clutter_flicker` | static clutter level, per-frame clutter change |
| `position`, `look_at`, `output_32x32` | pose, rd32 on / off |

`RadarConfig.summary()` prints fc, B, dR, Rmax, vmax, dv. `check()` flags impossible combinations.

Phase 1 limitation: TDM radars synthesise the TX1 slots only (SIMO); the full virtual array is planned (REQUIREMENTS 2.3).

### 5.3 Radar presets (sensor knowledge base)

`discosim/sensors/registry.json` (built in) and `configs/sensors/*.json` (extra). Each entry has `params` (config
fields), `specs` (derived values, checked by `registry.check()`), `published` (datasheet / design-guide values), `source`
and `notes`.

| id | band / antennas | chirp | dR / Rmax / frame | source |
| --- | --- | --- | --- | --- |
| `bgt60tr13c_safe` | 60 GHz, 1TX 3RX, real IF | 32 x 64 @ 1 Msps | 15 cm / 4.8 m / 3 Hz | Infineon SDK (exact) |
| `bgt60tr13c_balanced` | same | 64 x 64 @ 1 Msps | 10 cm / 3.2 m / 5 Hz | SDK |
| `bgt60tr13c_gesture` | same | 256 x 128 @ 2.5 Msps, 58-63.5 GHz | 2.7 cm / 1.7 m / 5 Hz | SDK (gesture study) |
| `bgt60tr13c_live_20hz` | same | safe chirp | 15 cm / 4.8 m / 20 Hz | SDK |
| `bgt60tr13c_gesture_33hz` | same | 64 x 128 | 2.7 cm / 1.7 m / 33 Hz | derived (live demo) |
| `iwr6843isk_people_8m` | 60 GHz, 3TX 4RX TDM, complex | 96 x 3 chirps, 96 @ 2.95 Msps, 54.71 MHz/us | 8.4 cm / 8.1 m / 18.2 Hz | TI TIDUE71 |
| `awr1843boost_usrr` | 77 GHz, 2TX 4RX TDM, complex | 32 x 2 chirps, 512 @ 6.25 Msps | 4.4 cm / 22 m / 33 Hz | TI TIDUD36 USRR |
| `awr1642boost_srr` | 77 GHz, 1TX 4RX, complex | 128 chirps, 256 @ 5 Msps | 37 cm / 94 m (80 m design) / 33 Hz | TI TIDUD36 SRR |
| `bgt60atr24c_4ghz` | 60 GHz, 2TX 4RX TDM, real | 64 x 2 chirps, 256 @ 4 Msps, 4 GHz | 3.7 cm / 4.8 m / 10 Hz | speculative |
| `awr2188_single_8x8_srr` | 77 GHz, 8TX 8RX TDM, complex | 64 x 8 chirps, 512 @ 25 Msps | 7.3 cm / 37 m / 20 Hz | speculative |

Only BGT60TR13C presets produce **rd32** (`RadarConfig.has_rd32`: real IF, 3 RX). All radars produce **rd** and
points. To pick a preset: the radar inspector's *sensor preset* list (keeps pose and multipath), `sensor: <id>` in a
config, or `registry.make(id, ...)` in Python.

**Add a radar model**: copy `configs/sensors/example_custom_radar.json`, fill `params`, generate `specs` with
`registry.radar_specs(RadarConfig(**params))`, and run `python -m discosim.ci.seed`. The registry check and one headless
frame per preset run automatically.

### 5.4 Sensor timing (`core/timing.py`)

- Every sensor has its own clock (random phase, drift) unless synced.
- Transport profiles: `ideal | synced | realistic | <preset>`:
  - `bgt60_usb` is fitted to the real BGT60 bench (-456 ppm, 0-47 ms jitter, no drops; radar2 locked to radar1).
  - `bgt60_usb_stress` is harsher.
- Recordings are rendered at the true capture times and store host stamps plus truth.
- Config: `timing: {profile: realistic, global_sync: false, sensors: {radar2: {drift_ppm: -120}}}`.
- Check tool: `python -m discosim.tools.timing_check --compare`.

### 5.5 Sionna RT (offline, high fidelity)

Who launches it, which scene it loads, and why Play / `record()` / `observe()` never take this path: [Raytracing](#raytracing).

`engine.export_sionna(out, idx)` writes the motion (vertices per radar frame) and the
scene, then runs `discosim/sionna/sim_radar.py`. This traces specular and diffuse paths including multipath from metal,
and feeds the same IF -> DSP chain (`bgt_dsp.process_raw_frame`, not `FastRadar`). Needs `sionna-rt` and CUDA or LLVM.

Fast vs Sionna range-time correlation: 0.56 in the box room, 0.27 in `lab_room` (metal multipath only in Sionna).

---

## 6. Cameras: RGB, depth, thermal

Offscreen plotters, readback and the render process: [Technology](#technology) ([Vision](#vision)). Outputs and
the thermal model are below.

| camera | config class / registry id | output | options |
| --- | --- | --- | --- |
| RGB | `CameraConfig` / `rgb_webcam_224` | uint8 H x W x 3 | `width`, `height` (224), `hfov_deg` (64), `fps` (7.4), `position`, `look_at`; PBR + image-based light + SSAO; `intrinsics()` gives fx, fy, cx, cy |
| Depth | `DepthConfig` / `depth_rgbd_224` | float m (16-bit mm on export) | `enabled`, `width`, `height`, `hfov_deg`, `max_range_m` (8), `noise_k` (sigma = k z^2, 0.0015) |
| Thermal | `ThermalConfig` / `thermal_lwir_160` | float deg C | `enabled`, `width` x `height` (160 x 120), `hfov_deg` (57), `netd_k` (0.05 K), `blur_px` (0.8), `t_min_c` / `t_max_c` (display), `ambient_c` |

Pose and timing:

- Depth and thermal follow the RGB camera's pose (RGB-D rig) unless `position` / `look_at` are set.
- Each camera can have its own clock and rate, or be triggered with `camera_rgb` (the timing block).
- To place a camera: right-click the floor ("Place camera here (looking at the person)") or type the pose in the inspector.

Thermal model:

- Body regions have their own temperatures: head 34.5, forearms 33, torso 31, ... deg C.
- Objects use their material's default temperature, or `temperature_c` per object in the environment spec.
- Ceiling lights are 36 deg C.
- The values are plausible defaults and are not calibrated against hardware.

2D boxes (`sensors/projection.py`) need no OpenGL, so recordings and `observe()` run headless; images need OpenGL.

---

## 7. Characters

| name | what | height | licence |
| --- | --- | --- | --- |
| `dad_bod` | Mixamo template (the skeleton every body is driven with) | 1.75 m | CC-BY-4.0 (trever.stewart) |
| `rb_business_male_01`, `rb_business_female_01` | Microsoft Rocketbox, business clothing | 1.81 / 1.74 m | MIT |
| `rb_male_adult_01`, `rb_male_adult_08`, `rb_male_adult_14` | Rocketbox, casual | 1.82 / 1.83 / 1.80 m | MIT |
| `rb_female_adult_02`, `rb_female_adult_05`, `rb_female_adult_13` | Rocketbox, casual | 1.74 m | MIT |
| `realistic_woman`, `old_russian_man` | auto-rigged scans, hidden (clothing deforms badly) | | per model |

**How a body is driven**

- Mocap rotations (CMU BVH -> Mixamo bones) drive the template skeleton, followed by two-bone foot IK.
- Gestures add right-arm IK.
- Rocketbox avatars keep their own skin weights and bone lengths: the Biped skeleton is mapped onto the template, so they
  deform without the "melting" seen with auto-rigged scans.

**List and switch**

- List: `python -m discosim.core.characters`.
- GUI: click the person -> Character combo, or right-click -> Change character, or the Character menu.
- Command line: `--character <name> [--height m]`.
- Config: `character: rb_male_adult_08` or `{name: ..., height_m: ...}`.
- Python: `engine.set_character(name, height_m=None)`.
- Gesture data: `gesture_clips --character <name>`.

**Add characters**

- Rocketbox (115 avatars, recommended):
  `python -m discosim.avatar.rocketbox <Rocketbox>/Assets/Avatars --list`, then
  `python -m discosim.avatar.rocketbox <...>/Adults/Male_Adult_05`, which writes `assets/characters/rb_male_adult_05/rig.npz`.
  `--all` converts every avatar. In the GUI: Character > Import...
- A static scan / GLB: `python -m discosim.avatar.autorig model.glb --out assets/characters/<name>/rig.npz`
  (template fitted to the scan; loose clothing may deform).
- Any Mixamo-rigged GLB: `character: {glb: path/to/model.glb, height_m: 1.7}`.

---

## 8. Environments: use, edit, create

An environment is one JSON spec. It is the single source for what the cameras see (textured meshes), what the radars
see (radio meshes with material, kappa, transmission) and the Sionna scene.

Built in (`discosim/env/specs/`):

- `lab_room`: lab with metal furniture; used by tests and the self-test.
- `raum241_sample`: three rooms + hallway, doors, desks and chairs.
- `gesture_table`: 4 x 4 m room, table, radar stand.

Use one with `environment: <name>` in a config. The value is either a spec name or a path such as
`configs/environments/my_lab.json`.

### 8.1 Spec format

```json
{
  "name": "my_lab",
  "description": "...",
  "walk_area": {"x": [-0.7, 2.7], "y": [-1.7, 1.7]},
  "room": {
    "origin": [-1.0, -2.0], "size": [4.0, 4.0, 2.8],
    "thickness": {"front": 0.15, "back": 0.15, "left": 0.15, "right": 0.15}, "floor_thickness": 0.2,
    "floor":   {"radio": "concrete", "visual": {"texture": "large_grey_tiles", "tile_m": 2.4}},
    "ceiling": {"radio": "ceiling_board", "hide_in_3d": true, "visual": {"color": [0.93, 0.93, 0.92]}},
    "walls": {"front": {"radio": "plasterboard", "hide_in_3d": true, "visual": {"texture": "painted_plaster_wall"}},
              "back": {...}, "left": {...}, "right": {...}}
  },
  "objects": [
    {"name": "table_top", "type": "box", "lo": [0.0, -0.6, 0.71], "hi": [0.6, 0.6, 0.75], "radio": "wood",
     "visual": {"color": [0.72, 0.6, 0.46], "roughness": 0.6}},
    {"name": "cabinet", "type": "box", "center": [2.0, 1.5, 0.9], "size": [0.5, 1.2, 1.8], "yaw_deg": 90, "radio": "metal"},
    {"name": "partition", "type": "wall", "start": [1.0, -2.0], "end": [1.0, 0.5], "height": 2.6, "thickness": 0.12,
     "radio": "plasterboard", "doors": [{"offset": 0.5, "width": 0.9, "height": 2.05, "open_deg": 60}]},
    {"name": "chair", "type": "model", "asset": "SchoolChair_01", "position": [1.6, 0.3], "yaw_deg": 180, "radio": "wood"},
    {"name": "couch", "type": "model", "asset": "assets/props/couch_3seat.glb", "position": [2.0, 1.0], "yaw_deg": 90},
    {"name": "scan", "type": "mesh", "file": "assets/user/robot.glb", "position": [0.5, 1.0], "target_height_m": 1.2},
    {"name": "lights", "type": "light_panels", "size": [1.2, 0.6], "z": 2.795, "positions": [[0.5, 0.0]], "hide_in_3d": true}
  ]
}
```

**Object types**

| type | fields |
| --- | --- |
| `box` | `lo` / `hi`, or `center` / `size` / `yaw_deg` |
| `wall` | `start` / `end` / `height` / `thickness`, `doors` |
| `model` | Poly Haven id, or a `.glb` path in `asset`; `position`, `z`, `yaw_deg`, `target_height_m` or `scale` |
| `mesh` | `.glb` / `.gltf` / `.obj` / `.stl` / `.ply` file |
| `cabinet_row` | |
| `light_panels` | |

**Common keys**

| key | meaning |
| --- | --- |
| `radio` | material: `metal`, `concrete`, `plasterboard`, `ceiling_board`, `wood`, `glass`; sets kappa and wall transmission |
| `kappa` | override of the material's backscatter |
| `temperature_c` | object temperature for the thermal camera |
| `occlude: false` | not a radar occluder |
| `hide_in_3d` | hidden in the 3D view only |
| `visual` | `texture` (Poly Haven id), `tile_m`, `color`, `roughness`, `tint` |

`walk_area` and floor areas limit where random walks and the path planner go (`set_room_size` moves the walk-area
edges that touched the resized walls). The planner keeps 0.3 m from obstacles; `route()` returns None when no such
path exists.

Anything named `chair`, `couch`, `sofa`, `bench` or `stool` is sittable in drive mode. Its facing is worked out from its
backrest.

### 8.2 Three ways to create one

1. **GUI scene editor**
   - Load a preset or a built-in environment.
   - Resize the room.
   - Add walls (two clicks), doors (click next to a wall), furniture (desk / chair / shelf / table / couch), boxes and
     imported meshes.
   - Move / turn / scale objects with the gizmo; set material, kappa and temperature in the inspector.
   - *Save environment as...* writes `configs/environments/<name>.json` and points the current config at it.
   - *Save config* keeps the sensors and scenario with it.
2. **JSON by hand**: copy `discosim/env/specs/gesture_table.json`, edit it, and reference it with
   `environment: configs/environments/my_lab.json`. Run `python -m discosim.env.assets <name>` once to fetch the textures.
3. **Python** (same operations the editor uses, `discosim/env/editing.py`):

```python
import copy, json
from discosim.env.environment import Environment
from discosim.env import editing as ed

env = Environment.load("gesture_table")
spec = copy.deepcopy(env.spec)
ed.set_room_size(spec, 6.0, 5.0, 2.8)                        # origin corner fixed
ed.add_wall(spec, (2.0, -2.0), (2.0, 1.0), thickness=0.12, radio="plasterboard")
ed.add_door(spec, "wall", offset=1.0, width=0.9, open_deg=45)
ed.add_furniture(spec, "couch", (3.5, 1.5), yaw_deg=180)      # desk | chair | shelf | table | couch
ed.add_box(spec, (4.5, -1.0), size=(0.6, 1.2, 1.9), radio="metal", name="cabinet")
ed.add_mesh(spec, "my_robot.glb", (1.0, 1.0), target_height_m=0.5, copy_to="assets/user")
spec["name"] = "my_lab"
json.dump(spec, open("configs/environments/my_lab.json", "w"), indent=1)
env.apply(spec)                                               # rebuild only what changed (or engine.set_environment(spec))
```

Other editing helpers: `delete`, `duplicate`, `paste`, `translate`, `set_frame` (centre / yaw / size), `nearest_wall`,
`doors_of`, `add_floor` (extra walkable slab), `restore_room_walls`.

To use the new environment, put `environment: configs/environments/my_lab.json` in a config / preset, place the
sensors (the GUI writes their poses when you Save config), add a scenario, and Record or run the API
([section 10](#10-python-api)).

---

## 9. Scenarios and motion

### 9.0 Idle micro-motion (the body is never frozen) - `avatar/idle.py`

A held or mocap pose is perfectly still: the 3D view looks dead and, after the radar's static-clutter removal (MTI), a
standing or seated person vanishes from the range-Doppler map. Real people breathe, sway and look around. `IdleMotion`
adds these motions on top of every pose (drive mode and scripted scenarios; the seated gesture operator keeps its own
`gesture.BODY_MOTION`). It is a deterministic function of time (seeded), so all sensor processes see the same body, and it
is fully parameterised and logged, so it can be modelled, randomised or regressed out after collection.

| component | what moves | default (per person, drawn once from the range) | radar effect |
| --- | --- | --- | --- |
| breath | Spine2 sub-tree extends (chest rises), shoulders lift; inhale 42 % / exhale 58 %, rate variability 8 % (0.01-0.05 Hz) | 12-18 /min, 0.55-0.9 deg chest (~3-5 mm), 0.5-1.0 deg shoulders | breathing line at 0.2-0.3 Hz, mm displacement |
| heart | same axis | 60-80 /min, 0.035 deg (~0.2 mm) | cardiac micro-Doppler (tiny) |
| sway | standing: whole body about the ankle midpoint (pitch + roll); seated: upper body about the hips (x 0.5) | RMS 0.25-0.45 deg, 5 sines in 0.05-0.45 Hz (~5-10 mm at the hips) | slow body Doppler |
| shift | standing weight shifts, trunk counter-rolls 60 % | every 5-14 s, 0.8-1.6 deg roll over 0.8-1.6 s (1.5-3 cm sideways) | occasional larger events |
| look | gaze shifts of neck (35 %) + head (65 %), min-jerk; 35 % back to straight ahead | every 1.5-5 s, yaw sd 17.5 deg (max 35), pitch sd 5 deg (max 10), 0.25-0.5 s | head micro-Doppler bursts |
| arms | slow upper-arm swing / abduction (standing) | RMS 1-2 deg, 0.03-0.25 Hz | small |

Weights: breath and heart always run (also while walking); sway, shifts, looking and arms ramp in ~1 s after the body comes
to rest (`idle_mode(t)` of the motion source -> mode stand / sit / floor / move and a weight 0..1) and drop while it walks,
turns or plays an action. On the floor: breath, heart and looking only.

Config (`SimConfig.idle_motion`, saved with the config): `{}` = defaults on; `{"enabled": false}`; `{"scale": 2.0}`;
`{"seed": 3}` (other person-parameters); per component, e.g. `{"breath": {"rate_bpm": [16, 20]}, "look": {"interval_s": [3, 8]}}`.
GUI: *Character > Natural idle motion* and *Idle motion strength*. Python: `engine.set_idle_motion({...})`.
Logged: `meta.idle_motion` (the per-person values actually used + the full config) and per radar frame in the ground truth
`tracks[0].idle` = mode, weight, breath (0..1), breath_phase, breath_rate_bpm, heart_rate_bpm, chest_disp_mm,
sway_pitch_deg / sway_roll_deg, shift_roll_deg, head_yaw_deg / head_pitch_deg. With it on, a standing body changes the IF
signal frame to frame about 8 dB above the noise floor (vertex speed ~13 mm/s mean) instead of not at all.

### 9.1 Motion sources

Three motion sources drive the body: a **scripted scenario** (`avatar/motion.Scenario`), the **keyboard drive**
(`avatar/teleop.Teleop`) and the legacy procedural walker.

**Scenario spec** (engine form)

```python
spec = {"start": {"pos": [4.0, 0.0], "heading_deg": 180},
        "steps": [{"action": "walk", "target": [2.5, 0.5]},                       # walk / walk_slow / jog to a point
                  {"action": "wave", "target": [2.0, 0.2], "face": "radar"},       # go there, then play the clip
                  {"action": "sit_stand_143_18", "target": [0.72, 0.0], "face": 180.0, "from_s": 2.067, "play_s": 0.05},
                  {"action": "gestures", "gestures": {"classes": ["Push", "Pull", "Hold"], "reps": 2, "seed": 0,
                                                      "protocol": "sweep"}}],
        "pad_end_s": 0.6}
```

| step key | meaning |
| --- | --- |
| `action` | a label or clip from `assets/mocap_cmu/index.csv`: walk, walk_slow, jog, wave, wave_point, drink, pick_up, pick_up_carry, sit_stand, sit_stretch, stand_up, exercise, fall, stumble_walk, walk_turn90, walk_turn_back |
| `target` | where to go first |
| `face` | `radar`, `path` or degrees |
| `from_s`, `play_s` | play part of a clip; the last pose is held (a seated operator) |
| `gestures` | right-hand gestures towards the radar rig: Push, Pull, Swipe_Left / Right, Circle_CW / CCW, Hold; protocol `stroke` (quick) or `sweep` (slow, like the real drive clips); seeded takes |

Paths are planned around furniture and through doors. Labels per segment come from `scenario.labels()`.

The GUI config form (`steps: [{action, loco, x, y, face_radar}]`) is converted to this form when you press Play / Record.

**Random walks**:

```bat
python -m discosim.scenarios.random_walk --config configs/presets/241randomwalk.yaml --clips 20 --waypoints 4 --seed 0
```

The walks are collision-free and recorded with every modality; `--dry-run`, `--gait walk` and `--modalities ""` are
available. In the GUI use Scenario > Random walk.

**Keyboard drive**: see [section 3](#3-the-gui). In Python:

```python
tp = engine.start_drive((2.0, 0.0), heading=3.14)            # body stands there
tp.steer(t, 1.2, 0.3)                                        # target speed m/s, turn rate rad/s (rate-limited; call every ~30 ms)
tp.action(t, "wave")                                         # wave | drink | pick_up | point | exercise | fall | sit_floor | sit
from discosim.avatar.teleop import seats, seat_spot, sit_start
s = seats(engine.env)[0]; pt, heading, dist = seat_spot(s, tp.state(t)[:2])
tp.action(t, "sit", pos=sit_start(tp.th, pt, heading), heading=heading, blend_in=0.8)
tp.action(t2, "up")                                          # stand / get up
d = tp.to_dict()                                             # replayable (sensor processes, Save drive)
tp.freeze(t_end)                                             # drive becomes a fixed-length motion (Record)
```

---

## 10. Python API

### 10.1 Configs and the sensor registry

```python
from discosim.core.config import SimConfig, RadarConfig, CameraConfig, bgt60
from discosim.core import registry

cfg = SimConfig.load("configs/presets/raum241.yaml")              # YAML / JSON, explicit or registry form
cfg.radars = [registry.make("iwr6843isk_people_8m", name="radar1", position=[3.0, 5.95, 0.9], look_at=[3.0, 9.0, 1.0]),
              bgt60("radar2", profile="gesture", position=[3.3, 5.95, 0.82], look_at=[3.3, 9.0, 1.0])]
cfg.camera.width, cfg.camera.hfov_deg = 320, 70
cfg.thermal.enabled = False
cfg.timing = {"profile": "realistic"}
cfg.save("configs/my_setup.yaml")

registry.ids("radar"); registry.search("ti 77 ghz"); registry.get("awr1843boost_usrr")["published"]
print(cfg.radars[0].summary()); registry.check()                 # [] = every preset consistent
```

Registry form in YAML:

```yaml
environment: raum241_sample
character: rb_female_adult_05
sensors:
  radars:
    - {sensor: bgt60tr13c_safe, name: radar1, position: [2.7, 5.95, 0.82], look_at: [2.7, 9.0, 1.0]}
    - {sensor: iwr6843isk_people_8m, name: radar2, position: [3.3, 5.95, 0.90], look_at: [3.3, 9.0, 1.0]}
  camera: {sensor: rgb_webcam_224, position: [3.0, 5.97, 0.90], look_at: [3.0, 9.0, 1.25]}
  depth: {sensor: depth_rgbd_224, enabled: true}
  thermal: {sensor: thermal_lwir_160, enabled: true}
timing: {profile: ideal}
devices: {radar: auto, sionna: auto}
```

### 10.2 SimEngine

```python
from discosim.engine import SimEngine
e = SimEngine(cfg)                     # environment, character, radars (fast model + DSP); cameras created lazily
e.set_scenario(spec)                   # or e.start_drive(pos, heading); returns the motion source
```

**Continuous API**: any time, any order. The GUI timeline uses it.

| call | returns |
| --- | --- |
| `e.body(t, with_velocity=False)` | vertices (N, 3) [, velocities] |
| `e.radar_frame(name, t, verts=None, vel=None, points=True)` | `{raw, rd_db, rd32?, points, range_profile_*, doppler_profile_db, n_scatterers, t, compute_ms}` |
| `e.render_camera(t=None, verts=None, kind="rgb")` | image; kind is `rgb`, `rgb_fast`, `depth` or `thermal` (needs OpenGL) |
| `e.state_at(t)` | ground truth + every radar at t (joints, boxes, contacts, detections) |
| `e.labels_at(t)`, `e.labels()`, `e.duration` | action label at t, segments, scenario length |

**Discrete sim contract** (capture, RL, CI):

```python
ws = e.reset(seed=0, t0=0.0)              # clock -> t0, radar noise re-seeded, DSP history cleared -> WorldState
for _ in range(100):
    ws = e.step(dt=0.1)                   # default dt = one frame of the fastest radar
    obs = e.observe()                     # {"rd@radar1", "rd32@radar1" (BGT), "points@radar1", ..., "gt": [...]}
obs = e.observe(["radar1", "rgb", "depth"])
ws = e.step({"human": {"v": 1.0, "omega": 0.3}})   # actions steer a drive actor (start_drive first)
ws.to_dict()   # {t, seed, step, actors: [{track_id, class, label, pose: {pelvis_xyz, yaw_rad}, bbox3d}], gt_schema}
```

The same seed gives bit-identical bodies and radar frames, and `N x step(dt)` equals `body(t0 + N dt)`.

**Changing things at run time**

| call | effect |
| --- | --- |
| `e.set_radar(radar_cfg)` | replace one radar (same name) |
| `e.rebuild_radars()` | rebuild every radar after editing `cfg.radars` |
| `e.set_environment(spec)` | apply an edited environment (only changed objects rebuild) |
| `e.set_character(name_or_path, height_m=None)` | switch the body (radars and renderers rebuilt, scenario re-grounded) |
| `e.set_drive(teleop_or_dict)` | use a drive as the motion source |

**Recording and Sionna**

```python
out, stem = e.record("D:/data/my_set", index=0, duration=None, label="gen", camera=True,
                     modalities=["rgb", "depth", "thermal"], hdf5=True)      # one synchronized clip
proc = e.export_sionna("D:/data/my_set_sionna", index=0, wait=True)       # ray-traced radar of the same motion
```

### 10.3 Characters, environments, drive

```python
import numpy as np
from discosim.avatar import characters
characters.available()                       # [{name, path, height_m, kind, credit}]
path, h = characters.resolve("rb_male_adult_08")
from discosim.avatar.skinned import Avatar
av = Avatar(characters.path_of("rb_male_adult_08"), 1.80)   # standalone body: av.surface(source, t), av.pose_source(...)
from discosim.env.environment import Environment
env = Environment.load("raum241_sample"); env.occluders(); env.radar_facets(); env.walk_bounds()
from discosim.scenarios.random_walk import Planner, random_walk_spec
spec = random_walk_spec(env, np.random.default_rng(0), waypoints=4, radar_xy=(2.7, 5.95))
route = Planner(env).route((1.0, 1.0), (4.0, 8.0))          # points around furniture / through doors; None = unreachable
```

### 10.4 Batch gesture datasets

```bat
python -m discosim.tools.gesture_clips --out D:/data/gestures/seed00 --seed 0 --reps 25 --idle 25 --modalities all ^
       --character rb_female_adult_05 [--protocol sweep] [--classes Push,Pull,Hold] [--snr-cap 30 --nf 32]
python -m discosim.tools.gesture_batch --out ..\Crossattention\artifacts\simreal\sim_clips_all ^
       --characters rocketbox --seeds-per 3 --first-seed 20 --lanes 4 -- --reps 25 --idle 25 --modalities all
python -m discosim.tools.clip_sheet D:/data/gestures/seed00               :: contact sheet of a folder
```

- `gesture_clips` writes gestureEdge-format clips: `Push/ Pull/ Palm_Hold/ Idle/ NNNN.npz` with radar1 / radar2 rd32
  windows, labels, timestamps, rgb / depth / thermal, joints, palm target, body / hand boxes and meta.
- `gesture_batch` runs seeds x characters in parallel lanes. It is resumable: finished seeds are skipped and half-written
  ones redone.

---

### 10.5 Infineon 60 GHz radar gesture data set (real BGT60TR13C recordings, 8 people, 6 rooms)

`discosim/ifx/` recreates the public Infineon data set (Seifi, Sukianto, Carbonelli, IEEE DataPort 2024,
doi:10.21227/s12w-cc46, CC BY 4.0): 5 full-arm gestures (Push, SwipeLeft, SwipeRight, SwipeUp, SwipeDown), one per 3 s
recording (100 frames at 33.3 Hz, 3 RX x 32 chirps x 64 samples, 58.5-62.5 GHz), person 0.6 / 0.8 / 1.0 m from the radar
at -30 / 0 / +30 deg, radar 0.95-1.35 m high. Simulated takes use sensor preset `bgt60tr13c_ifx_gesture`, scene
`ifx_meeting_room`, the `ifx_*` arm gestures (right arm, palm target in front of the shoulder) and, as an extra class,
Background (idle or random arm movement). Real and simulated IF go through the same live BGT DSP into 3 x 32 x 32
tensors; simulated takes also carry RGB / depth / thermal from DiscoSim's own camera sensors (camera on the radar).

```bash
python -m discosim.tools.ifx_verify --real <60ghzFMCW\fulldata>                         # 6 sim + 5 real takes, checked
python -m discosim.tools.ifx_clips --out <dir>/sim --reps 5 --batch-size 42 --batch next   # one small batch, all sensors
python -m discosim.tools.ifx_info --out <dir>                                              # README + config next to the data
python -m discosim.tools.ifx_calibrate targets --real <cache>/real --out outputs/ifx/calibration   # recalibrate (optional)
python -m discosim.tools.ifx_calibrate run --out outputs/ifx/calibration && python -m discosim.tools.ifx_calibrate write --out outputs/ifx/calibration
python -m discosim.tools.ifx_real --data <60ghzFMCW\fulldata> --out outputs/ifx/real      # all real recordings
```

Simulated takes are written twice, `<out>/sync/` (one clock) and `<out>/async/` (own sensor clocks, aligned to radar1
with per-stream timestamps). All write `<Class>/<name>.npz` (radar1, radar2 + radar2_miss, label, t, meta; sim also rgb, depth [mm], thermal [deg C], joints,
stroke, optional raw) for `Crossattention/explore_dataset.py --data <out>`. Noise, front-end effects, gesture tempo / size and placement are calibrated against the real training people
(`tools/ifx_calibrate.py`, `discosim/ifx/calibration.json`; docs/CHANGELOG.md 0.15.0). Assumptions to check against the data:
swipe left / right = the person's own left / right; camera co-located with the radar (the data set has no camera).

## 11. Datasets and output layout

`engine.record()` (GUI Record) writes the files below via `io/recorder.py`:

```text
<out>/radar/NN.npy            rd32 of the first radar (BGT HAR contract, [T, 3, 32, 32])
<out>/radar1/NN.npy ...       rd32 per BGT radar          <out>/rd_<radar>/NN.npy   full RD (radars without rd32)
<out>/raw_<radar>/NN.npy      IF cubes (float16 real, complex64 complex IF)
<out>/camera|depth|thermal/NN.npy, <out>/labels/NN.json (intrinsics, 2D boxes, visibility, action per camera frame)
<out>/gt/NN.json              GT schema 1 per radar frame: t_capture, t_host, tracks [{track_id, class, label, pose, bbox3d,
                              bbox2d, visible, idle}]
<out>/meta/NN.json            radar configs, products, timestamps, frame labels, segments, scenario, timing
<out>/h5/clip_NN.h5           everything in one HDF5 (canonical)       <out>/bundle/clip_NN.npz   compact bundle
```

**Session recording (GUI ● REC)** writes the same clip for the recorded interval only (`engine.record(..., start=t0,
duration=t1 - t0)`, timestamps are sim times) to `outputs/recordings/<label>_<YYYYmmdd_HHMMSS>/`, plus `session/`
(`io/session.py`):

```text
session/README.md           the layout below
session/timeline.json       t_start / t_stop, wall clock, frame counts, version, GUI state
session/config.json         full SimConfig (radars, cameras, timing, idle motion, character, environment)
session/environment.json    environment spec        session/world.json   objects (bounds, centre / size / yaw, material,
                            kappa, temperature, occluder slabs), room, floor regions, seats, interaction zones
session/sensors.json        every sensor in world coordinates (position, look_at, forward / left / up), chirp / DSP config,
                            camera intrinsics
session/character.json      body: skeleton joint names, parents, rest positions, height, mesh size
session/motion.json         drive commands + actions or the scenario spec, label segments inside the session
session/idle_motion.json    idle micro-motion parameters used + model description
session/world_states.jsonl  per radar frame: t, GT track (pelvis, yaw, 3D box, label, idle state), all joints [m, world]
```

**Product names** (recordings, `observe()`, model link): `rd@<radar>`, `rd32@<radar>`, `raw@<radar>`,
`points@<radar>`, `rgb@camera_rgb`, `depth@depth`, `thermal@thermal`, `gt`.

---

## 12. Model sessions and streaming

The simulator never loads a model.

**Running a session**

- A session (`python model_session.py --config configs/model_config.yaml [--host ...] [--headless] [--csv out.csv]`,
  or GUI Run > Attach model) connects to the **model link**, announces its inputs (`rd32@radar1`, `rgb@camera_rgb`, ...),
  receives synchronized samples, and sends probabilities back.
- The results are shown in the Models tab and State @ t_k.
- Ports: data PUB `5556` (topic `sample/<trigger>`), control ROUTER `5557` (`hello`, `beat`, `result`, `bye`).
- Frameworks: `crossattention | torchscript | onnx`.
- `python -m discosim.tools.export_har_model` exports and cross-checks the three backends.

**model_config.yaml**

```yaml
framework: crossattention
model_path: ../Crossattention/artifacts/best_multimodal_crossattention.pt
device: cuda
trigger: radar1
inputs:
  - {name: radar, kind: rd32, source: radar1}
  - {name: camera, kind: rgb, source: camera_rgb, normalize: minus1_1}
label_map: {walk: walking, wave: waving}
```

**Streaming**: `io/streaming.py` publishes `[topic, json header, array frames]`; `decode()` reads them back. A ROS 2
bridge exists (`io/ros2_bridge.py`, untested without rclpy).

---

## 13. Tests, CI / CD

| what | command | output |
| --- | --- | --- |
| tests | `python -m discosim.tests [--slow]` | PASS / FAIL per check |
| CI seed | `python -m discosim.ci.seed [--tests all]` | `outputs/ci/seed_<t>/report.json` |
| CI smoke | `python -m discosim.ci.smoke [--preset ...] [--model auto\|require\|off] [--render auto\|require\|off]` | `outputs/ci/smoke_<t>/` |
| smoke matrix | `run_ci_smoke.bat --matrix` | B-HAR + B-PEOPLE |
| executable | `python scripts/release/build_release.py --scope full --window --verify` (or download a release, docs/RELEASES.md) | `dist/DiscoSim-<v>-full-gui-<os>-x64/discosim-cli smoke \| seed \| verify` |
| GitHub | `.github/workflows/ci.yml` | seed, then the smoke matrix (CPU, Xvfb); artifacts uploaded |

**Smoke stages**: boot -> preset -> sim -> model -> bench -> capture -> report.

- **sim**: the radar output must be finite, and the body must be seen by some radar.
- **model**: latency and top class.
- **bench**: per-stage ms, sim speed, RSS, GPU memory.
- **capture**: scene top view, RD per radar, RGB.

The smoke run writes `report.json`, `report.md`, `smoke.log` and PNGs, and keeps partial artifacts on failure.

**Exit codes**

| code | meaning |
| --- | --- |
| 0 | pass |
| 1 | fail (with the last stage named) |
| 2 | infrastructure skip (e.g. `--model require` without weights) |

`--inject-failure <stage>` checks that CI turns red.

---

## 14. Devices and performance

Which process runs each part, and the libraries, are under [Technology](#technology).

| component | runs on |
| --- | --- |
| radar IF synthesis | torch CUDA if available (`devices: {radar: auto\|cuda\|cpu}`), else numpy |
| DSP, skinning, IK, planner | CPU (numpy) |
| 3D view, RGB / depth / thermal | OpenGL of whichever GPU Windows gives `python.exe`. For the NVIDIA GPU: Windows Settings > Display > Graphics > add the env's `python.exe` > High performance |
| Sionna RT | Dr.Jit CUDA or LLVM |
| model sessions | their own `device:` |

- The console prints the device per component at start, and the Resources tab shows the live load.
- `python -m discosim.tools.bench_devices` times everything on every device and writes recommendations.

---

## 15. Limits, credits

**Limits**

- Fast-model physics: Lambertian facets, first-order planar multipath, static clutter cached (the body does not shadow
  the room), coarse hands for near-field gestures (the real Pull contrast is not reached).
- Kinematic body (no contact physics); procedural gestures (no recorded hand motion, no finger articulation, no
  Palm_Tilt).
- Thermal and absolute radar levels are not calibrated against hardware.
- TDM radars synthesise TX1 only.
- Getting up from a fall / the floor in drive mode plays the clip backwards.

Fidelity numbers and the paper's issue list: `docs/ARCHITECTURE.md`, `docs/REQUIREMENTS_1.md`.

**Credits** (`CREDITS.md`)

- Character "Dad-bod Animation Producer" by trever.stewart (CC-BY-4.0).
- Microsoft Rocketbox avatars (MIT; Gonzalez-Franco et al. 2020).
- CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, NSF EIA-0196217).
- Poly Haven (CC0).
- TI design guides TIDUE71 / TIDUD36 for the TI chirp presets.
- The radar synthesis follows AuRaSim (arXiv 2610.37403, related work; no code from it is used). Where that name occurs in the tree: [AuRaSim](#aurasim).
