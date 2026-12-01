# simbench: DiscoSim benchmarks on the Jetson Orin

Runs the same simulation benchmarks as on the RTX 5090 PC and the RTX 3050 laptop, on the Jetson Orin
(Ubuntu 22.04.5, aarch64, JetPack CUDA torch). No live sensors are needed.

| repo | benchmarks | scenario |
|---|---|---|
| multimodalhar | `crossattention`: deployed HAR model through the GUI path; `har_sim`: 5-stream simulated-HAR model | Raum 241, 3 min; 14 takes in lab_room |
| gestureedge | `bgt`: GestureEdgeNet; `tokens`: hybrid token model, 7 timing conditions; `ifx`: Infineon CNN / TCN + judge | gesture table, 2 min; 30 IFX takes |

## Why the executable is built here

PyInstaller builds only for the machine it runs on, so an aarch64 executable cannot be made on the Windows PC. The
script builds both `sim_bench` executables on the Jetson with the environment that already has JetPack's CUDA torch,
then runs them. `torch`, `torchvision` and `numpy` are pinned to what the environment has, so pip never replaces them.

## Run

```bash
cd ~/JetsonCA && git pull
conda activate <env with JetPack torch>            # the one JetsonCA runs in (Python 3.10)
sudo nvpmodel -m 0 && sudo jetson_clocks           # full clocks, for numbers comparable to the PCs
chmod +x simbench/run_simbench_jetson.sh
./simbench/run_simbench_jetson.sh
```

The script:

1. clones or pulls DiscoSim (GitHub), multimodalhar and gestureedge (GitLab, asks for your login) into `~/aidisco_simbench`
2. checks Python / torch / CUDA and installs the missing packages (PyInstaller, VTK / pyvista, scipy, OpenCV headless, ...)
3. fetches the DiscoSim scene textures once
4. builds both executables (`<repo>/dist/<repo>-simbench-linux-arm64/sim_bench`)
5. runs them on the GPU with the same settings as on the PCs (`--device cuda --torch-profile`, 3 and 2 min)
6. copies the reports to `simbench/reports/<date>_jetson-orin/<repo>/sim_bench_out/` (start page `index.html`)

Then send the reports back to the PC:

```bash
git add simbench/reports && git commit -m "Jetson DiscoSim benchmarks" && git push
```

## If something fails

| problem | fix |
|---|---|
| GitLab clone fails (no access from the Jetson) | copy the three folders to `~/aidisco_simbench/` and run with `--no-pull` |
| PyInstaller build fails | `--python-only` runs `ci/sim_bench/sim_bench.py` from source, same benchmarks and reports |
| no display / VTK error | `sudo apt install xvfb` (used automatically without a display), or `--camera off` (radar only) |
| `har_sim` fails at the person detector | install JetPack's torchvision wheel matching the torch version |
| rerun without rebuilding | `--no-build` |

The whole run log is kept as `simbench/reports/<date>_jetson-orin_run.log`.
