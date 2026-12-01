@echo off
REM Both HAR checkpoints on the same simulation (mic absent = audio branch masked), plus v1 with the GUI's --no-audio flag
REM (checks the gui_app fix); then a side-by-side table in sim_bench_out\compare\compare.md
REM   ci\sim_bench\run_compare.bat [minutes]
cd /d "%~dp0\..\.."
set PY="%USERPROFILE%\.conda\envs\lecture_radar_systems\python.exe"
if not exist %PY% set PY=python
set MIN=%1
if "%MIN%"=="" set MIN=2
echo [1/3] walking_bg_audio_v1, audio absent
%PY% ci\sim_bench\sim_bench.py --bench crossattention --minutes %MIN% --audio absent --out sim_bench_out\compare\v1
echo [2/3] walking_bg_audio_v1_A, audio absent
%PY% ci\sim_bench\sim_bench.py --bench crossattention --minutes %MIN% --audio absent --checkpoint artifacts\walking_bg_audio_v1_A\best_multimodal_crossattention.pt --out sim_bench_out\compare\v1_A
echo [3/3] walking_bg_audio_v1, GUI --no-audio flag (checks the gui_app fix)
%PY% ci\sim_bench\sim_bench.py --bench crossattention --minutes %MIN% --audio gui-no-audio --out sim_bench_out\compare\v1_gui_no_audio
%PY% ci\sim_bench\compare_reports.py sim_bench_out\compare\v1\latest\report.json sim_bench_out\compare\v1_A\latest\report.json sim_bench_out\compare\v1_gui_no_audio\latest\report.json
echo table: sim_bench_out\compare\compare.md
