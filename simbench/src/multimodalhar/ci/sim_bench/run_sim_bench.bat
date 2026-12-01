@echo off
REM Multimodal HAR x DiscoSim benchmark on this PC (conda env lecture_radar_systems). DiscoSim: DISCOSIM_ROOT, else ..\DiscoSim or ..\..\DiscoSim.
REM   ci\sim_bench\run_sim_bench.bat --minutes 3
REM   ci\sim_bench\run_sim_bench.bat --checkpoint artifacts\walking_bg_audio_v1_A\best_multimodal_crossattention.pt
REM   ci\sim_bench\run_sim_bench.bat --sim-only --minutes 1
REM Reports: sim_bench_out\latest\index.html (+ report.md, report.json, junit.xml, screenshots, run.gif, timeline.png, memory.png)
cd /d "%~dp0\..\.."
set PY="%USERPROFILE%\.conda\envs\lecture_radar_systems\python.exe"
if not exist %PY% set PY=python
%PY% ci\sim_bench\sim_bench.py %*
exit /b %ERRORLEVEL%
