@echo off
REM gestureEdge x DiscoSim benchmark on this PC (conda env lecture_radar_systems). DiscoSim: DISCOSIM_ROOT, else ..\DiscoSim or ..\..\DiscoSim.
REM   ci\sim_bench\run_sim_bench.bat                       all benchmarks (bgt GUI path, token model, Infineon POC), auto device
REM   ci\sim_bench\run_sim_bench.bat --bench tokens --minutes 2 --device cuda
REM   ci\sim_bench\run_sim_bench.bat --bench ifx --takes-per-class 4
REM   ci\sim_bench\run_sim_bench.bat --bench bgt          the GestureEdgeNet GUI-path bench only (3 simulated minutes)
REM   ci\sim_bench\run_sim_bench.bat --minutes 1 --device cpu
REM   ci\sim_bench\run_sim_bench.bat --pace realtime --sense-mode adaptive --minutes 2
REM   ci\sim_bench\run_sim_bench.bat --sim-only --minutes 1
REM Reports: sim_bench_out\index.html (start page) -> bgt sim_bench_out\latest, tokens sim_bench_out\tokens\latest, ifx sim_bench_out\ifx\latest; each: report.md (+ report.json, junit.xml, timeline.png, latency.png, profile_main.txt) and sim_bench_out\latest\
cd /d "%~dp0\..\.."
set PY="%USERPROFILE%\.conda\envs\lecture_radar_systems\python.exe"
if not exist %PY% set PY=python
%PY% ci\sim_bench\sim_bench.py %*
exit /b %ERRORLEVEL%
