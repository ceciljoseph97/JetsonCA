@echo off
REM DiscoSim CI smoke run (REQUIREMENTS_1 Phase 2.0): boot -> preset -> sim -> model -> bench -> capture -> report
REM   run_ci_smoke.bat                                         B-HAR: Raum 241 + random walk, 2 x BGT60, HAR model if present
REM   run_ci_smoke.bat --preset configs/presets/241randomwalk_iwr6843.yaml      B-PEOPLE (TI IWR6843)
REM   run_ci_smoke.bat --matrix                                 both, one after the other
REM Exit 0 pass, 1 fail, 2 infrastructure skip; reports in outputs\ci\smoke_*\ (report.json, report.md, smoke.log, PNGs).
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\.conda\envs\lecture_radar_systems\python.exe"
if not exist "%PY%" set "PY=python"
if /I "%~1"=="--matrix" (
  "%PY%" -m discosim.ci.smoke --preset configs/presets/241randomwalk.yaml || goto :fail
  "%PY%" -m discosim.ci.smoke --preset configs/presets/241randomwalk_iwr6843.yaml || goto :fail
  exit /b 0
)
"%PY%" -m discosim.ci.smoke %*
exit /b %ERRORLEVEL%
:fail
exit /b %ERRORLEVEL%
