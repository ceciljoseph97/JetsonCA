@echo off
REM DiscoSim Phase 1 CI seed: registry check + one frame per radar preset + unit tests -> outputs\ci\seed_*\report.json
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\.conda\envs\lecture_radar_systems\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m discosim.ci.seed %*
exit /b %ERRORLEVEL%
