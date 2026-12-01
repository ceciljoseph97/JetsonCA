@echo off
REM DiscoSim external model session (.venv, else the conda env lecture_radar_systems)
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\.conda\envs\lecture_radar_systems\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" model_session.py %*
