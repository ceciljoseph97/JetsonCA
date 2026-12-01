@echo off
REM Simulation benchmark launcher (Windows). Runs ci\sim_bench\sim_bench.py on the pinned DiscoSim release:
REM   docker  if Docker Desktop is running: the DiscoSim runtime image, with this checkout mounted (nothing to install)
REM   uv      otherwise: a uv environment from pyproject.toml + uv.lock, DiscoSim from DISCOSIM_ROOT / a sibling folder /
REM           a cached clone of the pinned release (assets fetched once)
REM
REM   ci\sim_bench\sim_bench.cmd --minutes 2                 auto (docker, else uv)
REM   ci\sim_bench\sim_bench.cmd --uv --minutes 2            force uv;  --docker forces Docker;  --gpu = CUDA image / --device cuda
REM   ci\sim_bench\sim_bench.cmd --bundle                    build the install-free bundle (dist\<repo>-simbench-windows-x64.zip)
REM   then: start sim_bench_out\latest\index.html
setlocal EnableDelayedExpansion
set "HERE=%~dp0"
pushd "%HERE%..\.." & set "ROOT=!CD!" & popd
for /f "usebackq tokens=1,* delims==" %%a in ("%HERE%discosim.env") do (
  set "k=%%a"
  if not "!k:~0,1!"=="#" set "%%a=%%~b"
)
set MODE=auto
set GPU=0
set ARGS=
:parse
if "%~1"=="" goto parsed
if /I "%~1"=="--docker" (set MODE=docker& shift & goto parse)
if /I "%~1"=="--uv" (set MODE=uv& shift & goto parse)
if /I "%~1"=="--gpu" (set GPU=1& shift & goto parse)
if /I "%~1"=="--bundle" (set MODE=bundle& shift & goto parse)
set ARGS=!ARGS! %1
shift
goto parse
:parsed
if "%GPU%"=="1" if not "%MODE%"=="bundle" set ARGS=!ARGS! --device cuda
if "%MODE%"=="auto" (
  docker info >nul 2>&1 && (set MODE=docker) || (set MODE=uv)
)
echo [sim_bench] mode=%MODE%  DiscoSim %DISCOSIM_VERSION% ^(%DISCOSIM_SCOPE%^)

if "%MODE%"=="docker" (
  set "TAG=%DISCOSIM_VERSION%-%DISCOSIM_SCOPE%"
  set "GPUFLAG="
  if "%GPU%"=="1" (set "TAG=%DISCOSIM_VERSION%-%DISCOSIM_SCOPE%-cuda" & set "GPUFLAG=--gpus all")
  docker run --rm !GPUFLAG! -v "%ROOT%:/work" -w /work "%DISCOSIM_IMAGE%:!TAG!" python ci/sim_bench/sim_bench.py !ARGS!
  exit /b !ERRORLEVEL!
)

REM ---- uv
where uv >nul 2>&1 || (
  echo [sim_bench] installing uv ^(https://docs.astral.sh/uv/^)
  powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;!PATH!"
)
set "DS="
for %%c in ("%DISCOSIM_ROOT%" "%ROOT%\..\DiscoSim" "%ROOT%\..\..\DiscoSim") do (
  if not defined DS if not "%%~c"=="" if exist "%%~c\discosim\__init__.py" (pushd "%%~c" & set "DS=!CD!" & popd)
)
if not defined DS (
  set "DS=%ROOT%\.cache\discosim-%DISCOSIM_VERSION%"
  if not exist "!DS!\discosim\__init__.py" (
    echo [sim_bench] fetching DiscoSim v%DISCOSIM_VERSION% -^> !DS!
    git clone -q --depth 1 --branch "v%DISCOSIM_VERSION%" "%DISCOSIM_REPO%" "!DS!" || exit /b 1
  )
)
if not exist "%ROOT%\uv.lock" (
  echo [sim_bench] no uv.lock yet: resolving ^(commit the new uv.lock^)
  uv lock --project "%ROOT%" || exit /b 1
)
uv sync --project "%ROOT%" --locked --quiet || exit /b 1
for %%e in (%DISCOSIM_ENVIRONMENTS%) do (
  if not exist "!DS!\.assets_%%~e" (
    pushd "!DS!" & uv run --project "%ROOT%" --locked python -m discosim.env.assets %%~e && type nul > "!DS!\.assets_%%~e" & popd
  )
)
pushd "%ROOT%"
REM DiscoSim >= 0.16 behaves like the scoped build (as in CI)
set "DISCOSIM_PROFILE=%DISCOSIM_SCOPE%"
set "DISCOSIM_WINDOW=0"
if "%MODE%"=="bundle" (
  uv run --project "%ROOT%" --locked --with "pyinstaller>=6.6" python ci\sim_bench\build_bundle.py --discosim-root "!DS!" !ARGS!
) else (
  uv run --project "%ROOT%" --locked python ci\sim_bench\sim_bench.py --discosim-root "!DS!" !ARGS!
)
set RC=!ERRORLEVEL!
popd
exit /b !RC!
