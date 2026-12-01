<#
One-command DiscoSim environment (Windows): uv venv (.venv) from pyproject.toml + scene assets, then a check.
  powershell -ExecutionPolicy Bypass -File scripts\dev\bootstrap.ps1                  # GUI + model sessions, CPU torch
  powershell -ExecutionPolicy Bypass -File scripts\dev\bootstrap.ps1 -Cuda            # CUDA 12.4 torch
  powershell -ExecutionPolicy Bypass -File scripts\dev\bootstrap.ps1 -Extras render   # headless + camera; -Extras "" = core
  options: -Scenes "raum241_sample gesture_table lab_room"  -NoCheck
#>
param([string]$Extras = "gui,har", [switch]$Cuda, [string]$Scenes = "raum241_sample gesture_table lab_room", [switch]$NoCheck)
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "installing uv"; Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
  $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
$args_ = @("--extra", $(if ($Cuda) { "cu124" } else { "cpu" }))
foreach ($e in ($Extras -split "," | Where-Object { $_ })) { $args_ += @("--extra", $e.Trim()) }
Write-Host "[bootstrap] uv sync $($args_ -join ' ')"
uv sync @args_; if ($LASTEXITCODE) { exit $LASTEXITCODE }
foreach ($s in ($Scenes -split " " | Where-Object { $_ })) { uv run --no-sync python -m discosim.env.assets $s; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
if (-not $NoCheck) {
  uv run --no-sync python -m discosim seed --tests fast; if ($LASTEXITCODE) { exit $LASTEXITCODE }
  if ($Extras -match "render|gui") { uv run --no-sync python -m discosim smoke --seconds 4 --model off --render auto; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
}
Write-Host "[bootstrap] done. GUI: uv run discosim-gui   CLI: uv run discosim --help   (commit uv.lock if it changed)"
