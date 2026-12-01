<#
Download a DiscoSim release bundle for Windows, check it, unpack it, run its self-test.
  powershell -ExecutionPolicy Bypass -File get_discosim.ps1 -List
  powershell -ExecutionPolicy Bypass -File get_discosim.ps1 [-Version 0.15.2|latest] [-Scope full|gesture|multimodal|radar-only]
      [-Headless] [-Cuda] [-Dir C:\tools] [-NoVerify] [-NoSelfTest]
Default: -Scope full with window (GUI). -Headless: CLI only (no Qt). -Cuda: CUDA torch (downloaded in parts, joined).
Checks: SHA-256 against the release's SHA256SUMS.txt; with the GitHub CLI (gh) installed, also the build attestation.
Private repo: $env:GITHUB_TOKEN = "..."
#>
param([string]$Version = "latest", [ValidateSet("full", "gesture", "multimodal", "radar-only")][string]$Scope = "full",
      [switch]$Headless, [switch]$Cuda, [string]$Dir = ".", [switch]$List, [switch]$NoVerify, [switch]$NoSelfTest)
$ErrorActionPreference = "Stop"
$Repo = if ($env:DISCOSIM_GH_REPO) { $env:DISCOSIM_GH_REPO } else { "ceciljoseph97/DiscoSim" }
$H = @{ Accept = "application/vnd.github+json" }; if ($env:GITHUB_TOKEN) { $H.Authorization = "Bearer $env:GITHUB_TOKEN" }
if ($List) {
  (Invoke-RestMethod -Headers $H "https://api.github.com/repos/$Repo/releases?per_page=50") | ForEach-Object {
    $b = ($_.assets.name | Where-Object { $_ -like "DiscoSim-*" } | ForEach-Object { $_ -replace '^DiscoSim-[^-]+-', '' -replace '-x64.*', '' } | Sort-Object -Unique) -join " "
    "{0}  {1}  {2}" -f $_.tag_name.TrimStart("v"), $_.published_at.ToString().Substring(0, 10), $b }
  exit 0
}
if ($Version -eq "latest") { $Version = (Invoke-RestMethod -Headers $H "https://api.github.com/repos/$Repo/releases/latest").tag_name.TrimStart("v") }
$Name = "DiscoSim-$Version-$Scope$(if (-not $Headless) { '-gui' })-windows-x64$(if ($Cuda) { '-cuda' })"; $Base = "https://github.com/$Repo/releases/download/v$Version"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null; Set-Location $Dir
Write-Host "DiscoSim $Version -> $(Join-Path (Get-Location) $Name)"
$ProgressPreference = "SilentlyContinue"
try { Invoke-WebRequest -Headers $H -Uri "$Base/$Name.zip" -OutFile "$Name.zip" }
catch {                                                    # large (CUDA) bundles: .part00, .part01, ... joined here
  $i = 0; $out = [IO.File]::Create((Join-Path (Get-Location) "$Name.zip"))
  try {
    while ($true) {
      $part = "$Name.zip.part{0:D2}" -f $i
      try { Invoke-WebRequest -Headers $H -Uri "$Base/$part" -OutFile $part } catch { break }
      $in = [IO.File]::OpenRead((Join-Path (Get-Location) $part)); $in.CopyTo($out); $in.Close(); Remove-Item $part; $i++
    }
  } finally { $out.Close() }
  if ($i -eq 0) { Remove-Item "$Name.zip"; Write-Error "no $Name in release v$Version (see -List)" }
  Write-Host "joined $i parts"
}
if (-not $NoVerify) {
  Invoke-WebRequest -Headers $H -Uri "$Base/SHA256SUMS.txt" -OutFile "SHA256SUMS.txt"
  $want = (Select-String -Path SHA256SUMS.txt -Pattern " $([regex]::Escape("$Name.zip"))$").Line.Split(" ")[0]
  $got = (Get-FileHash -Algorithm SHA256 "$Name.zip").Hash.ToLower()
  if (-not $want -or $want -ne $got) { Write-Error "CHECKSUM MISMATCH ($got vs $want) - do not use this download" }
  Write-Host "sha256 OK $got"
  if (Get-Command gh -ErrorAction SilentlyContinue) {
    gh attestation verify "$Name.zip" --repo $Repo
    if ($LASTEXITCODE) { if ($env:DISCOSIM_REQUIRE_ATTESTATION -eq "1") { Write-Error "ATTESTATION FAILED" } else { Write-Host "(no build attestation: private repository or older release; SHA-256 checked)" } }
  }
  else { Write-Host "(install the GitHub CLI 'gh' to also verify the build attestation)" }
}
Expand-Archive -Force "$Name.zip" -DestinationPath .
if (-not $NoSelfTest) { & ".\$Name\discosim-cli.exe" verify; if ($LASTEXITCODE) { Write-Error "self-test failed (exit $LASTEXITCODE)" } }
if ($Headless) { Write-Host "ready: $(Join-Path (Get-Location) "$Name\discosim-cli.exe") --help   (headless build)" }
else { Write-Host "ready: $(Join-Path (Get-Location) "$Name\DiscoSim.exe")   (tools: $Name\discosim-cli.exe --help)" }
