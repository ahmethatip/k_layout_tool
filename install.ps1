# install.ps1 — Install Series Resistance Extractor (2.5D FEM) into KLayout on Windows
$ErrorActionPreference = "Stop"

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$TargetDir = Join-Path $env:USERPROFILE "KLayout\salt\series_r_fem"

Write-Host "Installing series_r_fem into: $TargetDir" -ForegroundColor Cyan

if (Test-Path $TargetDir) {
    Remove-Item -Recurse -Force $TargetDir
}
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

Copy-Item -Path (Join-Path $RepoDir "grain.xml") -Destination $TargetDir
Copy-Item -Path (Join-Path $RepoDir "README.md") -Destination $TargetDir
Copy-Item -Recurse -Path (Join-Path $RepoDir "python") -Destination $TargetDir
Copy-Item -Recurse -Path (Join-Path $RepoDir "pymacros") -Destination $TargetDir
Copy-Item -Recurse -Path (Join-Path $RepoDir "tech") -Destination $TargetDir

Write-Host ""
Write-Host "Installed successfully!" -ForegroundColor Green
Write-Host "Restart KLayout and open:  Tools -> Series Resistance Extractor (2.5D FEM)...  (Ctrl+Shift+R)" -ForegroundColor Yellow
