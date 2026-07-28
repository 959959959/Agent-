param(
    [string]$Python = "python",
    [switch]$InstallPyInstaller
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $ProjectRoot

& $Python -m PyInstaller --version *> $null
if ($LASTEXITCODE -ne 0) {
    if (-not $InstallPyInstaller) {
        throw "PyInstaller is not installed. Re-run with -InstallPyInstaller."
    }
    & $Python -m pip install "pyinstaller>=6.10,<7"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller installation failed." }
}

& $Python -m PyInstaller --noconfirm --clean "packaging\live_clip_agent.spec"
if ($LASTEXITCODE -ne 0) { throw "Windows client build failed." }

Write-Host "Built: $ProjectRoot\dist\LiveClipAgent\LiveClipAgent.exe"
