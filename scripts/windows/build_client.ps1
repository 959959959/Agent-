param(
    [string]$Python = "",
    [switch]$InstallPyInstaller
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $ProjectRoot

if ([string]::IsNullOrWhiteSpace($Python)) {
    $Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python 3.13 build environment was not found at '$Python'. Create it with: py -3.13 -m venv .venv"
}

$PythonVersion = & $Python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($LASTEXITCODE -ne 0) {
    throw "Unable to read the build interpreter version from '$Python'."
}
$PythonVersion = "$PythonVersion".Trim()
if ($PythonVersion -ne "3.13") {
    throw "LiveClipAgent must be built with Python 3.13; '$Python' is Python $PythonVersion."
}

Write-Host "Build interpreter: $Python (Python $PythonVersion)"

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
