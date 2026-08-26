$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$IntegrationRoot = Join-Path $ProjectRoot 'integrations\deepseek-harness'
$RequiredVersion = [Version]'22.19.0'
$NodeCommand = Get-Command node -ErrorAction SilentlyContinue

if (-not $NodeCommand) {
    throw '未找到 Node.js。请先安装 Node.js 22.19+（或 24+ LTS），再重新运行此脚本。'
}

$VersionText = (& $NodeCommand.Source --version).Trim().TrimStart('v')
$NodeVersion = [Version]$VersionText
if (($NodeVersion.Major -eq 22 -and $NodeVersion -lt $RequiredVersion) -or
    $NodeVersion.Major -lt 22 -or $NodeVersion.Major -eq 23) {
    throw "当前 Node.js 为 $NodeVersion；DeepSeek Harness 需要 22.19+ 或 24+。"
}

Push-Location $IntegrationRoot
try {
    npm install --no-audit --no-fund --no-package-lock
    npm run check
    npm test
    $env:LIVE_CLIP_DSH_NODE = $NodeCommand.Source
    $PluginPath = ([System.Uri](Resolve-Path (Join-Path $IntegrationRoot 'src\plugin.js')).Path).AbsoluteUri
    $PatchTemplate = Get-Content (Join-Path $IntegrationRoot 'cordis.patch.yml') -Raw
    if (($PatchTemplate.Split('__LIVE_CLIP_DSH_PLUGIN__').Count - 1) -ne 1) {
        throw 'Cordis 配置中的插件占位符无效。'
    }
    $RenderedPatch = Join-Path $env:LOCALAPPDATA 'LiveClipAgent\deepseek-harness\live-clip.cordis.patch.yml'
    New-Item -ItemType Directory -Path (Split-Path $RenderedPatch) -Force | Out-Null
    $PatchTemplate.Replace('__LIVE_CLIP_DSH_PLUGIN__', $PluginPath.Replace("'", "''")) |
        Set-Content -LiteralPath $RenderedPatch -Encoding utf8
    $env:LIVE_CLIP_DSH_MODEL = 'deployment-check-only'
    $env:LIVE_CLIP_DSH_API = 'openai-completions'
    $env:LIVE_CLIP_DSH_BASE_URL = 'http://127.0.0.1:1/v1'
    $env:LIVE_CLIP_DSH_API_KEY = 'deployment-check-only'
    $env:DSH_TELEMETRY_DISABLED = '1'
    $env:DSH_PERMISSION_MODE = 'read-only'
    $env:DSH_HOME = Join-Path $env:LOCALAPPDATA 'LiveClipAgent\deepseek-harness'
    & $NodeCommand.Source '.\node_modules\@deepseek-ai\dsh\lib\bin.js' --profile headless --patch $RenderedPatch --dump-config | Out-Null
}
finally {
    Pop-Location
}

Write-Host 'DeepSeek Harness 规划试点环境已安装并通过配置校验。'
