$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$IntegrationRoot = Join-Path $ProjectRoot 'integrations\deepseek-harness'
$RequiredVersion = [Version]'22.19.0'
$PortableVersion = '24.19.0'
$RuntimeRoot = Join-Path $ProjectRoot '.runtime\deepseek-harness'
$PortableRoot = Join-Path $RuntimeRoot "node-v$PortableVersion-win-x64"
$PortableNode = Join-Path $PortableRoot 'node.exe'

function Get-NodeVersion([string]$NodePath) {
    return [Version]((& $NodePath --version).Trim().TrimStart('v'))
}

function Test-SupportedNode([Version]$Version) {
    return $Version.Major -ge 24 -or ($Version.Major -eq 22 -and $Version -ge $RequiredVersion)
}

$SystemNode = Get-Command node -ErrorAction SilentlyContinue
$NodePath = if ($SystemNode) { $SystemNode.Source } else { '' }
$NodeVersion = if ($NodePath) { Get-NodeVersion $NodePath } else { [Version]'0.0.0' }

if (-not (Test-SupportedNode $NodeVersion)) {
    if (-not (Test-Path -LiteralPath $PortableNode -PathType Leaf)) {
        $ArchiveName = "node-v$PortableVersion-win-x64.zip"
        $ReleaseBase = "https://nodejs.org/dist/v$PortableVersion"
        $DownloadPath = Join-Path ([System.IO.Path]::GetTempPath()) "$ArchiveName.$([guid]::NewGuid().ToString('N')).tmp"
        New-Item -ItemType Directory -Path $RuntimeRoot -Force | Out-Null
        try {
            Invoke-WebRequest "$ReleaseBase/$ArchiveName" -OutFile $DownloadPath
            $ChecksumText = (Invoke-WebRequest "$ReleaseBase/SHASUMS256.txt").Content
            $ArchivePattern = [Regex]::Escape($ArchiveName)
            $ChecksumMatch = [Regex]::Match(
                $ChecksumText, "(?m)^([0-9a-f]{64})\s+$ArchivePattern\s*$"
            )
            if (-not $ChecksumMatch.Success) {
                throw "Node.js 官方校验文件中缺少 $ArchiveName"
            }
            $ExpectedHash = $ChecksumMatch.Groups[1].Value.ToLowerInvariant()
            $ActualHash = (Get-FileHash -LiteralPath $DownloadPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($ActualHash -ne $ExpectedHash) {
                throw 'Node.js 便携包 SHA-256 校验失败'
            }
            Expand-Archive -LiteralPath $DownloadPath -DestinationPath $RuntimeRoot -Force
        }
        finally {
            if (Test-Path -LiteralPath $DownloadPath) {
                Remove-Item -LiteralPath $DownloadPath -Force
            }
        }
    }
    $NodePath = $PortableNode
    $NodeVersion = Get-NodeVersion $NodePath
}

if (-not (Test-SupportedNode $NodeVersion)) {
    throw "可用 Node.js 为 $NodeVersion；DeepSeek Harness 需要 22.19+ 或 24+。"
}

$CorepackCommand = Join-Path (Split-Path $NodePath) 'corepack.cmd'
if (-not (Test-Path -LiteralPath $CorepackCommand -PathType Leaf)) {
    throw "Node.js 安装中缺少 Corepack：$CorepackCommand"
}

Push-Location $IntegrationRoot
try {
    # pnpm installs the RC package's published peer graph consistently. Native
    # shell/subprocess surfaces are disabled, so lifecycle builds are omitted.
    & $CorepackCommand pnpm install --ignore-scripts --no-lockfile
    if ($LASTEXITCODE -ne 0) { throw "DeepSeek Harness 依赖安装失败：$LASTEXITCODE" }
    & $NodePath --check '.\src\plugin.js'
    if ($LASTEXITCODE -ne 0) { throw "Harness 插件语法检查失败：$LASTEXITCODE" }
    & $NodePath --check '.\src\live_clip_client.js'
    if ($LASTEXITCODE -ne 0) { throw "Harness 客户端语法检查失败：$LASTEXITCODE" }
    & $NodePath --test '.\test\client.test.js'
    if ($LASTEXITCODE -ne 0) { throw "Harness 插件测试失败：$LASTEXITCODE" }
    $env:LIVE_CLIP_DSH_NODE = $NodePath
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
    & $NodePath '.\node_modules\@deepseek-ai\dsh\lib\bin.js' --profile headless --patch $RenderedPatch --dump-config | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "DeepSeek Harness 配置校验失败：$LASTEXITCODE" }
}
finally {
    Pop-Location
}

Write-Host "DeepSeek Harness 规划试点环境已安装并通过配置校验（Node.js $NodeVersion）。"
