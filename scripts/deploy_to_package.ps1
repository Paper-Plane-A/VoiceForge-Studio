param(
    [string]$TargetGsvRoot = $env:GSV_ROOT
)

$ErrorActionPreference = "Stop"
$StudioSrc = Split-Path -Parent $PSScriptRoot

if (-not $TargetGsvRoot) {
    throw "请传入目标整合包目录或设置 GSV_ROOT。"
}
$TargetGsvRoot = (Resolve-Path -LiteralPath $TargetGsvRoot).ProviderPath.TrimEnd("\")
if ($TargetGsvRoot -eq $StudioSrc -or $TargetGsvRoot.StartsWith("$StudioSrc\", [StringComparison]::OrdinalIgnoreCase)) {
    throw "部署目标不能是当前源码目录或其子目录。"
}
if (-not (Test-Path -LiteralPath (Join-Path $TargetGsvRoot "GPT_SoVITS"))) {
    Write-Error "目标目录不是有效的 GPT-SoVITS 整合包目录: $TargetGsvRoot"
    exit 1
}

Write-Host "正在同步 VoiceForge Studio 到: $TargetGsvRoot" -ForegroundColor Cyan

$Folders = @("studio", "frontend", "engines", "models", "scripts")
foreach ($f in $Folders) {
    $src = Join-Path $StudioSrc $f
    $dst = Join-Path $TargetGsvRoot $f
    if ((Test-Path -LiteralPath $dst) -and ((Get-Item -LiteralPath $dst -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "拒绝写入目录联接 $dst"
    }
    if (Test-Path -LiteralPath $src) {
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        & robocopy $src $dst /E /XJ /XD "__pycache__" ".venv" ".git" "._____temp" ".cache" "*.tmp" /XF "*.log" "*.tmp" "*.bak" "direct_url.json" "*.incomplete" "*.part" "*.pyc" ".DS_Store" /R:2 /W:2 /NP /NFL /NDL | Out-Null
        if ($LASTEXITCODE -ge 8) {
            throw "同步模块 [$f] 失败，robocopy 退出码: $LASTEXITCODE"
        }
    }
}

$Files = @("一键启动_TTS工坊.bat", "清理个人数据并打包发布.bat", "README_使用指南.md", "LICENSE_开源声明.txt")
foreach ($file in $Files) {
    $src = Join-Path $StudioSrc $file
    if (Test-Path -LiteralPath $src) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $TargetGsvRoot $file) -Force
    }
}

Write-Host "安全部署完成！(未覆盖你的 GAG_config.json 与已训练权重)" -ForegroundColor Green
Write-Host "现在可以直接双击: $TargetGsvRoot\一键启动_TTS工坊.bat" -ForegroundColor Yellow
