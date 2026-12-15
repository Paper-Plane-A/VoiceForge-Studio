param(
    [string]$SourcePackageRoot = $env:GSV_ROOT,
    [string]$OutputDir = "",
    [switch]$CreateArchive,
    [string]$ArchivePath = ""
)

$ErrorActionPreference = "Stop"
$StudioSrc = Split-Path -Parent $PSScriptRoot

if (-not $SourcePackageRoot) {
    $SourcePackageRoot = $StudioSrc
}
if (-not $OutputDir) {
    $OutputDir = Join-Path (Split-Path -Parent $StudioSrc) "VoiceForge_AllInOne_Release"
}
if (-not (Test-Path -LiteralPath (Join-Path $SourcePackageRoot "GPT_SoVITS"))) {
    Write-Error "找不到源 GPT-SoVITS 整合包目录: $SourcePackageRoot"
    exit 1
}

$SrcFull = [System.IO.Path]::GetFullPath($SourcePackageRoot).TrimEnd("\")
$OutFull = [System.IO.Path]::GetFullPath($OutputDir).TrimEnd("\")
$Qualifier = Split-Path -Qualifier $OutFull
$DriveInfo = [System.IO.DriveInfo]::new($Qualifier)
$FreeGB = [math]::Round($DriveInfo.AvailableFreeSpace / 1GB, 2)
$MinRequiredGB = if ($CreateArchive) { 60 } else { 36 }
if ($FreeGB -lt $MinRequiredGB) {
    Write-Error "目标磁盘 $Qualifier 可用空间不足：当前仅剩 $FreeGB GB，需要至少 $MinRequiredGB GB。"
    exit 1
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " VoiceForge 全离线分享版打包器（自动剔除个人数据与隐私路径）" -ForegroundColor Cyan
Write-Host " 源整合包: $SourcePackageRoot"
Write-Host " 输出目录: $OutFull ($Qualifier 可用空间: $FreeGB GB)"
Write-Host "============================================================" -ForegroundColor Cyan

# Create a fresh directory. The Python helper also checks canonical paths and reparse points.
$PyBin = Join-Path $SrcFull "runtime\python.exe"
$Helper = Join-Path $PSScriptRoot "release_privacy.py"
$CopyArgs = @("-B", "-s", $Helper, $SrcFull, $StudioSrc, $OutFull)
if ($CreateArchive) {
    if (-not $ArchivePath) { $ArchivePath = "$OutFull.7z" }
    $ArchivePath = [System.IO.Path]::GetFullPath($ArchivePath)
    $CopyArgs += @("--archive", $ArchivePath)
}
if ((Test-Path -LiteralPath $OutFull) -or ($CreateArchive -and (Test-Path -LiteralPath $ArchivePath))) {
    throw "输出目录或压缩包已存在。请指定新的输出路径，不会删除已有文件。"
}
& $PyBin @CopyArgs
if ($LASTEXITCODE -ne 0) {
    throw "复制或隐私检查失败，未归档。请勿分享不完整的输出目录。"
}

Write-Host ""
Write-Host "纯净分享整合包已生成: $OutFull" -ForegroundColor Green

# 4. Optional 7-Zip archive creation
if ($CreateArchive) {
    $SevenZipCandidates = @(
        "7z.exe",
        (Join-Path $env:ProgramFiles "7-Zip\7z.exe"),
        (Join-Path $env:ProgramFiles "NVIDIA Corporation\NVIDIA App\7z.exe")
    )
    $SevenZip = $null
    foreach ($cand in $SevenZipCandidates) {
        $cmd = Get-Command $cand -CommandType Application -ErrorAction SilentlyContinue
        if ($cmd) {
            $SevenZip = $cmd.Source
            break
        }
        if (Test-Path -LiteralPath $cand) {
            $SevenZip = $cand
            break
        }
    }
    if (-not $SevenZip) {
        throw "未找到 7z.exe，无法自动创建压缩包，请手动压缩目录: $OutFull"
    }

    $ArchiveDir = Split-Path -Parent $ArchivePath
    if (-not [string]::IsNullOrWhiteSpace($ArchiveDir) -and -not (Test-Path -LiteralPath $ArchiveDir)) {
        New-Item -ItemType Directory -Force -Path $ArchiveDir | Out-Null
    }
    if (Test-Path -LiteralPath $ArchivePath) { throw "压缩包已存在，拒绝覆盖。" }
    Write-Host "正在使用 7-Zip 压缩归档: $ArchivePath" -ForegroundColor Cyan
    & $SevenZip a -t7z -m0=lzma2 -mx=3 -ms=256m -mmt=on -bsp1 "$ArchivePath" "$OutFull"
    if ($LASTEXITCODE -ne 0) {
        throw "7-Zip 压缩失败，退出码: $LASTEXITCODE"
    }
    Write-Host "压缩归档完成: $ArchivePath" -ForegroundColor Green
} else {
    Write-Host "你可以直接将该文件夹用 7-Zip / WinRAR 压缩，或加上 -CreateArchive 自动压缩为 .7z！" -ForegroundColor Yellow
}
