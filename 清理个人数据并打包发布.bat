@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
set "SRC=%~1"
set "OUT=%~2"
if "%SRC%"=="" if exist "%SCRIPT_DIR%GPT_SoVITS\" set "SRC=%SCRIPT_DIR:~0,-1%"
if "%OUT%"=="" set "OUT=%SCRIPT_DIR%..\VoiceForge_AllInOne_Release"
if "%SRC%"=="" set "SRC=%GSV_ROOT%"
if not defined SRC (
    for /d %%G in ("%SCRIPT_DIR%..\GPT-SoVITS*" "%~d0\GPT-SoVITS*") do (
        if exist "%%~fG\GPT_SoVITS\" if exist "%%~fG\runtime\python.exe" (
            if defined SRC (
                echo [ERROR] Multiple packages found. Set GSV_ROOT or pass an explicit folder.
                pause
                exit /b 1
            )
            set "SRC=%%~fG"
        )
    )
)
if "%SRC%"=="" (
    echo [ERROR] Pass the GPT-SoVITS folder as the first argument.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\build_release_package.ps1" -SourcePackageRoot "%SRC%" -OutputDir "%OUT%" -CreateArchive
set "EXIT_CODE=%ERRORLEVEL%"
pause
exit /b %EXIT_CODE%
