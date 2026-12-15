@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=%GSV_ROOT%"
if not defined TARGET (
    for /d %%G in ("%SCRIPT_DIR%..\GPT-SoVITS*" "%~d0\GPT-SoVITS*") do (
        if exist "%%~fG\GPT_SoVITS\" if exist "%%~fG\runtime\python.exe" (
            if defined TARGET (
                echo [ERROR] Multiple packages found. Set GSV_ROOT or pass an explicit folder.
                pause
                exit /b 1
            )
            set "TARGET=%%~fG"
        )
    )
)
if "%TARGET%"=="" (
    echo [ERROR] Pass the GPT-SoVITS folder as the first argument.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\deploy_to_package.ps1" -TargetGsvRoot "%TARGET%"
set "EXIT_CODE=%ERRORLEVEL%"
pause
exit /b %EXIT_CODE%
