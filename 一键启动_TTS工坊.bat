@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

set "VOICEFORGE_ROOT=%SCRIPT_DIR%"
set "PYTHONPATH=%SCRIPT_DIR%"
set "PY_BIN="
set "EXTRA_RT="

if exist "%SCRIPT_DIR%\runtime\python.exe" goto :USE_LOCAL_GSV
if exist "%SCRIPT_DIR%\..\runtime\python.exe" goto :USE_PARENT_GSV
if defined GSV_ROOT if exist "%GSV_ROOT%\runtime\python.exe" goto :USE_DEFAULT_GSV
for /d %%G in ("%SCRIPT_DIR%\..\GPT-SoVITS*" "%~d0\GPT-SoVITS*") do (
    if exist "%%~fG\runtime\python.exe" if exist "%%~fG\GPT_SoVITS\" (
        set "GSV_ROOT=%%~fG"
        goto :USE_DEFAULT_GSV
    )
)
where python >nul 2>nul
if %errorlevel%==0 goto :USE_SYS_PY
goto :NO_PYTHON

:USE_LOCAL_GSV
set "PY_BIN=%SCRIPT_DIR%\runtime\python.exe"
set "GSV_ROOT=%SCRIPT_DIR%"
set "EXTRA_RT=%SCRIPT_DIR%\runtime"
goto :RUN_STUDIO

:USE_PARENT_GSV
set "PY_BIN=%SCRIPT_DIR%\..\runtime\python.exe"
set "GSV_ROOT=%SCRIPT_DIR%\.."
set "EXTRA_RT=%SCRIPT_DIR%\..\runtime"
goto :RUN_STUDIO

:USE_DEFAULT_GSV
set "PY_BIN=%GSV_ROOT%\runtime\python.exe"
set "EXTRA_RT=%GSV_ROOT%\runtime"
goto :RUN_STUDIO

:USE_SYS_PY
set "PY_BIN=python"
goto :RUN_STUDIO

:NO_PYTHON
echo [ERROR] Python runtime not found. Put this folder inside your GPT-SoVITS root and retry.
pause
exit /b 1

:RUN_STUDIO
if not "%EXTRA_RT%"=="" set "PATH=%EXTRA_RT%;%PATH%"
echo [VoiceForge] Python: "%PY_BIN%"
"%PY_BIN%" -B -s "%SCRIPT_DIR%\scripts\launch_studio.py" %*
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] VoiceForge exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
