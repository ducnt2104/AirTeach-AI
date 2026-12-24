@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title AirTeach AI - Bang Giang Day Thong Minh

echo ============================================================================
echo   AIRTEACH AI - KHOI CHAY BANG GIANG DAY THONG MINH
echo ============================================================================

rem 1. Kiem tra nhanh Visual C++ Runtime DLL
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" (
    if not exist "%~dp0_internal\vcruntime140_1.dll" (
        if not exist "%~dp0dist\AirTeachAI\_internal\vcruntime140_1.dll" (
            echo [CANH BAO] Chua tim thay vcruntime140_1.dll. Hay chay setup_and_build.bat de tu dong cai!
        )
    )
)

rem 2. Uu tien khoi chay file .EXE doc lap neu da dong goi (bo qua neu goi --dev)
set "USE_DEV=0"
if /i "%~1"=="--dev" set "USE_DEV=1"
if "!USE_DEV!"=="0" (
    set "TARGET_EXE="
    if exist "%~dp0AirTeachAI.exe" set "TARGET_EXE=%~dp0AirTeachAI.exe"
    if not defined TARGET_EXE if exist "%~dp0dist\AirTeachAI\AirTeachAI.exe" set "TARGET_EXE=%~dp0dist\AirTeachAI\AirTeachAI.exe"
    if defined TARGET_EXE (
        echo [OK] Dang mo "%TARGET_EXE%" ...
        if /i "%~1"=="--smoke-test" (
            "%TARGET_EXE%" %*
            exit /b %ERRORLEVEL%
        )
        start "" "%TARGET_EXE%" %*
        exit /b 0
    )
)

rem 3. Chon moi truong Python hop le (.venv truoc, fallback sang Python he thong)
set "PY_CMD="
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -c "import PySide6, numpy, cv2" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=%~dp0.venv\Scripts\python.exe"
)
if not defined PY_CMD (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined PY_CMD (
            "%%~P" -c "import PySide6, numpy, cv2" >nul 2>&1
            if not errorlevel 1 set "PY_CMD=%%~P"
        )
    )
)

if not defined PY_CMD (
    echo [LOI] Chua tim thay AirTeachAI.exe hoac moi truong Python co du thu vien!
    echo Hay chay "setup_and_build.bat" de tu dong cai dat moi truong, bien dich Rust core va dong goi .exe.
    if not defined AIRTEACH_NO_PAUSE pause
    exit /b 1
)

rem 4. Kiem tra loi Rust airteach_core_rs (tu dong build --release neu co Cargo + Maturin)
"!PY_CMD!" -c "import airteach_core_rs" >nul 2>&1
if errorlevel 1 (
    if exist "%~dp0rust_core\Cargo.toml" (
        where cargo >nul 2>&1
        if errorlevel 1 if exist "%USERPROFILE%\.cargo\bin\cargo.exe" set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
        where cargo >nul 2>&1
        if not errorlevel 1 (
            echo [RUST] Dang bien dich toi uu airteach_core_rs (--release)...
            "!PY_CMD!" -m maturin develop --release --manifest-path "%~dp0rust_core\Cargo.toml"
        )
    )
)

echo [OK] Dang khoi chay AirTeach AI bang "!PY_CMD!" ...
"!PY_CMD!" "%~dp0main.py" %*
exit /b %ERRORLEVEL%
