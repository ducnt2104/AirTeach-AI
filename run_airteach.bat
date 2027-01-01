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

rem 2. Uu tien khoi chay file .EXE doc lap neu da dong goi va moi hon main.py (bo qua neu goi --dev)
set "USE_DEV=0"
set "APP_ARGS="
for %%A in (%*) do (
    if /i "%%~A"=="--dev" (
        set "USE_DEV=1"
    ) else (
        set "APP_ARGS=!APP_ARGS! %%A"
    )
)
if "!USE_DEV!"=="0" (
    set "TARGET_EXE="
    if exist "%~dp0AirTeachAI.exe" set "TARGET_EXE=%~dp0AirTeachAI.exe"
    if not defined TARGET_EXE if exist "%~dp0dist\AirTeachAI\AirTeachAI.exe" set "TARGET_EXE=%~dp0dist\AirTeachAI\AirTeachAI.exe"
    if defined TARGET_EXE if exist "%~dp0main.py" (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "if ((Get-Item -LiteralPath '%~dp0main.py').LastWriteTime -gt (Get-Item -LiteralPath '!TARGET_EXE!').LastWriteTime) { exit 1 } else { exit 0 }" >nul 2>&1
        if errorlevel 1 (
            echo [DEV] Phat hien main.py moi hon ban .exe cu, chuyen sang chay ma nguon moi nhat...
            set "TARGET_EXE="
        )
    )
    if defined TARGET_EXE (
        echo [OK] Dang mo "!TARGET_EXE!" ...
        echo !APP_ARGS! | findstr /i /c:"--smoke-test" >nul 2>&1
        if not errorlevel 1 (
            "!TARGET_EXE!" !APP_ARGS!
            exit /b !ERRORLEVEL!
        )
        start "" "!TARGET_EXE!" !APP_ARGS!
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
            echo [RUST] Dang bien dich toi uu airteach_core_rs ^(--release^)...
            "!PY_CMD!" -m maturin develop --release --manifest-path "%~dp0rust_core\Cargo.toml"
        )
    )
)

echo [OK] Dang khoi chay AirTeach AI bang "!PY_CMD!" ...
"!PY_CMD!" "%~dp0main.py" !APP_ARGS!
exit /b %ERRORLEVEL%
