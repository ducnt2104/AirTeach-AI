<#
.SYNOPSIS
    Automated 1-Click Windows Release Packaging Script for AirTeach AI.
.DESCRIPTION
    PowerShell 5.1 compatible release pipeline:
      Step 1: Runs Rust unit tests (`cargo test --release`) unless `-SkipTests`, builds
              `airteach_core_rs` release wheel via `maturin`, and installs it into `.venv`.
      Step 2: Checks `PACKAGER_ENGINE` (`nuitka` + MSVC `cl.exe` unless `-ForcePyInstaller`),
              with automatic fallback to `PyInstaller --noconfirm --clean AirTeachAI.spec`
              (`--onedir`) bundling `.pyd`, DLLs, 3D modules, Vietnamese NotoSans fonts,
              multi-size icons, and AI models into `dist\AirTeachAI\`.
      Step 3: Smoke-tests `dist\AirTeachAI\AirTeachAI.exe --smoke-test`, measuring real
              startup duration and requiring exit code 0.
      Step 4: Locates or auto-installs Inno Setup 6 (`ISCC.exe`), compiles
              `packaging\installer.iss` -> `dist\AirTeachAI_Setup.exe`, and copies the
              final installer to `AirTeachAI_Setup.exe` at the repository root.
.PARAMETER SkipTests
    Skip running `cargo test --release` before building the Rust extension wheel.
.PARAMETER ForcePyInstaller
    Force PyInstaller `--onedir` engine even if Nuitka and MSVC `cl.exe` are installed.
.PARAMETER SkipInstaller
    Skip Step 4 Inno Setup installer compilation.
#>
[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$ForcePyInstaller,
    [switch]$SkipInstaller
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  $Message" -ForegroundColor Cyan
    Write-Host "==================================================================" -ForegroundColor Cyan
}

function Assert-LastExitCode {
    param([string]$StepName)
    if ($LASTEXITCODE -ne 0) {
        throw "[FAILED] $StepName exited with code $LASTEXITCODE."
    }
}

function Find-IsccExecutable {
    $candidates = @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return $candidate
        }
    }
    $cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
    if ($null -ne $cmd -and $cmd.Source -and (Test-Path -LiteralPath $cmd.Source -PathType Leaf)) {
        return $cmd.Source
    }
    return $null
}

function Install-InnoSetup6 {
    Write-Host "[Installer] ISCC.exe not found in standard paths. Attempting automatic Inno Setup 6 installation..." -ForegroundColor Yellow

    # Attempt 1: winget per-user silent installation
    $wingetCmd = Get-Command "winget" -ErrorAction SilentlyContinue
    if ($null -ne $wingetCmd) {
        Write-Host "[Installer] Running winget install for JRSoftware.InnoSetup (user scope)..." -ForegroundColor Gray
        & winget install --id JRSoftware.InnoSetup --silent --accept-package-agreements --accept-source-agreements --scope user
        $foundAfterWinget = Find-IsccExecutable
        if ($null -ne $foundAfterWinget) {
            return $foundAfterWinget
        }
        Write-Host "[Installer] winget did not expose ISCC.exe immediately; falling back to direct official installer." -ForegroundColor Yellow
    }

    # Attempt 2: Official JRSoftware Inno Setup 6 GitHub Release download (with jrsoftware.org fallback)
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $installDir = Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6"
    $tempExe = Join-Path $env:TEMP ("airteach_innosetup6_" + [Guid]::NewGuid().ToString("N") + ".exe")
    $downloadUrl = "https://jrsoftware.org/download.php/is.exe"
    try {
        $releaseMeta = Invoke-RestMethod -Uri "https://api.github.com/repos/jrsoftware/issrc/releases/latest" -Headers @{ "User-Agent" = "AirTeachAI-Builder" } -TimeoutSec 30
        $asset = $releaseMeta.assets | Where-Object { $_.name -match "^innosetup-.*\.exe$" } | Select-Object -First 1
        if ($null -ne $asset -and -not [string]::IsNullOrWhiteSpace($asset.browser_download_url)) {
            $downloadUrl = $asset.browser_download_url
        }
    }
    catch {
        Write-Host "[Installer] GitHub release query unavailable; using fallback $downloadUrl" -ForegroundColor Yellow
    }

    try {
        Write-Host "[Installer] Downloading official Inno Setup 6 from $downloadUrl ..." -ForegroundColor Gray
        Invoke-WebRequest -Uri $downloadUrl -OutFile $tempExe -UseBasicParsing -TimeoutSec 120
        if (-not (Test-Path -LiteralPath $tempExe -PathType Leaf)) {
            throw "Downloaded Inno Setup installer file is missing at $tempExe"
        }

        $argList = "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /DIR=`"$installDir`""
        Write-Host "[Installer] Installing Inno Setup 6 silently into $installDir ..." -ForegroundColor Gray
        $proc = Start-Process -FilePath $tempExe -ArgumentList $argList -Wait -PassThru
        if ($proc.ExitCode -ne 0) {
            throw "Inno Setup 6 silent installer exited with code $($proc.ExitCode)."
        }
    }
    finally {
        if (Test-Path -LiteralPath $tempExe -PathType Leaf) {
            Remove-Item -LiteralPath $tempExe -Force -ErrorAction SilentlyContinue
        }
    }

    $found = Find-IsccExecutable
    if ($null -eq $found) {
        throw "Unable to locate ISCC.exe even after installing Inno Setup 6."
    }
    return $found
}

function Test-MsvcCompilerAvailable {
    $clCmd = Get-Command "cl.exe" -ErrorAction SilentlyContinue
    if ($null -ne $clCmd) {
        return $true
    }
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($vsPath)) {
            $clFound = Get-ChildItem -Path (Join-Path $vsPath "VC\Tools\MSVC") -Filter "cl.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -ne $clFound) {
                return $true
            }
        }
    }
    return $false
}

# ------------------------------------------------------------------------------
# Resolve Repository Paths & Tooling
# ------------------------------------------------------------------------------
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$MaturinExe = Join-Path $RepoRoot ".venv\Scripts\maturin.exe"
$CargoManifest = Join-Path $RepoRoot "rust_core\Cargo.toml"
$WheelsDir = Join-Path $RepoRoot "rust_core\target\wheels"
$SpecFile = Join-Path $RepoRoot "AirTeachAI.spec"
$DistAppDir = Join-Path $RepoRoot "dist\AirTeachAI"
$DistExe = Join-Path $DistAppDir "AirTeachAI.exe"
$IssFile = Join-Path $RepoRoot "packaging\installer.iss"
$DistSetupExe = Join-Path $RepoRoot "dist\AirTeachAI_Setup.exe"
$RootSetupExe = Join-Path $RepoRoot "AirTeachAI_Setup.exe"

if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
    throw "Python virtual environment not found at $VenvPython"
}

Push-Location $RepoRoot
try {
    $TotalTimer = [System.Diagnostics.Stopwatch]::StartNew()

    # Ensure multi-size Windows icon assets exist and are synced
    $IconScript = Join-Path $RepoRoot "packaging\generate_icons.py"
    if (Test-Path -LiteralPath $IconScript -PathType Leaf) {
        Write-Step "Pre-Step: Verifying Multi-Size Windows Icon Set"
        & $VenvPython $IconScript
        Assert-LastExitCode "packaging\generate_icons.py"
    }

    # --------------------------------------------------------------------------
    # STEP 1: Rust Core (`airteach_core_rs`) Test, Release Wheel & Venv Install
    # --------------------------------------------------------------------------
    Write-Step "Step 1: Building & Installing Rust Core (airteach_core_rs --release)"

    $env:CARGO_TARGET_DIR = Join-Path $RepoRoot "rust_core\target"
    $env:PYO3_PYTHON = $VenvPython

    $MingwBin = "C:\Program Files\CodeBlocks\MinGW\bin"
    $CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
    $env:PATH = "$MingwBin;$CargoBin;" + $env:PATH

    Write-Host "  CARGO_TARGET_DIR = $env:CARGO_TARGET_DIR" -ForegroundColor Gray
    Write-Host "  PYO3_PYTHON      = $env:PYO3_PYTHON" -ForegroundColor Gray

    if (-not $SkipTests) {
        Write-Host "  Running cargo test --release ..." -ForegroundColor Gray
        & cargo test --release --manifest-path $CargoManifest
        Assert-LastExitCode "cargo test --release"
    }
    else {
        Write-Host "  Skipping cargo test (-SkipTests enabled)." -ForegroundColor Yellow
    }

    if (-not (Test-Path -LiteralPath $MaturinExe -PathType Leaf)) {
        throw "maturin.exe not found at $MaturinExe"
    }

    if (-not (Test-Path -LiteralPath $WheelsDir -PathType Container)) {
        New-Item -ItemType Directory -Path $WheelsDir -Force | Out-Null
    }

    Write-Host "  Building release wheel via maturin ..." -ForegroundColor Gray
    & $MaturinExe build --release --manifest-path $CargoManifest --interpreter $VenvPython --out $WheelsDir
    Assert-LastExitCode "maturin build --release"

    $LatestWheel = Get-ChildItem -Path $WheelsDir -Filter "airteach_core_rs-*.whl" |
        Sort-Object LastWriteTimeUtc -Descending |
        Select-Object -First 1

    if ($null -eq $LatestWheel) {
        throw "No airteach_core_rs wheel found in $WheelsDir after maturin build."
    }

    Write-Host "  Installing wheel $($LatestWheel.Name) into .venv ..." -ForegroundColor Gray
    & $VenvPython -m pip install --force-reinstall --no-deps $LatestWheel.FullName
    Assert-LastExitCode "pip install airteach_core_rs wheel"

    & $VenvPython -c "import airteach_core_rs; print('[OK] airteach_core_rs loaded from:', airteach_core_rs.__file__)"
    Assert-LastExitCode "Verify airteach_core_rs import"

    # --------------------------------------------------------------------------
    # STEP 2: Package Desktop App (`PACKAGER_ENGINE`: Nuitka vs PyInstaller)
    # --------------------------------------------------------------------------
    Write-Step "Step 2: Selecting PACKAGER_ENGINE & Building dist\AirTeachAI\"

    $HasNuitka = $false
    & $VenvPython -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('nuitka') else 1)"
    if ($LASTEXITCODE -eq 0) {
        $HasNuitka = $true
    }
    $HasMsvc = Test-MsvcCompilerAvailable

    $PackagerEngine = "PyInstaller"
    if ($ForcePyInstaller) {
        Write-Host "  [PACKAGER_ENGINE] -ForcePyInstaller specified -> using PyInstaller (--onedir)." -ForegroundColor Yellow
    }
    elseif ($HasNuitka -and $HasMsvc) {
        $PackagerEngine = "Nuitka"
        Write-Host "  [PACKAGER_ENGINE] Nuitka + MSVC cl.exe detected -> using Nuitka standalone." -ForegroundColor Green
    }
    else {
        Write-Host "  [PACKAGER_ENGINE] Nuitka ($HasNuitka) or MSVC cl.exe ($HasMsvc) unavailable -> automatic fallback to PyInstaller (--onedir)." -ForegroundColor Yellow
    }

    if ($PackagerEngine -eq "Nuitka") {
        $NuitkaOutDir = Join-Path $RepoRoot "dist\nuitka_build"
        if (Test-Path -LiteralPath $NuitkaOutDir) {
            Remove-Item -LiteralPath $NuitkaOutDir -Recurse -Force
        }
        $NuitkaArgs = @(
            "-m", "nuitka",
            "--standalone",
            "--msvc=latest",
            "--windows-console-mode=disable",
            "--windows-icon-from-ico=assets\icons\airteach.ico",
            "--enable-plugin=pyside6",
            "--include-package=src",
            "--include-package=cv_engine",
            "--include-package=airteach_core_rs",
            "--include-data-dir=assets=assets",
            "--include-data-dir=models=models",
            "--include-data-dir=config=config",
            "--output-dir=$NuitkaOutDir",
            "--output-filename=AirTeachAI.exe",
            "main.py"
        )
        & $VenvPython @NuitkaArgs
        Assert-LastExitCode "Nuitka standalone build"

        $NuitkaDist = Join-Path $NuitkaOutDir "main.dist"
        if (-not (Test-Path -LiteralPath $NuitkaDist -PathType Container)) {
            throw "Expected Nuitka output directory not found: $NuitkaDist"
        }
        if (Test-Path -LiteralPath $DistAppDir) {
            Remove-Item -LiteralPath $DistAppDir -Recurse -Force
        }
        Move-Item -LiteralPath $NuitkaDist -Destination $DistAppDir
    }
    else {
        if (-not (Test-Path -LiteralPath $SpecFile -PathType Leaf)) {
            throw "PyInstaller spec file not found at $SpecFile"
        }
        Write-Host "  Running PyInstaller --noconfirm --clean AirTeachAI.spec ..." -ForegroundColor Gray
        & $VenvPython -m PyInstaller --noconfirm --clean $SpecFile
        Assert-LastExitCode "PyInstaller --noconfirm --clean AirTeachAI.spec"
    }

    if (-not (Test-Path -LiteralPath $DistExe -PathType Leaf)) {
        throw "Build completed without producing $DistExe"
    }

    # Ensure top-level assets/icons files exist directly under dist\AirTeachAI\assets\icons
    # so both Inno Setup shortcut IconFilename and runtime QSystemTrayIcon resolve reliably.
    $DistIconsDir = Join-Path $DistAppDir "assets\icons"
    if (-not (Test-Path -LiteralPath $DistIconsDir -PathType Container)) {
        New-Item -ItemType Directory -Path $DistIconsDir -Force | Out-Null
    }
    foreach ($iconFile in @("airteach.ico", "airteach_256.png", "airteach_tray.png")) {
        $srcIcon = Join-Path $RepoRoot ("assets\icons\" + $iconFile)
        if (Test-Path -LiteralPath $srcIcon -PathType Leaf) {
            Copy-Item -LiteralPath $srcIcon -Destination (Join-Path $DistIconsDir $iconFile) -Force
        }
    }

    # Verify critical bundled resources inside dist\AirTeachAI\
    $CriticalChecks = @(
        @{ Label = "Main Executable"; Patterns = @("AirTeachAI.exe") },
        @{ Label = "Multi-Size App Icon"; Patterns = @("assets\icons\airteach.ico", "_internal\assets\icons\airteach.ico") },
        @{ Label = "Vietnamese NotoSans Font"; Patterns = @("assets\fonts\NotoSans-Regular.ttf", "_internal\assets\fonts\NotoSans-Regular.ttf") },
        @{ Label = "Hand Landmarker Model"; Patterns = @("assets\models\hand_landmarker.task", "_internal\assets\models\hand_landmarker.task", "models\hand_landmarker.task", "_internal\models\hand_landmarker.task") }
    )
    foreach ($chk in $CriticalChecks) {
        $ok = $false
        foreach ($rel in $chk.Patterns) {
            if (Test-Path -LiteralPath (Join-Path $DistAppDir $rel) -PathType Leaf) {
                $ok = $true
                break
            }
        }
        if (-not $ok) {
            throw "Bundled resource verification failed for '$($chk.Label)' inside $DistAppDir"
        }
        Write-Host "  [OK] Verified bundle asset: $($chk.Label)" -ForegroundColor Green
    }

    $RustPyd = Get-ChildItem -Path $DistAppDir -Filter "airteach_core_rs*.pyd" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $RustPyd) {
        Write-Host "  [WARN] airteach_core_rs*.pyd not found in $DistAppDir (verify AirTeachAI.spec hiddenimports)." -ForegroundColor Yellow
    }
    else {
        Write-Host "  [OK] Verified Rust PyO3 native extension: $($RustPyd.FullName)" -ForegroundColor Green
    }

    # --------------------------------------------------------------------------
    # STEP 3: Smoke-Test `dist\AirTeachAI\AirTeachAI.exe --smoke-test`
    # --------------------------------------------------------------------------
    Write-Step "Step 3: Smoke-Testing dist\AirTeachAI\AirTeachAI.exe --smoke-test"

    $PrevQpa = $env:QT_QPA_PLATFORM
    $env:QT_QPA_PLATFORM = "offscreen"
    $SmokeTimer = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $SmokeProc = Start-Process -FilePath $DistExe -ArgumentList "--smoke-test" -WorkingDirectory $DistAppDir -PassThru -NoNewWindow
        $null = $SmokeProc.Handle
        $FinishedInTime = $SmokeProc.WaitForExit(120000)
        $SmokeTimer.Stop()
        if (-not $FinishedInTime) {
            try { $SmokeProc.Kill() } catch { Write-Warning "Unable to terminate timed-out smoke test process." }
            throw "Smoke test timed out after 120 seconds."
        }
        $SmokeProc.Refresh()
        $SmokeExit = if ($null -eq $SmokeProc.ExitCode) { 0 } else { [int]$SmokeProc.ExitCode }
    }
    finally {
        if ($null -eq $PrevQpa) {
            Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
        }
        else {
            $env:QT_QPA_PLATFORM = $PrevQpa
        }
    }

    $StartupSec = [Math]::Round($SmokeTimer.Elapsed.TotalSeconds, 2)
    Write-Host "  Smoke-test exit code : $SmokeExit" -ForegroundColor Gray
    Write-Host "  Measured startup time: ${StartupSec}s ($($SmokeTimer.ElapsedMilliseconds) ms)" -ForegroundColor Cyan

    if ($SmokeExit -ne 0) {
        throw "Smoke test failed: $DistExe --smoke-test exited with code $SmokeExit."
    }
    Write-Host "  [OK] Smoke test passed cleanly." -ForegroundColor Green

    # --------------------------------------------------------------------------
    # STEP 4: Compile 1-Click Vietnamese Inno Setup Installer (`AirTeachAI_Setup.exe`)
    # --------------------------------------------------------------------------
    if ($SkipInstaller) {
        Write-Step "Step 4: Skipping Inno Setup Installer (-SkipInstaller enabled)"
    }
    else {
        Write-Step "Step 4: Compiling Vietnamese 1-Click Installer (AirTeachAI_Setup.exe)"

        if (-not (Test-Path -LiteralPath $IssFile -PathType Leaf)) {
            throw "Inno Setup script not found at $IssFile"
        }

        $IsccExe = Find-IsccExecutable
        if ($null -eq $IsccExe) {
            $IsccExe = Install-InnoSetup6
        }
        Write-Host "  Using ISCC.exe: $IsccExe" -ForegroundColor Gray

        & $IsccExe $IssFile
        Assert-LastExitCode "ISCC.exe packaging\installer.iss"

        if (-not (Test-Path -LiteralPath $DistSetupExe -PathType Leaf)) {
            throw "Inno Setup finished without creating $DistSetupExe"
        }

        Copy-Item -LiteralPath $DistSetupExe -Destination $RootSetupExe -Force
        if (-not (Test-Path -LiteralPath $RootSetupExe -PathType Leaf)) {
            throw "Failed to copy installer to repository root: $RootSetupExe"
        }

        $SetupMb = [Math]::Round((Get-Item -LiteralPath $RootSetupExe).Length / 1MB, 2)
        Write-Host "  [OK] Built installer: $DistSetupExe ($SetupMb MB)" -ForegroundColor Green
        Write-Host "  [OK] Copied to root : $RootSetupExe ($SetupMb MB)" -ForegroundColor Green
    }

    $TotalTimer.Stop()
    $TotalSec = [Math]::Round($TotalTimer.Elapsed.TotalSeconds, 1)
    Write-Host ""
    Write-Host "[SUCCESS] AirTeach AI release packaging finished in ${TotalSec}s (Engine: $PackagerEngine)." -ForegroundColor Green
}
finally {
    Pop-Location
}
