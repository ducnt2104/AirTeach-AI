#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 Verification Suite (`tests/test_phase2_packaging_wizard.py`)
Validates:
1. Packaging folder safety (NO `packaging/__init__.py` shadowing PyPI `packaging`).
2. Multi-size Windows icon assets (`assets/icons/airteach.ico`, `assets/logo.ico`,
   `assets/icons/airteach_256.png`, `assets/icons/airteach_tray.png`) across all 6 sizes.
3. 3-Step First-Run Teacher Wizard (`src/ui/first_run_wizard.py`):
   - Real hardware check worker & non-blocking status badges
   - Real RAM/CPU probe & Light (<8GB) vs Standard (>=8GB) tier recommendation + signal
   - 4 custom QPainter vector gesture cards (non-blank rendered pixels)
   - Prominent "Để sau, vào dạy ngay" skip button on EVERY step + settings persistence
   - Zero forbidden technical jargon & zero personal/school names across all visible UI copy
4. PowerShell 5.1 AST syntax verification (0 parse errors, 0 PS7-only operators) on `packaging/build_release.ps1`.
5. UTF-8 BOM + required Inno Setup 6 directives + Vietnamese copy + zero jargon on `packaging/installer.iss`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from src.ui.first_run_wizard import (
    FORBIDDEN_UI_JARGON,
    TIER_LIGHT,
    TIER_STANDARD,
    FirstRunTeacherWizard,
    HardwareCheckResult,
    SystemCapability,
    audit_wizard_visible_copy,
    find_forbidden_ui_jargon,
    mark_first_run_wizard_done,
    probe_system_capability,
    recommend_ai_tier_for_ram,
    should_show_first_run_wizard,
)

EXPECTED_ICO_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
FORBIDDEN_PERSONAL_TOKENS = ("DNT - Victer", "ducnt2104")


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wait_until(predicate, timeout_ms: int = 8000) -> bool:
    import time

    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    QCoreApplication.processEvents()
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. Packaging Namespace Safety (CRITICAL)
# ---------------------------------------------------------------------------
def test_packaging_dir_does_not_shadow_pypi_packaging():
    assert not (REPO_ROOT / "packaging" / "__init__.py").exists(), (
        "packaging/__init__.py MUST NOT exist — it shadows PyPI's `packaging` library!"
    )
    import packaging.version

    pkg_path = Path(packaging.__file__).resolve()
    assert REPO_ROOT / "packaging" not in pkg_path.parents
    assert packaging.version.Version("3.0.0") > packaging.version.Version("2.0.0")


# ---------------------------------------------------------------------------
# 2. Multi-Size Windows Icon Set & Generator
# ---------------------------------------------------------------------------
def test_multi_size_windows_icons_and_sync():
    gen_script = REPO_ROOT / "packaging" / "generate_icons.py"
    assert gen_script.exists(), "packaging/generate_icons.py is missing"

    ico_primary = REPO_ROOT / "assets" / "icons" / "airteach.ico"
    ico_legacy = REPO_ROOT / "assets" / "logo.ico"
    png_256 = REPO_ROOT / "assets" / "icons" / "airteach_256.png"
    png_tray = REPO_ROOT / "assets" / "icons" / "airteach_tray.png"

    for asset in (ico_primary, ico_legacy, png_256, png_tray):
        assert asset.exists(), f"Missing generated icon asset: {asset}"

    # Size > 15 KB & exact byte-for-byte sync between airteach.ico and logo.ico
    assert ico_primary.stat().st_size > 15 * 1024
    assert _sha256(ico_primary) == _sha256(ico_legacy), "assets/logo.ico must exactly match assets/icons/airteach.ico"

    # Binary ICO header check + Pillow decoded sizes check
    raw = ico_primary.read_bytes()
    reserved, img_type, count = struct.unpack("<HHH", raw[:6])
    assert (reserved, img_type) == (0, 1)
    assert count == 6
    header_sizes = sorted(((raw[6 + 16 * i] or 256), (raw[6 + 16 * i + 1] or 256)) for i in range(count))
    assert header_sizes == EXPECTED_ICO_SIZES

    with Image.open(ico_primary) as img:
        decoded_sizes = sorted(img.info.get("sizes", set()))
        assert decoded_sizes == EXPECTED_ICO_SIZES

    with Image.open(png_256) as img256:
        assert img256.size == (256, 256)
        assert img256.mode == "RGBA"
        # Rounded badge corners should be transparent, center should be opaque artwork
        assert img256.getpixel((0, 0))[3] == 0
        assert img256.getpixel((128, 128))[3] == 255

    with Image.open(png_tray) as img_tray:
        assert img_tray.size == (64, 64)
        assert img_tray.mode == "RGBA"
        assert img_tray.getpixel((32, 32))[3] == 255


def test_generate_icons_script_runs_cleanly_in_temp_dir(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("airteach_gen_icons", REPO_ROOT / "packaging" / "generate_icons.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    outputs = mod.generate_all_icons(repo_root=tmp_path)
    ok, sizes, byte_len = mod.verify_ico_file(outputs["ico"])
    assert ok is True
    assert sizes == EXPECTED_ICO_SIZES
    assert byte_len > 15 * 1024
    assert _sha256(outputs["ico"]) == _sha256(outputs["logo_ico"])


# ---------------------------------------------------------------------------
# 3. 3-Step First-Run Teacher Wizard
# ---------------------------------------------------------------------------
def test_should_show_and_mark_wizard_settings():
    assert should_show_first_run_wizard(None) is True
    assert should_show_first_run_wizard({}) is True
    assert should_show_first_run_wizard({"first_run_wizard_done": False}) is True
    assert should_show_first_run_wizard({"first_run_wizard_done": "false"}) is True
    assert should_show_first_run_wizard({"first_run_wizard_done": 0}) is True
    assert should_show_first_run_wizard({"first_run_wizard_done": True}) is False
    assert should_show_first_run_wizard({"first_run_wizard_done": "true"}) is False
    assert should_show_first_run_wizard({"first_run_wizard_done": 1}) is False

    cfg = {}
    mark_first_run_wizard_done(cfg, skipped=True, requested_tier=TIER_LIGHT)
    assert cfg["first_run_wizard_done"] is True
    assert cfg["first_run_wizard_skipped"] is True
    assert cfg["requested_ai_tier"] == TIER_LIGHT
    assert should_show_first_run_wizard(cfg) is False


def test_real_system_capability_and_tier_thresholds():
    cap = probe_system_capability()
    assert cap.total_ram_gb > 0.5
    assert cap.available_ram_gb >= 0.0
    assert cap.cpu_cores >= 1
    assert cap.recommended_tier in (TIER_LIGHT, TIER_STANDARD)

    light_tier, light_title, _ = recommend_ai_tier_for_ram(4.0)
    assert light_tier == TIER_LIGHT
    assert "Gói Nhẹ" in light_title

    edge_light, _, _ = recommend_ai_tier_for_ram(7.9)
    assert edge_light == TIER_LIGHT

    std_tier, std_title, _ = recommend_ai_tier_for_ram(8.0)
    assert std_tier == TIER_STANDARD
    assert "Gói Chuẩn" in std_title

    hi_tier, _, _ = recommend_ai_tier_for_ram(16.0)
    assert hi_tier == TIER_STANDARD


def test_first_run_wizard_3_steps_navigation_download_and_complete(qapp):
    settings: dict = {}
    emitted_tiers: List[str] = []
    completed_payloads: List[dict] = []

    wiz = FirstRunTeacherWizard(
        settings_dict=settings,
        auto_start_probe=True,
    )
    wiz.request_download_tier.connect(emitted_tiers.append)
    wiz.wizard_completed.connect(completed_payloads.append)
    wiz.show()
    qapp.processEvents()

    try:
        # Wait for real non-blocking hardware check QThread to finish
        assert _wait_until(lambda: wiz.last_hardware_result is not None, timeout_ms=10000), (
            "Background hardware check worker did not finish in time"
        )
        assert wiz.stack.count() == 3
        assert "1 / 3" in wiz.step_pill.text()
        assert wiz.skip_btn.isVisible() and wiz.skip_btn.text() == "Để sau, vào dạy ngay"
        assert wiz.camera_badge.text() in ("Đã sẵn sàng", "Chưa thấy máy ảnh")
        assert wiz.mic_badge.text() in ("Đã sẵn sàng", "Chưa thấy micro")

        # Audit visible UI text across ALL 3 steps for zero technical jargon
        jargon_hits = audit_wizard_visible_copy(wiz)
        assert jargon_hits == [], f"Forbidden technical jargon found on wizard UI: {jargon_hits}"

        # Navigate Step 1 -> Step 2
        wiz.next_btn.click()
        qapp.processEvents()
        assert wiz.stack.currentIndex() == 1
        assert "2 / 3" in wiz.step_pill.text()
        assert wiz.skip_btn.isVisible() and wiz.skip_btn.text() == "Để sau, vào dạy ngay"
        assert wiz.download_recommended_btn.isVisible()
        assert "GB" in wiz.hw_summary_label.text()

        # Click 1-click download recommended package button
        wiz.download_recommended_btn.click()
        qapp.processEvents()
        assert emitted_tiers == [wiz.system_capability.recommended_tier]
        assert wiz.requested_download_tier == wiz.system_capability.recommended_tier

        # Navigate Step 2 -> Step 3
        wiz.next_btn.click()
        qapp.processEvents()
        assert wiz.stack.currentIndex() == 2
        assert "3 / 3" in wiz.step_pill.text()
        assert wiz.skip_btn.isVisible() and wiz.skip_btn.text() == "Để sau, vào dạy ngay"
        assert wiz.next_btn.text() == "Bắt đầu tiết học"
        assert len(wiz.gesture_cards) == 4
        assert len(wiz.gesture_illustrations) == 4

        # Verify each custom QPainter gesture illustration actually paints non-uniform artwork
        for art in wiz.gesture_illustrations:
            pix = art.grab()
            img = pix.toImage()
            assert img.width() > 50 and img.height() > 50
            colors = {
                img.pixelColor(x, y).rgb()
                for x in range(8, img.width() - 8, 8)
                for y in range(8, img.height() - 8, 8)
            }
            assert len(colors) >= 5, f"Gesture illustration {art.gesture_kind} appears blank"

        # Finish wizard via "Bắt đầu tiết học"
        wiz.next_btn.click()
        qapp.processEvents()
        assert wiz.was_completed is True
        assert wiz.was_skipped is False
        assert settings.get("first_run_wizard_done") is True
        assert len(completed_payloads) == 1
        assert should_show_first_run_wizard(settings) is False
    finally:
        wiz.close()


def test_first_run_wizard_skip_button_works_on_every_step(qapp):
    for step_index in (0, 1, 2):
        settings: dict = {}
        skipped_payloads: List[dict] = []
        cap = SystemCapability(
            total_ram_gb=6.0,
            available_ram_gb=2.5,
            cpu_cores=4,
            cpu_label="4 luồng xử lý",
            recommended_tier=TIER_LIGHT,
            recommended_title_vi="Gói Nhẹ cho laptop văn phòng",
            recommended_reason_vi="Phù hợp máy dưới 8 GB RAM.",
        )
        wiz = FirstRunTeacherWizard(
            settings_dict=settings,
            auto_start_probe=False,
            system_capability=cap,
        )
        wiz.wizard_skipped.connect(skipped_payloads.append)
        wiz.show()
        wiz._go_to_step(step_index)
        qapp.processEvents()

        try:
            assert wiz.skip_btn.isVisible()
            assert wiz.skip_btn.text() == "Để sau, vào dạy ngay"
            wiz.skip_btn.click()
            qapp.processEvents()

            assert wiz.was_skipped is True
            assert wiz.was_completed is False
            assert settings.get("first_run_wizard_done") is True
            assert settings.get("first_run_wizard_skipped") is True
            assert len(skipped_payloads) == 1
            assert should_show_first_run_wizard(settings) is False
        finally:
            wiz.close()


def test_first_run_wizard_tips_when_no_hardware_connected(qapp):
    def _no_device_probe() -> HardwareCheckResult:
        return HardwareCheckResult(
            camera_count=0,
            camera_indices=(),
            mic_count=0,
            default_mic_name="",
            camera_note="",
            mic_note="",
        )

    wiz = FirstRunTeacherWizard(
        auto_start_probe=True,
        hardware_probe_fn=_no_device_probe,
    )
    wiz.show()
    try:
        assert _wait_until(lambda: wiz.last_hardware_result is not None, timeout_ms=5000)
        assert wiz.camera_badge.text() == "Chưa thấy máy ảnh"
        assert wiz.mic_badge.text() == "Chưa thấy micro"
        assert "chuột và bàn phím" in wiz.camera_detail.text()
        assert "bàn phím" in wiz.mic_detail.text()
        assert audit_wizard_visible_copy(wiz) == []
    finally:
        wiz.close()


# ---------------------------------------------------------------------------
# 4. PowerShell 5.1 AST Syntax & Contract Verification (`build_release.ps1`)
# ---------------------------------------------------------------------------
def test_build_release_ps1_ast_syntax_and_requirements():
    ps1_path = REPO_ROOT / "packaging" / "build_release.ps1"
    assert ps1_path.exists(), "packaging/build_release.ps1 is missing"

    content = ps1_path.read_text(encoding="utf-8-sig")
    for forbidden in FORBIDDEN_PERSONAL_TOKENS:
        assert forbidden.lower() not in content.lower(), f"Forbidden name {forbidden!r} in build_release.ps1"

    # Real Windows PowerShell 5.1 Language Parser AST verification
    ps_cmd = (
        "$tokens = $null; $errors = $null; "
        f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{ps1_path}', [ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 2 }; "
        "$badOps = $tokens | Where-Object { $_.Kind -in @('AndAnd', 'OrOr') }; "
        "if ($badOps.Count -gt 0) { Write-Error 'PowerShell 7-only && or || token detected'; exit 3 }; "
        "Write-Output ('AST_OK tokens=' + $tokens.Count)"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"PowerShell AST parse failed: {proc.stdout}\n{proc.stderr}"
    assert "AST_OK" in proc.stdout

    # Contract assertions
    for required_snippet in (
        "[switch]$SkipTests",
        "[switch]$ForcePyInstaller",
        "[switch]$SkipInstaller",
        "CARGO_TARGET_DIR",
        r"C:\Program Files\CodeBlocks\MinGW\bin",
        "cargo test --release",
        "maturin",
        "nuitka",
        "cl.exe",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "AirTeachAI.spec",
        "--smoke-test",
        "ISCC.exe",
        "JRSoftware.InnoSetup",
        "https://jrsoftware.org/download.php/is.exe",
        "installer.iss",
        "AirTeachAI_Setup.exe",
    ):
        assert required_snippet in content, f"Missing required element {required_snippet!r} in build_release.ps1"


# ---------------------------------------------------------------------------
# 5. Vietnamese 1-Click Inno Setup Script (`packaging/installer.iss`)
# ---------------------------------------------------------------------------
def test_installer_iss_utf8_bom_directives_and_clean_vietnamese():
    iss_path = REPO_ROOT / "packaging" / "installer.iss"
    assert iss_path.exists(), "packaging/installer.iss is missing"

    raw = iss_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "packaging/installer.iss MUST be encoded as UTF-8 with BOM!"
    text = raw.decode("utf-8-sig")

    for forbidden in FORBIDDEN_PERSONAL_TOKENS:
        assert forbidden.lower() not in text.lower(), f"Forbidden personal name {forbidden!r} in installer.iss"

    # Ensure zero technical jargon in installer script & Vietnamese UI messages
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        hits = find_forbidden_ui_jargon(stripped)
        assert not hits, f"Forbidden jargon {hits} found on installer.iss line {line_no}: {stripped}"

    for required_directive in (
        '#define MyAppName "AirTeach AI"',
        '#define MyAppVersion "3.0.0"',
        '#define MyAppPublisher "AirTeach AI"',
        '#define MyAppExeName "AirTeachAI.exe"',
        r"OutputDir=..\dist",
        "OutputBaseFilename=AirTeachAI_Setup",
        r"SetupIconFile=..\assets\icons\airteach.ico",
        r"UninstallDisplayIcon={app}\AirTeachAI.exe",
        "PrivilegesRequired=lowest",
        "WizardStyle=modern",
        "Compression=lzma2/max",
        "SolidCompression=yes",
        "[Messages]",
        "[CustomMessages]",
        "Chào mừng đến với trình cài đặt",
        "Tiếp tục",
        "Cài đặt",
        "Mở ứng dụng ngay",
        "Tạo biểu tượng trên Màn hình nền (Desktop)",
        "Gỡ cài đặt",
        r'IconFilename: "{app}\assets\icons\airteach.ico"',
        "[Run]",
        "[UninstallDelete]",
        "__pycache__",
        "*.log",
        "*.tmp",
    ):
        assert required_directive in text, f"Missing required directive/copy {required_directive!r} in installer.iss"

    # Verify no middle-path wildcards in [UninstallDelete] (invalid in Inno Setup)
    in_uninstall = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_uninstall = s.lower() == "[uninstalldelete]"
            continue
        if in_uninstall and s and not s.startswith(";"):
            m = re.search(r'Name:\s*"([^"]+)"', s)
            if m:
                path_val = m.group(1)
                parent_part = path_val.rsplit("\\", 1)[0] if "\\" in path_val else ""
                assert "*" not in parent_part, f"Invalid middle wildcard in [UninstallDelete]: {path_val}"
