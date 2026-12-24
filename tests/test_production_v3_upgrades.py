#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Production v3 Comprehensive Verification Suite (`tests/test_production_v3_upgrades.py`):
Verifies all mandatory production upgrades end-to-end:
  1. Rust Core (`airteach_core_rs`): VelocityDampedTracker zero-overshoot, sensitivity mapping,
     DrawingStrokeFsm Hysteresis + 220ms Occlusion Grace + Hermite gap-bridging, Primary Teacher
     Hand Lock, 4-tier Smart Ink + Dynamic Calligraphy widths, Rust Spatial Index eraser @ 5,000+
     strokes, and classroom auto-balance lighting.
  2. Production Local AI Model Manager: RustModelDownloader HTTP Range `.part` resume + SHA-256
     verification against a real local HTTP server, mirror failover URL generation, disk-space
     check, 3-tier catalog (1.5B/3B/7B), hardware detection, and local `.gguf` import validation.
  3. SQLite WAL Auto-Save (`WhiteboardSessionStore`) roundtrip preserving calligraphy widths.
  4. Classroom Features & Production UI Cleanup: 7 teaching board backgrounds, 1.5s Fading Laser
     Pointer, Answer Curtain / Spotlight, Transparent Desktop Overlay Mode, Auto-Hide Toolbar,
     Sensitivity Slider (0.6x-1.5x), 3-Second Quick Calibration, Circle-to-Ask Quiz, and clean UI.
"""

from __future__ import annotations

import hashlib
import http.server
import math
import os
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("AIRTEACH_NO_MODAL", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QApplication

import main as app_main
from cv_engine import gemini_client
from cv_engine.canvas_scene import CanvasObject, SlideSceneGraph
from cv_engine.gguf_model_manager import (
    CURATED_GGUF_CATALOG,
    detect_system_hardware,
    import_local_gguf_file,
)
from cv_engine.lasso_ai_service import LassoQuickAction, build_lasso_prompt
from cv_engine.rust_bridge import (
    HAS_RUST_CORE,
    auto_balance_classroom_frame_fast,
    build_mirror_urls_fast,
    check_free_disk_space_fast,
    compute_sha256_file_fast,
    make_drawing_stroke_fsm,
    make_rust_model_downloader,
    make_spatial_index,
    make_velocity_damped_tracker_2d,
    map_workspace_with_sensitivity_fast,
    process_smart_ink_fast,
    select_primary_teacher_hand_fast,
    verify_gguf_header_fast,
)
from cv_engine.session_store import WhiteboardSessionStore


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test-production-v3"])
    return app


def _make_window(qapp: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cfg_path = tmp_path / "ui_settings_v3.json"
    db_path = tmp_path / "sessions_v3.sqlite3"
    monkeypatch.setattr(app_main.CameraHandWorker, "start", lambda self: None)
    monkeypatch.setattr(
        app_main,
        "load_ui_api_settings",
        lambda settings_path=cfg_path: gemini_client.load_ui_api_settings(settings_path=cfg_path),
    )
    monkeypatch.setattr(
        app_main,
        "save_ui_api_settings",
        lambda **kwargs: gemini_client.save_ui_api_settings(settings_path=cfg_path, **kwargs),
    )
    win = app_main.AirTeachMainWindow()
    win.session_store = WhiteboardSessionStore(db_path=db_path)
    win.stack.setCurrentIndex(1)
    win.resize(1366, 768)
    win.show()
    qapp.processEvents()
    return win, cfg_path


# =============================================================================
# 1. RUST CORE: ZERO-OVERSHOOT, HYSTERESIS/GRACE, SMART INK & 5000-STROKE ERASER
# =============================================================================
def test_rust_zero_overshoot_tracker_and_sensitivity_mapping():
    assert HAS_RUST_CORE is True
    tracker = make_velocity_damped_tracker_2d(
        min_cutoff=2.4, beta=4.2, d_cutoff=1.0, margin_min=0.0, margin_max=1.0, sensitivity=1.0
    )
    assert tracker is not None

    # Step response from (0.2, 0.2) -> (0.7, 0.5): MUST NEVER overshoot target (0.7, 0.5)
    t = 0.0
    for _ in range(5):
        tracker.update(0.2, 0.2, t)
        t += 0.016
    for _ in range(70):
        fx, fy = tracker.update(0.7, 0.5, t)
        t += 0.016
        assert fx <= 0.7001, f"Overshoot detected on X: {fx}"
        assert fy <= 0.5001, f"Overshoot detected on Y: {fy}"
    assert abs(fx - 0.7) < 0.015 and abs(fy - 0.5) < 0.015

    # Workspace sensitivity mapping 0.6x vs 1.5x stays centered at 0.5 and expands reach cleanly
    cx1, cy1 = map_workspace_with_sensitivity_fast(0.5, 0.5, margin_min=0.12, margin_max=0.88, sensitivity=1.0)
    cx_hi, cy_hi = map_workspace_with_sensitivity_fast(0.7, 0.5, margin_min=0.12, margin_max=0.88, sensitivity=1.4)
    cx_lo, cy_lo = map_workspace_with_sensitivity_fast(0.7, 0.5, margin_min=0.12, margin_max=0.88, sensitivity=0.7)
    assert abs(cx1 - 0.5) < 1e-5 and abs(cy1 - 0.5) < 1e-5
    assert cx_hi > cx_lo and 0.0 <= cx_hi <= 1.0


def test_rust_drawing_fsm_hysteresis_grace_period_and_teacher_lock():
    fsm = make_drawing_stroke_fsm(
        pinch_enter=0.42,
        pinch_exit=0.62,
        pinch_enter_frames=2,
        grace_period_ms=220.0,
        heavy_debounce_ms=180.0,
    )
    assert fsm is not None

    # Begin stroke on strong pinch (< 0.42) held for 2 frames (debounce)
    r0 = fsm.step(984.0, True, (98.0, 100.0), 0.35, "PINCH")
    assert r0["action"] == "NONE"
    r1 = fsm.step(1000.0, True, (100.0, 100.0), 0.35, "PINCH")
    assert r1["action"] == "BEGIN_STROKE"

    # Loosen pinch slightly to 0.52 (between enter=0.42 and exit=0.62): hysteresis keeps stroke alive!
    r2 = fsm.step(1016.0, True, (120.0, 105.0), 0.52, "HOVER")
    assert r2["action"] == "APPEND_POINT"

    # Simulate transient 4-frame occlusion (~120ms < 220ms grace period): MUST NOT break stroke
    for dt in (1040.0, 1070.0, 1100.0, 1120.0):
        rg = fsm.step(dt, False, None, None, "IDLE")
        assert rg["action"] == "HOLD_GRACE"
        assert rg["in_grace_period"] is True

    # Hand reappears further right: Hermite bridge seamlessly fills the gap!
    rb = fsm.step(1150.0, True, (210.0, 115.0), 0.38, "PINCH")
    assert rb["action"] == "APPEND_POINT"
    assert rb["gap_bridged"] is True
    assert len(rb["active_points"]) >= 6, f"Expected bridged intermediate points, got {len(rb['active_points'])}"

    # Release clearly above exit=0.62 -> COMMIT_STROKE
    rc = fsm.step(1180.0, True, (215.0, 115.0), 0.75, "HOVER")
    assert rc["action"] == "COMMIT_STROKE"
    assert len(rc["committed_points"]) >= 4

    # Primary Teacher Lock selects largest/closest hand (idx 1) over distant student (idx 0)
    # Format: (x0, y0, x1, y1, conf)
    student_hand = (0.86, 0.84, 0.90, 0.89, 0.85)  # small, near corner
    teacher_hand = (0.38, 0.40, 0.60, 0.66, 0.95)  # large, centered
    chosen = select_primary_teacher_hand_fast([student_hand, teacher_hand])
    assert chosen == 1


def test_rust_smart_ink_4tier_and_5000_stroke_spatial_eraser():
    # Generate slightly jittery curved stroke (40 samples)
    raw = [
        (100.0 + i * 8.0, 220.0 + 45.0 * math.sin(i * 0.22) + (0.6 if i % 2 else -0.6))
        for i in range(40)
    ]
    res = process_smart_ink_fast(raw, base_thickness=4.0, deadzone_px=1.5, rdp_epsilon=1.0, corner_angle_deg=38.0, subdivisions=4)
    assert res is not None
    pts, widths = res
    assert len(pts) >= 20
    assert len(widths) == len(pts)
    assert min(widths) >= 2.0 and max(widths) <= 6.0

    # Benchmark Rust Spatial Index eraser query with 5,000+ strokes (< 5ms per query)
    sc = SlideSceneGraph(layer=0)
    for i in range(5000):
        x0 = float((i % 100) * 20)
        y0 = float((i // 100) * 20)
        sc.objects.append(
            CanvasObject(
                id=f"s_{i}",
                obj_type="stroke",
                x=x0,
                y=y0,
                w=16.0,
                h=16.0,
                z_index=i,
                points=[(x0, y0), (x0 + 16.0, y0 + 16.0)],
            )
        )
    sc.mark_spatial_dirty()
    _ = sc.query_eraser_candidates(400.0, 300.0, 40.0)  # build index

    t0 = time.perf_counter()
    hits = sc.query_eraser_candidates(400.0, 300.0, 40.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert 1 <= len(hits) < 60
    assert elapsed_ms < 5.0, f"5,000-stroke spatial eraser query too slow: {elapsed_ms:.2f}ms"

    # Classroom auto-balance brightens dark frame safely
    dark_bgr = np.full((120, 160, 3), 25, dtype=np.uint8)
    bal_res = auto_balance_classroom_frame_fast(dark_bgr, is_rgb=False)
    assert bal_res is not None
    bal, mode, gamma, enhanced = bal_res
    assert bal.shape == dark_bgr.shape
    assert mode == "LOW_LIGHT"
    assert enhanced is True and gamma < 1.0
    assert float(np.mean(bal)) > float(np.mean(dark_bgr)) + 15.0


# =============================================================================
# 2. LOCAL AI MODEL MANAGER: RUST RANGE RESUME, SHA-256, MIRROR & HARDWARE SCAN
# =============================================================================
def test_rust_downloader_range_resume_sha256_and_local_import(tmp_path: Path):
    # 1. Mirror URL builder & disk space check
    mirrors = build_mirror_urls_fast("https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/model.gguf")
    assert len(mirrors) >= 2
    assert "huggingface.co" in mirrors[0]
    assert "hf-mirror.com" in mirrors[1]

    free_bytes = check_free_disk_space_fast(str(tmp_path))
    assert free_bytes > 10_000_000

    # 2. Serve a fake valid GGUF payload over localhost with HTTP Range resume support
    payload = b"GGUF" + os.urandom(64 * 1024)
    expected_sha = hashlib.sha256(payload).hexdigest()

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng.split("=")[1].split("-")[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    with socketserver.TCPServer(("127.0.0.1", 0), _RangeHandler) as httpd:
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            dest_gguf = tmp_path / "resumed_model.gguf"
            part_file = tmp_path / "resumed_model.gguf.part"
            # Pre-seed half of the file into `.part` to verify true HTTP Range resume!
            half = len(payload) // 2
            part_file.write_bytes(payload[:half])

            dl = make_rust_model_downloader()
            assert dl is not None
            progress_events: List[Tuple[int, int, float]] = []
            final_p, actual_sha, total_b, resumed_flag, mirror_used = dl.download_file(
                f"http://127.0.0.1:{port}/model.gguf",
                str(tmp_path),
                "resumed_model.gguf",
                expected_sha,
                len(payload),
                True,
                2,
                200,
                15,
                lambda downloaded, total, pct, speed, eta, resm, mir, st: progress_events.append((downloaded, total, speed)),
            )
            assert Path(final_p) == dest_gguf
            assert resumed_flag is True
            assert total_b == len(payload)
            assert actual_sha == expected_sha
            assert dest_gguf.exists() and not part_file.exists()
            assert verify_gguf_header_fast(str(dest_gguf)) is True
            assert compute_sha256_file_fast(str(dest_gguf)) == expected_sha
            assert len(progress_events) >= 1
        finally:
            httpd.shutdown()

    # 3. 3-tier curated catalog (1.5B, 3B, 7B) & hardware recommendation
    ids = {m.model_id for m in CURATED_GGUF_CATALOG}
    assert "qwen2.5-1.5b-instruct-q4_k_m" in ids
    assert "qwen2.5-3b-instruct-q4_k_m" in ids
    assert "qwen2.5-7b-instruct-q4_k_m" in ids

    hw = detect_system_hardware()
    assert hw["cpu_cores"] >= 1
    assert hw["recommended_model_id"] in ids

    # 4. Local GGUF import validates GGUF header & rejects bad files
    bad_file = tmp_path / "corrupt.gguf"
    bad_file.write_bytes(b"NOT_GGUF_DATA_12345")
    with pytest.raises(ValueError):
        import_local_gguf_file(bad_file, dest_dir=tmp_path / "imported")

    imported_path, imported_sha = import_local_gguf_file(dest_gguf, dest_dir=tmp_path / "imported")
    assert imported_path.exists() and imported_path.read_bytes()[:4] == b"GGUF"
    assert imported_sha == expected_sha


# =============================================================================
# 3. SQLITE WAL AUTO-SAVE & CLASSROOM FEATURES + PRODUCTION CLEANUP
# =============================================================================
def test_classroom_features_session_autosave_and_clean_production_ui(qapp, monkeypatch, tmp_path: Path):
    win, cfg_path = _make_window(qapp, monkeypatch, tmp_path)
    try:
        canvas = win.canvas
        canvas.resize(1200, 700)

        # 1. Production UI cleanup: zero KHKT / DNT - Victer / raw FPS on default window
        assert "DNT" not in win.windowTitle()
        assert "KHKT" not in win.windowTitle().upper()
        assert "FPS" not in win.status_pill_lbl.text()
        assert "FPS" not in canvas.mini_hud.fps_lbl.text()
        assert "DNT" not in canvas.slides[0]["title"]

        # 2. All 7 teaching board backgrounds paint cleanly
        for bg_id, _label in canvas.BOARD_BG_MODES:
            win._on_select_board_bg(bg_id)
            pm = QPixmap(canvas.width(), canvas.height())
            p = QPainter(pm)
            canvas._paint_static_scene(p)
            p.end()
            assert canvas.board_bg_mode == bg_id

        # 3. Smart Ink 4-tier + Calligraphy widths stored on finalized stroke
        canvas.set_board_bg_mode("dark")
        canvas.active_tool = "PEN"
        canvas.smart_shape_enabled = False
        canvas.current_stroke = [
            QPointF(140.0 + i * 7.0, 260.0 + 35.0 * math.sin(i * 0.25))
            for i in range(25)
        ]
        canvas._finalize_current_stroke()
        assert len(canvas.strokes) == 1
        assert len(canvas.strokes[0].get("widths") or []) == len(canvas.strokes[0]["points"])

        # 4. SQLite WAL Auto-Save & Restore roundtrip
        assert win.save_current_session() is True
        canvas.clear_board()
        assert len(canvas.strokes) == 0
        restored_cnt = win.restore_last_session()
        assert restored_cnt >= 1
        assert len(canvas.strokes) == 1
        assert len(canvas.strokes[0].get("widths") or []) == len(canvas.strokes[0]["points"])

        # 5. Spatial Eraser deletes stroke cleanly
        hit_pt = canvas.strokes[0]["points"][len(canvas.strokes[0]["points"]) // 2]
        canvas._erase_at(hit_pt, 32.0)
        assert len(canvas.strokes) == 0

        # 6. Fading Laser Pointer keeps trail for > 1.0s (1.5s TTL)
        now_ms = canvas._now_ms()
        canvas.laser_trail.clear()
        canvas.laser_trail.append((QPointF(200.0, 200.0), now_ms - 950.0))
        canvas.laser_trail.append((QPointF(260.0, 220.0), now_ms - 800.0))
        pm_l = QPixmap(canvas.width(), canvas.height())
        canvas.render(pm_l)
        assert len(canvas.laser_trail) == 2  # still alive within 1.5s window

        # 7. Answer Curtain & Spotlight modes render cleanly
        for cmode in ("BOTTOM", "TOP", "LEFT", "RIGHT", "SPOTLIGHT", "OFF"):
            canvas.set_curtain_mode(cmode)
            assert canvas.curtain_mode == cmode
            pm_c = QPixmap(canvas.width(), canvas.height())
            canvas.render(pm_c)

        # 8. Transparent Desktop Overlay toggle hides chrome & restores cleanly
        win._on_toggle_transparent_overlay()
        qapp.processEvents()
        assert win.transparent_overlay_active is True
        assert canvas.transparent_overlay is True
        assert win.header_bar.isVisible() is False
        assert win.overlay_exit_bar.isVisible() is True

        win._on_toggle_transparent_overlay()
        qapp.processEvents()
        assert win.transparent_overlay_active is False
        assert canvas.transparent_overlay is False
        assert win.header_bar.isVisible() is True
        assert win.overlay_exit_bar.isVisible() is False

        # 9. Auto-Hide Toolbar When Drawing
        win._on_toggle_auto_hide_toolbar(True)
        canvas.drawing_activity_changed.emit(True)
        assert win.header_bar.isVisible() is False
        assert win.bottom_bar.isVisible() is False
        win._restore_autohide_toolbars()
        assert win.header_bar.isVisible() is True
        assert win.bottom_bar.isVisible() is True
        win._on_toggle_auto_hide_toolbar(False)

        # 10. Pointer Sensitivity Slider (0.6x-1.5x) & 3-Second Quick Calibration
        win.sensitivity_slider.setValue(130)
        assert abs(win.pointer_sensitivity - 1.3) < 0.01
        assert abs(win.cam_worker.pointer_sensitivity - 1.3) < 0.01
        saved = gemini_client.load_ui_api_settings(settings_path=cfg_path)
        assert abs(float(saved.get("pointer_sensitivity", 0.0)) - 1.3) < 0.02

        win._on_quick_calibration_3s()
        assert win.cam_worker._quick_calib_until > time.monotonic()

        # 11. Circle-to-Ask AI quiz prompt
        quiz_prompt = build_lasso_prompt(LassoQuickAction.GENERATE_QUIZ)
        assert "3 câu hỏi trắc nghiệm" in quiz_prompt
    finally:
        win.shutdown_resources()
        win.close()
