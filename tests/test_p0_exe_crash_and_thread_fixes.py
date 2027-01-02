#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regression Verification Suite for P0 Windows Packaging, Thread-Safety, Rust FFI,
and Unicode Camera/Model Loading Fixes (`tests/test_p0_exe_crash_and_thread_fixes.py`).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import QCoreApplication, QThread
from PySide6.QtWidgets import QApplication

from cv_engine.app_paths import (
    SingleInstanceGuard,
    enable_low_level_crash_guard,
    get_crash_log_path,
    get_resource_path,
    get_user_data_dir,
)
from cv_engine.face_id import ArcFace512Extractor
from cv_engine.hand_gesture import HandGestureEngine
from src.render.ar_3d_renderer import AR3DGeometryViewport
from src.voice.voice_controller import CommandDispatcher, ThreeTierVoiceController


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest-p0-fixes"])
    return app


def _pump_events(duration_ms: int = 120) -> None:
    deadline = time.monotonic() + (duration_ms / 1000.0)
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    QCoreApplication.processEvents()


def test_localappdata_user_dir_and_crash_guard() -> None:
    crash_log = enable_low_level_crash_guard()
    user_dir = get_user_data_dir()
    assert user_dir.name == "AirTeachAI"
    if sys.platform == "win32" and not os.environ.get("AIRTEACH_USER_DATA_DIR"):
        assert "Local" in str(user_dir), f"Expected %LOCALAPPDATA%\\AirTeachAI, got {user_dir}"
    assert crash_log == get_crash_log_path()
    assert crash_log.parent.exists()
    assert get_resource_path("assets/models/hand_landmarker.task").exists()


def test_single_instance_stale_lock_cleanup_and_live_activation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cv_engine.app_paths.is_headless_or_automated_env", lambda: False)
    lock_file = tmp_path / "locks" / "instance.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Stale dead PID lock MUST be automatically cleaned up
    lock_file.write_text(json.dumps({"pid": 99999999, "port": 65431}), encoding="utf-8")
    guard1 = SingleInstanceGuard(lock_path=lock_file)
    activated_count = 0

    def _on_act() -> None:
        nonlocal activated_count
        activated_count += 1

    guard1.set_activate_callback(_on_act)
    try:
        assert guard1.try_acquire_or_activate_existing() is True
        assert guard1.port > 0
        saved = json.loads(lock_file.read_text(encoding="utf-8"))
        assert saved["pid"] == os.getpid()

        # 2. Second launch while first is alive MUST activate existing window & return False
        monkeypatch.setattr("cv_engine.app_paths._is_airteach_pid_alive", lambda pid: int(pid) == os.getpid())
        guard2 = SingleInstanceGuard(lock_path=lock_file)
        assert guard2.try_acquire_or_activate_existing() is False
        time.sleep(0.05)
        assert activated_count == 1
    finally:
        guard1.release()
        assert not lock_file.exists()


def test_unicode_vietnamese_path_mediapipe_and_sface_loading(tmp_path: Path) -> None:
    vi_dir = tmp_path / "Thư Mục Giáo Viên Tiếng Việt Đầy Đủ Dấu"
    vi_dir.mkdir(parents=True, exist_ok=True)

    hand_src = get_resource_path("assets/models/hand_landmarker.task")
    face_src = get_resource_path("models/blaze_face_short_range.tflite")
    sface_src = get_resource_path("models/mobilefacenet.onnx")

    shutil.copy2(hand_src, vi_dir / "hand_landmarker.task")
    shutil.copy2(face_src, vi_dir / "blaze_face_short_range.tflite")
    shutil.copy2(sface_src, vi_dir / "mobilefacenet.onnx")

    he = HandGestureEngine(model_path=vi_dir / "hand_landmarker.task")
    fe = ArcFace512Extractor(models_dir=vi_dir)
    try:
        assert he._has_detector(), f"HandGestureEngine failed on Vietnamese path: {he.init_error}"
        assert fe.face_detector is not None, "FaceDetector failed on Vietnamese path"
        assert fe.sface_recognizer is not None, "SFace ONNX failed on Vietnamese path"
    finally:
        he.close()
        fe.close()


def test_background_voice_worker_12_commands_strict_main_thread_and_error_isolation(qapp: QApplication) -> None:
    viewport = AR3DGeometryViewport(prefer_opengl=False)
    viewport.resize(960, 540)
    gui_thread = qapp.thread()

    executed_threads: List[QThread] = []
    feedbacks: List[str] = []
    isolated_toasts: List[str] = []

    def _ui_handler(cmd: Dict[str, Any]) -> Dict[str, Any]:
        executed_threads.append(QThread.currentThread())
        assert QThread.currentThread() == gui_thread, "UI handler invoked off Qt Main Thread!"
        if cmd.get("action") == "SIMULATE_BAD_HANDLER":
            raise RuntimeError("Simulated downstream handler exception")
        return viewport.apply_command(cmd)

    dispatcher = CommandDispatcher(
        ui_handler=_ui_handler,
        on_feedback_toast=feedbacks.append,
        on_error_toast=isolated_toasts.append,
    )
    controller = ThreeTierVoiceController(
        main_thread_dispatcher=dispatcher,
        enable_local_llm=False,
        enable_chime=False,
        defer_asr_load=True,
    )
    controller.start(enable_microphone=False)

    try:
        stress_utterances = [
            "vẽ hình hộp",
            "chuyển sang hình chóp S.ABCD",
            "thêm mặt phẳng",
            "hạ thấp mặt phẳng",
            "nghiêng mặt phẳng",
            "tô màu thiết diện đỏ",
            "lấy M là trung điểm SB",
            "nối MD",
            "thêm mặt cầu",
            "xóa mặt phẳng P",
            # Edge / nonsense / lecture inputs
            "xóa mặt phẳng XYZ",
            "Các em quan sát hình chóp S.ABCD này có đáy là hình bình hành tâm O như thầy vừa giảng nhé.",
        ]

        for utt in stress_utterances:
            controller._task_queue.put_nowait(
                ("transcript", {"text": utt, "wake_triggered": True, "confidence": 0.96})
            )

        deadline = time.monotonic() + 5.0
        while not controller._task_queue.empty() and time.monotonic() < deadline:
            _pump_events(40)
        _pump_events(250)

        assert len(executed_threads) >= 10
        assert all(t == gui_thread for t in executed_threads)

        state = viewport.get_scene_state()
        assert state["solid_kind"] == "PYRAMID_SABCD"
        assert state["has_sphere"] is True
        assert state["cross_section_color"] == "red"
        assert state["plane_count"] == 0  # Plane P was removed, and removing non-existent XYZ did not crash!

        # Verify render_to_image works with zero NaN/crash after all 12 commands
        rendered = viewport.render_to_image(640, 360, copy_buffer=True)
        assert not rendered.isNull()

        # Verify command error isolation never crashes the app and emits Vietnamese toast
        bg_done = threading.Event()

        def _bg_fault_injection() -> None:
            dispatcher({"action": "SIMULATE_BAD_HANDLER", "params": {}})
            bg_done.set()

        t = threading.Thread(target=_bg_fault_injection, daemon=True)
        t.start()
        bg_done.wait(timeout=2.0)
        _pump_events(150)
        assert len(isolated_toasts) == 1
        assert "an toàn" in isolated_toasts[0]
    finally:
        controller.stop()
        viewport.close()


def test_rust_geometry_3d_degenerate_vectors_and_zero_nan() -> None:
    import airteach_core_rs  # type: ignore

    scene = airteach_core_rs.RustGeometry3DScene()
    scene.add_sphere(1.2)
    # Move sphere repeatedly including toward camera position and extreme angles
    for direction in ("UP", "DOWN", "LEFT", "RIGHT", "FORWARD", "BACK"):
        scene.move_sphere(direction, 15)
    scene.add_default_plane("P")
    scene.tilt_plane("P", float("nan"), float("inf"))
    scene.rotate_camera(float("nan"), 89.9)
    scene.zoom_camera(float("nan"))

    snap_json = scene.build_render_snapshot(1280.0, 720.0, 1.0)
    snap = json.loads(snap_json)
    assert "null" not in snap_json or snap.get("sphere") is not None
    sp = snap["sphere"]
    assert math.isfinite(float(sp["radius_px"])) and float(sp["radius_px"]) > 0.0
    for v in snap["vertices"]:
        assert all(math.isfinite(float(c)) for c in v["screen2d"])
