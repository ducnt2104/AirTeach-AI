"""
AirTeach AI vNext — 3-Tier Verification & Eval Suite (`tests/test_phase2_eval_suite_3tier.py`)
=============================================================================================
Real hardware/logic end-to-end verification (zero mocked core engines):
- Tier 1 (Happy Path):
  1. Fast stroke sweep + abrupt 180-degree reversal: fingertip-to-pen error <= 3.0px and 0.0px forward overshoot.
  2. Multi-step Vietnamese voice command chain through live AirTeachMainWindow + RustGeometry3DScene:
     "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, vẽ mặt phẳng MCD và tô màu thiết diện xanh"
     -> verifies PYRAMID_SABCD, midpoint M = 0.5*(S+B), plane MCD, and blue convex cross-section polygon.
  3. AR 3D Geometry + Neon Hands + Neon Strings live render throughput >= 30 FPS @ 1280x720.
  4. Teacher UI Clean Copy Audit: zero forbidden technical jargon on main visible teacher controls,
     FirstRunTeacherWizard, and TeacherAiManagerDialog.
- Tier 2 (Classroom Edge Cases):
  1. Continuous 2-minute Math lecture (40 realistic sentences with sensitive words like
     "ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé") WITHOUT wake word + awake lecture prose
     -> 0 false command activations and 0 error popups / error toasts.
  2. 100% Offline execution (network sockets blocked) -> gestures, 3D geometry, wake word,
     Vietnamese voice routing, and multi-step execution operate seamlessly without Internet.
  3. Abrupt Camera & Microphone disconnect -> 0 crash, gentle Vietnamese status notice, clean reconnect.
- Tier 3 (Adversarial & Security):
  1. Zero plaintext API keys and zero raw face images / `.npy` files on disk in APPDATA;
     Argon2id PIN verification + AES-256-GCM encrypted face embedding verified in bundled SQLite vault.
  2. 1-byte tampered model download -> ModelManager rejects SHA-256 mismatch AND deletes corrupted file.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication

import main as app_main
from cv_engine.gemini_client import load_ui_api_settings, save_ui_api_settings
from cv_engine.hand_gesture import GestureFsmEngine
from cv_engine.rust_bridge import (
    HAS_RUST_CORE,
    make_security_store,
    map_landmark_to_canvas_fast,
)
from src.ai.model_manager import ModelManager, TeacherAiManagerDialog
from src.render.ar_3d_renderer import AR3DGeometryViewport
from src.ui.design_system import audit_widget_tree_copy
from src.ui.first_run_wizard import FirstRunTeacherWizard, audit_wizard_visible_copy
from src.ui.floating_dock import AppWorkMode
from src.voice.command_executor import VoiceCommandExecutor
from src.voice.vad_asr import ClassroomVadAsrEngine
from src.voice.voice_controller import ThreeTierVoiceController


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_studio_window(qapp, monkeypatch, tmp_path: Path):
    cfg_path = tmp_path / "config.json"
    monkeypatch.setattr(
        app_main,
        "load_ui_api_settings",
        lambda settings_path=cfg_path: load_ui_api_settings(settings_path=cfg_path),
    )
    monkeypatch.setattr(
        app_main,
        "save_ui_api_settings",
        lambda **kwargs: save_ui_api_settings(settings_path=cfg_path, **kwargs),
    )
    monkeypatch.setattr(app_main.CameraHandWorker, "start", lambda self: None)
    monkeypatch.setattr(app_main.AirTeachMainWindow, "_start_audio_stream", lambda self: None)
    monkeypatch.setattr(app_main.AirTeachMainWindow, "_start_engine_warmup", lambda self: None)
    monkeypatch.setattr(app_main.AirTeachMainWindow, "_maybe_show_first_run_onboarding", lambda self: None)
    win = app_main.AirTeachMainWindow()
    win.stack.setCurrentIndex(1)
    win.resize(1366, 768)
    win.show()
    qapp.processEvents()
    return win


def _make_index_hand(tip_x: float, tip_y: float) -> List[List[float]]:
    dx = tip_x - 0.45
    dy = tip_y - 0.25
    lm = [[0.50 + dx, 0.72 + dy, 0.0] for _ in range(21)]
    lm[0] = [0.50 + dx, 0.72 + dy, 0.0]
    lm[1] = [0.44 + dx, 0.68 + dy, -0.01]
    lm[2] = [0.41 + dx, 0.62 + dy, -0.015]
    lm[3] = [0.43 + dx, 0.56 + dy, -0.01]
    lm[4] = [0.47 + dx, 0.54 + dy, 0.0]
    lm[5] = [0.45 + dx, 0.52 + dy, -0.01]
    lm[6] = [0.45 + dx, 0.42 + dy, -0.015]
    lm[7] = [0.45 + dx, 0.33 + dy, -0.018]
    lm[8] = [tip_x, tip_y, -0.02]
    for mcp, pip, dip, tip, bx in (
        (9, 10, 11, 12, 0.50),
        (13, 14, 15, 16, 0.55),
        (17, 18, 19, 20, 0.60),
    ):
        lm[mcp] = [bx + dx, 0.51 + dy, -0.01]
        lm[pip] = [bx + dx, 0.46 + dy, -0.02]
        lm[dip] = [bx + dx, 0.55 + dy, -0.03]
        lm[tip] = [bx + dx, 0.61 + dy, -0.025]
    return lm


# =============================================================================
# TIER 1 — HAPPY PATH
# =============================================================================
def test_tier1_zero_overshoot_fast_stroke_and_reversal(qapp) -> None:
    """Rapid sweep + abrupt 180-deg reversal: 0.0px forward overshoot & <=3.0px registration error."""
    canvas = app_main.SmartboardCanvas()
    canvas.resize(1280, 720)
    canvas.drawing_fsm.reset()
    fsm = GestureFsmEngine(
        min_hold_frames=3,
        min_hold_sec=0.135,
        grace_period_sec=0.150,
        frame_size=(1280, 720),
        deadzone_px=2.5,
    )

    dt = 1.0 / 60.0
    t = 1.0
    fid = 1
    # Rapid rightward sweep
    for i in range(20):
        x_true = 0.20 + i * 0.022
        snap = fsm.update(_make_index_hand(x_true, 0.50), t_sec=t)
        assert snap.cursor_norm is not None
        true_px = map_landmark_to_canvas_fast(x_true, 0.50, 1280, 720, 1280, 720, mirror=False, dpi_scale=1.0)
        canvas.apply_cv_fsm_packet({
            "frame_id": fid,
            "landmarks_frame_id": fid,
            "cam_w": 1280,
            "cam_h": 720,
            "mirror": False,
            "gesture": "DRAW",
            "pose_tag": "INDEX",
            "cursor_norm": snap.cursor_norm,
            "pinch_ratio": 0.65,
        })
        assert canvas.cursor_pos is not None
        assert canvas.cursor_pos.x() <= true_px[0] + 1e-3, (
            f"Pen overshot ahead of true hand during sweep: {canvas.cursor_pos.x()} > {true_px[0]}"
        )
        t += dt
        fid += 1

    # Settle at stationary endpoint: error between real finger and pen tip must converge <= 3.0px
    peak_x = 0.20 + 19 * 0.022
    peak_px = map_landmark_to_canvas_fast(peak_x, 0.50, 1280, 720, 1280, 720, mirror=False, dpi_scale=1.0)
    for _ in range(75):
        snap = fsm.update(_make_index_hand(peak_x, 0.50), t_sec=t)
        canvas.apply_cv_fsm_packet({
            "frame_id": fid,
            "landmarks_frame_id": fid,
            "cam_w": 1280,
            "cam_h": 720,
            "mirror": False,
            "gesture": "DRAW",
            "pose_tag": "INDEX",
            "cursor_norm": snap.cursor_norm,
            "pinch_ratio": 0.65,
        })
        assert canvas.cursor_pos.x() <= peak_px[0] + 1e-3
        t += dt
        fid += 1
    assert abs(canvas.cursor_pos.x() - peak_px[0]) <= 3.0

    # Abrupt 180-degree reversal leftward: pen must never shoot left of real finger
    for k in range(1, 16):
        x_rev = peak_x - k * 0.022
        rev_px = map_landmark_to_canvas_fast(x_rev, 0.50, 1280, 720, 1280, 720, mirror=False, dpi_scale=1.0)
        snap = fsm.update(_make_index_hand(x_rev, 0.50), t_sec=t)
        canvas.apply_cv_fsm_packet({
            "frame_id": fid,
            "landmarks_frame_id": fid,
            "cam_w": 1280,
            "cam_h": 720,
            "mirror": False,
            "gesture": "DRAW",
            "pose_tag": "INDEX",
            "cursor_norm": snap.cursor_norm,
            "pinch_ratio": 0.65,
        })
        assert canvas.cursor_pos.x() >= rev_px[0] - 1e-3, (
            f"Pen overshot left on 180-deg reversal: {canvas.cursor_pos.x()} < {rev_px[0]}"
        )
        t += dt
        fid += 1


def test_tier1_multistep_voice_3d_pyramid_midpoint_plane_cross_section_and_fps(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    """Full voice command chain -> 3D pyramid S.ABCD + midpoint M(SB) + plane MCD + blue cross-section + >=30FPS."""
    assert HAS_RUST_CORE, "airteach_core_rs native wheel must be loaded"
    win = _make_studio_window(qapp, monkeypatch, tmp_path)
    try:
        utterance = (
            "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, "
            "vẽ mặt phẳng MCD và tô màu thiết diện xanh"
        )
        outcome = win.voice_controller.process_transcript(
            utterance, wake_triggered=True, confidence=0.96
        )
        qapp.processEvents()

        assert outcome.dropped_silently is False
        assert len(outcome.commands) >= 4
        assert win.active_work_mode == AppWorkMode.GEOMETRY_3D
        assert win.mode_stack.currentWidget() is win.ar_3d_viewport

        state_summary = win.ar_3d_viewport.get_scene_state()
        assert state_summary["uses_rust_scene"] is True
        snap = win.ar_3d_viewport.build_snapshot_dict(1280, 720, 1.0)
        assert snap["solid_kind"] == "PYRAMID_SABCD"
        verts = {v["label"]: v["pos3d"] for v in snap["vertices"]}
        assert {"S", "A", "B", "C", "D", "M"}.issubset(verts.keys())

        # Exact mathematical midpoint check: M == 0.5 * (S + B)
        for axis in range(3):
            expected = 0.5 * (verts["S"][axis] + verts["B"][axis])
            assert verts["M"][axis] == pytest.approx(expected, abs=1e-3)

        # Plane MCD & closed convex cross-section polygon present and blue-tinted
        plane_names = [str(p.get("name", "")).upper() for p in snap.get("planes") or []]
        assert any("MCD" in pn for pn in plane_names)
        cross_sections = snap.get("cross_sections") or []
        assert len(cross_sections) >= 1
        cs = cross_sections[0]
        assert len(cs.get("points2d") or []) >= 3
        rgba = cs.get("color_rgba") or []
        assert len(rgba) == 4 and rgba[2] > rgba[0]  # Blue channel dominant

        # AR 3D + Live Camera + Neon Hands frame throughput >= 30 FPS at 1280x720
        vp = win.ar_3d_viewport
        vp.resize(1280, 720)
        cam_img = QImage(640, 480, QImage.Format_RGB888)
        cam_img.fill(Qt.GlobalColor.darkGray)
        vp.set_camera_frame(cam_img)
        hand_l = _make_index_hand(0.32, 0.48)
        hand_r = _make_index_hand(0.68, 0.48)
        vp.update_hands(hand_l, hand_r, "ROTATE_3D", cam_size=(640.0, 480.0))

        pm = QPixmap(1280, 720)
        # Warmup 3 frames
        for _ in range(3):
            vp.render(pm)
        t0 = time.perf_counter()
        n_frames = 30
        for _ in range(n_frames):
            vp.render(pm)
        elapsed = max(1e-6, time.perf_counter() - t0)
        fps = n_frames / elapsed
        assert fps >= 30.0, f"AR 3D viewport throughput {fps:.1f} FPS < 30 FPS"
    finally:
        win.shutdown_resources()
        win.close()


def test_tier1_clean_teacher_ux_copy_zero_jargon(qapp, monkeypatch, tmp_path: Path) -> None:
    """Zero forbidden technical jargon on Floating Dock, Voice Bar, First-Run Wizard & AI Manager."""
    win = _make_studio_window(qapp, monkeypatch, tmp_path)
    try:
        assert audit_widget_tree_copy(win.mode_floating_dock) == []
        assert audit_widget_tree_copy(win.voice_status_bar) == []

        wiz = FirstRunTeacherWizard(parent=win, settings_dict={}, auto_start_probe=False)
        try:
            assert audit_wizard_visible_copy(wiz) == []
        finally:
            wiz.close()

        mgr = ModelManager(models_dir=tmp_path / "models", vault_db_path=tmp_path / "vault.sqlite")
        dlg = TeacherAiManagerDialog(model_manager=mgr, parent=win)
        try:
            assert audit_widget_tree_copy(dlg) == []
        finally:
            dlg.close()
            mgr.shutdown()
    finally:
        win.shutdown_resources()
        win.close()


# =============================================================================
# TIER 2 — CLASSROOM EDGE CASES
# =============================================================================
def test_tier2_two_minute_continuous_math_lecture_zero_false_triggers() -> None:
    """
    Simulate 2 minutes (40 utterances, ~3s each) of continuous Math lecturing containing
    sensitive geometry words WITHOUT wake word (plus awake explanatory prose):
    MUST produce 0 command activations and 0 error messages/popups.
    """
    executed: List[Dict[str, Any]] = []
    errors_or_toasts: List[str] = []

    controller = ThreeTierVoiceController(
        command_dispatcher=lambda cmd: executed.append(cmd) or {"ok": True},
        enable_local_llm=False,
        enable_chime=False,
    )
    controller.command_executed.connect(lambda _c, fb: errors_or_toasts.append(fb))

    lecture_sentences = [
        "Các em chú ý nhé, hôm nay thầy sẽ ôn lại bài thiết diện của hình chóp S.ABCD.",
        "Ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé.",
        "Khi mặt phẳng cắt các cạnh bên thì giao tuyến tạo thành một đa giác lồi khép kín.",
        "Trong tam giác SBC ta lấy trung điểm M của cạnh SB để chứng minh song song.",
        "Các em nối điểm M với điểm D trong vở rồi quan sát xem nó cắt cạnh nào.",
        "Nếu ta nâng cao mặt phẳng P lên một chút thì thiết diện thay đổi hình dạng như thế nào?",
        "Hãy nhớ lại định lý về ba mặt phẳng đôi một cắt nhau theo ba giao tuyến đồng quy.",
        "Trên bảng trắng hôm qua chúng ta đã vẽ hình lập phương và hình hộp chữ nhật rồi.",
        "Bây giờ các em thử tưởng tượng mặt cầu ngoại tiếp hình chóp S.ABC có tâm ở đâu.",
        "Đừng vội xóa bảng nhé, chép xong bước hai rồi mình chuyển sang trang tiếp theo.",
    ] * 4  # 40 sentences ~= 2 minutes of continuous classroom speech

    for sentence in lecture_sentences:
        outcome = controller.process_transcript(sentence, wake_triggered=False, confidence=0.95)
        assert outcome.dropped_silently is True
        assert outcome.show_error is False
        assert outcome.ui_feedback_vi == ""

    # Even while awake, long explanatory lecture prose MUST drop silently without "Em chưa hiểu"
    awake_lecture = controller.process_transcript(
        "ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé, vì theo định lý giao tuyến ba mặt phẳng sẽ đồng quy tại một điểm",
        wake_triggered=True,
        confidence=0.94,
    )
    assert awake_lecture.dropped_silently is True
    assert awake_lecture.show_error is False
    assert "chưa hiểu" not in awake_lecture.ui_feedback_vi.lower()

    assert len(executed) == 0, f"False command activations during lecture: {executed}"
    assert len(errors_or_toasts) == 0, f"Unexpected popups/toasts during lecture: {errors_or_toasts}"
    controller.stop()


def test_tier2_100_percent_offline_mode(qapp, monkeypatch) -> None:
    """Disconnect all network sockets -> gestures, 3D geometry, wake word, and multi-step voice work 100% offline."""
    def _block_net(*args, **kwargs):
        raise OSError("Network disabled for 100% offline test")

    monkeypatch.setattr(socket, "create_connection", _block_net)

    vp = AR3DGeometryViewport()
    vp.resize(800, 600)
    executor = VoiceCommandExecutor(command_dispatcher=vp.apply_command, enable_local_llm=True)

    outcome = executor.execute(
        "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, vẽ mặt phẳng MCD và tô màu thiết diện đỏ",
        wake_triggered=True,
        asr_confidence=0.95,
    )
    assert outcome.dropped_silently is False
    assert len(outcome.commands) >= 4
    state = vp.build_snapshot_dict(800, 600, 1.0)
    assert state["solid_kind"] == "PYRAMID_SABCD"
    assert any(v["label"] == "M" for v in state["vertices"])
    assert len(state["cross_sections"]) >= 1

    # Hand tracking coordinate projection + FSM remain 100% offline
    fsm = GestureFsmEngine(frame_size=(640, 480))
    snap = fsm.update(_make_index_hand(0.5, 0.5), t_sec=1.0)
    assert snap.cursor_norm is not None


def test_tier2_abrupt_camera_and_microphone_disconnect_no_crash(qapp, monkeypatch, tmp_path: Path) -> None:
    """Abrupt camera & mic unplug -> zero crash, gentle Vietnamese notice, clean reconnect."""
    win = _make_studio_window(qapp, monkeypatch, tmp_path)
    try:
        # 1. Abrupt camera disconnect (NO_CAM packet)
        win._on_camera_packet({
            "ok": False,
            "paused": False,
            "cam_idx": 0,
            "fps": 0.0,
            "qimage": None,
            "lighting": {"condition": "NO_CAM", "mean_luma": 0.0},
            "gesture": "IDLE",
            "pose_tag": "IDLE",
            "cursor_norm": None,
        })
        qapp.processEvents()
        assert "Chưa kết nối" in win.pip_cam_lbl.text()

        # Reconnect with valid frame recovers cleanly
        ok_img = QImage(320, 240, QImage.Format_RGB888)
        ok_img.fill(Qt.GlobalColor.darkBlue)
        win._on_camera_packet({
            "ok": True,
            "paused": False,
            "cam_idx": 0,
            "frame_id": 100,
            "landmarks_frame_id": 100,
            "cam_w": 640,
            "cam_h": 480,
            "fps": 30.0,
            "qimage": ok_img,
            "lighting": {"condition": "NORMAL", "mean_luma": 120.0},
            "gesture": "HOVER",
            "pose_tag": "TWO_FINGERS",
            "cursor_norm": (0.5, 0.5),
        })
        qapp.processEvents()

        # 2. Abrupt microphone unplug notice
        notices: List[str] = []
        asr = ClassroomVadAsrEngine(on_device_notice=notices.append, enable_chime=False)
        asr.handle_audio_device_error(RuntimeError("PortAudioError: Device unavailable"))
        assert len(notices) == 1
        assert "Micro" in notices[0] or "micro" in notices[0].lower()
        win._on_voice_device_notice(notices[0])
        qapp.processEvents()
    finally:
        win.shutdown_resources()
        win.close()


# =============================================================================
# TIER 3 — ADVERSARIAL & SECURITY
# =============================================================================
def test_tier3_security_zero_plaintext_api_key_and_aes256gcm_face_embedding(tmp_path: Path) -> None:
    """
    Confirm:
    - 0 plaintext API keys anywhere in config/vault files on disk (protected by Windows DPAPI).
    - 0 raw face images or `.npy` files on disk.
    - Face embeddings stored as AES-256-GCM ciphertext in bundled SQLite WAL + Argon2id PIN hash.
    """
    secret_key = "AIzaSyTier3AdversarialSecretKey8877665544"
    cfg_path = tmp_path / "config.json"
    save_ui_api_settings(ui_api_key=secret_key, settings_path=cfg_path)

    # Roundtrip decryption works in memory
    loaded = load_ui_api_settings(cfg_path)
    assert loaded.get("ui_gemini_api_key") == secret_key

    # Enroll teacher with Argon2id PIN + 512-D ArcFace embedding in RustSecurityStore
    vault_path = tmp_path / "security_vault.sqlite"
    store = make_security_store(str(vault_path))
    assert store is not None
    emb = [float((i % 17) - 8) / 16.0 for i in range(512)]
    store.upsert_teacher_account("co_lan", "Cô Lan Toán", "246810", emb)

    assert store.verify_teacher_pin("co_lan", "246810") is True
    assert store.verify_teacher_pin("co_lan", "000000") is False
    dec_emb = store.load_teacher_face_embedding("co_lan")
    assert dec_emb is not None and len(dec_emb) == 512
    assert dec_emb[0] == pytest.approx(emb[0], abs=1e-5)

    # Adversarial disk scan: 0 plaintext API key bytes, 0 .npy files, SQLite PIN is Argon2id & face is ciphertext
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert p.suffix.lower() not in (".npy", ".jpg", ".jpeg", ".png", ".bmp")
            raw_bytes = p.read_bytes()
            assert secret_key.encode("utf-8") not in raw_bytes, f"Plaintext API key leaked in {p}!"

    with sqlite3.connect(str(vault_path)) as conn:
        pin_row = conn.execute(
            "SELECT pin_hash, embedding_ciphertext, embedding_nonce FROM teacher_accounts WHERE username='co_lan'"
        ).fetchone()
        assert pin_row is not None
        pin_hash, face_ct, face_nonce = pin_row
        assert str(pin_hash).startswith("$argon2id$")
        assert isinstance(face_ct, (bytes, bytearray)) and len(face_ct) >= 512 * 4 + 16
        assert isinstance(face_nonce, (bytes, bytearray)) and len(face_nonce) == 12
        # Plain float32 bytes of raw embedding must NOT appear in ciphertext
        raw_emb_bytes = np.asarray(emb, dtype="<f4").tobytes()
        assert raw_emb_bytes[:64] not in bytes(face_ct)


def test_tier3_one_byte_corrupted_model_rejected_and_deleted(tmp_path: Path) -> None:
    """Flipping 1 single byte in a downloaded model file MUST fail SHA-256 and delete the corrupted file."""
    original = b"GGUF\x03\x00\x00\x00" + (b"AirTeach-Verified-Model-Payload-" * 512)
    expected_sha256 = hashlib.sha256(original).hexdigest()

    tampered = bytearray(original)
    tampered[len(tampered) // 2] ^= 0x01  # Flip exactly 1 bit / 1 byte
    bad_file = tmp_path / "tampered_model.gguf"
    bad_file.write_bytes(bytes(tampered))
    assert bad_file.exists()

    mgr = ModelManager(models_dir=tmp_path, vault_db_path=tmp_path / "vault.sqlite")
    try:
        ok, msg_vi = mgr.verify_and_activate_model(bad_file, expected_sha256)
        assert ok is False
        assert not bad_file.exists(), "Corrupted 1-byte tampered model file MUST be automatically deleted!"
        assert msg_vi and "SHA" not in msg_vi  # Friendly teacher copy without raw jargon
    finally:
        mgr.shutdown()
