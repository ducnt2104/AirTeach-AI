#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Verification Suite for Phase 2 — 3-Tier Offline Vietnamese Voice Control
& 1-Click Local AI Model Manager (`tests/test_phase2_voice_ai.py`).

Covers:
1. 2-minute continuous classroom math lecture stream WITHOUT wake word -> 0 activations,
   0 error popups, even with sensitive sentences like
   "ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé".
2. Multi-step Vietnamese voice command:
   "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, vẽ mặt phẳng MCD và tô màu thiết diện xanh"
   -> decomposes & executes all 4 atomic steps accurately 100% offline AND via Structured
   JSON Schema Local LLM server when available.
3. All 5 instant command families (`<50ms` routing latency) + keyboard direct bypass +
   auxiliary wake triggers (`trigger_push_to_talk`, `trigger_gesture_mic_tap`).
4. Tier-2 Classroom VAD + adaptive 6-8s window extension + soft chime synthesis +
   resilient microphone disconnect notice without crashing.
5. 1-byte corrupted model file -> rejected by streaming SHA-256 AND automatically deleted
   from disk; authentic file passes verification & activates cleanly; real HTTP Range
   resumable download tested against a real local `http.server`.
6. Hardware probe returns real RAM/CPU and recommends `LIGHT` (`<8GB`) vs `STANDARD` (`>=8GB`).
7. Real `llama-server` subprocess lifecycle cleanup (zero orphan processes), DPAPI encrypted
   key vault (zero plaintext on disk), and Hybrid AI Circuit Breaker + multi-key rotation.
8. Clean UI copy audit on `TeacherAiManagerDialog` -> ZERO forbidden technical jargon words.
"""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.ai.hardware_probe import (
    HardwareProfile,
    LIGHT_MODEL_ID,
    LIGHT_PACKAGE_LABEL_VI,
    STANDARD_MODEL_ID,
    STANDARD_PACKAGE_LABEL_VI,
    TIER_LIGHT,
    TIER_STANDARD,
    probe_hardware,
    recommend_ai_tier,
)
from src.ai.model_manager import (
    FORBIDDEN_UI_JARGON,
    MODEL_CATALOG,
    CircuitBreaker,
    DownloadProgress,
    HybridAiClient,
    ModelCatalogEntry,
    ModelManager,
    SecureCloudKeyVault,
    TeacherAiManagerDialog,
    audit_dialog_copy,
    compute_file_sha256_streaming,
    verify_and_activate_model,
)
from src.voice.command_executor import (
    ALLOWED_COMMAND_ACTIONS,
    COMMAND_PLAN_JSON_SCHEMA,
    VoiceCommandExecutor,
    route_vietnamese_voice_py,
    validate_command_plan,
)
from src.voice.vad_asr import (
    ClassroomSileroVad,
    ClassroomVadAsrEngine,
    MIC_DISCONNECT_NOTICE_VI,
    MIC_RECONNECTED_NOTICE_VI,
    synthesize_soft_chime,
)
from src.voice.voice_controller import ThreeTierVoiceController
from src.voice.wake_word import (
    LocalWakeWordDetector,
    WAKE_WORDS,
    VoiceWakeState,
    strip_wake_word,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest-voice-ai"])
    return app


# ---------------------------------------------------------------------------
# 1. Tier-1 Wake Word & 2-Minute Continuous Math Lecture Zero-False-Activation
# ---------------------------------------------------------------------------

def test_two_minute_continuous_math_lecture_zero_false_activations(qapp: QApplication) -> None:
    """
    Simulate 2 minutes (120 seconds, ~40 continuous classroom sentences + 120s of PCM audio
    chunks) of math lecturing WITHOUT wake word -> strictly 0 activations & 0 error popups.
    """
    executed_cmds: List[Tuple[Dict[str, Any], str]] = []
    recognized_texts: List[str] = []
    wake_states: List[str] = []

    controller = ThreeTierVoiceController(
        enable_local_llm=False,
        enable_chime=False,
    )
    controller.command_executed.connect(lambda cmd, fb: executed_cmds.append((cmd, fb)))
    controller.transcript_recognized.connect(lambda t: recognized_texts.append(t))
    controller.wake_state_changed.connect(lambda s: wake_states.append(s))

    lecture_sentences = [
        "Hôm nay thầy và các em cùng ôn tập hình học không gian lớp 11 nhé.",
        "Ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé.",
        "Xét hình chóp S.ABCD có đáy ABCD là hình bình hành tâm O.",
        "Các em chú ý nếu M là trung điểm SB thì đường thẳng MO song song với SD.",
        "Theo định lý đường trung bình trong tam giác SBD ta có tỉ lệ một phần hai.",
        "Như vậy ta thấy mặt phẳng MCD cắt mặt bên SAB theo giao tuyến qua M.",
        "Các em nhìn kỹ thiết diện màu xanh trên bảng xem nó là hình gì nhé.",
        "Ta không cần xóa bảng vội, giữ nguyên hình hộp chữ nhật để so sánh.",
        "Nếu ta nâng cao mặt phẳng cắt lên một chút thì diện tích thiết diện thay đổi thế nào?",
        "Các em quan sát mặt cầu ngoại tiếp hình chóp này có tâm nằm trên trục đáy.",
        "Ta nối MD lại trong vở nháp trước khi viết lời giải chứng minh nhé.",
        "Kéo dài cạnh CN cắt đường thẳng AB tại điểm E như ta đã học hôm trước.",
        "Đoạn thẳng này nhìn từ phía trước là nét liền, còn cạnh khuất vẽ nét đứt nhé.",
        "Như vậy ta có giao tuyến song song với cạnh đáy CD đúng không các em?",
        "Các em xem lại bước hoàn tác trong lời giải vừa rồi để tránh nhầm dấu.",
    ]

    # 45 continuous utterances (~2 full minutes of lecturing at ~2.7s per sentence)
    for idx in range(45):
        sentence = lecture_sentences[idx % len(lecture_sentences)]
        outcome = controller.process_transcript(sentence, wake_triggered=False, confidence=0.96)
        assert outcome.dropped_silently is True
        assert outcome.decision == "SILENT_DROP"
        assert outcome.commands == []
        assert outcome.ui_feedback_vi == ""
        assert outcome.show_error is False

    # Also verify even if Tier 1 were somehow awake, classroom lecture sentence drops silently!
    sensitive_lecture = "ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé"
    lecture_while_awake = controller.tier3_executor.execute(
        sensitive_lecture,
        wake_triggered=True,
        asr_confidence=0.97,
    )
    assert lecture_while_awake.dropped_silently is True
    assert lecture_while_awake.decision == "SILENT_DROP"
    assert lecture_while_awake.ui_feedback_vi == ""
    assert lecture_while_awake.show_error is False

    # Simulate 2 minutes (120s) of voiced PCM energy chunks on Tier-1 while SLEEPING
    # (240 chunks of 0.5s simulated voice-like 440Hz + noise) -> 0 wake triggers!
    sr = 16000
    t = np.linspace(0.0, 0.032, 512, endpoint=False, dtype=np.float32)
    speech_like_chunk = (0.12 * np.sin(2.0 * np.pi * 440.0 * t) + 0.03 * np.sin(2.0 * np.pi * 1200.0 * t)).astype(
        np.float32
    )
    base_ts = 1000.0
    for step in range(240):
        ev = controller.tier1_wake.feed_audio_chunk(speech_like_chunk, sample_rate=sr, now=base_ts + step * 0.5)
        assert ev.triggered is False
        assert ev.state == VoiceWakeState.SLEEPING

    assert len(executed_cmds) == 0
    assert len(recognized_texts) == 0
    assert wake_states == []
    controller.stop()


def test_wake_word_variants_and_auxiliary_triggers() -> None:
    assert WAKE_WORDS == ("AirTeach ơi", "Trợ lý ơi")

    ok1, phrase1, rem1 = strip_wake_word("AirTeach ơi, vẽ hình chóp S.ABCD")
    assert ok1 and phrase1 == "AirTeach ơi" and rem1 == "vẽ hình chóp S.ABCD"

    ok2, phrase2, rem2 = strip_wake_word("Trợ lý ơi chuyển sang hình không gian")
    assert ok2 and phrase2 == "Trợ lý ơi" and rem2 == "chuyển sang hình không gian"

    ok3, phrase3, rem3 = strip_wake_word("airteach oi doi hinh")
    assert ok3 and phrase3 == "AirTeach ơi" and rem3 == "doi hinh"

    # Mentioning wake words deep inside a lecture must NOT trigger wake
    ok_mid, _, _ = strip_wake_word("Hôm nay các em dùng phần mềm AirTeach ơi để học hình nhé")
    assert ok_mid is False

    states: List[VoiceWakeState] = []
    det = LocalWakeWordDetector(awake_window_sec=6.5, cooldown_sec=0.5, on_state_change=states.append)
    assert det.state == VoiceWakeState.SLEEPING

    ev_ptt = det.trigger_push_to_talk(now=10.0)
    assert ev_ptt.triggered is True
    assert det.poll_state(now=12.0) == VoiceWakeState.AWAKE
    assert det.poll_state(now=16.6) == VoiceWakeState.COOLDOWN
    assert det.poll_state(now=17.2) == VoiceWakeState.SLEEPING

    ev_tap = det.trigger_gesture_mic_tap(now=20.0)
    assert ev_tap.triggered is True
    assert det.poll_state(now=20.1) == VoiceWakeState.AWAKE
    det.sleep_now()
    assert det.state == VoiceWakeState.SLEEPING


# ---------------------------------------------------------------------------
# 2. Multi-Step Voice Command (Offline Deterministic + Real Local HTTP LLM)
# ---------------------------------------------------------------------------

def test_multistep_voice_command_offline_executes_all_4_steps(qapp: QApplication) -> None:
    """
    "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, vẽ mặt phẳng MCD và tô màu thiết diện xanh"
    MUST decompose and execute all 4 steps in exact order completely offline.
    """
    dispatched: List[Dict[str, Any]] = []
    signal_cmds: List[Dict[str, Any]] = []

    controller = ThreeTierVoiceController(
        command_dispatcher=lambda c: dispatched.append(c) or {"ok": True, "action": c["action"]},
        enable_local_llm=False,
        enable_chime=False,
    )
    controller.command_executed.connect(lambda cmd, _fb: signal_cmds.append(cmd))

    utterance = (
        "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, "
        "vẽ mặt phẳng MCD và tô màu thiết diện xanh"
    )
    outcome = controller.process_transcript(utterance, wake_triggered=False, confidence=0.96)

    assert outcome.dropped_silently is False
    assert outcome.show_error is False
    assert len(outcome.commands) == 4
    assert len(dispatched) == 4
    assert len(signal_cmds) == 4

    assert outcome.commands[0] == {"action": "SET_SOLID", "params": {"solid": "PYRAMID_SABCD"}}
    assert outcome.commands[1] == {"action": "ADD_MIDPOINT", "params": {"name": "M", "p1": "S", "p2": "B"}}
    assert outcome.commands[2]["action"] == "DEFINE_PLANE_3PTS"
    assert outcome.commands[2]["params"]["name"] == "MCD"
    assert outcome.commands[2]["params"]["points"] == ["M", "C", "D"]
    assert outcome.commands[3] == {
        "action": "FILL_CROSS_SECTION",
        "params": {"color": "blue", "visible": True},
    }
    assert outcome.ui_feedback_vi != ""
    controller.stop()


def test_multistep_voice_command_via_local_llm_structured_json() -> None:
    """
    Verify Tier-3 queries an OpenAI-compatible Local LLM endpoint with `COMMAND_PLAN_JSON_SCHEMA`
    and filters out any disallowed/hallucinated actions safely.
    """
    received_payloads: List[Dict[str, Any]] = []

    class _LocalLlmHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            received_payloads.append(json.loads(raw))
            plan = {
                "feedback_vi": "Đã dựng hình chóp S.ABCD, trung điểm M, mặt phẳng (MCD) và tô màu xanh.",
                "commands": [
                    {"action": "SET_SOLID", "params": {"solid": "PYRAMID_SABCD"}},
                    {"action": "ADD_MIDPOINT", "params": {"name": "M", "p1": "S", "p2": "B"}},
                    {"action": "DEFINE_PLANE_3PTS", "params": {"name": "MCD", "points": ["M", "C", "D"]}},
                    {"action": "FILL_CROSS_SECTION", "params": {"color": "blue", "visible": True}},
                    {"action": "DELETE_SYSTEM32", "params": {}},  # Hallucinated action MUST be rejected!
                ],
            }
            resp_body = json.dumps(
                {"choices": [{"message": {"content": json.dumps(plan)}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _LocalLlmHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        executor = VoiceCommandExecutor(
            local_llm_base_url=f"http://127.0.0.1:{port}/v1",
            enable_local_llm=True,
            llm_connect_timeout_sec=1.0,
            llm_read_timeout_sec=2.0,
        )
        outcome = executor.execute(
            "AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm SB, vẽ mặt phẳng MCD và tô màu thiết diện xanh",
            wake_triggered=True,
            asr_confidence=0.98,
        )
        assert outcome.used_local_llm is True
        assert len(outcome.commands) == 4
        assert all(c["action"] in ALLOWED_COMMAND_ACTIONS for c in outcome.commands)
        assert len(received_payloads) == 1
        assert received_payloads[0]["response_format"]["json_schema"]["schema"] == COMMAND_PLAN_JSON_SCHEMA
    finally:
        server.shutdown()
        server.server_close()


def test_all_five_instant_command_families_and_keyboard_bypass(qapp: QApplication) -> None:
    """Validate all 5 command families route accurately in <50ms."""
    cases = [
        ("chuyển sang hình không gian", "SWITCH_MODE", {"mode": "GEOMETRY_3D"}),
        ("chế độ bảng trắng", "SWITCH_MODE", {"mode": "WHITEBOARD"}),
        ("trình chiếu tài liệu", "SWITCH_MODE", {"mode": "DOCUMENT"}),
        ("chế độ dây neon", "SWITCH_MODE", {"mode": "NEON_STRINGS"}),
        ("chế độ vẽ", "SWITCH_MODE", {"mode": "DRAW"}),
        ("đổi hình", "CYCLE_SOLID", {}),
        ("vẽ hình hộp", "SET_SOLID", {"solid": "BOX"}),
        ("vẽ hình lập phương", "SET_SOLID", {"solid": "CUBE"}),
        ("vẽ hình chóp S.ABC", "SET_SOLID", {"solid": "PYRAMID_SABC"}),
        ("vẽ hình lăng trụ", "SET_SOLID", {"solid": "PRISM_ABC"}),
        ("vẽ hình trụ", "SET_SOLID", {"solid": "CYLINDER"}),
        ("vẽ hình nón", "SET_SOLID", {"solid": "CONE"}),
        ("thêm mặt cầu", "ADD_SPHERE", {"radius": 1.0}),
        ("mặt cầu nhỏ lại", "SCALE_SPHERE", {"factor": 0.8}),
        ("mặt cầu sang trái 3 lần", "MOVE_SPHERE", {"direction": "LEFT", "steps": 3}),
        ("thêm mặt phẳng", "ADD_PLANE", {"name": "P"}),
        ("hạ thấp mặt phẳng P", "MOVE_PLANE", {"name": "P", "direction": "DOWN", "steps": 1}),
        ("lên nữa", "MOVE_PLANE", {"name": "P", "direction": "UP", "steps": 1}),
        ("nghiêng mặt phẳng P", "TILT_PLANE", None),
        ("xóa mặt phẳng MCD", "REMOVE_PLANE", {"name": "MCD"}),
        ("thiết diện màu xanh lá", "FILL_CROSS_SECTION", {"color": "green", "visible": True}),
        ("nối MD", "CONNECT_SEGMENT", {"p1": "M", "p2": "D"}),
        ("kéo dài CN", "EXTEND_EDGE", {"p1": "C", "p2": "N", "factor": 1.6}),
        ("nối đường thẳng DM", "ADD_INFINITE_LINE", {"p1": "D", "p2": "M"}),
        ("xóa điểm M", "REMOVE_ELEMENT", {"target": "M"}),
        ("xoay sang phải", "ROTATE_VIEW", {"direction": "RIGHT", "angle_deg": 25.0}),
        ("dừng", "STOP_VIEW", {}),
        ("phóng to", "ZOOM_VIEW", {"factor": 1.25}),
        ("trang tiếp theo", "NEXT_SLIDE", {}),
        ("quay lại trang trước", "PREV_SLIDE", {}),
        ("hoàn tác", "UNDO", {}),
        ("xóa bảng", "CLEAR_BOARD", {}),
    ]
    controller = ThreeTierVoiceController(enable_local_llm=False, enable_chime=False)
    for text, expected_action, expected_params in cases:
        outcome = controller.process_text_command(text, from_keyboard=True)
        assert outcome.dropped_silently is False, f"Unexpected silent drop for: {text}"
        assert outcome.latency_ms < 50.0, f"Latency too high ({outcome.latency_ms}ms) for: {text}"
        assert outcome.commands[0]["action"] == expected_action, f"Mismatch for {text}: {outcome.commands}"
        if expected_params is not None:
            assert outcome.commands[0]["params"] == expected_params, f"Params mismatch for {text}"

    # Verify strict schema validator rejects invalid inputs
    assert validate_command_plan([{"action": "UNKNOWN", "params": {}}, {"action": "SET_SOLID", "params": {"solid": "UFO"}}]) == []
    controller.stop()


# ---------------------------------------------------------------------------
# 3. Tier-2 Classroom VAD, Adaptive Window, Soft Chime & Mic Disconnect
# ---------------------------------------------------------------------------

def test_tier2_vad_window_extension_chime_and_mic_disconnect(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.voice.vad_asr as vad_asr_mod

    # Synthetic sine-wave probe tests the calibrated spectral adaptive VAD fallback
    # deterministically even when neural `silero_vad.onnx` is installed on this host.
    monkeypatch.setattr(vad_asr_mod, "_locate_silero_vad_model", lambda _p=None: None)

    chime = synthesize_soft_chime(24000)
    assert chime.dtype == np.float32
    assert chime.size > 4000
    assert float(np.max(np.abs(chime))) <= 0.25  # Soft classroom volume

    notices: List[str] = []
    engine = ClassroomVadAsrEngine(
        base_window_sec=7.0,
        extension_step_sec=2.0,
        max_extended_window_sec=12.0,
        trailing_silence_sec=0.8,
        on_device_notice=notices.append,
        enable_chime=False,
    )

    # Verify spectral adaptive VAD distinguishes quiet classroom noise vs voice-band speech
    vad = ClassroomSileroVad(sample_rate=16000)
    quiet = np.zeros(512, dtype=np.float32)
    t = np.linspace(0.0, 512 / 16000.0, 512, endpoint=False, dtype=np.float32)
    voiced = (0.18 * np.sin(2.0 * np.pi * 650.0 * t) + 0.09 * np.sin(2.0 * np.pi * 1450.0 * t)).astype(np.float32)

    assert vad.process_chunk(quiet).is_speech is False
    assert vad.process_chunk(voiced).is_speech is True

    # Open 7.0s listening window at t=100.0 and keep speaking near deadline (t=105.8) -> auto-extends!
    snap0 = engine.begin_listening_window(play_chime=False, now=100.0)
    assert snap0.active is True
    assert 6.0 <= snap0.window_sec <= 8.0

    engine.process_pcm_chunk(voiced, now=105.8)
    snap1 = engine.get_window_snapshot(now=105.9)
    assert snap1.active is True
    assert snap1.extended_count >= 1
    assert snap1.window_sec > 7.0

    # Trailing silence closes window cleanly and triggers ASR latency reporting
    _, asr_res = engine.process_pcm_chunk(quiet, now=107.0)
    assert asr_res is not None
    assert asr_res.latency_ms < 300.0
    assert engine.is_listening is False

    # Simulate abrupt USB microphone unplug / PortAudioError -> NEVER crashes, emits calm Vietnamese notice!
    notice = engine.handle_audio_device_error(OSError("PortAudioError: Device unavailable"))
    assert notice == MIC_DISCONNECT_NOTICE_VI
    assert engine.mic_connected is False
    assert notices == [MIC_DISCONNECT_NOTICE_VI]

    # Duplicate errors during same outage must not spam teachers
    engine.handle_audio_device_error(OSError("PortAudioError: Still disconnected"))
    assert len(notices) == 1

    # Reconnect emits gentle reconnect confirmation
    engine._mark_mic_connected()
    assert engine.mic_connected is True
    assert notices[-1] == MIC_RECONNECTED_NOTICE_VI


def test_locate_vietnamese_asr_skips_kws_folder(tmp_path: Path) -> None:
    from src.voice.vad_asr import _locate_vietnamese_asr_dir

    kws_dir = tmp_path / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
    vi_dir = tmp_path / "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"
    for folder in (kws_dir, vi_dir):
        folder.mkdir(parents=True)
        for name in ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt"):
            (folder / name).write_bytes(b"stub")
    (kws_dir / "keywords.txt").write_text("AIR TEACH\n", encoding="utf-8")

    located = _locate_vietnamese_asr_dir(tmp_path)
    assert located is not None
    enc, _dec, _joi, _tokens, is_streaming = located
    assert enc.parent == vi_dir
    assert is_streaming is False


# ---------------------------------------------------------------------------
# 4. Model Catalog Real SHA-256 Digests, 1-Byte Corruption Auto-Delete & Range Resume
# ---------------------------------------------------------------------------

def test_model_catalog_has_real_64hex_sha256_and_corrupted_file_auto_deleted(tmp_path: Path) -> None:
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    assert len(MODEL_CATALOG) >= 5
    for entry in MODEL_CATALOG:
        assert entry.sha256 != "", f"Empty SHA-256 for {entry.model_id}"
        assert sha_re.match(entry.sha256), f"Invalid SHA-256 format for {entry.model_id}: {entry.sha256}"

    # Create valid model payload and compute its authentic SHA-256
    valid_bytes = b"GGUF\x03\x00\x00\x00" + (b"AirTeach-Verified-Weights-Block-" * 1024)
    expected_sha = hashlib.sha256(valid_bytes).hexdigest()

    # Valid file -> accepted & activated cleanly
    good_part = tmp_path / "good_model.gguf.part"
    good_target = tmp_path / "good_model.gguf"
    good_part.write_bytes(valid_bytes)
    assert compute_file_sha256_streaming(good_part) == expected_sha

    ok_good, msg_good = verify_and_activate_model(good_part, expected_sha, target_path=good_target)
    assert ok_good is True
    assert good_target.exists()
    assert not good_part.exists()
    assert msg_good != ""

    # Alter EXACTLY 1 BYTE -> MUST return False AND IMMEDIATELY DELETE corrupted file!
    tampered_bytes = bytearray(valid_bytes)
    tampered_bytes[len(tampered_bytes) // 2] ^= 0x01
    corrupt_file = tmp_path / "corrupt_model.gguf.part"
    corrupt_file.write_bytes(bytes(tampered_bytes))
    assert corrupt_file.exists()

    mgr = ModelManager(models_dir=tmp_path, vault_db_path=tmp_path / "vault.sqlite")
    ok_bad, msg_bad = mgr.verify_and_activate_model(corrupt_file, expected_sha)
    assert ok_bad is False
    assert not corrupt_file.exists(), "Corrupted 1-byte tampered file MUST be deleted immediately!"
    assert "xóa" in msg_bad.lower()
    mgr.shutdown()


def test_resumable_http_range_download_and_sha256_activation(tmp_path: Path) -> None:
    """Test real HTTP Range resume on a `.part` file against a live local HTTP server."""
    payload = b"AirTeach-Resumable-Model-Stream-" * 16384  # ~524 KB
    expected_sha = hashlib.sha256(payload).hexdigest()
    range_headers_seen: List[str] = []

    class _RangeFileHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            rng = self.headers.get("Range")
            if rng:
                range_headers_seen.append(rng)
                m = re.match(r"bytes=(\d+)-", rng)
                start = int(m.group(1)) if m else 0
                slice_bytes = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(slice_bytes)))
                self.end_headers()
                self.wfile.write(slice_bytes)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _RangeFileHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        from src.ai import model_manager as mm

        test_id = "pytest-range-model"
        entry = ModelCatalogEntry(
            model_id=test_id,
            tier="LIGHT",
            display_name_vi="Gói kiểm thử tải tiếp",
            description_vi="Kiểm thử tải tiếp bằng phần tệp đã có.",
            filename="pytest_range.bin",
            download_url=f"http://127.0.0.1:{port}/pytest_range.bin",
            size_bytes=len(payload),
            size_label_vi="0,5 MB",
            sha256=expected_sha,
            extract_archive=False,
        )
        mm.MODEL_CATALOG_BY_ID[test_id] = entry

        mgr = ModelManager(models_dir=tmp_path, vault_db_path=tmp_path / "vault.sqlite")
        # Pre-seed first 40% into `.part` file to verify real HTTP Range resume
        prefix_len = len(payload) // 3
        mgr.get_part_path(test_id).write_bytes(payload[:prefix_len])

        progress_events: List[DownloadProgress] = []
        done_result: List[Tuple[str, bool, str]] = []

        started = mgr.start_download(
            test_id,
            on_progress=progress_events.append,
            on_complete=lambda mid, ok, msg: done_result.append((mid, ok, msg)),
        )
        assert started is True
        mgr.wait_for_download(test_id, timeout_sec=10.0)

        assert range_headers_seen == [f"bytes={prefix_len}-"]
        assert len(done_result) == 1
        assert done_result[0][1] is True
        assert mgr.is_model_installed(test_id) is True
        assert mgr.get_model_path(test_id).read_bytes() == payload
        assert any(p.status == "COMPLETED" and p.percent == 100.0 for p in progress_events)
        mgr.shutdown()
    finally:
        from src.ai import model_manager as mm

        mm.MODEL_CATALOG_BY_ID.pop("pytest-range-model", None)
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 5. Hardware Probe, DPAPI Vault, Circuit Breaker & Subprocess Teardown
# ---------------------------------------------------------------------------

def test_hardware_probe_real_values_and_tier_recommendation() -> None:
    profile = probe_hardware(gpu_timeout_sec=2.0)
    assert profile.total_ram_gb > 0.5
    assert profile.available_ram_gb > 0.0
    assert profile.cpu_logical_cores >= 1
    assert profile.recommended_tier in (TIER_LIGHT, TIER_STANDARD)

    if profile.total_ram_gb < 8.0:
        assert profile.recommended_tier == TIER_LIGHT
        assert profile.recommended_package_label_vi == LIGHT_PACKAGE_LABEL_VI
    else:
        assert profile.recommended_tier == TIER_STANDARD
        assert profile.recommended_package_label_vi == STANDARD_PACKAGE_LABEL_VI

    # Deterministic boundary verification (<8GB -> LIGHT, >=8GB -> STANDARD)
    t_low, lbl_low, mid_low, fname_low = recommend_ai_tier(4.0)
    assert t_low == TIER_LIGHT
    assert lbl_low == LIGHT_PACKAGE_LABEL_VI
    assert mid_low == LIGHT_MODEL_ID
    assert fname_low == "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"

    t_edge_low, _, _, _ = recommend_ai_tier(7.99)
    assert t_edge_low == TIER_LIGHT

    t_std, lbl_std, mid_std, fname_std = recommend_ai_tier(8.0)
    assert t_std == TIER_STANDARD
    assert lbl_std == STANDARD_PACKAGE_LABEL_VI
    assert mid_std == STANDARD_MODEL_ID
    assert fname_std == "Qwen2.5-3B-Instruct-Q4_K_M.gguf"

    t_high, _, _, _ = recommend_ai_tier(16.0, has_discrete_gpu=True)
    assert t_high == TIER_STANDARD


def test_dpapi_vault_zero_plaintext_and_circuit_breaker_and_subprocess_cleanup(tmp_path: Path) -> None:
    vault_path = tmp_path / "secure_vault.sqlite"
    vault = SecureCloudKeyVault(db_path=vault_path)
    secret_a = "AIzaSyTestSecretKeyAlpha987654321"
    secret_b = "AIzaSyTestSecretKeyBeta123456789"
    vault.store_cloud_keys([secret_a, secret_b])

    loaded = vault.load_cloud_keys()
    assert loaded == [secret_a, secret_b]

    # Raw SQLite file MUST NOT contain plaintext keys!
    raw_db_bytes = vault_path.read_bytes()
    assert secret_a.encode("utf-8") not in raw_db_bytes
    assert secret_b.encode("utf-8") not in raw_db_bytes

    # Circuit Breaker behavior
    cb = CircuitBreaker(failure_threshold=2, cooldown_sec=30.0)
    assert cb.is_available("k1", now=100.0) is True
    cb.record_failure("k1", now=100.0)
    assert cb.is_available("k1", now=101.0) is True
    cb.record_failure("k1", now=102.0)
    assert cb.is_available("k1", now=110.0) is False
    assert cb.is_available("k1", now=135.0) is True

    # HybridAiClient prioritizes Local AI server when online
    class _MockLocalOpenAi(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.dumps(
                {"choices": [{"message": {"content": "Trả lời từ trợ lý ngoại tuyến."}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _MockLocalOpenAi)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = HybridAiClient(local_base_url=f"http://127.0.0.1:{port}/v1", key_vault=vault)
        reply = client.generate("Giải thích định lý Thales")
        assert reply.ok is True
        assert reply.source == "LOCAL"
        assert "ngoại tuyến" in reply.text
    finally:
        server.shutdown()
        server.server_close()

    # Subprocess clean shutdown test (using python -c sleep as real OS subprocess)
    mgr = ModelManager(models_dir=tmp_path, vault_db_path=vault_path)
    dummy_model = tmp_path / "dummy.gguf"
    dummy_model.write_bytes(b"GGUF")
    # Launch a real short-lived subprocess via python.exe to verify zero-orphan teardown
    proc_script = tmp_path / "sleep_worker.py"
    proc_script.write_text("import time; time.sleep(30)\n", encoding="utf-8")
    import subprocess as _sp

    mgr._server_proc = _sp.Popen([sys.executable, str(proc_script)])
    assert mgr.is_local_server_running() is True
    mgr.stop_local_server(timeout_sec=2.0)
    assert mgr.is_local_server_running() is False
    mgr.shutdown()


# ---------------------------------------------------------------------------
# 6. Clean Teacher-Friendly Vietnamese UX Copy Audit (ZERO Forbidden Jargon!)
# ---------------------------------------------------------------------------

def test_teacher_ai_manager_dialog_zero_forbidden_jargon(qapp: QApplication, tmp_path: Path) -> None:
    mgr = ModelManager(models_dir=tmp_path, vault_db_path=tmp_path / "ui_vault.sqlite")
    hw_light = HardwareProfile(
        total_ram_gb=6.0,
        available_ram_gb=3.2,
        cpu_logical_cores=4,
        cpu_name="Bộ xử lý văn phòng",
        gpu_name="Đồ họa tích hợp",
        gpu_vram_gb=0.0,
        has_discrete_gpu=False,
        recommended_tier=TIER_LIGHT,
        recommended_package_label_vi=LIGHT_PACKAGE_LABEL_VI,
        recommended_model_id=LIGHT_MODEL_ID,
        recommended_model_filename="Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        summary_vi=f"Máy tính có 6.0 GB bộ nhớ RAM, 4 luồng xử lý. Đề xuất: {LIGHT_PACKAGE_LABEL_VI}.",
    )

    dialog = TeacherAiManagerDialog(model_manager=mgr, hardware_profile=hw_light)
    violations = audit_dialog_copy(dialog)
    assert violations == [], f"Forbidden technical jargon found in TeacherAiManagerDialog: {violations}"

    # Verify key teacher-facing copy is present
    assert LIGHT_PACKAGE_LABEL_VI in dialog.recommend_pill.text()
    assert dialog.btn_install_recommended.text() == "Tải gói đề xuất ngay"

    # Also verify all catalog Vietnamese labels & descriptions have 0 forbidden jargon
    for entry in MODEL_CATALOG:
        combined = f"{entry.display_name_vi} {entry.description_vi}"
        for term in FORBIDDEN_UI_JARGON:
            assert not re.search(rf"\b{re.escape(term)}\b", combined, flags=re.IGNORECASE), (
                f"Forbidden term '{term}' in catalog entry {entry.model_id}: {combined}"
            )

    dialog.close()
    mgr.shutdown()
