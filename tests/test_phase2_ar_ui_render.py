#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 Verification Suite: Teacher Dark Glassmorphism UI, Collapsible 4-Mode
Floating Dock, Voice Status Overlay (2.5s Auto-Hide), 21-Joint Neon Hands,
2-Hand Vibrating Neon Strings, and 60+ FPS AR 3D Textbook Geometry Viewport.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from cv_engine.rust_bridge import map_landmarks_batch_to_canvas_fast
from src.render.ar_3d_renderer import AR3DGeometryViewport, SOLID_ORDER
from src.render.neon_hand_fx import (
    FINGERTIP_PAIRS,
    MIDDLE_MCP_INDEX,
    WRIST_INDEX,
    NeonHandRenderer,
    NeonStringsRenderer,
)
from src.ui.design_system import (
    COLORS,
    CROSS_SECTION_PALETTE,
    FORBIDDEN_UI_JARGON,
    FSM_NEON_COLORS,
    PRIMITIVE_COLORS,
    SPACING,
    TYPOGRAPHY,
    audit_widget_tree_copy,
    build_teacher_qss,
    contrast_ratio,
    find_forbidden_ui_jargon,
    load_classroom_fonts,
    resolve_fsm_neon_color,
)
from src.ui.floating_dock import AppWorkMode, CollapsibleFloatingDock
from src.ui.voice_status_bar import (
    AWAKE_PROMPT_VI,
    COMMAND_INPUT_PLACEHOLDER_VI,
    SLEEPING_PROMPT_VI,
    TOAST_AUTO_HIDE_MS,
    VoiceStatusOverlayBar,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_sample_hand(
    center_x: float,
    center_y: float,
    scale: float = 0.16,
    *,
    flip_x: float = 1.0,
) -> List[Tuple[float, float, float]]:
    """Build a realistic 21-landmark normalized MediaPipe hand pose."""
    offsets = [
        (0.00, 0.55),   # 0 WRIST
        (-0.28, 0.42),  # 1 THUMB_CMC
        (-0.44, 0.25),  # 2 THUMB_MCP
        (-0.56, 0.08),  # 3 THUMB_IP
        (-0.66, -0.08), # 4 THUMB_TIP
        (-0.24, 0.06),  # 5 INDEX_MCP
        (-0.28, -0.22), # 6 INDEX_PIP
        (-0.30, -0.42), # 7 INDEX_DIP
        (-0.31, -0.60), # 8 INDEX_TIP
        (-0.04, 0.00),  # 9 MIDDLE_MCP
        (-0.04, -0.30), # 10 MIDDLE_PIP
        (-0.04, -0.52), # 11 MIDDLE_DIP
        (-0.04, -0.72), # 12 MIDDLE_TIP
        (0.16, 0.05),   # 13 RING_MCP
        (0.19, -0.23),  # 14 RING_PIP
        (0.21, -0.44),  # 15 RING_DIP
        (0.22, -0.62),  # 16 RING_TIP
        (0.35, 0.15),   # 17 PINKY_MCP
        (0.41, -0.08),  # 18 PINKY_PIP
        (0.45, -0.25),  # 19 PINKY_DIP
        (0.48, -0.40),  # 20 PINKY_TIP
    ]
    return [
        (
            max(0.02, min(0.98, center_x + ox * scale * flip_x)),
            max(0.02, min(0.98, center_y + oy * scale)),
            0.0,
        )
        for ox, oy in offsets
    ]


def _count_pixels_near_hue(
    image: QImage,
    target_hex: str,
    *,
    max_channel_diff: int = 80,
) -> int:
    """Count non-dark pixels in a QImage close to `target_hex`."""
    target = QColor(target_hex)
    tr, tg, tb = target.red(), target.green(), target.blue()
    converted = image.convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = converted.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(
        (converted.height(), converted.width(), 4)
    )
    dr = np.abs(arr[:, :, 0].astype(np.int32) - tr)
    dg = np.abs(arr[:, :, 1].astype(np.int32) - tg)
    db = np.abs(arr[:, :, 2].astype(np.int32) - tb)
    mask = (dr <= max_channel_diff) & (dg <= max_channel_diff) & (db <= max_channel_diff)
    return int(np.count_nonzero(mask))


def test_design_system_tokens_wcag_and_jargon_audit(qapp):
    # 4px spacing grid check
    for key, val in SPACING.items():
        assert val % 4 == 0 and val >= 4, f"Spacing {key}={val} breaks 4px grid"

    # Canonical FSM neon palette check
    assert resolve_fsm_neon_color("POINTER") == "#FACC15"
    assert resolve_fsm_neon_color("HOVER") == "#FACC15"
    assert resolve_fsm_neon_color("DRAWING") == "#00F5D4"
    assert resolve_fsm_neon_color("ROTATE_3D") == "#C084FC"
    assert resolve_fsm_neon_color("TWO_HAND_ORBIT_3D") == "#C084FC"
    assert resolve_fsm_neon_color("ERASE") == "#FB7185"
    assert resolve_fsm_neon_color("PAN_ERASE") == "#FB7185"

    # WCAG AA >= 4.5:1 classroom projector contrast check
    for bg_key in ("bg_canvas", "bg_surface", "bg_surface_elevated"):
        bg_hex = COLORS[bg_key]
        assert contrast_ratio(COLORS["text_primary"], bg_hex) >= 4.5
        assert contrast_ratio(COLORS["text_secondary"], bg_hex) >= 4.5
        assert contrast_ratio(COLORS["text_muted"], bg_hex) >= 4.5
    assert contrast_ratio(COLORS["text_on_accent"], COLORS["accent_primary"]) >= 4.5

    # Bundled Vietnamese font registration + QSS generation
    loaded_fonts = load_classroom_fonts()
    assert len(loaded_fonts) >= 1
    qss = build_teacher_qss()
    assert "Noto Sans" in qss
    assert "AirTeachFloatingDock" in qss
    assert "AirTeachVoiceStatusBar" in qss
    assert find_forbidden_ui_jargon(qss) == []

    # Forbidden UI jargon detector catches all 11 prohibited technical terms
    assert len(FORBIDDEN_UI_JARGON) == 11
    for term in FORBIDDEN_UI_JARGON:
        hits = find_forbidden_ui_jargon(f"Cấu hình {term} hệ thống")
        assert term in hits, f"Expected jargon detector to flag {term!r}"

    # Clean Vietnamese teacher text has zero hits
    clean_vi = "Hình học Không gian 3D — Vẽ hình chóp S.ABCD và tô màu thiết diện xanh dương"
    assert find_forbidden_ui_jargon(clean_vi) == []

    # audit_widget_tree_copy catches violations on text, tooltips, and placeholders
    dirty_root = QWidget()
    lay = QVBoxLayout(dirty_root)
    lbl = QLabel("Chạy mô hình ONNX và GGUF", dirty_root)
    btn = QPushButton("Cài đặt", dirty_root)
    btn.setToolTip("Nhập khóa API để kích hoạt LLM")
    inp = QLineEdit(dirty_root)
    inp.setPlaceholderText("Kiểm tra bộ đệm Ring Buffer và VAD")
    lay.addWidget(lbl)
    lay.addWidget(btn)
    lay.addWidget(inp)

    violations = audit_widget_tree_copy(dirty_root)
    violated_blob = " ".join(v[1] for v in violations)
    for expected in ("ONNX", "GGUF", "API", "LLM", "Ring Buffer", "VAD"):
        assert expected in violated_blob
    dirty_root.close()


def test_collapsible_floating_dock_modes_and_3d_controls(qapp):
    host = QWidget()
    host.resize(1366, 768)
    dock = CollapsibleFloatingDock(host)
    host.show()
    dock.show()
    dock.reposition_in_parent(host.size())
    qapp.processEvents()

    # Exact 4-mode Vietnamese labels
    assert AppWorkMode.WHITEBOARD.label_vi == "Bảng trắng thông minh"
    assert AppWorkMode.GEOMETRY_3D.label_vi == "Hình học Không gian 3D"
    assert AppWorkMode.DOCUMENT.label_vi == "Trình chiếu Tài liệu"
    assert AppWorkMode.NEON_STRINGS.label_vi == "Dây Neon tương tác"

    mode_events: List[str] = []
    geo_events: List[dict] = []
    dock.mode_changed.connect(mode_events.append)
    dock.geometry_action.connect(geo_events.append)

    # Contextual 3D bar hidden in WHITEBOARD
    assert dock.current_mode() == AppWorkMode.WHITEBOARD
    assert not dock.geometry_controls_bar.isVisible()

    # Switch through all 4 modes
    dock.mode_button(AppWorkMode.GEOMETRY_3D).click()
    qapp.processEvents()
    assert dock.current_mode() == AppWorkMode.GEOMETRY_3D
    assert dock.geometry_controls_bar.isVisible()
    assert mode_events[-1] == "GEOMETRY_3D"

    # Zero button overflow / overlap at 1366x768
    dock.reposition_in_parent(host.size())
    qapp.processEvents()
    assert dock.width() <= 1366

    # Exercise contextual 3D controls
    dock._solid_buttons["BOX"].click()
    dock._solid_buttons["CUBE"].click()
    dock._solid_buttons["SPHERE"].click()
    dock._solid_buttons["PYRAMID_SABCD"].click()
    dock.add_plane_btn.click()
    assert any(e["action"] == "SET_SOLID" and e["params"]["kind"] == "BOX" for e in geo_events)
    assert any(e["action"] == "SET_SOLID" and e["params"]["kind"] == "CUBE" for e in geo_events)
    assert any(e["action"] == "SET_SOLID" and e["params"]["kind"] == "SPHERE" for e in geo_events)
    assert any(e["action"] == "ADD_PLANE" and e["params"]["name"] == "P" for e in geo_events)

    # Cycle across all 5 cross-section colors (Vàng -> Xanh dương -> Đỏ -> Cam -> Xanh lá -> Vàng)
    cycled_colors = [dock.cycle_cross_section_color() for _ in range(len(CROSS_SECTION_PALETTE))]
    assert set(cycled_colors) == {"yellow", "blue", "red", "orange", "green"}

    # Toggle soothing camera dim
    dock.camera_dim_btn.click()
    assert geo_events[-1]["action"] == "SET_CAMERA_DIM"
    assert geo_events[-1]["params"]["enabled"] is True
    dock.camera_dim_btn.click()
    assert geo_events[-1]["params"]["enabled"] is False

    # Switch to DOCUMENT and NEON_STRINGS
    dock.mode_button(AppWorkMode.DOCUMENT).click()
    assert not dock.geometry_controls_bar.isVisible()
    dock.mode_button(AppWorkMode.NEON_STRINGS).click()
    assert mode_events[-2:] == ["DOCUMENT", "NEON_STRINGS"]

    # 1-click collapse / expand pill
    expanded_width = dock.sizeHint().width()
    assert dock.collapse_pill_btn.text() == "Thu gọn"
    dock.collapse_pill_btn.click()
    qapp.processEvents()
    assert dock.is_collapsed() is True
    assert dock.collapse_pill_btn.text() == "Mở thanh công cụ"
    assert not dock.mode_buttons_container.isVisible()
    assert dock.sizeHint().width() < expanded_width

    dock.collapse_pill_btn.click()
    qapp.processEvents()
    assert dock.is_collapsed() is False
    assert dock.collapse_pill_btn.text() == "Thu gọn"
    assert dock.mode_buttons_container.isVisible()

    # Strict 0-jargon copy audit
    assert audit_widget_tree_copy(dock) == []
    host.close()


def test_voice_status_bar_wake_mic_hit_input_and_2500ms_autohide(qapp):
    parent = QWidget()
    parent.resize(1280, 720)
    bar = VoiceStatusOverlayBar(parent)
    bar.setGeometry(40, 610, 1200, 96)
    parent.show()
    bar.show()
    qapp.processEvents()

    # Default sleeping state & clean placeholder
    assert bar.wake_state() == "SLEEPING"
    assert bar.state_label.text() == SLEEPING_PROMPT_VI
    assert bar.command_input.placeholderText() == COMMAND_INPUT_PLACEHOLDER_VI
    assert bar.toast_timer.interval() == TOAST_AUTO_HIDE_MS == 2500

    # Awake state triggers glowing cyan pulse
    bar.set_wake_state("AWAKE")
    assert bar.wake_state() == "AWAKE"
    assert bar.state_label.text() == AWAKE_PROMPT_VI
    assert bar.mic_button.is_awake() is True

    # Render mic button to verify paintEvent succeeds in both states
    bar.grab()
    bar.set_wake_state("SLEEPING")
    bar.grab()

    # Gesture hit-test on mic_button_rect_in_parent()
    mic_rect = bar.mic_button_rect_in_parent()
    assert mic_rect.width() >= 40 and mic_rect.height() >= 40
    assert mic_rect.x() >= 40 and mic_rect.y() >= 610
    assert bar.hit_test_mic_point(mic_rect.center()) is True
    assert bar.hit_test_mic_point(QPoint(5, 5)) is False

    mic_clicks: List[bool] = []
    bar.mic_clicked.connect(lambda: mic_clicks.append(True))
    bar.mic_button.click()
    assert len(mic_clicks) == 1

    # Keyboard quick command submission for noisy classrooms
    submitted: List[str] = []
    bar.command_submitted.connect(submitted.append)
    bar.command_input.setText("vẽ hình chóp S.ABCD, tô màu thiết diện xanh")
    bar.command_input.returnPressed.emit()
    assert submitted == ["vẽ hình chóp S.ABCD, tô màu thiết diện xanh"]
    assert bar.command_input.text() == ""
    assert bar.subtitle_label.isVisible()

    # Confirmation toast auto-hides after exact 2.5s (2500ms QTimer)
    hidden_events: List[bool] = []
    bar.toast_hidden.connect(lambda: hidden_events.append(True))
    t_show = time.perf_counter()
    bar.show_confirmation_toast("Đã tô màu thiết diện: Xanh dương.")
    assert bar.toast_label.isVisible()
    assert bar.toast_timer.isActive()
    assert bar.toast_timer.interval() == 2500

    # Wait for the real 2500ms QTimer to expire cleanly
    loop = QEventLoop()
    bar.toast_hidden.connect(loop.quit)
    QTimer.singleShot(3500, loop.quit)
    loop.exec()
    elapsed_ms = (time.perf_counter() - t_show) * 1000.0

    assert len(hidden_events) == 1
    assert not bar.toast_label.isVisible()
    assert 2350.0 <= elapsed_ms <= 3400.0, f"Unexpected auto-hide elapsed: {elapsed_ms:.1f}ms"

    # Strict 0-jargon copy audit
    assert audit_widget_tree_copy(bar) == []
    parent.close()


def test_neon_hand_colors_and_two_hand_neon_strings(qapp):
    hand_fx = NeonHandRenderer()
    strings_fx = NeonStringsRenderer()

    left_hand = _make_sample_hand(0.30, 0.52, scale=0.16, flip_x=1.0)
    right_hand = _make_sample_hand(0.70, 0.52, scale=0.16, flip_x=-1.0)

    state_expectations = [
        ("POINTER", "#FACC15"),
        ("DRAWING", "#00F5D4"),
        ("TWO_HAND_ORBIT_3D", "#C084FC"),
        ("ERASE", "#FB7185"),
    ]

    for state_name, expected_hex in state_expectations:
        img = QImage(640, 360, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor("#070B14"))
        painter = QPainter(img)
        info = hand_fx.render_hand(
            painter,
            left_hand,
            fsm_state=state_name,
            cam_size=(640.0, 480.0),
            view_size=(640.0, 360.0),
            mirror=True,
            dpi_scale=1.0,
            normalized=True,
            phase_sec=0.4,
        )
        painter.end()

        assert info["drawn"] is True
        assert info["color_hex"] == expected_hex
        assert info["joints_drawn"] == 21
        assert info["bones_drawn"] == 23
        mapped = info["mapped_points"]
        expected_palm_x = 0.5 * (mapped[WRIST_INDEX][0] + mapped[MIDDLE_MCP_INDEX][0])
        expected_palm_y = 0.5 * (mapped[WRIST_INDEX][1] + mapped[MIDDLE_MCP_INDEX][1])
        assert math.isclose(info["palm_center"][0], expected_palm_x, abs_tol=1e-4)
        assert math.isclose(info["palm_center"][1], expected_palm_y, abs_tol=1e-4)
        assert _count_pixels_near_hue(img, expected_hex) > 40

    # Two-hand Neon Strings connecting all 5 fingertip pairs (4-4, 8-8, 12-12, 16-16, 20-20)
    expected_left = map_landmarks_batch_to_canvas_fast(
        left_hand, 640.0, 480.0, 1280.0, 720.0, mirror=True, dpi_scale=1.0
    )
    expected_right = map_landmarks_batch_to_canvas_fast(
        right_hand, 640.0, 480.0, 1280.0, 720.0, mirror=True, dpi_scale=1.0
    )

    str_img = QImage(1280, 720, QImage.Format.Format_ARGB32_Premultiplied)
    str_img.fill(QColor("#070B14"))
    painter = QPainter(str_img)
    str_info = strings_fx.render_strings(
        painter,
        left_hand,
        right_hand,
        cam_size=(640.0, 480.0),
        view_size=(1280.0, 720.0),
        mirror=True,
        dpi_scale=1.0,
        normalized=True,
        phase_sec=1.2,
    )
    painter.end()

    assert str_info["pairs_drawn"] == 5
    assert str_info["pair_indices"] == list(FINGERTIP_PAIRS)
    for idx, (l_i, r_i) in enumerate(FINGERTIP_PAIRS):
        (sx, sy), (ex, ey) = str_info["endpoints"][idx]
        assert math.isclose(sx, expected_left[l_i][0], abs_tol=1e-4)
        assert math.isclose(sy, expected_left[l_i][1], abs_tol=1e-4)
        assert math.isclose(ex, expected_right[r_i][0], abs_tol=1e-4)
        assert math.isclose(ey, expected_right[r_i][1], abs_tol=1e-4)

    # Bright white core + neon glow rendered along strings
    assert _count_pixels_near_hue(str_img, "#FFFFFF", max_channel_diff=30) > 150


def test_ar_3d_viewport_hidden_lines_cross_sections_and_interactions(qapp):
    viewport = AR3DGeometryViewport(prefer_opengl=True)
    viewport.resize(1280, 720)
    viewport.show()
    qapp.processEvents()

    # 1. Default PYRAMID_SABCD produces BOTH visible (solid) & hidden (dashed) edges
    img_default = viewport.render_to_image(1280, 720)
    stats = viewport.last_paint_stats
    state = viewport.get_scene_state()
    assert state["solid_kind"] == "PYRAMID_SABCD"
    assert state["visible_edge_count"] > 0
    assert state["hidden_edge_count"] > 0
    assert stats["solid_edges_drawn"] > 0
    assert stats["dashed_edges_drawn"] > 0
    assert stats["solid_pen_style"] == Qt.PenStyle.SolidLine
    assert stats["hidden_pen_style"] == Qt.PenStyle.DashLine
    assert not img_default.isNull()

    # 2. Textbook construction: M midpoint of SB -> plane (MCD) -> cross-section colors
    r1 = viewport.apply_command({"action": "ADD_MIDPOINT", "params": {"name": "M", "p1": "S", "p2": "B"}})
    assert r1["ok"] is True
    r2 = viewport.apply_command(
        {"action": "SET_PLANE_POINTS", "params": {"name": "MCD", "p1": "M", "p2": "C", "p3": "D"}}
    )
    assert r2["ok"] is True

    for color_key, expected_hex in (
        ("yellow", "#FACC15"),
        ("blue", "#38BDF8"),
        ("red", "#FB7185"),
        ("orange", "#FB923C"),
        ("green", "#34D399"),
    ):
        rc = viewport.apply_command(
            {"action": "SET_CROSS_SECTION_COLOR", "params": {"color": color_key}}
        )
        assert rc["ok"] is True
        frame = viewport.render_to_image(1280, 720)
        snap = viewport.get_scene_state()["snapshot"]
        assert len(snap["cross_sections"]) >= 1
        cs = snap["cross_sections"][0]
        assert len(cs["points2d"]) >= 3
        assert cs["area"] > 0.0
        assert _count_pixels_near_hue(frame, expected_hex, max_channel_diff=115) > 50

    # 3. All supported solids + sphere plane intersection circle
    for solid_kind in SOLID_ORDER:
        rs = viewport.apply_command({"action": "SET_SOLID", "params": {"kind": solid_kind}})
        assert rs["ok"] is True
        assert viewport.get_scene_state()["solid_kind"] == solid_kind

    # On SPHERE, adding plane (P) produces a 64-point circle intersection
    rp = viewport.apply_command({"action": "ADD_PLANE", "params": {"name": "P"}})
    assert rp["ok"] is True
    sphere_snap = viewport.get_scene_state()["snapshot"]
    assert sphere_snap["sphere"] is not None
    assert len(sphere_snap["sphere"]["circle_intersections2d"]) >= 1
    assert len(sphere_snap["sphere"]["circle_intersections2d"][0]) >= 32

    # 4. Live camera frame + chalkboard dim alpha reduces bright background glare
    bright_cam = QImage(640, 480, QImage.Format.Format_RGB888)
    bright_cam.fill(QColor(220, 225, 230))
    viewport.set_camera_frame(bright_cam)
    viewport.set_camera_dim_alpha(0.0)
    undimmed = viewport.render_to_image(640, 360, copy_buffer=True)
    viewport.set_camera_dim_alpha(0.65)
    dimmed = viewport.render_to_image(640, 360, copy_buffer=True)
    assert dimmed.pixelColor(20, 340).lightness() < undimmed.pixelColor(20, 340).lightness()

    # 5. Dual Neon Hands + 2-Hand Neon Strings integrated on viewport
    left_hand = _make_sample_hand(0.28, 0.54, flip_x=1.0)
    right_hand = _make_sample_hand(0.72, 0.54, flip_x=-1.0)
    viewport.set_neon_strings_mode(True)
    viewport.update_hands(left_hand, right_hand, "TWO_HAND_ORBIT_3D")
    viewport.render_to_image(1280, 720)
    assert viewport.last_paint_stats["hands_drawn"] == 2
    assert viewport.last_paint_stats["neon_string_pairs_drawn"] == 5

    # 6. Mouse orbit drag + wheel zoom update camera state
    before_yaw = viewport.get_scene_state()["camera_yaw_deg"]
    before_zoom = viewport.get_scene_state()["camera_zoom"]
    press_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(400.0, 300.0),
        QPointF(400.0, 300.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move_ev = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(460.0, 320.0),
        QPointF(460.0, 320.0),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(460.0, 320.0),
        QPointF(460.0, 320.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    wheel_ev = QWheelEvent(
        QPointF(460.0, 320.0),
        QPointF(460.0, 320.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    viewport.mousePressEvent(press_ev)
    viewport.mouseMoveEvent(move_ev)
    viewport.mouseReleaseEvent(release_ev)
    viewport.wheelEvent(wheel_ev)
    after_state = viewport.get_scene_state()
    assert after_state["camera_yaw_deg"] != before_yaw
    assert after_state["camera_zoom"] > before_zoom

    # 7. End-to-end Dock + Voice canonical command pipeline -> Viewport + zero jargon audit
    dock = CollapsibleFloatingDock(initial_mode=AppWorkMode.GEOMETRY_3D)
    dock.geometry_action.connect(viewport.apply_command)
    dock._solid_buttons["CUBE"].click()
    dock.add_plane_btn.click()
    dock.cycle_cross_section_color()
    wired_state = viewport.get_scene_state()
    assert wired_state["solid_kind"] == "CUBE"
    assert wired_state["cross_section_count"] >= 1

    # Voice-router / RustGeometry3DScene canonical multi-step sequence
    for step_cmd in (
        {"action": "SET_SOLID", "params": {"kind": "PYRAMID_SABCD"}},
        {"action": "ADD_MIDPOINT", "params": {"name": "M", "edge": "SB"}},
        {"action": "DEFINE_PLANE_3PTS", "params": {"name": "MCD", "points": "MCD"}},
        {"action": "FILL_CROSS_SECTION", "params": {"color": "blue", "visible": True}},
        {"action": "MOVE_PLANE", "params": {"name": "MCD", "dir": "DOWN", "step": 0.1}},
        {"action": "ROTATE_VIEW", "params": {"dir": "RIGHT"}},
        {"action": "ZOOM_VIEW", "params": {"dir": "IN"}},
    ):
        step_res = viewport.apply_command(step_cmd)
        assert step_res["ok"] is True, f"Step failed: {step_cmd} -> {step_res}"
    assert viewport.get_scene_state()["cross_section_count"] >= 1
    assert audit_widget_tree_copy(viewport) == []

    dock.close()
    viewport.close()


def test_ar_3d_viewport_60fps_render_benchmark(qapp):
    viewport = AR3DGeometryViewport(prefer_opengl=False)
    viewport.apply_command({"action": "SET_SOLID", "params": {"kind": "PYRAMID_SABCD"}})
    viewport.apply_command({"action": "ADD_PLANE", "params": {"name": "P"}})
    viewport.apply_command({"action": "SET_CROSS_SECTION_COLOR", "params": {"color": "blue"}})

    cam_img = QImage(640, 480, QImage.Format.Format_RGB888)
    cam_img.fill(QColor(34, 48, 66))
    viewport.set_camera_frame(cam_img)
    viewport.set_camera_dim_alpha(0.45)

    left_hand = _make_sample_hand(0.28, 0.54, flip_x=1.0)
    right_hand = _make_sample_hand(0.72, 0.54, flip_x=-1.0)
    viewport.set_neon_strings_mode(True)
    viewport.update_hands(left_hand, right_hand, "TWO_HAND_ORBIT_3D")

    # Warm-up pass
    for _ in range(5):
        viewport.render_to_image(1280, 720)

    # Full 1280x720 60-frame continuous AR 3D + 2 Neon Hands + 5 Neon Strings benchmark
    num_frames = 60
    t0 = time.perf_counter()
    for i in range(num_frames):
        viewport.apply_command({"action": "ROTATE_CAMERA", "params": {"dyaw_deg": 2.0, "dpitch_deg": 0.0}})
        img = viewport.render_to_image(1280, 720)
        assert not img.isNull()
    elapsed = max(1e-6, time.perf_counter() - t0)
    fps = num_frames / elapsed
    avg_ms = (elapsed / num_frames) * 1000.0

    assert fps >= 60.0, f"AR 3D render throughput below 60 FPS target: {fps:.1f} FPS ({avg_ms:.2f} ms/frame)"
    viewport.close()
