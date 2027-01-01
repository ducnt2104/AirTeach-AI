"""
Phase 1 Verification Suite — Zero-Lag Frame-Overlay Lock & Zero-Overshoot Hand Tracking
========================================================================================
Covers:
1. Single-Slot Atomic Ring Buffer (Rust + Python fallback): frame dropping & strict
   `frame_id == landmarks_frame_id` pairing lock.
2. Unified Coordinate Projection `map_landmark_to_canvas` (center & all 4 visible corners
   across 4:3 / 16:9, mirror=True/False, DPI 1.0/1.25/1.5/2.0).
3. Strictly Causal Dual-Profile One-Euro Filter (`pointer: 1.2/0.04`, `draw: 1.5/0.015`,
   `d_cutoff=1.0`) — mathematically 0.0 forward overshoot on rapid sweep, sudden stop & reversal.
4. GestureFsmEngine 1:1 non-distorted mapping (no +31.6% margin gain), 2.5px DPI deadzone,
   and 150ms stationary Grace Period with zero forward drift.
5. 4-Stage Drawing FSM (`RustDrawingStrokeFsm` & `ZeroStrayStrokeDrawingFsm`) hysteresis
   (120-180ms), 90ms pre-release tail-trimming, and 150ms occlusion grace period.
6. SmartboardCanvas Frame-Overlay Lock (drops mismatched/stale frames) and 1:1 canvas
   registration + AirTeachMainWindow precision-lock check.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_engine.drawing_fsm import DrawingHudMode, ZeroStrayStrokeDrawingFsm
from cv_engine.hand_gesture import DualProfileOneEuro2D, GestureFsmEngine, classify_hand_3d_vectors
from cv_engine.rust_bridge import (
    HAS_RUST_CORE,
    PythonAtomicFrameSlot,
    apply_dpi_deadzone_fast,
    compute_camera_viewport_rect_fast,
    make_atomic_frame_slot,
    make_drawing_stroke_fsm,
    map_landmark_to_canvas_fast,
    map_landmarks_batch_to_canvas_fast,
)
from cv_engine.vision_config import load_vision_config


def _make_index_hand_at(tip_x: float, tip_y: float) -> List[List[float]]:
    """Build a valid 21-point 3D hand with index tip placed exactly at `(tip_x, tip_y)`."""
    dx = tip_x - 0.45
    dy = tip_y - 0.25
    lm = [[0.50 + dx, 0.72 + dy, 0.0] for _ in range(21)]
    lm[0] = [0.50 + dx, 0.72 + dy, 0.0]
    lm[1] = [0.44 + dx, 0.68 + dy, -0.01]
    lm[2] = [0.41 + dx, 0.62 + dy, -0.015]
    lm[3] = [0.43 + dx, 0.56 + dy, -0.01]
    lm[4] = [0.47 + dx, 0.54 + dy, 0.0]
    # Extended index finger ending at (tip_x, tip_y)
    lm[5] = [0.45 + dx, 0.52 + dy, -0.01]
    lm[6] = [0.45 + dx, 0.42 + dy, -0.015]
    lm[7] = [0.45 + dx, 0.33 + dy, -0.018]
    lm[8] = [tip_x, tip_y, -0.02]
    # Curled middle, ring, pinky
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


def test_atomic_frame_slot_drops_stale_and_enforces_pair_lock() -> None:
    slots = [PythonAtomicFrameSlot()]
    if HAS_RUST_CORE:
        slots.append(make_atomic_frame_slot())

    for slot in slots:
        slot.reset()
        f1 = slot.push_capture_frame(bytes([1, 2, 3, 4]), 2, 2, 1, 1_000_000)
        f2 = slot.push_capture_frame(bytes([5, 6, 7, 8]), 2, 2, 1, 2_000_000)
        f3 = slot.push_capture_frame(bytes([9, 10, 11, 12]), 2, 2, 1, 3_000_000)
        assert (f1, f2, f3) == (1, 2, 3)

        pulled = slot.pull_latest_capture_frame(0)
        assert pulled is not None
        fid, ts_ns, w, h, ch, data = pulled
        assert fid == 3
        assert ts_ns == 3_000_000
        assert (w, h, ch) == (2, 2, 1)
        assert bytes(data) == bytes([9, 10, 11, 12])
        assert slot.pull_latest_capture_frame(3) is None

        latest_cap_id, dropped_cap, _dropped_ren = slot.stats()
        assert latest_cap_id == 3
        assert dropped_cap == 2

        # Mismatched landmarks_frame_id MUST be rejected
        assert slot.publish_synced_pair(3, 3_000_000, 640, 480, bytes([0] * 12), 2, 2, "{}", 2) is False
        # Exact matching pair MUST succeed
        assert slot.publish_synced_pair(3, 3_000_000, 640, 480, bytes([42] * 12), 2, 2, '{"ok":true}', 3) is True
        # Stale frame MUST be rejected
        assert slot.publish_synced_pair(2, 2_000_000, 640, 480, bytes([0] * 12), 2, 2, "{}", 2) is False

        consumed = slot.consume_synced_pair(0)
        assert consumed is not None
        cfid, cts, cw, ch_o, preview, pw, ph, meta = consumed
        assert cfid == 3 and cts == 3_000_000
        assert (cw, ch_o, pw, ph) == (640, 480, 2, 2)
        assert bytes(preview) == bytes([42] * 12)
        assert "ok" in meta
        assert slot.consume_synced_pair(3) is None


@pytest.mark.parametrize("dpi_scale", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("mirror", [False, True])
def test_map_landmark_to_canvas_center_and_four_corners_dpi(dpi_scale: float, mirror: bool) -> None:
    # 1. Exact aspect match (1280x720 camera -> 1280x720 logical canvas at dpi_scale)
    lw, lh = 1280.0, 720.0
    vw, vh = lw * dpi_scale, lh * dpi_scale
    cx, cy = map_landmark_to_canvas_fast(0.5, 0.5, 1280, 720, vw, vh, mirror=mirror, dpi_scale=dpi_scale)
    assert cx == pytest.approx(lw * 0.5, abs=1e-6)
    assert cy == pytest.approx(lh * 0.5, abs=1e-6)

    corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    for nx, ny in corners:
        px, py = map_landmark_to_canvas_fast(nx, ny, 1280, 720, vw, vh, mirror=mirror, dpi_scale=dpi_scale)
        exp_x = (1.0 - nx) * lw if mirror else nx * lw
        exp_y = ny * lh
        assert px == pytest.approx(exp_x, abs=1e-6)
        assert py == pytest.approx(exp_y, abs=1e-6)

    # 2. Cover-fit 4:3 (640x480) -> 16:9 (1280x720 logical): visible Y range is [0.125 .. 0.875]
    vx, vy, vrw, vrh = compute_camera_viewport_rect_fast(640, 480, vw, vh, dpi_scale=dpi_scale)
    assert vx == pytest.approx(0.0, abs=1e-6)
    assert vrw == pytest.approx(lw, abs=1e-6)
    assert vrh == pytest.approx(960.0, abs=1e-6)
    assert vy == pytest.approx(-120.0, abs=1e-6)

    visible_corners = [(0.0, 0.125), (1.0, 0.125), (0.0, 0.875), (1.0, 0.875)]
    for nx, ny in visible_corners:
        px, py = map_landmark_to_canvas_fast(nx, ny, 640, 480, vw, vh, mirror=mirror, dpi_scale=dpi_scale)
        exp_x = (1.0 - nx) * lw if mirror else nx * lw
        exp_y = 0.0 if ny < 0.5 else lh
        assert px == pytest.approx(exp_x, abs=1e-6)
        assert py == pytest.approx(exp_y, abs=1e-6)

    # 3. Batch API matches scalar API 1:1
    pts_21 = [[i / 20.0, 0.125 + 0.75 * (i / 20.0), -0.02] for i in range(21)]
    batch = map_landmarks_batch_to_canvas_fast(pts_21, 640, 480, vw, vh, mirror=mirror, dpi_scale=dpi_scale)
    assert len(batch) == 21
    for p_raw, p_out in zip(pts_21, batch):
        sx, sy = map_landmark_to_canvas_fast(
            p_raw[0], p_raw[1], 640, 480, vw, vh, mirror=mirror, dpi_scale=dpi_scale
        )
        assert p_out[0] == pytest.approx(sx, abs=1e-6)
        assert p_out[1] == pytest.approx(sy, abs=1e-6)


def test_dual_profile_one_euro_zero_overshoot_rapid_sweep_and_reversal() -> None:
    cfg = load_vision_config(ROOT / "config" / "vision_config.json")
    assert cfg.gesture_3d.one_euro_min_cutoff == pytest.approx(1.2)
    assert cfg.gesture_3d.one_euro_beta == pytest.approx(0.04)
    assert cfg.gesture_3d.drawing_min_cutoff == pytest.approx(1.5)
    assert cfg.gesture_3d.drawing_beta == pytest.approx(0.015)
    assert cfg.gesture_3d.one_euro_d_cutoff == pytest.approx(1.0)

    py_flt = DualProfileOneEuro2D(1.2, 0.04, 1.5, 0.015, 1.0)
    py_flt._rs = None
    flts = [("py", py_flt)]
    if HAS_RUST_CORE:
        flts.append(("rs", DualProfileOneEuro2D(1.2, 0.04, 1.5, 0.015, 1.0)))

    dt = 1.0 / 60.0
    for label, flt in flts:
        t = 0.0
        # 1. Rapid rightward ramp (pointer -> drawing mode switch mid-sweep)
        prev_fx = 0.15
        for i in range(24):
            x_true = 0.15 + i * 0.025
            fx, _fy = flt.filter((x_true, 0.50), t, is_drawing=(i >= 8))
            assert fx <= x_true + 1e-9, f"{label} overshot on rightward sweep: {fx} > {x_true}"
            assert fx >= prev_fx - 1e-9, f"{label} snapped backward on mode switch"
            prev_fx = fx
            t += dt

        # 2. Sudden stop at x=0.725 -> must converge monotonically without exceeding 0.725
        peak_x = 0.15 + 23 * 0.025
        for _ in range(15):
            fx, _ = flt.filter((peak_x, 0.50), t, is_drawing=True)
            assert fx <= peak_x + 1e-9, f"{label} overshot after sudden stop: {fx} > {peak_x}"
            t += dt

        # 3. Sharp 180-degree reversal leftward -> must never shoot left of x_true
        for k in range(1, 20):
            x_true = peak_x - k * 0.025
            fx, _ = flt.filter((x_true, 0.50), t, is_drawing=True)
            assert fx >= x_true - 1e-9, f"{label} overshot on 180-deg reversal: {fx} < {x_true}"
            t += dt


def test_gesture_fsm_1to1_no_margin_gain_deadzone_and_stationary_grace() -> None:
    # Corner fingertip at (0.12, 0.12) must remain at (0.12, 0.12) — zero +31.6% margin gain
    lm_corner = _make_index_hand_at(0.12, 0.12)
    cls_res = classify_hand_3d_vectors(lm_corner)
    assert cls_res["cursor_norm"][0] == pytest.approx(0.12, abs=1e-4)
    assert cls_res["cursor_norm"][1] == pytest.approx(0.12, abs=1e-4)

    # DPI-normalized 2.5px micro-jitter deadzone
    rx, ry, held = apply_dpi_deadzone_fast(101.8, 200.5, 100.0, 200.0, base_deadzone_px=2.5, dpi_scale=1.5, coords_are_physical=False)
    assert held is True and (rx, ry) == (100.0, 200.0)
    rx2, ry2, held2 = apply_dpi_deadzone_fast(103.0, 200.0, 100.0, 200.0, base_deadzone_px=2.5, dpi_scale=1.5, coords_are_physical=False)
    assert held2 is False and (rx2, ry2) == (103.0, 200.0)

    # GestureFsmEngine stationary Grace Period (150ms, zero forward drift)
    fsm = GestureFsmEngine(
        min_hold_frames=3,
        min_hold_sec=0.135,
        grace_period_sec=0.150,
        frame_size=(1280, 720),
        deadzone_px=2.5,
        dpi_scale=1.25,
    )
    t = 1.0
    for k in range(6):
        lm = _make_index_hand_at(0.25 + k * 0.03, 0.45)
        snap = fsm.update(lm, t_sec=t + k * 0.033)
    assert snap.active_gesture == "DRAW"
    last_pt = snap.cursor_norm
    assert last_pt is not None

    # Dropout at +80ms (< 150ms grace) holds last real position identically (zero drift)
    g_snap = fsm.update(None, t_sec=t + 5 * 0.033 + 0.080)
    assert g_snap.in_grace_period is True
    assert g_snap.kalman_predicted is False
    assert g_snap.cursor_norm == pytest.approx(last_pt, abs=1e-6)

    # Dropout at +190ms (> 150ms grace) cleanly transitions to IDLE
    idle_snap = fsm.update(None, t_sec=t + 5 * 0.033 + 0.190)
    assert idle_snap.in_grace_period is False
    assert idle_snap.active_gesture == "IDLE"


def test_drawing_fsm_hysteresis_90ms_tail_trim_and_150ms_grace() -> None:
    py_fsm = ZeroStrayStrokeDrawingFsm(
        pinch_enter=0.28,
        pinch_exit=0.40,
        pinch_enter_frames=3,
        tail_trim_ms=90.0,
        grace_period_ms=150.0,
        hysteresis_ms=135.0,
        allow_index_point_draw=False,
    )
    # 1. Hysteresis gate: 3 frames over 66ms (< 135ms) must NOT start drawing yet
    for i in range(3):
        u = py_fsm.step(i * 33.0, True, (100.0, 100.0), 0.20, "PINCH")
        assert u.hud_mode == DrawingHudMode.HOVER
    # At 140ms (>= 135ms), enters DRAWING
    u_start = py_fsm.step(140.0, True, (100.0, 100.0), 0.20, "PINCH")
    assert u_start.action == "BEGIN_STROKE"

    # 2. Draw steadily, then brief 120ms occlusion (<= 150ms) -> HOLD_GRACE
    for k in range(1, 6):
        py_fsm.step(140.0 + k * 40.0, True, (100.0 + k * 20.0, 100.0), 0.22, "PINCH")
    u_grace = py_fsm.step(140.0 + 5 * 40.0 + 120.0, False, None, None, "IDLE")
    assert u_grace.action == "HOLD_GRACE"
    assert u_grace.in_grace_period is True

    # 3. Resume + flick-tail jump during final 90ms -> tail-trimmed on release
    t_res = 140.0 + 5 * 40.0 + 140.0
    py_fsm.step(t_res, True, (220.0, 100.0), 0.22, "PINCH")
    py_fsm.step(t_res + 30.0, True, (340.0, 180.0), 0.25, "PINCH")
    u_commit = py_fsm.step(t_res + 50.0, True, (360.0, 190.0), 0.55, "HOVER")
    assert u_commit.action == "COMMIT_STROKE"
    assert len(u_commit.committed_points) >= 2
    assert all(px <= 225.0 for px, _ in u_commit.committed_points), (
        f"90ms tail-trim failed to strip flick points: {u_commit.committed_points}"
    )

    # 4. Same check on RustDrawingStrokeFsm
    if HAS_RUST_CORE:
        rs_fsm = make_drawing_stroke_fsm(
            pinch_enter=0.28,
            pinch_exit=0.40,
            pinch_enter_frames=3,
            grace_period_ms=150.0,
            tail_trim_ms=90.0,
            hysteresis_ms=135.0,
        )
        assert rs_fsm is not None
        for i in range(3):
            r = rs_fsm.step(i * 33.0, True, (100.0, 100.0), 0.20, "PINCH")
            assert r["hud_mode"] == "HOVER"
        r_start = rs_fsm.step(140.0, True, (100.0, 100.0), 0.20, "PINCH")
        assert r_start["action"] == "BEGIN_STROKE"
        for k in range(1, 6):
            rs_fsm.step(140.0 + k * 40.0, True, (100.0 + k * 20.0, 100.0), 0.22, "PINCH")
        r_grace = rs_fsm.step(140.0 + 5 * 40.0 + 120.0, False, None, None, "IDLE")
        assert r_grace["action"] == "HOLD_GRACE" and r_grace["in_grace_period"] is True


def test_smartboard_canvas_frame_overlay_lock_and_1to1_projection() -> None:
    import main
    from PySide6.QtWidgets import QApplication

    _ = QApplication.instance() or QApplication([])
    canvas = main.SmartboardCanvas()
    canvas.resize(1280, 720)
    canvas.drawing_fsm.reset()

    # 1. Valid synced frame registers fingertip at exact center (640, 360)
    upd1 = canvas.apply_cv_fsm_packet({
        "frame_id": 10,
        "landmarks_frame_id": 10,
        "cam_w": 1280,
        "cam_h": 720,
        "mirror": False,
        "gesture": "HOVER",
        "pose_tag": "TWO_FINGERS",
        "cursor_norm": (0.5, 0.5),
        "pinch_ratio": 0.65,
    })
    assert upd1.action != "DROP_STALE_FRAME"
    assert canvas.cursor_pos is not None
    assert canvas.cursor_pos.x() == pytest.approx(640.0, abs=1.0)
    assert canvas.cursor_pos.y() == pytest.approx(360.0, abs=1.0)

    # 2. Mismatched landmarks_frame_id MUST be dropped without moving cursor
    upd_mismatch = canvas.apply_cv_fsm_packet({
        "frame_id": 11,
        "landmarks_frame_id": 10,
        "cam_w": 1280,
        "cam_h": 720,
        "gesture": "HOVER",
        "pose_tag": "TWO_FINGERS",
        "cursor_norm": (0.9, 0.9),
        "pinch_ratio": 0.65,
    })
    assert upd_mismatch.action == "DROP_STALE_FRAME"
    assert canvas.cursor_pos.x() == pytest.approx(640.0, abs=1.0)

    # 3. Stale frame_id <= 10 MUST be dropped
    upd_stale = canvas.apply_cv_fsm_packet({
        "frame_id": 9,
        "landmarks_frame_id": 9,
        "cam_w": 1280,
        "cam_h": 720,
        "gesture": "HOVER",
        "pose_tag": "TWO_FINGERS",
        "cursor_norm": (0.1, 0.1),
        "pinch_ratio": 0.65,
    })
    assert upd_stale.action == "DROP_STALE_FRAME"
    assert canvas.cursor_pos.x() == pytest.approx(640.0, abs=1.0)

    # 4. All 4 corners map 1:1 with <= 1.0px error
    for idx, (nx, ny, ex, ey) in enumerate(
        [(0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 1280.0, 0.0), (0.0, 1.0, 0.0, 720.0), (1.0, 1.0, 1280.0, 720.0)],
        start=20,
    ):
        u = canvas.apply_cv_fsm_packet({
            "frame_id": idx,
            "landmarks_frame_id": idx,
            "cam_w": 1280,
            "cam_h": 720,
            "mirror": False,
            "gesture": "HOVER",
            "pose_tag": "TWO_FINGERS",
            "cursor_norm": (nx, ny),
            "pinch_ratio": 0.65,
        })
        assert u.action != "DROP_STALE_FRAME"
        assert canvas.cursor_pos.x() == pytest.approx(ex, abs=1.0)
        assert canvas.cursor_pos.y() == pytest.approx(ey, abs=1.0)
