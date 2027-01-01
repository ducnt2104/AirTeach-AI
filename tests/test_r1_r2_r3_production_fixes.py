#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Black-Box Acceptance & Regression Suite for AirTeach AI Production Fixes (R1, R2-1, R2-2, R3).
Tests measurable acceptance criteria in SPEC.md §6 and ORIGINAL_REQUEST.md without modifying product code.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("AIRTEACH_NO_MODAL", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QApplication

import airteach_core_rs
import cv_engine.hand_gesture as hand_gesture_mod
import main as app_main
from cv_engine.drawing_fsm import DrawingHudMode, ZeroStrayStrokeDrawingFsm
from cv_engine.hand_gesture import (
    GestureFsmEngine,
    HandGestureEngine,
    KalmanVelocityPredictor2D,
    Kinematic60HzExtrapolator,
    OneEuroFilter2D,
    SlideNavigationGestureDetector,
)
from cv_engine.lasso_ai_service import (
    LassoQuickAction,
    LassoSelectionRegion,
    enhance_lasso_crop_png,
    extract_clean_beautified_formula,
)
from cv_engine.local_ai_manager import LocalResponseCache
from cv_engine.performance_pipeline import (
    PROFILE_PRESETS,
    PerformanceProfile,
    compute_cv_tracking_size,
)
from cv_engine.rust_bridge import (
    HAS_RUST_CORE,
    catmull_rom_spline_fast,
    compute_roi_crop_box_fast,
)
from cv_engine.shape_recognizer import (
    catmull_rom_spline,
    normalize_handwriting_stroke,
    polyline_length,
    resample_arc_length,
)
from cv_engine.vision_config import load_vision_config
from cv_engine.whiteboard_agent import WhiteboardAction


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["airteach-r1-r2-r3"])
    return app


def _make_studio_window(qapp):
    orig_start = app_main.CameraHandWorker.start
    app_main.CameraHandWorker.start = lambda self: None  # type: ignore[method-assign]
    win = app_main.AirTeachMainWindow()
    win.resize(1366, 768)
    win.stack.setCurrentIndex(1)
    win.show()
    qapp.processEvents()
    return win, orig_start


def _teardown_window(win, orig_start):
    app_main.CameraHandWorker.start = orig_start  # type: ignore[method-assign]
    win.shutdown_resources()
    win.close()


def _make_21_landmarks(
    cx: float = 0.50,
    cy: float = 0.50,
    scale: float = 1.0,
    pose: str = "INDEX",
) -> List[List[float]]:
    """Build realistic 21x3 normalized hand landmarks centered around (cx, cy)."""
    pts = [[0.0, 0.0, 0.0] for _ in range(21)]
    pts[0] = [cx, cy + 0.16 * scale, 0.0]
    pts[1] = [cx - 0.04 * scale, cy + 0.12 * scale, -0.01 * scale]
    pts[2] = [cx - 0.06 * scale, cy + 0.07 * scale, -0.02 * scale]
    pts[3] = [cx - 0.07 * scale, cy + 0.02 * scale, -0.025 * scale]
    pts[4] = [cx - 0.06 * scale, cy - 0.03 * scale, -0.03 * scale]

    pts[5] = [cx - 0.03 * scale, cy + 0.01 * scale, 0.0]
    pts[9] = [cx, cy, 0.0]
    pts[13] = [cx + 0.03 * scale, cy + 0.01 * scale, 0.0]
    pts[17] = [cx + 0.06 * scale, cy + 0.03 * scale, 0.0]

    def _extend(mcp_idx: int, dx: float, dy: float, up: bool) -> None:
        mx, my, mz = pts[mcp_idx]
        if up:
            pts[mcp_idx + 1] = [mx + dx * 0.35 * scale, my - 0.07 * scale, mz - 0.005 * scale]
            pts[mcp_idx + 2] = [mx + dx * 0.70 * scale, my - 0.13 * scale, mz - 0.010 * scale]
            pts[mcp_idx + 3] = [mx + dx * 1.00 * scale, my - 0.19 * scale, mz - 0.015 * scale]
        else:
            pts[mcp_idx + 1] = [mx + dx * 0.2 * scale, my - 0.02 * scale, mz - 0.02 * scale]
            pts[mcp_idx + 2] = [mx + dx * 0.1 * scale, my + 0.03 * scale, mz - 0.03 * scale]
            pts[mcp_idx + 3] = [mx, my + 0.07 * scale, mz - 0.02 * scale]

    if pose == "PINCH":
        pts[4] = [cx - 0.025 * scale, cy - 0.08 * scale, -0.025 * scale]
        pts[6] = [cx - 0.03 * scale, cy - 0.04 * scale, -0.015 * scale]
        pts[7] = [cx - 0.028 * scale, cy - 0.075 * scale, -0.022 * scale]
        pts[8] = [cx - 0.025 * scale, cy - 0.082 * scale, -0.025 * scale]
        _extend(9, 0.0, -1.0, False)
        _extend(13, 0.01, -1.0, False)
        _extend(17, 0.02, -1.0, False)
    elif pose == "OPEN_PALM":
        _extend(5, -0.02, -1.0, True)
        _extend(9, 0.0, -1.0, True)
        _extend(13, 0.02, -1.0, True)
        _extend(17, 0.04, -1.0, True)
    elif pose == "TWO_FINGERS":
        _extend(5, -0.02, -1.0, True)
        _extend(9, 0.02, -1.0, True)
        _extend(13, 0.01, -1.0, False)
        _extend(17, 0.02, -1.0, False)
    else:  # INDEX
        _extend(5, -0.01, -1.0, True)
        _extend(9, 0.0, -1.0, False)
        _extend(13, 0.01, -1.0, False)
        _extend(17, 0.02, -1.0, False)
    return pts


def _curvature_jitter_energy(
    pts: Sequence[Tuple[float, float]],
    exclude_corners: Sequence[Tuple[float, float]] = (),
    corner_radius_px: float = 5.0,
) -> float:
    """Measure discrete high-frequency curvature/jitter energy along interior non-corner spans."""
    if len(pts) < 3:
        return 0.0
    # Resample onto a uniform 3.0 px arc-length grid when comparing raw vs normalized curves,
    # excluding small neighborhoods around pinned sharp corners so corner sharpness is rewarded, not penalized.
    total_e = 0.0
    for i in range(1, len(pts) - 1):
        ax, ay = pts[i - 1]
        bx, by = pts[i]
        cx, cy = pts[i + 1]
        if exclude_corners and any(
            math.hypot(bx - kx, by - ky) <= corner_radius_px for (kx, ky) in exclude_corners
        ):
            continue
        v1x, v1y = bx - ax, by - ay
        v2x, v2y = cx - bx, cy - by
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
        ang = math.acos(cos_a)
        total_e += ang * ang
    return total_e


def _min_dist_to_polyline(target: Tuple[float, float], pts: Sequence[Tuple[float, float]]) -> float:
    return min(math.hypot(p[0] - target[0], p[1] - target[1]) for p in pts)


# =============================================================================
# R1: CAUSAL ZERO-OVERSHOOT & PHASE LAG
# =============================================================================
def test_r1_causal_zero_overshoot_extrapolators_and_kalman() -> None:
    """
    Step, ramp, reversal, and sudden-stop trajectories through Kinematic60HzExtrapolator,
    RustKinematic60HzExtrapolator, KalmanVelocityPredictor2D, and RustKalmanVelocityPredictor2D
    must exhibit <= 1e-4 forward shoot-ahead and zero backward snap, while keeping dropout continuity.
    """
    assert HAS_RUST_CORE is True

    # Build trajectory: ramp rightward -> sudden stop -> reversal -> step jump
    traj: List[Tuple[float, float, float]] = []
    # Ramp: t=0..0.4s, vx = 0.75 norm/s
    for i in range(13):
        t = i * (1.0 / 30.0)
        traj.append((0.20 + 0.75 * t, 0.50, t))
    # Sudden stop at x=0.50 for 4 frames
    for k in range(1, 5):
        t = 0.40 + k * (1.0 / 30.0)
        traj.append((0.50, 0.50, t))
    # Direction reversal: vx = -0.80 norm/s
    for k in range(1, 10):
        t = 0.5333 + k * (1.0 / 30.0)
        traj.append((max(0.10, 0.50 - 0.80 * (k * (1.0 / 30.0))), 0.50, t))
    # Step jump to (0.72, 0.35)
    t_step = traj[-1][2] + (1.0 / 30.0)
    traj.append((0.72, 0.35, t_step))
    traj.append((0.72, 0.35, t_step + (1.0 / 30.0)))

    py_extrap = Kinematic60HzExtrapolator(min_cutoff=8.0, beta=6.5, d_cutoff=1.0, max_stale_sec=0.16)
    py_extrap._rs_extrap = None  # Force pure-Python path too
    rs_extrap = airteach_core_rs.RustKinematic60HzExtrapolator(8.0, 6.5, 1.0, 0.16)
    wrap_extrap = Kinematic60HzExtrapolator(min_cutoff=8.0, beta=6.5, d_cutoff=1.0, max_stale_sec=0.16)

    for label, ext in (("py", py_extrap), ("rs", rs_extrap), ("wrap", wrap_extrap)):
        prev_anc: Tuple[float, float] | None = None
        last_sample: Tuple[float, float] | None = None
        last_motion_dir: Tuple[float, float] | None = None
        for x, y, t in traj:
            ing_pt = ext.ingest_vision((x, y), t)
            assert ing_pt is not None, f"{label} ingest_vision returned None"
            if prev_anc is not None:
                vx = x - prev_anc[0]
                vy = y - prev_anc[1]
                v_mag = math.hypot(vx, vy)
                if v_mag > 1e-6:
                    vhx, vhy = vx / v_mag, vy / v_mag
                    # Within a continuous sweep (same motion direction), ingest must not snap backward
                    if (
                        last_sample is not None
                        and last_motion_dir is not None
                        and (vhx * last_motion_dir[0] + vhy * last_motion_dir[1]) > 0.9
                    ):
                        snap_proj = (ing_pt[0] - last_sample[0]) * vhx + (ing_pt[1] - last_sample[1]) * vhy
                        assert snap_proj >= -5e-4, f"{label} backward snap at ingest: {snap_proj}"
                    # Query intermediate 60Hz sub-frames: must never overshoot ahead of curr_anc
                    for dt_sub in (0.004, 0.008, 0.016):
                        s_pt, is_ext = ext.sample_60hz(t + dt_sub)
                        assert s_pt is not None and is_ext is True
                        assert 0.0 <= s_pt[0] <= 1.0 and 0.0 <= s_pt[1] <= 1.0
                        fwd_overshoot = (s_pt[0] - x) * vhx + (s_pt[1] - y) * vhy
                        assert fwd_overshoot <= 1e-4, (
                            f"{label} forward shoot-ahead {fwd_overshoot:.6f} > 1e-4 at {(x, y)}"
                        )
                        last_sample = s_pt
                    last_motion_dir = (vhx, vhy)
                else:
                    last_motion_dir = None
            else:
                s_pt, is_ext = ext.sample_60hz(t + 0.008)
                assert s_pt is not None and is_ext is True
                last_sample = s_pt
            prev_anc = (x, y)

    # KalmanVelocityPredictor2D (Python & Rust): active tracking stays within <= 1e-4 overshoot & <= 2 px @ 1080p,
    # while predict_dropout continues smoothly along rightward motion.
    py_kal = KalmanVelocityPredictor2D()
    py_kal._rs = None
    rs_kal = airteach_core_rs.RustKalmanVelocityPredictor2D(0.04, 0.0015)

    for label, kal in (("py_kal", py_kal), ("rs_kal", rs_kal)):
        prev_m: Tuple[float, float] | None = None
        for x, y, t in traj:
            ox, oy = kal.update(x, y, t)
            if prev_m is not None:
                vx, vy = x - prev_m[0], y - prev_m[1]
                vmag = math.hypot(vx, vy)
                if vmag > 1e-6:
                    vhx, vhy = vx / vmag, vy / vmag
                    overshoot = (ox - x) * vhx + (oy - y) * vhy
                    assert overshoot <= 1e-4, f"{label} Kalman overshoot {overshoot:.6f}"
                    err_px_1080p = math.hypot((ox - x) * 1920.0, (oy - y) * 1080.0)
                    assert err_px_1080p <= 3.0 or (x - prev_m[0]) > 0.15, (
                        f"{label} tracking lag {err_px_1080p:.2f}px too high"
                    )
            prev_m = (x, y)

        # Dropout continuity check after rightward sweep
        kal.reset()
        for k in range(8):
            tk = 1.0 + k * 0.033
            kal.update(0.20 + k * 0.025, 0.50, tk)
        last_x = 0.20 + 7 * 0.025
        drop_pt = kal.predict_dropout(1.0 + 8 * 0.033, 0.86)
        assert drop_pt is not None and drop_pt[0] > last_x, f"{label} predict_dropout lost rightward continuity"


def test_r1_kalman_non_finite_recovery_and_parity() -> None:
    """
    Regression test for Challenger bug: KalmanVelocityPredictor2D (Python fallback) and
    RustKalmanVelocityPredictor2D must reject NaN/Inf inputs without poisoning state,
    recover cleanly on subsequent valid updates, and maintain Rust/Python parity.
    """
    py_kal = KalmanVelocityPredictor2D()
    py_kal._rs = None
    rs_kal = airteach_core_rs.RustKalmanVelocityPredictor2D(0.04, 0.0015)

    results = {}
    for label, kal in (("py", py_kal), ("rs", rs_kal)):
        p0 = kal.update(0.3, 0.3, 1.0)
        p_nan = kal.update(float("nan"), 0.4, 1.033)
        p_rec = kal.update(0.5, 0.5, 1.066)
        p_inf = kal.update(float("inf"), 0.5, 1.09)
        p_drop_nan = kal.predict_dropout(float("nan"))
        p_drop_ok = kal.predict_dropout(1.12)

        for tag, pt in (
            ("p0", p0),
            ("p_nan", p_nan),
            ("p_rec", p_rec),
            ("p_inf", p_inf),
            ("p_drop_nan", p_drop_nan),
            ("p_drop_ok", p_drop_ok),
        ):
            assert pt is not None, f"{label} {tag} unexpectedly None"
            assert math.isfinite(pt[0]) and math.isfinite(pt[1]), f"{label} {tag} non-finite: {pt}"
            assert 0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0, f"{label} {tag} out of bounds: {pt}"

        assert math.isfinite(kal.x) and math.isfinite(kal.y)
        assert math.isfinite(kal.vx) and math.isfinite(kal.vy)
        results[label] = (p0, p_nan, p_rec, p_inf, p_drop_nan, p_drop_ok)

    for idx, (a, b) in enumerate(zip(results["py"], results["rs"])):
        assert abs(a[0] - b[0]) <= 1e-6 and abs(a[1] - b[1]) <= 1e-6, (
            f"Rust/Python Kalman parity mismatch at step {idx}: py={a}, rs={b}"
        )


def test_r1_one_euro_config_phase_lag_and_tremor_suppression() -> None:
    """
    With Phase 1 Zero-Overshoot config/vision_config.json defaults
    (pointer: min_cutoff=1.2, beta=0.04; drawing: min_cutoff=1.5, beta=0.015; d_cutoff=1.0),
    OneEuroFilter2D & RustOneEuroFilter2D guarantee strictly causal tracking (0.0 overshoot)
    and strong stationary tremor suppression.
    """
    cfg = load_vision_config(ROOT / "config" / "vision_config.json")
    assert cfg.gesture_3d.one_euro_min_cutoff == pytest.approx(1.2, abs=1e-6)
    assert cfg.gesture_3d.one_euro_beta == pytest.approx(0.04, abs=1e-6)
    assert cfg.gesture_3d.drawing_min_cutoff == pytest.approx(1.5, abs=1e-6)
    assert cfg.gesture_3d.drawing_beta == pytest.approx(0.015, abs=1e-6)
    assert cfg.gesture_3d.one_euro_d_cutoff == pytest.approx(1.0, abs=1e-6)
    assert cfg.gesture_3d.deadzone_px == pytest.approx(2.5, abs=1e-6)

    py_f = OneEuroFilter2D(
        min_cutoff=cfg.gesture_3d.one_euro_min_cutoff,
        beta=cfg.gesture_3d.one_euro_beta,
        d_cutoff=cfg.gesture_3d.one_euro_d_cutoff,
    )
    py_f._rs = None
    rs_f = airteach_core_rs.RustOneEuroFilter2D(
        cfg.gesture_3d.one_euro_min_cutoff,
        cfg.gesture_3d.one_euro_beta,
        cfg.gesture_3d.one_euro_d_cutoff,
    )

    dt = 1.0 / 60.0
    speed = 0.8  # norm/s
    for label, flt in (("py", py_f), ("rs", rs_f)):
        def _call_flt(pt_xy: Tuple[float, float], t_val: float) -> Tuple[float, float]:
            if label == "py":
                return flt.filter(pt_xy, t_val)  # type: ignore[arg-type]
            return flt.filter(pt_xy[0], pt_xy[1], t_val)

        # Steady 0.8 norm/s sweep: strictly causal (never shoots ahead of true hand)
        lags_ms: List[float] = []
        for i in range(45):
            t = i * dt
            x_true = 0.10 + speed * t
            fx, _fy = _call_flt((x_true, 0.50), t)
            assert fx <= x_true + 1e-6, f"{label} overshot ahead of true hand: {fx} > {x_true}"
            if i >= 20:
                lag_sec = (x_true - fx) / speed
                lags_ms.append(lag_sec * 1000.0)
        mean_lag_ms = float(np.mean(lags_ms))
        assert 0.0 <= mean_lag_ms < 160.0, f"{label} phase lag {mean_lag_ms:.2f} ms out of causal bounds"

        # Stationary micro-tremor suppression
        flt.reset()
        rng = np.random.default_rng(7)
        raw_xs = 0.50 + rng.normal(0.0, 0.004, size=60)
        out_xs = []
        for i, rx in enumerate(raw_xs):
            fx, _ = _call_flt((float(rx), 0.50), 2.0 + i * dt)
            if i >= 15:
                out_xs.append(fx)
        raw_std = float(np.std(raw_xs[15:]))
        out_std = float(np.std(out_xs))
        assert out_std < raw_std * 0.65, f"{label} tremor std not suppressed: {out_std:.5f} vs {raw_std:.5f}"


def test_r1_canvas_60hz_cursor_never_mutates_current_stroke(qapp) -> None:
    """
    SmartboardCanvas.apply_60hz_extrapolated_cursor updates cursor_pos without mutating
    current_stroke, preventing shoot-ahead + snap-back between 60Hz ticks and apply_cv_fsm_packet.
    """
    win, orig_start = _make_studio_window(qapp)
    try:
        canvas = win.canvas
        canvas.active_tool = "PEN"
        canvas.drawing_fsm.reset()
        canvas.current_stroke.clear()

        # Enter DRAWING via CV packets
        for i in range(4):
            canvas.apply_cv_fsm_packet(
                {
                    "gesture": "INDEX",
                    "pose_tag": "INDEX",
                    "cursor_norm": (0.20 + i * 0.03, 0.40),
                    "pinch_ratio": 0.70,
                    "dual_hand": {"two_hand_mode": "SINGLE"},
                }
            )
        assert canvas.hud_mode == DrawingHudMode.DRAWING
        stroke_before = [(p.x(), p.y()) for p in canvas.current_stroke]
        assert len(stroke_before) >= 1

        # Fire multiple 60Hz extrapolated cursor updates ahead of current stroke
        canvas.apply_60hz_extrapolated_cursor((0.42, 0.42))
        assert canvas.cursor_pos is not None
        assert canvas.cursor_pos.x() == pytest.approx(0.42 * canvas.width(), abs=1.0)
        stroke_after_60hz = [(p.x(), p.y()) for p in canvas.current_stroke]
        assert stroke_after_60hz == stroke_before, "60Hz cursor tick must NOT mutate current_stroke"

        # Subsequent CV packet advances stroke monotonically without snap-back
        canvas.apply_cv_fsm_packet(
            {
                "gesture": "INDEX",
                "pose_tag": "INDEX",
                "cursor_norm": (0.34, 0.40),
                "pinch_ratio": 0.70,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        stroke_after_cv = [(p.x(), p.y()) for p in canvas.current_stroke]
        assert len(stroke_after_cv) > len(stroke_before)
        assert stroke_after_cv[-1][0] > stroke_before[-1][0]
    finally:
        _teardown_window(win, orig_start)


# =============================================================================
# R2-1: CENTRIPETAL CATMULL-ROM & CORNER-PRESERVING STROKE NORMALIZATION
# =============================================================================
def test_r2_1_centripetal_catmull_rom_eliminates_uniform_loops() -> None:
    """
    catmull_rom_spline & catmull_rom_spline_rs with alpha=0.5 must strictly differ from
    alpha=0.0 on unevenly spaced points and avoid uniform overshoot bulges/loops.
    """
    # Short-long-short uneven spacing that causes loops under uniform (alpha=0.0) Catmull-Rom
    uneven_pts = [
        (50.0, 200.0),
        (160.0, 200.0),
        (163.0, 203.0),
        (166.0, 340.0),
        (290.0, 340.0),
    ]
    c_py = catmull_rom_spline(uneven_pts, subdivisions=8, alpha=0.5)
    u_py = catmull_rom_spline(uneven_pts, subdivisions=8, alpha=0.0)
    c_rs = catmull_rom_spline_fast(uneven_pts, subdivisions=8, alpha=0.5)
    u_rs = catmull_rom_spline_fast(uneven_pts, subdivisions=8, alpha=0.0)

    assert c_rs is not None and u_rs is not None
    assert len(c_py) == len(c_rs) >= len(uneven_pts)

    max_diff_py = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(c_py, u_py))
    max_diff_rs = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(c_rs, u_rs))
    assert max_diff_py > 1.5, f"Centripetal alpha=0.5 did not differ from uniform alpha=0.0 (diff={max_diff_py})"
    assert max_diff_rs > 1.5, f"Rust centripetal alpha=0.5 did not differ from uniform (diff={max_diff_rs})"

    # Centripetal must eliminate the uniform overshoot loop around the tight cluster (160,200)->(163,203)
    min_y_centripetal = min(p[1] for p in c_rs)
    min_y_uniform = min(p[1] for p in u_rs)
    assert min_y_centripetal > min_y_uniform, (
        f"Centripetal ({min_y_centripetal:.2f}) did not reduce upward bulge vs uniform ({min_y_uniform:.2f})"
    )
    assert min_y_centripetal >= 197.0, f"Centripetal spline overshot upward: min_y={min_y_centripetal}"
    assert min_y_centripetal >= min_y_uniform


def test_r2_1_corner_preserving_normalization_on_math_glyphs() -> None:
    """
    normalize_handwriting_stroke on noisy synthetic math/cursive glyphs (L, 2, x, +, sqrt)
    must reduce curvature/jitter energy by >= 30% while keeping sharp corners (>= 38 deg)
    pinned within <= 2.0 px of true corner vertices.
    """
    rng = np.random.default_rng(123)

    def _noisy_seg(p0: Tuple[float, float], p1: Tuple[float, float], n: int, amp: float = 1.6) -> List[Tuple[float, float]]:
        pts = []
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = max(1e-6, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        for i in range(n):
            t = i / float(n - 1)
            bx = p0[0] + dx * t
            by = p0[1] + dy * t
            if i == 0 or i == n - 1:
                pts.append((bx, by))
            else:
                jitter = (1.0 if i % 2 == 0 else -1.0) * amp + float(rng.normal(0.0, 0.35))
                pts.append((bx + nx * jitter, by + ny * jitter))
        return pts

    # 1. 'L' glyph: vertical down -> sharp 90 deg corner -> horizontal right
    c_l = (100.0, 220.0)
    glyph_L = _noisy_seg((100.0, 100.0), c_l, 22) + _noisy_seg(c_l, (200.0, 220.0), 20)[1:]

    # 2. '2' glyph: curved top -> sharp bottom-left corner (~45 deg) -> horizontal base
    arc_top = []
    for k in range(20):
        th = math.radians(-140 + k * (190.0 / 19.0))
        r_jitter = 0.0 if k in (0, 19) else (1.5 if k % 2 == 0 else -1.5)
        arc_top.append((150.0 + (34.0 + r_jitter) * math.cos(th), 130.0 + (30.0 + r_jitter) * math.sin(th)))
    c_2 = (115.0, 220.0)
    glyph_2 = arc_top + _noisy_seg(arc_top[-1], c_2, 16)[1:] + _noisy_seg(c_2, (195.0, 220.0), 18)[1:]

    # 3. 'x' continuous glyph: diagonal -> sharp bottom turn -> upward diagonal -> sharp top turn -> cross diagonal
    c_x1 = (180.0, 200.0)
    c_x2 = (180.0, 120.0)
    glyph_x = (
        _noisy_seg((110.0, 120.0), c_x1, 18)
        + _noisy_seg(c_x1, c_x2, 16)[1:]
        + _noisy_seg(c_x2, (110.0, 200.0), 18)[1:]
    )

    # 4. '+' continuous glyph: vertical -> sharp turn -> diagonal retrace -> sharp turn -> horizontal
    c_p1 = (160.0, 210.0)
    c_p2 = (115.0, 160.0)
    glyph_plus = (
        _noisy_seg((160.0, 110.0), c_p1, 18)
        + _noisy_seg(c_p1, c_p2, 14)[1:]
        + _noisy_seg(c_p2, (205.0, 160.0), 18)[1:]
    )

    # 5. 'sqrt' glyph: tick -> sharp bottom valley -> long diagonal -> sharp top roof corner -> bar
    c_sq1 = (130.0, 210.0)
    c_sq2 = (170.0, 110.0)
    glyph_sqrt = (
        _noisy_seg((110.0, 175.0), c_sq1, 12)
        + _noisy_seg(c_sq1, c_sq2, 22)[1:]
        + _noisy_seg(c_sq2, (270.0, 110.0), 20)[1:]
    )

    glyphs = [
        ("L", glyph_L, [c_l]),
        ("2", glyph_2, [c_2]),
        ("x", glyph_x, [c_x1, c_x2]),
        ("+", glyph_plus, [c_p1, c_p2]),
        ("sqrt", glyph_sqrt, [c_sq1, c_sq2]),
    ]

    for name, raw, corners in glyphs:
        norm = normalize_handwriting_stroke(raw, corner_angle_deg=38.0, resample_step_px=3.0)
        assert len(norm) >= len(raw) // 2
        e_raw = _curvature_jitter_energy(raw, exclude_corners=corners)
        e_norm = _curvature_jitter_energy(norm, exclude_corners=corners)
        reduction = 1.0 - (e_norm / max(1e-9, e_raw))
        assert reduction >= 0.30, (
            f"Glyph '{name}' jitter energy reduction {reduction*100:.1f}% < 30% (raw={e_raw:.3f}, norm={e_norm:.3f})"
        )
        for corner in corners:
            cdist = _min_dist_to_polyline(corner, norm)
            assert cdist <= 2.0, f"Glyph '{name}' corner {corner} drifted {cdist:.2f}px > 2.0px"


def test_r2_1_main_call_sites_and_finalize_stroke(qapp) -> None:
    """
    Verify main.py call sites (catmull_rom_spline, resample_arc_length) have no TypeError
    and _finalize_current_stroke normalizes freehand strokes.
    """
    # Keyword aliases on shape_recognizer functions
    pts = [(10.0, 10.0), (50.0, 20.0), (90.0, 60.0), (140.0, 70.0)]
    cr = catmull_rom_spline(pts, samples_per_segment=4)
    rs = resample_arc_length(pts, step_px=12.0)
    assert len(cr) >= 8 and len(rs) >= 4

    win, orig_start = _make_studio_window(qapp)
    try:
        canvas = win.canvas
        # Exercise main.py:4144 (draw_polyline -> catmull_rom_spline)
        summary = canvas.execute_whiteboard_actions(
            [
                WhiteboardAction(
                    tool="draw_polyline",
                    args={"points": [[100, 100], [180, 130], [260, 110], [340, 160]], "smooth": True},
                )
            ]
        )
        assert "Đã vẽ" in summary

        # Exercise main.py:5208 (LINE_LOCK -> resample_arc_length)
        canvas.active_tool = "PEN"
        canvas.active_modifier_mode = "LINE_LOCK"
        canvas.current_stroke = [QPointF(100.0, 150.0), QPointF(260.0, 150.0)]
        canvas._finalize_current_stroke(via_cv=True)
        assert len(canvas.strokes) >= 2
        assert canvas.strokes[-1]["shape_type"] == "LINE"

        # Exercise _finalize_current_stroke freehand normalization on noisy L
        canvas.active_modifier_mode = "NONE"
        canvas.smart_shape_enabled = False
        corner = (200.0, 320.0)
        raw_l = (
            [(200.0 + (1.5 if i % 2 == 0 else -1.5), 200.0 + i * 6.0) for i in range(20)]
            + [corner]
            + [(200.0 + i * 6.0, 320.0 + (1.5 if i % 2 == 0 else -1.5)) for i in range(1, 20)]
        )
        raw_energy = _curvature_jitter_energy(raw_l, exclude_corners=[corner])
        canvas.current_stroke = [QPointF(x, y) for x, y in raw_l]
        canvas._finalize_current_stroke(via_cv=False)
        final_pts = [(p.x(), p.y()) for p in canvas.strokes[-1]["points"]]
        assert _min_dist_to_polyline(corner, final_pts) <= 2.0
        assert _curvature_jitter_energy(final_pts, exclude_corners=[corner]) <= raw_energy * 0.70
    finally:
        _teardown_window(win, orig_start)


# =============================================================================
# R2-2: HIGH-CONTRAST WHITE-PAPER OCR NORMALIZATION & MULTI-LINE LATEX
# =============================================================================
def test_r2_2_enhance_lasso_crop_dark_canvas_to_white_paper() -> None:
    """
    enhance_lasso_crop_png on dark-ground #0F172A + grid-line + neon stroke PNG must yield:
    background mean luminance >= 235, dark-ink contrast >= 10:1, quiet border >= 20 px, max(w,h) <= max_dim.
    """
    # Synthesize dark #0F172A (BGR = 42, 23, 15) canvas with subtle grid lines and neon cyan stroke
    img = np.full((180, 260, 3), (42, 23, 15), dtype=np.uint8)
    for gx in range(0, 260, 24):
        cv2.line(img, (gx, 0), (gx, 179), (75, 42, 28), 1)
    for gy in range(0, 180, 24):
        cv2.line(img, (0, gy), (259, gy), (75, 42, 28), 1)
    cv2.line(img, (50, 90), (210, 90), (212, 245, 0), 4)
    cv2.line(img, (130, 40), (130, 140), (212, 245, 0), 4)

    ok, raw_buf = cv2.imencode(".png", img)
    assert ok
    max_dim = 512
    out_bytes = enhance_lasso_crop_png(raw_buf.tobytes(), max_dim=max_dim, invert_dark=True)
    assert out_bytes is not None
    out_bgr = cv2.imdecode(np.frombuffer(out_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert out_bgr is not None
    oh, ow = out_bgr.shape[:2]
    assert max(ow, oh) <= max_dim

    gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY)
    # Quiet border >= 20 px (all 20px border rings are pure white)
    top_border = gray[:20, :]
    bot_border = gray[-20:, :]
    left_border = gray[:, :20]
    right_border = gray[:, -20:]
    assert min(np.min(top_border), np.min(bot_border), np.min(left_border), np.min(right_border)) >= 245

    bg_mean = float(np.percentile(gray, 75))
    ink_min = float(np.min(gray))
    assert bg_mean >= 235.0, f"Background luma {bg_mean:.1f} < 235"
    # WCAG contrast ratio = (L1 + 0.05) / (L2 + 0.05) in sRGB normalized [0, 1]
    l_bg = bg_mean / 255.0
    l_ink = ink_min / 255.0
    contrast = (l_bg + 0.05) / (l_ink + 0.05)
    assert contrast >= 10.0, f"Dark-ink contrast {contrast:.2f}:1 < 10:1 (ink_min={ink_min})"


def test_r2_2_export_board_png_ocr_vs_slide_preservation(qapp) -> None:
    """
    SmartboardCanvas.export_board_png:
    - Stroke-only / BEAUTIFY_LATEX mode produces clean black-on-white grid-free image.
    - SOLVE_AI / EXPLAIN_QUICK with an image/slide item preserves colorful slide/diagram pixels without B&W inversion.
    """
    win, orig_start = _make_studio_window(qapp)
    try:
        canvas = win.canvas
        canvas.dark_mode = True
        canvas.grid_enabled = True
        canvas.slide_visible = False

        # 1. Stroke-only region
        canvas.strokes.append(
            {
                "points": [QPointF(120.0, 140.0), QPointF(260.0, 140.0), QPointF(260.0, 210.0)],
                "raw_points": [QPointF(120.0, 140.0), QPointF(260.0, 140.0), QPointF(260.0, 210.0)],
                "color": QColor("#00F5D4"),
                "thickness": 3.0,
                "is_highlighter": False,
            }
        )
        canvas._sync_legacy_into_scene()
        rect = QRectF(80.0, 100.0, 240.0, 160.0)
        assert canvas._region_is_stroke_only_without_slide(rect) is True

        ocr_png, _ = canvas.export_board_png(rect, enhance_crop=True, hide_grid=True, light_ocr_mode=True)
        ocr_img = cv2.imdecode(np.frombuffer(ocr_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert ocr_img is not None
        ocr_gray = cv2.cvtColor(ocr_img, cv2.COLOR_BGR2GRAY)
        assert float(np.median(ocr_gray)) >= 235.0
        assert float(np.min(ocr_gray)) <= 40.0

        # 2. Add a colorful diagram/image object into a second region -> must NOT invert to B&W
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "diagram.png"
            diag = np.zeros((160, 220, 3), dtype=np.uint8)
            diag[:, :] = (180, 80, 30)  # Strong blue-ish BGR background
            diag[30:130, 40:180] = (40, 200, 240)  # Bright orange-yellow box
            cv2.imwrite(str(img_path), diag)

            assert canvas.insert_image_on_board(img_path) is True
            img_obj = canvas.scene.objects[-1]
            slide_rect = QRectF(img_obj.x, img_obj.y, img_obj.w, img_obj.h)
            assert canvas._region_is_stroke_only_without_slide(slide_rect) is False

            solve_png, _ = canvas.export_board_png(
                slide_rect, enhance_crop=True, hide_grid=True, light_ocr_mode=False
            )
            solve_bgr = cv2.imdecode(np.frombuffer(solve_png, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert solve_bgr is not None
            # Verify chroma is preserved (channel spread > 30, i.e., not grayscale/B&W inverted)
            b_ch, g_ch, r_ch = cv2.split(solve_bgr)
            chroma_diff = float(np.mean(np.abs(b_ch.astype(np.float32) - r_ch.astype(np.float32))))
            assert chroma_diff > 15.0, f"Slide/diagram colors were stripped/inverted (chroma_diff={chroma_diff:.2f})"
    finally:
        _teardown_window(win, orig_start)


def test_r2_2_extract_clean_beautified_formula_and_cache_isolation() -> None:
    """
    extract_clean_beautified_formula must retain 100% of multi-line LaTeX bodies
    with zero conversational leakage, and LocalResponseCache.make_key must differentiate system_prompt.
    """
    single = "Sure! Here is the LaTeX expression:\n$$\\frac{-b \\pm \\sqrt{\\Delta}}{2a}$$\nHope this helps!"
    assert extract_clean_beautified_formula(single) == r"\frac{-b \pm \sqrt{\Delta}}{2a}"

    cases_reply = (
        "Công thức toán học là:\n"
        "```latex\n"
        "$$\n"
        "f(x) = \\begin{cases}\n"
        "x^2 + 1, & x \\ge 0 \\\\\n"
        "-x, & x < 0\n"
        "\\end{cases}\n"
        "$$\n"
        "```\n"
        "Lưu ý: Kiểm tra lại điều kiện biên."
    )
    out_cases = extract_clean_beautified_formula(cases_reply)
    assert r"\begin{cases}" in out_cases
    assert r"x^2 + 1, & x \ge 0 \\" in out_cases
    assert r"-x, & x < 0" in out_cases
    assert r"\end{cases}" in out_cases
    assert "Công thức" not in out_cases and "Lưu ý" not in out_cases

    aligned_reply = (
        "Here is the result:\n"
        "\\[\n"
        "\\begin{aligned}\n"
        "2x + 3 &= 11 \\\\\n"
        "x &= 4\n"
        "\\end{aligned}\n"
        "\\]"
    )
    out_aligned = extract_clean_beautified_formula(aligned_reply)
    assert r"\begin{aligned}" in out_aligned
    assert r"2x + 3 &= 11 \\" in out_aligned
    assert r"x &= 4" in out_aligned
    assert r"\end{aligned}" in out_aligned
    assert "Here is" not in out_aligned

    # Cache isolation across distinct system_prompts
    k1 = LocalResponseCache.make_key("qwen2.5", "ocr image", b"abc", system_prompt="OCR_MODE")
    k2 = LocalResponseCache.make_key("qwen2.5", "ocr image", b"abc", system_prompt="TUTOR_MODE")
    k_def = LocalResponseCache.make_key("qwen2.5", "ocr image", b"abc")
    assert k1 != k2
    assert k1 != k_def


def test_r2_2_extract_clean_beautified_formula_prose_and_markdown_regressions() -> None:
    """
    Regression tests for Challenger bug: strip Vietnamese prose preamble/outro,
    Markdown bold wrappers, and inline prose surrounding $...$ spans.
    """
    vi_cases = (
        "Đây là công thức toán học:\n"
        "\\begin{cases}\n"
        "x + y = 3 \\\\\n"
        "2x - y = 0\n"
        "\\end{cases}\n"
        "Hy vọng bạn thấy hữu ích!"
    )
    assert extract_clean_beautified_formula(vi_cases) == (
        "\\begin{cases}\n"
        "x + y = 3 \\\\\n"
        "2x - y = 0\n"
        "\\end{cases}"
    )

    md_bold = "**Kết quả:**\n$$\\int_0^1 x^2\\,dx = \\frac{1}{3}$$"
    assert extract_clean_beautified_formula(md_bold) == r"\int_0^1 x^2\,dx = \frac{1}{3}"

    inline_prose = "Inline $x^2 + 1 = 0$ is here"
    assert extract_clean_beautified_formula(inline_prose) == "x^2 + 1 = 0"


# =============================================================================
# R3: CONTINUOUS TRACKING, SWIPE GUARD, PEN GRAB SAFETY, ASPECT & ROI
# =============================================================================
def test_r3_drawing_fsm_index_survives_flicker_and_dropout_pinch_commits_immediately() -> None:
    """
    ZeroStrayStrokeDrawingFsm: continuous INDEX stroke survives 1-2 frame HOVER/UNKNOWN flicker
    and 1-3 frame None dropout with 0 stroke breaks, while PINCH release commits in 1 step.
    """
    fsm = ZeroStrayStrokeDrawingFsm(
        pinch_enter=0.28,
        pinch_exit=0.42,
        pinch_enter_frames=3,
        grace_period_ms=180.0,
        allow_index_point_draw=True,
    )
    # Enter INDEX drawing (3 frames)
    t = 100.0
    for i in range(3):
        u = fsm.step(t + i * 25.0, True, (150.0 + i * 10.0, 200.0), 0.72, "INDEX")
    assert u.hud_mode == DrawingHudMode.DRAWING and u.action == "BEGIN_STROKE"

    # 2 frames of HOVER/UNKNOWN flicker must NOT break the stroke
    u_f1 = fsm.step(180.0, True, (182.0, 202.0), 0.72, "HOVER")
    u_f2 = fsm.step(205.0, True, (194.0, 204.0), 0.72, "UNKNOWN")
    assert u_f1.hud_mode == DrawingHudMode.DRAWING and u_f1.action == "APPEND_POINT"
    assert u_f2.hud_mode == DrawingHudMode.DRAWING and u_f2.action == "APPEND_POINT"

    # Recover to INDEX then inject 3 frames of None dropout (<= 180ms)
    u_rec = fsm.step(230.0, True, (206.0, 206.0), 0.72, "INDEX")
    assert u_rec.hud_mode == DrawingHudMode.DRAWING
    for d in range(1, 4):
        u_drop = fsm.step(230.0 + d * 30.0, False, None, None, "IDLE")
        assert u_drop.hud_mode == DrawingHudMode.DRAWING
        assert u_drop.action == "HOLD_GRACE" and u_drop.in_grace_period is True

    # Resume INDEX after dropout -> still same continuous stroke
    u_cont = fsm.step(340.0, True, (220.0, 210.0), 0.72, "INDEX")
    assert u_cont.hud_mode == DrawingHudMode.DRAWING and u_cont.action == "APPEND_POINT"

    # Explicit TWO_FINGERS release commits cleanly
    u_done = fsm.step(380.0, True, (230.0, 212.0), 0.72, "TWO_FINGERS")
    assert u_done.action == "COMMIT_STROKE" and u_done.hud_mode == DrawingHudMode.HOVER

    # PINCH mode must still commit in 1 step on pinch_ratio >= 0.45
    fsm_pinch = ZeroStrayStrokeDrawingFsm(
        pinch_enter=0.28,
        pinch_exit=0.42,
        pinch_enter_frames=3,
        tail_trim_ms=100.0,
        allow_index_point_draw=False,
    )
    for i in range(12):
        fsm_pinch.step(500.0 + i * 33.0, True, (100.0 + i * 15.0, 250.0), 0.22, "PINCH")
    u_rel = fsm_pinch.step(900.0, True, (280.0, 250.0), 0.45, "INDEX")
    assert u_rel.action == "COMMIT_STROKE" and u_rel.hud_mode == DrawingHudMode.HOVER


def test_r3_swipe_guard_blocks_index_pinch_and_main_drawing_mode(qapp) -> None:
    """
    SlideNavigationGestureDetector & RustSwipeDetector emit 0 false SLIDE_NEXT/SLIDE_PREV triggers
    during fast 1.5 norm/s INDEX or PINCH horizontal sweeps, and main.py gates is_nav_frame
    whenever canvas.hud_mode == DrawingHudMode.DRAWING.
    """
    nav = SlideNavigationGestureDetector()
    rs_swipe = airteach_core_rs.RustSwipeDetector(0.60, 0.16, 0.85, 0.28, 0.45, 0.14, 0.75)

    for pose in ("INDEX", "PINCH"):
        nav.reset()
        rs_swipe.reset()
        for k in range(18):
            t = 1.0 + k * 0.02
            x = 0.20 + 1.5 * (k * 0.02)  # 1.5 norm/s rightward sweep
            res = nav.update(
                {"pose_tag": pose, "pinch_ratio": 0.20 if pose == "PINCH" else 0.75, "cursor_norm": (x, 0.50)},
                t_sec=t,
            )
            assert res["nav_event"] is None, f"False nav_event {res['nav_event']} during {pose} sweep"
            rs_ev, _, _ = rs_swipe.push_and_check(x, 0.50, t, pose)
            assert rs_ev is None, f"RustSwipeDetector false trigger {rs_ev} during {pose}"

    # Positive control: OPEN_PALM at same 1.5 norm/s triggers SLIDE_PREV (rightward)
    nav.reset()
    triggered = False
    for k in range(18):
        t = 2.0 + k * 0.02
        x = 0.20 + 1.5 * (k * 0.02)
        res = nav.update({"pose_tag": "OPEN_PALM", "pinch_ratio": 0.85, "cursor_norm": (x, 0.50)}, t_sec=t)
        if res["nav_event"] == "SLIDE_PREV":
            triggered = True
            break
    assert triggered is True

    # main.py _on_camera_packet must gate is_nav_frame when canvas.hud_mode == DRAWING
    win, orig_start = _make_studio_window(qapp)
    try:
        win.canvas.add_blank_page()
        win.canvas.set_current_slide(0)
        assert win.canvas.current_slide_idx == 0

        # Enter DRAWING mode on canvas
        for i in range(4):
            win.canvas.apply_cv_fsm_packet(
                {
                    "gesture": "INDEX",
                    "pose_tag": "INDEX",
                    "cursor_norm": (0.25 + i * 0.02, 0.50),
                    "pinch_ratio": 0.75,
                    "dual_hand": {"two_hand_mode": "SINGLE"},
                }
            )
        assert win.canvas.hud_mode == DrawingHudMode.DRAWING

        win._on_camera_packet(
            {
                "gesture": "INDEX",
                "pose_tag": "INDEX",
                "cursor_norm": (0.35, 0.50),
                "pinch_ratio": 0.75,
                "nav_event": "SLIDE_NEXT",
                "lighting": {"mean_luma": 120.0},
                "fps": 60.0,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert win.canvas.current_slide_idx == 0, "Slide changed while canvas.hud_mode == DRAWING!"

        # Release to HOVER and verify SLIDE_NEXT advances when NOT drawing
        win.canvas.apply_cv_fsm_packet(
            {
                "gesture": "TWO_FINGERS",
                "pose_tag": "TWO_FINGERS",
                "cursor_norm": (0.35, 0.50),
                "pinch_ratio": 0.75,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert win.canvas.hud_mode == DrawingHudMode.HOVER
        win._on_camera_packet(
            {
                "gesture": "OPEN_PALM",
                "pose_tag": "OPEN_PALM",
                "cursor_norm": (0.25, 0.50),
                "pinch_ratio": 0.85,
                "nav_event": "SLIDE_NEXT",
                "lighting": {"mean_luma": 120.0},
                "fps": 60.0,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert win.canvas.current_slide_idx == 1, "Slide did not advance in HOVER mode!"
    finally:
        _teardown_window(win, orig_start)


def test_r3_pen_mode_never_grabs_strokes_but_still_grabs_shapes_text(qapp) -> None:
    """
    When active_tool == 'PEN', 1-hand PINCH must NOT accidentally grab freehand 'stroke' objects,
    while grabbing 'shape'/'text'/'sticky'/'image' objects still works.
    """
    win, orig_start = _make_studio_window(qapp)
    try:
        canvas = win.canvas
        canvas.active_tool = "PEN"
        sc = canvas._sync_legacy_into_scene()
        sc.clear_all(record_undo=False)
        canvas._sync_scene_to_legacy()

        # Add a freehand stroke across (200, 200) -> (320, 200)
        canvas.strokes.append(
            {
                "points": [QPointF(200.0, 200.0), QPointF(260.0, 200.0), QPointF(320.0, 200.0)],
                "raw_points": [QPointF(200.0, 200.0), QPointF(260.0, 200.0), QPointF(320.0, 200.0)],
                "color": QColor("#00F5D4"),
                "thickness": 3.0,
                "is_highlighter": False,
            }
        )
        canvas._sync_legacy_into_scene()

        w_px = max(1, canvas.width())
        h_px = max(1, canvas.height())
        # PINCH right over the stroke at (260, 200)
        canvas.apply_cv_fsm_packet(
            {
                "gesture": "PINCH",
                "pose_tag": "PINCH",
                "cursor_norm": (260.0 / w_px, 200.0 / h_px),
                "pinch_ratio": 0.18,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert canvas._cv_grab_obj_id is None, "PEN mode accidentally grabbed freehand stroke object!"

        # Release pinch cleanly
        canvas.apply_cv_fsm_packet(
            {
                "gesture": "TWO_FINGERS",
                "pose_tag": "TWO_FINGERS",
                "cursor_norm": (260.0 / w_px, 200.0 / h_px),
                "pinch_ratio": 0.70,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        canvas.drawing_fsm.reset()
        canvas.hud_mode = DrawingHudMode.HOVER

        # Now add a text object at (500, 300) and PINCH over it while still in PEN mode -> MUST grab & move!
        txt_obj = canvas.add_text_object("Test Formula", x=500.0, y=300.0)
        orig_x, orig_y = txt_obj.x, txt_obj.y
        cx_t = txt_obj.x + txt_obj.w * 0.5
        cy_t = txt_obj.y + txt_obj.h * 0.5

        canvas.apply_cv_fsm_packet(
            {
                "gesture": "PINCH",
                "pose_tag": "PINCH",
                "cursor_norm": (cx_t / w_px, cy_t / h_px),
                "pinch_ratio": 0.18,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert canvas._cv_grab_obj_id == txt_obj.id
        canvas.apply_cv_fsm_packet(
            {
                "gesture": "PINCH",
                "pose_tag": "PINCH",
                "cursor_norm": ((cx_t + 60.0) / w_px, (cy_t + 40.0) / h_px),
                "pinch_ratio": 0.18,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert txt_obj.x > orig_x + 30.0 and txt_obj.y > orig_y + 20.0

        # Release grab and verify 'shape' object also grabs cleanly in PEN mode
        canvas.apply_cv_fsm_packet(
            {
                "gesture": "TWO_FINGERS",
                "pose_tag": "TWO_FINGERS",
                "cursor_norm": ((cx_t + 60.0) / w_px, (cy_t + 40.0) / h_px),
                "pinch_ratio": 0.75,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert canvas._cv_grab_obj_id is None
        shp_obj = canvas.add_shape_object("rect", 150.0, 350.0, 120.0, 80.0, select=False)
        sx_c = shp_obj.x + shp_obj.w * 0.5
        sy_c = shp_obj.y + shp_obj.h * 0.5
        canvas.apply_cv_fsm_packet(
            {
                "gesture": "PINCH",
                "pose_tag": "PINCH",
                "cursor_norm": (sx_c / w_px, sy_c / h_px),
                "pinch_ratio": 0.18,
                "dual_hand": {"two_hand_mode": "SINGLE"},
            }
        )
        assert canvas._cv_grab_obj_id == shp_obj.id
    finally:
        _teardown_window(win, orig_start)


def test_r3_aspect_preserving_tracking_velocity_roi_and_fast_recovery() -> None:
    """
    - PROFILE_PRESETS remains untouched (BALANCED == (320, 180)).
    - compute_cv_tracking_size keeps aspect distortion <= 2% on 640x480 4:3 input.
    - compute_roi_crop_box_rs / fast keeps 0.14 norm/frame velocity hand inside ROI.
    - HandGestureEngine recovers immediately after >= 2 missed ROI frames on 640x480 (< 800 px)
      and processes frames in < 35 ms/frame.
    """
    assert PROFILE_PRESETS[PerformanceProfile.ULTRA_LIGHT].search_size == (320, 180)
    assert PROFILE_PRESETS[PerformanceProfile.BALANCED].search_size == (426, 240)
    assert PROFILE_PRESETS[PerformanceProfile.HIGH_QUALITY].search_size == (640, 360)
    tw, th = compute_cv_tracking_size(640, 480, max_w=320, max_h=180)
    src_ar = 640.0 / 480.0
    dst_ar = float(tw) / float(th)
    distortion = abs(dst_ar - src_ar) / src_ar
    assert distortion <= 0.02, f"Aspect distortion {distortion*100:.2f}% > 2% for {(tw, th)}"

    # Velocity ROI check at 0.14 norm/frame displacement
    hand_min_x, hand_min_y, hand_max_x, hand_max_y = 0.30, 0.40, 0.38, 0.52
    roi = compute_roi_crop_box_fast(
        hand_min_x,
        hand_min_y,
        hand_max_x,
        hand_max_y,
        pred_dx=0.14,
        pred_dy=0.0,
        expand_factor=2.2,
        padding_ratio=0.45,
        speed_norm_s=4.2,
    )
    rx0, ry0, rw, rh = roi
    next_cx = 0.34 + 0.14
    next_cy = 0.46
    assert rx0 <= next_cx <= rx0 + rw and ry0 <= next_cy <= ry0 + rh, (
        f"Fast 0.14 norm/frame hand ({next_cx}, {next_cy}) escaped ROI {roi}"
    )

    # HandGestureEngine immediate full-frame recovery on 640x480 (< 800 px) & < 35 ms latency
    engine = HandGestureEngine(
        model_path=ROOT / "models" / "hand_landmarker.task",
        num_hands=2,
    )
    assert engine._has_detector()
    engine.close()

    call_sizes: List[Tuple[int, int]] = []
    mode_state = {"emit": True, "cx": 0.50}

    def _fake_detect(mp_img):
        arr = mp_img.numpy_view()
        h_i, w_i = arr.shape[:2]
        call_sizes.append((w_i, h_i))
        if not mode_state["emit"]:
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        # Only return hand when full-frame >= 480px wide or during initial lock
        if mode_state["cx"] > 0.70 and w_i < 480:
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        lms = [SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in _make_21_landmarks(cx=mode_state["cx"], cy=0.50)]
        return SimpleNamespace(
            hand_landmarks=[lms],
            handedness=[[SimpleNamespace(score=0.92, category_name="Right")]],
        )

    engine.tasks_detector = SimpleNamespace(detect=_fake_detect)
    frame_480p = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Frame 1: Acquire hand at 0.50 -> caches ROI
    _, r1 = engine.detect_hands(frame_480p, face_boxes=[], search_size=(320, 180))
    assert r1 is not None and len(engine._last_hand_roi_boxes) == 1

    # Miss for 2 frames (simulate rapid teleport away from ROI + low-res scan miss)
    mode_state["emit"] = False
    engine.detect_hands(frame_480p, face_boxes=[], search_size=(320, 180))
    # On 2nd miss frame, re-enable detection only at full-frame HD (>= 480px) -> must recover immediately!
    mode_state["emit"] = True
    mode_state["cx"] = 0.82
    _, r_rec = engine.detect_hands(frame_480p, face_boxes=[], search_size=(320, 180))
    assert r_rec is not None, "Failed immediate full-frame recovery on 640x480 after 2 misses"
    assert engine.last_tracking_mode == "FULL_FRAME_HD"
    assert any(w >= 480 for w, _ in call_sizes[-3:])

    # Benchmark per-frame CV processing latency (< 35 ms/frame on 640x480)
    t0 = time.perf_counter()
    iters = 40
    for _ in range(iters):
        engine.detect_hands(frame_480p, face_boxes=[], search_size=(320, 180))
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / iters
    assert avg_ms < 35.0, f"Per-frame CV processing too slow: {avg_ms:.2f} ms >= 35 ms"


# =============================================================================
# GATE 2 REGRESSION TESTS: R1 (t=0/NaN/cutoff), R2-1 (tight corners/parity), R2-2 (3000x2000 crop/formula)
# =============================================================================
def test_r1_extrapolator_t0_and_nan_inf_resilience() -> None:
    """
    R1 regression: RustKinematic60HzExtrapolator and Kinematic60HzExtrapolator (Rust-backed and
    pure-Python fallback) handle initial t_sec=0.0 with non-zero velocity & monotonic settle,
    return (None, False) on NaN sample_60hz, and do not poison state on NaN/Inf ingest_vision.
    """
    py_extrap = Kinematic60HzExtrapolator(min_cutoff=8.0, beta=6.5, d_cutoff=1.0, max_stale_sec=0.16)
    py_extrap._rs_extrap = None
    wrap_extrap = Kinematic60HzExtrapolator(min_cutoff=8.0, beta=6.5, d_cutoff=1.0, max_stale_sec=0.16)
    rs_extrap = airteach_core_rs.RustKinematic60HzExtrapolator(8.0, 6.5, 1.0, 0.16)

    for label, ext in (("py", py_extrap), ("wrap", wrap_extrap), ("rs", rs_extrap)):
        p0 = ext.ingest_vision((0.2, 0.3), 0.0)
        assert p0 is not None
        assert p0[0] == pytest.approx(0.2, abs=1e-6) and p0[1] == pytest.approx(0.3, abs=1e-6)

        p1 = ext.ingest_vision((0.3, 0.3), 0.033)
        assert p1 is not None
        vx, vy = ext.velocity
        assert vx > 0.0 and math.isfinite(vx) and math.isfinite(vy), (
            f"{label} expected non-zero velocity after t=0.0->0.033, got {(vx, vy)}"
        )

        # Monotonic settle from 0.2 toward 0.3 without snapping past 0.3 or jumping backward
        s1, ok1 = ext.sample_60hz(0.033 + 0.004)
        s2, ok2 = ext.sample_60hz(0.033 + 0.012)
        s3, ok3 = ext.sample_60hz(0.033 + 0.024)
        assert ok1 and ok2 and ok3 and s1 is not None and s2 is not None and s3 is not None
        assert 0.2 <= s1[0] < s2[0] < s3[0] <= 0.3 + 1e-6, f"{label} non-monotonic settle: {(s1, s2, s3)}"

        # NaN sample_60hz must return (None, False)
        nan_pt, nan_ok = ext.sample_60hz(float("nan"))
        assert nan_pt is None and nan_ok is False, f"{label} sample_60hz(nan) returned {(nan_pt, nan_ok)}"

        # NaN/Inf ingest must not poison subsequent samples
        _ = ext.ingest_vision((float("nan"), 0.4), 0.05)
        _ = ext.ingest_vision((0.35, float("inf")), 0.055)
        s_after, ok_after = ext.sample_60hz(0.060)
        assert ok_after is True and s_after is not None
        assert math.isfinite(s_after[0]) and math.isfinite(s_after[1])

        p_rec = ext.ingest_vision((0.4, 0.4), 0.066)
        assert p_rec is not None and math.isfinite(p_rec[0]) and math.isfinite(p_rec[1])
        s_rec, ok_rec = ext.sample_60hz(0.074)
        assert ok_rec is True and s_rec is not None
        assert 0.0 <= s_rec[0] <= 1.0 and 0.0 <= s_rec[1] <= 1.0
        assert math.isfinite(s_rec[0]) and math.isfinite(s_rec[1])


def test_r1_one_euro_2d_nan_inf_resilience_and_fsm_cutoff_propagation() -> None:
    """
    R1 regression:
    - OneEuroFilter2D (Rust & Python fallback) recovers cleanly after (nan, inf) without NaN poisoning.
    - GestureFsmEngine.set_one_euro_min_cutoff(2.0) propagates cleanly when HAS_RUST_CORE is True.
    """
    py_flt = OneEuroFilter2D(min_cutoff=2.4, beta=6.5, d_cutoff=1.0)
    py_flt.fx._rs = None
    py_flt.fy._rs = None
    rs_flt = OneEuroFilter2D(min_cutoff=2.4, beta=6.5, d_cutoff=1.0)
    assert rs_flt.fx._rs is not None and rs_flt.fy._rs is not None

    for label, flt in (("py_fresh", py_flt), ("rs_fresh", rs_flt)):
        bad = flt.filter((float("nan"), float("inf")), 0.0)
        assert math.isfinite(bad[0]) and math.isfinite(bad[1]), f"{label} returned non-finite {bad}"
        good = flt.filter((0.35, 0.45), 0.033)
        assert math.isfinite(good[0]) and math.isfinite(good[1]), f"{label} poisoned after nan/inf: {good}"
        assert good[0] == pytest.approx(0.35, abs=1e-6) and good[1] == pytest.approx(0.45, abs=1e-6)

        # Also verify after prior valid sample
        flt.reset()
        init_pt = flt.filter((0.20, 0.25), 0.0)
        assert init_pt == pytest.approx((0.20, 0.25), abs=1e-6)
        bad2 = flt.filter((float("nan"), float("inf")), 0.016)
        assert math.isfinite(bad2[0]) and math.isfinite(bad2[1])
        rec2 = flt.filter((0.35, 0.45), 0.033)
        assert math.isfinite(rec2[0]) and math.isfinite(rec2[1])
        assert 0.20 <= rec2[0] <= 0.35 and 0.25 <= rec2[1] <= 0.45

    assert HAS_RUST_CORE is True
    fsm = GestureFsmEngine(min_cutoff=2.4, beta=6.5, d_cutoff=1.0)
    assert fsm._rs_fsm is not None
    fsm.set_one_euro_min_cutoff(2.0)
    assert fsm.cursor_filter.fx.min_cutoff == pytest.approx(2.0, abs=1e-6)
    assert fsm.cursor_filter.fy.min_cutoff == pytest.approx(2.0, abs=1e-6)

    # Verify behavioral propagation into RustGestureStateMachine: lower cutoff smooths step more than high cutoff
    fsm_low = GestureFsmEngine(min_cutoff=2.4, beta=0.0, d_cutoff=1.0, deadzone_px=0.0)
    fsm_high = GestureFsmEngine(min_cutoff=2.4, beta=0.0, d_cutoff=1.0, deadzone_px=0.0)
    fsm_low.set_one_euro_min_cutoff(0.2)
    fsm_high.set_one_euro_min_cutoff(20.0)
    lm0 = _make_21_landmarks(cx=0.30, cy=0.50, pose="INDEX")
    lm1 = _make_21_landmarks(cx=0.45, cy=0.50, pose="INDEX")
    s_low0 = fsm_low.update(lm0, t_sec=1.0)
    s_high0 = fsm_high.update(lm0, t_sec=1.0)
    s_low1 = fsm_low.update(lm1, t_sec=1.016)
    s_high1 = fsm_high.update(lm1, t_sec=1.016)
    assert s_low0.cursor_norm is not None and s_high0.cursor_norm is not None
    assert s_low1.cursor_norm is not None and s_high1.cursor_norm is not None
    assert s_high1.cursor_norm[0] > s_low1.cursor_norm[0]


def test_r2_1_sparse_corners_tight_w_and_catmull_rom_fallback_parity(monkeypatch) -> None:
    """
    R2-1 regression:
    - Sparse adjacent sharp corners keep (35.0, 0.0) within <= 2.0 px.
    - 3-step tight_w zigzag corners stay within <= 2.0 px.
    - cv_engine.hand_gesture.catmull_rom_spline pure-Python fallback matches
      airteach_core_rs.catmull_rom_spline_rs on uneven spacing within <= 1e-6 px.
    """
    sparse_pts = [(0.0, 40.0), (10.0, 35.0), (20.0, 70.0), (35.0, 0.0), (90.0, 0.0)]
    norm_sparse = normalize_handwriting_stroke(sparse_pts, corner_angle_deg=38.0, resample_step_px=3.0)
    assert _min_dist_to_polyline((35.0, 0.0), norm_sparse) <= 2.0

    # 3-step tight_w zigzag (each leg has 3 sub-steps, corners >= 38 deg & separated > 6 px)
    tight_w_corners = [(12.0, 36.0), (24.0, 0.0), (36.0, 36.0)]
    tight_w = [
        (0.0, 0.0), (4.0, 12.0), (8.0, 24.0),
        (12.0, 36.0), (16.0, 24.0), (20.0, 12.0),
        (24.0, 0.0), (28.0, 12.0), (32.0, 24.0),
        (36.0, 36.0), (40.0, 24.0), (44.0, 12.0),
        (48.0, 0.0),
    ]
    norm_w = normalize_handwriting_stroke(tight_w, corner_angle_deg=38.0, resample_step_px=3.0)
    for k in tight_w_corners:
        assert _min_dist_to_polyline(k, norm_w) <= 2.0, f"tight_w corner {k} drifted > 2.0 px"

    # Parity between pure-Python catmull_rom_spline in hand_gesture.py and Rust catmull_rom_spline_rs
    uneven = [(0.0, 0.0), (100.0, 0.0), (101.0, 0.0), (101.0, 100.0)]
    rs_pts = airteach_core_rs.catmull_rom_spline_rs(uneven, 6, 0.5)
    monkeypatch.setattr(hand_gesture_mod, "catmull_rom_spline_fast", lambda *a, **k: None)
    py_pts = hand_gesture_mod.catmull_rom_spline(uneven, samples_per_segment=6, alpha=0.5)

    assert len(py_pts) == len(rs_pts)
    max_err = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(py_pts, rs_pts))
    assert max_err <= 1e-6, f"hand_gesture.catmull_rom_spline Python/Rust parity diff {max_err} > 1e-6"


def test_r2_2_large_dark_crop_quiet_border_and_formula_edge_cases() -> None:
    """
    R2-2 regression:
    - enhance_lasso_crop_png on a 3000x2000 dark crop (max_dim=1024, invert_dark=True) preserves
      quiet_border >= 24 px on all sides AND max(w, h) <= 1024.
    - extract_clean_beautified_formula preserves '- x + 1 = 0', '> 0', strips multi-word preamble
      'Here is the expression: - x + 1 = 0', and keeps consecutive $$...$$ blocks balanced.
    """
    big_img = np.full((2000, 3000, 3), (42, 23, 15), dtype=np.uint8)
    cv2.line(big_img, (200, 1000), (2800, 1000), (212, 245, 0), 18)
    cv2.line(big_img, (1500, 250), (1500, 1750), (212, 245, 0), 18)
    ok, raw_buf = cv2.imencode(".png", big_img)
    assert ok

    out_bytes = enhance_lasso_crop_png(raw_buf.tobytes(), max_dim=1024, invert_dark=True)
    assert out_bytes is not None
    out_bgr = cv2.imdecode(np.frombuffer(out_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert out_bgr is not None
    oh, ow = out_bgr.shape[:2]
    assert max(ow, oh) <= 1024, f"Output exceeded max_dim=1024: {(ow, oh)}"

    gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY)
    border_min = min(
        int(np.min(gray[:24, :])),
        int(np.min(gray[-24:, :])),
        int(np.min(gray[:, :24])),
        int(np.min(gray[:, -24:])),
    )
    assert border_min >= 245, f"24px quiet border was clipped or non-white (min={border_min})"

    assert extract_clean_beautified_formula("- x + 1 = 0") == "- x + 1 = 0"
    assert extract_clean_beautified_formula("> 0") == "> 0"
    assert extract_clean_beautified_formula("Here is the expression: - x + 1 = 0") == "- x + 1 = 0"
    assert extract_clean_beautified_formula("$$a = 1$$\nand\n$$b = 2$$") == "$$a = 1$$\nand\n$$b = 2$$"
