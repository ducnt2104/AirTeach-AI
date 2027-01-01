#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thin Native Rust Bridge (`cv_engine/rust_bridge.py`)
Imports `airteach_core_rs` (PyO3 `--release` native extension) first and falls
back gracefully to pure-Python/NumPy only if the native module is absent.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from cv_engine.app_paths import get_app_logger

_LOGGER = get_app_logger("rust_bridge")

try:
    import airteach_core_rs as _rs  # type: ignore

    RUST_CORE_VERSION: str = str(_rs.version())
    HAS_RUST_CORE: bool = True
except Exception as exc:  # pragma: no cover
    _rs = None  # type: ignore[assignment]
    HAS_RUST_CORE = False
    RUST_CORE_VERSION = f"python-fallback ({exc})"
    _LOGGER.warning("airteach_core_rs unavailable, falling back to Python/NumPy: %s", exc)


Point2D = Tuple[float, float]


def make_one_euro_1d(min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0):
    if HAS_RUST_CORE and hasattr(_rs, "RustOneEuroFilter1D"):
        return _rs.RustOneEuroFilter1D(float(min_cutoff), float(beta), float(d_cutoff))
    return None


def make_one_euro_2d(min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0):
    if HAS_RUST_CORE and hasattr(_rs, "RustOneEuroFilter2D"):
        return _rs.RustOneEuroFilter2D(float(min_cutoff), float(beta), float(d_cutoff))
    return None


def make_one_euro_3d(min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0):
    if HAS_RUST_CORE and hasattr(_rs, "RustOneEuroFilter3D"):
        return _rs.RustOneEuroFilter3D(float(min_cutoff), float(beta), float(d_cutoff))
    return None


def make_dual_profile_one_euro_2d(
    pointer_min_cutoff: float = 1.2,
    pointer_beta: float = 0.04,
    draw_min_cutoff: float = 1.5,
    draw_beta: float = 0.015,
    d_cutoff: float = 1.0,
):
    if HAS_RUST_CORE and hasattr(_rs, "RustDualProfileOneEuro2D"):
        return _rs.RustDualProfileOneEuro2D(
            float(pointer_min_cutoff),
            float(pointer_beta),
            float(draw_min_cutoff),
            float(draw_beta),
            float(d_cutoff),
        )
    return None


class PythonAtomicFrameSlot:
    """Pure-Python thread-safe fallback matching `RustAtomicFrameSlot` Frame-Overlay Lock API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_frame_id = 1
        self._latest_capture_id = 0
        self._latest_synced_id = 0
        self._dropped_capture = 0
        self._dropped_render = 0
        self._latest_capture: Optional[Tuple[int, int, int, int, int, bytes]] = None
        self._latest_synced: Optional[Tuple[int, int, int, int, bytes, int, int, str]] = None

    def reset(self) -> None:
        with self._lock:
            self._latest_capture_id = 0
            self._latest_synced_id = 0
            self._dropped_capture = 0
            self._dropped_render = 0
            self._latest_capture = None
            self._latest_synced = None

    def push_capture_frame(
        self,
        frame_bytes: Union[bytes, bytearray, memoryview],
        width: int,
        height: int,
        channels: int,
        monotonic_timestamp_ns: int,
    ) -> int:
        raw = bytes(frame_bytes)
        with self._lock:
            fid = self._next_frame_id
            self._next_frame_id += 1
            if self._latest_capture is not None:
                self._dropped_capture += 1
            self._latest_capture = (
                fid,
                int(monotonic_timestamp_ns),
                int(width),
                int(height),
                int(channels),
                raw,
            )
            self._latest_capture_id = fid
            return fid

    def pull_latest_capture_frame(
        self,
        last_processed_id: int,
    ) -> Optional[Tuple[int, int, int, int, int, bytes]]:
        with self._lock:
            if self._latest_capture is None or self._latest_capture[0] <= int(last_processed_id):
                return None
            frame = self._latest_capture
            self._latest_capture = None
            return frame

    def publish_synced_pair(
        self,
        frame_id: int,
        monotonic_timestamp_ns: int,
        cam_w: int,
        cam_h: int,
        preview_rgb: Union[bytes, bytearray, memoryview],
        preview_w: int,
        preview_h: int,
        metadata_json: str = "{}",
        landmarks_frame_id: Optional[int] = None,
    ) -> bool:
        fid = int(frame_id)
        lm_fid = fid if landmarks_frame_id is None else int(landmarks_frame_id)
        if fid == 0 or fid != lm_fid:
            return False
        raw = bytes(preview_rgb)
        with self._lock:
            if fid <= self._latest_synced_id:
                return False
            if self._latest_synced is not None:
                if self._latest_synced[0] >= fid:
                    return False
                self._dropped_render += 1
            self._latest_synced = (
                fid,
                int(monotonic_timestamp_ns),
                int(cam_w),
                int(cam_h),
                raw,
                int(preview_w),
                int(preview_h),
                str(metadata_json),
            )
            self._latest_synced_id = fid
            return True

    def consume_synced_pair(
        self,
        last_rendered_id: int,
    ) -> Optional[Tuple[int, int, int, int, bytes, int, int, str]]:
        with self._lock:
            if self._latest_synced is None or self._latest_synced[0] <= int(last_rendered_id):
                return None
            pair = self._latest_synced
            self._latest_synced = None
            return pair

    def stats(self) -> Tuple[int, int, int]:
        with self._lock:
            return (self._latest_capture_id, self._dropped_capture, self._dropped_render)


def make_atomic_frame_slot():
    if HAS_RUST_CORE and hasattr(_rs, "RustAtomicFrameSlot"):
        return _rs.RustAtomicFrameSlot()
    return PythonAtomicFrameSlot()


def compute_camera_viewport_rect_fast(
    cam_w: float,
    cam_h: float,
    view_w: float,
    view_h: float,
    dpi_scale: float = 1.0,
) -> Tuple[float, float, float, float]:
    if HAS_RUST_CORE and hasattr(_rs, "compute_camera_viewport_rect"):
        rx, ry, rw, rh = _rs.compute_camera_viewport_rect(
            float(cam_w), float(cam_h), float(view_w), float(view_h), float(dpi_scale)
        )
        return (float(rx), float(ry), float(rw), float(rh))
    cw = float(cam_w) if math.isfinite(cam_w) and cam_w > 0.0 else 640.0
    ch = float(cam_h) if math.isfinite(cam_h) and cam_h > 0.0 else 480.0
    vw = float(view_w) if math.isfinite(view_w) and view_w > 0.0 else 1280.0
    vh = float(view_h) if math.isfinite(view_h) and view_h > 0.0 else 720.0
    dpi = float(dpi_scale) if math.isfinite(dpi_scale) and dpi_scale > 1e-3 else 1.0
    scale = max(vw / max(1.0, cw), vh / max(1.0, ch))
    drawn_w = cw * scale
    drawn_h = ch * scale
    offset_x = 0.5 * (vw - drawn_w)
    offset_y = 0.5 * (vh - drawn_h)
    return (offset_x / dpi, offset_y / dpi, drawn_w / dpi, drawn_h / dpi)


def map_landmark_to_canvas_fast(
    norm_x: float,
    norm_y: float,
    cam_w: float,
    cam_h: float,
    view_w: float,
    view_h: float,
    mirror: bool = True,
    dpi_scale: float = 1.0,
) -> Point2D:
    if HAS_RUST_CORE and hasattr(_rs, "map_landmark_to_canvas"):
        rx, ry = _rs.map_landmark_to_canvas(
            float(norm_x),
            float(norm_y),
            float(cam_w),
            float(cam_h),
            float(view_w),
            float(view_h),
            bool(mirror),
            float(dpi_scale),
        )
        return (float(rx), float(ry))
    cw = max(1.0, float(cam_w)) if math.isfinite(cam_w) and cam_w > 0.0 else 640.0
    ch = max(1.0, float(cam_h)) if math.isfinite(cam_h) and cam_h > 0.0 else 480.0
    vw = max(1.0, float(view_w)) if math.isfinite(view_w) and view_w > 0.0 else 1280.0
    vh = max(1.0, float(view_h)) if math.isfinite(view_h) and view_h > 0.0 else 720.0
    dpi = float(dpi_scale) if math.isfinite(dpi_scale) and dpi_scale > 1e-3 else 1.0
    nx = max(0.0, min(1.0, float(norm_x))) if math.isfinite(norm_x) else 0.5
    ny = max(0.0, min(1.0, float(norm_y))) if math.isfinite(norm_y) else 0.5
    mx = (1.0 - nx) if mirror else nx
    scale = max(vw / cw, vh / ch)
    drawn_w = cw * scale
    drawn_h = ch * scale
    offset_x = 0.5 * (vw - drawn_w)
    offset_y = 0.5 * (vh - drawn_h)
    phys_x = max(0.0, min(vw, offset_x + mx * drawn_w))
    phys_y = max(0.0, min(vh, offset_y + ny * drawn_h))
    return (phys_x / dpi, phys_y / dpi)


def map_landmarks_batch_to_canvas_fast(
    landmarks: Sequence[Sequence[float]],
    cam_w: float,
    cam_h: float,
    view_w: float,
    view_h: float,
    mirror: bool = True,
    dpi_scale: float = 1.0,
) -> List[Tuple[float, float, float]]:
    if not landmarks:
        return []
    if HAS_RUST_CORE and hasattr(_rs, "map_landmarks_batch_to_canvas"):
        pts = [
            [
                float(p[0]),
                float(p[1]),
                float(p[2]) if len(p) > 2 else 0.0,
            ]
            for p in landmarks
        ]
        res = _rs.map_landmarks_batch_to_canvas(
            pts,
            float(cam_w),
            float(cam_h),
            float(view_w),
            float(view_h),
            bool(mirror),
            float(dpi_scale),
        )
        return [(float(a), float(b), float(c)) for a, b, c in res]
    out: List[Tuple[float, float, float]] = []
    for p in landmarks:
        cx, cy = map_landmark_to_canvas_fast(
            float(p[0]),
            float(p[1]),
            cam_w,
            cam_h,
            view_w,
            view_h,
            mirror=mirror,
            dpi_scale=dpi_scale,
        )
        nz = float(p[2]) if len(p) > 2 and math.isfinite(float(p[2])) else 0.0
        out.append((cx, cy, nz))
    return out


def apply_dpi_deadzone_fast(
    x: float,
    y: float,
    prev_x: float,
    prev_y: float,
    base_deadzone_px: float = 2.5,
    dpi_scale: float = 1.0,
    coords_are_physical: bool = False,
) -> Tuple[float, float, bool]:
    if HAS_RUST_CORE and hasattr(_rs, "apply_dpi_deadzone_rs"):
        rx, ry, held = _rs.apply_dpi_deadzone_rs(
            float(x),
            float(y),
            float(prev_x),
            float(prev_y),
            float(base_deadzone_px),
            float(dpi_scale),
            bool(coords_are_physical),
        )
        return (float(rx), float(ry), bool(held))
    if not (math.isfinite(x) and math.isfinite(y)):
        return (
            float(prev_x) if math.isfinite(prev_x) else 0.0,
            float(prev_y) if math.isfinite(prev_y) else 0.0,
            True,
        )
    if not (math.isfinite(prev_x) and math.isfinite(prev_y)):
        return (float(x), float(y), False)
    dpi = float(dpi_scale) if math.isfinite(dpi_scale) and dpi_scale > 1e-3 else 1.0
    base = float(base_deadzone_px) if math.isfinite(base_deadzone_px) and base_deadzone_px >= 0.0 else 2.5
    thresh = base * dpi if coords_are_physical else base
    if math.hypot(float(x) - float(prev_x), float(y) - float(prev_y)) < thresh:
        return (float(prev_x), float(prev_y), True)
    return (float(x), float(y), False)


def make_velocity_damped_tracker_2d(
    min_cutoff: float = 1.8,
    beta: float = 4.2,
    d_cutoff: float = 1.0,
    deadzone_norm: float = 0.0014,
    slow_damp: float = 0.62,
    fast_damp: float = 0.96,
    fast_speed_norm: float = 0.65,
    margin_min: float = 0.12,
    margin_max: float = 0.88,
    sensitivity: float = 1.0,
):
    if HAS_RUST_CORE and hasattr(_rs, "RustVelocityDampedTracker2D"):
        return _rs.RustVelocityDampedTracker2D(
            float(min_cutoff),
            float(beta),
            float(d_cutoff),
            float(deadzone_norm),
            float(slow_damp),
            float(fast_damp),
            float(fast_speed_norm),
            float(margin_min),
            float(margin_max),
            float(sensitivity),
        )
    return None


def map_workspace_with_sensitivity_fast(
    x: float,
    y: float,
    margin_min: float = 0.12,
    margin_max: float = 0.88,
    sensitivity: float = 1.0,
    center_x: float = 0.5,
    center_y: float = 0.5,
) -> Point2D:
    if HAS_RUST_CORE and hasattr(_rs, "map_workspace_with_sensitivity_rs"):
        rx, ry = _rs.map_workspace_with_sensitivity_rs(
            float(x),
            float(y),
            float(margin_min),
            float(margin_max),
            float(sensitivity),
            float(center_x),
            float(center_y),
        )
        return (float(rx), float(ry))
    m_min = max(0.0, min(0.40, float(margin_min)))
    m_max = max(min(0.98, m_min + 0.20), min(1.0, float(margin_max)))
    span = max(0.20, m_max - m_min)
    sens = max(0.6, min(1.5, float(sensitivity)))
    cx = max(0.2, min(0.8, float(center_x)))
    cy = max(0.2, min(0.8, float(center_y)))
    bx = (float(x) - m_min) / span
    by = (float(y) - m_min) / span
    return (max(0.0, min(1.0, cx + (bx - cx) * sens)), max(0.0, min(1.0, cy + (by - cy) * sens)))


def select_primary_teacher_hand_fast(
    hands: Sequence[Tuple[float, float, float, float, float]],
    zone: Tuple[float, float, float, float] = (0.04, 0.04, 0.96, 0.96),
) -> Optional[int]:
    if not hands:
        return None
    if HAS_RUST_CORE and hasattr(_rs, "select_primary_teacher_hand_rs"):
        payload = [(float(h[0]), float(h[1]), float(h[2]), float(h[3]), float(h[4])) for h in hands]
        res = _rs.select_primary_teacher_hand_rs(payload, tuple(float(v) for v in zone))
        return int(res) if res is not None else None
    zx0, zy0, zx1, zy1 = zone
    zcx, zcy = 0.5 * (zx0 + zx1), 0.5 * (zy0 + zy1)
    best_idx: Optional[int] = None
    best_score = -1e9
    for idx, (x0, y0, x1, y1, conf) in enumerate(hands):
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area <= 1e-6 or conf < 0.20:
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        in_z = zx0 <= cx <= zx1 and zy0 <= cy <= zy1
        zw = 1.0 if in_z else 0.42
        prox = max(0.5, min(1.0, 1.0 - math.hypot(cx - zcx, cy - zcy) * 0.45))
        score = math.sqrt(area) * 2.2 * zw * prox * max(0.3, min(1.0, conf))
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def make_drawing_stroke_fsm(
    pinch_enter: float = 0.28,
    pinch_exit: float = 0.40,
    pinch_enter_frames: int = 3,
    grace_period_ms: float = 150.0,
    tail_trim_ms: float = 90.0,
    max_jump_px: float = 260.0,
    interp_step_px: float = 10.0,
    heavy_debounce_ms: float = 200.0,
    hysteresis_ms: float = 0.0,
):
    if HAS_RUST_CORE and hasattr(_rs, "RustDrawingStrokeFsm"):
        return _rs.RustDrawingStrokeFsm(
            float(pinch_enter),
            float(pinch_exit),
            int(pinch_enter_frames),
            float(grace_period_ms),
            float(tail_trim_ms),
            float(max_jump_px),
            float(interp_step_px),
            float(heavy_debounce_ms),
            float(hysteresis_ms),
        )
    return None


def make_kinematic_60hz_extrapolator(
    min_cutoff: float = 8.0,
    beta: float = 6.5,
    d_cutoff: float = 1.0,
    max_stale_sec: float = 0.16,
):
    if HAS_RUST_CORE and hasattr(_rs, "RustKinematic60HzExtrapolator"):
        return _rs.RustKinematic60HzExtrapolator(
            float(min_cutoff), float(beta), float(d_cutoff), float(max_stale_sec)
        )
    return None


def make_swipe_detector(
    swipe_cooldown_sec: float = 0.60,
    swipe_min_dx: float = 0.16,
    swipe_min_vel: float = 0.85,
    swipe_window_sec: float = 0.28,
    vertical_cooldown_sec: float = 0.45,
    vertical_min_dy: float = 0.14,
    vertical_min_vel: float = 0.75,
):
    if HAS_RUST_CORE and hasattr(_rs, "RustSwipeDetector"):
        return _rs.RustSwipeDetector(
            float(swipe_cooldown_sec),
            float(swipe_min_dx),
            float(swipe_min_vel),
            float(swipe_window_sec),
            float(vertical_cooldown_sec),
            float(vertical_min_dy),
            float(vertical_min_vel),
        )
    return None


def classify_hand_3d_fast(
    lm: Sequence[Sequence[float]],
    prev_fingers: Optional[Sequence[bool]] = None,
    was_pinched: bool = False,
    pinch_enter_ratio: float = 0.28,
    pinch_exit_ratio: float = 0.42,
    handedness: str = "right",
    palm_facing_min_z: float = 0.20,
    apply_margin: bool = False,
) -> Optional[Dict[str, object]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "classify_hand_3d_rs")):
        return None
    pts = [[float(p[0]), float(p[1]), float(p[2])] for p in lm] if lm is not None else []
    pf = [bool(x) for x in prev_fingers] if prev_fingers is not None else None
    return dict(
        _rs.classify_hand_3d_rs(
            pts,
            pf,
            bool(was_pinched),
            float(pinch_enter_ratio),
            float(pinch_exit_ratio),
            str(handedness),
            float(palm_facing_min_z),
            bool(apply_margin),
        )
    )


def compute_dual_hand_kinematics_fast(
    p_xy: Point2D,
    s_xy: Point2D,
    prev_pinch_dist: Optional[float] = None,
    prev_pan_center: Optional[Point2D] = None,
) -> Tuple[float, Point2D, float, Point2D, Point2D]:
    if HAS_RUST_CORE and hasattr(_rs, "compute_dual_hand_kinematics_rs"):
        return _rs.compute_dual_hand_kinematics_rs(
            (float(p_xy[0]), float(p_xy[1])),
            (float(s_xy[0]), float(s_xy[1])),
            float(prev_pinch_dist) if prev_pinch_dist is not None else None,
            (float(prev_pan_center[0]), float(prev_pan_center[1]))
            if prev_pan_center is not None
            else None,
        )
    dist = max(0.03, math.hypot(p_xy[0] - s_xy[0], p_xy[1] - s_xy[1]))
    mid = (0.5 * (p_xy[0] + s_xy[0]), 0.5 * (p_xy[1] + s_xy[1]))
    zf = 1.0
    if prev_pinch_dist is not None and abs(dist - prev_pinch_dist) > 0.005:
        zf = max(0.85, min(1.15, dist / max(0.03, prev_pinch_dist)))
    dx, dy = 0.0, 0.0
    if prev_pan_center is not None:
        rdx = mid[0] - prev_pan_center[0]
        rdy = mid[1] - prev_pan_center[1]
        if math.hypot(rdx, rdy) > 0.003:
            dx = max(-0.15, min(0.15, rdx))
            dy = max(-0.15, min(0.15, rdy))
    return (round(zf, 4), mid, dist, (round(dx, 5), round(dy, 5)), mid)


def catmull_rom_spline_fast(
    pts: Sequence[Point2D],
    subdivisions: int = 4,
    alpha: float = 0.5,
) -> Optional[List[Point2D]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "catmull_rom_spline_rs")):
        return None
    in_pts = [(float(p[0]), float(p[1])) for p in pts]
    return list(_rs.catmull_rom_spline_rs(in_pts, int(subdivisions), float(alpha)))


def compute_calligraphy_widths_fast(
    pts: Sequence[Point2D],
    base_thickness: float = 4.0,
    min_ratio: float = 0.72,
    max_ratio: float = 1.18,
) -> List[float]:
    n = len(pts)
    base = max(1.0, min(48.0, float(base_thickness)))
    if n == 0:
        return []
    if n <= 2:
        return [base] * n
    if HAS_RUST_CORE and hasattr(_rs, "compute_calligraphy_widths_rs"):
        in_pts = [(float(p[0]), float(p[1])) for p in pts]
        return [float(w) for w in _rs.compute_calligraphy_widths_rs(in_pts, base, float(min_ratio), float(max_ratio))]
    lo = max(1.0, base * max(0.45, min(1.0, float(min_ratio))))
    hi = max(lo, base * max(1.0, min(1.55, float(max_ratio))))
    segs = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(n - 1)]
    med = max(1.5, sorted(segs)[len(segs) // 2])
    raw = []
    for i in range(n):
        step = segs[0] if i == 0 else (segs[-1] if i == n - 1 else 0.5 * (segs[i - 1] + segs[i]))
        sf = max(0.0, min(1.0, step / (med * 1.9)))
        w = hi - (hi - lo) * sf
        if i == 0 or i == n - 1:
            w = max(lo, w * 0.86)
        raw.append(w)
    fwd = list(raw)
    for i in range(1, n):
        fwd[i] = 0.65 * fwd[i - 1] + 0.35 * raw[i]
    out = list(fwd)
    for i in range(n - 2, -1, -1):
        out[i] = 0.65 * out[i + 1] + 0.35 * fwd[i]
    return out


def process_smart_ink_fast(
    pts: Sequence[Point2D],
    base_thickness: float = 4.0,
    deadzone_px: float = 1.75,
    rdp_epsilon: float = 1.1,
    corner_angle_deg: float = 38.0,
    subdivisions: int = 3,
) -> Optional[Tuple[List[Point2D], List[float]]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "process_smart_ink_rs")):
        return None
    in_pts = [(float(p[0]), float(p[1])) for p in pts]
    out_pts, out_widths = _rs.process_smart_ink_rs(
        in_pts,
        float(base_thickness),
        float(deadzone_px),
        float(rdp_epsilon),
        float(corner_angle_deg),
        int(subdivisions),
    )
    return ([(float(p[0]), float(p[1])) for p in out_pts], [float(w) for w in out_widths])


def interpolate_bridge_points_fast(
    p_before: Optional[Point2D],
    p_start: Point2D,
    p_end: Point2D,
    max_step_px: float = 10.0,
) -> Optional[List[Point2D]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "interpolate_bridge_points_rs")):
        return None
    pb = (float(p_before[0]), float(p_before[1])) if p_before is not None else None
    res = _rs.interpolate_bridge_points_rs(
        pb,
        (float(p_start[0]), float(p_start[1])),
        (float(p_end[0]), float(p_end[1])),
        float(max_step_px),
    )
    return [(float(p[0]), float(p[1])) for p in res]


def auto_balance_classroom_frame_fast(
    frame: np.ndarray,
    *,
    is_rgb: bool = False,
) -> Optional[Tuple[np.ndarray, str, float, bool]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "auto_balance_classroom_frame_rs")) or frame is None or frame.size == 0:
        return None
    contig = np.ascontiguousarray(frame, dtype=np.uint8)
    h, w = contig.shape[:2]
    ch = 1 if contig.ndim == 2 else int(contig.shape[2])
    raw_out, mode, gamma, enhanced = _rs.auto_balance_classroom_frame_rs(
        contig.tobytes(), int(w), int(h), int(ch), bool(is_rgb)
    )
    if not enhanced:
        return (frame, str(mode), float(gamma), False)
    out_arr = np.frombuffer(raw_out, dtype=np.uint8).reshape(contig.shape).copy()
    return (out_arr, str(mode), float(gamma), True)


def make_rust_model_downloader():
    if HAS_RUST_CORE and hasattr(_rs, "RustModelDownloader"):
        return _rs.RustModelDownloader()
    return None


def build_mirror_urls_fast(raw_url: str) -> Optional[List[str]]:
    if HAS_RUST_CORE and hasattr(_rs, "build_mirror_urls_rs"):
        return [str(u) for u in _rs.build_mirror_urls_rs(str(raw_url))]
    return None


def check_free_disk_space_fast(dir_path: str) -> Optional[int]:
    if HAS_RUST_CORE and hasattr(_rs, "check_free_disk_space_rs"):
        try:
            return int(_rs.check_free_disk_space_rs(str(dir_path)))
        except Exception:
            return None
    return None


def compute_sha256_file_fast(path: str) -> Optional[str]:
    if HAS_RUST_CORE and hasattr(_rs, "compute_sha256_file_rs"):
        try:
            return str(_rs.compute_sha256_file_rs(str(path)))
        except Exception:
            return None
    return None


def verify_gguf_header_fast(path: str) -> Optional[bool]:
    if HAS_RUST_CORE and hasattr(_rs, "verify_gguf_header_rs"):
        return bool(_rs.verify_gguf_header_rs(str(path)))
    return None


def rdp_simplify_fast(pts: Sequence[Point2D], epsilon: float) -> Optional[List[Point2D]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "rdp_simplify_rs")):
        return None
    in_pts = [(float(p[0]), float(p[1])) for p in pts]
    return list(_rs.rdp_simplify_rs(in_pts, float(epsilon)))


def resample_arc_length_fast(pts: Sequence[Point2D], n: int = 64) -> Optional[List[Point2D]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "resample_arc_length_rs")):
        return None
    in_pts = [(float(p[0]), float(p[1])) for p in pts]
    return list(_rs.resample_arc_length_rs(in_pts, int(n)))


def snap_geometric_shape_fast(
    pts: Sequence[Point2D],
    closed_gap_ratio: float = 0.18,
    confidence_gate: float = 0.78,
) -> Optional[Tuple[str, float, bool, List[Point2D]]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "snap_geometric_shape_rs")):
        return None
    in_pts = [(float(p[0]), float(p[1])) for p in pts]
    res = _rs.snap_geometric_shape_rs(
        in_pts, float(closed_gap_ratio), float(confidence_gate)
    )
    if res is None:
        return None
    shape_type, conf, is_closed, out_pts = res
    return str(shape_type), float(conf), bool(is_closed), list(out_pts)


def analyze_frame_luma_fast(
    frame: np.ndarray,
    *,
    is_rgb: bool = True,
    stride: int = 4,
) -> Optional[Tuple[float, float, float]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "analyze_frame_luma_rs")) or frame is None or frame.size == 0:
        return None
    contig = np.ascontiguousarray(frame, dtype=np.uint8)
    h, w = contig.shape[:2]
    ch = 1 if contig.ndim == 2 else int(contig.shape[2])
    return _rs.analyze_frame_luma_rs(contig.tobytes(), int(w), int(h), int(ch), bool(is_rgb), int(stride))


def apply_gamma_contrast_fast(
    frame: np.ndarray,
    *,
    gamma: float = 1.0,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> Optional[np.ndarray]:
    if not (HAS_RUST_CORE and hasattr(_rs, "apply_gamma_contrast_rs")) or frame is None or frame.size == 0:
        return None
    contig = np.ascontiguousarray(frame, dtype=np.uint8)
    raw_out = _rs.apply_gamma_contrast_rs(contig.tobytes(), float(gamma), float(alpha), float(beta))
    return np.frombuffer(raw_out, dtype=np.uint8).reshape(contig.shape).copy()


def compute_roi_crop_box_fast(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    pred_dx: float = 0.0,
    pred_dy: float = 0.0,
    expand_factor: float = 2.2,
    padding_ratio: float = 0.45,
    speed_norm_s: float = -1.0,
) -> List[float]:
    if HAS_RUST_CORE and hasattr(_rs, "compute_roi_crop_box_rs"):
        rx0, ry0, rw, rh = _rs.compute_roi_crop_box_rs(
            float(min_x),
            float(min_y),
            float(max_x),
            float(max_y),
            float(pred_dx),
            float(pred_dy),
            float(expand_factor),
            float(padding_ratio),
            float(speed_norm_s),
        )
        return [float(rx0), float(ry0), float(rw), float(rh)]
    bw = max(0.06, max_x - min_x)
    bh = max(0.06, max_y - min_y)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    pdx = max(-0.14, min(0.14, float(pred_dx)))
    pdy = max(-0.14, min(0.14, float(pred_dy)))
    speed = float(speed_norm_s) if speed_norm_s >= 0.0 else math.hypot(pdx, pdy) * 30.0
    speed_boost = max(0.0, min(1.0, (speed - 1.2) / 1.2)) * 0.6 if speed > 1.2 else 0.0
    base_expand = max(float(expand_factor), 1.0 + 2.0 * max(0.45, float(padding_ratio)))
    expand = min(3.2, base_expand + speed_boost)
    side = max(bw, bh) * expand
    pred_cx = max(0.0, min(1.0, cx + pdx * 0.85))
    pred_cy = max(0.0, min(1.0, cy + pdy * 0.85))
    rx0 = max(0.0, min(1.0, pred_cx - 0.5 * side))
    ry0 = max(0.0, min(1.0, pred_cy - 0.5 * side))
    return [rx0, ry0, max(0.0, min(1.0 - rx0, side)), max(0.0, min(1.0 - ry0, side))]


def make_kalman_predictor_2d(process_noise: float = 0.04, meas_noise: float = 0.0015):
    if HAS_RUST_CORE and hasattr(_rs, "RustKalmanVelocityPredictor2D"):
        return _rs.RustKalmanVelocityPredictor2D(float(process_noise), float(meas_noise))
    return None


def make_gesture_state_machine(
    *,
    min_hold_frames: int = 3,
    min_hold_sec: float = 0.135,
    grace_period_sec: float = 0.150,
    min_cutoff: float = 1.2,
    beta: float = 0.04,
    d_cutoff: float = 1.0,
    frame_w: int = 640,
    frame_h: int = 480,
    deadzone_px: float = 2.5,
    voting_window_size: int = 7,
    voting_min_votes: int = 3,
    pinch_enter_ratio: float = 0.28,
    pinch_exit_ratio: float = 0.42,
    palm_facing_min_z: float = 0.20,
    draw_min_cutoff: float = 1.5,
    draw_beta: float = 0.015,
    enable_velocity_prediction: bool = False,
    use_workspace_margin: bool = False,
    dpi_scale: float = 1.0,
):
    if HAS_RUST_CORE and hasattr(_rs, "RustGestureStateMachine"):
        return _rs.RustGestureStateMachine(
            int(min_hold_frames),
            float(min_hold_sec),
            float(grace_period_sec),
            float(min_cutoff),
            float(beta),
            float(d_cutoff),
            int(frame_w),
            int(frame_h),
            float(deadzone_px),
            int(voting_window_size),
            int(voting_min_votes),
            float(pinch_enter_ratio),
            float(pinch_exit_ratio),
            float(palm_facing_min_z),
            float(draw_min_cutoff),
            float(draw_beta),
            bool(enable_velocity_prediction),
            bool(use_workspace_margin),
            float(dpi_scale),
        )
    return None


def make_dual_hand_state_machine():
    if HAS_RUST_CORE and hasattr(_rs, "RustDualHandStateMachine"):
        return _rs.RustDualHandStateMachine()
    return None


def _py_perp_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    lsq = dx * dx + dy * dy
    if lsq < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / lsq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def hit_test_polyline_fast(
    px: float,
    py: float,
    pts: Sequence[Point2D],
    radius: float = 10.0,
) -> bool:
    if not pts:
        return False
    if HAS_RUST_CORE and hasattr(_rs, "hit_test_polyline_rs"):
        in_pts = [(float(p[0]), float(p[1])) for p in pts]
        return bool(_rs.hit_test_polyline_rs(float(px), float(py), in_pts, float(radius)))
    r = max(1.0, float(radius))
    if len(pts) == 1:
        return math.hypot(px - pts[0][0], py - pts[0][1]) <= r
    for i in range(len(pts) - 1):
        if _py_perp_dist(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) <= r:
            return True
    return False


def hit_test_objects_fast(
    px: float,
    py: float,
    objects: Sequence[Tuple[str, str, float, float, float, float, float, int, Sequence[Point2D]]],
    tolerance: float = 10.0,
) -> Optional[str]:
    """Hit-test Canvas objects in Rust (descending z_index) with automatic Python fallback."""
    if not objects:
        return None
    if HAS_RUST_CORE and hasattr(_rs, "hit_test_objects_rs"):
        payload = [
            (
                str(o[0]),
                str(o[1]),
                float(o[2]),
                float(o[3]),
                float(o[4]),
                float(o[5]),
                float(o[6]),
                int(o[7]),
                [(float(p[0]), float(p[1])) for p in o[8]],
            )
            for o in objects
        ]
        res = _rs.hit_test_objects_rs(float(px), float(py), payload, float(tolerance))
        return str(res) if res is not None else None

    tol = max(2.0, float(tolerance))
    ordered = sorted(enumerate(objects), key=lambda item: (int(item[1][7]), item[0]), reverse=True)
    for _, o in ordered:
        oid, otype, x, y, w, h, rot_deg, _, pts = o
        bw, bh = max(4.0, float(w)), max(4.0, float(h))
        cx, cy = x + 0.5 * bw, y + 0.5 * bh
        if abs(rot_deg) > 1e-4:
            rad = math.radians(-rot_deg)
            c, s = math.cos(rad), math.sin(rad)
            dx, dy = px - cx, py - cy
            lx, ly = cx + dx * c - dy * s, cy + dx * s + dy * c
        else:
            lx, ly = px, py
        if lx < x - tol or lx > x + bw + tol or ly < y - tol or ly > y + bh + tol:
            continue
        if otype in ("stroke", "shape") and pts:
            if hit_test_polyline_fast(lx, ly, pts, tol):
                return str(oid)
            if otype == "shape" and len(pts) >= 4:
                if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 12.0:
                    inside = False
                    j = len(pts) - 1
                    for i in range(len(pts)):
                        xi, yi = pts[i]
                        xj, yj = pts[j]
                        if ((yi > ly) != (yj > ly)) and (lx < (xj - xi) * (ly - yi) / ((yj - yi) + 1e-12) + xi):
                            inside = not inside
                        j = i
                    if inside:
                        return str(oid)
        else:
            return str(oid)
    return None


def marquee_select_objects_fast(
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    objects: Sequence[Tuple[str, float, float, float, float, float]],
) -> List[str]:
    """Select all objects intersecting marquee rectangle (Rust accelerated with Python fallback)."""
    if not objects:
        return []
    if HAS_RUST_CORE and hasattr(_rs, "marquee_select_objects_rs"):
        payload = [
            (str(o[0]), float(o[1]), float(o[2]), float(o[3]), float(o[4]), float(o[5]))
            for o in objects
        ]
        return list(_rs.marquee_select_objects_rs(float(rx), float(ry), float(rw), float(rh), payload))

    mx0, mx1 = min(rx, rx + rw), max(rx, rx + rw)
    my0, my1 = min(ry, ry + rh), max(ry, ry + rh)
    hits: List[str] = []
    for oid, x, y, w, h, rot_deg in objects:
        bw, bh = max(2.0, float(w)), max(2.0, float(h))
        if abs(rot_deg) < 1e-4:
            ox0, oy0, ox1, oy1 = x, y, x + bw, y + bh
        else:
            cx, cy = x + 0.5 * bw, y + 0.5 * bh
            rad = math.radians(rot_deg)
            c, s = math.cos(rad), math.sin(rad)
            corners = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
            wxs = [cx + (px - cx) * c - (py - cy) * s for px, py in corners]
            wys = [cy + (px - cx) * s + (py - cy) * c for px, py in corners]
            ox0, oy0, ox1, oy1 = min(wxs), min(wys), max(wxs), max(wys)
        if ox1 >= mx0 and ox0 <= mx1 and oy1 >= my0 and oy0 <= my1:
            hits.append(str(oid))
    return hits


# =============================================================================
# 2D QUADTREE SPATIAL INDEX (RustSpatialIndex + Pure-Python Quadtree Fallback)
# =============================================================================


class _PyQuadNode:
    __slots__ = ("min_x", "min_y", "max_x", "max_y", "depth", "items", "children")

    def __init__(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        depth: int,
    ) -> None:
        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y
        self.depth = depth
        self.items: List[str] = []
        self.children: Optional[Tuple["_PyQuadNode", "_PyQuadNode", "_PyQuadNode", "_PyQuadNode"]] = None

    def child_quadrant(self, x0: float, y0: float, x1: float, y1: float) -> Optional[int]:
        if x0 < self.min_x or x1 > self.max_x or y0 < self.min_y or y1 > self.max_y:
            return None
        mid_x = 0.5 * (self.min_x + self.max_x)
        mid_y = 0.5 * (self.min_y + self.max_y)
        if x1 <= mid_x:
            col = 0
        elif x0 >= mid_x:
            col = 1
        else:
            return None
        if y1 <= mid_y:
            row = 0
        elif y0 >= mid_y:
            row = 2
        else:
            return None
        return row + col


class PythonSpatialIndex:
    """Pure-Python 2D Quadtree fallback matching `RustSpatialIndex` API."""

    def __init__(
        self,
        min_x: float = -50000.0,
        min_y: float = -50000.0,
        max_x: float = 50000.0,
        max_y: float = 50000.0,
        max_items: int = 12,
        max_depth: int = 8,
    ) -> None:
        x0, x1 = (float(min_x), float(max_x)) if min_x <= max_x else (float(max_x), float(min_x))
        y0, y1 = (float(min_y), float(max_y)) if min_y <= max_y else (float(max_y), float(min_y))
        if abs(x1 - x0) < 1.0:
            x1 = x0 + 1000.0
        if abs(y1 - y0) < 1.0:
            y1 = y0 + 1000.0
        self._default_bounds = (x0, y0, x1, y1)
        self._max_items = max(2, int(max_items))
        self._max_depth = max(1, min(16, int(max_depth)))
        self._root = _PyQuadNode(x0, y0, x1, y1, 0)
        # id -> (min_x, min_y, max_x, max_y, z_index, order, node_ref)
        self._entries: Dict[str, Tuple[float, float, float, float, int, int, _PyQuadNode]] = {}
        self._next_order = 0

    def clear(self) -> None:
        x0, y0, x1, y1 = self._default_bounds
        self._root = _PyQuadNode(x0, y0, x1, y1, 0)
        self._entries.clear()
        self._next_order = 0

    def _split_node(self, node: _PyQuadNode) -> None:
        if node.children is not None or node.depth >= self._max_depth:
            return
        mid_x = 0.5 * (node.min_x + node.max_x)
        mid_y = 0.5 * (node.min_y + node.max_y)
        cd = node.depth + 1
        children = (
            _PyQuadNode(node.min_x, node.min_y, mid_x, mid_y, cd),
            _PyQuadNode(mid_x, node.min_y, node.max_x, mid_y, cd),
            _PyQuadNode(node.min_x, mid_y, mid_x, node.max_y, cd),
            _PyQuadNode(mid_x, mid_y, node.max_x, node.max_y, cd),
        )
        node.children = children
        old_items = node.items
        keep_here: List[str] = []
        for oid in old_items:
            rec = self._entries.get(oid)
            if rec is None:
                continue
            x0, y0, x1, y1, z, order, _ = rec
            q = node.child_quadrant(x0, y0, x1, y1)
            if q is not None:
                cnode = children[q]
                cnode.items.append(oid)
                self._entries[oid] = (x0, y0, x1, y1, z, order, cnode)
            else:
                keep_here.append(oid)
                self._entries[oid] = (x0, y0, x1, y1, z, order, node)
        node.items = keep_here

    def rebuild(self, items: Sequence[Tuple[str, float, float, float, float, int]]) -> None:
        rx0, ry0, rx1, ry1 = self._default_bounds
        for _, min_x, min_y, max_x, max_y, _ in items:
            x0, x1 = (float(min_x), float(max_x)) if min_x <= max_x else (float(max_x), float(min_x))
            y0, y1 = (float(min_y), float(max_y)) if min_y <= max_y else (float(max_y), float(min_y))
            if x0 < rx0:
                rx0 = x0 - 64.0
            if y0 < ry0:
                ry0 = y0 - 64.0
            if x1 > rx1:
                rx1 = x1 + 64.0
            if y1 > ry1:
                ry1 = y1 + 64.0
        self._root = _PyQuadNode(rx0, ry0, rx1, ry1, 0)
        self._entries.clear()
        self._next_order = 0
        for oid, min_x, min_y, max_x, max_y, z_index in items:
            self.upsert(str(oid), float(min_x), float(min_y), float(max_x), float(max_y), int(z_index))

    def upsert(
        self,
        id: str,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        z_index: int,
    ) -> None:
        oid = str(id)
        if oid in self._entries:
            self.remove(oid)
        x0, x1 = (float(min_x), float(max_x)) if min_x <= max_x else (float(max_x), float(min_x))
        y0, y1 = (float(min_y), float(max_y)) if min_y <= max_y else (float(max_y), float(min_y))
        z = int(z_index)
        order = self._next_order
        self._next_order += 1

        cur = self._root
        while cur.children is not None:
            q = cur.child_quadrant(x0, y0, x1, y1)
            if q is not None:
                cur = cur.children[q]
            else:
                break
        cur.items.append(oid)
        self._entries[oid] = (x0, y0, x1, y1, z, order, cur)
        if cur.children is None and len(cur.items) > self._max_items and cur.depth < self._max_depth:
            self._split_node(cur)

    def remove(self, id: str) -> bool:
        oid = str(id)
        rec = self._entries.pop(oid, None)
        if rec is None:
            return False
        node = rec[6]
        try:
            node.items.remove(oid)
        except ValueError:
            pass
        return True

    def _query_aabb(self, qx0: float, qy0: float, qx1: float, qy1: float) -> List[Tuple[int, int, str]]:
        if not self._entries:
            return []
        hits: List[Tuple[int, int, str]] = []
        stack: List[_PyQuadNode] = [self._root]
        while stack:
            node = stack.pop()
            for oid in node.items:
                rec = self._entries.get(oid)
                if rec is not None:
                    ex0, ey0, ex1, ey1, z, order, _ = rec
                    if ex1 >= qx0 and ex0 <= qx1 and ey1 >= qy0 and ey0 <= qy1:
                        hits.append((z, order, oid))
            if node.children is not None:
                for child in node.children:
                    if child.max_x >= qx0 and child.min_x <= qx1 and child.max_y >= qy0 and child.min_y <= qy1:
                        stack.append(child)
        return hits

    def query_point(self, px: float, py: float, tolerance: float = 10.0) -> List[str]:
        tol = max(0.0, float(tolerance))
        hits = self._query_aabb(float(px) - tol, float(py) - tol, float(px) + tol, float(py) + tol)
        hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in hits]

    def query_eraser_circle(self, cx: float, cy: float, radius: float = 32.0) -> List[str]:
        r = max(1.0, float(radius))
        r_sq = r * r
        cands = self._query_aabb(float(cx) - r, float(cy) - r, float(cx) + r, float(cy) + r)
        kept: List[Tuple[int, int, str]] = []
        for z, order, oid in cands:
            rec = self._entries.get(oid)
            if rec is None:
                continue
            ex0, ey0, ex1, ey1 = rec[0], rec[1], rec[2], rec[3]
            nx = max(ex0, min(float(cx), ex1))
            ny = max(ey0, min(float(cy), ey1))
            dx = float(cx) - nx
            dy = float(cy) - ny
            if dx * dx + dy * dy <= r_sq:
                kept.append((z, order, oid))
        kept.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in kept]

    def query_rect(self, rx: float, ry: float, rw: float, rh: float) -> List[str]:
        qx0 = min(float(rx), float(rx) + float(rw))
        qx1 = max(float(rx), float(rx) + float(rw))
        qy0 = min(float(ry), float(ry) + float(rh))
        qy1 = max(float(ry), float(ry) + float(rh))
        hits = self._query_aabb(qx0, qy0, qx1, qy1)
        hits.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in hits]

    def len(self) -> int:
        return len(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


def make_spatial_index(
    min_x: float = -50000.0,
    min_y: float = -50000.0,
    max_x: float = 50000.0,
    max_y: float = 50000.0,
    max_items: int = 12,
    max_depth: int = 8,
) -> Any:
    """Create native Rust 2D Quadtree (`RustSpatialIndex`) with pure-Python Quadtree fallback."""
    if HAS_RUST_CORE and hasattr(_rs, "RustSpatialIndex"):
        return _rs.RustSpatialIndex(
            float(min_x),
            float(min_y),
            float(max_x),
            float(max_y),
            int(max_items),
            int(max_depth),
        )
    return PythonSpatialIndex(
        float(min_x),
        float(min_y),
        float(max_x),
        float(max_y),
        int(max_items),
        int(max_depth),
    )


def _py_resize_sharpen_rgb(
    arr: np.ndarray,
    dst_w: int,
    dst_h: int,
    sharpen_amount: float,
) -> np.ndarray:
    """Pure NumPy/Pillow fallback for RGB24 resize + 3x3 Gaussian unsharp mask."""
    sh, sw = arr.shape[:2]
    if sw == dst_w and sh == dst_h:
        resized = arr.astype(np.float32, copy=True)
    else:
        try:
            from PIL import Image

            resample = Image.Resampling.BOX if (sw > dst_w * 2 or sh > dst_h * 2) else Image.Resampling.BILINEAR
            pil_out = Image.fromarray(arr, mode="RGB").resize((dst_w, dst_h), resample=resample)
            resized = np.asarray(pil_out, dtype=np.float32)
        except Exception:
            xs = np.clip((np.arange(dst_w, dtype=np.float32) + 0.5) * (sw / float(dst_w)) - 0.5, 0.0, max(0, sw - 1))
            ys = np.clip((np.arange(dst_h, dtype=np.float32) + 0.5) * (sh / float(dst_h)) - 0.5, 0.0, max(0, sh - 1))
            x0 = np.floor(xs).astype(np.int32)
            x1 = np.minimum(x0 + 1, sw - 1)
            wx = (xs - x0)[None, :, None]
            y0 = np.floor(ys).astype(np.int32)
            y1 = np.minimum(y0 + 1, sh - 1)
            wy = (ys - y0)[:, None, None]
            src_f = arr.astype(np.float32)
            top = src_f[y0][:, x0] * (1.0 - wx) + src_f[y0][:, x1] * wx
            bot = src_f[y1][:, x0] * (1.0 - wx) + src_f[y1][:, x1] * wx
            resized = top * (1.0 - wy) + bot * wy

    if sharpen_amount > 0.01:
        amt = max(0.0, min(3.0, float(sharpen_amount)))
        padded = np.pad(resized, ((1, 1), (1, 1), (0, 0)), mode="edge")
        blur = (
            padded[:-2, :-2]
            + 2.0 * padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + 2.0 * padded[1:-1, :-2]
            + 4.0 * padded[1:-1, 1:-1]
            + 2.0 * padded[1:-1, 2:]
            + padded[2:, :-2]
            + 2.0 * padded[2:, 1:-1]
            + padded[2:, 2:]
        ) * (1.0 / 16.0)
        resized = resized + amt * (resized - blur)
    return np.clip(np.rint(resized), 0.0, 255.0).astype(np.uint8)


def preprocess_image_resize_sharpen_fast(
    rgb_np_or_bytes: Union[np.ndarray, bytes, bytearray, memoryview],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    sharpen_amount: float = 0.35,
) -> Union[np.ndarray, bytes]:
    """
    Resize RGB24 image to `(dst_w, dst_h)` and apply 3x3 unsharp mask in native multi-threaded Rust
    (GIL released via `py.allow_threads` + `std::thread::scope`) with NumPy/Pillow fallback.

    Returns an `(dst_h, dst_w, 3)` `uint8` NumPy array when given a NumPy array,
    or raw RGB24 `bytes` of length `dst_w * dst_h * 3` when given bytes/buffer.
    """
    sw, sh = int(src_w), int(src_h)
    dw, dh = int(dst_w), int(dst_h)
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        raise ValueError("src_w, src_h, dst_w, and dst_h must all be > 0")
    amt = float(sharpen_amount)

    is_numpy = isinstance(rgb_np_or_bytes, np.ndarray)
    if is_numpy:
        arr = np.asarray(rgb_np_or_bytes, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] >= 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB uint8 ndarray, got shape {arr.shape}")
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        raw_bytes = arr.tobytes()
    else:
        raw_bytes = bytes(rgb_np_or_bytes)
        if len(raw_bytes) < sw * sh * 3:
            raise ValueError(f"rgb_bytes too short: need {sw * sh * 3}, got {len(raw_bytes)}")

    if HAS_RUST_CORE and hasattr(_rs, "preprocess_image_resize_sharpen_rs"):
        out_bytes = _rs.preprocess_image_resize_sharpen_rs(raw_bytes, sw, sh, dw, dh, amt)
        if is_numpy:
            return np.frombuffer(out_bytes, dtype=np.uint8).reshape((dh, dw, 3)).copy()
        return bytes(out_bytes)

    src_arr = np.frombuffer(raw_bytes[: sw * sh * 3], dtype=np.uint8).reshape((sh, sw, 3))
    out_arr = _py_resize_sharpen_rgb(src_arr, dw, dh, amt)
    if is_numpy:
        return out_arr
    return out_arr.tobytes()


# =============================================================================
# PHASE 2 RUST CORE BRIDGES (Vision Prep, 3D Geometry, Voice Router, Security)
# =============================================================================


def preprocess_camera_frame_fast(
    frame: np.ndarray,
    *,
    mirror_flip: bool = True,
    enable_clahe: bool = True,
    gamma: float = 0.0,
) -> Optional[Tuple[np.ndarray, str, float]]:
    if not (HAS_RUST_CORE and hasattr(_rs, "preprocess_camera_frame_rs")) or frame is None or frame.size == 0:
        return None
    contig = np.ascontiguousarray(frame, dtype=np.uint8)
    h, w = contig.shape[:2]
    ch = 1 if contig.ndim == 2 else int(contig.shape[2])
    raw_out, mode, eff_gamma = _rs.preprocess_camera_frame_rs(
        contig.tobytes(), int(w), int(h), int(ch), bool(mirror_flip), bool(enable_clahe), float(gamma)
    )
    arr = np.frombuffer(raw_out, dtype=np.uint8).reshape(contig.shape).copy()
    return (arr, str(mode), float(eff_gamma))


def compute_3d_hand_interaction_fast(
    left_lm: Optional[Sequence[Sequence[float]]] = None,
    right_lm: Optional[Sequence[Sequence[float]]] = None,
    prev_state_json: str = "{}",
    dt_sec: float = 0.016,
) -> Optional[str]:
    if not (HAS_RUST_CORE and hasattr(_rs, "compute_3d_hand_interaction_rs")):
        return None
    l_in = [[float(p[0]), float(p[1]), float(p[2])] for p in left_lm] if left_lm is not None else None
    r_in = [[float(p[0]), float(p[1]), float(p[2])] for p in right_lm] if right_lm is not None else None
    return str(_rs.compute_3d_hand_interaction_rs(l_in, r_in, str(prev_state_json), float(dt_sec)))


def make_geometry_3d_scene():
    if HAS_RUST_CORE and hasattr(_rs, "RustGeometry3DScene"):
        return _rs.RustGeometry3DScene()
    return None


def route_vietnamese_voice_fast(
    text: str,
    wake_triggered: bool = False,
    asr_confidence: float = 1.0,
) -> Optional[str]:
    if not (HAS_RUST_CORE and hasattr(_rs, "route_vietnamese_voice_rs")):
        return None
    return str(_rs.route_vietnamese_voice_rs(str(text), bool(wake_triggered), float(asr_confidence)))


def dpapi_encrypt_string_fast(secret: str) -> Optional[str]:
    if HAS_RUST_CORE and hasattr(_rs, "dpapi_encrypt_string_rs"):
        return str(_rs.dpapi_encrypt_string_rs(str(secret)))
    return None


def dpapi_decrypt_string_fast(token: str) -> Optional[str]:
    if HAS_RUST_CORE and hasattr(_rs, "dpapi_decrypt_string_rs"):
        return str(_rs.dpapi_decrypt_string_rs(str(token)))
    return None


def hash_pin_argon2id_fast(pin: str) -> Optional[str]:
    if HAS_RUST_CORE and hasattr(_rs, "hash_pin_argon2id_rs"):
        return str(_rs.hash_pin_argon2id_rs(str(pin)))
    return None


def verify_pin_argon2id_fast(pin: str, phc_hash: str) -> Optional[bool]:
    if HAS_RUST_CORE and hasattr(_rs, "verify_pin_argon2id_rs"):
        return bool(_rs.verify_pin_argon2id_rs(str(pin), str(phc_hash)))
    return None


def verify_file_sha256_streaming_fast(
    file_path: str,
    expected_sha256: str,
    delete_on_mismatch: bool = True,
) -> Optional[Tuple[bool, str]]:
    if HAS_RUST_CORE and hasattr(_rs, "verify_file_sha256_streaming_rs"):
        ok, actual = _rs.verify_file_sha256_streaming_rs(
            str(file_path), str(expected_sha256), bool(delete_on_mismatch)
        )
        return (bool(ok), str(actual))
    return None


def make_security_store(db_path: str):
    if HAS_RUST_CORE and hasattr(_rs, "RustSecurityStore"):
        return _rs.RustSecurityStore(str(db_path))
    return None
