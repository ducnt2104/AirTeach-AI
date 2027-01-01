#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AirTeach AI — 21-Joint Glowing Neon Hands & 2-Hand Vibrating Neon Strings
=========================================================================
Renders high-speed (100+ FPS), multi-pass soft-bloom Neon Hand skeletons with
glowing palm energy rings and state-driven interaction colors, plus 5 vibrating
fingertip-to-fingertip Neon Strings registered 1:1 to canvas coordinates via
`cv_engine.rust_bridge.map_landmarks_batch_to_canvas_fast`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)

from cv_engine.rust_bridge import map_landmarks_batch_to_canvas_fast
from src.ui.design_system import FSM_NEON_COLORS, resolve_fsm_neon_color

# Standard 21-landmark hand skeleton topology (23 bones)
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    # Index
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    # Middle
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    # Ring
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    # Pinky
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    # Palm metacarpal arch
    (5, 9),
    (9, 13),
    (13, 17),
)

WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9
FINGERTIP_INDICES: Tuple[int, ...] = (4, 8, 12, 16, 20)
_FINGERTIP_SET = frozenset(FINGERTIP_INDICES)
FINGERTIP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (4, 4),
    (8, 8),
    (12, 12),
    (16, 16),
    (20, 20),
)

# Harmonic neon hue per fingertip pair (Thumb -> Pinky)
STRING_PAIR_COLORS: Tuple[str, ...] = (
    "#FACC15",  # Thumb (4-4): Solar Gold
    "#00F5D4",  # Index (8-8): Electric Cyan
    "#38BDF8",  # Middle (12-12): Sky Neon
    "#C084FC",  # Ring (16-16): Violet Plasma
    "#FB7185",  # Pinky (20-20): Coral Rose
)

# Precomputed normalized harmonic wave envelopes for 100+ FPS zero-trig-per-vertex evaluation
_WAVE_SEGMENTS = 10
_WAVE_SAMPLES: Tuple[Tuple[float, float, float, float], ...] = tuple(
    (
        i / float(_WAVE_SEGMENTS),
        math.sin(math.pi * (i / float(_WAVE_SEGMENTS))),
        math.sin(2.0 * math.pi * (i / float(_WAVE_SEGMENTS))),
        math.sin(3.0 * math.pi * (i / float(_WAVE_SEGMENTS))),
    )
    for i in range(_WAVE_SEGMENTS + 1)
)


def _make_glow_sprite(
    color_hex: str,
    radius_px: int,
    *,
    core_radius_px: float,
    ring_outline: bool = False,
    soft_field: bool = False,
    palm_energy_ring: bool = False,
) -> QImage:
    """Pre-render an anti-aliased premultiplied ARGB32 glow sprite once per color."""
    dim = max(8, radius_px * 2 + 4)
    img = QImage(dim, dim, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    center = QPointF(dim * 0.5, dim * 0.5)
    base = QColor(color_hex)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)

    grad = QRadialGradient(center, float(radius_px))
    if soft_field:
        grad.setColorAt(0.0, QColor(base.red(), base.green(), base.blue(), 86))
        grad.setColorAt(0.55, QColor(base.red(), base.green(), base.blue(), 38))
        grad.setColorAt(1.0, QColor(base.red(), base.green(), base.blue(), 0))
    else:
        grad.setColorAt(0.0, QColor(base.red(), base.green(), base.blue(), 220))
        grad.setColorAt(0.50, QColor(base.red(), base.green(), base.blue(), 120))
        grad.setColorAt(1.0, QColor(base.red(), base.green(), base.blue(), 0))
    p.setBrush(grad)
    p.drawEllipse(center, float(radius_px), float(radius_px))

    if palm_energy_ring:
        ring_r = float(radius_px) / 1.55
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(base.red(), base.green(), base.blue(), 125), 4.0))
        p.drawEllipse(center, ring_r, ring_r)
        p.setPen(QPen(QColor(255, 255, 255, 220), 1.4))
        p.drawEllipse(center, ring_r, ring_r)

    if ring_outline:
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(base, 1.5))
        p.drawEllipse(center, float(radius_px) - 1.5, float(radius_px) - 1.5)

    if core_radius_px > 0.0:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(center, core_radius_px, core_radius_px)

    p.end()
    return img


def _extract_xyz_sequence(
    landmarks: Optional[Sequence[Any]],
) -> List[Tuple[float, float, float]]:
    """Normalize raw landmark tuples/lists/objects into `(x, y, z)` float tuples."""
    if not landmarks:
        return []
    result: List[Tuple[float, float, float]] = []
    for item in landmarks:
        if isinstance(item, (tuple, list)):
            x = float(item[0]) if len(item) > 0 else 0.0
            y = float(item[1]) if len(item) > 1 else 0.0
            z = float(item[2]) if len(item) > 2 else 0.0
        else:
            x = float(getattr(item, "x", 0.0))
            y = float(getattr(item, "y", 0.0))
            z = float(getattr(item, "z", 0.0))
        if not math.isfinite(x):
            x = 0.0
        if not math.isfinite(y):
            y = 0.0
        if not math.isfinite(z):
            z = 0.0
        result.append((x, y, z))
    return result


def map_hand_landmarks_to_canvas(
    landmarks: Optional[Sequence[Any]],
    *,
    cam_w: float = 640.0,
    cam_h: float = 480.0,
    view_w: float = 1280.0,
    view_h: float = 720.0,
    mirror: bool = True,
    dpi_scale: float = 1.0,
    normalized: bool = True,
) -> List[Tuple[float, float, float]]:
    """
    Map 21 hand landmarks into exact 1:1 canvas coordinates via Rust/NumPy
    `map_landmarks_batch_to_canvas_fast` when normalized, or return directly
    when coordinates are already in canvas pixel space.
    """
    pts = _extract_xyz_sequence(landmarks)
    if not pts:
        return []
    if not normalized:
        return pts
    return map_landmarks_batch_to_canvas_fast(
        pts,
        float(cam_w),
        float(cam_h),
        float(view_w),
        float(view_h),
        mirror=bool(mirror),
        dpi_scale=float(dpi_scale),
    )


class NeonHandRenderer:
    """
    Renders a 21-joint Neon Hand Skeleton with multi-pass soft bloom, glowing
    palm energy ring centered on `(WRIST, MIDDLE_MCP)`, and dynamic interaction
    state colors (Yellow pointer, Cyan draw, Purple 3D rotate/grab, Red erase).
    Uses cached glow sprites and batched `drawLines` for 100+ FPS throughput.
    """

    def __init__(self, *, glow_intensity: float = 1.0) -> None:
        self._glow_intensity = max(0.3, min(1.8, float(glow_intensity)))
        self._asset_cache: Dict[str, Dict[str, Any]] = {}

    def color_for_state(self, fsm_state: Optional[str]) -> str:
        """Return canonical hex neon color for the current hand state."""
        return resolve_fsm_neon_color(fsm_state)

    def _get_color_assets(self, color_hex: str) -> Dict[str, Any]:
        cached = self._asset_cache.get(color_hex)
        if cached is not None:
            return cached

        base = QColor(color_hex)
        # Use FlatCap so Qt's raster engine takes the 10x faster analytical line path
        # (circular joint sprites cleanly cap every bone endpoint).
        outer_pen = QPen(
            QColor(base.red(), base.green(), base.blue(), int(54 * self._glow_intensity)),
            9.0,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.FlatCap,
        )
        mid_pen = QPen(
            QColor(base.red(), base.green(), base.blue(), int(158 * self._glow_intensity)),
            4.2,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.FlatCap,
        )
        core_pen = QPen(
            QColor(
                min(255, int(base.red() * 0.22 + 255 * 0.78)),
                min(255, int(base.green() * 0.22 + 255 * 0.78)),
                min(255, int(base.blue() * 0.22 + 255 * 0.78)),
                248,
            ),
            1.7,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.FlatCap,
        )
        arc_pen = QPen(base, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap)

        assets = {
            "outer_pen": outer_pen,
            "mid_pen": mid_pen,
            "core_pen": core_pen,
            "arc_pen": arc_pen,
            "joint_sprite": _make_glow_sprite(color_hex, 6, core_radius_px=2.1),
            "tip_sprite": _make_glow_sprite(
                color_hex, 10, core_radius_px=3.0, ring_outline=True
            ),
            "palm_field_sprite": _make_glow_sprite(
                color_hex, 48, core_radius_px=0.0, soft_field=True, palm_energy_ring=True
            ),
        }
        self._asset_cache[color_hex] = assets
        return assets

    def render_hand(
        self,
        painter: QPainter,
        landmarks: Optional[Sequence[Any]],
        *,
        fsm_state: str = "POINTER",
        cam_size: Tuple[float, float] = (640.0, 480.0),
        view_size: Tuple[float, float] = (1280.0, 720.0),
        mirror: bool = True,
        dpi_scale: float = 1.0,
        normalized: bool = True,
        phase_sec: float = 0.0,
        pre_mapped: Optional[List[Tuple[float, float, float]]] = None,
    ) -> Dict[str, Any]:
        """
        Render a single 21-joint neon hand skeleton onto `painter`.
        Returns telemetry dict with color, drawn counts, palm ring geometry,
        and `mapped_points` for downstream reuse by `NeonStringsRenderer`.
        """
        mapped = (
            pre_mapped
            if pre_mapped is not None
            else map_hand_landmarks_to_canvas(
                landmarks,
                cam_w=cam_size[0],
                cam_h=cam_size[1],
                view_w=view_size[0],
                view_h=view_size[1],
                mirror=mirror,
                dpi_scale=dpi_scale,
                normalized=normalized,
            )
        )
        color_hex = self.color_for_state(fsm_state)
        if len(mapped) < 21:
            return {
                "drawn": False,
                "color_hex": color_hex,
                "joints_drawn": 0,
                "bones_drawn": 0,
                "palm_center": None,
                "palm_radius": 0.0,
                "mapped_points": [],
            }

        assets = self._get_color_assets(color_hex)

        # 1. Glowing Palm Energy Ring centered on (WRIST=0, MIDDLE_MCP=9)
        wx, wy, _ = mapped[WRIST_INDEX]
        mx, my, _ = mapped[MIDDLE_MCP_INDEX]
        palm_cx = 0.5 * (wx + mx)
        palm_cy = 0.5 * (wy + my)
        palm_span = math.hypot(mx - wx, my - wy)
        palm_r = max(14.0, min(68.0, palm_span * 0.44))

        field_r = palm_r * 1.55
        painter.drawImage(
            QRectF(palm_cx - field_r, palm_cy - field_r, field_r * 2.0, field_r * 2.0),
            assets["palm_field_sprite"],
        )

        # Rotating inner energy arcs inside palm ring
        arc_r = palm_r * 0.72
        arc_rect = QRectF(palm_cx - arc_r, palm_cy - arc_r, arc_r * 2.0, arc_r * 2.0)
        spin_deg = int((phase_sec * 120.0) % 360.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(assets["arc_pen"])
        painter.drawArc(arc_rect, spin_deg * 16, 110 * 16)
        painter.drawArc(arc_rect, (spin_deg + 180) * 16, 110 * 16)

        # 2. 21-Joint Skeleton Bones batched via QLineF array (fastest Qt draw call)
        lines = [
            QLineF(mapped[a][0], mapped[a][1], mapped[b][0], mapped[b][1])
            for a, b in HAND_CONNECTIONS
        ]
        painter.setPen(assets["outer_pen"])
        painter.drawLines(lines)
        painter.setPen(assets["mid_pen"])
        painter.drawLines(lines)
        painter.setPen(assets["core_pen"])
        painter.drawLines(lines)

        # 3. 21 Glowing Joint Sprites + Fingertip Halo Rings (SIMD sprite blit)
        joint_sprite: QImage = assets["joint_sprite"]
        tip_sprite: QImage = assets["tip_sprite"]
        j_half = joint_sprite.width() * 0.5
        t_half = tip_sprite.width() * 0.5

        for idx in range(21):
            jx, jy, _ = mapped[idx]
            if idx in _FINGERTIP_SET:
                painter.drawImage(QPointF(jx - t_half, jy - t_half), tip_sprite)
            else:
                painter.drawImage(QPointF(jx - j_half, jy - j_half), joint_sprite)

        return {
            "drawn": True,
            "color_hex": color_hex,
            "joints_drawn": 21,
            "bones_drawn": len(HAND_CONNECTIONS),
            "palm_center": (palm_cx, palm_cy),
            "palm_radius": palm_r,
            "mapped_points": mapped,
        }


class NeonStringsRenderer:
    """
    Renders 5 glowing multi-layer vibrating Neon Strings connecting all
    5 fingertip pairs `(4-4, 8-8, 12-12, 16-16, 20-20)` between Left and Right
    hands with exact 1:1 registration via `map_landmarks_batch_to_canvas_fast`.
    """

    def __init__(self, *, pair_colors: Sequence[str] = STRING_PAIR_COLORS) -> None:
        self._pair_colors: Tuple[str, ...] = tuple(pair_colors)
        self._asset_cache: Dict[str, Dict[str, Any]] = {}

    def _get_string_assets(self, color_hex: str) -> Dict[str, Any]:
        cached = self._asset_cache.get(color_hex)
        if cached is not None:
            return cached
        c = QColor(color_hex)
        assets = {
            "outer": QPen(
                QColor(c.red(), c.green(), c.blue(), 52),
                8.2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.FlatCap,
                Qt.PenJoinStyle.BevelJoin,
            ),
            "mid": QPen(
                QColor(c.red(), c.green(), c.blue(), 158),
                3.6,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.FlatCap,
                Qt.PenJoinStyle.BevelJoin,
            ),
            "harmonic": QPen(
                QColor(c.red(), c.green(), c.blue(), 112),
                1.5,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.FlatCap,
                Qt.PenJoinStyle.BevelJoin,
            ),
            "core": QPen(
                QColor(255, 255, 255, 248),
                1.4,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.FlatCap,
                Qt.PenJoinStyle.BevelJoin,
            ),
            "spark_sprite": _make_glow_sprite(color_hex, 9, core_radius_px=3.0),
        }
        self._asset_cache[color_hex] = assets
        return assets

    def compute_string_curves(
        self,
        left_landmarks: Optional[Sequence[Any]],
        right_landmarks: Optional[Sequence[Any]],
        *,
        cam_size: Tuple[float, float] = (640.0, 480.0),
        view_size: Tuple[float, float] = (1280.0, 720.0),
        mirror: bool = True,
        dpi_scale: float = 1.0,
        normalized: bool = True,
        phase_sec: float = 0.0,
        left_mapped: Optional[List[Tuple[float, float, float]]] = None,
        right_mapped: Optional[List[Tuple[float, float, float]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Compute exact canvas-space vibrating harmonic waveforms for all 5 fingertip pairs.
        Endpoints at `t=0` and `t=1` remain locked 1:1 to the mapped fingertips.
        """
        lm_left = (
            left_mapped
            if left_mapped is not None
            else map_hand_landmarks_to_canvas(
                left_landmarks,
                cam_w=cam_size[0],
                cam_h=cam_size[1],
                view_w=view_size[0],
                view_h=view_size[1],
                mirror=mirror,
                dpi_scale=dpi_scale,
                normalized=normalized,
            )
        )
        lm_right = (
            right_mapped
            if right_mapped is not None
            else map_hand_landmarks_to_canvas(
                right_landmarks,
                cam_w=cam_size[0],
                cam_h=cam_size[1],
                view_w=view_size[0],
                view_h=view_size[1],
                mirror=mirror,
                dpi_scale=dpi_scale,
                normalized=normalized,
            )
        )
        if len(lm_left) < 21 or len(lm_right) < 21:
            return []

        curves: List[Dict[str, Any]] = []
        for pair_idx, (l_idx, r_idx) in enumerate(FINGERTIP_PAIRS):
            lx, ly, _ = lm_left[l_idx]
            rx, ry, _ = lm_right[r_idx]
            dx = rx - lx
            dy = ry - ly
            span = math.hypot(dx, dy)
            if span > 1e-3:
                nx = -dy / span
                ny = dx / span
            else:
                nx, ny = 0.0, -1.0

            freq_mult = 5.0 + pair_idx * 1.15
            max_amp = min(22.0, max(4.0, span * 0.055))
            wave1 = math.sin(phase_sec * freq_mult + pair_idx * 0.9) * max_amp
            wave2 = math.cos(phase_sec * (freq_mult * 1.65) + pair_idx * 1.7) * (max_amp * 0.45)
            wave3 = math.sin(phase_sec * (freq_mult * 2.2) + pair_idx * 2.3) * (max_amp * 0.22)

            primary_pts: List[Tuple[float, float]] = []
            secondary_pts: List[Tuple[float, float]] = []
            for t, env1, env2, env3 in _WAVE_SAMPLES:
                bx = lx + dx * t
                by = ly + dy * t
                disp_primary = env1 * wave1 + env2 * wave2
                disp_secondary = -env1 * (wave1 * 0.65) + env3 * wave3
                primary_pts.append((bx + nx * disp_primary, by + ny * disp_primary))
                secondary_pts.append((bx + nx * disp_secondary, by + ny * disp_secondary))

            color_hex = self._pair_colors[pair_idx % len(self._pair_colors)]
            curves.append(
                {
                    "pair": (l_idx, r_idx),
                    "color_hex": color_hex,
                    "start": (lx, ly),
                    "end": (rx, ry),
                    "span_px": span,
                    "primary_points": primary_pts,
                    "secondary_points": secondary_pts,
                }
            )
        return curves

    def render_strings(
        self,
        painter: QPainter,
        left_landmarks: Optional[Sequence[Any]],
        right_landmarks: Optional[Sequence[Any]],
        *,
        cam_size: Tuple[float, float] = (640.0, 480.0),
        view_size: Tuple[float, float] = (1280.0, 720.0),
        mirror: bool = True,
        dpi_scale: float = 1.0,
        normalized: bool = True,
        phase_sec: float = 0.0,
        color_override: Optional[str] = None,
        left_mapped: Optional[List[Tuple[float, float, float]]] = None,
        right_mapped: Optional[List[Tuple[float, float, float]]] = None,
    ) -> Dict[str, Any]:
        """Render all 5 vibrating Neon Strings between Left and Right fingertips."""
        curves = self.compute_string_curves(
            left_landmarks,
            right_landmarks,
            cam_size=cam_size,
            view_size=view_size,
            mirror=mirror,
            dpi_scale=dpi_scale,
            normalized=normalized,
            phase_sec=phase_sec,
            left_mapped=left_mapped,
            right_mapped=right_mapped,
        )
        if not curves:
            return {
                "pairs_drawn": 0,
                "pair_indices": [],
                "endpoints": [],
            }

        painter.setBrush(Qt.BrushStyle.NoBrush)
        pair_indices: List[Tuple[int, int]] = []
        endpoints: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

        for curve in curves:
            color_hex = color_override or str(curve["color_hex"])
            assets = self._get_string_assets(color_hex)

            primary_poly = QPolygonF(
                [QPointF(px, py) for px, py in curve["primary_points"]]
            )
            secondary_poly = QPolygonF(
                [QPointF(sx, sy) for sx, sy in curve["secondary_points"]]
            )

            # Fast polyline multi-layer vibrating neon passes
            painter.setPen(assets["outer"])
            painter.drawPolyline(primary_poly)
            painter.setPen(assets["harmonic"])
            painter.drawPolyline(secondary_poly)
            painter.setPen(assets["mid"])
            painter.drawPolyline(primary_poly)
            painter.setPen(assets["core"])
            painter.drawPolyline(primary_poly)

            # Cached glowing anchor spark blits at both fingertips
            spark: QImage = assets["spark_sprite"]
            half = spark.width() * 0.5
            sx0, sy0 = curve["start"]
            ex0, ey0 = curve["end"]
            painter.drawImage(QPointF(sx0 - half, sy0 - half), spark)
            painter.drawImage(QPointF(ex0 - half, ey0 - half), spark)

            pair_indices.append(curve["pair"])
            endpoints.append((curve["start"], curve["end"]))

        return {
            "pairs_drawn": len(curves),
            "pair_indices": pair_indices,
            "endpoints": endpoints,
        }


__all__ = [
    "HAND_CONNECTIONS",
    "WRIST_INDEX",
    "MIDDLE_MCP_INDEX",
    "FINGERTIP_INDICES",
    "FINGERTIP_PAIRS",
    "STRING_PAIR_COLORS",
    "FSM_NEON_COLORS",
    "map_hand_landmarks_to_canvas",
    "NeonHandRenderer",
    "NeonStringsRenderer",
]
