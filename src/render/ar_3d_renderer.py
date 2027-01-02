#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AirTeach AI — 60+ FPS AR 3D Textbook Geometry Viewport
======================================================
Hybrid GPU-accelerated (`QOpenGLWidget` + `ModernGL`) and fast hardware-independent
(`QPainter`) 3D AR classroom renderer connected directly to
`airteach_core_rs.RustGeometry3DScene` (with a full mathematical parity adapter
when the native class is not yet compiled).

Renders live camera background with soothing chalkboard tint, solid visible
edges vs dashed hidden edges (Vietnamese THPT textbook standard), translucent
cutting planes, vivid cross-section polygons & sphere intersection circles,
haloed billboard vertex labels, 21-joint Neon Hands, and 2-hand Neon Strings.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QLineF, QMetaMethod, QPointF, QRectF, QThread, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from cv_engine.rust_bridge import compute_camera_viewport_rect_fast
from src.render.neon_hand_fx import NeonHandRenderer, NeonStringsRenderer
from src.ui.design_system import (
    COLORS,
    make_vietnamese_font,
    resolve_cross_section_style,
)

_LOGGER = logging.getLogger("airteach.render.ar_3d")

try:
    from PySide6.QtOpenGLWidgets import QOpenGLWidget

    HAS_QT_OPENGL = True
except Exception as exc:
    QOpenGLWidget = None  # type: ignore[assignment,misc]
    HAS_QT_OPENGL = False
    _LOGGER.info("QtOpenGLWidgets unavailable, using fast QPainter backend: %s", exc)

try:
    import moderngl

    HAS_MODERNGL = True
except Exception as exc:
    moderngl = None  # type: ignore[assignment]
    HAS_MODERNGL = False
    _LOGGER.info("ModernGL unavailable, using fast QPainter backend: %s", exc)


SOLID_ORDER: Tuple[str, ...] = (
    "PYRAMID_SABCD",
    "PYRAMID_SABC",
    "BOX",
    "CUBE",
    "PRISM_ABC",
    "CYLINDER",
    "CONE",
    "SPHERE",
)

SOLID_LABELS_VI: Dict[str, str] = {
    "PYRAMID_SABCD": "Hình chóp S.ABCD",
    "PYRAMID_SABC": "Hình chóp S.ABC",
    "BOX": "Hình hộp ABCD.A'B'C'D'",
    "CUBE": "Hình lập phương ABCD.A'B'C'D'",
    "PRISM_ABC": "Hình lăng trụ ABC.A'B'C'",
    "CYLINDER": "Hình trụ tròn xoay",
    "CONE": "Hình nón tròn xoay",
    "SPHERE": "Mặt cầu không gian (S)",
}


def _normalize_rgba_tuple(raw_rgba: Sequence[float]) -> Tuple[int, int, int, int]:
    """Normalize either [0..255] or [0.0..1.0] RGBA sequence to clamped 0..255 ints."""
    vals = [float(v) for v in raw_rgba]
    while len(vals) < 4:
        vals.append(142.0 if len(vals) == 3 else 255.0)
    if max(vals[:3]) <= 1.0 and vals[3] <= 1.0:
        vals = [v * 255.0 for v in vals]
    return (
        max(0, min(255, int(round(vals[0])))),
        max(0, min(255, int(round(vals[1])))),
        max(0, min(255, int(round(vals[2])))),
        max(0, min(255, int(round(vals[3])))),
    )


def _normalize_vec3(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return v / norm


def _orthonormal_basis_for_normal(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = _normalize_vec3(normal)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n[0]) < 0.85 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u = _normalize_vec3(np.cross(ref, n))
    v = _normalize_vec3(np.cross(n, u))
    return u, v


class _PythonGeometry3DScene:
    """
    Pure-Python NumPy parity adapter mirroring `airteach_core_rs.RustGeometry3DScene`
    exact JSON snapshot schema and command API when the native Rust class is not
    yet built into `airteach_core_rs`.
    """

    def __init__(self) -> None:
        self.solid_kind: str = "PYRAMID_SABCD"
        self.camera_yaw_deg: float = 34.0
        self.camera_pitch_deg: float = 22.0
        self.camera_zoom: float = 1.0
        self.auto_yaw_speed: float = 0.0
        self.auto_pitch_speed: float = 0.0

        self._vertices: Dict[str, np.ndarray] = {}
        self._special_labels: set[str] = set()
        self._faces: List[List[str]] = []
        self._solid_edges: List[Tuple[str, str]] = []
        self._extra_edges: List[Tuple[str, str, str]] = []  # (a, b, kind)

        # Cutting planes: name -> {"normal": np.ndarray, "d": float, "center": np.ndarray, "half_size": float}
        self._planes: Dict[str, Dict[str, Any]] = {}
        self._cross_section_visible: bool = True
        self._cross_section_color_key: str = "yellow"
        self._cross_section_rgba: Tuple[int, int, int, int] = (250, 204, 21, 142)

        # Dynamic sphere overlay (also active when solid_kind == "SPHERE")
        self._sphere_active: bool = False
        self._sphere_center: np.ndarray = np.array([0.0, 0.1, 0.0], dtype=np.float64)
        self._sphere_radius: float = 1.15

        self.set_solid("PYRAMID_SABCD")

    def _clear_constructions(self) -> None:
        self._special_labels.clear()
        self._extra_edges.clear()
        self._planes.clear()

    def set_solid(self, kind: str) -> str:
        norm = str(kind or "PYRAMID_SABCD").strip().upper()
        aliases = {
            "PYRAMID": "PYRAMID_SABCD",
            "CHOP_SABCD": "PYRAMID_SABCD",
            "CHOP_SABC": "PYRAMID_SABC",
            "TETRAHEDRON": "PYRAMID_SABC",
            "PRISM": "PRISM_ABC",
            "RECTANGULAR_PRISM": "BOX",
        }
        norm = aliases.get(norm, norm)
        if norm not in SOLID_LABELS_VI:
            raise ValueError(f"Unsupported solid kind: {kind!r}")

        self.solid_kind = norm
        self._clear_constructions()
        self._vertices = {}
        self._faces = []
        self._solid_edges = []
        self._sphere_active = norm == "SPHERE"
        self._sphere_center = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._sphere_radius = 1.25

        if norm == "PYRAMID_SABCD":
            y0 = -0.82
            self._vertices = {
                "A": np.array([-1.10, y0, -0.95], dtype=np.float64),
                "B": np.array([1.10, y0, -0.95], dtype=np.float64),
                "C": np.array([1.10, y0, 0.95], dtype=np.float64),
                "D": np.array([-1.10, y0, 0.95], dtype=np.float64),
                "S": np.array([0.0, 1.38, 0.0], dtype=np.float64),
            }
            self._faces = [
                ["A", "B", "C", "D"],
                ["S", "A", "B"],
                ["S", "B", "C"],
                ["S", "C", "D"],
                ["S", "D", "A"],
            ]
        elif norm == "PYRAMID_SABC":
            y0 = -0.82
            self._vertices = {
                "A": np.array([-1.15, y0, 0.78], dtype=np.float64),
                "B": np.array([1.15, y0, 0.78], dtype=np.float64),
                "C": np.array([0.0, y0, -1.12], dtype=np.float64),
                "S": np.array([0.0, 1.38, 0.0], dtype=np.float64),
            }
            self._faces = [
                ["A", "B", "C"],
                ["S", "A", "B"],
                ["S", "B", "C"],
                ["S", "C", "A"],
            ]
        elif norm in ("BOX", "CUBE"):
            hx, hy, hz = (0.95, 0.95, 0.95) if norm == "CUBE" else (1.18, 0.86, 0.90)
            self._vertices = {
                "A": np.array([-hx, -hy, -hz], dtype=np.float64),
                "B": np.array([hx, -hy, -hz], dtype=np.float64),
                "C": np.array([hx, -hy, hz], dtype=np.float64),
                "D": np.array([-hx, -hy, hz], dtype=np.float64),
                "A'": np.array([-hx, hy, -hz], dtype=np.float64),
                "B'": np.array([hx, hy, -hz], dtype=np.float64),
                "C'": np.array([hx, hy, hz], dtype=np.float64),
                "D'": np.array([-hx, hy, hz], dtype=np.float64),
            }
            self._faces = [
                ["A", "B", "C", "D"],
                ["A'", "B'", "C'", "D'"],
                ["A", "B", "B'", "A'"],
                ["B", "C", "C'", "B'"],
                ["C", "D", "D'", "C'"],
                ["D", "A", "A'", "D'"],
            ]
        elif norm == "PRISM_ABC":
            hy = 0.95
            self._vertices = {
                "A": np.array([-1.08, -hy, 0.72], dtype=np.float64),
                "B": np.array([1.08, -hy, 0.72], dtype=np.float64),
                "C": np.array([0.0, -hy, -1.04], dtype=np.float64),
                "A'": np.array([-1.08, hy, 0.72], dtype=np.float64),
                "B'": np.array([1.08, hy, 0.72], dtype=np.float64),
                "C'": np.array([0.0, hy, -1.04], dtype=np.float64),
            }
            self._faces = [
                ["A", "B", "C"],
                ["A'", "B'", "C'"],
                ["A", "B", "B'", "A'"],
                ["B", "C", "C'", "B'"],
                ["C", "A", "A'", "C'"],
            ]
        elif norm == "CYLINDER":
            self._vertices = {
                "O": np.array([0.0, -0.95, 0.0], dtype=np.float64),
                "O'": np.array([0.0, 0.95, 0.0], dtype=np.float64),
            }
        elif norm == "CONE":
            self._vertices = {
                "O": np.array([0.0, -0.92, 0.0], dtype=np.float64),
                "S": np.array([0.0, 1.32, 0.0], dtype=np.float64),
            }
        elif norm == "SPHERE":
            self._vertices = {
                "I": np.array([0.0, 0.0, 0.0], dtype=np.float64),
            }

        edge_set = set()
        for face in self._faces:
            n = len(face)
            for idx in range(n):
                a, b = face[idx], face[(idx + 1) % n]
                key = tuple(sorted((a, b)))
                if key not in edge_set:
                    edge_set.add(key)
                    self._solid_edges.append((a, b))

        return self.solid_kind

    def cycle_solid(self) -> str:
        idx = SOLID_ORDER.index(self.solid_kind) if self.solid_kind in SOLID_ORDER else 0
        nxt = SOLID_ORDER[(idx + 1) % len(SOLID_ORDER)]
        return self.set_solid(nxt)

    def add_sphere(self, radius: float = 1.15) -> None:
        self._sphere_active = True
        self._sphere_radius = max(0.25, min(2.4, float(radius)))

    def remove_sphere(self) -> None:
        self._sphere_active = False

    def scale_sphere(self, factor: float) -> None:
        self._sphere_active = True
        self._sphere_radius = max(0.25, min(2.4, self._sphere_radius * float(factor)))

    def move_sphere(self, direction: str, steps: int = 1) -> None:
        self._sphere_active = True
        step_size = 0.25 * max(1, int(steps))
        d = str(direction).strip().upper()
        deltas = {
            "LEFT": np.array([-step_size, 0.0, 0.0]),
            "RIGHT": np.array([step_size, 0.0, 0.0]),
            "UP": np.array([0.0, step_size, 0.0]),
            "DOWN": np.array([0.0, -step_size, 0.0]),
        }
        delta = deltas.get(d, np.zeros(3))
        self._sphere_center = self._sphere_center + delta

    def add_midpoint(self, name: str, p1: str, p2: str) -> Tuple[float, float, float]:
        return self.add_ratio_point(name, p1, p2, 0.5)

    def add_ratio_point(
        self, name: str, p1: str, p2: str, ratio: float
    ) -> Tuple[float, float, float]:
        k1, k2 = p1.strip(), p2.strip()
        if k1 not in self._vertices or k2 not in self._vertices:
            raise ValueError(f"Unknown vertex in ratio point: {p1!r}, {p2!r}")
        r = float(ratio)
        pt = self._vertices[k1] * (1.0 - r) + self._vertices[k2] * r
        label = name.strip()
        self._vertices[label] = pt
        self._special_labels.add(label)
        return (float(pt[0]), float(pt[1]), float(pt[2]))

    def add_centroid(
        self, name: str, p1: str, p2: str, p3: str
    ) -> Tuple[float, float, float]:
        for k in (p1, p2, p3):
            if k.strip() not in self._vertices:
                raise ValueError(f"Unknown vertex in centroid: {k!r}")
        pt = (
            self._vertices[p1.strip()]
            + self._vertices[p2.strip()]
            + self._vertices[p3.strip()]
        ) / 3.0
        label = name.strip()
        self._vertices[label] = pt
        self._special_labels.add(label)
        return (float(pt[0]), float(pt[1]), float(pt[2]))

    def connect_segment(self, p1: str, p2: str) -> bool:
        k1, k2 = p1.strip(), p2.strip()
        if k1 not in self._vertices or k2 not in self._vertices:
            return False
        self._extra_edges.append((k1, k2, "segment"))
        return True

    def add_infinite_line(self, p1: str, p2: str) -> bool:
        k1, k2 = p1.strip(), p2.strip()
        if k1 not in self._vertices or k2 not in self._vertices:
            return False
        self._extra_edges.append((k1, k2, "line"))
        return True

    def extend_edge(self, p1: str, p2: str, factor: float = 1.65) -> bool:
        k1, k2 = p1.strip(), p2.strip()
        if k1 not in self._vertices or k2 not in self._vertices:
            return False
        v1 = self._vertices[k1]
        v2 = self._vertices[k2]
        ext_label = f"{k2}*"
        self._vertices[ext_label] = v1 + (v2 - v1) * max(1.1, float(factor))
        self._special_labels.add(ext_label)
        self._extra_edges.append((k2, ext_label, "extension"))
        return True

    def remove_element(self, target: str) -> bool:
        t = target.strip()
        if t in self._planes:
            del self._planes[t]
            return True
        if t in self._special_labels and t in self._vertices:
            del self._vertices[t]
            self._special_labels.discard(t)
            self._extra_edges = [e for e in self._extra_edges if e[0] != t and e[1] != t]
            return True
        before = len(self._extra_edges)
        self._extra_edges = [
            e for e in self._extra_edges if f"{e[0]}{e[1]}" != t and f"{e[1]}{e[0]}" != t
        ]
        return len(self._extra_edges) < before

    def add_default_plane(self, name: str = "P") -> None:
        normal = _normalize_vec3(np.array([0.14, 0.96, 0.24], dtype=np.float64))
        center = np.array([0.0, 0.12, 0.0], dtype=np.float64)
        d = -float(np.dot(normal, center))
        self._planes[name.strip() or "P"] = {
            "normal": normal,
            "d": d,
            "center": center,
            "half_size": 1.65,
        }

    def set_plane_from_points(self, name: str, p1: str, p2: str, p3: str) -> bool:
        keys = [p1.strip(), p2.strip(), p3.strip()]
        if any(k not in self._vertices for k in keys):
            return False
        a, b, c = self._vertices[keys[0]], self._vertices[keys[1]], self._vertices[keys[2]]
        cross = np.cross(b - a, c - a)
        if float(np.linalg.norm(cross)) < 1e-6:
            return False
        normal = _normalize_vec3(cross)
        center = (a + b + c) / 3.0
        d = -float(np.dot(normal, a))
        self._planes[name.strip() or f"{keys[0]}{keys[1]}{keys[2]}"] = {
            "normal": normal,
            "d": d,
            "center": center,
            "half_size": 1.75,
        }
        return True

    def remove_plane(self, name: str) -> bool:
        key = name.strip()
        if key in self._planes:
            del self._planes[key]
            return True
        return False

    def translate_plane(self, name: str, direction: str, step: float = 0.22) -> bool:
        key = name.strip() or "P"
        plane = self._planes.get(key)
        if plane is None:
            return False
        s = float(step)
        d = str(direction).strip().upper()
        deltas = {
            "UP": np.array([0.0, s, 0.0]),
            "DOWN": np.array([0.0, -s, 0.0]),
            "LEFT": np.array([-s, 0.0, 0.0]),
            "RIGHT": np.array([s, 0.0, 0.0]),
        }
        delta = deltas.get(d, np.zeros(3))
        plane["center"] = plane["center"] + delta
        plane["d"] = -float(np.dot(plane["normal"], plane["center"]))
        return True

    def tilt_plane(self, name: str, pitch_deg: float = 14.0, roll_deg: float = 0.0) -> bool:
        key = name.strip() or "P"
        plane = self._planes.get(key)
        if plane is None:
            return False
        p_rad = math.radians(float(pitch_deg))
        r_rad = math.radians(float(roll_deg))
        rx = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(p_rad), -math.sin(p_rad)],
                [0.0, math.sin(p_rad), math.cos(p_rad)],
            ]
        )
        rz = np.array(
            [
                [math.cos(r_rad), -math.sin(r_rad), 0.0],
                [math.sin(r_rad), math.cos(r_rad), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        new_n = _normalize_vec3((rz @ rx) @ plane["normal"])
        plane["normal"] = new_n
        plane["d"] = -float(np.dot(new_n, plane["center"]))
        return True

    def set_cross_section_visible(self, visible: bool) -> None:
        self._cross_section_visible = bool(visible)

    def set_cross_section_color(self, color: str) -> None:
        style = resolve_cross_section_style(color)
        self._cross_section_color_key = str(style["key"])
        rgba = style["rgba"]
        self._cross_section_rgba = _normalize_rgba_tuple(rgba)  # type: ignore[arg-type]
        self._cross_section_visible = True

    def rotate_camera(self, dyaw_deg: float, dpitch_deg: float) -> None:
        self.camera_yaw_deg = (self.camera_yaw_deg + float(dyaw_deg)) % 360.0
        self.camera_pitch_deg = max(-82.0, min(82.0, self.camera_pitch_deg + float(dpitch_deg)))

    def set_auto_rotate(self, yaw_speed: float, pitch_speed: float = 0.0) -> None:
        self.auto_yaw_speed = float(yaw_speed)
        self.auto_pitch_speed = float(pitch_speed)

    def stop_motion(self) -> None:
        self.auto_yaw_speed = 0.0
        self.auto_pitch_speed = 0.0

    def zoom_camera(self, factor: float) -> None:
        self.camera_zoom = max(0.45, min(2.8, self.camera_zoom * float(factor)))

    def step_animation(self, dt_sec: float) -> None:
        if abs(self.auto_yaw_speed) > 1e-4 or abs(self.auto_pitch_speed) > 1e-4:
            self.rotate_camera(self.auto_yaw_speed * dt_sec, self.auto_pitch_speed * dt_sec)

    def _camera_basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        yaw = math.radians(self.camera_yaw_deg)
        pitch = math.radians(self.camera_pitch_deg)
        dist = 5.6 / max(0.45, self.camera_zoom)
        eye = np.array(
            [
                dist * math.cos(pitch) * math.sin(yaw),
                dist * math.sin(pitch),
                dist * math.cos(pitch) * math.cos(yaw),
            ],
            dtype=np.float64,
        )
        forward = _normalize_vec3(-eye)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = _normalize_vec3(np.cross(forward, world_up))
        up = _normalize_vec3(np.cross(right, forward))
        return eye, right, up, forward

    def _project_points(
        self,
        pts3d: np.ndarray,
        view_w: float,
        view_h: float,
        eye: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        forward: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts3d - eye[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = np.maximum(0.25, rel @ forward)
        focal = min(view_w, view_h) * 0.92
        sx = view_w * 0.5 + (cx / cz) * focal
        sy = view_h * 0.5 - (cy / cz) * focal
        return np.stack([sx, sy], axis=-1), cz

    def _compute_cross_section_for_plane(
        self, plane: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], float]:
        n = plane["normal"]
        d = float(plane["d"])
        hits: List[np.ndarray] = []

        # Collect edge segments for polyhedra or sampled rim/generators for curved solids
        seg_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        if self._solid_edges:
            for a, b in self._solid_edges:
                seg_pairs.append((self._vertices[a], self._vertices[b]))
        elif self.solid_kind == "CYLINDER":
            for i in range(24):
                ang = (2.0 * math.pi * i) / 24.0
                r = 0.92
                p_bot = np.array([r * math.cos(ang), -0.95, r * math.sin(ang)])
                p_top = np.array([r * math.cos(ang), 0.95, r * math.sin(ang)])
                seg_pairs.append((p_bot, p_top))
        elif self.solid_kind == "CONE":
            apex = self._vertices["S"]
            for i in range(24):
                ang = (2.0 * math.pi * i) / 24.0
                r = 1.05
                p_bot = np.array([r * math.cos(ang), -0.92, r * math.sin(ang)])
                seg_pairs.append((p_bot, apex))

        for u_pt, v_pt in seg_pairs:
            su = float(np.dot(n, u_pt) + d)
            sv = float(np.dot(n, v_pt) + d)
            if abs(su) <= 1e-5:
                candidates = [u_pt]
            elif abs(sv) <= 1e-5:
                candidates = [v_pt]
            elif su * sv < 0.0:
                t = su / (su - sv)
                candidates = [u_pt + t * (v_pt - u_pt)]
            else:
                candidates = []

            for pt in candidates:
                if all(float(np.linalg.norm(pt - existing)) > 1e-3 for existing in hits):
                    hits.append(pt)

        if len(hits) < 3:
            return [], 0.0

        centroid = np.mean(np.stack(hits, axis=0), axis=0)
        e1, e2 = _orthonormal_basis_for_normal(n)

        proj_2d = []
        for pt in hits:
            rel = pt - centroid
            px = float(np.dot(rel, e1))
            py = float(np.dot(rel, e2))
            ang = math.atan2(py, px)
            proj_2d.append((ang, px, py, pt))

        proj_2d.sort(key=lambda item: item[0])
        ordered_pts = [item[3] for item in proj_2d]

        # Exact 3D polygon area via 2D shoelace in orthonormal plane coordinates
        area_acc = 0.0
        m = len(proj_2d)
        for i in range(m):
            _, x1, y1, _ = proj_2d[i]
            _, x2, y2, _ = proj_2d[(i + 1) % m]
            area_acc += x1 * y2 - x2 * y1
        area = abs(area_acc) * 0.5
        return ordered_pts, area

    def build_render_snapshot_dict(
        self, view_w: float, view_h: float, dpi_scale: float = 1.0
    ) -> Dict[str, Any]:
        vw = max(64.0, float(view_w))
        vh = max(64.0, float(view_h))
        eye, right, up, forward = self._camera_basis()

        # 1. Project all named vertices in a single vectorized NumPy call
        labels = list(self._vertices.keys())
        vert_entries: List[Dict[str, Any]] = []
        projected_map: Dict[str, Tuple[float, float, float]] = {}

        if labels:
            pts_arr = np.stack([self._vertices[k] for k in labels], axis=0)
            pts2d, depths = self._project_points(pts_arr, vw, vh, eye, right, up, forward)
            for idx, lbl in enumerate(labels):
                p3 = self._vertices[lbl]
                sx, sy = float(pts2d[idx, 0]), float(pts2d[idx, 1])
                dp = float(depths[idx])
                projected_map[lbl] = (sx, sy, dp)
                vert_entries.append(
                    {
                        "label": lbl,
                        "pos3d": [float(p3[0]), float(p3[1]), float(p3[2])],
                        "screen2d": [sx, sy],
                        "depth": dp,
                        "is_special": lbl in self._special_labels,
                    }
                )

        # 2. Hidden-line determination via outward face normals
        edges_out: List[Dict[str, Any]] = []
        if self._faces:
            solid_center = np.mean(
                np.stack([self._vertices[k] for k in labels if k not in self._special_labels], axis=0),
                axis=0,
            )
            edge_front_map: Dict[Tuple[str, str], bool] = {}
            for face in self._faces:
                f_pts = [self._vertices[k] for k in face]
                f_center = np.mean(np.stack(f_pts, axis=0), axis=0)
                normal = _normalize_vec3(np.cross(f_pts[1] - f_pts[0], f_pts[2] - f_pts[0]))
                if float(np.dot(normal, f_center - solid_center)) < 0.0:
                    normal = -normal
                is_front = float(np.dot(eye - f_center, normal)) > 1e-4
                n_f = len(face)
                for idx in range(n_f):
                    key = tuple(sorted((face[idx], face[(idx + 1) % n_f])))
                    edge_front_map[key] = edge_front_map.get(key, False) or is_front

            for a, b in self._solid_edges:
                key = tuple(sorted((a, b)))
                pa = projected_map[a]
                pb = projected_map[b]
                edges_out.append(
                    {
                        "a": a,
                        "b": b,
                        "p1_2d": [pa[0], pa[1]],
                        "p2_2d": [pb[0], pb[1]],
                        "visible": bool(edge_front_map.get(key, True)),
                        "kind": "solid",
                    }
                )
        elif self.solid_kind in ("CYLINDER", "CONE"):
            segs = 28
            radius = 0.92 if self.solid_kind == "CYLINDER" else 1.05
            y_bot = -0.95 if self.solid_kind == "CYLINDER" else -0.92
            angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
            bot_ring = np.stack(
                [radius * np.cos(angles), np.full(segs, y_bot), radius * np.sin(angles)],
                axis=-1,
            )
            bot_2d, _ = self._project_points(bot_ring, vw, vh, eye, right, up, forward)
            for i in range(segs):
                j = (i + 1) % segs
                mid_3d = 0.5 * (bot_ring[i] + bot_ring[j])
                rad_n = _normalize_vec3(np.array([mid_3d[0], 0.0, mid_3d[2]]))
                vis = float(np.dot(eye - mid_3d, rad_n)) >= -0.05
                edges_out.append(
                    {
                        "a": f"B{i}",
                        "b": f"B{j}",
                        "p1_2d": [float(bot_2d[i, 0]), float(bot_2d[i, 1])],
                        "p2_2d": [float(bot_2d[j, 0]), float(bot_2d[j, 1])],
                        "visible": vis,
                        "kind": "solid",
                    }
                )
            # Silhouette generators perpendicular to camera horizontal ray
            horiz_norm = math.hypot(float(eye[0]), float(eye[2]))
            if horiz_norm > 1e-4:
                cam_horiz = np.array([eye[0] / horiz_norm, 0.0, eye[2] / horiz_norm])
            else:
                cam_horiz = np.array([1.0, 0.0, 0.0])
            side_dir = np.array([-cam_horiz[2], 0.0, cam_horiz[0]])
            g1_bot = np.array([side_dir[0] * radius, y_bot, side_dir[2] * radius])
            g2_bot = np.array([-side_dir[0] * radius, y_bot, -side_dir[2] * radius])

            if self.solid_kind == "CYLINDER":
                top_ring = np.stack(
                    [radius * np.cos(angles), np.full(segs, 0.95), radius * np.sin(angles)],
                    axis=-1,
                )
                top_2d, _ = self._project_points(top_ring, vw, vh, eye, right, up, forward)
                for i in range(segs):
                    j = (i + 1) % segs
                    edges_out.append(
                        {
                            "a": f"T{i}",
                            "b": f"T{j}",
                            "p1_2d": [float(top_2d[i, 0]), float(top_2d[i, 1])],
                            "p2_2d": [float(top_2d[j, 0]), float(top_2d[j, 1])],
                            "visible": True,
                            "kind": "solid",
                        }
                    )
                gen_pts = np.stack(
                    [
                        g1_bot,
                        np.array([g1_bot[0], 0.95, g1_bot[2]]),
                        g2_bot,
                        np.array([g2_bot[0], 0.95, g2_bot[2]]),
                    ],
                    axis=0,
                )
                g2d, _ = self._project_points(gen_pts, vw, vh, eye, right, up, forward)
                for pair_idx in (0, 2):
                    edges_out.append(
                        {
                            "a": f"G{pair_idx}",
                            "b": f"G{pair_idx+1}",
                            "p1_2d": [float(g2d[pair_idx, 0]), float(g2d[pair_idx, 1])],
                            "p2_2d": [float(g2d[pair_idx + 1, 0]), float(g2d[pair_idx + 1, 1])],
                            "visible": True,
                            "kind": "solid",
                        }
                    )
            else:
                apex = self._vertices["S"]
                gen_pts = np.stack([g1_bot, apex, g2_bot, apex], axis=0)
                g2d, _ = self._project_points(gen_pts, vw, vh, eye, right, up, forward)
                for pair_idx in (0, 2):
                    edges_out.append(
                        {
                            "a": f"G{pair_idx}",
                            "b": "S",
                            "p1_2d": [float(g2d[pair_idx, 0]), float(g2d[pair_idx, 1])],
                            "p2_2d": [float(g2d[pair_idx + 1, 0]), float(g2d[pair_idx + 1, 1])],
                            "visible": True,
                            "kind": "solid",
                        }
                    )
            # Axis segment O-S or O-O' drawn dashed inside solid
            if "O" in projected_map and ("O'" in projected_map or "S" in projected_map):
                top_key = "O'" if "O'" in projected_map else "S"
                po = projected_map["O"]
                pt = projected_map[top_key]
                edges_out.append(
                    {
                        "a": "O",
                        "b": top_key,
                        "p1_2d": [po[0], po[1]],
                        "p2_2d": [pt[0], pt[1]],
                        "visible": False,
                        "kind": "axis",
                    }
                )

        # Auxiliary constructed segments / lines
        for a, b, kind in self._extra_edges:
            if a in projected_map and b in projected_map:
                if kind == "line":
                    p1_3d = self._vertices[a]
                    p2_3d = self._vertices[b]
                    dvec = p2_3d - p1_3d
                    pts_line = np.stack([p1_3d - dvec * 0.75, p2_3d + dvec * 0.75], axis=0)
                    l2d, _ = self._project_points(pts_line, vw, vh, eye, right, up, forward)
                    p1_2d = [float(l2d[0, 0]), float(l2d[0, 1])]
                    p2_2d = [float(l2d[1, 0]), float(l2d[1, 1])]
                else:
                    p1_2d = [projected_map[a][0], projected_map[a][1]]
                    p2_2d = [projected_map[b][0], projected_map[b][1]]
                edges_out.append(
                    {
                        "a": a,
                        "b": b,
                        "p1_2d": p1_2d,
                        "p2_2d": p2_2d,
                        "visible": True,
                        "kind": kind,
                    }
                )

        # 3. Cutting Planes & Exact Cross-Section Polygons
        planes_out: List[Dict[str, Any]] = []
        cross_sections_out: List[Dict[str, Any]] = []
        sphere_intersections_2d: List[List[List[float]]] = []

        for pname, pdata in self._planes.items():
            e1, e2 = _orthonormal_basis_for_normal(pdata["normal"])
            c = pdata["center"]
            hs = float(pdata["half_size"])
            quad_3d = np.stack(
                [
                    c - e1 * hs - e2 * hs,
                    c + e1 * hs - e2 * hs,
                    c + e1 * hs + e2 * hs,
                    c - e1 * hs + e2 * hs,
                ],
                axis=0,
            )
            q2d, _ = self._project_points(quad_3d, vw, vh, eye, right, up, forward)
            planes_out.append(
                {
                    "name": pname,
                    "quad2d": [[float(q2d[i, 0]), float(q2d[i, 1])] for i in range(4)],
                }
            )

            if self._cross_section_visible:
                poly3d, area = self._compute_cross_section_for_plane(pdata)
                if len(poly3d) >= 3:
                    poly_arr = np.stack(poly3d, axis=0)
                    poly2d, _ = self._project_points(poly_arr, vw, vh, eye, right, up, forward)
                    cross_sections_out.append(
                        {
                            "plane_name": pname,
                            "points2d": [
                                [float(poly2d[i, 0]), float(poly2d[i, 1])]
                                for i in range(len(poly3d))
                            ],
                            "color_rgba": list(self._cross_section_rgba),
                            "area": round(float(area), 4),
                        }
                    )

            # Exact 64-point sphere-plane intersection circle
            if self._sphere_active:
                signed_dist = float(np.dot(pdata["normal"], self._sphere_center) + pdata["d"])
                if abs(signed_dist) < self._sphere_radius - 1e-4:
                    circle_center = self._sphere_center - signed_dist * pdata["normal"]
                    circle_r = math.sqrt(max(0.0, self._sphere_radius ** 2 - signed_dist ** 2))
                    theta = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
                    c_pts = (
                        circle_center[None, :]
                        + (np.cos(theta)[:, None] * circle_r) * e1[None, :]
                        + (np.sin(theta)[:, None] * circle_r) * e2[None, :]
                    )
                    c2d, _ = self._project_points(c_pts, vw, vh, eye, right, up, forward)
                    sphere_intersections_2d.append(
                        [[float(c2d[i, 0]), float(c2d[i, 1])] for i in range(64)]
                    )

        # 4. Sphere projection & wireframe latitude/longitude rings
        sphere_out: Optional[Dict[str, Any]] = None
        if self._sphere_active:
            sc_2d, sc_depth = self._project_points(
                self._sphere_center[None, :], vw, vh, eye, right, up, forward
            )
            focal = min(vw, vh) * 0.92
            radius_px = (self._sphere_radius / max(0.25, float(sc_depth[0]))) * focal
            rings2d: List[List[List[float]]] = []
            theta = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            r = self._sphere_radius
            oc = self._sphere_center
            ring_defs = [
                np.stack([oc[0] + r * cos_t, np.full(48, oc[1]), oc[2] + r * sin_t], axis=-1),
                np.stack([oc[0] + r * cos_t, oc[1] + r * sin_t, np.full(48, oc[2])], axis=-1),
                np.stack([np.full(48, oc[0]), oc[1] + r * sin_t, oc[2] + r * cos_t], axis=-1),
            ]
            for ring_3d in ring_defs:
                r2d, _ = self._project_points(ring_3d, vw, vh, eye, right, up, forward)
                rings2d.append([[float(r2d[i, 0]), float(r2d[i, 1])] for i in range(48)])

            sphere_out = {
                "center2d": [float(sc_2d[0, 0]), float(sc_2d[0, 1])],
                "radius_px": float(radius_px),
                "wireframe_rings2d": rings2d,
                "circle_intersections2d": sphere_intersections_2d,
            }

        return {
            "solid_kind": self.solid_kind,
            "solid_label_vi": SOLID_LABELS_VI.get(self.solid_kind, self.solid_kind),
            "camera_yaw_deg": round(self.camera_yaw_deg, 2),
            "camera_pitch_deg": round(self.camera_pitch_deg, 2),
            "camera_zoom": round(self.camera_zoom, 3),
            "vertices": vert_entries,
            "edges": edges_out,
            "planes": planes_out,
            "cross_sections": cross_sections_out,
            "sphere": sphere_out,
        }

    def build_render_snapshot(
        self, view_w: float, view_h: float, dpi_scale: float = 1.0
    ) -> str:
        return json.dumps(
            self.build_render_snapshot_dict(view_w, view_h, dpi_scale),
            ensure_ascii=False,
        )

    def apply_command_json(self, cmd_json: str) -> str:
        cmd = json.loads(cmd_json)
        action = str(cmd.get("action", "")).strip().upper()
        params = cmd.get("params") or {}
        ok = True
        msg_vi = "Đã cập nhật hình khối 3D."

        def _two_pts(default_a: str, default_b: str) -> Tuple[str, str]:
            if params.get("p1") and params.get("p2"):
                return str(params["p1"]), str(params["p2"])
            raw = str(params.get("edge") or params.get("segment") or params.get("line") or "").strip().upper()
            tokens: List[str] = []
            idx = 0
            while idx < len(raw):
                if raw[idx].isalpha():
                    tok = raw[idx]
                    if idx + 1 < len(raw) and raw[idx + 1] == "'":
                        tok += "'"
                        idx += 1
                    tokens.append(tok)
                idx += 1
            if len(tokens) >= 2:
                return tokens[0], tokens[1]
            return default_a, default_b

        if action == "SET_SOLID":
            kind = str(params.get("kind") or params.get("solid") or "PYRAMID_SABCD")
            resolved = self.set_solid(kind)
            msg_vi = f"Đã chuyển sang {SOLID_LABELS_VI.get(resolved, resolved)}."
        elif action == "CYCLE_SOLID":
            resolved = self.cycle_solid()
            msg_vi = f"Đã đổi sang {SOLID_LABELS_VI.get(resolved, resolved)}."
        elif action == "ADD_SPHERE":
            self.add_sphere(float(params.get("radius", 1.15)))
            msg_vi = "Đã thêm mặt cầu (S)."
        elif action == "REMOVE_SPHERE":
            self.remove_sphere()
            msg_vi = "Đã ẩn mặt cầu (S)."
        elif action == "SCALE_SPHERE":
            self.scale_sphere(float(params.get("factor", 1.2)))
            msg_vi = "Đã thay đổi kích thước mặt cầu."
        elif action == "MOVE_SPHERE":
            self.move_sphere(
                str(params.get("dir") or params.get("direction") or "RIGHT"),
                int(params.get("steps", 1)),
            )
            msg_vi = "Đã di chuyển mặt cầu."
        elif action in ("ADD_PLANE", "ADD_DEFAULT_PLANE"):
            pname = str(params.get("name", "P"))
            self.add_default_plane(pname)
            msg_vi = f"Đã thêm mặt phẳng cắt ({pname})."
        elif action in ("DEFINE_PLANE_3PTS", "SET_PLANE_POINTS", "ADD_PLANE_POINTS", "DRAW_PLANE_POINTS"):
            pts = params.get("points")
            if isinstance(pts, list) and len(pts) >= 3:
                p1, p2, p3 = str(pts[0]), str(pts[1]), str(pts[2])
            elif isinstance(pts, str) and len(pts.strip()) >= 3:
                raw_pts = pts.strip().upper()
                tokens_3: List[str] = []
                i3 = 0
                while i3 < len(raw_pts):
                    if raw_pts[i3].isalpha():
                        t3 = raw_pts[i3]
                        if i3 + 1 < len(raw_pts) and raw_pts[i3 + 1] == "'":
                            t3 += "'"
                            i3 += 1
                        tokens_3.append(t3)
                    i3 += 1
                p1, p2, p3 = (tokens_3[0], tokens_3[1], tokens_3[2]) if len(tokens_3) >= 3 else ("M", "C", "D")
            else:
                p1 = str(params.get("p1", "M"))
                p2 = str(params.get("p2", "C"))
                p3 = str(params.get("p3", "D"))
            pname = str(params.get("name", f"{p1}{p2}{p3}"))
            ok = self.set_plane_from_points(pname, p1, p2, p3)
            msg_vi = (
                f"Đã vẽ mặt phẳng ({pname})."
                if ok
                else f"Chưa đủ 3 điểm không thẳng hàng để dựng mặt phẳng ({pname})."
            )
        elif action == "REMOVE_PLANE":
            pname = str(params.get("name", "P"))
            ok = self.remove_plane(pname)
            msg_vi = f"Đã xóa mặt phẳng ({pname})." if ok else f"Không tìm thấy mặt phẳng ({pname})."
        elif action in ("MOVE_PLANE", "TRANSLATE_PLANE"):
            pname = str(params.get("name", "P"))
            if not self._planes:
                self.add_default_plane(pname)
            ok = self.translate_plane(
                pname,
                str(params.get("dir") or params.get("direction") or "DOWN"),
                float(params.get("step", 0.22)),
            )
            msg_vi = f"Đã dịch chuyển mặt phẳng ({pname})."
        elif action == "TILT_PLANE":
            pname = str(params.get("name", "P"))
            if not self._planes:
                self.add_default_plane(pname)
            ok = self.tilt_plane(
                pname,
                float(params.get("pitch_deg", 14.0)),
                float(params.get("roll_deg", 0.0)),
            )
            msg_vi = f"Đã nghiêng mặt phẳng ({pname})."
        elif action in ("FILL_CROSS_SECTION", "SET_CROSS_SECTION_COLOR", "COLOR_CROSS_SECTION", "SET_CROSS_SECTION_VISIBLE", "SHOW_CROSS_SECTION"):
            visible = bool(params.get("visible", True))
            if not visible:
                self.set_cross_section_visible(False)
                msg_vi = "Đã ẩn tô màu thiết diện."
            elif params.get("color"):
                color = str(params["color"])
                self.set_cross_section_color(color)
                style = resolve_cross_section_style(color)
                msg_vi = f"Đã tô màu thiết diện: {style['label_vi']}."
            else:
                self.set_cross_section_visible(True)
                msg_vi = "Đã bật hiển thị thiết diện."
        elif action == "ADD_MIDPOINT":
            name = str(params.get("name", "M"))
            p1, p2 = _two_pts("S", "B")
            self.add_midpoint(name, p1, p2)
            msg_vi = f"Đã lấy {name} là trung điểm {p1}{p2}."
        elif action == "ADD_RATIO_POINT":
            name = str(params.get("name", "N"))
            p1, p2 = _two_pts("S", "C")
            self.add_ratio_point(name, p1, p2, float(params.get("ratio", 0.5)))
            msg_vi = f"Đã dựng điểm {name}."
        elif action == "ADD_CENTROID":
            name = str(params.get("name", "G"))
            self.add_centroid(
                name,
                str(params.get("p1", "A")),
                str(params.get("p2", "B")),
                str(params.get("p3", "C")),
            )
            msg_vi = f"Đã dựng trọng tâm {name}."
        elif action == "CONNECT_SEGMENT":
            p1, p2 = _two_pts("M", "D")
            ok = self.connect_segment(p1, p2)
            msg_vi = f"Đã nối đoạn thẳng {p1}{p2}." if ok else f"Chưa tìm thấy điểm {p1} hoặc {p2}."
        elif action in ("ADD_INFINITE_LINE", "ADD_LINE"):
            p1, p2 = _two_pts("D", "M")
            ok = self.add_infinite_line(p1, p2)
            msg_vi = f"Đã vẽ đường thẳng {p1}{p2}." if ok else f"Chưa tìm thấy điểm {p1} hoặc {p2}."
        elif action == "EXTEND_EDGE":
            p1, p2 = _two_pts("C", "N")
            ok = self.extend_edge(p1, p2, float(params.get("factor", 1.65)))
            msg_vi = f"Đã kéo dài cạnh {p1}{p2}." if ok else f"Chưa tìm thấy cạnh {p1}{p2}."
        elif action == "REMOVE_ELEMENT":
            target = str(params.get("target") or params.get("name") or "")
            ok = self.remove_element(target)
            msg_vi = f"Đã xóa {target}." if ok else f"Không tìm thấy {target}."
        elif action in ("ROTATE_VIEW", "ROTATE_CAMERA"):
            direction = str(params.get("dir") or params.get("direction") or "").strip().upper()
            dir_deltas = {
                "LEFT": (-22.0, 0.0),
                "RIGHT": (22.0, 0.0),
                "UP": (0.0, 15.0),
                "DOWN": (0.0, -15.0),
            }
            if direction in dir_deltas:
                dyaw, dpitch = dir_deltas[direction]
            else:
                dyaw = float(params.get("dyaw_deg", 15.0))
                dpitch = float(params.get("dpitch_deg", 0.0))
            self.rotate_camera(dyaw, dpitch)
            if bool(params.get("continuous", False)):
                self.set_auto_rotate(dyaw * 1.1, dpitch * 0.9)
            msg_vi = "Đã xoay góc nhìn."
        elif action in ("SET_AUTO_ROTATE", "START_AUTO_ROTATE"):
            self.set_auto_rotate(
                float(params.get("yaw_speed", 24.0)),
                float(params.get("pitch_speed", 0.0)),
            )
            msg_vi = "Đang xoay hình tự động."
        elif action in ("STOP_VIEW", "STOP_MOTION"):
            self.stop_motion()
            msg_vi = "Đã dừng xoay."
        elif action in ("ZOOM_VIEW", "ZOOM_CAMERA"):
            if "factor" in params:
                factor = float(params["factor"])
            else:
                zdir = str(params.get("dir") or params.get("direction") or "IN").strip().upper()
                factor = 1.18 if zdir in ("IN", "UP", "PLUS") else (1.0 / 1.18)
            self.zoom_camera(factor)
            msg_vi = "Đã thay đổi tỷ lệ thu phóng."
        elif action == "RESET_VIEW":
            self.camera_yaw_deg = 34.0
            self.camera_pitch_deg = 22.0
            self.camera_zoom = 1.0
            self.stop_motion()
            msg_vi = "Đã đặt lại góc nhìn chuẩn."
        else:
            ok = False
            msg_vi = f"Chưa hỗ trợ lệnh hình học: {action}."

        return json.dumps({"ok": ok, "message_vi": msg_vi, "action": action}, ensure_ascii=False)


def _create_geometry_scene_backend() -> Tuple[Any, bool]:
    """
    Prefer native `airteach_core_rs.RustGeometry3DScene` automatically whenever
    present; use `_PythonGeometry3DScene` parity adapter otherwise.
    """
    try:
        mod = importlib.import_module("airteach_core_rs")
        rust_cls = getattr(mod, "RustGeometry3DScene", None)
        if rust_cls is not None:
            return rust_cls(), True
    except Exception as exc:
        _LOGGER.info("Using Python geometry parity adapter while native scene builds: %s", exc)
    return _PythonGeometry3DScene(), False


def _is_headless_qt_platform() -> bool:
    env_plat = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if env_plat in ("offscreen", "minimal", "linuxfb", "vnc"):
        return True
    app = QApplication.instance()
    if app is not None:
        plat = app.platformName().strip().lower()
        if plat in ("offscreen", "minimal", "linuxfb"):
            return True
    return False


_GL_BG_VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_GL_BG_FRAGMENT_SHADER = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform vec3 u_top_color;
uniform vec3 u_bottom_color;
void main() {
    float vignette = 1.0 - 0.25 * length(v_uv - vec2(0.5, 0.5));
    vec3 col = mix(u_bottom_color, u_top_color, v_uv.y) * vignette;
    fragColor = vec4(col, 1.0);
}
"""


def _is_finite_pt2(pt: Any) -> bool:
    """Return True iff `pt` is a 2+ element coordinate pair with finite X and Y values."""
    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
        return False
    try:
        return math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))
    except (TypeError, ValueError):
        return False


if HAS_QT_OPENGL and QOpenGLWidget is not None:

    class _OpenGLSurface(QOpenGLWidget):
        """
        GPU-accelerated ModernGL + QPainter hybrid canvas surface.
        Strictly allocates GL buffers/shaders ONLY inside `initializeGL()` / `paintGL()`,
        brackets native GL calls with `QPainter.beginNativePainting()` / `endNativePainting()`,
        and falls back automatically to 2D `QPainter` perspective projection on weak/incompatible GL drivers.
        """

        def __init__(self, owner: "AR3DGeometryViewport") -> None:
            super().__init__(owner)
            self._owner = owner
            self._mgl_ctx: Any = None
            self._bg_prog: Any = None
            self._bg_vao: Any = None
            self._bg_vbo: Any = None
            self._gl_ready: bool = False
            self._fallback_scheduled: bool = False

        def _schedule_safe_fallback(self, reason: str) -> None:
            self._gl_ready = False
            if not self._fallback_scheduled:
                self._fallback_scheduled = True
                _LOGGER.warning("OpenGL 3D surface switching to safe QPainter projection fallback: %s", reason)
                QTimer.singleShot(0, self._owner._on_opengl_fallback)

        def initializeGL(self) -> None:  # type: ignore[override]
            if not HAS_MODERNGL or moderngl is None:
                self._schedule_safe_fallback("ModernGL unavailable")
                return
            qt_ctx = self.context()
            if qt_ctx is None or not qt_ctx.isValid():
                self._schedule_safe_fallback("Invalid QOpenGLContext")
                return
            fmt = qt_ctx.format()
            if (fmt.majorVersion(), fmt.minorVersion()) < (3, 3):
                self._schedule_safe_fallback(
                    f"Driver OpenGL {fmt.majorVersion()}.{fmt.minorVersion()} < 3.3 required for GLSL 330"
                )
                return
            try:
                ctx = moderngl.create_context()
                prog = ctx.program(
                    vertex_shader=_GL_BG_VERTEX_SHADER,
                    fragment_shader=_GL_BG_FRAGMENT_SHADER,
                )
                quad = np.array(
                    [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
                    dtype="f4",
                )
                vbo = ctx.buffer(quad.tobytes())
                vao = ctx.simple_vertex_array(prog, vbo, "in_pos")
                self._mgl_ctx = ctx
                self._bg_prog = prog
                self._bg_vbo = vbo
                self._bg_vao = vao
                self._gl_ready = True
            except Exception as exc:
                self._schedule_safe_fallback(f"initializeGL exception: {exc}")

        def paintGL(self) -> None:  # type: ignore[override]
            painter = QPainter(self)
            try:
                used_gl_bg = False
                if (
                    self._gl_ready
                    and self._mgl_ctx is not None
                    and self._bg_vao is not None
                    and self._owner._camera_frame is None
                ):
                    painter.beginNativePainting()
                    try:
                        dpr = max(0.5, float(self.devicePixelRatioF()))
                        self._mgl_ctx.viewport = (
                            0,
                            0,
                            max(1, int(self.width() * dpr)),
                            max(1, int(self.height() * dpr)),
                        )
                        self._mgl_ctx.clear(0.043, 0.067, 0.125, 1.0)
                        self._bg_prog["u_top_color"].value = (0.048, 0.095, 0.165)
                        self._bg_prog["u_bottom_color"].value = (0.035, 0.055, 0.105)
                        self._bg_vao.render(moderngl.TRIANGLE_STRIP)
                        used_gl_bg = True
                    except Exception as exc:
                        self._schedule_safe_fallback(f"paintGL ModernGL error: {exc}")
                    finally:
                        painter.endNativePainting()

                self._owner._paint_frame(
                    painter,
                    float(self.width()),
                    float(self.height()),
                    float(self.devicePixelRatioF()),
                    skip_default_bg=used_gl_bg,
                )
            finally:
                painter.end()

else:
    _OpenGLSurface = None  # type: ignore[assignment,misc]


class _FastPainterSurface(QWidget):
    """High-speed hardware-independent QPainter surface (60+ FPS offscreen & desktop)."""

    def __init__(self, owner: "AR3DGeometryViewport") -> None:
        super().__init__(owner)
        self._owner = owner
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        try:
            self._owner._paint_frame(
                painter,
                self.width(),
                self.height(),
                self.devicePixelRatioF(),
                skip_default_bg=False,
            )
        finally:
            painter.end()


class AR3DGeometryViewport(QWidget):
    """
    60+ FPS AR 3D Geometry Viewport for Vietnamese high-school spatial geometry,
    live camera compositing, 21-joint Neon Hands, and 2-hand Neon Strings.
    """

    scene_updated = Signal(dict)
    _marshaled_command = Signal(dict)
    _marshaled_repaint = Signal()

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        prefer_opengl: bool = True,
        target_fps: int = 60,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("AirTeachAR3DViewport")
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)

        self._scene, self._uses_rust_scene = _create_geometry_scene_backend()
        self._hand_renderer = NeonHandRenderer()
        self._strings_renderer = NeonStringsRenderer()

        self._camera_frame: Optional[QImage] = None
        self._camera_dim_alpha: float = 0.0
        self._neon_strings_mode: bool = False
        self._cross_section_color_key: str = "yellow"

        self._left_hand: Optional[List[Tuple[float, float, float]]] = None
        self._right_hand: Optional[List[Tuple[float, float, float]]] = None
        self._hands_normalized: bool = True
        self._hands_cam_size: Tuple[float, float] = (640.0, 480.0)
        self._fsm_state: str = "POINTER"

        self._drag_last_pos: Optional[QPointF] = None
        self._start_time_sec: float = time.perf_counter()
        self._last_anim_sec: float = self._start_time_sec
        self._last_render_ms: float = 0.0
        self._last_snapshot: Dict[str, Any] = {}
        self._snapshot_cache_key: Optional[Tuple[int, float, float, float]] = None
        self._scene_revision: int = 1
        self._dirty: bool = True
        self._scene_lock = threading.RLock()
        self._offscreen_buf: Optional[QImage] = None
        self._halo_label_cache: Dict[Tuple[str, str, int], QImage] = {}
        self._title_pill_cache: Dict[str, QImage] = {}
        self._bg_cache: Optional[Tuple[int, int, QImage]] = None
        self._last_paint_stats: Dict[str, Any] = {
            "solid_edges_drawn": 0,
            "dashed_edges_drawn": 0,
            "cross_sections_drawn": 0,
            "planes_drawn": 0,
            "hands_drawn": 0,
            "neon_string_pairs_drawn": 0,
            "solid_pen_style": Qt.PenStyle.SolidLine,
            "hidden_pen_style": Qt.PenStyle.DashLine,
        }

        # Cached QPen / QFont objects to prevent hot-loop heap churn
        # FlatCap keeps Qt's raster engine on its fast analytical line stroker (10x faster).
        self._pen_edge_solid_glow = QPen(
            QColor(56, 189, 248, 70),
            5.8,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.FlatCap,
        )
        self._pen_edge_solid = QPen(
            QColor("#F8FAFC"),
            2.6,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.FlatCap,
        )
        self._pen_edge_aux = QPen(
            QColor("#38BDF8"),
            2.3,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.FlatCap,
        )
        # Keep strictly Qt.PenStyle.DashLine (never CustomDashLine) per textbook contract
        self._pen_edge_hidden = QPen(
            QColor(226, 232, 240, 195),
            2.0,
            Qt.PenStyle.DashLine,
            Qt.PenCapStyle.FlatCap,
        )

        self._pen_plane_border = QPen(QColor(56, 189, 248, 195), 1.8, Qt.PenStyle.SolidLine)
        self._brush_plane_fill = QBrush(QColor(56, 189, 248, 42))
        self._pen_sphere_wire = QPen(QColor(125, 211, 252, 115), 1.4, Qt.PenStyle.SolidLine)
        self._pen_sphere_outline = QPen(QColor("#E0F2FE"), 2.4, Qt.PenStyle.SolidLine)
        self._pen_sphere_section = QPen(QColor("#FACC15"), 2.8, Qt.PenStyle.SolidLine)

        self._font_vertex: QFont = make_vietnamese_font(15, bold=True)
        self._font_plane: QFont = make_vietnamese_font(14, bold=True)
        self._font_badge: QFont = make_vietnamese_font(14, bold=True)
        self._scene_updated_signal = QMetaMethod.fromSignal(self.scene_updated)

        # Select GPU OpenGL+ModernGL surface on desktop displays, QPainter offscreen
        self._use_opengl = bool(
            prefer_opengl
            and HAS_QT_OPENGL
            and HAS_MODERNGL
            and _OpenGLSurface is not None
            and not _is_headless_qt_platform()
        )
        self._render_backend_name: str = (
            "opengl_moderngl" if self._use_opengl else "qpainter_fast"
        )

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._surface: QWidget = (
            _OpenGLSurface(self) if self._use_opengl and _OpenGLSurface is not None else _FastPainterSurface(self)
        )
        self._surface.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._layout.addWidget(self._surface)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(max(8, int(round(1000.0 / max(30, target_fps)))))
        self._anim_timer.timeout.connect(self._on_animation_tick)
        self._marshaled_command.connect(self.apply_command, Qt.ConnectionType.QueuedConnection)
        self._marshaled_repaint.connect(self._trigger_main_thread_update, Qt.ConnectionType.QueuedConnection)

    def _is_gui_thread(self) -> bool:
        app = QApplication.instance()
        target = app.thread() if app is not None else self.thread()
        return QThread.currentThread() == target

    def _trigger_main_thread_update(self) -> None:
        self._surface.update()

    def _mark_dirty_and_schedule_update(self, bump_scene: bool = False) -> None:
        with self._scene_lock:
            self._dirty = True
            if bump_scene:
                self._scene_revision += 1
        if self._is_gui_thread():
            self._surface.update()
        else:
            self._marshaled_repaint.emit()

    def _on_opengl_fallback(self) -> None:
        if not self._use_opengl:
            return
        self._use_opengl = False
        self._render_backend_name = "qpainter_fast"
        old = self._surface
        self._surface = _FastPainterSurface(self)
        self._surface.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._layout.replaceWidget(old, self._surface)
        old.deleteLater()

    @property
    def render_backend_name(self) -> str:
        return self._render_backend_name

    @property
    def uses_rust_scene(self) -> bool:
        return self._uses_rust_scene

    @property
    def last_paint_stats(self) -> Dict[str, Any]:
        return dict(self._last_paint_stats)

    def start_animation_loop(self) -> None:
        if not self._anim_timer.isActive():
            self._last_anim_sec = time.perf_counter()
            self._anim_timer.start()

    def stop_animation_loop(self) -> None:
        self._anim_timer.stop()

    def _on_animation_tick(self) -> None:
        now = time.perf_counter()
        dt = max(0.001, min(0.1, now - self._last_anim_sec))
        self._last_anim_sec = now
        if hasattr(self._scene, "step_animation"):
            self._scene.step_animation(dt)
            self._scene_revision += 1
        self._surface.update()

    def set_camera_frame(self, qimage: Optional[QImage]) -> None:
        """Attach the latest live camera frame for AR compositing (CPU-side only, marks dirty)."""
        with self._scene_lock:
            if qimage is None or qimage.isNull():
                self._camera_frame = None
            else:
                if qimage.format() != QImage.Format.Format_ARGB32_Premultiplied:
                    self._camera_frame = qimage.convertToFormat(
                        QImage.Format.Format_ARGB32_Premultiplied
                    )
                else:
                    self._camera_frame = qimage
                self._hands_cam_size = (
                    float(self._camera_frame.width()),
                    float(self._camera_frame.height()),
                )
        self._mark_dirty_and_schedule_update(bump_scene=False)

    def set_camera_dim_alpha(self, alpha: float) -> None:
        """Set translucent dark classroom chalkboard tint alpha (0.0 .. 0.92)."""
        with self._scene_lock:
            self._camera_dim_alpha = max(0.0, min(0.92, float(alpha)))
        self._mark_dirty_and_schedule_update(bump_scene=False)

    def set_neon_strings_mode(self, enabled: bool) -> None:
        """Enable or disable 2-hand vibrating Neon Strings overlay mode."""
        with self._scene_lock:
            self._neon_strings_mode = bool(enabled)
        self._mark_dirty_and_schedule_update(bump_scene=False)

    def update_hands(
        self,
        left_hand: Optional[Sequence[Any]],
        right_hand: Optional[Sequence[Any]],
        fsm_state: str = "POINTER",
        *,
        cam_size: Optional[Tuple[float, float]] = None,
        normalized: bool = True,
    ) -> None:
        """Update left/right 21-joint hand landmarks and active interaction state (CPU-side)."""
        with self._scene_lock:
            self._left_hand = (
                [(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0) for p in left_hand]
                if left_hand
                else None
            )
            self._right_hand = (
                [(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0) for p in right_hand]
                if right_hand
                else None
            )
            self._fsm_state = str(fsm_state or "POINTER")
            self._hands_normalized = bool(normalized)
            if cam_size is not None:
                self._hands_cam_size = (float(cam_size[0]), float(cam_size[1]))
        self._mark_dirty_and_schedule_update(bump_scene=False)

    def apply_command(self, cmd_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute an atomic command dict against the CPU-side 3D scene Data Model,
        mark `dirty = True`, and schedule `self._surface.update()` on the Main UI Thread.
        Never allocates or touches OpenGL resources outside `initializeGL()`/`paintGL()`.
        """
        if not isinstance(cmd_dict, dict):
            return {"ok": False, "action": "", "message_vi": "Lệnh không hợp lệ."}
        action = str(cmd_dict.get("action", "")).strip().upper()
        params = dict(cmd_dict.get("params") or {}) if isinstance(cmd_dict.get("params"), dict) else {}

        if not self._is_gui_thread():
            self._marshaled_command.emit({"action": action, "params": params})
            return {"ok": True, "queued_to_main_thread": True, "action": action, "message_vi": ""}

        if action == "SET_CAMERA_DIM":
            enabled = bool(params.get("enabled", True))
            alpha = float(params.get("alpha", 0.62 if enabled else 0.0))
            self.set_camera_dim_alpha(alpha if enabled else 0.0)
            result = {
                "ok": True,
                "action": action,
                "message_vi": (
                    "Đã bật chế độ làm dịu nền máy ảnh."
                    if enabled
                    else "Đã khôi phục nền máy ảnh gốc."
                ),
            }
            if self.isSignalConnected(self._scene_updated_signal):
                self.scene_updated.emit(self.get_scene_state())
            return result

        if action == "SET_NEON_STRINGS":
            enabled = bool(params.get("enabled", True))
            self.set_neon_strings_mode(enabled)
            result = {
                "ok": True,
                "action": action,
                "message_vi": (
                    "Đã bật hiệu ứng Dây Neon hai bàn tay."
                    if enabled
                    else "Đã tắt hiệu ứng Dây Neon."
                ),
            }
            if self.isSignalConnected(self._scene_updated_signal):
                self.scene_updated.emit(self.get_scene_state())
            return result

        if action in ("FILL_CROSS_SECTION", "SET_CROSS_SECTION_COLOR", "COLOR_CROSS_SECTION") and params.get("color"):
            style = resolve_cross_section_style(str(params.get("color", "yellow")))
            self._cross_section_color_key = str(style["key"])

        # Normalize action aliases to RustGeometry3DScene canonical action names
        canonical_map = {
            "SET_CROSS_SECTION_COLOR": "FILL_CROSS_SECTION",
            "COLOR_CROSS_SECTION": "FILL_CROSS_SECTION",
            "SET_CROSS_SECTION_VISIBLE": "FILL_CROSS_SECTION",
            "SHOW_CROSS_SECTION": "FILL_CROSS_SECTION",
            "SET_PLANE_POINTS": "DEFINE_PLANE_3PTS",
            "ADD_PLANE_POINTS": "DEFINE_PLANE_3PTS",
            "DRAW_PLANE_POINTS": "DEFINE_PLANE_3PTS",
            "TRANSLATE_PLANE": "MOVE_PLANE",
            "ADD_DEFAULT_PLANE": "ADD_PLANE",
            "ROTATE_CAMERA": "ROTATE_VIEW",
            "STOP_MOTION": "STOP_VIEW",
            "ZOOM_CAMERA": "ZOOM_VIEW",
        }
        dispatch_cmd = {
            "action": canonical_map.get(action, action),
            "params": params,
        }

        result: Dict[str, Any] = {"ok": False, "action": action, "message_vi": ""}
        with self._scene_lock:
            if hasattr(self._scene, "apply_command_json"):
                try:
                    raw = self._scene.apply_command_json(json.dumps(dispatch_cmd, ensure_ascii=False))
                    result = json.loads(raw) if isinstance(raw, str) else dict(raw)
                except Exception as exc:
                    _LOGGER.warning("Scene apply_command_json isolated error (%s): %s", action, exc)
                    result = {"ok": False, "action": action, "message_vi": str(exc)}

            # Graceful method-level fallback for action-name aliases on native Rust scene
            if not result.get("ok", False):
                try:
                    result = self._fallback_direct_scene_dispatch(action, params, result)
                except Exception as exc:
                    _LOGGER.warning("Scene direct fallback isolated error (%s): %s", action, exc)
                    result = {"ok": False, "action": action, "message_vi": str(exc)}

        self._mark_dirty_and_schedule_update(bump_scene=True)
        if self.isSignalConnected(self._scene_updated_signal):
            self.scene_updated.emit(self.get_scene_state())
        return result

    def _fallback_direct_scene_dispatch(
        self,
        action: str,
        params: Dict[str, Any],
        prior_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        scene = self._scene
        if action == "SET_SOLID" and hasattr(scene, "set_solid"):
            resolved = scene.set_solid(str(params.get("kind", "PYRAMID_SABCD")))
            return {"ok": True, "action": action, "message_vi": f"Đã chuyển sang {SOLID_LABELS_VI.get(resolved, resolved)}."}
        if action == "CYCLE_SOLID" and hasattr(scene, "cycle_solid"):
            resolved = scene.cycle_solid()
            return {"ok": True, "action": action, "message_vi": f"Đã đổi sang {SOLID_LABELS_VI.get(resolved, resolved)}."}
        if action in ("ADD_PLANE", "ADD_DEFAULT_PLANE") and hasattr(scene, "add_default_plane"):
            pname = str(params.get("name", "P"))
            scene.add_default_plane(pname)
            return {"ok": True, "action": action, "message_vi": f"Đã thêm mặt phẳng ({pname})."}
        if action in ("SET_CROSS_SECTION_COLOR", "COLOR_CROSS_SECTION") and hasattr(scene, "set_cross_section_color"):
            color = str(params.get("color", "yellow"))
            scene.set_cross_section_color(color)
            if hasattr(scene, "set_cross_section_visible"):
                scene.set_cross_section_visible(True)
            style = resolve_cross_section_style(color)
            return {"ok": True, "action": action, "message_vi": f"Đã tô màu thiết diện: {style['label_vi']}."}
        if action == "ADD_SPHERE" and hasattr(scene, "add_sphere"):
            scene.add_sphere(float(params.get("radius", 1.15)))
            return {"ok": True, "action": action, "message_vi": "Đã thêm mặt cầu (S)."}
        if action == "ROTATE_CAMERA" and hasattr(scene, "rotate_camera"):
            scene.rotate_camera(float(params.get("dyaw_deg", 15.0)), float(params.get("dpitch_deg", 0.0)))
            return {"ok": True, "action": action, "message_vi": "Đã xoay góc nhìn."}
        if action == "ZOOM_CAMERA" and hasattr(scene, "zoom_camera"):
            scene.zoom_camera(float(params.get("factor", 1.15)))
            return {"ok": True, "action": action, "message_vi": "Đã thu phóng góc nhìn."}
        return prior_result

    def build_snapshot_dict(
        self,
        width: Optional[float] = None,
        height: Optional[float] = None,
        dpi_scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        vw = float(width if width is not None else max(320, self.width()))
        vh = float(height if height is not None else max(240, self.height()))
        dpi = float(dpi_scale if dpi_scale is not None else self.devicePixelRatioF())
        with self._scene_lock:
            cache_key = (self._scene_revision, vw, vh, dpi)
            if self._snapshot_cache_key == cache_key and self._last_snapshot:
                return self._last_snapshot

            if hasattr(self._scene, "build_render_snapshot_dict"):
                snapshot = self._scene.build_render_snapshot_dict(vw, vh, dpi)
            else:
                raw = self._scene.build_render_snapshot(vw, vh, dpi)
                snapshot = json.loads(raw) if isinstance(raw, str) else dict(raw)

            self._last_snapshot = snapshot
            self._snapshot_cache_key = cache_key
            self._dirty = False
            return snapshot

    def get_scene_state(self) -> Dict[str, Any]:
        snap = self.build_snapshot_dict()
        edges = snap.get("edges") or []
        visible_edges = sum(1 for e in edges if bool(e.get("visible", True)))
        hidden_edges = len(edges) - visible_edges
        cross_sections = snap.get("cross_sections") or []
        return {
            "render_backend": self._render_backend_name,
            "uses_rust_scene": self._uses_rust_scene,
            "solid_kind": snap.get("solid_kind", ""),
            "solid_label_vi": snap.get("solid_label_vi", ""),
            "camera_yaw_deg": snap.get("camera_yaw_deg", 0.0),
            "camera_pitch_deg": snap.get("camera_pitch_deg", 0.0),
            "camera_zoom": snap.get("camera_zoom", 1.0),
            "vertex_count": len(snap.get("vertices") or []),
            "visible_edge_count": visible_edges,
            "hidden_edge_count": hidden_edges,
            "plane_count": len(snap.get("planes") or []),
            "cross_section_count": len(cross_sections),
            "cross_section_color": self._cross_section_color_key,
            "has_sphere": snap.get("sphere") is not None,
            "camera_dim_alpha": self._camera_dim_alpha,
            "neon_strings_mode": self._neon_strings_mode,
            "fsm_state": self._fsm_state,
            "has_camera_frame": self._camera_frame is not None,
            "last_render_ms": round(self._last_render_ms, 3),
            "snapshot": snap,
        }

    def render_to_image(
        self, width: int = 1280, height: int = 720, *, copy_buffer: bool = False
    ) -> QImage:
        """
        Render a complete AR 3D frame into an offscreen ARGB32 QImage.
        Reuses a pre-allocated frame buffer by default to eliminate 3.7MB/frame
        heap churn during 60+ FPS loops (pass `copy_buffer=True` to keep a
        standalone snapshot image across subsequent renders).
        """
        iw, ih = int(width), int(height)
        if (
            self._offscreen_buf is None
            or self._offscreen_buf.width() != iw
            or self._offscreen_buf.height() != ih
        ):
            self._offscreen_buf = QImage(
                iw, ih, QImage.Format.Format_ARGB32_Premultiplied
            )
        painter = QPainter(self._offscreen_buf)
        try:
            self._paint_frame(painter, float(iw), float(ih), 1.0, skip_default_bg=False)
        finally:
            painter.end()
        return self._offscreen_buf.copy() if copy_buffer else self._offscreen_buf

    def _get_cached_background(self, width: int, height: int) -> QImage:
        if (
            self._bg_cache is not None
            and self._bg_cache[0] == width
            and self._bg_cache[1] == height
        ):
            return self._bg_cache[2]
        bg = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
        p = QPainter(bg)
        bg_grad = QLinearGradient(0.0, 0.0, 0.0, float(height))
        bg_grad.setColorAt(0.0, QColor("#0B1628"))
        bg_grad.setColorAt(1.0, QColor("#070C17"))
        p.fillRect(QRectF(0.0, 0.0, float(width), float(height)), bg_grad)
        p.end()
        self._bg_cache = (width, height, bg)
        return bg

    def _paint_frame(
        self,
        painter: QPainter,
        view_w: float,
        view_h: float,
        dpi_scale: float,
        *,
        skip_default_bg: bool = False,
    ) -> None:
        t0 = time.perf_counter()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # 1. Background: Live Camera Frame or Cached Classroom Deep Slate Gradient
        if self._camera_frame is not None and not self._camera_frame.isNull():
            rx, ry, rw, rh = compute_camera_viewport_rect_fast(
                float(self._camera_frame.width()),
                float(self._camera_frame.height()),
                view_w * dpi_scale,
                view_h * dpi_scale,
                dpi_scale,
            )
            painter.drawImage(QRectF(rx, ry, rw, rh), self._camera_frame)
        elif not skip_default_bg:
            bg_img = self._get_cached_background(int(view_w), int(view_h))
            painter.drawImage(0, 0, bg_img)

        # Optional soothing chalkboard tint for bright classroom projectors
        if self._camera_dim_alpha > 1e-3:
            tint = QColor(COLORS["bg_chalkboard_tint"])
            tint.setAlphaF(self._camera_dim_alpha)
            painter.fillRect(QRectF(0.0, 0.0, view_w, view_h), tint)

        # 2. Fetch projected 3D snapshot (Rust or parity adapter)
        snapshot = self.build_snapshot_dict(view_w, view_h, dpi_scale)

        # 3. Draw Cutting Planes (P) / (MCD) translucent glass quads
        planes = snapshot.get("planes") or []
        for plane in planes:
            quad = [p for p in (plane.get("quad2d") or []) if _is_finite_pt2(p)]
            if len(quad) >= 3:
                poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in quad])
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                painter.setBrush(self._brush_plane_fill)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(poly)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(self._pen_plane_border)
                painter.drawPolygon(poly)
                pname = str(plane.get("name", "P"))
                anchor = QPointF(float(quad[0][0]) + 10.0, float(quad[0][1]) + 20.0)
                self._draw_halo_text(painter, f"({pname})", anchor, self._font_plane, "#7DD3FC")

        # 4. Draw Cross-Section Polygons with vivid color + crisp glowing outline
        cross_sections = snapshot.get("cross_sections") or []
        for cs in cross_sections:
            pts = [p for p in (cs.get("points2d") or []) if _is_finite_pt2(p)]
            if len(pts) >= 3:
                r, g, b, a = _normalize_rgba_tuple(cs.get("color_rgba") or (250, 204, 21, 142))
                poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in pts])
                painter.setBrush(QColor(r, g, b, max(85, min(200, a))))
                painter.setPen(QPen(QColor(r, g, b, 245), 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.BevelJoin))
                painter.drawPolygon(poly)

        # 5. Draw Sphere wireframe & exact plane-sphere intersection circles
        sphere = snapshot.get("sphere")
        if isinstance(sphere, dict):
            raw_c2d = sphere.get("center2d")
            center2d = raw_c2d if _is_finite_pt2(raw_c2d) else [view_w * 0.5, view_h * 0.5]
            raw_rad = sphere.get("radius_px")
            try:
                radius_px = float(raw_rad) if raw_rad is not None and math.isfinite(float(raw_rad)) else 90.0
            except (TypeError, ValueError):
                radius_px = 90.0
            radius_px = max(2.0, min(max(view_w, view_h) * 4.0, radius_px))
            sc_pt = QPointF(float(center2d[0]), float(center2d[1]))

            s_grad = QRadialGradient(
                QPointF(sc_pt.x() - radius_px * 0.3, sc_pt.y() - radius_px * 0.3),
                max(10.0, radius_px * 1.35),
            )
            s_grad.setColorAt(0.0, QColor(125, 211, 252, 72))
            s_grad.setColorAt(0.7, QColor(56, 189, 248, 28))
            s_grad.setColorAt(1.0, QColor(15, 23, 42, 16))
            painter.setBrush(s_grad)
            painter.setPen(self._pen_sphere_outline)
            painter.drawEllipse(sc_pt, radius_px, radius_px)

            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(self._pen_sphere_wire)
            for ring in sphere.get("wireframe_rings2d") or []:
                valid_ring = [p for p in ring if _is_finite_pt2(p)]
                if len(valid_ring) >= 3:
                    ring_poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in valid_ring])
                    painter.drawPolygon(ring_poly)

            sec_r, sec_g, sec_b, sec_a = _normalize_rgba_tuple(
                resolve_cross_section_style(self._cross_section_color_key)["rgba"]  # type: ignore[arg-type]
            )
            painter.setBrush(QColor(sec_r, sec_g, sec_b, max(70, min(160, sec_a))))
            painter.setPen(QPen(QColor(sec_r, sec_g, sec_b, 250), 2.8))
            for circ in sphere.get("circle_intersections2d") or []:
                valid_circ = [p for p in circ if _is_finite_pt2(p)]
                if len(valid_circ) >= 3:
                    circ_poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in valid_circ])
                    painter.drawPolygon(circ_poly)

        # 6. Draw Textbook Edges via batched QLineF: Dashed hidden first, Solid visible on top
        hidden_lines: List[QLineF] = []
        solid_lines: List[QLineF] = []
        aux_lines: List[QLineF] = []

        for edge in snapshot.get("edges") or []:
            p1 = edge.get("p1_2d")
            p2 = edge.get("p2_2d")
            if not _is_finite_pt2(p1) or not _is_finite_pt2(p2):
                continue
            line = QLineF(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]))
            visible = bool(edge.get("visible", True))
            kind = str(edge.get("kind", "solid"))
            if not visible:
                hidden_lines.append(line)
            elif kind in (
                "segment",
                "line",
                "extension",
                "custom_segment",
                "infinite_line",
                "extended_edge",
            ):
                aux_lines.append(line)
            else:
                solid_lines.append(line)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        if hidden_lines:
            painter.setPen(self._pen_edge_hidden)
            painter.drawLines(hidden_lines)
        if solid_lines:
            painter.setPen(self._pen_edge_solid_glow)
            painter.drawLines(solid_lines)
            painter.setPen(self._pen_edge_solid)
            painter.drawLines(solid_lines)
        if aux_lines:
            painter.setPen(self._pen_edge_aux)
            painter.drawLines(aux_lines)

        solid_count = len(solid_lines) + len(aux_lines)
        dashed_count = len(hidden_lines)

        # 7. Vertices & Cached Haloed Billboard Labels
        vertices = [v for v in (snapshot.get("vertices") or []) if isinstance(v, dict) and _is_finite_pt2(v.get("screen2d"))]
        if vertices:
            cx_avg = sum(float(v["screen2d"][0]) for v in vertices) / len(vertices)
            cy_avg = sum(float(v["screen2d"][1]) for v in vertices) / len(vertices)
        else:
            cx_avg, cy_avg = view_w * 0.5, view_h * 0.5

        for v in vertices:
            sx, sy = float(v["screen2d"][0]), float(v["screen2d"][1])
            is_special = bool(v.get("is_special", False))
            dot_color = QColor("#FACC15") if is_special else QColor("#F8FAFC")
            halo_color = QColor(250, 204, 21, 120) if is_special else QColor(56, 189, 248, 120)

            pt = QPointF(sx, sy)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo_color)
            painter.drawEllipse(pt, 7.2 if is_special else 5.8, 7.2 if is_special else 5.8)
            painter.setBrush(dot_color)
            painter.drawEllipse(pt, 3.4 if is_special else 2.8, 3.4 if is_special else 2.8)

            dx = sx - cx_avg
            dy = sy - cy_avg
            dist = math.hypot(dx, dy)
            if dist > 1e-3:
                ox = (dx / dist) * 18.0
                oy = (dy / dist) * 18.0
            else:
                ox, oy = 12.0, -14.0
            label_pos = QPointF(sx + ox - 5.0, sy + oy + 5.0)
            self._draw_halo_text(
                painter,
                str(v.get("label", "")),
                label_pos,
                self._font_vertex,
                "#FDE047" if is_special else "#F8FAFC",
            )

        # 8. Cached Teacher Solid Title Pill (Vietnamese only, zero jargon)
        solid_title = str(snapshot.get("solid_label_vi", ""))
        if solid_title:
            self._draw_title_pill(painter, solid_title, 18.0, 18.0)

        # 9. Neon Hands & 2-Hand Neon Strings Overlay (reusing mapped coordinates)
        phase_sec = time.perf_counter() - self._start_time_sec
        hands_drawn = 0
        string_pairs_drawn = 0
        left_mapped: Optional[List[Tuple[float, float, float]]] = None
        right_mapped: Optional[List[Tuple[float, float, float]]] = None

        if self._left_hand is not None:
            res_l = self._hand_renderer.render_hand(
                painter,
                self._left_hand,
                fsm_state=self._fsm_state,
                cam_size=self._hands_cam_size,
                view_size=(view_w, view_h),
                mirror=True,
                dpi_scale=dpi_scale,
                normalized=self._hands_normalized,
                phase_sec=phase_sec,
            )
            if res_l.get("drawn"):
                hands_drawn += 1
                left_mapped = res_l.get("mapped_points")

        if self._right_hand is not None:
            res_r = self._hand_renderer.render_hand(
                painter,
                self._right_hand,
                fsm_state=self._fsm_state,
                cam_size=self._hands_cam_size,
                view_size=(view_w, view_h),
                mirror=True,
                dpi_scale=dpi_scale,
                normalized=self._hands_normalized,
                phase_sec=phase_sec,
            )
            if res_r.get("drawn"):
                hands_drawn += 1
                right_mapped = res_r.get("mapped_points")

        show_strings = (
            self._left_hand is not None
            and self._right_hand is not None
            and (
                self._neon_strings_mode
                or self._fsm_state.strip().upper() == "NEON_STRINGS"
            )
        )
        if show_strings:
            str_res = self._strings_renderer.render_strings(
                painter,
                self._left_hand,
                self._right_hand,
                cam_size=self._hands_cam_size,
                view_size=(view_w, view_h),
                mirror=True,
                dpi_scale=dpi_scale,
                normalized=self._hands_normalized,
                phase_sec=phase_sec,
                left_mapped=left_mapped,
                right_mapped=right_mapped,
            )
            string_pairs_drawn = int(str_res.get("pairs_drawn", 0))

        self._last_render_ms = (time.perf_counter() - t0) * 1000.0
        self._last_paint_stats = {
            "solid_edges_drawn": solid_count,
            "dashed_edges_drawn": dashed_count,
            "cross_sections_drawn": len(cross_sections),
            "planes_drawn": len(planes),
            "hands_drawn": hands_drawn,
            "neon_string_pairs_drawn": string_pairs_drawn,
            "solid_pen_style": self._pen_edge_solid.style(),
            "hidden_pen_style": self._pen_edge_hidden.style(),
            "render_ms": round(self._last_render_ms, 3),
        }

    def _draw_halo_text(
        self,
        painter: QPainter,
        text: str,
        pos: QPointF,
        font: QFont,
        fg_hex: str,
    ) -> None:
        if not text:
            return
        cache_key = (text, fg_hex, font.pixelSize())
        sprite = self._halo_label_cache.get(cache_key)
        if sprite is None:
            fm = QFontMetricsF(font)
            tw = int(math.ceil(fm.horizontalAdvance(text))) + 10
            th = int(math.ceil(fm.height())) + 10
            ascent = fm.ascent()
            sprite = QImage(tw, th, QImage.Format.Format_ARGB32_Premultiplied)
            sprite.fill(Qt.GlobalColor.transparent)
            sp = QPainter(sprite)
            sp.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            sp.setFont(font)
            base_x, base_y = 5.0, 5.0 + ascent
            sp.setPen(QColor(7, 11, 20, 235))
            for ox, oy in (
                (-1.5, 0.0), (1.5, 0.0), (0.0, -1.5), (0.0, 1.5),
                (-1.2, -1.2), (1.2, 1.2), (-1.2, 1.2), (1.2, -1.2),
            ):
                sp.drawText(QPointF(base_x + ox, base_y + oy), text)
            sp.setPen(QColor(fg_hex))
            sp.drawText(QPointF(base_x, base_y), text)
            sp.end()
            self._halo_label_cache[cache_key] = sprite
        painter.drawImage(
            QPointF(pos.x() - 5.0, pos.y() - sprite.height() * 0.72),
            sprite,
        )

    def _draw_title_pill(
        self, painter: QPainter, title: str, x: float, y: float
    ) -> None:
        pill = self._title_pill_cache.get(title)
        if pill is None:
            fm = QFontMetricsF(self._font_badge)
            pw = int(math.ceil(fm.horizontalAdvance(title))) + 30
            ph = int(math.ceil(fm.height())) + 16
            pill = QImage(pw, ph, QImage.Format.Format_ARGB32_Premultiplied)
            pill.fill(Qt.GlobalColor.transparent)
            sp = QPainter(pill)
            sp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            sp.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            sp.setFont(self._font_badge)
            rect = QRectF(0.5, 0.5, pw - 1.0, ph - 1.0)
            sp.setBrush(QColor(15, 23, 42, 218))
            sp.setPen(QPen(QColor(148, 163, 184, 95), 1.0))
            sp.drawRoundedRect(rect, 10.0, 10.0)
            sp.setPen(QColor(COLORS["text_primary"]))
            sp.drawText(rect, Qt.AlignmentFlag.AlignCenter, title)
            sp.end()
            self._title_pill_cache[title] = pill
        painter.drawImage(QPointF(x, y), pill)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_last_pos = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._drag_last_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            pos = event.position()
            dx = pos.x() - self._drag_last_pos.x()
            dy = pos.y() - self._drag_last_pos.y()
            self._drag_last_pos = pos
            if hasattr(self._scene, "rotate_camera"):
                self._scene.rotate_camera(dx * 0.45, dy * 0.35)
                self._scene_revision += 1
                self._surface.update()
                if self.isSignalConnected(self._scene_updated_signal):
                    self.scene_updated.emit(self.get_scene_state())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_last_pos = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        delta = event.angleDelta().y()
        if delta != 0 and hasattr(self._scene, "zoom_camera"):
            factor = 1.10 if delta > 0 else (1.0 / 1.10)
            self._scene.zoom_camera(factor)
            self._scene_revision += 1
            self._surface.update()
            if self.isSignalConnected(self._scene_updated_signal):
                self.scene_updated.emit(self.get_scene_state())
            event.accept()
            return
        super().wheelEvent(event)


__all__ = [
    "SOLID_ORDER",
    "SOLID_LABELS_VI",
    "AR3DGeometryViewport",
]
