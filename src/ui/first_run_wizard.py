#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3-Step First-Run Teacher Wizard (`src/ui/first_run_wizard.py`) for AirTeach AI.

Warm, high-contrast Vietnamese onboarding shown on first launch with an always-accessible
"Để sau, vào dạy ngay" escape button on every step so teachers are never delayed before class.

Steps:
1. Kiểm tra Máy ảnh & Micro (real non-blocking QThread hardware probe)
2. Cài đặt Trợ lý Giọng nói & Trí tuệ Nhân tạo (real RAM/CPU probe + Light/Standard tier recommendation)
3. 4 Cử chỉ Tay Cơ bản (4 custom QPainter vector cards + "Bắt đầu tiết học")
"""

from __future__ import annotations

import ctypes
import importlib
import logging
import os
import platform
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

LOGGER = logging.getLogger("airteach.first_run_wizard")

FIRST_RUN_WIZARD_KEY = "first_run_wizard_done"

TIER_LIGHT = "LIGHT"
TIER_STANDARD = "STANDARD"
RAM_STANDARD_THRESHOLD_GB = 8.0

# Mirror Worker 2's forbidden technical jargon list to guarantee 100% clean teacher-facing copy
FORBIDDEN_UI_JARGON: Tuple[str, ...] = (
    "ONNX",
    "GGUF",
    "PyO3",
    "DPAPI",
    "Argon2id",
    "WASM",
    "LLM",
    "API",
    "Ring Buffer",
    "FSM",
    "VAD",
)

# Classroom Dark Glassmorphism Palette (high contrast >= 4.5:1 for projectors)
BG_CANVAS = "#0B1222"
SURFACE_CARD = "#162238"
SURFACE_ELEVATED = "#1E2E4A"
BORDER_SUBTLE = "#334155"
BORDER_ACTIVE = "#38BDF8"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#00F5D4"
ACCENT_YELLOW = "#FACC15"
ACCENT_PURPLE = "#C084FC"
ACCENT_CORAL = "#FB7185"
ACCENT_EMERALD = "#10B981"
ACCENT_AMBER = "#F59E0B"
BTN_PRIMARY_BG = "#0EA5E9"
BTN_PRIMARY_HOVER = "#38BDF8"


def find_forbidden_ui_jargon(text: str) -> List[str]:
    """Return any forbidden internal technical terms found in visible UI text."""
    if not text:
        return []
    found: List[str] = []
    for term in FORBIDDEN_UI_JARGON:
        if " " in term:
            if term.lower() in text.lower():
                found.append(term)
        else:
            pattern = r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])"
            if re.search(pattern, text, flags=re.IGNORECASE):
                found.append(term)
    return found


def should_show_first_run_wizard(settings_dict: Optional[Mapping[str, Any]]) -> bool:
    """Return True when the first-run teacher wizard has not been completed or skipped yet."""
    if not settings_dict:
        return True
    raw_val = settings_dict.get(FIRST_RUN_WIZARD_KEY)
    if isinstance(raw_val, bool):
        return not raw_val
    if isinstance(raw_val, (int, float)):
        return raw_val == 0
    if isinstance(raw_val, str):
        return raw_val.strip().lower() not in ("true", "1", "yes", "done")
    return True


def mark_first_run_wizard_done(
    settings_dict: Optional[Dict[str, Any]] = None,
    *,
    skipped: bool = False,
    requested_tier: Optional[str] = None,
) -> Dict[str, Any]:
    """Update settings dictionary in-place (or return a new one) marking the wizard finished."""
    target: Dict[str, Any] = settings_dict if settings_dict is not None else {}
    target[FIRST_RUN_WIZARD_KEY] = True
    target["first_run_wizard_skipped"] = bool(skipped)
    if requested_tier:
        target["requested_ai_tier"] = str(requested_tier)
    return target


def recommend_ai_tier_for_ram(total_ram_gb: float) -> Tuple[str, str, str]:
    """
    Choose Light vs Standard offline assistant package based on total RAM.

    Returns:
        (tier_code, tier_title_vi, tier_reason_vi)
    """
    if total_ram_gb < RAM_STANDARD_THRESHOLD_GB:
        return (
            TIER_LIGHT,
            "Gói Nhẹ cho laptop văn phòng",
            "Phù hợp máy tính dưới 8 GB RAM — khởi động nhanh, tiết kiệm bộ nhớ khi mở nhiều tài liệu dạy học.",
        )
    return (
        TIER_STANDARD,
        "Gói Chuẩn",
        "Phù hợp máy tính từ 8 GB RAM trở lên — hiểu lệnh tự nhiên chính xác hơn và hỗ trợ phân tích bài giảng đa bước.",
    )


@dataclass(frozen=True)
class HardwareCheckResult:
    camera_count: int
    camera_indices: Tuple[int, ...]
    mic_count: int
    default_mic_name: str
    camera_note: str
    mic_note: str


@dataclass(frozen=True)
class SystemCapability:
    total_ram_gb: float
    available_ram_gb: float
    cpu_cores: int
    cpu_label: str
    recommended_tier: str
    recommended_title_vi: str
    recommended_reason_vi: str


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _probe_windows_memory_gb() -> Tuple[float, float]:
    """Query real physical RAM (total, available) in GiB via Windows GlobalMemoryStatusEx."""
    if sys.platform == "win32":
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            gib = float(1024 ** 3)
            return (
                round(status.ullTotalPhys / gib, 2),
                round(status.ullAvailPhys / gib, 2),
            )
    # POSIX fallback via sysconf if ever executed outside Windows
    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            total_gb = round((page_size * phys_pages) / float(1024 ** 3), 2)
            return total_gb, round(total_gb * 0.5, 2)
        except (ValueError, OSError) as exc:
            LOGGER.warning("sysconf memory probe failed: %s", exc)
    return 4.0, 2.0


def _try_external_hardware_probe() -> Optional[Tuple[float, float, int]]:
    """
    Use `src.ai.hardware_probe` when available from the AI subsystem;
    returns (total_ram_gb, available_ram_gb, cpu_cores) or None.
    """
    try:
        mod = importlib.import_module("src.ai.hardware_probe")
    except ImportError:
        return None
    except Exception as exc:
        LOGGER.debug("Optional src.ai.hardware_probe import note: %s", exc)
        return None

    for fn_name in ("probe_hardware", "detect_hardware", "get_hardware_profile", "scan_hardware"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            try:
                info = fn()
                if isinstance(info, Mapping):
                    total = float(info.get("total_ram_gb", 0.0) or 0.0)
                    avail = float(info.get("available_ram_gb", info.get("avail_ram_gb", 0.0)) or 0.0)
                    cores = int(info.get("cpu_cores", info.get("cpu_count", 0)) or 0)
                else:
                    total = float(getattr(info, "total_ram_gb", 0.0) or 0.0)
                    avail = float(
                        getattr(info, "available_ram_gb", getattr(info, "avail_ram_gb", 0.0)) or 0.0
                    )
                    cores = int(getattr(info, "cpu_cores", getattr(info, "cpu_count", 0)) or 0)
                if total > 0.0 and cores > 0:
                    return (round(total, 2), round(avail if avail > 0.0 else total * 0.4, 2), cores)
            except Exception as exc:
                LOGGER.warning("src.ai.hardware_probe.%s failed, using direct probe: %s", fn_name, exc)
    return None


def probe_system_capability() -> SystemCapability:
    """Detect real RAM & CPU capability and compute recommended offline assistant package."""
    external = _try_external_hardware_probe()
    if external is not None:
        total_gb, avail_gb, cores = external
    else:
        total_gb, avail_gb = _probe_windows_memory_gb()
        cores = max(1, int(os.cpu_count() or 2))

    raw_cpu = (platform.processor() or "").strip()
    cpu_label = f"{cores} luồng xử lý" if not raw_cpu else f"{cores} luồng xử lý"
    tier, title_vi, reason_vi = recommend_ai_tier_for_ram(total_gb)

    return SystemCapability(
        total_ram_gb=total_gb,
        available_ram_gb=avail_gb,
        cpu_cores=cores,
        cpu_label=cpu_label,
        recommended_tier=tier,
        recommended_title_vi=title_vi,
        recommended_reason_vi=reason_vi,
    )


def probe_cameras_and_microphones(
    max_camera_index: int = 3,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> HardwareCheckResult:
    """
    Perform a real hardware check of connected webcams (OpenCV) and microphones (sounddevice).
    Safe to run inside a background QThread; never blocks the Qt UI thread.
    """
    found_cams: List[int] = []
    cam_note = ""

    try:
        import cv2  # Local import keeps startup responsive

        if hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
            try:
                cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
            except Exception as exc:
                LOGGER.debug("Unable to quiet OpenCV log level: %s", exc)

        backend = getattr(cv2, "CAP_DSHOW", 0) if sys.platform == "win32" else 0
        consecutive_misses = 0
        for idx in range(max_camera_index):
            if is_cancelled is not None and is_cancelled():
                break
            cap = None
            opened = False
            try:
                cap = cv2.VideoCapture(idx, backend) if backend else cv2.VideoCapture(idx)
                opened = bool(cap is not None and cap.isOpened())
                if not opened and backend:
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(idx)
                    opened = bool(cap is not None and cap.isOpened())
                if opened:
                    found_cams.append(idx)
                    consecutive_misses = 0
                else:
                    consecutive_misses += 1
                    if consecutive_misses >= 2:
                        break
            except Exception as exc:
                LOGGER.debug("Camera probe index %d failed: %s", idx, exc)
                consecutive_misses += 1
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception as exc:
                        LOGGER.debug("Camera release index %d warning: %s", idx, exc)
    except Exception as exc:
        LOGGER.warning("Camera subsystem probe error: %s", exc)
        cam_note = "Không thể truy cập bộ điều khiển máy ảnh trên thiết bị này."

    mic_count = 0
    default_mic_name = ""
    mic_note = ""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        input_devices = [
            dev for dev in devices if int(dev.get("max_input_channels", 0) or 0) > 0
        ]
        mic_count = len(input_devices)
        if mic_count > 0:
            try:
                default_in = sd.query_devices(kind="input")
                default_mic_name = str(default_in.get("name", "")).strip()
            except Exception as exc:
                LOGGER.debug("Default input device lookup note: %s", exc)
                default_mic_name = str(input_devices[0].get("name", "")).strip()
    except Exception as exc:
        LOGGER.warning("Microphone subsystem probe error: %s", exc)
        mic_note = "Chưa tìm thấy thiết bị thu âm đang hoạt động."

    return HardwareCheckResult(
        camera_count=len(found_cams),
        camera_indices=tuple(found_cams),
        mic_count=mic_count,
        default_mic_name=default_mic_name,
        camera_note=cam_note,
        mic_note=mic_note,
    )


class HardwareCheckWorker(QThread):
    """Non-blocking background worker probing real webcams & microphones."""

    result_ready = Signal(object)

    def __init__(
        self,
        probe_fn: Optional[Callable[[], HardwareCheckResult]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._probe_fn = probe_fn

    def run(self) -> None:
        try:
            if self._probe_fn is not None:
                result = self._probe_fn()
            else:
                result = probe_cameras_and_microphones(is_cancelled=self.isInterruptionRequested)
        except Exception as exc:
            LOGGER.warning("HardwareCheckWorker failed: %s", exc)
            result = HardwareCheckResult(
                camera_count=0,
                camera_indices=(),
                mic_count=0,
                default_mic_name="",
                camera_note="Không thể kiểm tra máy ảnh lúc này.",
                mic_note="Không thể kiểm tra micro lúc này.",
            )
        if not self.isInterruptionRequested():
            self.result_ready.emit(result)


class GestureIllustrationWidget(QWidget):
    """Custom QPainter vector illustration for each of the 4 core teacher hand gestures."""

    def __init__(self, gesture_kind: str, accent_hex: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.gesture_kind = gesture_kind
        self.accent = QColor(accent_hex)
        self.setFixedSize(116, 88)

    @staticmethod
    def _draw_hand(
        p: QPainter,
        cx: float,
        cy: float,
        scale: float,
        pose: str,
        accent: QColor,
        mirror: bool = False,
    ) -> None:
        p.save()
        p.translate(cx, cy)
        p.scale(-scale if mirror else scale, scale)

        palm_fill = QColor(accent.red(), accent.green(), accent.blue(), 52)
        palm_pen = QPen(accent, 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        curled_pen = QPen(QColor(TEXT_MUTED), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)

        # Palm base
        p.setBrush(palm_fill)
        p.setPen(palm_pen)
        p.drawRoundedRect(QRectF(-13.0, -1.0, 26.0, 23.0), 7.0, 7.0)

        fx = (-9.0, -3.0, 3.0, 9.0)
        flen = (22.0, 24.5, 21.0, 16.5)
        fspread = (-2.6, -0.6, 1.4, 3.4)

        if pose == "PINCH":
            p.setPen(palm_pen)
            p.setBrush(Qt.NoBrush)
            p.drawLine(QPointF(-13.0, 10.0), QPointF(-17.5, -3.0))
            p.drawLine(QPointF(-17.5, -3.0), QPointF(-9.5, -14.5))
            p.drawLine(QPointF(fx[0], -1.0), QPointF(-7.5, -14.5))

            # Glowing pinch contact spark
            p.setBrush(QColor(ACCENT_YELLOW))
            p.setPen(QPen(QColor("#FFFFFF"), 1.2))
            p.drawEllipse(QPointF(-8.5, -14.8), 4.2, 4.2)

            p.setBrush(QColor(22, 34, 56, 215))
            p.setPen(curled_pen)
            for i in (1, 2, 3):
                p.drawRoundedRect(QRectF(fx[i] - 2.4, -6.0, 4.8, 7.5), 2.3, 2.3)
        else:
            if pose == "POINTER":
                ext = (True, True, False, False)
                thumb_out = False
            elif pose == "OPEN_PALM":
                ext = (True, True, True, True)
                thumb_out = True
            else:  # GRAB_3D
                ext = (True, True, True, False)
                thumb_out = True

            if thumb_out:
                p.setPen(QPen(accent, 3.8, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(-12.5, 11.0), QPointF(-21.5, 1.0))
            else:
                p.setBrush(QColor(22, 34, 56, 215))
                p.setPen(curled_pen)
                p.drawRoundedRect(QRectF(-13.5, 4.5, 10.0, 5.4), 2.6, 2.6)

            for i in range(4):
                if ext[i]:
                    spread = fspread[i] * (1.7 if pose == "POINTER" else 1.0)
                    tip = QPointF(fx[i] + spread, -1.0 - flen[i])
                    p.setPen(QPen(accent, 3.9, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(fx[i], -1.0), tip)
                    p.setBrush(QColor("#FFFFFF"))
                    p.setPen(Qt.NoPen)
                    p.drawEllipse(tip, 1.8, 1.8)
                else:
                    p.setBrush(QColor(22, 34, 56, 215))
                    p.setPen(curled_pen)
                    p.drawRoundedRect(QRectF(fx[i] - 2.4, -6.5, 4.8, 7.2), 2.2, 2.2)

        p.restore()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(2.0, 2.0, self.width() - 4.0, self.height() - 4.0)
        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor("#0F1A30"))
        grad.setColorAt(1.0, QColor("#172542"))
        p.setBrush(QBrush(grad))
        p.setPen(QPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 110), 1.4))
        p.drawRoundedRect(rect, 12.0, 12.0)

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        kind = self.gesture_kind

        if kind == "POINTER":
            # 1 or 2 fingers pointing + glowing yellow board target cursor
            self._draw_hand(p, cx - 12.0, cy + 16.0, 1.05, "POINTER", self.accent)
            target = QPointF(cx + 26.0, 24.0)
            p.setBrush(QColor(250, 204, 21, 35))
            p.setPen(QPen(QColor(ACCENT_YELLOW), 1.8))
            p.drawEllipse(target, 11.0, 11.0)
            p.setBrush(QColor(ACCENT_YELLOW))
            p.setPen(Qt.NoPen)
            p.drawEllipse(target, 3.6, 3.6)
        elif kind == "PINCH_DRAW":
            # Pinch gesture + flowing smooth neon ink stroke
            self._draw_hand(p, 38.0, 56.0, 1.02, "PINCH", self.accent, mirror=True)
            stroke = QPainterPath(QPointF(48.0, 40.0))
            stroke.cubicTo(QPointF(62.0, 16.0), QPointF(78.0, 52.0), QPointF(102.0, 22.0))
            p.setPen(QPen(QColor(0, 245, 212, 70), 7.0, Qt.SolidLine, Qt.RoundCap))
            p.setBrush(Qt.NoBrush)
            p.drawPath(stroke)
            p.setPen(QPen(self.accent, 2.8, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(stroke)
        elif kind == "OPEN_ERASE":
            # 5-finger open palm + glowing dashed rose eraser aura
            p.setBrush(QColor(251, 113, 133, 32))
            p.setPen(QPen(QColor(ACCENT_CORAL), 1.8, Qt.DashLine))
            p.drawEllipse(QPointF(cx, cy), 32.0, 32.0)
            self._draw_hand(p, cx + 2.0, cy + 16.0, 0.96, "OPEN_PALM", self.accent)
        else:  # TWO_HAND_3D
            # Two hands flanking a glowing 3D wireframe pyramid/prism with orbit arrow
            self._draw_hand(p, 25.0, 58.0, 0.72, "GRAB_3D", self.accent, mirror=False)
            self._draw_hand(p, 91.0, 58.0, 0.72, "GRAB_3D", self.accent, mirror=True)

            # Mini 3D pyramid S.ABCD in center
            apex = QPointF(cx, 15.0)
            p_l = QPointF(cx - 17.0, 41.0)
            p_f = QPointF(cx + 2.0, 49.0)
            p_r = QPointF(cx + 18.0, 38.0)
            p_b = QPointF(cx - 1.0, 31.0)

            p.setPen(QPen(QColor(ACCENT_CYAN), 1.2, Qt.DashLine))
            p.drawLine(apex, p_b)
            p.drawLine(p_l, p_b)
            p.drawLine(p_b, p_r)

            p.setBrush(QColor(192, 132, 252, 48))
            p.setPen(QPen(QColor("#E9D5FF"), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolygon(QPolygonF([apex, p_l, p_f]))
            p.drawPolygon(QPolygonF([apex, p_f, p_r]))

            # Curved orbit arrow beneath 3D solid
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(ACCENT_YELLOW), 1.6, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(QRectF(cx - 20.0, 52.0, 40.0, 16.0), 205 * 16, 130 * 16)
        p.end()


class FirstRunTeacherWizard(QDialog):
    """
    3-Step Vietnamese First-Run Onboarding Wizard for AirTeach AI teachers.

    Signals:
        request_download_tier(str): Emitted with "LIGHT" or "STANDARD" when the teacher
            clicks 1-click "Tải gói đề xuất ngay" on Step 2.
        wizard_completed(dict): Emitted with updated settings when finished ("Bắt đầu tiết học").
        wizard_skipped(dict): Emitted with updated settings when skipped ("Để sau, vào dạy ngay").
    """

    request_download_tier = Signal(str)
    wizard_completed = Signal(dict)
    wizard_skipped = Signal(dict)

    TOTAL_STEPS = 3

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        settings_dict: Optional[Dict[str, Any]] = None,
        on_save_settings: Optional[Callable[[Dict[str, Any]], None]] = None,
        auto_start_probe: bool = True,
        hardware_probe_fn: Optional[Callable[[], HardwareCheckResult]] = None,
        system_capability: Optional[SystemCapability] = None,
    ) -> None:
        super().__init__(parent)
        self._settings: Dict[str, Any] = settings_dict if settings_dict is not None else {}
        self._on_save_settings = on_save_settings
        self._hardware_probe_fn = hardware_probe_fn
        self._hw_worker: Optional[HardwareCheckWorker] = None
        self.last_hardware_result: Optional[HardwareCheckResult] = None
        self.system_capability: SystemCapability = system_capability or probe_system_capability()
        self.selected_tier: str = self.system_capability.recommended_tier
        self.requested_download_tier: Optional[str] = None
        self.was_skipped: bool = False
        self.was_completed: bool = False

        self.setWindowTitle("Chào mừng đến với AirTeach AI — Thiết lập nhanh cho tiết học")
        self.setMinimumSize(780, 560)
        self.resize(840, 610)
        self.setModal(True)

        self._apply_stylesheet()
        self._build_ui()
        self._go_to_step(0)

        if auto_start_probe:
            self.start_hardware_check()

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {BG_CANVAS};
                color: {TEXT_PRIMARY};
                font-family: "Noto Sans", "Segoe UI", sans-serif;
                font-size: 14px;
            }}
            QLabel {{
                color: {TEXT_PRIMARY};
                background: transparent;
            }}
            QFrame#HeaderBar {{
                background-color: {SURFACE_CARD};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 14px;
            }}
            QFrame#CardFrame {{
                background-color: {SURFACE_CARD};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 14px;
            }}
            QFrame#TierCard {{
                background-color: {SURFACE_CARD};
                border: 2px solid {BORDER_SUBTLE};
                border-radius: 14px;
            }}
            QFrame#TierCard[selected="true"] {{
                background-color: {SURFACE_ELEVATED};
                border: 2px solid {ACCENT_CYAN};
            }}
            QLabel#StepBadge {{
                background-color: #1E3A5F;
                color: #7DD3FC;
                border: 1px solid #38BDF8;
                border-radius: 11px;
                padding: 4px 12px;
                font-weight: 700;
                font-size: 12px;
            }}
            QLabel#StatusChecking {{
                background-color: #1E293B;
                color: #93C5FD;
                border: 1px solid #3B82F6;
                border-radius: 10px;
                padding: 4px 12px;
                font-weight: 700;
            }}
            QLabel#StatusOk {{
                background-color: #064E3B;
                color: #6EE7B7;
                border: 1px solid {ACCENT_EMERALD};
                border-radius: 10px;
                padding: 4px 12px;
                font-weight: 700;
            }}
            QLabel#StatusWarn {{
                background-color: #451A03;
                color: #FDE68A;
                border: 1px solid {ACCENT_AMBER};
                border-radius: 10px;
                padding: 4px 12px;
                font-weight: 700;
            }}
            QLabel#RecommendPill {{
                background-color: #064E3B;
                color: #6EE7B7;
                border: 1px solid {ACCENT_EMERALD};
                border-radius: 9px;
                padding: 3px 10px;
                font-size: 12px;
                font-weight: 700;
            }}
            QPushButton#BtnPrimary {{
                background-color: {BTN_PRIMARY_BG};
                color: #04101E;
                border: none;
                border-radius: 10px;
                padding: 10px 22px;
                font-size: 14px;
                font-weight: 700;
                min-height: 22px;
            }}
            QPushButton#BtnPrimary:hover {{
                background-color: {BTN_PRIMARY_HOVER};
            }}
            QPushButton#BtnDownload {{
                background-color: {ACCENT_EMERALD};
                color: #031A12;
                border: none;
                border-radius: 10px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: 700;
                min-height: 22px;
            }}
            QPushButton#BtnDownload:hover {{
                background-color: #34D399;
            }}
            QPushButton#BtnSkip {{
                background-color: transparent;
                color: #FDE047;
                border: 1.5px solid #FACC15;
                border-radius: 10px;
                padding: 10px 18px;
                font-size: 14px;
                font-weight: 700;
                min-height: 22px;
            }}
            QPushButton#BtnSkip:hover {{
                background-color: rgba(250, 204, 21, 0.14);
            }}
            QPushButton#BtnSecondary {{
                background-color: {SURFACE_ELEVATED};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 10px;
                padding: 10px 18px;
                font-size: 14px;
                font-weight: 600;
                min-height: 22px;
            }}
            QPushButton#BtnSecondary:hover {{
                border-color: {BORDER_ACTIVE};
            }}
            """
        )

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(24, 20, 24, 20)
        root_layout.setSpacing(16)

        # Header with step indicator & warm teacher greeting
        header = QFrame(self)
        header.setObjectName("HeaderBar")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(18, 14, 18, 14)
        h_layout.setSpacing(14)

        title_col = QVBoxLayout()
        title_col.setSpacing(4)
        self.header_title = QLabel("Thiết lập nhanh AirTeach AI", header)
        title_font = QFont("Noto Sans", 16)
        title_font.setBold(True)
        self.header_title.setFont(title_font)

        self.header_subtitle = QLabel(
            "Chỉ mất chưa đầy 1 phút để kiểm tra thiết bị và sẵn sàng giảng dạy trên lớp.",
            header,
        )
        self.header_subtitle.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 13px;")
        title_col.addWidget(self.header_title)
        title_col.addWidget(self.header_subtitle)
        h_layout.addLayout(title_col, 1)

        self.step_pill = QLabel("Bước 1 / 3", header)
        self.step_pill.setObjectName("StepBadge")
        self.step_pill.setAlignment(Qt.AlignCenter)
        h_layout.addWidget(self.step_pill, 0, Qt.AlignVCenter)

        root_layout.addWidget(header)

        # Stacked 3-step pages
        self.stack = QStackedWidget(self)
        self.page_hardware = self._build_step1_hardware()
        self.page_ai_package = self._build_step2_ai_package()
        self.page_gestures = self._build_step3_gestures()

        self.stack.addWidget(self.page_hardware)
        self.stack.addWidget(self.page_ai_package)
        self.stack.addWidget(self.page_gestures)
        root_layout.addWidget(self.stack, 1)

        # Footer action bar — prominent "Để sau, vào dạy ngay" stays visible on EVERY step
        footer = QHBoxLayout()
        footer.setSpacing(12)

        self.skip_btn = QPushButton("Để sau, vào dạy ngay", self)
        self.skip_btn.setObjectName("BtnSkip")
        self.skip_btn.setCursor(Qt.PointingHandCursor)
        self.skip_btn.clicked.connect(self._on_skip_now)
        footer.addWidget(self.skip_btn)

        footer.addStretch(1)

        self.back_btn = QPushButton("Quay lại", self)
        self.back_btn.setObjectName("BtnSecondary")
        self.back_btn.setCursor(Qt.PointingHandCursor)
        self.back_btn.clicked.connect(self._on_prev_step)
        footer.addWidget(self.back_btn)

        self.next_btn = QPushButton("Tiếp tục", self)
        self.next_btn.setObjectName("BtnPrimary")
        self.next_btn.setCursor(Qt.PointingHandCursor)
        self.next_btn.clicked.connect(self._on_next_or_finish)
        footer.addWidget(self.next_btn)

        root_layout.addLayout(footer)

    def _build_step1_hardware(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(14)

        heading = QLabel("Bước 1 — Kiểm tra Máy ảnh & Micro", page)
        heading_font = QFont("Noto Sans", 14)
        heading_font.setBold(True)
        heading.setFont(heading_font)
        layout.addWidget(heading)

        desc = QLabel(
            "AirTeach AI đang kiểm tra máy ảnh để nhận diện cử chỉ tay và micro để lắng nghe lệnh giọng nói trong lớp học.",
            page,
        )
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {TEXT_SECONDARY}; padding-bottom: 4px;")
        layout.addWidget(desc)

        # Camera card
        cam_card = QFrame(page)
        cam_card.setObjectName("CardFrame")
        cam_layout = QVBoxLayout(cam_card)
        cam_layout.setContentsMargins(18, 16, 18, 16)
        cam_layout.setSpacing(8)

        cam_top = QHBoxLayout()
        cam_title = QLabel("Máy ảnh nhận diện cử chỉ tay", cam_card)
        cam_title.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.camera_badge = QLabel("Đang kiểm tra...", cam_card)
        self.camera_badge.setObjectName("StatusChecking")
        cam_top.addWidget(cam_title)
        cam_top.addStretch(1)
        cam_top.addWidget(self.camera_badge)
        cam_layout.addLayout(cam_top)

        self.camera_detail = QLabel(
            "Đang tìm máy ảnh kết nối với máy tính của thầy/cô...",
            cam_card,
        )
        self.camera_detail.setWordWrap(True)
        self.camera_detail.setStyleSheet(f"color: {TEXT_SECONDARY}; line-height: 1.4;")
        cam_layout.addWidget(self.camera_detail)
        layout.addWidget(cam_card)

        # Microphone card
        mic_card = QFrame(page)
        mic_card.setObjectName("CardFrame")
        mic_layout = QVBoxLayout(mic_card)
        mic_layout.setContentsMargins(18, 16, 18, 16)
        mic_layout.setSpacing(8)

        mic_top = QHBoxLayout()
        mic_title = QLabel("Micro điều khiển bằng giọng nói", mic_card)
        mic_title.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.mic_badge = QLabel("Đang kiểm tra...", mic_card)
        self.mic_badge.setObjectName("StatusChecking")
        mic_top.addWidget(mic_title)
        mic_top.addStretch(1)
        mic_top.addWidget(self.mic_badge)
        mic_layout.addLayout(mic_top)

        self.mic_detail = QLabel(
            "Đang tìm thiết bị thu âm mặc định của hệ thống...",
            mic_card,
        )
        self.mic_detail.setWordWrap(True)
        self.mic_detail.setStyleSheet(f"color: {TEXT_SECONDARY}; line-height: 1.4;")
        mic_layout.addWidget(self.mic_detail)
        layout.addWidget(mic_card)

        recheck_row = QHBoxLayout()
        self.recheck_btn = QPushButton("Kiểm tra lại thiết bị", page)
        self.recheck_btn.setObjectName("BtnSecondary")
        self.recheck_btn.setCursor(Qt.PointingHandCursor)
        self.recheck_btn.clicked.connect(self.start_hardware_check)
        recheck_row.addWidget(self.recheck_btn)
        recheck_row.addStretch(1)
        layout.addLayout(recheck_row)

        layout.addStretch(1)
        return page

    def _build_step2_ai_package(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(14)

        heading = QLabel("Bước 2 — Cài đặt Trợ lý Giọng nói & Trí tuệ Nhân tạo", page)
        heading_font = QFont("Noto Sans", 14)
        heading_font.setBold(True)
        heading.setFont(heading_font)
        layout.addWidget(heading)

        cap = self.system_capability
        hw_banner = QFrame(page)
        hw_banner.setObjectName("CardFrame")
        hb_layout = QVBoxLayout(hw_banner)
        hb_layout.setContentsMargins(16, 12, 16, 12)
        hb_layout.setSpacing(4)

        self.hw_summary_label = QLabel(
            f"Cấu hình máy hiện tại: Bộ nhớ RAM {cap.total_ram_gb:.1f} GB "
            f"(còn trống {cap.available_ram_gb:.1f} GB)  •  Bộ xử lý {cap.cpu_cores} luồng",
            hw_banner,
        )
        self.hw_summary_label.setStyleSheet("font-weight: 700; color: #7DD3FC;")
        self.hw_recommend_label = QLabel(
            f"Đề xuất tự động: {cap.recommended_title_vi} — {cap.recommended_reason_vi}",
            hw_banner,
        )
        self.hw_recommend_label.setWordWrap(True)
        self.hw_recommend_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        hb_layout.addWidget(self.hw_summary_label)
        hb_layout.addWidget(self.hw_recommend_label)
        layout.addWidget(hw_banner)

        # Tier comparison cards
        tiers_row = QHBoxLayout()
        tiers_row.setSpacing(14)

        self.light_card, self.light_select_btn = self._create_tier_card(
            tier_code=TIER_LIGHT,
            title="Gói Nhẹ cho laptop văn phòng",
            requirement="Khuyên dùng cho máy dưới 8 GB RAM",
            description=(
                "Tải nhanh, nhẹ máy khi mở song song giáo án và trình chiếu. "
                "Hỗ trợ điều khiển bảng bằng giọng nói tiếng Việt ngay cả khi mất mạng."
            ),
            is_recommended=(cap.recommended_tier == TIER_LIGHT),
            parent=page,
        )
        self.standard_card, self.standard_select_btn = self._create_tier_card(
            tier_code=TIER_STANDARD,
            title="Gói Chuẩn",
            requirement="Khuyên dùng cho máy từ 8 GB RAM trở lên",
            description=(
                "Hiểu trọn vẹn câu lệnh tự nhiên nhiều bước (vẽ hình chóp, lấy trung điểm, "
                "tô màu thiết diện) và trợ giảng thông minh hoàn toàn trực tiếp trên máy."
            ),
            is_recommended=(cap.recommended_tier == TIER_STANDARD),
            parent=page,
        )
        tiers_row.addWidget(self.light_card, 1)
        tiers_row.addWidget(self.standard_card, 1)
        layout.addLayout(tiers_row)

        # 1-Click download CTA + non-blocking notice
        action_row = QHBoxLayout()
        action_row.setSpacing(12)
        self.download_recommended_btn = QPushButton("Tải gói đề xuất ngay", page)
        self.download_recommended_btn.setObjectName("BtnDownload")
        self.download_recommended_btn.setCursor(Qt.PointingHandCursor)
        self.download_recommended_btn.clicked.connect(self._on_request_download_tier)
        action_row.addWidget(self.download_recommended_btn)

        self.download_status_label = QLabel(
            "Thầy/cô cũng có thể tải sau trong mục Cài đặt Trợ lý AI bất cứ lúc nào.",
            page,
        )
        self.download_status_label.setWordWrap(True)
        self.download_status_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px;")
        action_row.addWidget(self.download_status_label, 1)
        layout.addLayout(action_row)

        self._refresh_tier_selection_ui()
        layout.addStretch(1)
        return page

    def _create_tier_card(
        self,
        *,
        tier_code: str,
        title: str,
        requirement: str,
        description: str,
        is_recommended: bool,
        parent: QWidget,
    ) -> Tuple[QFrame, QPushButton]:
        card = QFrame(parent)
        card.setObjectName("TierCard")
        card.setProperty("selected", False)
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(16, 14, 16, 14)
        c_layout.setSpacing(8)

        top_row = QHBoxLayout()
        title_lbl = QLabel(title, card)
        title_lbl.setWordWrap(True)
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 700;")
        top_row.addWidget(title_lbl, 1)
        if is_recommended:
            rec_pill = QLabel("Đề xuất", card)
            rec_pill.setObjectName("RecommendPill")
            top_row.addWidget(rec_pill, 0, Qt.AlignTop)
        c_layout.addLayout(top_row)

        req_lbl = QLabel(requirement, card)
        req_lbl.setStyleSheet(f"color: {ACCENT_YELLOW}; font-size: 12px; font-weight: 600;")
        c_layout.addWidget(req_lbl)

        desc_lbl = QLabel(description, card)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 13px;")
        c_layout.addWidget(desc_lbl, 1)

        select_btn = QPushButton("Chọn gói này", card)
        select_btn.setObjectName("BtnSecondary")
        select_btn.setCursor(Qt.PointingHandCursor)
        select_btn.clicked.connect(lambda: self.select_tier(tier_code))
        c_layout.addWidget(select_btn)

        return card, select_btn

    def _build_step3_gestures(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(14)

        heading = QLabel("Bước 3 — 4 Cử chỉ Tay Cơ bản", page)
        heading_font = QFont("Noto Sans", 14)
        heading_font.setBold(True)
        heading.setFont(heading_font)
        layout.addWidget(heading)

        desc = QLabel(
            "Chỉ cần nhớ 4 động tác tay tự nhiên dưới đây để viết bảng, xóa nét và xoay hình không gian 3D không cần chạm chuột.",
            page,
        )
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {TEXT_SECONDARY};")
        layout.addWidget(desc)

        grid = QGridLayout()
        grid.setSpacing(14)

        self.gesture_cards: List[QFrame] = []
        self.gesture_illustrations: List[GestureIllustrationWidget] = []

        card_specs = (
            (
                "POINTER",
                ACCENT_YELLOW,
                "1. Giơ 1 hoặc 2 ngón tay",
                "Di chuyển con trỏ trên bảng",
                "Đưa tay trước máy ảnh để di chuyển tia sáng định vị và chọn công cụ dễ dàng.",
            ),
            (
                "PINCH_DRAW",
                ACCENT_CYAN,
                "2. Chụm ngón cái & ngón trỏ",
                "Viết vẽ nét mượt",
                "Chụm hai đầu ngón tay để viết công thức, gạch chân ý chính hoặc vẽ hình sắc nét.",
            ),
            (
                "OPEN_ERASE",
                ACCENT_CORAL,
                "3. Xòe 5 ngón tay",
                "Xóa nét vẽ nhanh",
                "Xòe rộng lòng bàn tay và lướt nhẹ qua vùng chữ viết cần xóa sạch trên bảng.",
            ),
            (
                "TWO_HAND_3D",
                ACCENT_PURPLE,
                "4. Dùng 2 bàn tay",
                "Phóng to, thu nhỏ & xoay hình không gian 3D",
                "Đưa cả 2 tay lên để phóng to, thu nhỏ và xoay khối hình chóp, hình hộp trực quan.",
            ),
        )

        for idx, (kind, accent, title, subtitle, hint) in enumerate(card_specs):
            card = QFrame(page)
            card.setObjectName("CardFrame")
            c_layout = QHBoxLayout(card)
            c_layout.setContentsMargins(14, 14, 14, 14)
            c_layout.setSpacing(14)

            art = GestureIllustrationWidget(kind, accent, card)
            c_layout.addWidget(art, 0, Qt.AlignVCenter)

            text_col = QVBoxLayout()
            text_col.setSpacing(4)
            t_lbl = QLabel(title, card)
            t_lbl.setWordWrap(True)
            t_lbl.setStyleSheet(f"color: {accent}; font-size: 14px; font-weight: 700;")
            s_lbl = QLabel(subtitle, card)
            s_lbl.setWordWrap(True)
            s_lbl.setStyleSheet("color: #F8FAFC; font-size: 13px; font-weight: 700;")
            h_lbl = QLabel(hint, card)
            h_lbl.setWordWrap(True)
            h_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")

            text_col.addWidget(t_lbl)
            text_col.addWidget(s_lbl)
            text_col.addWidget(h_lbl)
            text_col.addStretch(1)
            c_layout.addLayout(text_col, 1)

            grid.addWidget(card, idx // 2, idx % 2)
            self.gesture_cards.append(card)
            self.gesture_illustrations.append(art)

        layout.addLayout(grid, 1)
        return page

    def start_hardware_check(self) -> None:
        """Launch non-blocking background thread to check connected webcams and microphones."""
        self._stop_hardware_worker()
        self.camera_badge.setObjectName("StatusChecking")
        self.camera_badge.setText("Đang kiểm tra...")
        self.camera_detail.setText("Đang tìm máy ảnh kết nối với máy tính của thầy/cô...")

        self.mic_badge.setObjectName("StatusChecking")
        self.mic_badge.setText("Đang kiểm tra...")
        self.mic_detail.setText("Đang tìm thiết bị thu âm mặc định của hệ thống...")
        self._repolish(self.camera_badge)
        self._repolish(self.mic_badge)

        self.recheck_btn.setEnabled(False)
        worker = HardwareCheckWorker(probe_fn=self._hardware_probe_fn, parent=self)
        worker.result_ready.connect(self._on_hardware_check_finished)
        worker.finished.connect(lambda: self.recheck_btn.setEnabled(True))
        self._hw_worker = worker
        worker.start()

    def _on_hardware_check_finished(self, result: HardwareCheckResult) -> None:
        self.last_hardware_result = result
        if result.camera_count > 0:
            self.camera_badge.setObjectName("StatusOk")
            self.camera_badge.setText("Đã sẵn sàng")
            self.camera_detail.setText(
                f"Đã kết nối {result.camera_count} máy ảnh. "
                "Thầy/cô có thể giơ tay điều khiển bảng ngay khi vào lớp."
            )
        else:
            self.camera_badge.setObjectName("StatusWarn")
            self.camera_badge.setText("Chưa thấy máy ảnh")
            tip = (
                "Chưa phát hiện máy ảnh đang kết nối. Thầy/cô hãy kiểm tra dây cắm USB hoặc nắp che ống kính. "
                "Nếu không dùng máy ảnh, thầy/cô vẫn có thể giảng dạy bình thường bằng chuột và bàn phím."
            )
            self.camera_detail.setText(f"{result.camera_note} {tip}".strip() if result.camera_note else tip)

        if result.mic_count > 0:
            self.mic_badge.setObjectName("StatusOk")
            self.mic_badge.setText("Đã sẵn sàng")
            mic_label = f" ({result.default_mic_name})" if result.default_mic_name else ""
            self.mic_detail.setText(
                f"Đã kết nối {result.mic_count} micro{mic_label}. "
                "Thầy/cô có thể gọi 'AirTeach ơi' để điều khiển bài giảng bằng giọng nói."
            )
        else:
            self.mic_badge.setObjectName("StatusWarn")
            self.mic_badge.setText("Chưa thấy micro")
            tip = (
                "Chưa phát hiện micro thu âm. Thầy/cô kiểm tra dây cắm micro hoặc bật quyền micro trong Windows. "
                "Khi lớp ồn hoặc chưa có micro, thầy/cô luôn có thể nhập lệnh nhanh bằng bàn phím."
            )
            self.mic_detail.setText(f"{result.mic_note} {tip}".strip() if result.mic_note else tip)

        self._repolish(self.camera_badge)
        self._repolish(self.mic_badge)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)

    def select_tier(self, tier_code: str) -> None:
        """Select LIGHT or STANDARD offline assistant package."""
        if tier_code not in (TIER_LIGHT, TIER_STANDARD):
            return
        self.selected_tier = tier_code
        self._refresh_tier_selection_ui()

    def _refresh_tier_selection_ui(self) -> None:
        is_light = self.selected_tier == TIER_LIGHT
        self.light_card.setProperty("selected", is_light)
        self.standard_card.setProperty("selected", not is_light)
        self._repolish(self.light_card)
        self._repolish(self.standard_card)

        self.light_select_btn.setText("Đang chọn gói này" if is_light else "Chọn Gói Nhẹ")
        self.standard_select_btn.setText("Đang chọn gói này" if not is_light else "Chọn Gói Chuẩn")

        if self.selected_tier == self.system_capability.recommended_tier:
            self.download_recommended_btn.setText("Tải gói đề xuất ngay")
        else:
            tier_name = "Gói Nhẹ" if is_light else "Gói Chuẩn"
            self.download_recommended_btn.setText(f"Tải {tier_name} ngay")

    def _on_request_download_tier(self) -> None:
        tier = self.selected_tier
        self.requested_download_tier = tier
        tier_label = "Gói Nhẹ cho laptop văn phòng" if tier == TIER_LIGHT else "Gói Chuẩn"
        self.download_status_label.setText(
            f"Đã bắt đầu tải {tier_label} ở chế độ nền. Thầy/cô có thể tiếp tục hoặc vào dạy ngay!"
        )
        self.download_status_label.setStyleSheet(f"color: {ACCENT_EMERALD}; font-weight: 700; font-size: 13px;")
        self.request_download_tier.emit(tier)

    def _go_to_step(self, index: int) -> None:
        clamped = max(0, min(self.TOTAL_STEPS - 1, index))
        self.stack.setCurrentIndex(clamped)
        self.step_pill.setText(f"Bước {clamped + 1} / {self.TOTAL_STEPS}")
        self.back_btn.setVisible(clamped > 0)
        self.skip_btn.setVisible(True)

        if clamped == self.TOTAL_STEPS - 1:
            self.next_btn.setText("Bắt đầu tiết học")
        else:
            self.next_btn.setText("Tiếp tục")

    def _on_prev_step(self) -> None:
        self._go_to_step(self.stack.currentIndex() - 1)

    def _on_next_or_finish(self) -> None:
        current = self.stack.currentIndex()
        if current < self.TOTAL_STEPS - 1:
            self._go_to_step(current + 1)
            return
        self._finish_wizard(skipped=False)

    def _on_skip_now(self) -> None:
        self._finish_wizard(skipped=True)

    def _finish_wizard(self, *, skipped: bool) -> None:
        self._stop_hardware_worker()
        self.was_skipped = bool(skipped)
        self.was_completed = not skipped
        updated = mark_first_run_wizard_done(
            self._settings,
            skipped=skipped,
            requested_tier=self.requested_download_tier,
        )
        if self._on_save_settings is not None:
            try:
                self._on_save_settings(updated)
            except Exception as exc:
                LOGGER.warning("Failed to persist first-run wizard settings: %s", exc)
        if skipped:
            self.wizard_skipped.emit(dict(updated))
            self.reject()
        else:
            self.wizard_completed.emit(dict(updated))
            self.accept()

    def get_result_settings(self) -> Dict[str, Any]:
        return dict(self._settings)

    def _stop_hardware_worker(self) -> None:
        worker = self._hw_worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            if not worker.wait(2500):
                LOGGER.warning("HardwareCheckWorker did not finish within 2500ms; terminating cleanly.")
                worker.terminate()
                worker.wait(500)
        self._hw_worker = None

    def closeEvent(self, event) -> None:
        self._stop_hardware_worker()
        super().closeEvent(event)


def audit_wizard_visible_copy(wizard: FirstRunTeacherWizard) -> List[Tuple[str, str]]:
    """Inspect all visible strings across all 3 wizard steps for forbidden technical jargon."""
    violations: List[Tuple[str, str]] = []
    title_hits = find_forbidden_ui_jargon(wizard.windowTitle())
    for hit in title_hits:
        violations.append(("windowTitle", hit))

    original_idx = wizard.stack.currentIndex()
    try:
        for step_idx in range(wizard.stack.count()):
            wizard._go_to_step(step_idx)
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
            for child in wizard.findChildren(QWidget):
                texts: List[str] = []
                if isinstance(child, (QLabel, QPushButton, QCheckBox)):
                    texts.append(child.text())
                elif isinstance(child, QGroupBox):
                    texts.append(child.title())
                tip = child.toolTip()
                if tip:
                    texts.append(tip)
                for txt in texts:
                    for hit in find_forbidden_ui_jargon(txt):
                        violations.append((f"step{step_idx + 1}:{child.objectName() or type(child).__name__}", hit))
    finally:
        wizard._go_to_step(original_idx)
    return violations
