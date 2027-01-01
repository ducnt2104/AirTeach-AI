#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AirTeach AI — Classroom Voice Status Overlay & Quick Command Bar
================================================================
Subtle glowing microphone status ring (calm slate while sleeping, pulsing
cyan glow while listening), compact recognized command subtitle, action
confirmation toast with automatic 2.5-second hide timer, gesture-hittable
mic button rectangle, and keyboard command input for noisy classrooms.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.ui.design_system import (
    COLORS,
    COMPONENT_TOKENS,
    SPACING,
    build_teacher_qss,
)

TOAST_AUTO_HIDE_MS = 2500
VOICE_STATE_SLEEPING = "SLEEPING"
VOICE_STATE_AWAKE = "AWAKE"

SLEEPING_PROMPT_VI = "Nói 'AirTeach ơi' hoặc nhấn Mic"
AWAKE_PROMPT_VI = "Đang lắng nghe thầy/cô..."
COMMAND_INPUT_PLACEHOLDER_VI = (
    "Nhập lệnh nhanh khi lớp ồn (vd: vẽ hình chóp S.ABCD, tô màu thiết diện xanh)..."
)


class _GlowingMicButton(QAbstractButton):
    """Custom vector microphone button with animated cyan listening halo."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        size = COMPONENT_TOKENS["mic_button_size"]
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Nhấn hoặc chạm tay vào biểu tượng Mic để ra lệnh giọng nói")
        self.setAccessibleName("Nút micro trợ lý giọng nói")
        self._awake: bool = False
        self._pulse_phase: float = 0.0
        self._hovered: bool = False

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(40)
        self._pulse_timer.timeout.connect(self._advance_pulse)

    def set_awake(self, awake: bool) -> None:
        flag = bool(awake)
        if flag == self._awake:
            return
        self._awake = flag
        if self._awake:
            self._pulse_phase = 0.0
            self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._pulse_phase = 0.0
        self.update()

    def is_awake(self) -> bool:
        return self._awake

    def _advance_pulse(self) -> None:
        self._pulse_phase = (self._pulse_phase + 0.18) % (2.0 * math.pi)
        self.update()

    def enterEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def sizeHint(self) -> QSize:
        size = COMPONENT_TOKENS["mic_button_size"]
        return QSize(size, size)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(self.rect())
        center = rect.center()
        outer_r = min(rect.width(), rect.height()) * 0.48

        if self._awake:
            pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
            halo_r = outer_r * (0.84 + 0.16 * pulse)
            grad = QRadialGradient(center, halo_r)
            grad.setColorAt(0.0, QColor(0, 245, 212, 165))
            grad.setColorAt(0.65, QColor(56, 189, 248, 85))
            grad.setColorAt(1.0, QColor(0, 245, 212, 0))
            painter.setBrush(grad)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(center, halo_r, halo_r)

            ring_color = QColor(COLORS["accent_cyan"])
            fill_color = QColor(12, 42, 54, 235)
            glyph_color = QColor("#F8FAFC")
        else:
            ring_color = QColor("#94A3B8" if self._hovered else "#64748B")
            fill_color = QColor(30, 41, 59, 225 if self._hovered else 205)
            glyph_color = QColor("#E2E8F0")

        core_r = outer_r * 0.72
        painter.setBrush(fill_color)
        painter.setPen(QPen(ring_color, 2.0))
        painter.drawEllipse(center, core_r, core_r)

        # Crisp vector microphone capsule + stand
        mic_pen = QPen(glyph_color, 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(mic_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        cap_w = core_r * 0.44
        cap_h = core_r * 0.74
        cap_rect = QRectF(
            center.x() - cap_w * 0.5,
            center.y() - cap_h * 0.68,
            cap_w,
            cap_h,
        )
        painter.drawRoundedRect(cap_rect, cap_w * 0.5, cap_w * 0.5)

        arc_r = core_r * 0.42
        arc_rect = QRectF(
            center.x() - arc_r,
            center.y() - arc_r * 0.78,
            arc_r * 2.0,
            arc_r * 1.65,
        )
        painter.drawArc(arc_rect, -20 * 16, -140 * 16)

        stem_top = arc_rect.bottom()
        stem_bottom = stem_top + core_r * 0.28
        painter.drawLine(
            QPointF(center.x(), stem_top),
            QPointF(center.x(), stem_bottom),
        )
        painter.drawLine(
            QPointF(center.x() - core_r * 0.28, stem_bottom),
            QPointF(center.x() + core_r * 0.28, stem_bottom),
        )
        painter.end()


class VoiceStatusOverlayBar(QFrame):
    """
    Non-intrusive teacher voice status bar + confirmation toast + noisy-classroom
    keyboard command bar.
    """

    mic_clicked = Signal()
    command_submitted = Signal(str)
    toast_hidden = Signal()

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        toast_duration_ms: int = TOAST_AUTO_HIDE_MS,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("AirTeachVoiceStatusBar")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.setStyleSheet(build_teacher_qss())

        self._wake_state: str = VOICE_STATE_SLEEPING
        self._toast_duration_ms: int = max(100, int(toast_duration_ms))

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.setInterval(self._toast_duration_ms)
        self._toast_timer.timeout.connect(self._on_toast_timeout)

        self._build_ui()
        self.set_wake_state(VOICE_STATE_SLEEPING)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(
            SPACING["md"], SPACING["sm"], SPACING["md"], SPACING["sm"]
        )
        root.setSpacing(SPACING["sm"])

        # Row 1: Mic glow ring + wake status + recognized subtitle + confirmation toast
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(SPACING["md"])

        self.mic_button = _GlowingMicButton(self)
        self.mic_button.clicked.connect(self.mic_clicked.emit)
        top_row.addWidget(self.mic_button)

        self.state_label = QLabel(SLEEPING_PROMPT_VI, self)
        self.state_label.setObjectName("AirTeachVoiceStateLabel")
        self.state_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        top_row.addWidget(self.state_label)

        self.subtitle_label = QLabel("", self)
        self.subtitle_label.setObjectName("AirTeachVoiceSubtitle")
        self.subtitle_label.setVisible(False)
        top_row.addWidget(self.subtitle_label)

        top_row.addStretch(1)

        self.toast_label = QLabel("", self)
        self.toast_label.setObjectName("AirTeachToastBadge")
        self.toast_label.setProperty("toastLevel", "success")
        self.toast_label.setVisible(False)
        top_row.addWidget(self.toast_label)

        root.addLayout(top_row)

        # Row 2: Compact keyboard quick-command input for noisy classrooms
        input_row = QHBoxLayout()
        input_row.setContentsMargins(0, 0, 0, 0)
        input_row.setSpacing(SPACING["sm"])

        self.command_input = QLineEdit(self)
        self.command_input.setObjectName("AirTeachCommandInput")
        self.command_input.setPlaceholderText(COMMAND_INPUT_PLACEHOLDER_VI)
        self.command_input.setToolTip(
            "Gõ lệnh tiếng Việt trực tiếp khi lớp ồn rồi nhấn Enter để thực hiện ngay"
        )
        self.command_input.returnPressed.connect(self._submit_input_command)
        input_row.addWidget(self.command_input, 1)

        self.send_button = QPushButton("Thực hiện", self)
        self.send_button.setObjectName("AirTeachSendCommandBtn")
        self.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_button.setToolTip("Thực hiện lệnh vừa nhập")
        self.send_button.clicked.connect(self._submit_input_command)
        input_row.addWidget(self.send_button)

        root.addLayout(input_row)

    @property
    def toast_timer(self) -> QTimer:
        """Expose QTimer so tests and callers can inspect the 2500ms auto-hide config."""
        return self._toast_timer

    def wake_state(self) -> str:
        return self._wake_state

    def set_wake_state(self, state: str) -> None:
        normalized = str(state or VOICE_STATE_SLEEPING).strip().upper()
        is_awake = normalized in (VOICE_STATE_AWAKE, "LISTENING", "ACTIVE")
        self._wake_state = VOICE_STATE_AWAKE if is_awake else VOICE_STATE_SLEEPING
        self.mic_button.set_awake(is_awake)
        if is_awake:
            self.state_label.setText(AWAKE_PROMPT_VI)
        else:
            self.state_label.setText(SLEEPING_PROMPT_VI)

    def set_recognized_transcript(self, transcript: str) -> None:
        cleaned = str(transcript or "").strip()
        if not cleaned:
            self.subtitle_label.clear()
            self.subtitle_label.setVisible(False)
            return
        self.subtitle_label.setText(f"“{cleaned}”")
        self.subtitle_label.setVisible(True)

    def show_confirmation_toast(
        self,
        message_vi: str,
        *,
        level: str = "success",
        duration_ms: Optional[int] = None,
    ) -> None:
        cleaned = str(message_vi or "").strip()
        if not cleaned:
            return
        toast_level = level if level in ("success", "notice", "info") else "success"
        self.toast_label.setProperty("toastLevel", toast_level)
        self.toast_label.style().unpolish(self.toast_label)
        self.toast_label.style().polish(self.toast_label)
        self.toast_label.setText(cleaned)
        self.toast_label.setVisible(True)

        timeout_ms = (
            self._toast_duration_ms
            if duration_ms is None
            else max(100, int(duration_ms))
        )
        self._toast_timer.start(timeout_ms)

    def show_device_notice(self, notice_vi: str) -> None:
        """Display a calm classroom microphone status notice (e.g. unplugged/reconnected)."""
        self.show_confirmation_toast(notice_vi, level="notice", duration_ms=4000)

    def on_command_executed(self, _command: dict, feedback_vi: str) -> None:
        """Direct slot compatible with ThreeTierVoiceController.command_executed."""
        if feedback_vi and feedback_vi.strip():
            self.show_confirmation_toast(feedback_vi.strip(), level="success")

    def hide_toast(self) -> None:
        self._toast_timer.stop()
        if self.toast_label.isVisible():
            self.toast_label.setVisible(False)
            self.toast_label.clear()
            self.toast_hidden.emit()

    def _on_toast_timeout(self) -> None:
        self.toast_label.setVisible(False)
        self.toast_label.clear()
        self.toast_hidden.emit()

    def _submit_input_command(self) -> None:
        text = self.command_input.text().strip()
        if not text:
            return
        self.set_recognized_transcript(text)
        self.command_input.clear()
        self.command_submitted.emit(text)

    def mic_button_rect_in_parent(self) -> QRect:
        """
        Return the microphone icon's bounding QRect mapped into parent widget
        coordinates so hand-gesture hover/pinch hit-testing aligns 1:1.
        """
        parent = self.parentWidget()
        top_left = self.mic_button.mapTo(parent, QPoint(0, 0)) if parent is not None else self.mic_button.mapTo(self, QPoint(0, 0))
        return QRect(top_left, self.mic_button.size())

    def hit_test_mic_point(
        self,
        point_in_parent: Union[QPoint, QPointF, Tuple[float, float]],
        *,
        padding_px: int = 8,
    ) -> bool:
        """Check whether a hand pointer coordinate intersects the Mic icon."""
        if isinstance(point_in_parent, QPoint):
            pt = point_in_parent
        elif isinstance(point_in_parent, QPointF):
            pt = QPoint(int(round(point_in_parent.x())), int(round(point_in_parent.y())))
        else:
            pt = QPoint(
                int(round(float(point_in_parent[0]))),
                int(round(float(point_in_parent[1]))),
            )
        hit_rect = self.mic_button_rect_in_parent().adjusted(
            -padding_px, -padding_px, padding_px, padding_px
        )
        return hit_rect.contains(pt)


__all__ = [
    "TOAST_AUTO_HIDE_MS",
    "VOICE_STATE_SLEEPING",
    "VOICE_STATE_AWAKE",
    "SLEEPING_PROMPT_VI",
    "AWAKE_PROMPT_VI",
    "COMMAND_INPUT_PLACEHOLDER_VI",
    "VoiceStatusOverlayBar",
]
