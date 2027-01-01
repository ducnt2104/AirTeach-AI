#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AirTeach AI — Collapsible Floating Bottom Dock & 4-Mode Teacher Switcher
========================================================================
Provides instant switching across the 4 classroom work modes plus contextual
3D geometry quick controls (solid selection, cutting plane (P), cross-section
color cycling, and soothing chalkboard camera dim toggle).
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Optional, Tuple, Union

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.ui.design_system import (
    CROSS_SECTION_PALETTE,
    SPACING,
    build_teacher_qss,
)


class AppWorkMode(str, Enum):
    """Four primary AirTeach AI classroom teaching modes."""

    WHITEBOARD = "WHITEBOARD"
    GEOMETRY_3D = "GEOMETRY_3D"
    DOCUMENT = "DOCUMENT"
    NEON_STRINGS = "NEON_STRINGS"

    @property
    def label_vi(self) -> str:
        labels = {
            AppWorkMode.WHITEBOARD: "Bảng trắng thông minh",
            AppWorkMode.GEOMETRY_3D: "Hình học Không gian 3D",
            AppWorkMode.DOCUMENT: "Trình chiếu Tài liệu",
            AppWorkMode.NEON_STRINGS: "Dây Neon tương tác",
        }
        return labels[self]

    @property
    def tooltip_vi(self) -> str:
        tips = {
            AppWorkMode.WHITEBOARD: "Viết bảng, vẽ hình phẳng và giải bài tập trực tiếp trên lớp",
            AppWorkMode.GEOMETRY_3D: "Trình diễn hình chóp, hình hộp, mặt cầu và mặt cắt thiết diện trực quan",
            AppWorkMode.DOCUMENT: "Mở bài giảng, giáo án và ghi chú ngay trên tài liệu trình chiếu",
            AppWorkMode.NEON_STRINGS: "Tương tác hai bàn tay tạo dây sáng sinh động minh họa trên lớp",
        }
        return tips[self]

    @classmethod
    def coerce(cls, value: Union["AppWorkMode", str]) -> "AppWorkMode":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().upper()
        for member in cls:
            if member.value == normalized or member.name == normalized:
                return member
        raise ValueError(f"Chế độ làm việc không hợp lệ: {value!r}")


_SOLID_QUICK_OPTIONS: Tuple[Tuple[str, str, str], ...] = (
    ("PYRAMID_SABCD", "Chóp S.ABCD", "Hiển thị hình chóp tứ giác S.ABCD"),
    ("BOX", "Hình hộp", "Hiển thị hình hộp ABCD.A'B'C'D'"),
    ("CUBE", "Lập phương", "Hiển thị hình lập phương ABCD.A'B'C'D'"),
    ("SPHERE", "Mặt cầu", "Hiển thị mặt cầu không gian (S)"),
)


class CollapsibleFloatingDock(QFrame):
    """
    Sleek floating bottom classroom toolbar with 1-click collapse/expand pill,
    instant 4-mode switcher, and contextual 3D geometry quick controls.
    """

    mode_changed = Signal(str)
    geometry_action = Signal(dict)
    collapsed_changed = Signal(bool)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        initial_mode: Union[AppWorkMode, str] = AppWorkMode.WHITEBOARD,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("AirTeachFloatingDock")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.setStyleSheet(build_teacher_qss())

        self._current_mode: AppWorkMode = AppWorkMode.coerce(initial_mode)
        self._collapsed: bool = False
        self._cross_section_color_idx: int = 0
        self._active_solid_kind: str = "PYRAMID_SABCD"
        self._camera_dim_enabled: bool = False

        self._mode_buttons: Dict[AppWorkMode, QPushButton] = {}
        self._solid_buttons: Dict[str, QPushButton] = {}

        self._build_ui()
        self._sync_ui_state()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(
            SPACING["md"], SPACING["sm"], SPACING["md"], SPACING["sm"]
        )
        root_layout.setSpacing(SPACING["sm"])

        # Contextual 3D Geometry Controls Strip (shown above mode row when in GEOMETRY_3D)
        self.geometry_controls_bar = QFrame(self)
        self.geometry_controls_bar.setObjectName("AirTeachGeometryControlsBar")
        geo_layout = QHBoxLayout(self.geometry_controls_bar)
        geo_layout.setContentsMargins(
            SPACING["sm"], SPACING["xs"] + 2, SPACING["sm"], SPACING["xs"] + 2
        )
        geo_layout.setSpacing(SPACING["sm"])

        self.geo_caption_label = QLabel("Khối 3D:", self.geometry_controls_bar)
        self.geo_caption_label.setObjectName("AirTeachSectionCaption")
        geo_layout.addWidget(self.geo_caption_label)

        self._solid_btn_group = QButtonGroup(self)
        self._solid_btn_group.setExclusive(True)

        for solid_kind, label_vi, tooltip_vi in _SOLID_QUICK_OPTIONS:
            btn = QPushButton(label_vi, self.geometry_controls_bar)
            btn.setObjectName("AirTeachGeoActionBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tooltip_vi)
            btn.clicked.connect(
                lambda checked, sk=solid_kind: self._on_select_solid(sk)
            )
            self._solid_btn_group.addButton(btn)
            self._solid_buttons[solid_kind] = btn
            geo_layout.addWidget(btn)

        self.add_plane_btn = QPushButton("Mặt phẳng (P)", self.geometry_controls_bar)
        self.add_plane_btn.setObjectName("AirTeachGeoActionBtn")
        self.add_plane_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_plane_btn.setToolTip("Thêm mặt phẳng cắt (P) để quan sát thiết diện")
        self.add_plane_btn.clicked.connect(self._on_add_cutting_plane)
        geo_layout.addWidget(self.add_plane_btn)

        self.cycle_color_btn = QPushButton(self.geometry_controls_bar)
        self.cycle_color_btn.setObjectName("AirTeachGeoActionBtn")
        self.cycle_color_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cycle_color_btn.setToolTip(
            "Đổi nhanh màu tô thiết diện (Vàng, Xanh dương, Đỏ, Cam, Xanh lá)"
        )
        self.cycle_color_btn.clicked.connect(self.cycle_cross_section_color)
        geo_layout.addWidget(self.cycle_color_btn)

        self.camera_dim_btn = QPushButton(
            "Làm dịu nền máy ảnh", self.geometry_controls_bar
        )
        self.camera_dim_btn.setObjectName("AirTeachGeoActionBtn")
        self.camera_dim_btn.setCheckable(True)
        self.camera_dim_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.camera_dim_btn.setToolTip(
            "Phủ nền bảng xanh dịu mắt giúp hình khối nổi bật rõ nét trên máy chiếu"
        )
        self.camera_dim_btn.toggled.connect(self._on_toggle_camera_dim)
        geo_layout.addWidget(self.camera_dim_btn)

        root_layout.addWidget(self.geometry_controls_bar)

        # Primary Mode Row + 1-Click Collapse/Expand Pill
        self.mode_row_frame = QFrame(self)
        self.mode_row_frame.setObjectName("AirTeachDockModeRow")
        row_layout = QHBoxLayout(self.mode_row_frame)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(SPACING["sm"])

        self._mode_btn_group = QButtonGroup(self)
        self._mode_btn_group.setExclusive(True)

        self.mode_buttons_container = QWidget(self.mode_row_frame)
        mode_btns_layout = QHBoxLayout(self.mode_buttons_container)
        mode_btns_layout.setContentsMargins(0, 0, 0, 0)
        mode_btns_layout.setSpacing(SPACING["sm"])

        for work_mode in AppWorkMode:
            btn = QPushButton(work_mode.label_vi, self.mode_buttons_container)
            btn.setObjectName("AirTeachModeButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(work_mode.tooltip_vi)
            btn.clicked.connect(
                lambda checked, m=work_mode: self.set_mode(m, emit_signal=True)
            )
            self._mode_btn_group.addButton(btn)
            self._mode_buttons[work_mode] = btn
            mode_btns_layout.addWidget(btn)

        row_layout.addWidget(self.mode_buttons_container)

        self.collapse_pill_btn = QPushButton("Thu gọn", self.mode_row_frame)
        self.collapse_pill_btn.setObjectName("AirTeachCollapsePill")
        self.collapse_pill_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.collapse_pill_btn.clicked.connect(self.toggle_collapsed)
        row_layout.addWidget(self.collapse_pill_btn)

        root_layout.addWidget(self.mode_row_frame)

    def _sync_ui_state(self) -> None:
        active_btn = self._mode_buttons.get(self._current_mode)
        if active_btn is not None:
            active_btn.setChecked(True)

        solid_btn = self._solid_buttons.get(self._active_solid_kind)
        if solid_btn is not None:
            solid_btn.setChecked(True)

        self._refresh_color_button_label()

        self.mode_buttons_container.setVisible(not self._collapsed)
        show_geo = (not self._collapsed) and (
            self._current_mode == AppWorkMode.GEOMETRY_3D
        )
        self.geometry_controls_bar.setVisible(show_geo)

        if self._collapsed:
            self.collapse_pill_btn.setText("Mở thanh công cụ")
            self.collapse_pill_btn.setToolTip(
                "Mở lại thanh chọn chế độ giảng dạy và điều khiển hình khối"
            )
        else:
            self.collapse_pill_btn.setText("Thu gọn")
            self.collapse_pill_btn.setToolTip(
                "Thu gọn thanh công cụ để tối đa không gian bảng giảng dạy"
            )

        self.adjustSize()

    def _refresh_color_button_label(self) -> None:
        entry = CROSS_SECTION_PALETTE[self._cross_section_color_idx]
        label_vi = str(entry["label_vi"])
        hex_color = str(entry["hex"])
        self.cycle_color_btn.setText(f"Màu thiết diện: {label_vi}")
        self.cycle_color_btn.setStyleSheet(
            f"QPushButton#AirTeachGeoActionBtn {{"
            f" border-left: 6px solid {hex_color};"
            f" padding-left: 10px;"
            f"}}"
        )

    def current_mode(self) -> AppWorkMode:
        return self._current_mode

    def mode_button(self, mode: Union[AppWorkMode, str]) -> QPushButton:
        return self._mode_buttons[AppWorkMode.coerce(mode)]

    def set_mode(
        self,
        mode: Union[AppWorkMode, str],
        *,
        emit_signal: bool = True,
    ) -> AppWorkMode:
        target = AppWorkMode.coerce(mode)
        changed = target != self._current_mode
        self._current_mode = target
        self._sync_ui_state()
        if emit_signal and changed:
            self.mode_changed.emit(target.value)
        return self._current_mode

    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        flag = bool(collapsed)
        if flag == self._collapsed:
            self._sync_ui_state()
            return
        self._collapsed = flag
        self._sync_ui_state()
        self.collapsed_changed.emit(self._collapsed)

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def current_cross_section_color(self) -> str:
        return str(CROSS_SECTION_PALETTE[self._cross_section_color_idx]["key"])

    def cycle_cross_section_color(self) -> str:
        self._cross_section_color_idx = (self._cross_section_color_idx + 1) % len(
            CROSS_SECTION_PALETTE
        )
        entry = CROSS_SECTION_PALETTE[self._cross_section_color_idx]
        self._refresh_color_button_label()
        self.geometry_action.emit(
            {
                "action": "FILL_CROSS_SECTION",
                "params": {
                    "color": str(entry["key"]),
                    "visible": True,
                    "label_vi": str(entry["label_vi"]),
                },
            }
        )
        return str(entry["key"])

    def _on_select_solid(self, solid_kind: str) -> None:
        self._active_solid_kind = solid_kind
        solid_btn = self._solid_buttons.get(solid_kind)
        if solid_btn is not None:
            solid_btn.setChecked(True)
        self.geometry_action.emit(
            {"action": "SET_SOLID", "params": {"kind": solid_kind}}
        )

    def _on_add_cutting_plane(self) -> None:
        self.geometry_action.emit(
            {"action": "ADD_PLANE", "params": {"name": "P"}}
        )

    def _on_toggle_camera_dim(self, checked: bool) -> None:
        self._camera_dim_enabled = bool(checked)
        self.geometry_action.emit(
            {
                "action": "SET_CAMERA_DIM",
                "params": {
                    "enabled": self._camera_dim_enabled,
                    "alpha": 0.62 if self._camera_dim_enabled else 0.0,
                },
            }
        )

    def reposition_in_parent(
        self,
        parent_size: Optional[QSize] = None,
        bottom_margin: int = 16,
    ) -> None:
        """Snap the floating dock centered near the bottom edge of its parent."""
        if parent_size is None:
            parent = self.parentWidget()
            if parent is None:
                return
            parent_size = parent.size()
        self.adjustSize()
        dock_w = min(self.sizeHint().width(), max(240, parent_size.width() - 24))
        dock_h = self.sizeHint().height()
        x = max(12, (parent_size.width() - dock_w) // 2)
        y = max(12, parent_size.height() - dock_h - int(bottom_margin))
        self.setGeometry(x, y, dock_w, dock_h)


__all__ = [
    "AppWorkMode",
    "CollapsibleFloatingDock",
]
