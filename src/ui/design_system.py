#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AirTeach AI — Classroom Dark Glassmorphism Design System
========================================================
3-tier design tokens (Primitive -> Semantic -> Component), WCAG AA contrast
verification for classroom projectors, Vietnamese typography protection,
and strict zero-jargon copy auditing for every visible Qt widget.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QLabel,
    QLineEdit,
    QTabWidget,
    QTextEdit,
    QWidget,
)

_LOGGER = logging.getLogger("airteach.ui.design_system")

# ---------------------------------------------------------------------------
# Tier 1 — Primitive Palette (Glare-free dark classroom + crisp neon accents)
# ---------------------------------------------------------------------------
PRIMITIVE_COLORS: Dict[str, str] = {
    "navy_950": "#070B14",
    "navy_900": "#0B1120",
    "slate_900": "#0F172A",
    "slate_850": "#152036",
    "slate_800": "#1E293B",
    "slate_700": "#334155",
    "slate_400": "#94A3B8",
    "slate_300": "#CBD5E1",
    "slate_100": "#F1F5F9",
    "white_pure": "#F8FAFC",
    "chalk_950": "#0A2217",
    "chalk_900": "#0D2818",
    "sky_400": "#38BDF8",
    "sky_300": "#7DD3FC",
    "cyan_neon": "#00F5D4",
    "gold_400": "#FACC15",
    "purple_400": "#C084FC",
    "rose_400": "#FB7185",
    "orange_400": "#FB923C",
    "emerald_400": "#34D399",
    "green_500": "#22C55E",
    "amber_500": "#F59E0B",
    "crimson_500": "#F43F5E",
}

# ---------------------------------------------------------------------------
# Tier 2 — Semantic Tokens (Classroom Dark Glassmorphism, >= 4.5:1 WCAG AA)
# ---------------------------------------------------------------------------
COLORS: Dict[str, str] = {
    "bg_canvas": PRIMITIVE_COLORS["navy_900"],
    "bg_surface": PRIMITIVE_COLORS["slate_900"],
    "bg_surface_elevated": PRIMITIVE_COLORS["slate_800"],
    "bg_surface_hover": PRIMITIVE_COLORS["slate_700"],
    "bg_glass": "rgba(15, 23, 42, 0.88)",
    "bg_glass_elevated": "rgba(21, 32, 54, 0.92)",
    "bg_glass_hover": "rgba(30, 41, 59, 0.95)",
    "bg_input": "rgba(11, 17, 32, 0.90)",
    "bg_chalkboard_tint": PRIMITIVE_COLORS["chalk_950"],
    "border_subtle": "rgba(148, 163, 184, 0.28)",
    "border_strong": "rgba(203, 213, 225, 0.45)",
    "border_active": PRIMITIVE_COLORS["sky_400"],
    "text_primary": PRIMITIVE_COLORS["white_pure"],
    "text_secondary": PRIMITIVE_COLORS["slate_300"],
    "text_muted": PRIMITIVE_COLORS["slate_400"],
    "text_on_accent": PRIMITIVE_COLORS["navy_900"],
    "accent_primary": PRIMITIVE_COLORS["sky_400"],
    "accent_primary_hover": PRIMITIVE_COLORS["sky_300"],
    "accent_cyan": PRIMITIVE_COLORS["cyan_neon"],
    "accent_gold": PRIMITIVE_COLORS["gold_400"],
    "accent_purple": PRIMITIVE_COLORS["purple_400"],
    "accent_rose": PRIMITIVE_COLORS["rose_400"],
    "accent_orange": PRIMITIVE_COLORS["orange_400"],
    "accent_emerald": PRIMITIVE_COLORS["emerald_400"],
    "status_ok": PRIMITIVE_COLORS["green_500"],
    "status_warn": PRIMITIVE_COLORS["amber_500"],
    "status_error": PRIMITIVE_COLORS["crimson_500"],
}

# ---------------------------------------------------------------------------
# Tier 3 — Component & Interaction State Tokens
# ---------------------------------------------------------------------------
SPACING: Dict[str, int] = {
    "xs": 4,
    "sm": 8,
    "md": 12,
    "lg": 16,
    "xl": 20,
    "xxl": 24,
    "xxxl": 32,
    "huge": 48,
    "giant": 64,
}

TYPOGRAPHY: Dict[str, object] = {
    "font_family_primary": '"Noto Sans", "Segoe UI", "Arial", sans-serif',
    "font_family_qt": "Noto Sans",
    "font_family_fallback": "Segoe UI",
    "font_family_mono": '"JetBrains Mono", "Consolas", monospace',
    "size_xs": 12,
    "size_sm": 13,
    "size_base": 14,
    "size_md": 15,
    "size_lg": 17,
    "size_xl": 20,
    "size_2xl": 24,
    "line_height_heading": 1.38,
    "line_height_body": 1.50,
    "vertical_padding_px": 8,
}

COMPONENT_TOKENS: Dict[str, int] = {
    "dock_radius": 20,
    "pill_radius": 12,
    "button_min_height": 40,
    "compact_button_min_height": 36,
    "input_min_height": 40,
    "mic_button_size": 44,
    "touch_target_min": 44,
}

# Dynamic hand-interaction neon state palette
FSM_NEON_COLORS: Dict[str, str] = {
    # Yellow — Pointer / Hover / Select
    "POINTER": "#FACC15",
    "HOVER": "#FACC15",
    "SELECT": "#FACC15",
    "SINGLE_POINTER": "#FACC15",
    "IDLE": "#FACC15",
    "LOCKED_COOLDOWN": "#FACC15",
    # Cyan — Drawing / Writing
    "DRAW": "#00F5D4",
    "DRAWING": "#00F5D4",
    "SINGLE_DRAW": "#00F5D4",
    # Purple — 3D Rotate / Grab / Zoom / Extend
    "ROTATE_3D": "#C084FC",
    "GRAB": "#C084FC",
    "DRAG_3D": "#C084FC",
    "TWO_HAND_ORBIT_3D": "#C084FC",
    "TWO_HAND_ZOOM_3D": "#C084FC",
    "TWO_HAND_EXTEND_EDGE": "#C084FC",
    "NEON_STRINGS": "#C084FC",
    # Red / Coral — Erase / Pan-Erase
    "ERASE": "#FB7185",
    "PAN_ERASE": "#FB7185",
    "SINGLE_ERASE": "#FB7185",
}

CROSS_SECTION_PALETTE: Tuple[Dict[str, object], ...] = (
    {
        "key": "yellow",
        "label_vi": "Vàng",
        "hex": "#FACC15",
        "rgba": (250, 204, 21, 142),
        "aliases": ("yellow", "vang", "vàng"),
    },
    {
        "key": "blue",
        "label_vi": "Xanh dương",
        "hex": "#38BDF8",
        "rgba": (56, 189, 248, 142),
        "aliases": ("blue", "xanh", "xanh duong", "xanh dương", "lam"),
    },
    {
        "key": "red",
        "label_vi": "Đỏ",
        "hex": "#FB7185",
        "rgba": (251, 113, 133, 148),
        "aliases": ("red", "do", "đỏ"),
    },
    {
        "key": "orange",
        "label_vi": "Cam",
        "hex": "#FB923C",
        "rgba": (251, 146, 60, 148),
        "aliases": ("orange", "cam"),
    },
    {
        "key": "green",
        "label_vi": "Xanh lá",
        "hex": "#34D399",
        "rgba": (52, 211, 153, 142),
        "aliases": ("green", "xanh la", "xanh lá", "luc", "lục"),
    },
)

# Forbidden internal technical jargon that MUST NEVER appear on visible teacher UI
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

_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (
        term,
        re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
    )
    for term in FORBIDDEN_UI_JARGON
)


def resolve_fsm_neon_color(state: Optional[str]) -> str:
    """Resolve an interaction state label to its canonical neon hex color."""
    if not state:
        return FSM_NEON_COLORS["POINTER"]
    normalized = str(state).strip().upper().replace("-", "_").replace(" ", "_")
    if normalized in FSM_NEON_COLORS:
        return FSM_NEON_COLORS[normalized]
    if "ERASE" in normalized or "DELETE" in normalized:
        return FSM_NEON_COLORS["ERASE"]
    if "DRAW" in normalized or "WRITE" in normalized or "PEN" in normalized:
        return FSM_NEON_COLORS["DRAW"]
    if "ROTATE" in normalized or "ORBIT" in normalized or "GRAB" in normalized or "ZOOM" in normalized or "3D" in normalized:
        return FSM_NEON_COLORS["ROTATE_3D"]
    return FSM_NEON_COLORS["POINTER"]


def resolve_cross_section_style(color_name: str) -> Dict[str, object]:
    """Lookup cross-section color entry by English key or Vietnamese alias."""
    needle = str(color_name or "yellow").strip().lower()
    for entry in CROSS_SECTION_PALETTE:
        aliases = entry["aliases"]
        if isinstance(aliases, tuple) and needle in aliases:
            return entry
    return CROSS_SECTION_PALETTE[0]


def _hex_to_rgb_unit(hex_color: str) -> Tuple[float, float, float]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {hex_color!r}")
    r = int(cleaned[0:2], 16) / 255.0
    g = int(cleaned[2:4], 16) / 255.0
    b = int(cleaned[4:6], 16) / 255.0
    return (r, g, b)


def _relative_luminance(hex_color: str) -> float:
    r, g, b = _hex_to_rgb_unit(hex_color)

    def _linearize(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def contrast_ratio(hex_fg: str, hex_bg: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two hex colors (1.0 to 21.0)."""
    l1 = _relative_luminance(hex_fg)
    l2 = _relative_luminance(hex_bg)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def load_classroom_fonts(assets_dir: Optional[Path] = None) -> List[str]:
    """Register bundled Vietnamese Noto Sans fonts with Qt if present on disk."""
    loaded_families: List[str] = []
    if assets_dir is None:
        assets_dir = Path(__file__).resolve().parent.parent.parent / "assets" / "fonts"
    if not assets_dir.exists():
        return loaded_families

    for font_file in sorted(assets_dir.glob("*.ttf")):
        font_id = QFontDatabase.addApplicationFont(str(font_file))
        if font_id >= 0:
            families = QFontDatabase.applicationFontFamilies(font_id)
            for fam in families:
                if fam not in loaded_families:
                    loaded_families.append(fam)
        else:
            _LOGGER.warning("Could not load bundled font: %s", font_file)
    return loaded_families


def make_vietnamese_font(size_px: int = 14, *, bold: bool = False) -> QFont:
    """Create a crisp QFont tuned for Vietnamese diacritics without clipping."""
    font = QFont(str(TYPOGRAPHY["font_family_qt"]))
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setPixelSize(max(11, int(size_px)))
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return font


def find_forbidden_ui_jargon(text: str) -> List[str]:
    """Return every forbidden technical jargon token found in visible UI text."""
    if not text:
        return []
    found: List[str] = []
    for term, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(text):
            found.append(term)
    return found


def _extract_widget_texts(widget: QWidget) -> List[Tuple[str, str]]:
    """Collect all user-facing strings from a Qt widget."""
    items: List[Tuple[str, str]] = []

    win_title = widget.windowTitle()
    if win_title:
        items.append(("windowTitle", win_title))
    tooltip = widget.toolTip()
    if tooltip:
        items.append(("toolTip", tooltip))
    status_tip = widget.statusTip()
    if status_tip:
        items.append(("statusTip", status_tip))
    acc_name = widget.accessibleName()
    if acc_name:
        items.append(("accessibleName", acc_name))
    acc_desc = widget.accessibleDescription()
    if acc_desc:
        items.append(("accessibleDescription", acc_desc))

    if isinstance(widget, (QLabel, QAbstractButton)):
        txt = widget.text()
        if txt:
            items.append(("text", txt))
    elif isinstance(widget, QLineEdit):
        if widget.text():
            items.append(("text", widget.text()))
        if widget.placeholderText():
            items.append(("placeholderText", widget.placeholderText()))
    elif isinstance(widget, QTextEdit):
        plain = widget.toPlainText()
        if plain:
            items.append(("plainText", plain))
        if widget.placeholderText():
            items.append(("placeholderText", widget.placeholderText()))
    elif isinstance(widget, QComboBox):
        for idx in range(widget.count()):
            item_txt = widget.itemText(idx)
            if item_txt:
                items.append((f"itemText[{idx}]", item_txt))
    elif isinstance(widget, QTabWidget):
        for idx in range(widget.count()):
            tab_txt = widget.tabText(idx)
            if tab_txt:
                items.append((f"tabText[{idx}]", tab_txt))

    for action in widget.actions():
        if action.text():
            items.append(("action.text", action.text()))
        if action.toolTip():
            items.append(("action.toolTip", action.toolTip()))

    return items


def audit_widget_tree_copy(root_widget: QWidget) -> List[Tuple[str, str]]:
    """
    Recursively audit every widget in `root_widget` for forbidden internal
    technical jargon. Returns a list of `(widget_descriptor, violation_detail)`
    tuples; an empty list means 100% clean teacher-friendly Vietnamese copy.
    """
    violations: List[Tuple[str, str]] = []
    widgets: List[QWidget] = [root_widget]
    widgets.extend(root_widget.findChildren(QWidget))

    seen_ids = set()
    for widget in widgets:
        wid = id(widget)
        if wid in seen_ids:
            continue
        seen_ids.add(wid)
        descriptor = f"{widget.__class__.__name__}({widget.objectName() or 'unnamed'})"
        for field_name, content in _extract_widget_texts(widget):
            hits = find_forbidden_ui_jargon(content)
            for term in hits:
                violations.append(
                    (f"{descriptor}.{field_name}", f"Forbidden term '{term}' in {content!r}")
                )
    return violations


def build_teacher_qss() -> str:
    """
    Build the high-contrast Classroom Dark Glassmorphism QSS stylesheet.
    Uses generous vertical padding on a 4px spacing grid so tall Vietnamese
    diacritics (e.g. Ậ, Ổ, Ự) never clip on 100%-150% DPI classroom projectors.
    """
    c = COLORS
    s = SPACING
    t = TYPOGRAPHY
    comp = COMPONENT_TOKENS

    return f"""
/* AirTeach AI — Classroom Dark Glassmorphism Teacher Stylesheet */
QWidget {{
    font-family: {t["font_family_primary"]};
    font-size: {t["size_base"]}px;
    color: {c["text_primary"]};
}}

QToolTip {{
    background-color: {c["bg_surface"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border_active"]};
    border-radius: {s["sm"]}px;
    padding: {s["sm"]}px {s["md"]}px;
    font-size: {t["size_sm"]}px;
}}

/* Floating Bottom Dock Container */
QFrame#AirTeachFloatingDock {{
    background-color: {c["bg_glass"]};
    border: 1px solid {c["border_subtle"]};
    border-radius: {comp["dock_radius"]}px;
}}

QFrame#AirTeachDockModeRow,
QFrame#AirTeachGeometryControlsBar {{
    background-color: transparent;
    border: none;
}}

QFrame#AirTeachGeometryControlsBar {{
    background-color: {c["bg_glass_elevated"]};
    border: 1px solid {c["border_subtle"]};
    border-radius: {s["md"] + 2}px;
}}

/* 4-Mode Switcher Buttons */
QPushButton#AirTeachModeButton {{
    background-color: rgba(30, 41, 59, 0.72);
    color: {c["text_secondary"]};
    border: 1px solid {c["border_subtle"]};
    border-radius: {comp["pill_radius"]}px;
    padding: {s["sm"]}px {s["lg"]}px;
    min-height: {comp["button_min_height"] - 16}px;
    font-size: {t["size_base"]}px;
    font-weight: 600;
}}

QPushButton#AirTeachModeButton:hover {{
    background-color: {c["bg_glass_hover"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border_strong"]};
}}

QPushButton#AirTeachModeButton:checked {{
    background-color: {c["accent_primary"]};
    color: {c["text_on_accent"]};
    border: 1px solid {c["accent_primary_hover"]};
    font-weight: 700;
}}

QPushButton#AirTeachModeButton:focus {{
    border: 2px solid {c["accent_gold"]};
}}

/* Collapse / Expand Pill */
QPushButton#AirTeachCollapsePill {{
    background-color: rgba(51, 65, 85, 0.85);
    color: {c["text_primary"]};
    border: 1px solid {c["border_strong"]};
    border-radius: {comp["pill_radius"]}px;
    padding: {s["sm"]}px {s["md"] + 2}px;
    min-height: {comp["button_min_height"] - 16}px;
    font-size: {t["size_sm"]}px;
    font-weight: 600;
}}

QPushButton#AirTeachCollapsePill:hover {{
    background-color: {c["bg_surface_hover"]};
    border: 1px solid {c["accent_primary"]};
}}

/* Contextual 3D Geometry Action Buttons */
QPushButton#AirTeachGeoActionBtn {{
    background-color: rgba(15, 23, 42, 0.82);
    color: {c["text_primary"]};
    border: 1px solid {c["border_subtle"]};
    border-radius: {s["sm"] + 2}px;
    padding: {s["sm"]}px {s["md"]}px;
    min-height: {comp["compact_button_min_height"] - 16}px;
    font-size: {t["size_sm"]}px;
    font-weight: 600;
}}

QPushButton#AirTeachGeoActionBtn:hover {{
    background-color: {c["bg_surface_hover"]};
    border: 1px solid {c["accent_primary"]};
}}

QPushButton#AirTeachGeoActionBtn:checked {{
    background-color: rgba(56, 189, 248, 0.24);
    color: {c["text_primary"]};
    border: 1px solid {c["accent_primary"]};
}}

QLabel#AirTeachSectionCaption {{
    color: {c["text_secondary"]};
    font-size: {t["size_xs"]}px;
    font-weight: 700;
    padding: {s["xs"]}px {s["sm"]}px;
}}

/* Voice Status Overlay Bar */
QFrame#AirTeachVoiceStatusBar {{
    background-color: {c["bg_glass"]};
    border: 1px solid {c["border_subtle"]};
    border-radius: {comp["dock_radius"] - 2}px;
}}

QLabel#AirTeachVoiceStateLabel {{
    color: {c["text_primary"]};
    font-size: {t["size_base"]}px;
    font-weight: 600;
    padding: {s["xs"]}px {s["xs"]}px;
}}

QLabel#AirTeachVoiceSubtitle {{
    color: {c["accent_cyan"]};
    font-size: {t["size_sm"]}px;
    font-weight: 600;
    background-color: rgba(11, 17, 32, 0.72);
    border: 1px solid rgba(0, 245, 212, 0.35);
    border-radius: {s["sm"]}px;
    padding: {s["xs"] + 2}px {s["md"]}px;
}}

QLabel#AirTeachToastBadge {{
    color: {c["text_primary"]};
    background-color: rgba(13, 40, 24, 0.94);
    border: 1px solid {c["accent_emerald"]};
    border-radius: {s["sm"] + 2}px;
    padding: {s["sm"]}px {s["md"]}px;
    font-size: {t["size_sm"]}px;
    font-weight: 600;
}}

QLabel#AirTeachToastBadge[toastLevel="notice"] {{
    background-color: rgba(69, 26, 3, 0.92);
    border: 1px solid {c["status_warn"]};
    color: {c["text_primary"]};
}}

QLabel#AirTeachToastBadge[toastLevel="info"] {{
    background-color: rgba(12, 74, 110, 0.92);
    border: 1px solid {c["accent_primary"]};
    color: {c["text_primary"]};
}}

/* Keyboard Quick Command Input */
QLineEdit#AirTeachCommandInput {{
    background-color: {c["bg_input"]};
    color: {c["text_primary"]};
    border: 1px solid {c["border_subtle"]};
    border-radius: {comp["pill_radius"] - 2}px;
    padding: {s["sm"]}px {s["md"]}px;
    min-height: {comp["input_min_height"] - 16}px;
    font-size: {t["size_base"]}px;
    selection-background-color: {c["accent_primary"]};
    selection-color: {c["text_on_accent"]};
}}

QLineEdit#AirTeachCommandInput:focus {{
    border: 1px solid {c["accent_primary"]};
    background-color: {c["bg_canvas"]};
}}

QPushButton#AirTeachSendCommandBtn {{
    background-color: {c["accent_primary"]};
    color: {c["text_on_accent"]};
    border: none;
    border-radius: {comp["pill_radius"] - 2}px;
    padding: {s["sm"]}px {s["lg"]}px;
    min-height: {comp["input_min_height"] - 16}px;
    font-size: {t["size_sm"]}px;
    font-weight: 700;
}}

QPushButton#AirTeachSendCommandBtn:hover {{
    background-color: {c["accent_primary_hover"]};
}}
"""


__all__ = [
    "PRIMITIVE_COLORS",
    "COLORS",
    "SPACING",
    "TYPOGRAPHY",
    "COMPONENT_TOKENS",
    "FSM_NEON_COLORS",
    "CROSS_SECTION_PALETTE",
    "FORBIDDEN_UI_JARGON",
    "resolve_fsm_neon_color",
    "resolve_cross_section_style",
    "contrast_ratio",
    "load_classroom_fonts",
    "make_vietnamese_font",
    "find_forbidden_ui_jargon",
    "audit_widget_tree_copy",
    "build_teacher_qss",
]
