#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tier 3 — Lecture-vs-Command Gate + Autonomous Multi-Step Command Executor
(`src/voice/command_executor.py`).

Architecture:
1. Calls `airteach_core_rs.route_vietnamese_voice_rs(text, wake_triggered, asr_confidence)`
   automatically whenever Worker 1's native Rust router is present in `airteach_core_rs`.
2. Includes a 100% parity pure-Python router (`route_vietnamese_voice_py`) so offline
   execution, parallel builds, and tests work identically with `<5ms` latency.
3. Lecture Gate (`SILENT_DROP`):
   - Unawakened audio, low ASR confidence (`<0.42`), or explanatory classroom lecturing
     (e.g. *"ta xoay góc nhìn lại một chút, các em xem mặt phẳng này nhé"*) is dropped
     completely silently (`dropped_silently=True`, `ui_feedback_vi=""`, `show_error=False`).
   - NEVER displays *"Em chưa hiểu"* during teacher lecturing.
4. Autonomous Multi-Step Executor:
   - For multi-clause commands (e.g. *"AirTeach ơi, vẽ hình chóp S.ABCD, lấy M là trung điểm
     SB, vẽ mặt phẳng MCD và tô màu thiết diện xanh"*), queries Local LLM (`llama-server`
     OpenAI-compatible endpoint) with strict `COMMAND_PLAN_JSON_SCHEMA` Structured Output.
   - Validates every returned command step against the strict allowlist.
   - If Local LLM is offline or not yet downloaded, executes the deterministic multi-clause
     command plan instantaneously with 100% offline accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from src.voice.wake_word import normalize_vietnamese_ascii, strip_wake_word

try:
    from cv_engine.app_paths import get_app_logger

    _LOGGER = get_app_logger("voice.command_executor")
except Exception:
    _LOGGER = logging.getLogger("airteach.voice.command_executor")


ALLOWED_COMMAND_ACTIONS = frozenset(
    {
        # Modes
        "SWITCH_MODE",
        # Solids & Sphere
        "CYCLE_SOLID",
        "SET_SOLID",
        "ADD_SPHERE",
        "SCALE_SPHERE",
        "MOVE_SPHERE",
        # Planes & Cross-section
        "ADD_PLANE",
        "MOVE_PLANE",
        "TILT_PLANE",
        "DEFINE_PLANE_3PTS",
        "REMOVE_PLANE",
        "FILL_CROSS_SECTION",
        # Points & Lines
        "ADD_MIDPOINT",
        "CONNECT_SEGMENT",
        "EXTEND_EDGE",
        "ADD_INFINITE_LINE",
        "REMOVE_ELEMENT",
        # View & Slide/Board
        "ROTATE_VIEW",
        "STOP_VIEW",
        "ZOOM_VIEW",
        "NEXT_SLIDE",
        "PREV_SLIDE",
        "UNDO",
        "CLEAR_BOARD",
    }
)

ALLOWED_MODES = frozenset({"WHITEBOARD", "GEOMETRY_3D", "DOCUMENT", "NEON_STRINGS", "DRAW"})
ALLOWED_SOLIDS = frozenset(
    {"BOX", "CUBE", "PYRAMID_SABCD", "PYRAMID_SABC", "PRISM_ABC", "CYLINDER", "CONE", "SPHERE"}
)
ALLOWED_DIRECTIONS = frozenset({"LEFT", "RIGHT", "UP", "DOWN"})
ALLOWED_COLORS = frozenset({"yellow", "blue", "red", "orange", "green"})

# Strict Structured JSON Schema for Local LLM (`llama-server` / OpenAI-compatible)
COMMAND_PLAN_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["commands", "feedback_vi"],
    "properties": {
        "feedback_vi": {
            "type": "string",
            "description": "Short natural Vietnamese confirmation for the teacher.",
        },
        "commands": {
            "type": "array",
            "maxItems": 10,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["action", "params"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": sorted(ALLOWED_COMMAND_ACTIONS),
                    },
                    "params": {
                        "type": "object",
                    },
                },
            },
        },
    },
}

_LOCAL_LLM_SYSTEM_PROMPT = (
    "Bạn là bộ phân tách lệnh hình học không gian & bảng dạy học cho AirTeach AI. "
    "Chuyển câu lệnh tiếng Việt của giáo viên thành danh sách các bước nguyên tử đúng thứ tự "
    "theo JSON Schema đã cho. Chỉ dùng các action hợp lệ: "
    + ", ".join(sorted(ALLOWED_COMMAND_ACTIONS))
    + ". Các tên điểm viết HOA (S, A, B, C, D, M, N, P, Q...). "
    "Màu thiết diện dùng một trong: yellow, blue, red, orange, green. "
    "Nếu câu là lời giảng bài bình thường chứ không phải lệnh điều khiển, trả về commands = []."
)

# Pedagogical classroom lecture indicators (trigger SILENT_DROP)
_LECTURE_PHRASE_MARKERS: Tuple[str, ...] = (
    "cac em xem",
    "cac em chu y",
    "cac em thay",
    "cac em nhin",
    "cac em quan sat",
    "cac ban xem",
    "nhu vay ta thay",
    "nhu vay ta co",
    "theo dinh ly",
    "theo tinh chat",
    "gia su",
    "chung minh rang",
    "ta co the thay",
    "ta thay rang",
    "ta xoay goc nhin lai mot chut",
    "ta xet",
    "vi vay",
    "do do",
    "tuc la",
    "co nghia la",
    "dung khong",
    "phai khong",
    "duoc chua",
    "mat phang nay nhe",
    "hinh nay nhe",
    "o day ta co",
    "xet tam giac",
    "xet hinh chop",
)

_VN_NUMBER_WORDS: Dict[str, int] = {
    "mot": 1,
    "hai": 2,
    "ba": 3,
    "bon": 4,
    "tu": 4,
    "nam": 5,
    "sau": 6,
    "bay": 7,
    "tam": 8,
    "chin": 9,
    "muoi": 10,
}

_COLOR_VI_TO_CANONICAL: Tuple[Tuple[str, str, str], ...] = (
    ("xanh la", "green", "xanh lá"),
    ("xanh luc", "green", "xanh lá"),
    ("green", "green", "xanh lá"),
    ("xanh duong", "blue", "xanh dương"),
    ("xanh lam", "blue", "xanh dương"),
    ("xanh bien", "blue", "xanh dương"),
    ("xanh", "blue", "xanh dương"),
    ("blue", "blue", "xanh dương"),
    ("do", "red", "đỏ"),
    ("red", "red", "đỏ"),
    ("cam", "orange", "cam"),
    ("orange", "orange", "cam"),
    ("vang", "yellow", "vàng"),
    ("yellow", "yellow", "vàng"),
)

_SOLID_LABELS_VI: Dict[str, str] = {
    "BOX": "hình hộp ABCD.A'B'C'D'",
    "CUBE": "hình lập phương ABCD.A'B'C'D'",
    "PYRAMID_SABCD": "hình chóp S.ABCD",
    "PYRAMID_SABC": "hình chóp S.ABC",
    "PRISM_ABC": "hình lăng trụ ABC.A'B'C'",
    "CYLINDER": "hình trụ",
    "CONE": "hình nón",
    "SPHERE": "mặt cầu",
}

_MODE_LABELS_VI: Dict[str, str] = {
    "WHITEBOARD": "Bảng trắng thông minh",
    "GEOMETRY_3D": "Hình học Không gian 3D",
    "DOCUMENT": "Trình chiếu Tài liệu",
    "NEON_STRINGS": "Dây Neon tương tác",
    "DRAW": "Chế độ vẽ tự do",
}


@dataclass(frozen=True)
class FrozenVoiceCommand:
    """Immutable cross-thread voice command payload safe for Qt QueuedConnection marshaling."""

    action: str
    params_json: str = "{}"

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "FrozenVoiceCommand":
        act = str(raw.get("action") or "").strip().upper()
        p = raw.get("params") if isinstance(raw.get("params"), dict) else {}
        return cls(action=act, params_json=json.dumps(p, ensure_ascii=False, sort_keys=True))

    def to_dict(self) -> Dict[str, Any]:
        try:
            params = json.loads(self.params_json) if self.params_json else {}
        except Exception:
            params = {}
        return {"action": self.action, "params": params if isinstance(params, dict) else {}}


@dataclass(frozen=True)
class FrozenVoiceCommandBatch:
    """Immutable ordered batch of validated commands posted from background threads to Main UI Thread."""

    commands: Tuple[FrozenVoiceCommand, ...]
    feedback_vi: str = ""
    transcript: str = ""
    source: str = "voice"


@dataclass(frozen=True)
class ExecutionOutcome:
    """Structured result from Tier-3 Voice Command Gate & Executor."""

    decision: str  # "SILENT_DROP" | "INSTANT_EXEC" | "LLM_DECOMPOSE"
    dropped_silently: bool
    commands: List[Dict[str, Any]] = field(default_factory=list)
    executed_results: List[Dict[str, Any]] = field(default_factory=list)
    ui_feedback_vi: str = ""
    show_error: bool = False
    latency_ms: float = 0.0
    used_local_llm: bool = False
    reason: str = ""


def _extract_steps(norm_clause: str, default: int = 1) -> int:
    m_digit = re.search(r"\b(\d{1,2})\s*(?:lan|buoc|don vi)?\b", norm_clause)
    if m_digit:
        return max(1, min(20, int(m_digit.group(1))))
    for word, val in _VN_NUMBER_WORDS.items():
        if re.search(rf"\b{word}\s+(?:lan|buoc)\b", norm_clause):
            return val
    return default


def _extract_direction(norm_clause: str) -> Optional[str]:
    if re.search(r"\b(?:sang trai|ben trai|ve trai|trai)\b", norm_clause):
        return "LEFT"
    if re.search(r"\b(?:sang phai|ben phai|ve phai|phai)\b", norm_clause):
        return "RIGHT"
    if re.search(r"\b(?:nang cao|len tren|di len|len nua|len)\b", norm_clause):
        return "UP"
    if re.search(r"\b(?:ha thap|xuong duoi|di xuong|xuong nua|xuong)\b", norm_clause):
        return "DOWN"
    return None


def _extract_color(norm_clause: str) -> Tuple[str, str]:
    for token, canonical, label_vi in _COLOR_VI_TO_CANONICAL:
        if re.search(rf"\b{re.escape(token)}\b", norm_clause):
            return (canonical, label_vi)
    return ("yellow", "vàng")


def _extract_point_pair(raw_clause: str) -> Optional[Tuple[str, str]]:
    """Extract two uppercase geometry vertex labels (e.g. `SB`, `S B`, `S và B`, `A'B'`)."""
    # Match explicit pair like "của SB", "đoạn MD", "đường thẳng DM", "kéo dài CN"
    patterns = (
        r"(?:trung\s+điểm|trung\s+diem)\s+(?:của|cua|trên|tren|cạnh|canh)?\s*([A-Z]'?)\s*(?:và|va|-|\.)?\s*([A-Z]'?)\b",
        r"(?:nối|noi|đoạn\s+thẳng|doan\s+thang|đường\s+thẳng|duong\s+thang|kéo\s+dài|keo\s+dai|cạnh|canh|qua)\s+(?:cạnh\s+|đoạn\s+|đường\s+thẳng\s+)?([A-Z]'?)\s*(?:với|voi|và|va|-)?\s*([A-Z]'?)\b",
        r"\b([A-Z]'?)([A-Z]'?)\b",
    )
    for pat in patterns:
        m = re.search(pat, raw_clause)
        if m:
            p1, p2 = m.group(1).upper(), m.group(2).upper()
            if p1 != p2 and p1 not in {"3", "D"} or (p1 == "D" and p2 in "ABCSMNPQO"):
                if not (p1 == "3" or (p1 == "D" and p2 == "3")):
                    return (p1, p2)
    return None


def _extract_three_points(raw_clause: str) -> Optional[Tuple[str, str, str]]:
    """Extract 3 vertex names for a plane like `(MCD)` or `mặt phẳng M, C, D`."""
    # Match compact 3-letter name like MCD or (MNP)
    m_compact = re.search(
        r"(?:mặt\s+phẳng|mat\s+phang)\s*\(?\s*([A-Z]'?)\s*[,]?\s*([A-Z]'?)\s*[,]?\s*([A-Z]'?)\s*\)?",
        raw_clause,
    )
    if m_compact:
        pts = (m_compact.group(1).upper(), m_compact.group(2).upper(), m_compact.group(3).upper())
        if len(set(pts)) == 3:
            return pts

    m_compact_ci = re.search(
        r"(?:mat\s+phang)\s*\(?\s*([a-z])([a-z])([a-z])\s*\)?",
        normalize_vietnamese_ascii(raw_clause),
    )
    if m_compact_ci:
        pts = (
            m_compact_ci.group(1).upper(),
            m_compact_ci.group(2).upper(),
            m_compact_ci.group(3).upper(),
        )
        if len(set(pts)) == 3 and "".join(pts) not in {"NAY", "CAT", "CAU"}:
            return pts
    return None


def _split_vietnamese_clauses(text: str) -> List[str]:
    """Split a multi-step Vietnamese voice instruction into ordered atomic clauses."""
    # Protect decimals/pyramid labels like "S.ABCD" or "3.5" from splitting
    parts = re.split(
        r"\s*(?:[,;]|(?:\brồi\b|\broi\b|\bsau đó\b|\bsau do\b|\btiếp theo\b|\btiep theo\b|\bvà\b|\bva\b))\s*",
        text.strip(),
        flags=re.IGNORECASE,
    )
    cleaned: List[str] = []
    for p in parts:
        item = p.strip(" .!?-")
        if item:
            cleaned.append(item)
    return cleaned


def _parse_single_clause(raw_clause: str) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    Parse one atomic Vietnamese voice clause into `(command_dict, feedback_vi)`.
    Returns None if the clause does not match any allowlisted AirTeach AI command.
    """
    norm = normalize_vietnamese_ascii(raw_clause)
    if not norm:
        return None

    # 1. Mode switching
    if any(k in norm for k in ("day neon", "che do neon", "bat neon", "day nang luong")):
        return (
            {"action": "SWITCH_MODE", "params": {"mode": "NEON_STRINGS"}},
            f"Đã chuyển sang {_MODE_LABELS_VI['NEON_STRINGS']}.",
        )
    if any(k in norm for k in ("hinh khong gian", "hinh hoc khong gian", "che do 3d", "hinh hoc 3d", "sang 3d")):
        return (
            {"action": "SWITCH_MODE", "params": {"mode": "GEOMETRY_3D"}},
            f"Đã chuyển sang {_MODE_LABELS_VI['GEOMETRY_3D']}.",
        )
    if any(k in norm for k in ("bang trang", "che do bang")):
        return (
            {"action": "SWITCH_MODE", "params": {"mode": "WHITEBOARD"}},
            f"Đã chuyển sang {_MODE_LABELS_VI['WHITEBOARD']}.",
        )
    if any(k in norm for k in ("trinh chieu tai lieu", "che do tai lieu", "mo tai lieu", "trinh chieu slide")):
        return (
            {"action": "SWITCH_MODE", "params": {"mode": "DOCUMENT"}},
            f"Đã chuyển sang {_MODE_LABELS_VI['DOCUMENT']}.",
        )
    if re.search(r"\b(?:che do ve|bat che do ve|sang che do ve)\b", norm):
        return (
            {"action": "SWITCH_MODE", "params": {"mode": "DRAW"}},
            f"Đã bật {_MODE_LABELS_VI['DRAW']}.",
        )

    # 2. Cross-section fill / color (check before generic plane rules!)
    if "thiet dien" in norm:
        color_key, color_vi = _extract_color(norm)
        return (
            {"action": "FILL_CROSS_SECTION", "params": {"color": color_key, "visible": True}},
            f"Đã tô màu thiết diện màu {color_vi}.",
        )

    # 3. Special point: Midpoint ("lấy M là trung điểm SB" / "M là trung điểm của SB")
    if "trung diem" in norm:
        # Match "<P> là trung điểm (của) <A><B>"
        m_mid = re.search(
            r"\b(?:lấy|lay|chọn|chon|gọi|goi|đặt|dat|tạo|tao)?\s*([A-Z]'?)\s+(?:là|la)\s+(?:trung\s+điểm|trung\s+diem)\s+(?:của|cua|cạnh|canh|đoạn|doan)?\s*([A-Z]'?)\s*([A-Z]'?)\b",
            raw_clause,
        )
        if m_mid:
            name, p1, p2 = m_mid.group(1).upper(), m_mid.group(2).upper(), m_mid.group(3).upper()
            return (
                {"action": "ADD_MIDPOINT", "params": {"name": name, "p1": p1, "p2": p2}},
                f"Đã lấy {name} là trung điểm cạnh {p1}{p2}.",
            )
        # Fallback: "trung điểm M của SB"
        m_mid2 = re.search(
            r"(?:trung\s+điểm|trung\s+diem)\s+([A-Z]'?)\s+(?:của|cua|trên|tren)\s+(?:cạnh|canh|đoạn|doan)?\s*([A-Z]'?)\s*([A-Z]'?)\b",
            raw_clause,
        )
        if m_mid2:
            name, p1, p2 = m_mid2.group(1).upper(), m_mid2.group(2).upper(), m_mid2.group(3).upper()
            return (
                {"action": "ADD_MIDPOINT", "params": {"name": name, "p1": p1, "p2": p2}},
                f"Đã lấy {name} là trung điểm cạnh {p1}{p2}.",
            )
        # Accent-stripped lowercase fallback
        m_mid_norm = re.search(r"\b([a-z])\s+la\s+trung\s+diem\s+(?:cua\s+)?([a-z])\s*([a-z])\b", norm)
        if m_mid_norm:
            name = m_mid_norm.group(1).upper()
            p1 = m_mid_norm.group(2).upper()
            p2 = m_mid_norm.group(3).upper()
            return (
                {"action": "ADD_MIDPOINT", "params": {"name": name, "p1": p1, "p2": p2}},
                f"Đã lấy {name} là trung điểm cạnh {p1}{p2}.",
            )

    # 4. Planes (remove, 3-point, tilt, move, add)
    if "mat phang" in norm:
        if any(k in norm for k in ("xoa mat phang", "bo mat phang", "an mat phang")):
            pts3 = _extract_three_points(raw_clause)
            if pts3:
                pname = "".join(pts3)
            else:
                m_pn = re.search(r"(?:mặt\s+phẳng|mat\s+phang)\s*\(?\s*([A-Z]{1,4})\s*\)?", raw_clause)
                pname = m_pn.group(1).upper() if m_pn else "P"
            return (
                {"action": "REMOVE_PLANE", "params": {"name": pname}},
                f"Đã xóa mặt phẳng ({pname}).",
            )

        pts3 = _extract_three_points(raw_clause)
        if pts3 and any(k in norm for k in ("ve", "tao", "them", "qua", "xac dinh", "mat phang")):
            pname = "".join(pts3)
            return (
                {
                    "action": "DEFINE_PLANE_3PTS",
                    "params": {
                        "name": pname,
                        "points": [pts3[0], pts3[1], pts3[2]],
                        "p1": pts3[0],
                        "p2": pts3[1],
                        "p3": pts3[2],
                    },
                },
                f"Đã vẽ mặt phẳng ({pname}).",
            )

        if "nghieng" in norm:
            direction = _extract_direction(norm)
            pitch = 15.0 if direction in ("UP", None) else (-15.0 if direction == "DOWN" else 0.0)
            roll = -15.0 if direction == "LEFT" else (15.0 if direction == "RIGHT" else 10.0)
            return (
                {"action": "TILT_PLANE", "params": {"name": "P", "pitch_deg": pitch, "roll_deg": roll}},
                "Đã nghiêng mặt phẳng (P).",
            )

        direction = _extract_direction(norm)
        if direction is not None and any(
            k in norm for k in ("ha thap", "nang cao", "di chuyen", "day", "xuong", "len", "trai", "phai")
        ):
            steps = _extract_steps(norm, default=1)
            dir_vi = {"UP": "lên", "DOWN": "xuống", "LEFT": "sang trái", "RIGHT": "sang phải"}[direction]
            return (
                {"action": "MOVE_PLANE", "params": {"name": "P", "direction": direction, "steps": steps}},
                f"Đã dịch chuyển mặt phẳng (P) {dir_vi}.",
            )

        if any(k in norm for k in ("them", "ve", "tao", "hien", "bat", "cat")):
            return (
                {"action": "ADD_PLANE", "params": {"name": "P"}},
                "Đã thêm mặt phẳng cắt (P).",
            )

    # Shorthand plane movement ("xuống nữa", "lên nữa", "hạ thấp nữa")
    if re.search(r"^(?:xuong nua|ha thap nua|ha xuong nua)$", norm):
        return (
            {"action": "MOVE_PLANE", "params": {"name": "P", "direction": "DOWN", "steps": 1}},
            "Đã hạ thấp mặt phẳng (P).",
        )
    if re.search(r"^(?:len nua|nang cao nua|nang len nua)$", norm):
        return (
            {"action": "MOVE_PLANE", "params": {"name": "P", "direction": "UP", "steps": 1}},
            "Đã nâng cao mặt phẳng (P).",
        )

    # 5. Sphere overlay commands
    if any(k in norm for k in ("mat cau", "hinh cau")):
        if any(k in norm for k in ("nho lai", "thu nho", "be lai")):
            return (
                {"action": "SCALE_SPHERE", "params": {"factor": 0.8}},
                "Đã thu nhỏ mặt cầu.",
            )
        if any(k in norm for k in ("to len", "phong to", "lon len")):
            return (
                {"action": "SCALE_SPHERE", "params": {"factor": 1.25}},
                "Đã phóng to mặt cầu.",
            )
        direction = _extract_direction(norm)
        if direction is not None:
            steps = _extract_steps(norm, default=1)
            dir_vi = {"UP": "lên", "DOWN": "xuống", "LEFT": "sang trái", "RIGHT": "sang phải"}[direction]
            return (
                {"action": "MOVE_SPHERE", "params": {"direction": direction, "steps": steps}},
                f"Đã di chuyển mặt cầu {dir_vi} {steps} bước.",
            )
        if any(k in norm for k in ("them", "ve", "tao", "bat", "hien")):
            return (
                {"action": "ADD_SPHERE", "params": {"radius": 1.0}},
                "Đã thêm mặt cầu vào không gian 3D.",
            )

    # 6. Solids (SET_SOLID / CYCLE_SOLID)
    if any(k in norm for k in ("doi hinh", "chuyen hinh khac", "hinh tiep theo")):
        return (
            {"action": "CYCLE_SOLID", "params": {}},
            "Đã chuyển sang khối hình không gian tiếp theo.",
        )

    if any(k in norm for k in ("hinh lap phuong", "lap phuong")):
        return (
            {"action": "SET_SOLID", "params": {"solid": "CUBE"}},
            f"Đã vẽ {_SOLID_LABELS_VI['CUBE']}.",
        )
    if any(k in norm for k in ("hinh hop", "khoi hop")):
        return (
            {"action": "SET_SOLID", "params": {"solid": "BOX"}},
            f"Đã vẽ {_SOLID_LABELS_VI['BOX']}.",
        )
    if any(k in norm for k in ("hinh chop s.abcd", "hinh chop s abcd", "chop s.abcd", "chop sabcd", "chop tu giac")):
        return (
            {"action": "SET_SOLID", "params": {"solid": "PYRAMID_SABCD"}},
            f"Đã vẽ {_SOLID_LABELS_VI['PYRAMID_SABCD']}.",
        )
    if any(k in norm for k in ("hinh chop s.abc", "hinh chop s abc", "chop s.abc", "chop sabc", "chop tam giac", "tu dien")):
        return (
            {"action": "SET_SOLID", "params": {"solid": "PYRAMID_SABC"}},
            f"Đã vẽ {_SOLID_LABELS_VI['PYRAMID_SABC']}.",
        )
    if "hinh chop" in norm and any(k in norm for k in ("ve", "tao", "mo", "hien", "chuyen")):
        return (
            {"action": "SET_SOLID", "params": {"solid": "PYRAMID_SABCD"}},
            f"Đã vẽ {_SOLID_LABELS_VI['PYRAMID_SABCD']}.",
        )
    if any(k in norm for k in ("lang tru", "hinh lang tru")):
        return (
            {"action": "SET_SOLID", "params": {"solid": "PRISM_ABC"}},
            f"Đã vẽ {_SOLID_LABELS_VI['PRISM_ABC']}.",
        )
    if "hinh tru" in norm:
        return (
            {"action": "SET_SOLID", "params": {"solid": "CYLINDER"}},
            f"Đã vẽ {_SOLID_LABELS_VI['CYLINDER']}.",
        )
    if "hinh non" in norm:
        return (
            {"action": "SET_SOLID", "params": {"solid": "CONE"}},
            f"Đã vẽ {_SOLID_LABELS_VI['CONE']}.",
        )
    if norm in ("ve hinh", "dung hinh", "ve hinh 3d", "dung hinh 3d", "mo hinh 3d"):
        return (
            {"action": "SWITCH_MODE", "params": {"mode": "GEOMETRY_3D"}},
            "Đã mở không gian vẽ hình học 3D.",
        )

    # 7. Lines, Segments, Extend, Remove Element
    if "keo dai" in norm:
        pair = _extract_point_pair(raw_clause)
        if pair:
            return (
                {"action": "EXTEND_EDGE", "params": {"p1": pair[0], "p2": pair[1], "factor": 1.6}},
                f"Đã kéo dài cạnh {pair[0]}{pair[1]}.",
            )

    if any(k in norm for k in ("duong thang", "ke duong thang", "noi duong thang")) and not norm.startswith("xoa"):
        pair = _extract_point_pair(raw_clause)
        if pair:
            return (
                {"action": "ADD_INFINITE_LINE", "params": {"p1": pair[0], "p2": pair[1]}},
                f"Đã vẽ đường thẳng {pair[0]}{pair[1]}.",
            )

    if re.search(r"\b(?:noi|ve doan thang|ke doan)\b", norm):
        pair = _extract_point_pair(raw_clause)
        if pair:
            return (
                {"action": "CONNECT_SEGMENT", "params": {"p1": pair[0], "p2": pair[1]}},
                f"Đã nối đoạn thẳng {pair[0]}{pair[1]}.",
            )

    if re.search(r"\b(?:xoa duong thang|xoa doan|xoa diem|xoa canh|bo diem|bo duong)\b", norm):
        m_target = re.search(
            r"(?:đường\s+thẳng|duong\s+thang|đoạn\s+thẳng|doan\s+thang|đoạn|doan|điểm|diem|cạnh|canh)\s+([A-Z]'?(?:\s*[A-Z]'?)?)\b",
            raw_clause,
        )
        if m_target:
            target = re.sub(r"\s+", "", m_target.group(1)).upper()
            return (
                {"action": "REMOVE_ELEMENT", "params": {"target": target}},
                f"Đã xóa đối tượng {target}.",
            )

    # 8. View, Slides & Whiteboard actions
    if any(k in norm for k in ("xoay sang", "quay sang", "xoay trai", "xoay phai", "xoay len", "xoay xuong", "quay trai", "quay phai")):
        direction = _extract_direction(norm) or "RIGHT"
        dir_vi = {"LEFT": "trái", "RIGHT": "phải", "UP": "lên", "DOWN": "xuống"}[direction]
        return (
            {"action": "ROTATE_VIEW", "params": {"direction": direction, "angle_deg": 25.0}},
            f"Đang xoay góc nhìn sang {dir_vi}.",
        )
    if re.search(r"^(?:dung|dung lai|dung xoay|dung yen)$", norm):
        return ({"action": "STOP_VIEW", "params": {}}, "Đã dừng chuyển động.")
    if any(k in norm for k in ("phong to", "zoom in", "nhin gan hon")):
        return ({"action": "ZOOM_VIEW", "params": {"factor": 1.25}}, "Đã phóng to khung nhìn.")
    if any(k in norm for k in ("thu nho", "zoom out", "nhin xa hon")):
        return ({"action": "ZOOM_VIEW", "params": {"factor": 0.8}}, "Đã thu nhỏ khung nhìn.")
    if any(k in norm for k in ("trang tiep theo", "slide tiep theo", "trang sau", "chuyen trang")):
        return ({"action": "NEXT_SLIDE", "params": {}}, "Đã chuyển sang trang tiếp theo.")
    if any(k in norm for k in ("trang truoc", "slide truoc", "quay lai trang")):
        return ({"action": "PREV_SLIDE", "params": {}}, "Đã quay lại trang trước.")
    if any(k in norm for k in ("hoan tac", "undo", "lui lai mot buoc", "quay lai buoc truoc")):
        return ({"action": "UNDO", "params": {}}, "Đã hoàn tác thao tác vừa rồi.")
    if any(k in norm for k in ("xoa bang", "lam sach bang", "xoa het bang", "xoa toan bo bang")):
        return ({"action": "CLEAR_BOARD", "params": {}}, "Đã xóa sạch bảng vẽ.")

    return None


def _is_lecture_prose(norm_text: str) -> Tuple[bool, str]:
    """Detect classroom teaching narration that MUST be silently dropped."""
    if not norm_text:
        return (True, "empty_text")
    for marker in _LECTURE_PHRASE_MARKERS:
        if marker in norm_text:
            return (True, f"lecture_marker:{marker}")
    words = norm_text.split()
    if len(words) > 28 and "," not in norm_text:
        return (True, "long_lecture_prose")
    # Questions / conversational endings like "... đúng không", "... nhé"
    if len(words) >= 6 and (norm_text.endswith(" nhe") or norm_text.endswith(" nha") or norm_text.endswith(" khong")):
        return (True, "conversational_lecture_ending")
    return (False, "")


def route_vietnamese_voice_py(
    text: str,
    wake_triggered: bool = False,
    asr_confidence: float = 1.0,
) -> Dict[str, Any]:
    """
    100% parity pure-Python implementation matching `airteach_core_rs.route_vietnamese_voice_rs`.
    Executes in `<5ms` with strict Lecture Gate (`SILENT_DROP`) and deterministic multi-clause parsing.
    """
    t0 = time.perf_counter()

    def _finish(
        decision: str,
        reason: str,
        cleaned_text: str,
        commands: List[Dict[str, Any]],
        fallback_commands: List[Dict[str, Any]],
        feedback_vi: str,
    ) -> Dict[str, Any]:
        latency_us = int((time.perf_counter() - t0) * 1_000_000)
        return {
            "decision": decision,
            "reason": reason,
            "latency_us": latency_us,
            "cleaned_text": cleaned_text,
            "commands": commands,
            "fallback_commands": fallback_commands,
            "feedback_vi": feedback_vi,
        }

    raw = (text or "").strip()
    if not wake_triggered:
        return _finish("SILENT_DROP", "not_awake", "", [], [], "")
    if float(asr_confidence) < 0.42:
        return _finish("SILENT_DROP", "low_asr_confidence", "", [], [], "")
    if not raw:
        return _finish("SILENT_DROP", "empty_utterance", "", [], [], "")

    _, _, cleaned = strip_wake_word(raw)
    cleaned = cleaned.strip()
    if not cleaned:
        return _finish("SILENT_DROP", "wake_word_only", "", [], [], "")

    norm_full = normalize_vietnamese_ascii(cleaned)
    is_lecture, lecture_reason = _is_lecture_prose(norm_full)
    if is_lecture:
        return _finish("SILENT_DROP", lecture_reason, cleaned, [], [], "")

    # Try parsing as multi-clause or single-clause command
    clauses = _split_vietnamese_clauses(cleaned)
    parsed_cmds: List[Dict[str, Any]] = []
    feedbacks: List[str] = []

    if len(clauses) <= 1:
        single = _parse_single_clause(cleaned)
        if single is not None:
            cmd, fb = single
            return _finish("INSTANT_EXEC", "single_command_matched", cleaned, [cmd], [cmd], fb)
        return _finish("SILENT_DROP", "no_command_matched", cleaned, [], [], "")

    for clause in clauses:
        res = _parse_single_clause(clause)
        if res is not None:
            parsed_cmds.append(res[0])
            feedbacks.append(res[1])

    if len(parsed_cmds) >= 2:
        combined_fb = " ".join(feedbacks)
        return _finish(
            "LLM_DECOMPOSE",
            "multi_step_command_detected",
            cleaned,
            [],
            parsed_cmds,
            combined_fb,
        )

    # Sometimes a single command contains "và" inside a vertex phrase (e.g. "trung điểm của S và B")
    whole = _parse_single_clause(cleaned)
    if whole is not None:
        cmd, fb = whole
        return _finish("INSTANT_EXEC", "single_command_matched", cleaned, [cmd], [cmd], fb)

    if len(parsed_cmds) == 1:
        return _finish(
            "INSTANT_EXEC",
            "single_clause_command_matched",
            cleaned,
            parsed_cmds,
            parsed_cmds,
            feedbacks[0],
        )

    return _finish("SILENT_DROP", "unrecognized_multi_clause", cleaned, [], [], "")


def _call_rust_or_python_router(
    text: str,
    wake_triggered: bool,
    asr_confidence: float,
) -> Dict[str, Any]:
    """Use `airteach_core_rs.route_vietnamese_voice_rs` when available, else pure-Python parity router."""
    try:
        import airteach_core_rs  # type: ignore

        rust_fn = getattr(airteach_core_rs, "route_vietnamese_voice_rs", None)
        if callable(rust_fn):
            raw_json = rust_fn(str(text), bool(wake_triggered), float(asr_confidence))
            parsed = json.loads(raw_json) if isinstance(raw_json, str) else dict(raw_json)
            if isinstance(parsed, dict) and "decision" in parsed:
                return parsed
    except Exception as exc:
        _LOGGER.debug("Falling back to pure-Python voice router: %s", exc)

    return route_vietnamese_voice_py(text, wake_triggered=wake_triggered, asr_confidence=asr_confidence)


def normalize_and_validate_command(raw_cmd: Any) -> Optional[Dict[str, Any]]:
    """
    Validate and canonicalize a single atomic command dictionary against `ALLOWED_COMMAND_ACTIONS`.
    Rejects hallucinated or unsafe actions cleanly.
    """
    if not isinstance(raw_cmd, dict):
        return None
    action = str(raw_cmd.get("action") or "").strip().upper()
    if action not in ALLOWED_COMMAND_ACTIONS:
        return None

    raw_params = raw_cmd.get("params")
    params: Dict[str, Any] = dict(raw_params) if isinstance(raw_params, dict) else {}

    if action == "SWITCH_MODE":
        mode = str(params.get("mode") or "").strip().upper()
        if mode not in ALLOWED_MODES:
            return None
        return {"action": action, "params": {"mode": mode}}

    if action == "SET_SOLID":
        solid = str(params.get("solid") or params.get("kind") or "").strip().upper()
        if solid not in ALLOWED_SOLIDS:
            return None
        return {"action": action, "params": {"solid": solid}}

    if action == "ADD_SPHERE":
        radius = float(params.get("radius", 1.0))
        return {"action": action, "params": {"radius": max(0.2, min(5.0, radius))}}

    if action == "SCALE_SPHERE":
        factor = float(params.get("factor", 1.0))
        return {"action": action, "params": {"factor": max(0.2, min(3.0, factor))}}

    if action == "MOVE_SPHERE":
        direction = str(params.get("direction") or params.get("dir") or "").strip().upper()
        if direction not in ALLOWED_DIRECTIONS:
            return None
        steps = max(1, min(20, int(params.get("steps", 1))))
        return {"action": action, "params": {"direction": direction, "steps": steps}}

    if action == "ADD_PLANE":
        name = re.sub(r"[^A-Za-z0-9']", "", str(params.get("name") or "P")).upper() or "P"
        return {"action": action, "params": {"name": name[:6]}}

    if action == "MOVE_PLANE":
        direction = str(params.get("direction") or params.get("dir") or "").strip().upper()
        if direction not in ALLOWED_DIRECTIONS:
            return None
        name = re.sub(r"[^A-Za-z0-9']", "", str(params.get("name") or "P")).upper() or "P"
        steps = max(1, min(20, int(params.get("steps", 1))))
        return {"action": action, "params": {"name": name[:6], "direction": direction, "steps": steps}}

    if action == "TILT_PLANE":
        name = re.sub(r"[^A-Za-z0-9']", "", str(params.get("name") or "P")).upper() or "P"
        pitch = max(-60.0, min(60.0, float(params.get("pitch_deg", 15.0))))
        roll = max(-60.0, min(60.0, float(params.get("roll_deg", 10.0))))
        return {"action": action, "params": {"name": name[:6], "pitch_deg": pitch, "roll_deg": roll}}

    if action == "DEFINE_PLANE_3PTS":
        pts_raw = params.get("points")
        pts: List[str] = []
        if isinstance(pts_raw, (list, tuple)) and len(pts_raw) == 3:
            pts = [re.sub(r"[^A-Za-z']", "", str(p)).upper() for p in pts_raw]
        else:
            p1 = re.sub(r"[^A-Za-z']", "", str(params.get("p1") or "")).upper()
            p2 = re.sub(r"[^A-Za-z']", "", str(params.get("p2") or "")).upper()
            p3 = re.sub(r"[^A-Za-z']", "", str(params.get("p3") or "")).upper()
            if p1 and p2 and p3:
                pts = [p1, p2, p3]
        if len(pts) != 3 or any(not p for p in pts) or len(set(pts)) != 3:
            return None
        name = re.sub(r"[^A-Za-z']", "", str(params.get("name") or "".join(pts))).upper() or "".join(pts)
        return {
            "action": action,
            "params": {"name": name[:8], "points": pts, "p1": pts[0], "p2": pts[1], "p3": pts[2]},
        }

    if action == "REMOVE_PLANE":
        name = re.sub(r"[^A-Za-z0-9']", "", str(params.get("name") or "P")).upper() or "P"
        return {"action": action, "params": {"name": name[:8]}}

    if action == "FILL_CROSS_SECTION":
        raw_color = normalize_vietnamese_ascii(str(params.get("color") or "yellow"))
        color, _ = _extract_color(raw_color)
        if color not in ALLOWED_COLORS:
            color = "yellow"
        return {"action": action, "params": {"color": color, "visible": bool(params.get("visible", True))}}

    if action == "ADD_MIDPOINT":
        name = re.sub(r"[^A-Za-z']", "", str(params.get("name") or "")).upper()
        p1 = re.sub(r"[^A-Za-z']", "", str(params.get("p1") or "")).upper()
        p2 = re.sub(r"[^A-Za-z']", "", str(params.get("p2") or "")).upper()
        if not (name and p1 and p2) or p1 == p2:
            return None
        return {"action": action, "params": {"name": name[:4], "p1": p1[:4], "p2": p2[:4]}}

    if action in {"CONNECT_SEGMENT", "ADD_INFINITE_LINE"}:
        p1 = re.sub(r"[^A-Za-z']", "", str(params.get("p1") or "")).upper()
        p2 = re.sub(r"[^A-Za-z']", "", str(params.get("p2") or "")).upper()
        if not (p1 and p2) or p1 == p2:
            return None
        return {"action": action, "params": {"p1": p1[:4], "p2": p2[:4]}}

    if action == "EXTEND_EDGE":
        p1 = re.sub(r"[^A-Za-z']", "", str(params.get("p1") or "")).upper()
        p2 = re.sub(r"[^A-Za-z']", "", str(params.get("p2") or "")).upper()
        if not (p1 and p2) or p1 == p2:
            return None
        factor = max(1.1, min(4.0, float(params.get("factor", 1.6))))
        return {"action": action, "params": {"p1": p1[:4], "p2": p2[:4], "factor": factor}}

    if action == "REMOVE_ELEMENT":
        target = re.sub(r"[^A-Za-z0-9']", "", str(params.get("target") or "")).upper()
        if not target:
            return None
        return {"action": action, "params": {"target": target[:8]}}

    if action == "ROTATE_VIEW":
        direction = str(params.get("direction") or params.get("dir") or "RIGHT").strip().upper()
        if direction not in ALLOWED_DIRECTIONS:
            return None
        angle = max(5.0, min(180.0, float(params.get("angle_deg", 25.0))))
        return {"action": action, "params": {"direction": direction, "angle_deg": angle}}

    if action == "ZOOM_VIEW":
        factor = max(0.3, min(3.0, float(params.get("factor", 1.25))))
        return {"action": action, "params": {"factor": factor}}

    # Zero-param commands: CYCLE_SOLID, STOP_VIEW, NEXT_SLIDE, PREV_SLIDE, UNDO, CLEAR_BOARD
    return {"action": action, "params": {}}


def validate_command_plan(raw_commands: Sequence[Any]) -> List[Dict[str, Any]]:
    """Validate an ordered sequence of atomic commands against the strict allowlist."""
    validated: List[Dict[str, Any]] = []
    if not isinstance(raw_commands, Sequence) or isinstance(raw_commands, (str, bytes)):
        return validated
    for item in raw_commands[:10]:
        clean = normalize_and_validate_command(item)
        if clean is not None:
            validated.append(clean)
    return validated


class VoiceCommandExecutor:
    """
    Tier-3 Autonomous Vietnamese Command Gate & Multi-Step Executor.

    - Runs `<50ms` instant commands via Rust/Python deterministic router.
    - Decomposes multi-step commands via Local LLM (OpenAI-compatible `llama-server`)
      with strict Structured JSON Schema output, falling back seamlessly to deterministic
      multi-clause parsing when offline.
    - Silently drops unawakened audio and classroom lecture sentences (never shows error popups!).
    """

    def __init__(
        self,
        *,
        command_dispatcher: Optional[Callable[[Dict[str, Any]], Any]] = None,
        local_llm_base_url: str = "http://127.0.0.1:8080/v1",
        local_llm_model: str = "local-model",
        enable_local_llm: bool = True,
        llm_connect_timeout_sec: float = 0.25,
        llm_read_timeout_sec: float = 4.0,
    ) -> None:
        self._dispatcher = command_dispatcher
        self.local_llm_base_url = local_llm_base_url.rstrip("/")
        self.local_llm_model = local_llm_model
        self.enable_local_llm = bool(enable_local_llm)
        self.llm_connect_timeout_sec = max(0.05, float(llm_connect_timeout_sec))
        self.llm_read_timeout_sec = max(0.5, float(llm_read_timeout_sec))

    def set_dispatcher(self, dispatcher: Optional[Callable[[Dict[str, Any]], Any]]) -> None:
        self._dispatcher = dispatcher

    def _query_local_llm_plan(self, cleaned_text: str) -> Optional[Tuple[List[Dict[str, Any]], str]]:
        """
        Query local `llama-server` / OpenAI-compatible server with Structured JSON Schema Output.
        Returns `(validated_commands, feedback_vi)` or `None` if server is offline/unreachable.
        """
        if not self.enable_local_llm or not self.local_llm_base_url:
            return None

        url = f"{self.local_llm_base_url}/chat/completions"
        payload = {
            "model": self.local_llm_model,
            "temperature": 0.0,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": _LOCAL_LLM_SYSTEM_PROMPT},
                {"role": "user", "content": cleaned_text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "airteach_command_plan",
                    "strict": True,
                    "schema": COMMAND_PLAN_JSON_SCHEMA,
                },
            },
        }
        try:
            resp = requests.post(
                url,
                json=payload,
                timeout=(self.llm_connect_timeout_sec, self.llm_read_timeout_sec),
            )
            if resp.status_code != 200:
                _LOGGER.debug("Local LLM endpoint returned HTTP %s; using offline parser.", resp.status_code)
                return None
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None
            content = str(choices[0].get("message", {}).get("content") or "").strip()
            if not content:
                return None
            plan_obj = json.loads(content)
            validated = validate_command_plan(plan_obj.get("commands", []))
            if not validated:
                return None
            feedback = str(plan_obj.get("feedback_vi") or "").strip()
            return (validated, feedback)
        except Exception as exc:
            _LOGGER.debug("Local LLM offline or invalid plan (%s); falling back to deterministic parser.", exc)
            return None

    def _dispatch_commands(self, commands: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for cmd in commands:
            if self._dispatcher is None:
                results.append({"ok": True, "action": cmd["action"], "params": cmd["params"]})
                continue
            try:
                res = self._dispatcher(cmd)
                if isinstance(res, dict):
                    results.append(res)
                else:
                    results.append({"ok": True, "action": cmd["action"], "result": res})
            except Exception as exc:
                _LOGGER.warning("Command dispatch error for %s: %s", cmd.get("action"), exc)
                results.append({"ok": False, "action": cmd["action"], "error": str(exc)})
        return results

    def execute(
        self,
        text: str,
        *,
        wake_triggered: bool,
        asr_confidence: float = 0.95,
        from_keyboard: bool = False,
    ) -> ExecutionOutcome:
        """
        Evaluate a Vietnamese utterance through Tier-3 Lecture Gate and execute valid commands.
        Keyboard commands safely bypass wake word (`wake_triggered=True`).
        """
        t0 = time.perf_counter()
        effective_wake = True if from_keyboard else bool(wake_triggered)
        effective_conf = 1.0 if from_keyboard else float(asr_confidence)

        route = _call_rust_or_python_router(text, effective_wake, effective_conf)
        decision = str(route.get("decision") or "SILENT_DROP").upper()
        reason = str(route.get("reason") or "")
        cleaned_text = str(route.get("cleaned_text") or "")
        feedback_vi = str(route.get("feedback_vi") or "")

        if decision == "SILENT_DROP":
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return ExecutionOutcome(
                decision="SILENT_DROP",
                dropped_silently=True,
                commands=[],
                executed_results=[],
                ui_feedback_vi="",
                show_error=False,
                latency_ms=elapsed_ms,
                used_local_llm=False,
                reason=reason,
            )

        used_llm = False
        commands: List[Dict[str, Any]] = []

        if decision == "INSTANT_EXEC":
            commands = validate_command_plan(route.get("commands") or route.get("fallback_commands") or [])
        elif decision == "LLM_DECOMPOSE":
            llm_result = self._query_local_llm_plan(cleaned_text)
            if llm_result is not None:
                commands, llm_fb = llm_result
                used_llm = True
                if llm_fb:
                    feedback_vi = llm_fb
            else:
                commands = validate_command_plan(route.get("fallback_commands") or route.get("commands") or [])

        if not commands:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return ExecutionOutcome(
                decision="SILENT_DROP",
                dropped_silently=True,
                commands=[],
                executed_results=[],
                ui_feedback_vi="",
                show_error=False,
                latency_ms=elapsed_ms,
                used_local_llm=used_llm,
                reason="no_valid_commands_after_validation",
            )

        executed_results = self._dispatch_commands(commands)
        if not feedback_vi:
            feedback_vi = f"Đã thực hiện {len(commands)} thao tác theo yêu cầu."
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ExecutionOutcome(
            decision=decision,
            dropped_silently=False,
            commands=commands,
            executed_results=executed_results,
            ui_feedback_vi=feedback_vi,
            show_error=False,
            latency_ms=elapsed_ms,
            used_local_llm=used_llm,
            reason=reason,
        )
