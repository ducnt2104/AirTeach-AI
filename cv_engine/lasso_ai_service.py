#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart Lasso-to-AI Service (`cv_engine/lasso_ai_service.py`)
for AirTeach AI (DNT - Victer):
- Supports both freehand polygon Lasso and rectangular region selection.
- Computes tight bounding box with configurable 15-20px padding (`DEFAULT_LASSO_PADDING_PX = 18`).
- Enhances cropped region contrast (grayscale/LAB contrast boost, grid reduction) and scales `<= 1024px`
  before transmitting to Local Vision LLM or Cloud Gemini.
- Defines the 4 Floating Action Bar flows:
  1. `SOLVE_AI`: Giải bằng AI
  2. `WRITE_SOLUTION_TO_BOARD`: Viết lời giải lên bảng
  3. `BEAUTIFY_LATEX`: Làm đẹp chữ/LaTeX (replaces handwritten strokes cleanly)
  4. `EXPLAIN_QUICK`: Giải thích nhanh
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from cv_engine.gemini_client import compress_snapshot_png


DEFAULT_LASSO_PADDING_PX = 18


class LassoQuickAction(str, Enum):
    SOLVE_AI = "SOLVE_AI"
    WRITE_SOLUTION_TO_BOARD = "WRITE_SOLUTION_TO_BOARD"
    BEAUTIFY_LATEX = "BEAUTIFY_LATEX"
    EXPLAIN_QUICK = "EXPLAIN_QUICK"
    GENERATE_QUIZ = "GENERATE_QUIZ"


@dataclass
class LassoSelectionRegion:
    polygon: List[Tuple[float, float]]
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float

    @property
    def rect_tuple(self) -> Tuple[float, float, float, float]:
        return (self.bbox_x, self.bbox_y, self.bbox_w, self.bbox_h)


def compute_lasso_bounding_box(
    points: Sequence[Tuple[float, float]],
    canvas_size: Tuple[float, float],
    padding: float = DEFAULT_LASSO_PADDING_PX,
) -> Optional[LassoSelectionRegion]:
    """Compute bounded rectangle `(x, y, w, h)` with `18px` padding around a Lasso polygon."""
    if len(points) < 2:
        return None
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    cw = max(64.0, float(canvas_size[0]))
    ch = max(64.0, float(canvas_size[1]))
    x0 = max(0.0, min(xs) - padding)
    y0 = max(0.0, min(ys) - padding)
    x1 = min(cw, max(xs) + padding)
    y1 = min(ch, max(ys) + padding)
    w = x1 - x0
    h = y1 - y0
    if w < 16.0 or h < 16.0:
        return None
    return LassoSelectionRegion(
        polygon=[(float(p[0]), float(p[1])) for p in points],
        bbox_x=x0,
        bbox_y=y0,
        bbox_w=w,
        bbox_h=h,
    )


def point_in_polygon(px: float, py: float, poly: Sequence[Tuple[float, float]]) -> bool:
    """Standard ray-casting algorithm checking whether `(px, py)` lies inside Lasso polygon."""
    if len(poly) < 3:
        return False
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-9 else 1e-9) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def stroke_inside_lasso(
    stroke_points: Sequence[Tuple[float, float]],
    region: LassoSelectionRegion,
) -> bool:
    """Return True if a majority or centroid of stroke points fall inside the lasso bbox/polygon."""
    if not stroke_points:
        return False
    if len(region.polygon) >= 5:
        hits = sum(1 for (x, y) in stroke_points if point_in_polygon(x, y, region.polygon))
        return hits >= max(1, int(math_ceil(len(stroke_points) * 0.4)))
    x0, y0, w, h = region.rect_tuple
    x1, y1 = x0 + w, y0 + h
    hits = sum(1 for (x, y) in stroke_points if x0 <= x <= x1 and y0 <= y <= y1)
    return hits >= max(1, int(math_ceil(len(stroke_points) * 0.4)))


def math_ceil(val: float) -> int:
    iv = int(val)
    return iv if val == iv else iv + 1


def enhance_lasso_crop_png(
    raw_png_bytes: bytes,
    max_dim: int = 1024,
    invert_dark: bool = True,
) -> Optional[bytes]:
    """
    Normalize handwritten/formula Lasso crops for Vision OCR & LaTeX beautification:
    - Upscales tiny crops (`min_dim < 320 px`) before filtering.
    - When `invert_dark=True` and mean luminance `< 128`, extracts foreground ink cleanly onto
      pure `#FFFFFF` paper (suppressing faint dark-mode grid lines instead of amplifying them).
    - Adds clean quiet padding (`>= 24 px`).
    - Applies `compress_snapshot_png(..., max_dim=max_dim)` LAST so final output satisfies `max(w, h) <= max_dim`.
    """
    if not raw_png_bytes:
        return None
    arr = np.frombuffer(raw_png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return raw_png_bytes

    h, w = bgr.shape[:2]
    min_dim = min(h, w)
    if 0 < min_dim < 320:
        scale = min(4.0, 320.0 / float(min_dim))
        new_w = max(w, int(round(w * scale)))
        new_h = max(h, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    pad = 28
    if max_dim > 0:
        cur_h, cur_w = bgr.shape[:2]
        if max(cur_w, cur_h) + 2 * pad > max_dim:
            fit_dim = max(64, int(max_dim) - 2 * pad)
            scale_down = float(fit_dim) / float(max(cur_w, cur_h))
            dst_w = min(fit_dim, max(1, int(round(cur_w * scale_down))))
            dst_h = min(fit_dim, max(1, int(round(cur_h * scale_down))))
            bgr = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))

    if invert_dark and mean_luma < 128.0:
        bg_color = np.median(bgr.reshape(-1, 3), axis=0).astype(np.float32)
        dist_from_bg = np.linalg.norm(bgr.astype(np.float32) - bg_color, axis=2)
        bg_noise = float(np.percentile(dist_from_bg, 85))
        max_dist = float(np.max(dist_from_bg))
        if max_dist > 36.0:
            thresh = min(max(45.0, bg_noise + 24.0), max(45.0, max_dist * 0.45))
            span = max(48.0, (max_dist - thresh) * 0.55)
            ink_strength = np.clip((dist_from_bg - thresh) / span, 0.0, 1.0)
            paper_gray = np.clip((1.0 - ink_strength) * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            paper_gray = np.clip(255.0 - gray.astype(np.float32), 0.0, 255.0).astype(np.uint8)
        enhanced = cv2.cvtColor(paper_gray, cv2.COLOR_GRAY2BGR)
        enhanced = cv2.copyMakeBorder(
            enhanced, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
    else:
        if mean_luma < 230.0:
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_ch)
            enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        else:
            enhanced = bgr
        if mean_luma >= 128.0:
            enhanced = cv2.copyMakeBorder(
                enhanced, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
        else:
            enhanced = cv2.copyMakeBorder(
                enhanced, pad, pad, pad, pad, cv2.BORDER_REPLICATE
            )

    ok, encoded = cv2.imencode(".png", enhanced, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
    if not ok:
        return raw_png_bytes
    return compress_snapshot_png(encoded.tobytes(), max_dim=max_dim)


def build_lasso_prompt(
    action: LassoQuickAction,
    free_regions_norm: Optional[Sequence[Sequence[int]]] = None,
) -> str:
    """Build targeted prompts for each of the 4 Smart Lasso Floating Action Bar buttons."""
    free_hint = ""
    if free_regions_norm:
        free_hint = (
            f" Hãy đặt nội dung vẽ/viết lời giải vào vùng trống bên cạnh theo hệ tọa độ [0..1000]: "
            f"{list(free_regions_norm)}."
        )
    if action == LassoQuickAction.SOLVE_AI:
        return (
            "Đọc chính xác đề bài, biểu thức hoặc sơ đồ viết tay trong ảnh vùng khoanh này "
            "và giải chi tiết từng bước bằng tiếng Việt. "
            "Không dùng ký tự $$$ hay thẻ <arrow>, dùng ký hiệu toán chuẩn."
            + free_hint
        )
    if action == LassoQuickAction.WRITE_SOLUTION_TO_BOARD:
        return (
            "Đọc chính xác bài toán trong ảnh vùng khoanh, phân tích đầy đủ cơ sở lý thuyết và lời giải chi tiết từng bước "
            "kèm công thức LaTeX chuẩn ($...$ / $$...$$), đồng thời đính kèm ở cuối một khối JSON "
            "```whiteboard_actions\n"
            '{"speech_or_text": "Đã viết lời giải lên bảng.", "actions": ['
            '{"type": "draw_text", "x": 420, "y": 140, "text": "Bước 1: ...", "color": "#00F5D4", "fontSize": 17}'
            "]}\n"
            "``` (theo hệ tọa độ [0..1000]) để đưa các bước trọng tâm vào vùng trống bên cạnh."
            + free_hint
        )
    if action == LassoQuickAction.BEAUTIFY_LATEX:
        return (
            "Hãy nhận diện chính xác nội dung viết tay trong ảnh này: "
            "nếu là công thức Toán/Lý/Hóa thì trả về đúng biểu thức LaTeX chuẩn (ví dụ: \\frac{-b \\pm \\sqrt{\\Delta}}{2a} hoặc H_2SO_4); "
            "nếu là văn bản chữ viết tay thì chép lại thành văn bản Tiếng Việt có dấu gọn đẹp. "
            "Chỉ trả về đúng nội dung nhận diện, không giải thích thêm."
        )
    if action == LassoQuickAction.GENERATE_QUIZ:
        return (
            "Dựa trên nội dung bài toán, biểu đồ hoặc đoạn văn trong ảnh vùng khoanh này, "
            "hãy tạo nhanh đúng 3 câu hỏi trắc nghiệm củng cố kiến thức (mỗi câu 4 đáp án A, B, C, D) "
            "kèm đáp án đúng và giải thích ngắn gọn bằng tiếng Việt (dùng LaTeX $...$ cho công thức)."
            + free_hint
        )
    return (
        "Hãy phân tích chuyên sâu, có cấu trúc Markdown rõ ràng (khái niệm cốt lõi, công thức LaTeX $...$/$$...$$, "
        "ví dụ minh họa và lưu ý lỗi sai thường gặp) cho nội dung trong ảnh vùng khoanh này "
        "theo ngôn ngữ sư phạm dễ hiểu cho học sinh."
        + free_hint
    )


_PREAMBLE_PREFIX_RE = re.compile(
    r"^(?:(?:(?:sure|certainly|of\s+course)[,!.:]?\s+)?(?:here\s+(?:is|are)|here's|below\s+is)(?:\s+[A-Za-zÀ-ỹ\s,'\"\-]{1,60}:|\s*:)?|"
    r"sure[,!.:]?|certainly[,!.:]?|of\s+course[,!.:]?|"
    r"the\s+(?:beautified\s+|recognized\s+|extracted\s+)?(?:latex|math|formula|expression|equation|result|answer|solution)\s*(?:is)?\s*:?|"
    r"(?:đây|dưới\s+đây)\s+là\s+[^:\n$\\=+\-*/^_{}()\[\]\d]{1,60}:\s*|"
    r"(?:công\s+thức|biểu\s+thức)(?:\s+(?:toán\s+học|latex|chuẩn|viết\s+tay|đã\s+làm\s+đẹp))?(?:\s+là)?\s*:?|"
    r"(?:kết\s+quả|đáp\s+án|lời\s+giải)(?:\s+là)?\s*:|"
    r"(?:latex|tex|math|output|result|answer|formula|expression|solution)\s*:)\s*",
    flags=re.IGNORECASE,
)
_POSTAMBLE_LINE_RE = re.compile(
    r"^(?:hope\s+this\s+helps|let\s+me\s+know|if\s+you\s+need|feel\s+free|note\s*:|"
    r"hy\s+vọng|nếu\s+bạn\s+cần|chúc\s+bạn|chú\s+ý\s*:|lưu\s+ý\s*:|vui\s+lòng)",
    flags=re.IGNORECASE,
)
_MATH_TOKEN_RE = re.compile(r"(?:\\[A-Za-z]+|[=+\-*/^_{}()\[\]$]|\d)")
_PROSE_CHECK_MATH_RE = re.compile(r"(?:\\[A-Za-z]+|[=+\-*/^_{}()\[\]]|\d)")


def _strip_md_line_decor(line: str) -> str:
    """Strip outer Markdown heading/quote/bullet/emphasis markers for preamble/postamble detection."""
    s = line.strip()
    s = re.sub(r"^(?:#{1,6}\s+|>\s*|[-*+]\s+)", "", s).strip()
    for _ in range(2):
        if len(s) >= 4 and ((s.startswith("**") and s.endswith("**")) or (s.startswith("__") and s.endswith("__"))):
            s = s[2:-2].strip()
        elif len(s) >= 2 and ((s.startswith("*") and s.endswith("*")) or (s.startswith("_") and s.endswith("_"))):
            s = s[1:-1].strip()
        else:
            break
    return s


def _unwrap_outer_math_delimiters(text: str) -> str:
    s = text.strip()
    for _ in range(2):
        if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
            inner = s[2:-2]
            if "$$" not in inner:
                s = inner.strip()
                continue
        elif s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4:
            inner = s[2:-2]
            if not re.search(r"(?<!\\)\\\]", inner) and not re.search(r"(?<!\\)\\\[", inner):
                s = inner.strip()
                continue
        elif s.startswith("$") and s.endswith("$") and s.count("$") == 2 and len(s) >= 2:
            s = s[1:-1].strip()
            continue
        break
    return s


def extract_clean_beautified_formula(ai_reply: str) -> str:
    """
    Extract crisp single-line or multi-line LaTeX formula from AI beautify response,
    stripping Markdown code fences, emphasis wrappers, and conversational preamble/postamble
    while preserving full multi-line math environments (`\\begin{cases}`, `$$...$$`, `\\[...\\]`).
    """
    cleaned = (ai_reply or "").strip()
    if not cleaned:
        return ""
    # Remove trailing whiteboard_actions JSON blocks if LLM included any
    cleaned = re.sub(r"```whiteboard_actions.*?```", "", cleaned, flags=re.DOTALL).strip()

    # Prefer extracting fenced code block body when present (drops surrounding prose)
    fence_match = re.search(
        r"```(?:latex|tex|math|text)?\s*\n?(.*?)\n?\s*```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        cleaned = re.sub(r"^```(?:latex|tex|math|text)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    lines = [ln.strip() for ln in cleaned.splitlines()]
    # Strip conversational preamble lines from the top
    while lines:
        head = lines[0]
        if not head:
            lines.pop(0)
            continue
        plain_head = _strip_md_line_decor(head)
        m_pre = _PREAMBLE_PREFIX_RE.match(plain_head)
        if m_pre:
            remainder = plain_head[m_pre.end() :].strip()
            if remainder and _MATH_TOKEN_RE.search(remainder):
                lines[0] = remainder
                break
            lines.pop(0)
            continue
        if plain_head.endswith(":") and not _PROSE_CHECK_MATH_RE.search(plain_head):
            lines.pop(0)
            continue
        break

    # Strip conversational postamble lines from the bottom
    while lines:
        tail = lines[-1]
        if not tail:
            lines.pop()
            continue
        plain_tail = _strip_md_line_decor(tail)
        if _POSTAMBLE_LINE_RE.match(plain_tail):
            lines.pop()
            continue
        if len(plain_tail.split()) >= 3 and plain_tail[-1] in ".!" and not _MATH_TOKEN_RE.search(plain_tail):
            lines.pop()
            continue
        break

    body = "\n".join(ln for ln in lines if ln).strip()
    if not body:
        return ""

    body = _unwrap_outer_math_delimiters(body)

    # Extract enclosed math span if single-line/prose-wrapped response still has surrounding prose
    for span_re in (
        re.compile(r"^(.*?)\$\$(.+?)\$\$(.*)$", flags=re.DOTALL),
        re.compile(r"^(.*?)\\\[(.+?)\\\](.*)$", flags=re.DOTALL),
        re.compile(r"^([^$]*?)\$([^$\n]+?)\$([^$]*)$"),
    ):
        m_span = span_re.match(body)
        if m_span:
            before, inner, after = m_span.group(1).strip(), m_span.group(2).strip(), m_span.group(3).strip()
            if inner and not _PROSE_CHECK_MATH_RE.search(before) and not _PROSE_CHECK_MATH_RE.search(after):
                body = inner
                break

    return _unwrap_outer_math_delimiters(body)
