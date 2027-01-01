#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Size Windows Icon & Brand Asset Generator for AirTeach AI.

Renders a supersampled 1024x1024 RGBA emblem featuring:
- Deep slate-indigo rounded smartboard badge with glowing cyan-gold rim
- Bright cyan-gold optical smartboard frame with subtle corner reticles
- Touchless articulated gesture hand silhouette with warm gold fingertip focus & tracking waves
- Geometric 3D crystal prism spark in the upper-right representing 3D Spatial Geometry & AI

Exports:
- assets/icons/airteach.ico (all 6 Windows sizes: 16, 32, 48, 64, 128, 256)
- assets/logo.ico (exact byte-for-byte synced copy of assets/icons/airteach.ico)
- assets/icons/airteach_256.png (256x256 RGBA for window titlebar & about dialogs)
- assets/icons/airteach_tray.png (64x64 RGBA for QSystemTrayIcon)
"""

from __future__ import annotations

import hashlib
import math
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ICON_SIZES: Tuple[Tuple[int, int], ...] = (
    (16, 16),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
)

DEFAULT_MASTER_SIZE = 1024


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t_clamped = max(0.0, min(1.0, t))
    return (
        int(round(_lerp(c1[0], c2[0], t_clamped))),
        int(round(_lerp(c1[1], c2[1], t_clamped))),
        int(round(_lerp(c1[2], c2[2], t_clamped))),
    )


def _build_diagonal_gradient(
    size: int,
    stops: Sequence[Tuple[float, Tuple[int, int, int]]],
    angle_deg: float = 135.0,
) -> Image.Image:
    """Create a smooth multi-stop linear gradient RGBA image at target size."""
    # Compute at 256x256 and smoothly upscale with BICUBIC for fast, band-free gradients.
    grid = min(size, 256)
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)

    grad_small = Image.new("RGBA", (grid, grid), (0, 0, 0, 255))
    px = grad_small.load()
    denom = max(1.0, float(grid - 1))

    # Project corners to normalize range [0, 1]
    corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    projs = [cx * dx + cy * dy for cx, cy in corners]
    p_min = min(projs)
    p_span = max(1e-6, max(projs) - p_min)

    ordered = sorted(stops, key=lambda item: item[0])
    for y in range(grid):
        ny = y / denom
        for x in range(grid):
            nx = x / denom
            t = ((nx * dx + ny * dy) - p_min) / p_span
            t = max(0.0, min(1.0, t))
            rgb = ordered[-1][1]
            for idx in range(len(ordered) - 1):
                t0, c0 = ordered[idx]
                t1, c1 = ordered[idx + 1]
                if t <= t1 or idx == len(ordered) - 2:
                    local = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
                    rgb = _lerp_color(c0, c1, local)
                    break
            px[x, y] = (rgb[0], rgb[1], rgb[2], 255)

    if grid != size:
        return grad_small.resize((size, size), Image.Resampling.BICUBIC)
    return grad_small


def _apply_radial_glow(
    base: Image.Image,
    center: Tuple[float, float],
    radius: float,
    color: Tuple[int, int, int],
    max_alpha: int,
) -> Image.Image:
    """Alpha-composite a soft circular radial glow onto the canvas."""
    w, h = base.size
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)
    cx, cy = center
    steps = 10
    for i in range(steps, 0, -1):
        frac = i / float(steps)
        r = radius * frac
        alpha = int(max_alpha * ((1.0 - frac * 0.72) ** 2))
        if alpha <= 0:
            continue
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(color[0], color[1], color[2], alpha))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(2.0, radius * 0.24)))
    return Image.alpha_composite(base, glow)


def _rounded_mask(size: int, box: Tuple[float, float, float, float], radius: float) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius=radius, fill=255)
    return mask


def _draw_thick_arc(
    draw: ImageDraw.ImageDraw,
    center: Tuple[float, float],
    radius: float,
    start_deg: float,
    end_deg: float,
    width: int,
    fill: Tuple[int, int, int, int],
) -> None:
    """Draw a smooth anti-aliased circular arc with rounded endcaps."""
    cx, cy = center
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    draw.arc(bbox, start=start_deg, end=end_deg, fill=fill, width=width)
    cap_r = width * 0.48
    for deg in (start_deg, end_deg):
        rad = math.radians(deg)
        px = cx + radius * math.cos(rad)
        py = cy + radius * math.sin(rad)
        draw.ellipse((px - cap_r, py - cap_r, px + cap_r, py + cap_r), fill=fill)


def _draw_hand_silhouette(size: int) -> Image.Image:
    """Render crisp touchless gesture hand (raised index pointer + ergonomic palm + thumb)."""
    s = float(size)
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)

    # Raised index finger shaft & rounded fingertip
    idx_x0, idx_x1 = s * 0.445, s * 0.555
    idx_top, idx_bot = s * 0.305, s * 0.625
    md.rounded_rectangle((idx_x0, idx_top, idx_x1, idx_bot), radius=s * 0.055, fill=255)

    # Ergonomic palm body
    md.rounded_rectangle((s * 0.375, s * 0.545, s * 0.650, s * 0.850), radius=s * 0.095, fill=255)

    # Subtle stepped knuckles on right side of index finger (middle, ring, pinky folded cleanly)
    md.rounded_rectangle((s * 0.540, s * 0.505, s * 0.635, s * 0.665), radius=s * 0.046, fill=255)
    md.rounded_rectangle((s * 0.612, s * 0.545, s * 0.695, s * 0.720), radius=s * 0.042, fill=255)
    md.rounded_rectangle((s * 0.652, s * 0.605, s * 0.722, s * 0.790), radius=s * 0.036, fill=255)

    # Left thumb tucked ergonomically outward
    thumb_pts = [
        (s * 0.390, s * 0.640),
        (s * 0.295, s * 0.575),
        (s * 0.275, s * 0.635),
        (s * 0.320, s * 0.740),
        (s * 0.405, s * 0.815),
    ]
    md.polygon(thumb_pts, fill=255)
    md.ellipse((s * 0.268, s * 0.562, s * 0.352, s * 0.646), fill=255)

    # Smooth wrist taper
    md.rounded_rectangle((s * 0.415, s * 0.770, s * 0.645, s * 0.880), radius=s * 0.055, fill=255)

    # Fill hand with vibrant cyan-ice-white gradient
    hand_grad = _build_diagonal_gradient(
        size,
        stops=(
            (0.0, (240, 253, 255)),
            (0.42, (34, 211, 238)),
            (0.82, (8, 145, 178)),
            (1.0, (14, 116, 144)),
        ),
        angle_deg=145.0,
    )
    hand_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    hand_layer.paste(hand_grad, (0, 0), mask)

    # Crisp dark-slate subtle joint accent lines inside palm so fingers read clearly even at 32px
    hd = ImageDraw.Draw(hand_layer)
    joint_col = (15, 23, 42, 115)
    lw = max(2, int(round(s * 0.011)))
    hd.line([(s * 0.552, s * 0.530), (s * 0.552, s * 0.635)], fill=joint_col, width=lw)
    hd.line([(s * 0.625, s * 0.570), (s * 0.625, s * 0.665)], fill=joint_col, width=lw)
    hd.arc(
        (s * 0.320, s * 0.595, s * 0.470, s * 0.765),
        start=10,
        end=118,
        fill=(224, 242, 254, 185),
        width=max(2, int(round(s * 0.014))),
    )

    # Drop shadow behind hand for tactile depth
    shadow_alpha = mask.filter(ImageFilter.GaussianBlur(radius=s * 0.022))
    shadow = Image.new("RGBA", (size, size), (4, 10, 28, 0))
    shadow_fill = Image.new("RGBA", (size, size), (4, 10, 28, 155))
    shadow.paste(shadow_fill, (int(round(s * 0.010)), int(round(s * 0.020))), shadow_alpha)

    return Image.alpha_composite(shadow, hand_layer)


def _draw_3d_prism_spark(canvas: Image.Image) -> Image.Image:
    """Draw a crisp isometric 3D crystal prism + golden AI spark in upper-right corner."""
    size = canvas.size[0]
    s = float(size)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # Isometric crystal / pyramid representing 3D Spatial Geometry
    cx, cy = s * 0.765, s * 0.275
    r_x = s * 0.088
    r_y = s * 0.105

    top = (cx, cy - r_y)
    left = (cx - r_x, cy + r_y * 0.12)
    right = (cx + r_x, cy + r_y * 0.12)
    front = (cx, cy + r_y * 0.58)
    bottom = (cx, cy + r_y * 0.92)

    # Left luminous facet (cyan-white)
    d.polygon([top, left, front], fill=(56, 189, 248, 225))
    # Right warm facet (gold-amber)
    d.polygon([top, front, right], fill=(250, 204, 21, 235))
    # Lower crystal facets
    d.polygon([left, front, bottom], fill=(14, 165, 233, 210))
    d.polygon([front, right, bottom], fill=(245, 158, 11, 220))

    # Sharp white highlight wireframe edges
    edge_w = max(2, int(round(s * 0.008)))
    for a, b in (
        (top, left),
        (top, right),
        (top, front),
        (left, front),
        (front, right),
        (left, bottom),
        (right, bottom),
        (front, bottom),
    ):
        d.line([a, b], fill=(255, 255, 255, 235), width=edge_w)

    # Small 4-point AI star glint next to prism
    sx, sy = s * 0.855, s * 0.165
    sr = s * 0.042
    ir = sr * 0.30
    star_pts = [
        (sx, sy - sr),
        (sx + ir, sy - ir),
        (sx + sr, sy),
        (sx + ir, sy + ir),
        (sx, sy + sr),
        (sx - ir, sy + ir),
        (sx - sr, sy),
        (sx - ir, sy - ir),
    ]
    d.polygon(star_pts, fill=(254, 240, 138, 255))

    return Image.alpha_composite(canvas, layer)


def render_master_icon(size: int = DEFAULT_MASTER_SIZE) -> Image.Image:
    """Render supersampled RGBA master icon (default 1024x1024)."""
    if size < 256:
        raise ValueError(f"Master icon size must be >= 256, got {size}")

    s = float(size)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # 1. Deep slate-indigo rounded badge background
    margin = s * 0.048
    badge_box = (margin, margin, s - margin, s - margin)
    badge_radius = s * 0.215
    badge_mask = _rounded_mask(size, badge_box, badge_radius)

    bg_grad = _build_diagonal_gradient(
        size,
        stops=(
            (0.0, (11, 18, 36)),
            (0.45, (23, 37, 68)),
            (0.80, (43, 45, 118)),
            (1.0, (55, 48, 163)),
        ),
        angle_deg=135.0,
    )
    badge = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    badge.paste(bg_grad, (0, 0), badge_mask)
    canvas = Image.alpha_composite(canvas, badge)

    # 2. Ambient cyan & warm gold radial glows inside the badge
    glow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_layer = _apply_radial_glow(glow_layer, (s * 0.50, s * 0.34), s * 0.34, (0, 245, 212), 115)
    glow_layer = _apply_radial_glow(glow_layer, (s * 0.77, s * 0.26), s * 0.22, (250, 204, 21), 105)
    glow_clipped = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_clipped.paste(glow_layer, (0, 0), badge_mask)
    canvas = Image.alpha_composite(canvas, glow_clipped)

    # 3. Outer cyan-indigo-gold metallic gradient rim stroke
    rim_outer = _rounded_mask(size, badge_box, badge_radius)
    rim_width = s * 0.032
    inner_box = (
        badge_box[0] + rim_width,
        badge_box[1] + rim_width,
        badge_box[2] - rim_width,
        badge_box[3] - rim_width,
    )
    rim_inner = _rounded_mask(size, inner_box, max(8.0, badge_radius - rim_width))
    rim_mask = ImageChops.subtract(rim_outer, rim_inner)
    rim_grad = _build_diagonal_gradient(
        size,
        stops=(
            (0.0, (0, 245, 212)),
            (0.45, (56, 189, 248)),
            (0.78, (129, 140, 248)),
            (1.0, (250, 204, 21)),
        ),
        angle_deg=35.0,
    )
    rim_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rim_layer.paste(rim_grad, (0, 0), rim_mask)
    canvas = Image.alpha_composite(canvas, rim_layer)

    # 4. Bright cyan-gold optical smartboard frame inside badge
    board_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bd = ImageDraw.Draw(board_layer)
    bx0, by0, bx1, by1 = s * 0.145, s * 0.145, s * 0.855, s * 0.655
    b_rad = s * 0.070

    # Translucent dark classroom glass fill inside board
    bd.rounded_rectangle((bx0, by0, bx1, by1), radius=b_rad, fill=(10, 20, 42, 130))

    # Optical smartboard frame border (cyan top/left, gold accent bar)
    bd.rounded_rectangle(
        (bx0, by0, bx1, by1),
        radius=b_rad,
        outline=(56, 189, 248, 225),
        width=max(4, int(round(s * 0.015))),
    )

    # Subtle optical corner brackets in bright gold
    bracket_len = s * 0.068
    bracket_w = max(4, int(round(s * 0.018)))
    inset = s * 0.036
    gold = (250, 204, 21, 245)
    # Top-left L-bracket
    bd.line([(bx0 + inset, by0 + inset + bracket_len), (bx0 + inset, by0 + inset), (bx0 + inset + bracket_len, by0 + inset)], fill=gold, width=bracket_w, joint="curve")
    # Bottom-left L-bracket
    bd.line([(bx0 + inset, by1 - inset - bracket_len), (bx0 + inset, by1 - inset), (bx0 + inset + bracket_len, by1 - inset)], fill=gold, width=bracket_w, joint="curve")
    # Bottom-right L-bracket
    bd.line([(bx1 - inset - bracket_len, by1 - inset), (bx1 - inset, by1 - inset), (bx1 - inset, by1 - inset - bracket_len)], fill=gold, width=bracket_w, joint="curve")

    # Subtle glowing horizontal smartboard chalk tray bar
    bd.rounded_rectangle(
        (s * 0.24, s * 0.642, s * 0.76, s * 0.668),
        radius=s * 0.013,
        fill=(0, 245, 212, 210),
    )
    canvas = Image.alpha_composite(canvas, board_layer)

    # 5. Concentric optical tracking arcs radiating from fingertip
    wave_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    wd = ImageDraw.Draw(wave_layer)
    tip_center = (s * 0.500, s * 0.352)
    _draw_thick_arc(wd, tip_center, s * 0.115, 205, 335, max(4, int(round(s * 0.022))), (0, 245, 212, 245))
    _draw_thick_arc(wd, tip_center, s * 0.185, 210, 330, max(3, int(round(s * 0.017))), (250, 204, 21, 215))
    canvas = Image.alpha_composite(canvas, wave_layer)

    # 6. Articulated touchless gesture hand silhouette
    hand_layer = _draw_hand_silhouette(size)
    # Clip bottom of hand neatly to inner badge contour
    hand_clipped = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    hand_clipped.paste(hand_layer, (0, 0), rim_inner)
    canvas = Image.alpha_composite(canvas, hand_clipped)

    # 7. Glowing warm gold focal touchpoint on raised index fingertip
    canvas = _apply_radial_glow(canvas, tip_center, s * 0.085, (254, 240, 138), 185)
    tip_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    td = ImageDraw.Draw(tip_layer)
    r_outer = s * 0.044
    r_core = s * 0.024
    td.ellipse(
        (tip_center[0] - r_outer, tip_center[1] - r_outer, tip_center[0] + r_outer, tip_center[1] + r_outer),
        fill=(250, 204, 21, 255),
    )
    td.ellipse(
        (tip_center[0] - r_core, tip_center[1] - r_core, tip_center[0] + r_core, tip_center[1] + r_core),
        fill=(255, 255, 255, 255),
    )
    canvas = Image.alpha_composite(canvas, tip_layer)

    # 8. Geometric 3D prism spark in upper-right
    canvas = _draw_3d_prism_spark(canvas)

    return canvas


def _downsample_icon(master: Image.Image, target_wh: Tuple[int, int]) -> Image.Image:
    """High-quality LANCZOS downsampling with gentle edge crispness for small icon sizes."""
    resized = master.resize(target_wh, Image.Resampling.LANCZOS)
    if target_wh[0] <= 48:
        resized = resized.filter(ImageFilter.UnsharpMask(radius=0.6, percent=65, threshold=2))
    return resized


def verify_ico_file(ico_path: Path) -> Tuple[bool, List[Tuple[int, int]], int]:
    """Validate ICO binary directory + Pillow decoded sizes and return (ok, sorted_sizes, byte_size)."""
    if not ico_path.exists() or not ico_path.is_file():
        return False, [], 0
    raw = ico_path.read_bytes()
    byte_len = len(raw)
    if byte_len < 15 * 1024:
        return False, [], byte_len

    reserved, img_type, count = struct.unpack("<HHH", raw[:6])
    if reserved != 0 or img_type != 1 or count < len(ICON_SIZES):
        return False, [], byte_len

    header_sizes: List[Tuple[int, int]] = []
    for idx in range(count):
        offset = 6 + 16 * idx
        w = raw[offset] or 256
        h = raw[offset + 1] or 256
        header_sizes.append((w, h))

    with Image.open(ico_path) as ico_img:
        pil_sizes = sorted(ico_img.info.get("sizes", set()))

    expected = set(ICON_SIZES)
    ok = expected.issubset(set(header_sizes)) and expected.issubset(set(pil_sizes))
    return ok, pil_sizes, byte_len


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(128 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def generate_all_icons(repo_root: Optional[Path] = None) -> Dict[str, Path]:
    """Render master emblem and write airteach.ico, logo.ico, airteach_256.png, airteach_tray.png."""
    root = (repo_root or Path(__file__).resolve().parent.parent).resolve()
    icons_dir = root / "assets" / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)

    ico_primary = icons_dir / "airteach.ico"
    ico_legacy = root / "assets" / "logo.ico"
    png_256 = icons_dir / "airteach_256.png"
    png_tray = icons_dir / "airteach_tray.png"

    master = render_master_icon(DEFAULT_MASTER_SIZE)
    frames_desc = [_downsample_icon(master, sz) for sz in reversed(ICON_SIZES)]
    sizes_desc = list(reversed(ICON_SIZES))

    # Save multi-size ICO using pre-filtered LANCZOS frames for crisp rendering at every DPI
    frames_desc[0].save(
        ico_primary,
        format="ICO",
        sizes=sizes_desc,
        append_images=frames_desc[1:],
    )

    # Sync exact copy to assets/logo.ico
    shutil.copy2(ico_primary, ico_legacy)

    # Export PNG assets for Qt window titlebar & System Tray
    img_256 = frames_desc[0]
    img_64 = _downsample_icon(master, (64, 64))
    img_256.save(png_256, format="PNG", optimize=True)
    img_64.save(png_tray, format="PNG", optimize=True)

    ok_primary, sizes_primary, bytes_primary = verify_ico_file(ico_primary)
    if not ok_primary:
        raise RuntimeError(
            f"Generated {ico_primary} failed validation: sizes={sizes_primary}, bytes={bytes_primary}"
        )
    if _sha256_file(ico_primary) != _sha256_file(ico_legacy):
        raise RuntimeError("assets/logo.ico is out of sync with assets/icons/airteach.ico")

    return {
        "ico": ico_primary,
        "logo_ico": ico_legacy,
        "png_256": png_256,
        "png_tray": png_tray,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ = argv
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except OSError:
            sys.stderr.write("Note: unable to reconfigure stdout encoding.\n")

    outputs = generate_all_icons()
    ok, sizes, nbytes = verify_ico_file(outputs["ico"])
    print(f"[AirTeach AI] Generated multi-size Windows icon set ({nbytes:,} bytes): {sizes}")
    for key, path in outputs.items():
        print(f"  - {key}: {path} ({path.stat().st_size:,} bytes)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
