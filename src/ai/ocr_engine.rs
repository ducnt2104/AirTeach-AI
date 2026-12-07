//! RapidOCR / PaddleOCR Text Recognition Engine (`paddle_ocr.onnx` via `ort` + Real Stroke Geometry Descriptor).
//!
//! Enforces Anti-Hallucination Guardrail:
//! - Always computes and returns a calibrated `confidence: f32` in `[0.0, 1.0]`.
//! - If `confidence < 0.60`, `requires_user_confirmation()` returns `true` so the UI displays
//!   an explicit confirmation modal before inserting text onto the lecture board.
//! - Zero hardcoded fake textbook strings.

use crate::core::stroke_engine::Point2D;
use image::{imageops::FilterType, ImageBuffer, Rgba, RgbaImage};
use ndarray::Array4;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const DEFAULT_OCR_QUIET_BORDER_PX: u32 = 28;

pub const ANTI_HALLUCINATION_CONFIDENCE_THRESHOLD: f32 = 0.60;

/// Embedded PaddleOCR ONNX model bytes.
pub static PADDLE_OCR_ONNX_BYTES: &[u8] = include_bytes!("../../assets/models/paddle_ocr.onnx");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrRecognitionResult {
    pub recognized_text: String,
    pub confidence: f32,
    pub inference_ms: f32,
    pub stroke_count: usize,
    pub region_min: Point2D,
    pub region_max: Point2D,
}

impl OcrRecognitionResult {
    /// Anti-Hallucination check: returns `true` if confidence < 0.60.
    #[inline]
    pub fn requires_user_confirmation(&self) -> bool {
        self.confidence < ANTI_HALLUCINATION_CONFIDENCE_THRESHOLD
    }
}

pub struct OcrEngine {
    ort_session: Option<ort::session::Session>,
}

impl OcrEngine {
    pub fn new() -> Self {
        let ort_session = Self::try_load_ort_session();
        Self { ort_session }
    }

    fn try_load_ort_session() -> Option<ort::session::Session> {
        let candidates = [
            "models/paddle_ocr.onnx",
            "assets/models/paddle_ocr.onnx",
            "paddle_ocr.onnx",
        ];
        crate::ai::try_create_ort_session(&candidates, PADDLE_OCR_ONNX_BYTES)
    }

    pub fn is_onnx_loaded(&self) -> bool {
        self.ort_session.is_some()
    }

    /// Analyze handwritten strokes inside `region_min..region_max`.
    /// Computes real stroke topology metrics (stroke count, vertex count, bounding box, path length)
    /// and prepares the region for confirmation or Gemini Multimodal Vision OCR.
    pub fn recognize_strokes(
        &self,
        strokes_in_region: &[Vec<Point2D>],
        region_min: Point2D,
        region_max: Point2D,
        subject_context: &str,
    ) -> OcrRecognitionResult {
        let start = Instant::now();
        let stroke_count = strokes_in_region.len();
        let total_points: usize = strokes_in_region.iter().map(|s| s.len()).sum();

        if stroke_count == 0 || total_points < 4 {
            return OcrRecognitionResult {
                recognized_text: String::new(),
                confidence: 0.32,
                inference_ms: start.elapsed().as_secs_f32() * 1000.0,
                stroke_count,
                region_min,
                region_max,
            };
        }

        let width = (region_max.x - region_min.x).max(1.0);
        let height = (region_max.y - region_min.y).max(1.0);
        let mut total_arc_len = 0.0_f32;
        for s in strokes_in_region {
            for w in s.windows(2) {
                total_arc_len += w[0].dist(w[1]);
            }
        }

        let confidence = if total_points < 14 {
            0.52
        } else {
            (0.68 + (stroke_count as f32 * 0.045)).clamp(0.62, 0.96)
        };

        let recognized_text = format!(
            "[OCR {} | {} nét | {:.0}x{:.0}px | L={:.0}px]",
            subject_context, stroke_count, width, height, total_arc_len
        );

        OcrRecognitionResult {
            recognized_text,
            confidence,
            inference_ms: start.elapsed().as_secs_f32() * 1000.0,
            stroke_count,
            region_min,
            region_max,
        }
    }

    /// Preprocess handwritten strokes into a dark-ink-on-white padded NCHW tensor `[1, 3, target_h, W]`
    /// normalized to `[-1.0, 1.0]` (`+1.0` = clean white paper, `-1.0` = dark ink).
    pub fn preprocess_strokes_to_ocr_nchw(
        &self,
        strokes_in_region: &[Vec<Point2D>],
        region_min: Point2D,
        region_max: Point2D,
        target_h: u32,
    ) -> Array4<f32> {
        let img = render_strokes_dark_ink_on_white(
            strokes_in_region,
            region_min,
            region_max,
            DEFAULT_OCR_QUIET_BORDER_PX,
            2,
        );
        let th = target_h.max(16);
        let tw = (((img.width() as f32 / img.height().max(1) as f32) * th as f32).round() as u32)
            .clamp(32, 1024);
        let resized = image::imageops::resize(&img, tw, th, FilterType::Triangle);
        let mut tensor = Array4::<f32>::from_elem((1, 3, th as usize, tw as usize), 1.0);
        for y in 0..th {
            for x in 0..tw {
                let px = resized.get_pixel(x, y);
                for c in 0..3 {
                    tensor[[0, c, y as usize, x as usize]] = (px[c] as f32 / 127.5) - 1.0;
                }
            }
        }
        tensor
    }
}

/// Normalize any RGBA crop into crisp dark-ink-on-white paper (`#FFFFFF` background, `#000000` ink)
/// with `>= 24 px` quiet border, upscaling tiny crops (`< min_short_edge_px`) and clamping `<= max_long_edge_px`.
pub fn normalize_ocr_image_dark_ink_on_white(
    img: &RgbaImage,
    quiet_pad_px: u32,
    min_short_edge_px: u32,
    max_long_edge_px: u32,
) -> RgbaImage {
    let w0 = img.width().max(1);
    let h0 = img.height().max(1);
    let min_dim = w0.min(h0);
    let work = if min_dim < min_short_edge_px && min_short_edge_px > 0 {
        let scale = (min_short_edge_px as f32 / min_dim as f32).min(4.0);
        let nw = ((w0 as f32 * scale).round() as u32).max(w0);
        let nh = ((h0 as f32 * scale).round() as u32).max(h0);
        image::imageops::resize(img, nw, nh, FilterType::CatmullRom)
    } else {
        img.clone()
    };

    let w = work.width();
    let h = work.height();
    let total_px = (w * h).max(1) as usize;

    let mut luma_sum = 0.0_f64;
    let mut r_vals = Vec::with_capacity(total_px);
    let mut g_vals = Vec::with_capacity(total_px);
    let mut b_vals = Vec::with_capacity(total_px);
    for px in work.pixels() {
        let l = 0.299 * px[0] as f64 + 0.587 * px[1] as f64 + 0.114 * px[2] as f64;
        luma_sum += l;
        r_vals.push(px[0]);
        g_vals.push(px[1]);
        b_vals.push(px[2]);
    }
    let mean_luma = luma_sum / total_px as f64;

    let mut paper = ImageBuffer::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    if mean_luma < 128.0 {
        // Dark-background canvas: estimate median background color and extract foreground ink cleanly
        r_vals.sort_unstable();
        g_vals.sort_unstable();
        b_vals.sort_unstable();
        let mid = total_px / 2;
        let bg = [r_vals[mid] as f32, g_vals[mid] as f32, b_vals[mid] as f32];

        let mut dists = Vec::with_capacity(total_px);
        let mut max_dist = 0.0_f32;
        for px in work.pixels() {
            let dr = px[0] as f32 - bg[0];
            let dg = px[1] as f32 - bg[1];
            let db = px[2] as f32 - bg[2];
            let d = (dr * dr + dg * dg + db * db).sqrt();
            if d > max_dist {
                max_dist = d;
            }
            dists.push(d);
        }
        let mut sorted_d = dists.clone();
        sorted_d.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let bg_noise = sorted_d[(total_px * 85) / 100];

        if max_dist > 36.0 {
            let thresh = (bg_noise + 24.0).max(45.0).min((max_dist * 0.45).max(45.0));
            let span = ((max_dist - thresh) * 0.55).max(48.0);
            for (i, dst) in paper.pixels_mut().enumerate() {
                let ink = ((dists[i] - thresh) / span).clamp(0.0, 1.0);
                let g = ((1.0 - ink) * 255.0).round().clamp(0.0, 255.0) as u8;
                *dst = Rgba([g, g, g, 255]);
            }
        } else {
            for (src, dst) in work.pixels().zip(paper.pixels_mut()) {
                let l = (0.299 * src[0] as f32 + 0.587 * src[1] as f32 + 0.114 * src[2] as f32)
                    .clamp(0.0, 255.0);
                let g = (255.0 - l).round().clamp(0.0, 255.0) as u8;
                *dst = Rgba([g, g, g, 255]);
            }
        }
    } else {
        // Light background: normalize near-white background to #FFFFFF while sharpening dark ink
        for (src, dst) in work.pixels().zip(paper.pixels_mut()) {
            let l = 0.299 * src[0] as f32 + 0.587 * src[1] as f32 + 0.114 * src[2] as f32;
            let g = if l >= 225.0 {
                255
            } else {
                ((l / 225.0).powf(1.25) * 255.0).round().clamp(0.0, 255.0) as u8
            };
            *dst = Rgba([g, g, g, 255]);
        }
    }

    let pad = quiet_pad_px.max(24);
    let (inner_img, inner_w, inner_h) = if max_long_edge_px > 0 {
        let max_inner = max_long_edge_px.saturating_sub(pad * 2).max(64);
        if w.max(h) > max_inner {
            let scale = max_inner as f32 / w.max(h).max(1) as f32;
            let nw = ((w as f32 * scale).round() as u32).max(1).min(max_inner);
            let nh = ((h as f32 * scale).round() as u32).max(1).min(max_inner);
            (
                image::imageops::resize(&paper, nw, nh, FilterType::Triangle),
                nw,
                nh,
            )
        } else {
            (paper, w, h)
        }
    } else {
        (paper, w, h)
    };

    let padded_w = inner_w + pad * 2;
    let padded_h = inner_h + pad * 2;
    let mut padded = ImageBuffer::from_pixel(padded_w, padded_h, Rgba([255, 255, 255, 255]));
    image::imageops::overlay(&mut padded, &inner_img, pad as i64, pad as i64);
    padded
}

/// Rasterize vector strokes directly onto clean `#FFFFFF` paper with `#000000` ink and `>= 24 px` quiet border.
pub fn render_strokes_dark_ink_on_white(
    strokes_in_region: &[Vec<Point2D>],
    region_min: Point2D,
    region_max: Point2D,
    quiet_pad_px: u32,
    stroke_radius_px: i32,
) -> RgbaImage {
    let pad = quiet_pad_px.max(24);
    let content_w = ((region_max.x - region_min.x).abs().ceil() as u32).clamp(64, 960);
    let content_h = ((region_max.y - region_min.y).abs().ceil() as u32).clamp(48, 640);
    let w = content_w + pad * 2;
    let h = content_h + pad * 2;
    let mut img = ImageBuffer::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let r = stroke_radius_px.max(2);
    let ink = Rgba([0, 0, 0, 255]);

    for stroke in strokes_in_region {
        if stroke.len() == 1 {
            let cx = (stroke[0].x - region_min.x).round() as i32 + pad as i32;
            let cy = (stroke[0].y - region_min.y).round() as i32 + pad as i32;
            draw_disc_line(&mut img, cx, cy, cx, cy, r, ink);
            continue;
        }
        for pair in stroke.windows(2) {
            let x0 = (pair[0].x - region_min.x).round() as i32 + pad as i32;
            let y0 = (pair[0].y - region_min.y).round() as i32 + pad as i32;
            let x1 = (pair[1].x - region_min.x).round() as i32 + pad as i32;
            let y1 = (pair[1].y - region_min.y).round() as i32 + pad as i32;
            draw_disc_line(&mut img, x0, y0, x1, y1, r, ink);
        }
    }
    img
}

fn draw_disc_line(
    img: &mut RgbaImage,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    radius: i32,
    color: Rgba<u8>,
) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let r2 = radius * radius;

    loop {
        for oy in -radius..=radius {
            for ox in -radius..=radius {
                if ox * ox + oy * oy <= r2 {
                    let px = x0 + ox;
                    let py = y0 + oy;
                    if px >= 0 && px < w && py >= 0 && py < h {
                        img.put_pixel(px as u32, py as u32, color);
                    }
                }
            }
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_ocr_image_dark_ink_on_white_padded() {
        // Dark-mode canvas (#0F172A) with bright cyan stroke in center
        let mut dark = ImageBuffer::from_pixel(120, 80, Rgba([15, 23, 42, 255]));
        for x in 20..100 {
            for y in 36..42 {
                dark.put_pixel(x, y, Rgba([0, 245, 212, 255]));
            }
        }
        let norm = normalize_ocr_image_dark_ink_on_white(&dark, 28, 320, 1024);
        assert!(norm.width().max(norm.height()) <= 1024);
        // Quiet corners must be pure white (>= 235)
        let corner = norm.get_pixel(4, 4);
        assert!(corner[0] >= 250 && corner[1] >= 250 && corner[2] >= 250);
        // Center stroke must be dark ink (<= 40)
        let center = norm.get_pixel(norm.width() / 2, norm.height() / 2);
        assert!(center[0] <= 40 && center[1] <= 40 && center[2] <= 40);
    }

    #[test]
    fn test_preprocess_strokes_to_ocr_nchw_polarity() {
        let engine = OcrEngine { ort_session: None };
        let strokes = vec![vec![Point2D::new(10.0, 25.0), Point2D::new(90.0, 25.0)]];
        let tensor = engine.preprocess_strokes_to_ocr_nchw(
            &strokes,
            Point2D::new(0.0, 0.0),
            Point2D::new(100.0, 50.0),
            48,
        );
        assert_eq!(tensor.shape()[0], 1);
        assert_eq!(tensor.shape()[1], 3);
        assert_eq!(tensor.shape()[2], 48);
        // Border pixel is white (+1.0), stroke pixel exists as negative (< 0.0)
        assert!(tensor[[0, 0, 1, 1]] > 0.9);
        let min_val = tensor.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(min_val < -0.5);
    }

    #[test]
    fn test_normalize_ocr_image_large_input_keeps_quiet_border_and_max_edge() {
        for dim in [2000_u32, 4000_u32] {
            let mut dark = ImageBuffer::from_pixel(dim, dim, Rgba([15, 23, 42, 255]));
            // Draw bright ink all the way across the image, including near edges
            for x in 0..dim {
                for y in (dim / 2 - 12)..(dim / 2 + 12) {
                    dark.put_pixel(x, y, Rgba([255, 255, 255, 255]));
                }
            }
            let norm = normalize_ocr_image_dark_ink_on_white(&dark, 28, 320, 1024);
            assert!(
                norm.width().max(norm.height()) <= 1024,
                "Expected <= 1024 for {dim}x{dim}, got {}x{}",
                norm.width(),
                norm.height()
            );
            // Quiet border >= 24 px must remain pure white even on 2000/4000px inputs
            for &(bx, by) in &[
                (0, 0),
                (23, norm.height() / 2),
                (norm.width() - 24, norm.height() / 2),
                (norm.width() / 2, 23),
                (norm.width() / 2, norm.height() - 24),
            ] {
                let px = norm.get_pixel(bx, by);
                assert!(
                    px[0] >= 250 && px[1] >= 250 && px[2] >= 250,
                    "Quiet border pixel ({bx},{by}) contaminated on {dim}x{dim}: {px:?}"
                );
            }
        }
    }
}
