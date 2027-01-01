use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

#[derive(Clone, Debug)]
pub struct RawCameraFrame {
    pub frame_id: u64,
    pub monotonic_timestamp_ns: u64,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct SyncedFrameOverlay {
    pub frame_id: u64,
    pub landmarks_frame_id: u64,
    pub monotonic_timestamp_ns: u64,
    pub cam_w: usize,
    pub cam_h: usize,
    pub preview_rgb: Vec<u8>,
    pub preview_w: usize,
    pub preview_h: usize,
    pub metadata_json: String,
}

/// Single-Slot Atomic Ring Buffer enforcing strict Frame-Overlay Lock:
/// - Capture thread pushes the newest frame with a monotonic `frame_id` + `monotonic_timestamp_ns`.
///   Any unread older capture frame is immediately dropped (zero queue buildup).
/// - Vision worker pulls only the newest `frame_id > last_processed_id` and publishes an atomic
///   `(frame_t, landmarks_t)` pair carrying the exact same `frame_id`.
/// - UI thread only consumes pairs where `frame_id == landmarks_frame_id > last_rendered_id`.
#[pyclass]
pub struct RustAtomicFrameSlot {
    next_frame_id: AtomicU64,
    latest_capture_id: AtomicU64,
    latest_synced_id: AtomicU64,
    dropped_capture_frames: AtomicU64,
    dropped_render_frames: AtomicU64,
    latest_capture: Mutex<Option<RawCameraFrame>>,
    latest_synced: Mutex<Option<SyncedFrameOverlay>>,
}

impl RustAtomicFrameSlot {
    pub fn new_inner() -> Self {
        Self {
            next_frame_id: AtomicU64::new(1),
            latest_capture_id: AtomicU64::new(0),
            latest_synced_id: AtomicU64::new(0),
            dropped_capture_frames: AtomicU64::new(0),
            dropped_render_frames: AtomicU64::new(0),
            latest_capture: Mutex::new(None),
            latest_synced: Mutex::new(None),
        }
    }

    pub fn reset_inner(&self) {
        self.latest_capture_id.store(0, Ordering::Release);
        self.latest_synced_id.store(0, Ordering::Release);
        self.dropped_capture_frames.store(0, Ordering::Relaxed);
        self.dropped_render_frames.store(0, Ordering::Relaxed);
        if let Ok(mut guard) = self.latest_capture.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.latest_synced.lock() {
            *guard = None;
        }
    }

    pub fn push_capture_frame_inner(
        &self,
        data: Vec<u8>,
        width: usize,
        height: usize,
        channels: usize,
        monotonic_timestamp_ns: u64,
    ) -> u64 {
        let frame_id = self.next_frame_id.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.latest_capture.lock() {
            if guard.is_some() {
                self.dropped_capture_frames.fetch_add(1, Ordering::Relaxed);
            }
            *guard = Some(RawCameraFrame {
                frame_id,
                monotonic_timestamp_ns,
                width,
                height,
                channels,
                data,
            });
            self.latest_capture_id.store(frame_id, Ordering::Release);
        }
        frame_id
    }

    pub fn pull_latest_capture_frame_inner(&self, last_processed_id: u64) -> Option<RawCameraFrame> {
        if self.latest_capture_id.load(Ordering::Acquire) <= last_processed_id {
            return None;
        }
        let mut guard = self.latest_capture.lock().ok()?;
        let take_it = guard
            .as_ref()
            .map(|f| f.frame_id > last_processed_id)
            .unwrap_or(false);
        if take_it {
            guard.take()
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn publish_synced_pair_inner(
        &self,
        frame_id: u64,
        landmarks_frame_id: u64,
        monotonic_timestamp_ns: u64,
        cam_w: usize,
        cam_h: usize,
        preview_rgb: Vec<u8>,
        preview_w: usize,
        preview_h: usize,
        metadata_json: String,
    ) -> bool {
        if frame_id == 0 || frame_id != landmarks_frame_id {
            return false;
        }
        let prev_synced = self.latest_synced_id.load(Ordering::Acquire);
        if frame_id <= prev_synced {
            return false;
        }
        if let Ok(mut guard) = self.latest_synced.lock() {
            if let Some(ref existing) = *guard {
                if existing.frame_id >= frame_id {
                    return false;
                }
                self.dropped_render_frames.fetch_add(1, Ordering::Relaxed);
            }
            *guard = Some(SyncedFrameOverlay {
                frame_id,
                landmarks_frame_id,
                monotonic_timestamp_ns,
                cam_w,
                cam_h,
                preview_rgb,
                preview_w,
                preview_h,
                metadata_json,
            });
            self.latest_synced_id.store(frame_id, Ordering::Release);
            true
        } else {
            false
        }
    }

    pub fn consume_synced_pair_inner(&self, last_rendered_id: u64) -> Option<SyncedFrameOverlay> {
        if self.latest_synced_id.load(Ordering::Acquire) <= last_rendered_id {
            return None;
        }
        let mut guard = self.latest_synced.lock().ok()?;
        let valid = guard
            .as_ref()
            .map(|p| p.frame_id == p.landmarks_frame_id && p.frame_id > last_rendered_id)
            .unwrap_or(false);
        if valid {
            guard.take()
        } else {
            None
        }
    }

    pub fn stats_inner(&self) -> (u64, u64, u64) {
        (
            self.latest_capture_id.load(Ordering::Acquire),
            self.dropped_capture_frames.load(Ordering::Relaxed),
            self.dropped_render_frames.load(Ordering::Relaxed),
        )
    }
}

#[pymethods]
impl RustAtomicFrameSlot {
    #[new]
    fn new() -> Self {
        Self::new_inner()
    }

    fn reset(&self) {
        self.reset_inner();
    }

    fn push_capture_frame(
        &self,
        py: Python<'_>,
        frame_bytes: &[u8],
        width: usize,
        height: usize,
        channels: usize,
        monotonic_timestamp_ns: u64,
    ) -> u64 {
        let owned = frame_bytes.to_vec();
        py.allow_threads(|| {
            self.push_capture_frame_inner(owned, width, height, channels, monotonic_timestamp_ns)
        })
    }

    fn pull_latest_capture_frame(
        &self,
        py: Python<'_>,
        last_processed_id: u64,
    ) -> Option<(u64, u64, usize, usize, usize, Py<PyBytes>)> {
        let frame = py.allow_threads(|| self.pull_latest_capture_frame_inner(last_processed_id))?;
        let py_bytes = PyBytes::new(py, &frame.data).unbind();
        Some((
            frame.frame_id,
            frame.monotonic_timestamp_ns,
            frame.width,
            frame.height,
            frame.channels,
            py_bytes,
        ))
    }

    #[pyo3(signature = (
        frame_id,
        monotonic_timestamp_ns,
        cam_w,
        cam_h,
        preview_rgb,
        preview_w,
        preview_h,
        metadata_json = "{}".to_string(),
        landmarks_frame_id = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn publish_synced_pair(
        &self,
        py: Python<'_>,
        frame_id: u64,
        monotonic_timestamp_ns: u64,
        cam_w: usize,
        cam_h: usize,
        preview_rgb: &[u8],
        preview_w: usize,
        preview_h: usize,
        metadata_json: String,
        landmarks_frame_id: Option<u64>,
    ) -> bool {
        let lm_fid = landmarks_frame_id.unwrap_or(frame_id);
        let owned_preview = preview_rgb.to_vec();
        py.allow_threads(|| {
            self.publish_synced_pair_inner(
                frame_id,
                lm_fid,
                monotonic_timestamp_ns,
                cam_w,
                cam_h,
                owned_preview,
                preview_w,
                preview_h,
                metadata_json,
            )
        })
    }

    fn consume_synced_pair(
        &self,
        py: Python<'_>,
        last_rendered_id: u64,
    ) -> Option<(u64, u64, usize, usize, Py<PyBytes>, usize, usize, String)> {
        let pair = py.allow_threads(|| self.consume_synced_pair_inner(last_rendered_id))?;
        let py_bytes = PyBytes::new(py, &pair.preview_rgb).unbind();
        Some((
            pair.frame_id,
            pair.monotonic_timestamp_ns,
            pair.cam_w,
            pair.cam_h,
            py_bytes,
            pair.preview_w,
            pair.preview_h,
            pair.metadata_json,
        ))
    }

    fn stats(&self) -> (u64, u64, u64) {
        self.stats_inner()
    }
}

/// Compute aspect-preserving cover-fit camera viewport rectangle `(x, y, w, h)` in logical canvas
/// coordinates (physical viewport pixels divided by `dpi_scale`).
/// Guarantees identical registration between camera video pixels and `map_landmark_to_canvas`.
#[inline]
pub fn compute_camera_viewport_rect_core(
    cam_w: f64,
    cam_h: f64,
    view_w: f64,
    view_h: f64,
    dpi_scale: f64,
) -> (f64, f64, f64, f64) {
    let cw = if cam_w.is_finite() && cam_w > 0.0 {
        cam_w.max(1.0)
    } else {
        640.0
    };
    let ch = if cam_h.is_finite() && cam_h > 0.0 {
        cam_h.max(1.0)
    } else {
        480.0
    };
    let vw = if view_w.is_finite() && view_w > 0.0 {
        view_w.max(1.0)
    } else {
        1280.0
    };
    let vh = if view_h.is_finite() && view_h > 0.0 {
        view_h.max(1.0)
    } else {
        720.0
    };
    let dpi = if dpi_scale.is_finite() && dpi_scale > 1e-3 {
        dpi_scale
    } else {
        1.0
    };

    let scale = (vw / cw).max(vh / ch);
    let drawn_w = cw * scale;
    let drawn_h = ch * scale;
    let offset_x = 0.5 * (vw - drawn_w);
    let offset_y = 0.5 * (vh - drawn_h);
    (
        offset_x / dpi,
        offset_y / dpi,
        drawn_w / dpi,
        drawn_h / dpi,
    )
}

#[pyfunction]
#[pyo3(signature = (cam_w, cam_h, view_w, view_h, dpi_scale = 1.0))]
pub fn compute_camera_viewport_rect(
    cam_w: f64,
    cam_h: f64,
    view_w: f64,
    view_h: f64,
    dpi_scale: f64,
) -> (f64, f64, f64, f64) {
    compute_camera_viewport_rect_core(cam_w, cam_h, view_w, view_h, dpi_scale)
}

/// Single authoritative 1:1 coordinate projection shared by hand skeleton, cursor, ink strokes,
/// and 3D hit-testing.
/// - Preserves camera aspect ratio via center-crop cover projection (zero spatial gain distortion).
/// - Applies optional horizontal mirror (`mirror = true` -> `1.0 - norm_x`).
/// - Normalizes physical viewport `(view_w, view_h)` by `dpi_scale` into logical canvas coordinates
///   so Windows 100%/125%/150%/200% displays register 1:1 at the center and all 4 visible corners.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn map_landmark_to_canvas_core(
    norm_x: f64,
    norm_y: f64,
    cam_w: f64,
    cam_h: f64,
    view_w: f64,
    view_h: f64,
    mirror: bool,
    dpi_scale: f64,
) -> (f64, f64) {
    let cw = if cam_w.is_finite() && cam_w > 0.0 {
        cam_w.max(1.0)
    } else {
        640.0
    };
    let ch = if cam_h.is_finite() && cam_h > 0.0 {
        cam_h.max(1.0)
    } else {
        480.0
    };
    let vw = if view_w.is_finite() && view_w > 0.0 {
        view_w.max(1.0)
    } else {
        1280.0
    };
    let vh = if view_h.is_finite() && view_h > 0.0 {
        view_h.max(1.0)
    } else {
        720.0
    };
    let dpi = if dpi_scale.is_finite() && dpi_scale > 1e-3 {
        dpi_scale
    } else {
        1.0
    };

    let nx = if norm_x.is_finite() {
        norm_x.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let ny = if norm_y.is_finite() {
        norm_y.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mx = if mirror { 1.0 - nx } else { nx };
    let my = ny;

    let scale = (vw / cw).max(vh / ch);
    let drawn_w = cw * scale;
    let drawn_h = ch * scale;
    let offset_x = 0.5 * (vw - drawn_w);
    let offset_y = 0.5 * (vh - drawn_h);

    let phys_x = (offset_x + mx * drawn_w).clamp(0.0, vw);
    let phys_y = (offset_y + my * drawn_h).clamp(0.0, vh);
    (phys_x / dpi, phys_y / dpi)
}

#[pyfunction]
#[pyo3(signature = (norm_x, norm_y, cam_w, cam_h, view_w, view_h, mirror = true, dpi_scale = 1.0))]
#[allow(clippy::too_many_arguments)]
pub fn map_landmark_to_canvas(
    norm_x: f64,
    norm_y: f64,
    cam_w: f64,
    cam_h: f64,
    view_w: f64,
    view_h: f64,
    mirror: bool,
    dpi_scale: f64,
) -> (f64, f64) {
    map_landmark_to_canvas_core(norm_x, norm_y, cam_w, cam_h, view_w, view_h, mirror, dpi_scale)
}

#[pyfunction]
#[pyo3(signature = (landmarks, cam_w, cam_h, view_w, view_h, mirror = true, dpi_scale = 1.0))]
#[allow(clippy::too_many_arguments)]
pub fn map_landmarks_batch_to_canvas(
    landmarks: Vec<Vec<f64>>,
    cam_w: f64,
    cam_h: f64,
    view_w: f64,
    view_h: f64,
    mirror: bool,
    dpi_scale: f64,
) -> Vec<(f64, f64, f64)> {
    landmarks
        .iter()
        .map(|p| {
            let nx = p.first().copied().unwrap_or(0.5);
            let ny = p.get(1).copied().unwrap_or(0.5);
            let nz = p.get(2).copied().unwrap_or(0.0);
            let (cx, cy) =
                map_landmark_to_canvas_core(nx, ny, cam_w, cam_h, view_w, view_h, mirror, dpi_scale);
            (cx, cy, if nz.is_finite() { nz } else { 0.0 })
        })
        .collect()
}

/// DPI-normalized Micro-Jitter Deadzone (`2.5px` default at 100% DPI).
/// When `coords_are_physical = true`, threshold is `base_deadzone_px * dpi_scale`.
/// When `coords_are_physical = false` (logical Qt pixels), threshold is `base_deadzone_px`.
#[inline]
pub fn apply_dpi_deadzone_core(
    x: f64,
    y: f64,
    prev_x: f64,
    prev_y: f64,
    base_deadzone_px: f64,
    dpi_scale: f64,
    coords_are_physical: bool,
) -> (f64, f64, bool) {
    if !x.is_finite() || !y.is_finite() {
        return (
            if prev_x.is_finite() { prev_x } else { 0.0 },
            if prev_y.is_finite() { prev_y } else { 0.0 },
            true,
        );
    }
    if !prev_x.is_finite() || !prev_y.is_finite() {
        return (x, y, false);
    }
    let dpi = if dpi_scale.is_finite() && dpi_scale > 1e-3 {
        dpi_scale
    } else {
        1.0
    };
    let base = if base_deadzone_px.is_finite() && base_deadzone_px >= 0.0 {
        base_deadzone_px
    } else {
        2.5
    };
    let thresh = if coords_are_physical { base * dpi } else { base };
    if (x - prev_x).hypot(y - prev_y) < thresh {
        (prev_x, prev_y, true)
    } else {
        (x, y, false)
    }
}

#[pyfunction]
#[pyo3(signature = (x, y, prev_x, prev_y, base_deadzone_px = 2.5, dpi_scale = 1.0, coords_are_physical = false))]
pub fn apply_dpi_deadzone_rs(
    x: f64,
    y: f64,
    prev_x: f64,
    prev_y: f64,
    base_deadzone_px: f64,
    dpi_scale: f64,
    coords_are_physical: bool,
) -> (f64, f64, bool) {
    apply_dpi_deadzone_core(
        x,
        y,
        prev_x,
        prev_y,
        base_deadzone_px,
        dpi_scale,
        coords_are_physical,
    )
}

#[inline(always)]
fn pixel_luma(frame: &[u8], off: usize, channels: usize) -> u8 {
    if channels >= 3 {
        let c0 = frame[off] as u32;
        let c1 = frame[off + 1] as u32;
        let c2 = frame[off + 2] as u32;
        // Balanced Rec.601-compatible luma (green dominates; works cleanly for both RGB and BGR)
        ((77 * c0 + 150 * c1 + 29 * c2) >> 8).min(255) as u8
    } else {
        frame[off]
    }
}

/// Fast single-pass GIL-free camera frame preprocessing:
/// - Optional horizontal mirror flip
/// - Global luminance percentile diagnosis (`LOW_LIGHT` | `BACKLIT` | `GLARE` | `LOW_CONTRAST` | `NORMAL`)
/// - Tile-based CLAHE (clip limit + uniform redistribution + bilinear tile interpolation)
/// - Adaptive (or caller-specified) gamma LUT
pub fn preprocess_camera_frame_core(
    frame_bytes: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    mirror_flip: bool,
    enable_clahe: bool,
    gamma: f64,
) -> (Vec<u8>, String, f64) {
    if width == 0 || height == 0 || channels == 0 {
        return (frame_bytes.to_vec(), "NORMAL".to_string(), 1.0);
    }
    let row_bytes = match width.checked_mul(channels) {
        Some(v) => v,
        None => return (frame_bytes.to_vec(), "NORMAL".to_string(), 1.0),
    };
    let expected_len = match height.checked_mul(row_bytes) {
        Some(v) => v,
        None => return (frame_bytes.to_vec(), "NORMAL".to_string(), 1.0),
    };
    if frame_bytes.len() < expected_len {
        return (frame_bytes.to_vec(), "NORMAL".to_string(), 1.0);
    }

    let do_clahe = enable_clahe && width >= 8 && height >= 8;
    let tiles_x: usize = if do_clahe {
        (width / 80).clamp(2, 8)
    } else {
        1
    };
    let tiles_y: usize = if do_clahe {
        (height / 60).clamp(2, 8)
    } else {
        1
    };

    let mut out = vec![0u8; expected_len];
    let mut global_hist = [0u32; 256];
    let mut luma_sum: u64 = 0;
    let pixel_count: u64 = (width as u64) * (height as u64);

    let mut tile_hists: Vec<[u32; 256]> = if do_clahe {
        vec![[0u32; 256]; tiles_x * tiles_y]
    } else {
        Vec::new()
    };
    let mut tile_counts: Vec<u32> = if do_clahe {
        vec![0u32; tiles_x * tiles_y]
    } else {
        Vec::new()
    };

    // Pass 1: Mirror flip (or copy) + global & tile luminance histograms simultaneously
    for y in 0..height {
        let row_off = y * row_bytes;
        let ty = if do_clahe {
            ((y * tiles_y) / height).min(tiles_y - 1)
        } else {
            0
        };
        for x in 0..width {
            let src_x = if mirror_flip { width - 1 - x } else { x };
            let src_off = row_off + src_x * channels;
            let dst_off = row_off + x * channels;
            out[dst_off..dst_off + channels]
                .copy_from_slice(&frame_bytes[src_off..src_off + channels]);

            let lum = pixel_luma(&out, dst_off, channels) as usize;
            global_hist[lum] += 1;
            luma_sum += lum as u64;
            if do_clahe {
                let tx = ((x * tiles_x) / width).min(tiles_x - 1);
                let tidx = ty * tiles_x + tx;
                tile_hists[tidx][lum] += 1;
                tile_counts[tidx] += 1;
            }
        }
    }

    // Diagnose classroom lighting from global histogram
    let mean_luma = (luma_sum as f64) / (pixel_count.max(1) as f64);
    let p5_rank = ((pixel_count as f64) * 0.05).ceil() as u64;
    let p95_rank = ((pixel_count as f64) * 0.95).ceil() as u64;
    let mut cum: u64 = 0;
    let mut p5 = 0.0_f64;
    let mut p95 = 255.0_f64;
    let mut found_p5 = false;
    for (val, &c) in global_hist.iter().enumerate() {
        cum += c as u64;
        if !found_p5 && cum >= p5_rank.max(1) {
            p5 = val as f64;
            found_p5 = true;
        }
        if cum >= p95_rank.max(1) {
            p95 = val as f64;
            break;
        }
    }
    let span = (p95 - p5).max(1.0);
    let is_low_light = mean_luma < 78.0;
    let is_glare = p95 > 234.0;
    let is_backlit = is_glare && (p5 < 52.0 || mean_luma < 112.0);
    let is_low_contrast = span < 62.0;

    let lighting_mode = if is_low_light {
        "LOW_LIGHT"
    } else if is_backlit {
        "BACKLIT"
    } else if is_glare {
        "GLARE"
    } else if is_low_contrast {
        "LOW_CONTRAST"
    } else {
        "NORMAL"
    };

    let effective_gamma = if gamma.is_finite() && gamma > 0.05 {
        gamma.clamp(0.25, 3.0)
    } else {
        match lighting_mode {
            "LOW_LIGHT" => (0.50 + 0.38 * (mean_luma / 78.0)).clamp(0.48, 0.88),
            "BACKLIT" => (0.64 + 0.18 * (mean_luma / 112.0)).clamp(0.62, 0.85),
            "GLARE" => (1.08 + ((mean_luma - 175.0).max(0.0) / 180.0)).clamp(1.06, 1.32),
            "LOW_CONTRAST" => 0.94,
            _ => 1.0,
        }
    };

    let use_gamma_lut = (effective_gamma - 1.0).abs() > 1e-4;
    let mut gamma_lut = [0u8; 256];
    let rolloff_knee = if lighting_mode == "BACKLIT" || lighting_mode == "GLARE" {
        200.0
    } else {
        256.0
    };
    for (i, slot) in gamma_lut.iter_mut().enumerate() {
        let mut v = i as f64;
        if v > rolloff_knee {
            v = rolloff_knee + (v - rolloff_knee) * 0.55;
        }
        if use_gamma_lut {
            v = (v / 255.0).clamp(0.0, 1.0).powf(effective_gamma) * 255.0;
        }
        *slot = v.round().clamp(0.0, 255.0) as u8;
    }

    if !do_clahe {
        if use_gamma_lut || rolloff_knee < 255.0 {
            // Apply LUT to color/luma channels only (alpha channel of BGRA/RGBA stays untouched)
            let color_ch = channels.min(3);
            for px in out.chunks_exact_mut(channels) {
                for b in px.iter_mut().take(color_ch) {
                    *b = gamma_lut[*b as usize];
                }
            }
        }
        return (out, lighting_mode.to_string(), effective_gamma);
    }

    // Build tile-based CLAHE CDF lookup tables (Zuiderveld clip & redistribute)
    let clip_factor = match lighting_mode {
        "LOW_LIGHT" | "BACKLIT" | "LOW_CONTRAST" => 2.6,
        _ => 1.9,
    };
    let mut tile_luts = vec![[0u8; 256]; tiles_x * tiles_y];
    for tidx in 0..(tiles_x * tiles_y) {
        let total = tile_counts[tidx].max(1);
        let clip_limit = (((total as f64) / 256.0) * clip_factor)
            .ceil()
            .max(2.0) as u32;
        let mut hist = tile_hists[tidx];
        let mut excess: u32 = 0;
        for bin in hist.iter_mut() {
            if *bin > clip_limit {
                excess += *bin - clip_limit;
                *bin = clip_limit;
            }
        }
        let avg_inc = excess / 256;
        let rem = (excess % 256) as usize;
        for (i, bin) in hist.iter_mut().enumerate() {
            *bin += avg_inc + if i < rem { 1 } else { 0 };
        }
        let mut cdf: u32 = 0;
        let mut cdf_min: u32 = 0;
        for (i, &c) in hist.iter().enumerate() {
            cdf += c;
            if cdf_min == 0 && cdf > 0 {
                cdf_min = cdf;
            }
            let denom = total.saturating_sub(cdf_min).max(1);
            let mapped = (((cdf.saturating_sub(cdf_min)) as f64) * 255.0 / (denom as f64))
                .round()
                .clamp(0.0, 255.0) as u8;
            tile_luts[tidx][i] = mapped;
        }
    }

    // Blend strength: stronger in challenging classroom lighting, balanced in normal light
    let clahe_blend: f32 = match lighting_mode {
        "LOW_LIGHT" | "BACKLIT" | "LOW_CONTRAST" => 0.72,
        "GLARE" => 0.45,
        _ => 0.42,
    };

    // Pass 2: Bilinear CLAHE luminance remapping + adaptive gamma LUT
    let tile_w_f = (width as f32) / (tiles_x as f32);
    let tile_h_f = (height as f32) / (tiles_y as f32);

    for y in 0..height {
        let fy = ((y as f32 + 0.5) / tile_h_f) - 0.5;
        let ty0 = (fy.floor().max(0.0) as usize).min(tiles_y - 1);
        let ty1 = (ty0 + 1).min(tiles_y - 1);
        let wy = (fy - (ty0 as f32)).clamp(0.0, 1.0);
        let wy_inv = 1.0 - wy;
        let row_off = y * row_bytes;

        for x in 0..width {
            let fx = ((x as f32 + 0.5) / tile_w_f) - 0.5;
            let tx0 = (fx.floor().max(0.0) as usize).min(tiles_x - 1);
            let tx1 = (tx0 + 1).min(tiles_x - 1);
            let wx = (fx - (tx0 as f32)).clamp(0.0, 1.0);
            let wx_inv = 1.0 - wx;

            let off = row_off + x * channels;
            let old_lum = pixel_luma(&out, off, channels) as usize;
            let v00 = tile_luts[ty0 * tiles_x + tx0][old_lum] as f32;
            let v10 = tile_luts[ty0 * tiles_x + tx1][old_lum] as f32;
            let v01 = tile_luts[ty1 * tiles_x + tx0][old_lum] as f32;
            let v11 = tile_luts[ty1 * tiles_x + tx1][old_lum] as f32;
            let clahe_lum = (v00 * wx_inv + v10 * wx) * wy_inv + (v01 * wx_inv + v11 * wx) * wy;
            let blended_lum = (old_lum as f32) * (1.0 - clahe_blend) + clahe_lum * clahe_blend;

            if channels >= 3 {
                let ratio = if old_lum >= 4 {
                    (blended_lum / (old_lum as f32)).clamp(0.25, 3.2)
                } else {
                    1.0
                };
                let lift = if old_lum < 4 {
                    (blended_lum - old_lum as f32).max(0.0)
                } else {
                    0.0
                };
                for c in 0..3 {
                    let scaled = ((out[off + c] as f32) * ratio + lift)
                        .round()
                        .clamp(0.0, 255.0) as usize;
                    out[off + c] = gamma_lut[scaled];
                }
            } else {
                let idx = blended_lum.round().clamp(0.0, 255.0) as usize;
                out[off] = gamma_lut[idx];
            }
        }
    }

    (out, lighting_mode.to_string(), effective_gamma)
}

#[pyfunction]
#[pyo3(signature = (frame_bytes, width, height, channels, mirror_flip = true, enable_clahe = true, gamma = 0.0))]
#[allow(clippy::too_many_arguments)]
pub fn preprocess_camera_frame_rs(
    py: Python<'_>,
    frame_bytes: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    mirror_flip: bool,
    enable_clahe: bool,
    gamma: f64,
) -> (Py<PyBytes>, String, f64) {
    let owned = frame_bytes.to_vec();
    let (processed, mode, eff_gamma) = py.allow_threads(|| {
        preprocess_camera_frame_core(&owned, width, height, channels, mirror_flip, enable_clahe, gamma)
    });
    (PyBytes::new(py, &processed).unbind(), mode, eff_gamma)
}
