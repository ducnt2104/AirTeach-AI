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
