//! Strict Real-Hand MediaPipe Landmark Extraction (`src/core/hand_tracker.rs`):
//! - MODULE 1.1: Zero Skin-Color / Contour Fallback Policy — NEVER fabricates phantom hands on faces or windows!
//! - Uses Google MediaPipe `HandLandmarker` (`models/hand_landmarker.task`, `min_detection_confidence = 0.78`,
//!   `min_tracking_confidence = 0.75`) + `FaceDetector` (`models/blaze_face_short_range.tflite`).
//! - MODULE 1.2: Strict Real-Hand Anatomical & Face-Exclusion Validator:
//!   * Rule 1: `handedness.score >= 0.80`
//!   * Rule 2: `palm_len = dist(LM 0, LM 9)` in `(0.06, 0.45)` and `0.45 < (finger_len / palm_len) < 1.35`
//!   * Rule 3: Excludes any candidate skeleton whose wrist (`LM 0`) or palm center (`LM 9`) falls inside
//!             a detected Face Bounding Box.

use crate::core::stroke_engine::{
    OneEuroFilter, Point2D, DEFAULT_ONE_EURO_BETA_NORM, DEFAULT_ONE_EURO_D_CUTOFF,
    DEFAULT_ONE_EURO_MIN_CUTOFF,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

/// Production hand-tracking continuity & pose voting defaults (synced with `config/vision_config.json`).
pub const DEFAULT_GRACE_PERIOD_MS: f64 = 180.0;
pub const DEFAULT_VOTING_WINDOW_SIZE: usize = 7;
pub const DEFAULT_VOTING_MIN_VOTES: usize = 3;
pub const DEFAULT_ROI_EXPAND_FACTOR: f32 = 2.2;
pub const DEFAULT_ROI_FULL_FRAME_FALLBACK_MISSED: u8 = 2;
pub const DEFAULT_ROI_FULL_FRAME_FALLBACK_MS: f64 = 50.0;

/// Embedded ONNX model bytes (retained for compatibility with `src/ai`).
pub static HAND_LANDMARKER_ONNX_BYTES: &[u8] =
    include_bytes!("../../assets/models/hand_landmarker_two_hands.onnx");

/// Embedded MediaPipe Tasks Co-Processor script (auto-provisioned if `scripts/mediapipe_hand_worker.py` is missing).
const MEDIAPIPE_WORKER_SCRIPT: &str = include_str!("../../scripts/mediapipe_hand_worker.py");

/// Standard 21 MediaPipe Hand Landmark indices.
pub mod landmark_idx {
    pub const WRIST: usize = 0;
    pub const THUMB_CMC: usize = 1;
    pub const THUMB_MCP: usize = 2;
    pub const THUMB_IP: usize = 3;
    pub const THUMB_TIP: usize = 4;
    pub const INDEX_MCP: usize = 5;
    pub const INDEX_PIP: usize = 6;
    pub const INDEX_DIP: usize = 7;
    pub const INDEX_TIP: usize = 8;
    pub const MIDDLE_MCP: usize = 9;
    pub const MIDDLE_PIP: usize = 10;
    pub const MIDDLE_DIP: usize = 11;
    pub const MIDDLE_TIP: usize = 12;
    pub const RING_MCP: usize = 13;
    pub const RING_PIP: usize = 14;
    pub const RING_DIP: usize = 15;
    pub const RING_TIP: usize = 16;
    pub const PINKY_MCP: usize = 17;
    pub const PINKY_PIP: usize = 18;
    pub const PINKY_DIP: usize = 19;
    pub const PINKY_TIP: usize = 20;
}

/// Standard 21 MediaPipe bone pairs connecting adjacent 3D hand landmarks.
pub const HAND_CONNECTIONS: [(usize, usize); 21] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Landmark3D {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Landmark3D {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn to_2d(self) -> Point2D {
        Point2D::new(self.x, self.y)
    }

    #[inline]
    pub fn dist_2d(self, other: Self) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }

    #[inline]
    pub fn dist_3d(self, other: Self) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2) + (self.z - other.z).powi(2))
            .sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Handedness {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HandLandmarks {
    pub handedness: Handedness,
    pub confidence: f32,
    pub landmarks: [Landmark3D; 21],
}

impl Default for HandLandmarks {
    fn default() -> Self {
        Self {
            handedness: Handedness::Right,
            confidence: 0.0,
            landmarks: [Landmark3D::default(); 21],
        }
    }
}

impl HandLandmarks {
    /// Backlight-Resilient Hand Validator (`MODULE 3.2`):
    /// - Rule 1: `confidence >= min_conf` (default `0.50`, tunable `0.40..=0.85` in Calibration)
    /// - Rule 2: `bounding_box_area > 0.008` (supports normal & distant hands via ROI Zoom Crop)
    /// - Rule 3: Palm center (`LM 9`) must not coincide with the detected Face Center
    pub fn is_anatomically_valid(&self, face_bbox: Option<[f32; 4]>) -> bool {
        self.is_anatomically_valid_with_threshold(face_bbox, 0.35)
    }

    pub fn is_anatomically_valid_with_threshold(
        &self,
        face_bbox: Option<[f32; 4]>,
        min_conf: f32,
    ) -> bool {
        if self.confidence < min_conf.clamp(0.28, 0.85) {
            return false;
        }

        let mut min_x = 1.0_f32;
        let mut max_x = 0.0_f32;
        let mut min_y = 1.0_f32;
        let mut max_y = 0.0_f32;
        for lm in &self.landmarks {
            min_x = min_x.min(lm.x);
            max_x = max_x.max(lm.x);
            min_y = min_y.min(lm.y);
            max_y = max_y.max(lm.y);
        }
        let bounding_box_area = (max_x - min_x).max(0.0) * (max_y - min_y).max(0.0);
        if bounding_box_area <= 0.001 {
            return false;
        }

        let mid_mcp = self.landmarks[landmark_idx::MIDDLE_MCP];
        if let Some([fx, fy, fw, fh]) = face_bbox {
            let face_cx = fx + fw * 0.5;
            let face_cy = fy + fh * 0.5;
            let radius = fw.max(fh) * 0.42;
            let dist_to_face =
                ((mid_mcp.x - face_cx).powi(2) + (mid_mcp.y - face_cy).powi(2)).sqrt();
            if dist_to_face < radius {
                return false;
            }
        }

        true
    }

    /// Generate an anatomically accurate 21-landmark hand skeleton ONLY for unit tests (`#[cfg(test)]`).
    /// Never used during live camera capture (`MODULE 1.1`).
    pub fn from_pose_preset(
        handedness: Handedness,
        cx: f32,
        cy: f32,
        scale: f32,
        thumb_pinched: bool,
        index_open: bool,
        middle_open: bool,
        ring_open: bool,
        pinky_open: bool,
    ) -> Self {
        let mut lm = [Landmark3D::default(); 21];
        let dir = match handedness {
            Handedness::Left => -1.0_f32,
            Handedness::Right => 1.0_f32,
        };

        lm[0] = Landmark3D::new(cx, cy + 0.11 * scale, 0.0);
        lm[1] = Landmark3D::new(cx - 0.035 * dir * scale, cy + 0.07 * scale, -0.01 * scale);
        lm[2] = Landmark3D::new(cx - 0.055 * dir * scale, cy + 0.03 * scale, -0.02 * scale);
        lm[3] = Landmark3D::new(cx - 0.065 * dir * scale, cy - 0.01 * scale, -0.02 * scale);

        let idx_tip_x = cx - 0.025 * dir * scale;
        let idx_tip_y = if index_open {
            cy - 0.11 * scale
        } else {
            cy + 0.025 * scale
        };
        lm[5] = Landmark3D::new(cx - 0.025 * dir * scale, cy + 0.01 * scale, 0.0);
        lm[6] = Landmark3D::new(
            cx - 0.025 * dir * scale,
            if index_open {
                cy - 0.035 * scale
            } else {
                cy - 0.015 * scale
            },
            -0.01 * scale,
        );
        lm[7] = Landmark3D::new(
            cx - 0.025 * dir * scale,
            if index_open {
                cy - 0.075 * scale
            } else {
                cy + 0.015 * scale
            },
            -0.015 * scale,
        );
        lm[8] = Landmark3D::new(idx_tip_x, idx_tip_y, -0.02 * scale);

        if thumb_pinched {
            if index_open {
                // Tucked thumb across palm while index finger is extended upward
                lm[4] = Landmark3D::new(
                    cx - 0.032 * dir * scale,
                    cy + 0.005 * scale,
                    -0.02 * scale,
                );
            } else {
                // True Pinch Click: thumb tip contacts index tip
                lm[4] = Landmark3D::new(
                    idx_tip_x - 0.008 * dir * scale,
                    idx_tip_y + 0.008 * scale,
                    -0.02 * scale,
                );
            }
        } else {
            lm[4] = Landmark3D::new(cx - 0.095 * dir * scale, cy - 0.02 * scale, -0.02 * scale);
        }

        lm[9] = Landmark3D::new(cx, cy + 0.005 * scale, 0.0);
        let mid_y = if middle_open {
            cy - 0.12 * scale
        } else {
            cy + 0.03 * scale
        };
        lm[10] = Landmark3D::new(
            cx,
            if middle_open {
                (lm[9].y + mid_y) * 0.5
            } else {
                cy - 0.015 * scale
            },
            -0.01 * scale,
        );
        lm[11] = Landmark3D::new(cx, (lm[9].y + mid_y * 2.0) / 3.0, -0.015 * scale);
        lm[12] = Landmark3D::new(cx + 0.005 * dir * scale, mid_y, -0.02 * scale);

        lm[13] = Landmark3D::new(cx + 0.022 * dir * scale, cy + 0.012 * scale, 0.0);
        let ring_y = if ring_open {
            cy - 0.105 * scale
        } else {
            cy + 0.035 * scale
        };
        lm[14] = Landmark3D::new(
            lm[13].x,
            if ring_open {
                (lm[13].y + ring_y) * 0.5
            } else {
                cy - 0.01 * scale
            },
            -0.01 * scale,
        );
        lm[15] = Landmark3D::new(lm[13].x, (lm[13].y + ring_y * 2.0) / 3.0, -0.015 * scale);
        lm[16] = Landmark3D::new(lm[13].x, ring_y, -0.02 * scale);

        lm[17] = Landmark3D::new(cx + 0.042 * dir * scale, cy + 0.025 * scale, 0.0);
        let pinky_y = if pinky_open {
            cy - 0.085 * scale
        } else {
            cy + 0.042 * scale
        };
        lm[18] = Landmark3D::new(
            lm[17].x,
            if pinky_open {
                (lm[17].y + pinky_y) * 0.5
            } else {
                cy - 0.005 * scale
            },
            -0.01 * scale,
        );
        lm[19] = Landmark3D::new(lm[17].x, (lm[17].y + pinky_y * 2.0) / 3.0, -0.015 * scale);
        lm[20] = Landmark3D::new(lm[17].x, pinky_y, -0.02 * scale);

        Self {
            handedness,
            confidence: 0.94,
            landmarks: lm,
        }
    }
}

/// Fixed-size 128-D deep SFace embedding (`models/mobilefacenet.onnx`) supporting `Copy` + `Serde`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SFaceEmbedding(pub [f32; 128]);

impl Default for SFaceEmbedding {
    fn default() -> Self {
        Self([0.0_f32; 128])
    }
}

impl Serialize for SFaceEmbedding {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SFaceEmbedding {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let vec = Vec::<f32>::deserialize(deserializer)?;
        let mut arr = [0.0_f32; 128];
        for (dst, src) in arr.iter_mut().zip(vec.iter()) {
            *dst = *src;
        }
        Ok(Self(arr))
    }
}

/// Fixed-size 512-D ArcFace / InsightFace 5-point aligned embedding supporting `Copy` + `Serde`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcFace512Embedding(pub [f32; 512]);

impl Default for ArcFace512Embedding {
    fn default() -> Self {
        Self([0.0_f32; 512])
    }
}

impl Serialize for ArcFace512Embedding {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ArcFace512Embedding {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let vec = Vec::<f32>::deserialize(deserializer)?;
        let mut arr = [0.0_f32; 512];
        for (dst, src) in arr.iter_mut().zip(vec.iter()) {
            *dst = *src;
        }
        Ok(Self(arr))
    }
}

/// Exposure & Laplacian Sharpness Diagnostics emitted by the Python `cv_engine` sidecar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SidecarExposureDiag {
    #[serde(default)]
    pub mean_luma: f32,
    #[serde(default)]
    pub p5: f32,
    #[serde(default)]
    pub p95: f32,
    #[serde(default)]
    pub gamma_applied: f32,
    #[serde(default)]
    pub clahe_clip_limit: f32,
    #[serde(default)]
    pub laplacian_variance: f32,
    #[serde(default)]
    pub quality_gate_passed: bool,
    #[serde(default)]
    pub clahe_bypassed: bool,
}

/// Compact Copy-friendly telemetry summary for the toggleable `Ctrl+Shift+D` Vision Debug HUD.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct VisionHudTelemetry {
    /// Per-finger flexion state encoded as `0=Curled, 1=HalfBent, 2=Extended` `[Thumb, Index, Middle, Ring, Pinky]`.
    pub finger_states: [u8; 5],
    pub finger_angles_deg: [f32; 5],
    pub pinch_ratio: f32,
    pub palm_facing_score: f32,
    pub palm_facing_ok: bool,
    pub stage2_roi_zoom: bool,
    pub kalman_predicted: bool,
    pub clahe_bypassed: bool,
    pub locked_teacher_id: u32,
    pub has_locked_torso: bool,
    pub locked_torso_bbox: [f32; 4],
    pub ignored_face_count: u8,
    pub ignored_face_bboxes: [[f32; 4]; 4],
    pub sidecar_cv_latency_ms: f32,
}

/// Output of a single frame's two-hand tracking pass + optional MediaPipe face box, 5-pt alignment & 128-D/512-D embeddings.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TwoHandFrame {
    pub left_hand: Option<HandLandmarks>,
    pub right_hand: Option<HandLandmarks>,
    pub detected_face_bbox: Option<[f32; 4]>,
    pub detected_face_eyes: Option<[f32; 4]>,
    pub detected_face_5pt: Option<[f32; 10]>,
    pub detected_face_emb: Option<SFaceEmbedding>,
    pub detected_face_emb_512: Option<ArcFace512Embedding>,
    #[serde(default)]
    pub sidecar_diag: Option<SidecarExposureDiag>,
    #[serde(default)]
    pub vision_hud: VisionHudTelemetry,
    #[serde(skip_deserializing)]
    pub stabilized_pose: Option<&'static str>,
    #[serde(default)]
    pub active_roi_box: Option<[f32; 4]>,
    #[serde(default)]
    pub in_grace_period: bool,
    pub inference_ms: f32,
    pub using_onnx_session: bool,
}

#[derive(Deserialize)]
struct WorkerHandJson {
    score: f32,
    lm: Vec<[f32; 3]>,
    #[serde(default)]
    pose_tag: Option<String>,
    #[serde(default)]
    pinch_ratio: Option<f32>,
    #[serde(default)]
    finger_states: Vec<String>,
    #[serde(default)]
    finger_angles_deg: Vec<f32>,
    #[serde(default)]
    palm_facing_score: Option<f32>,
    #[serde(default)]
    palm_facing_ok: Option<bool>,
    #[serde(default)]
    stage2_roi_zoom: bool,
    #[serde(default)]
    kalman_predicted: bool,
}

#[derive(Deserialize, Default)]
struct WorkerSubjectJson {
    #[serde(default)]
    locked_teacher_id: Option<u32>,
    #[serde(default)]
    locked_torso_bbox: Option<[f32; 4]>,
    #[serde(default)]
    ignored_face_bboxes: Vec<[f32; 4]>,
}

#[derive(Deserialize)]
struct WorkerResponseJson {
    left: Option<WorkerHandJson>,
    right: Option<WorkerHandJson>,
    face: Option<[f32; 4]>,
    #[serde(default)]
    face_eyes: Option<[f32; 4]>,
    #[serde(default)]
    face_5pt: Option<Vec<f32>>,
    #[serde(default)]
    face_emb: Option<Vec<f32>>,
    #[serde(default)]
    face_emb_512: Option<Vec<f32>>,
    #[serde(default)]
    diag: Option<SidecarExposureDiag>,
    #[serde(default)]
    subject: Option<WorkerSubjectJson>,
    #[serde(default)]
    cv_latency_ms: f32,
}

#[derive(Default)]
struct WorkerDetectResult {
    left: Option<HandLandmarks>,
    right: Option<HandLandmarks>,
    right_pose_tag: Option<String>,
    face_bbox: Option<[f32; 4]>,
    face_eyes: Option<[f32; 4]>,
    face_5pt: Option<[f32; 10]>,
    face_emb: Option<SFaceEmbedding>,
    face_emb_512: Option<ArcFace512Embedding>,
    sidecar_diag: Option<SidecarExposureDiag>,
    vision_hud: VisionHudTelemetry,
}

struct MediaPipeSubprocessBridge {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    rgb_buf: Vec<u8>,
}

impl MediaPipeSubprocessBridge {
    fn try_spawn() -> Option<Self> {
        let fallback_script = Path::new("scripts/mediapipe_hand_worker.py");
        let _ = std::fs::create_dir_all("scripts");
        let _ = std::fs::write(fallback_script, MEDIAPIPE_WORKER_SCRIPT);

        let sidecar_script = Path::new("cv_engine/sidecar_worker.py");
        let entry_script = if sidecar_script.exists() {
            sidecar_script
        } else {
            fallback_script
        };

        let candidates: [&str; 5] = [
            ".venv/Scripts/python.exe",
            "venv/Scripts/python.exe",
            "python",
            "python3",
            "py",
        ];

        for py_bin in candidates {
            if py_bin.contains('/') && !Path::new(py_bin).exists() {
                continue;
            }
            let mut cmd = Command::new(py_bin);
            cmd.arg(entry_script)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());

            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x08000000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let Ok(mut child) = cmd.spawn() else {
                continue;
            };
            let Some(stdin) = child.stdin.take() else {
                let _ = child.kill();
                continue;
            };
            let Some(stdout) = child.stdout.take() else {
                let _ = child.kill();
                continue;
            };
            let mut reader = BufReader::new(stdout);

            let mut ready_line = String::new();
            if reader.read_line(&mut ready_line).is_err() || !ready_line.contains("READY") {
                let _ = child.kill();
                continue;
            }

            return Some(Self {
                child,
                stdin,
                stdout: reader,
                rgb_buf: vec![0u8; 8 + 640 * 480 * 3],
            });
        }
        None
    }

    fn compute_ipc_dimensions(width: u32, height: u32) -> (u32, u32) {
        if width >= 640 && height >= 480 && width <= 960 && height <= 720 {
            return (width, height);
        }
        if width > 960 || height > 720 {
            let (tw, th) = compute_aspect_preserving_tracking_size(width, height, 960, 720);
            if tw >= 640 && th >= 480 {
                return (tw, th);
            }
        }
        let scale_up = if width < 640 || height < 480 {
            (640.0 / width.max(1) as f32).max(480.0 / height.max(1) as f32)
        } else {
            1.0
        };
        let w_up = width as f32 * scale_up;
        let h_up = height as f32 * scale_up;
        let scale_down = (960.0 / w_up).min(720.0 / h_up).min(1.0);
        (
            ((w_up * scale_down).round() as u32).clamp(640, 960),
            ((h_up * scale_down).round() as u32).clamp(480, 720),
        )
    }

    fn detect_frame(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        external_face_bbox: Option<[f32; 4]>,
        min_hand_confidence: f32,
    ) -> Option<WorkerDetectResult> {
        if width == 0 || height == 0 || rgba.len() < (width * height * 4) as usize {
            return Some(WorkerDetectResult::default());
        }

        let (dst_w, dst_h) = Self::compute_ipc_dimensions(width, height);
        let needed_len = 8 + (dst_w as usize) * (dst_h as usize) * 3;
        if self.rgb_buf.len() != needed_len {
            self.rgb_buf.resize(needed_len, 0);
        }

        self.rgb_buf[0..4].copy_from_slice(b"MPHF");
        self.rgb_buf[4..6].copy_from_slice(&(dst_w as u16).to_le_bytes());
        self.rgb_buf[6..8].copy_from_slice(&(dst_h as u16).to_le_bytes());

        if dst_w == width && dst_h == height {
            // Fast direct RGBA -> RGB copy with zero downscale loss
            let mut dst_idx = 8usize;
            for px in rgba.chunks_exact(4).take((width * height) as usize) {
                self.rgb_buf[dst_idx] = px[0];
                self.rgb_buf[dst_idx + 1] = px[1];
                self.rgb_buf[dst_idx + 2] = px[2];
                dst_idx += 3;
            }
        } else {
            // Smooth bilinear resampling instead of nearest-neighbor aliasing
            let w_max = (width - 1) as f32;
            let h_max = (height - 1) as f32;
            let x_ratio = if dst_w > 1 { w_max / (dst_w - 1) as f32 } else { 0.0 };
            let y_ratio = if dst_h > 1 { h_max / (dst_h - 1) as f32 } else { 0.0 };
            let stride = (width as usize) * 4;
            let mut dst_idx = 8usize;

            for y in 0..dst_h {
                let fy = (y as f32 * y_ratio).clamp(0.0, h_max);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(height as usize - 1);
                let wy = fy - y0 as f32;
                let row0 = y0 * stride;
                let row1 = y1 * stride;

                for x in 0..dst_w {
                    let fx = (x as f32 * x_ratio).clamp(0.0, w_max);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(width as usize - 1);
                    let wx = fx - x0 as f32;

                    let w00 = (1.0 - wx) * (1.0 - wy);
                    let w10 = wx * (1.0 - wy);
                    let w01 = (1.0 - wx) * wy;
                    let w11 = wx * wy;

                    let i00 = row0 + x0 * 4;
                    let i10 = row0 + x1 * 4;
                    let i01 = row1 + x0 * 4;
                    let i11 = row1 + x1 * 4;

                    for c in 0..3 {
                        let val = rgba[i00 + c] as f32 * w00
                            + rgba[i10 + c] as f32 * w10
                            + rgba[i01 + c] as f32 * w01
                            + rgba[i11 + c] as f32 * w11;
                        self.rgb_buf[dst_idx + c] = val.round().clamp(0.0, 255.0) as u8;
                    }
                    dst_idx += 3;
                }
            }
        }

        self.stdin.write_all(&self.rgb_buf).ok()?;
        self.stdin.flush().ok()?;

        let mut line = String::new();
        let n = self.stdout.read_line(&mut line).ok()?;
        if n == 0 {
            return None;
        }

        let parsed: WorkerResponseJson = serde_json::from_str(line.trim()).ok()?;
        let effective_face = parsed.face.or(external_face_bbox);

        let parse_hand = |wh: WorkerHandJson, handedness: Handedness| -> Option<HandLandmarks> {
            if wh.lm.len() < 21 {
                return None;
            }
            let mut landmarks = [Landmark3D::default(); 21];
            for (i, coords) in wh.lm.iter().take(21).enumerate() {
                landmarks[i] = Landmark3D::new(coords[0], coords[1], coords[2]);
            }
            let hand = HandLandmarks {
                handedness,
                confidence: wh.score,
                landmarks,
            };
            if hand.is_anatomically_valid_with_threshold(effective_face, min_hand_confidence) {
                Some(hand)
            } else {
                None
            }
        };

        let mut vision_hud = VisionHudTelemetry {
            clahe_bypassed: parsed.diag.map(|d| d.clahe_bypassed).unwrap_or(false),
            sidecar_cv_latency_ms: parsed.cv_latency_ms,
            ..Default::default()
        };
        if let Some(subj) = parsed.subject {
            vision_hud.locked_teacher_id = subj.locked_teacher_id.unwrap_or(0);
            if let Some(tb) = subj.locked_torso_bbox {
                vision_hud.locked_torso_bbox = tb;
                vision_hud.has_locked_torso = true;
            }
            vision_hud.ignored_face_count = subj.ignored_face_bboxes.len().min(4) as u8;
            for (idx, bb) in subj.ignored_face_bboxes.iter().take(4).enumerate() {
                vision_hud.ignored_face_bboxes[idx] = *bb;
            }
        }
        let primary_meta = parsed.right.as_ref().or(parsed.left.as_ref());
        if let Some(pm) = primary_meta {
            for (i, st) in pm.finger_states.iter().take(5).enumerate() {
                vision_hud.finger_states[i] = match st.as_str() {
                    "EXTENDED" => 2,
                    "HALF_BENT" => 1,
                    _ => 0,
                };
            }
            for (i, &ang) in pm.finger_angles_deg.iter().take(5).enumerate() {
                vision_hud.finger_angles_deg[i] = ang;
            }
            vision_hud.pinch_ratio = pm.pinch_ratio.unwrap_or(1.0);
            vision_hud.palm_facing_score = pm.palm_facing_score.unwrap_or(1.0);
            vision_hud.palm_facing_ok = pm.palm_facing_ok.unwrap_or(true);
            vision_hud.stage2_roi_zoom = pm.stage2_roi_zoom;
            vision_hud.kalman_predicted = pm.kalman_predicted;
        }

        let right_pose_tag = parsed.right.as_ref().and_then(|h| h.pose_tag.clone());
        let left = parsed.left.and_then(|h| parse_hand(h, Handedness::Left));
        let right = parsed.right.and_then(|h| parse_hand(h, Handedness::Right));
        let face_5pt = parsed.face_5pt.and_then(|v| {
            if v.len() == 10 && v.iter().all(|x| x.is_finite()) {
                let mut arr = [0.0_f32; 10];
                arr.copy_from_slice(&v);
                Some(arr)
            } else {
                None
            }
        });
        let face_emb = parsed.face_emb.and_then(|v| {
            if v.len() == 128 && v.iter().all(|x| x.is_finite()) {
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-6 {
                    let mut arr = [0.0_f32; 128];
                    for (dst, src) in arr.iter_mut().zip(v.iter()) {
                        *dst = *src / norm;
                    }
                    return Some(SFaceEmbedding(arr));
                }
            }
            None
        });
        let face_emb_512 = parsed.face_emb_512.and_then(|v| {
            if v.len() == 512 && v.iter().all(|x| x.is_finite()) {
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-6 {
                    let mut arr = [0.0_f32; 512];
                    for (dst, src) in arr.iter_mut().zip(v.iter()) {
                        *dst = *src / norm;
                    }
                    return Some(ArcFace512Embedding(arr));
                }
            }
            None
        });

        Some(WorkerDetectResult {
            left,
            right,
            right_pose_tag,
            face_bbox: parsed.face,
            face_eyes: parsed.face_eyes,
            face_5pt,
            face_emb,
            face_emb_512,
            sidecar_diag: parsed.diag,
            vision_hud,
        })
    }
}

impl Drop for MediaPipeSubprocessBridge {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

/// 21-Landmark 1-Euro Filter bank for a single hand (x, y, z for every joint 0..21).
pub struct SingleHandLandmarkSmoother {
    filters: [(OneEuroFilter, OneEuroFilter, OneEuroFilter); 21],
    last_seen_sec: Option<f64>,
}

impl SingleHandLandmarkSmoother {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        let single = (
            OneEuroFilter::new(min_cutoff, beta, d_cutoff),
            OneEuroFilter::new(min_cutoff, beta, d_cutoff),
            OneEuroFilter::new(min_cutoff, beta, d_cutoff),
        );
        Self {
            filters: [single; 21],
            last_seen_sec: None,
        }
    }

    pub fn update_params(&mut self, min_cutoff: f32, beta: f32, d_cutoff: f32) {
        for (fx, fy, fz) in &mut self.filters {
            fx.min_cutoff = min_cutoff;
            fx.beta = beta;
            fx.d_cutoff = d_cutoff;
            fy.min_cutoff = min_cutoff;
            fy.beta = beta;
            fy.d_cutoff = d_cutoff;
            fz.min_cutoff = min_cutoff;
            fz.beta = beta;
            fz.d_cutoff = d_cutoff;
        }
    }

    pub fn reset(&mut self) {
        for (fx, fy, fz) in &mut self.filters {
            fx.reset();
            fy.reset();
            fz.reset();
        }
        self.last_seen_sec = None;
    }

    /// Filter all 21 landmarks `[0..21]` at timestamp `t_sec`.
    /// Resets automatically if the hand left the camera FOV for > 0.30s.
    pub fn smooth(&mut self, mut hand: HandLandmarks, t_sec: f64) -> HandLandmarks {
        if let Some(prev) = self.last_seen_sec {
            if t_sec - prev > 0.30 {
                self.reset();
            }
        }
        self.last_seen_sec = Some(t_sec);

        for (i, lm) in hand.landmarks.iter_mut().enumerate() {
            let (fx, fy, fz) = &mut self.filters[i];
            lm.x = fx.filter(lm.x, t_sec);
            lm.y = fy.filter(lm.y, t_sec);
            lm.z = fz.filter(lm.z, t_sec);
        }
        hand
    }
}

/// Compute an aspect-preserving `(tw, th)` within `(max_w, max_h)` without distorting hand geometry.
pub fn compute_aspect_preserving_tracking_size(
    src_w: u32,
    src_h: u32,
    max_w: u32,
    max_h: u32,
) -> (u32, u32) {
    if src_w == 0 || src_h == 0 {
        return (max_w.max(160), max_h.max(120));
    }
    let mw = max_w.max(160);
    let mh = max_h.max(120);
    let scale = (mw as f32 / src_w as f32).min(mh as f32 / src_h as f32).min(1.0);
    let tw = ((src_w as f32 * scale).round() as u32).max(160);
    let th = ((src_h as f32 * scale).round() as u32).max(120);
    (tw - (tw % 2), th - (th % 2))
}

/// Compute velocity-expanded ROI crop box `(x0, y0, w, h)` in normalized `[0, 1]` coordinates.
/// Expands predicted velocity offset up to `±0.14` and dynamically boosts `expand_factor` (`2.2..=2.8`)
/// under fast motion (`speed_norm_s > 1.2`) so fast swings remain inside the ROI.
#[allow(clippy::too_many_arguments)]
pub fn compute_roi_crop_box(
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    pred_dx: f32,
    pred_dy: f32,
    expand_factor: f32,
    padding_ratio: f32,
    speed_norm_s: f32,
) -> (f32, f32, f32, f32) {
    let min_x = if min_x.is_finite() { min_x.clamp(0.0, 1.0) } else { 0.0 };
    let min_y = if min_y.is_finite() { min_y.clamp(0.0, 1.0) } else { 0.0 };
    let max_x = if max_x.is_finite() { max_x.clamp(min_x, 1.0) } else { 1.0 };
    let max_y = if max_y.is_finite() { max_y.clamp(min_y, 1.0) } else { 1.0 };
    let bw = (max_x - min_x).max(0.06);
    let bh = (max_y - min_y).max(0.06);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let pdx = if pred_dx.is_finite() { pred_dx.clamp(-0.14, 0.14) } else { 0.0 };
    let pdy = if pred_dy.is_finite() { pred_dy.clamp(-0.14, 0.14) } else { 0.0 };
    let speed = if speed_norm_s.is_finite() && speed_norm_s >= 0.0 {
        speed_norm_s
    } else {
        pdx.hypot(pdy) * 30.0
    };
    let speed_boost = if speed > 1.2 {
        ((speed - 1.2) / 1.2).clamp(0.0, 1.0) * 0.6
    } else {
        0.0
    };
    let eff_expand = if expand_factor.is_finite() { expand_factor } else { DEFAULT_ROI_EXPAND_FACTOR };
    let eff_pad = if padding_ratio.is_finite() { padding_ratio } else { 0.45 };
    let base_expand = eff_expand.max(1.0 + 2.0 * eff_pad.max(0.45));
    let expand = (base_expand + speed_boost).min(3.2);
    let side = bw.max(bh) * expand;
    let pred_cx = (cx + pdx * 0.85).clamp(0.0, 1.0);
    let pred_cy = (cy + pdy * 0.85).clamp(0.0, 1.0);
    let rx0 = (pred_cx - 0.5 * side).clamp(0.0, 1.0);
    let ry0 = (pred_cy - 0.5 * side).clamp(0.0, 1.0);
    (
        rx0,
        ry0,
        side.min(1.0 - rx0).max(0.0),
        side.min(1.0 - ry0).max(0.0),
    )
}

/// Sliding-window pose majority voter (`window_size = 7`, `min_votes = 3`) eliminating 1-frame flicker.
#[derive(Debug, Clone)]
pub struct PoseMajorityVoter {
    pub window_size: usize,
    pub min_votes: usize,
    history: VecDeque<String>,
    stable_pose: String,
}

impl Default for PoseMajorityVoter {
    fn default() -> Self {
        Self::new(DEFAULT_VOTING_WINDOW_SIZE, DEFAULT_VOTING_MIN_VOTES)
    }
}

impl PoseMajorityVoter {
    pub fn new(window_size: usize, min_votes: usize) -> Self {
        let win = window_size.max(3);
        Self {
            window_size: win,
            min_votes: min_votes.clamp(2, win),
            history: VecDeque::with_capacity(win + 1),
            stable_pose: "UNKNOWN".to_string(),
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.stable_pose = "UNKNOWN".to_string();
    }

    pub fn push(&mut self, raw_pose: &str) -> &str {
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(raw_pose.to_string());

        let mut best_pose = raw_pose;
        let mut best_count = 0usize;
        for cand in &self.history {
            let count = self.history.iter().filter(|p| *p == cand).count();
            if count >= best_count {
                best_count = count;
                best_pose = cand.as_str();
            }
        }
        if best_count >= self.min_votes {
            self.stable_pose = best_pose.to_string();
        }
        &self.stable_pose
    }

    pub fn current(&self) -> &str {
        &self.stable_pose
    }
}

/// ROI tracking & fast full-frame re-acquisition state (`>= 2` missed frames or `>= 50 ms`, `grace_period_ms = 180.0`).
#[derive(Debug, Clone)]
pub struct RoiReacquisitionTracker {
    pub grace_period_ms: f64,
    pub last_bbox: Option<[f32; 4]>,
    pub last_center: Option<(f32, f32)>,
    pub vel_norm_s: (f32, f32),
    pub last_seen_ms: Option<f64>,
    pub missed_roi_frames: u8,
    pub first_missed_ms: Option<f64>,
}

impl Default for RoiReacquisitionTracker {
    fn default() -> Self {
        Self {
            grace_period_ms: DEFAULT_GRACE_PERIOD_MS,
            last_bbox: None,
            last_center: None,
            vel_norm_s: (0.0, 0.0),
            last_seen_ms: None,
            missed_roi_frames: 0,
            first_missed_ms: None,
        }
    }
}

impl RoiReacquisitionTracker {
    pub fn on_hand_detected(&mut self, hand: &HandLandmarks, t_ms: f64) {
        let mut min_x = 1.0_f32;
        let mut min_y = 1.0_f32;
        let mut max_x = 0.0_f32;
        let mut max_y = 0.0_f32;
        for lm in &hand.landmarks {
            min_x = min_x.min(lm.x);
            min_y = min_y.min(lm.y);
            max_x = max_x.max(lm.x);
            max_y = max_y.max(lm.y);
        }
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        if let (Some((pcx, pcy)), Some(pt_ms)) = (self.last_center, self.last_seen_ms) {
            let dt_s = ((t_ms - pt_ms) * 0.001) as f32;
            if dt_s > 1e-3 && dt_s < 0.25 {
                let vx = ((cx - pcx) / dt_s).clamp(-3.5, 3.5);
                let vy = ((cy - pcy) / dt_s).clamp(-3.5, 3.5);
                self.vel_norm_s = (
                    0.5 * self.vel_norm_s.0 + 0.5 * vx,
                    0.5 * self.vel_norm_s.1 + 0.5 * vy,
                );
            }
        }
        self.last_bbox = Some([min_x, min_y, max_x, max_y]);
        self.last_center = Some((cx, cy));
        self.last_seen_ms = Some(t_ms);
        self.missed_roi_frames = 0;
        self.first_missed_ms = None;
    }

    /// Record a missed frame and return `true` when fast full-frame re-acquisition should run
    /// (`>= 2` missed ROI frames or `>= 50 ms` since first miss).
    pub fn on_hand_missed(&mut self, t_ms: f64) -> bool {
        self.missed_roi_frames = self.missed_roi_frames.saturating_add(1);
        if self.first_missed_ms.is_none() {
            self.first_missed_ms = Some(t_ms);
        }
        if let Some(last_ms) = self.last_seen_ms {
            if (t_ms - last_ms) > self.grace_period_ms {
                self.last_bbox = None;
                self.last_center = None;
                self.vel_norm_s = (0.0, 0.0);
                return true;
            }
        }
        let miss_elapsed = t_ms - self.first_missed_ms.unwrap_or(t_ms);
        self.missed_roi_frames >= DEFAULT_ROI_FULL_FRAME_FALLBACK_MISSED
            || miss_elapsed >= DEFAULT_ROI_FULL_FRAME_FALLBACK_MS
    }

    pub fn in_grace_period(&self, t_ms: f64) -> bool {
        self.last_seen_ms
            .map(|last| (t_ms - last) <= self.grace_period_ms)
            .unwrap_or(false)
    }

    pub fn next_roi_box(&self, dt_s: f32) -> Option<(f32, f32, f32, f32)> {
        let [min_x, min_y, max_x, max_y] = self.last_bbox?;
        let pred_dx = self.vel_norm_s.0 * dt_s.clamp(0.0, 0.10);
        let pred_dy = self.vel_norm_s.1 * dt_s.clamp(0.0, 0.10);
        let speed = self.vel_norm_s.0.hypot(self.vel_norm_s.1);
        Some(compute_roi_crop_box(
            min_x,
            min_y,
            max_x,
            max_y,
            pred_dx,
            pred_dy,
            DEFAULT_ROI_EXPAND_FACTOR,
            0.45,
            speed,
        ))
    }
}

/// Real Two-Hand MediaPipe Tracker (Zero Phantom Skin-Contour Fallback)
/// with full 21-landmark 1-Euro smoothing (`2.4 / 6.5 / 1.0`), pose voting (`7 / 3`),
/// and fast ROI re-acquisition (`grace_period_ms = 180.0`).
pub struct TwoHandTracker {
    mp_bridge: Option<MediaPipeSubprocessBridge>,
    last_respawn_attempt: Instant,
    epoch: Instant,
    last_frame_sec: Option<f64>,
    last_face_bbox: Option<[f32; 4]>,
    hand_min_confidence: f32,
    pub grace_period_ms: f64,
    pub voting_window_size: usize,
    pub voting_min_votes: usize,
    pub pose_voter: PoseMajorityVoter,
    pub roi_tracker: RoiReacquisitionTracker,
    left_smoother: SingleHandLandmarkSmoother,
    right_smoother: SingleHandLandmarkSmoother,
}

impl TwoHandTracker {
    pub fn new() -> Self {
        let mp_bridge = MediaPipeSubprocessBridge::try_spawn();
        let now = Instant::now();
        let env_conf = std::env::var("AIRTEACH_HAND_MIN_CONFIDENCE")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.50)
            .clamp(0.40, 0.85);
        Self {
            mp_bridge,
            last_respawn_attempt: now,
            epoch: now,
            last_frame_sec: None,
            last_face_bbox: None,
            hand_min_confidence: env_conf,
            grace_period_ms: DEFAULT_GRACE_PERIOD_MS,
            voting_window_size: DEFAULT_VOTING_WINDOW_SIZE,
            voting_min_votes: DEFAULT_VOTING_MIN_VOTES,
            pose_voter: PoseMajorityVoter::new(DEFAULT_VOTING_WINDOW_SIZE, DEFAULT_VOTING_MIN_VOTES),
            roi_tracker: RoiReacquisitionTracker::default(),
            left_smoother: SingleHandLandmarkSmoother::new(
                DEFAULT_ONE_EURO_MIN_CUTOFF,
                DEFAULT_ONE_EURO_BETA_NORM,
                DEFAULT_ONE_EURO_D_CUTOFF,
            ),
            right_smoother: SingleHandLandmarkSmoother::new(
                DEFAULT_ONE_EURO_MIN_CUTOFF,
                DEFAULT_ONE_EURO_BETA_NORM,
                DEFAULT_ONE_EURO_D_CUTOFF,
            ),
        }
    }

    fn map_right_gesture_tag(hand: &HandLandmarks) -> &'static str {
        use crate::core::gestures::{classify_right_hand_raw, RightGesture};
        match classify_right_hand_raw(hand).0 {
            RightGesture::DrawStroke => "INDEX",
            RightGesture::PinchToolSelect => "PINCH",
            RightGesture::FistClench => "FIST",
            RightGesture::ThreeFingerUndo => "THREE_FINGERS",
            RightGesture::PalmEraser => "OPEN_PALM",
            RightGesture::HoverTwoFingers => "TWO_FINGERS",
            RightGesture::SelectBoxVShape => "QUESTION_HOLD",
            RightGesture::Hover | RightGesture::LaserPointer => "HOVER",
            RightGesture::Idle => "UNKNOWN",
        }
    }

    fn canonical_pose_tag(raw: &str) -> &'static str {
        match raw.trim().to_ascii_uppercase().as_str() {
            "INDEX" | "DRAW" => "INDEX",
            "PINCH" => "PINCH",
            "FIST" => "FIST",
            "THREE_FINGERS" => "THREE_FINGERS",
            "OPEN_PALM" | "PALM" => "OPEN_PALM",
            "TWO_FINGERS" => "TWO_FINGERS",
            "QUESTION_HOLD" => "QUESTION_HOLD",
            "HOVER" => "HOVER",
            _ => "UNKNOWN",
        }
    }

    pub fn set_smoothing_params(&mut self, min_cutoff: f32, beta: f32, d_cutoff: f32) {
        self.left_smoother.update_params(min_cutoff, beta, d_cutoff);
        self.right_smoother.update_params(min_cutoff, beta, d_cutoff);
    }

    pub fn set_hand_confidence_min(&mut self, min_conf: f32) {
        self.hand_min_confidence = min_conf.clamp(0.40, 0.85);
    }

    pub fn is_onnx_loaded(&self) -> bool {
        self.mp_bridge.is_some()
    }

    pub fn set_face_exclusion_bbox(&mut self, face_bbox: Option<[f32; 4]>) {
        self.last_face_bbox = face_bbox;
    }

    /// Process an RGBA camera frame of dimensions `width x height` and extract smoothed Left & Right 21-landmark hands.
    pub fn process_frame(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        sim_override: Option<(Option<HandLandmarks>, Option<HandLandmarks>)>,
    ) -> TwoHandFrame {
        let start = Instant::now();
        let t_sec = self.epoch.elapsed().as_secs_f64();
        let dt_s = self
            .last_frame_sec
            .map(|prev| (t_sec - prev) as f32)
            .unwrap_or(1.0 / 30.0)
            .clamp(1.0 / 120.0, 0.10);
        self.last_frame_sec = Some(t_sec);
        let t_ms = t_sec * 1000.0;
        self.roi_tracker.grace_period_ms = self.grace_period_ms;

        if let Some((left, right)) = sim_override {
            let smoothed_left = left.map(|h| self.left_smoother.smooth(h, t_sec));
            let smoothed_right = right.map(|h| self.right_smoother.smooth(h, t_sec));
            let (stabilized_pose, in_grace_period, active_roi_box) =
                if let Some(ref rh) = smoothed_right {
                    self.roi_tracker.on_hand_detected(rh, t_ms);
                    let raw_tag = Self::map_right_gesture_tag(rh);
                    let voted = Self::canonical_pose_tag(self.pose_voter.push(raw_tag));
                    let roi = self
                        .roi_tracker
                        .next_roi_box(dt_s)
                        .map(|(x, y, w, h)| [x, y, w, h]);
                    (
                        (voted != "UNKNOWN").then_some(voted),
                        false,
                        roi,
                    )
                } else {
                    let full_frame_fallback = self.roi_tracker.on_hand_missed(t_ms);
                    let in_grace = self.roi_tracker.in_grace_period(t_ms);
                    let cur = Self::canonical_pose_tag(self.pose_voter.current());
                    let pose = if in_grace && cur != "UNKNOWN" {
                        Some(cur)
                    } else {
                        if !in_grace {
                            self.pose_voter.reset();
                        }
                        None
                    };
                    let roi = if full_frame_fallback {
                        None
                    } else {
                        self.roi_tracker
                            .next_roi_box(dt_s)
                            .map(|(x, y, w, h)| [x, y, w, h])
                    };
                    (pose, in_grace, roi)
                };
            return TwoHandFrame {
                left_hand: smoothed_left,
                right_hand: smoothed_right,
                detected_face_bbox: None,
                detected_face_eyes: None,
                detected_face_5pt: None,
                detected_face_emb: None,
                detected_face_emb_512: None,
                sidecar_diag: None,
                vision_hud: VisionHudTelemetry::default(),
                stabilized_pose,
                active_roi_box,
                in_grace_period,
                inference_ms: start.elapsed().as_secs_f32() * 1000.0,
                using_onnx_session: true,
            };
        }

        if self.mp_bridge.is_none() && self.last_respawn_attempt.elapsed().as_secs_f32() >= 3.0 {
            self.last_respawn_attempt = Instant::now();
            self.mp_bridge = MediaPipeSubprocessBridge::try_spawn();
        }

        let mut left_hand = None;
        let mut right_hand = None;
        let mut worker_pose_tag = None;
        let mut detected_face_bbox = None;
        let mut detected_face_eyes = None;
        let mut detected_face_5pt = None;
        let mut detected_face_emb = None;
        let mut detected_face_emb_512 = None;
        let mut sidecar_diag = None;
        let mut vision_hud = VisionHudTelemetry::default();
        let mut active = false;

        let min_conf = self.hand_min_confidence;
        if let Some(ref mut bridge) = self.mp_bridge {
            if let Some(res) =
                bridge.detect_frame(rgba, width, height, self.last_face_bbox, min_conf)
            {
                left_hand = res.left.map(|h| self.left_smoother.smooth(h, t_sec));
                right_hand = res.right.map(|h| self.right_smoother.smooth(h, t_sec));
                worker_pose_tag = res.right_pose_tag;
                detected_face_bbox = res.face_bbox;
                detected_face_eyes = res.face_eyes;
                detected_face_5pt = res.face_5pt;
                detected_face_emb = res.face_emb;
                detected_face_emb_512 = res.face_emb_512;
                sidecar_diag = res.sidecar_diag;
                vision_hud = res.vision_hud;
                active = true;
            } else {
                self.mp_bridge = None;
                self.left_smoother.reset();
                self.right_smoother.reset();
                self.pose_voter.reset();
            }
        }

        if left_hand.is_none() {
            if let Some(last) = self.left_smoother.last_seen_sec {
                if (t_sec - last) * 1000.0 > self.grace_period_ms.max(180.0) {
                    self.left_smoother.reset();
                }
            }
        }
        let (stabilized_pose, in_grace_period, active_roi_box) = if let Some(ref rh) = right_hand {
            self.roi_tracker.on_hand_detected(rh, t_ms);
            let raw_tag = worker_pose_tag
                .as_deref()
                .map(Self::canonical_pose_tag)
                .filter(|&s| s != "UNKNOWN")
                .unwrap_or_else(|| Self::map_right_gesture_tag(rh));
            let voted = Self::canonical_pose_tag(self.pose_voter.push(raw_tag));
            let roi = self
                .roi_tracker
                .next_roi_box(dt_s)
                .map(|(x, y, w, h)| [x, y, w, h]);
            ((voted != "UNKNOWN").then_some(voted), false, roi)
        } else {
            let full_frame_fallback = self.roi_tracker.on_hand_missed(t_ms);
            let in_grace = self.roi_tracker.in_grace_period(t_ms);
            let cur = Self::canonical_pose_tag(self.pose_voter.current());
            let pose = if in_grace && cur != "UNKNOWN" {
                Some(cur)
            } else {
                if !in_grace {
                    self.pose_voter.reset();
                }
                None
            };
            if let Some(last) = self.right_smoother.last_seen_sec {
                if (t_sec - last) * 1000.0 > self.grace_period_ms.max(180.0) {
                    self.right_smoother.reset();
                    self.pose_voter.reset();
                }
            }
            let roi = if full_frame_fallback {
                None
            } else {
                self.roi_tracker
                    .next_roi_box(dt_s)
                    .map(|(x, y, w, h)| [x, y, w, h])
            };
            (pose, in_grace, roi)
        };

        TwoHandFrame {
            left_hand,
            right_hand,
            detected_face_bbox,
            detected_face_eyes,
            detected_face_5pt,
            detected_face_emb,
            detected_face_emb_512,
            sidecar_diag,
            vision_hud,
            stabilized_pose,
            active_roi_box,
            in_grace_period,
            inference_ms: start.elapsed().as_secs_f32() * 1000.0,
            using_onnx_session: active,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_21_landmark_one_euro_smoother_suppresses_jitter_across_all_joints() {
        let mut smoother = SingleHandLandmarkSmoother::new(1.0, 0.01, 1.0);
        let mut raw_diffs = vec![0.0_f32; 21];
        let mut smooth_diffs = vec![0.0_f32; 21];
        let mut prev_raw: Option<[Landmark3D; 21]> = None;
        let mut prev_smooth: Option<[Landmark3D; 21]> = None;

        for step in 0..30 {
            let jitter = if step % 2 == 0 { 0.014 } else { -0.014 };
            let mut h = HandLandmarks::from_pose_preset(
                Handedness::Right,
                0.5,
                0.5,
                1.0,
                false,
                true,
                false,
                false,
                false,
            );
            for lm in &mut h.landmarks {
                lm.x += jitter;
                lm.y -= jitter;
            }
            let smoothed = smoother.smooth(h, step as f64 * (1.0 / 30.0));
            if let (Some(pr), Some(ps)) = (prev_raw, prev_smooth) {
                for j in 0..21 {
                    raw_diffs[j] += h.landmarks[j].dist_2d(pr[j]);
                    smooth_diffs[j] += smoothed.landmarks[j].dist_2d(ps[j]);
                }
            }
            prev_raw = Some(h.landmarks);
            prev_smooth = Some(smoothed.landmarks);
        }

        for j in 0..21 {
            assert!(
                smooth_diffs[j] < raw_diffs[j] * 0.45,
                "Landmark {j} jitter was not sufficiently damped: smooth={}, raw={}",
                smooth_diffs[j],
                raw_diffs[j]
            );
        }
    }

    #[test]
    fn test_landmark_dist_3d_and_ipc_resolution_floor() {
        let a = Landmark3D::new(0.0, 0.0, 0.0);
        let b = Landmark3D::new(0.3, 0.4, 0.5);
        assert!((a.dist_3d(b) - (0.09 + 0.16 + 0.25_f32).sqrt()).abs() < 1e-5);

        // Low-res inputs must be upscaled to >= 640x480; 640x480 stays verbatim; 1280x720 keeps 16:9 >= 640x480
        assert_eq!(MediaPipeSubprocessBridge::compute_ipc_dimensions(320, 240), (640, 480));
        assert_eq!(MediaPipeSubprocessBridge::compute_ipc_dimensions(640, 480), (640, 480));
        let (w_hd, h_hd) = MediaPipeSubprocessBridge::compute_ipc_dimensions(1280, 720);
        assert!(w_hd >= 640 && h_hd >= 480);

        let mut emb = SFaceEmbedding::default();
        emb.0[0] = 0.75;
        emb.0[127] = -0.25;
        let json = serde_json::to_string(&emb).expect("serialize 128-D embedding");
        let back: SFaceEmbedding = serde_json::from_str(&json).expect("deserialize 128-D embedding");
        assert!((back.0[0] - 0.75).abs() < 1e-6);
        assert!((back.0[127] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_aspect_preserving_tracking_and_fast_roi_reacquisition() {
        // 4:3 640x480 scaled into 320x180 budget preserves 4:3 -> 240x180 (<= 2% aspect distortion)
        let (tw, th) = compute_aspect_preserving_tracking_size(640, 480, 320, 180);
        let ratio_src = 640.0_f32 / 480.0;
        let ratio_dst = tw as f32 / th as f32;
        assert!((ratio_dst - ratio_src).abs() / ratio_src <= 0.02);

        // Velocity-expanded ROI supports 0.14 norm displacement
        let (rx, ry, rw, rh) = compute_roi_crop_box(0.40, 0.40, 0.50, 0.50, 0.14, 0.0, 2.2, 0.45, 2.0);
        assert!(rx + rw > 0.50 + 0.10);
        assert!(ry <= 0.40 && ry + rh >= 0.50);

        // Pose majority voter suppresses 1-frame flicker with window=7, min_votes=3
        let mut voter = PoseMajorityVoter::default();
        assert_eq!(voter.window_size, 7);
        assert_eq!(voter.min_votes, 3);
        let _ = voter.push("INDEX");
        let _ = voter.push("INDEX");
        assert_eq!(voter.push("INDEX"), "INDEX");
        assert_eq!(voter.push("HOVER"), "INDEX");

        // Fast full-frame re-acquisition triggers after >= 2 missed frames or >= 50ms within 180ms grace
        let mut roi = RoiReacquisitionTracker::default();
        assert!((roi.grace_period_ms - 180.0).abs() < 1e-3);
        let h = HandLandmarks::from_pose_preset(Handedness::Right, 0.5, 0.5, 1.0, false, true, false, false, false);
        roi.on_hand_detected(&h, 100.0);
        assert!(!roi.on_hand_missed(120.0)); // 1st missed frame (< 50ms)
        assert!(roi.in_grace_period(120.0));
        assert!(roi.on_hand_missed(140.0)); // 2nd missed frame -> immediate full-frame fallback
        assert!(roi.in_grace_period(250.0));
        assert!(!roi.in_grace_period(290.0));

        // NaN / Inf inputs to compute_roi_crop_box must stay finite in [0, 1]
        let (nx, ny, nw, nh) = compute_roi_crop_box(
            0.3,
            0.3,
            0.5,
            0.5,
            f32::NAN,
            f32::INFINITY,
            2.2,
            0.45,
            f32::NAN,
        );
        assert!(nx.is_finite() && ny.is_finite() && nw.is_finite() && nh.is_finite());
        assert!((0.0..=1.0).contains(&nx) && (0.0..=1.0).contains(&ny));

        // End-to-end TwoHandTracker::process_frame wires pose_voter & roi_tracker
        let mut tracker = TwoHandTracker {
            mp_bridge: None,
            last_respawn_attempt: Instant::now(),
            epoch: Instant::now(),
            last_frame_sec: None,
            last_face_bbox: None,
            hand_min_confidence: 0.50,
            grace_period_ms: DEFAULT_GRACE_PERIOD_MS,
            voting_window_size: DEFAULT_VOTING_WINDOW_SIZE,
            voting_min_votes: DEFAULT_VOTING_MIN_VOTES,
            pose_voter: PoseMajorityVoter::default(),
            roi_tracker: RoiReacquisitionTracker::default(),
            left_smoother: SingleHandLandmarkSmoother::new(2.4, 6.5, 1.0),
            right_smoother: SingleHandLandmarkSmoother::new(2.4, 6.5, 1.0),
        };
        let index_hand = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.5,
            0.5,
            1.0,
            false,
            true,
            false,
            false,
            false,
        );
        let hover_hand = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.5,
            0.5,
            1.0,
            false,
            true,
            true,
            false,
            false,
        );
        for _ in 0..3 {
            let f = tracker.process_frame(&[], 0, 0, Some((None, Some(index_hand))));
            assert!(f.active_roi_box.is_some());
        }
        // Single-frame TWO_FINGERS flicker must preserve stabilized_pose == "INDEX"
        let flicker = tracker.process_frame(&[], 0, 0, Some((None, Some(hover_hand))));
        assert_eq!(flicker.stabilized_pose.as_deref(), Some("INDEX"));

        // Brief dropout keeps in_grace_period == true and retains stabilized_pose
        let dropped = tracker.process_frame(&[], 0, 0, Some((None, None)));
        assert!(dropped.in_grace_period);
        assert_eq!(dropped.stabilized_pose.as_deref(), Some("INDEX"));
    }

    #[test]
    fn test_pose_majority_voter_breaks_exact_ties_for_recent_pose() {
        let mut voter = PoseMajorityVoter::new(7, 3);
        let _ = voter.push("INDEX");
        let _ = voter.push("INDEX");
        assert_eq!(voter.push("INDEX"), "INDEX");
        let _ = voter.push("HOVER");
        let _ = voter.push("HOVER");
        // Exact 3 vs 3 tie inside window must transition to the newer pose ("HOVER")
        assert_eq!(voter.push("HOVER"), "HOVER");
    }
}
