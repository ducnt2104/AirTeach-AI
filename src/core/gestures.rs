//! Two-Hand Gesture Recognizer & Distance-Invariant FSM (`src/core/gestures.rs`):
//! - Distance-invariant palm normalization (`palm_len = dist(WRIST, MIDDLE_MCP)`) so gestures remain
//!   consistent at any distance from the webcam (far or close).
//! - Orientation-aware extension detection combining wrist radial ratio + joint straightness cosine
//!   with asymmetric hysteresis (harder to enter, smoother to maintain).
//! - Pointer Deadzone (`~2.5%` palm scale) preventing stationary micro-jitter ink blobs.
//! - Stability Hold FSM requiring 5-8 frames (150-250ms) before triggering discrete transitions.

use crate::core::hand_tracker::{landmark_idx::*, HandLandmarks, Landmark3D};
use crate::core::stroke_engine::{interpolate_bridge_points_2d, Point2D};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Recommended stability window in frames (~180ms at 30 FPS; strictly within 5-8 frames).
pub const DEFAULT_GESTURE_HOLD_FRAMES: u8 = 6;
/// Recommended minimum physical hold duration in seconds (150-250ms window).
pub const DEFAULT_MIN_HOLD_SEC: f64 = 0.175;
/// Grace period preserving active gesture state across brief tracking dropouts (150ms).
pub const DEFAULT_GRACE_PERIOD_SEC: f64 = 0.150;

/// 4-Tier Zero-Stray-Stroke Drawing FSM Constants (matching Python cv_engine/drawing_fsm.py).
pub const PINCH_ENTER_THRESHOLD: f32 = 0.28;
pub const PINCH_EXIT_THRESHOLD: f32 = 0.40;
pub const PINCH_ENTER_MIN_FRAMES: u8 = 3;
pub const INDEX_RELEASE_MIN_FRAMES: u8 = 3;
pub const INDEX_RELEASE_MIN_MS: f64 = 85.0;
pub const TAIL_TRIM_MS: f64 = 105.0;
pub const DRAWING_GRACE_PERIOD_MS: f64 = 180.0;
pub const MAX_JUMP_DISTANCE_PX: f32 = 260.0;
pub const STROKE_INTERP_STEP_PX: f32 = 10.0;
pub const CANCEL_HOLD_MS: f64 = 150.0;
pub const POST_COMMIT_CANCEL_WINDOW_MS: f64 = 700.0;
pub const PEN_LOCK_COOLDOWN_MS: f64 = 300.0;
pub const UNDO_HOLD_MS: f64 = 220.0;
pub const UNDO_COOLDOWN_MS: f64 = 400.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawingHudMode {
    Hover,
    Drawing,
    LockedCooldown,
    PanErase,
}

impl DrawingHudMode {
    pub const fn label_vi(self) -> &'static str {
        match self {
            Self::Hover => "Hover (Di chuyển)",
            Self::Drawing => "Drawing (Đang vẽ)",
            Self::LockedCooldown => "Locked/Cooldown (Đã hủy • Khóa tạm)",
            Self::PanErase => "Pan/Erase (Tẩy / Di chuyển)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LeftGesture {
    Idle,
    PinchDragZoom,
    PalmOpenAnchor,
}

impl LeftGesture {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Nghỉ (Idle)",
            Self::PinchDragZoom => "Chụm tay (Kéo / Thu phóng)",
            Self::PalmOpenAnchor => "Xòe tay (Neo tọa độ)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RightGesture {
    Idle,
    DrawStroke,
    Hover,
    HoverTwoFingers,
    ThreeFingerUndo,
    PinchToolSelect,
    PalmEraser,
    LaserPointer,
    FistClench,
    SelectBoxVShape,
}

impl RightGesture {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Chờ tay",
            Self::DrawStroke => "Đang Vẽ (Kẹp / 1 Ngón)",
            Self::Hover => "Di chuyển (Hover)",
            Self::HoverTwoFingers => "Di chuyển (Mở tay / 2 Ngón)",
            Self::ThreeFingerUndo => "Hoàn tác (3 Ngón)",
            Self::PinchToolSelect => "Vẽ Kẹp Ngón (Pinch < 0.28)",
            Self::PalmEraser => "Tẩy (5 Ngón)",
            Self::LaserPointer => "Con trỏ Laser",
            Self::FistClench => "Hủy nét (Nắm tay 150ms)",
            Self::SelectBoxVShape => "Khoanh vùng AI",
        }
    }

    pub const fn short_status(self) -> &'static str {
        match self {
            Self::Idle => "Trạng thái: Chờ tay",
            Self::DrawStroke | Self::PinchToolSelect => "Trạng thái: Đang Vẽ",
            Self::Hover
            | Self::HoverTwoFingers
            | Self::LaserPointer
            | Self::FistClench => "Trạng thái: Di chuyển",
            Self::ThreeFingerUndo => "Trạng thái: Hoàn tác",
            Self::SelectBoxVShape => "Trạng thái: Khoanh vùng AI",
            Self::PalmEraser => "Trạng thái: Tẩy",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTransitionEvent {
    None,
    BeganStroke,
    EndedStrokeAndSnap,
    BeganSelection,
    CompletedSelection,
}

#[derive(Debug, Clone, Copy)]
pub struct DualHandGestureState {
    pub left_gesture: LeftGesture,
    pub right_gesture: RightGesture,
    pub left_cursor_norm: Option<Point2D>,
    pub right_cursor_norm: Option<Point2D>,
    pub left_pinch_span: f32,
    pub right_event: RightTransitionEvent,
    pub no_hand_idle: bool,
    pub in_grace_period: bool,
    pub right_hold_progress: f32,
}

/// Normalize hand reference scale as full 3D Euclidean distance from Wrist (LM 0) to Middle MCP (LM 9).
#[inline]
pub fn compute_palm_scale(lm: &[Landmark3D; 21]) -> f32 {
    lm[WRIST].dist_3d(lm[MIDDLE_MCP]).max(1e-4)
}

/// Palm-normalized Pinch Ratio `dist(LM 4, LM 8) / dist(LM 0, LM 9)`.
#[inline]
pub fn compute_pinch_ratio(lm: &[Landmark3D; 21]) -> f32 {
    lm[THUMB_TIP].dist_3d(lm[INDEX_TIP]) / compute_palm_scale(lm)
}

#[inline]
pub fn bone_vec_3d(from: Landmark3D, to: Landmark3D) -> [f32; 3] {
    [to.x - from.x, to.y - from.y, to.z - from.z]
}

#[inline]
pub fn vec3_norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6)
}

#[inline]
pub fn vec3_dot(u: [f32; 3], v: [f32; 3]) -> f32 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline]
pub fn vec3_cross(u: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

/// 3D inter-bone joint angle in degrees: `arccos(dot(u, v) / (|u| * |v|)).to_degrees()`.
/// `0 deg` = straight bone chain; `> 55 deg` = flexed/curled joint.
#[inline]
pub fn joint_angle_3d_deg(u: [f32; 3], v: [f32; 3]) -> f32 {
    let cos_theta = (vec3_dot(u, v) / (vec3_norm(u) * vec3_norm(v))).clamp(-1.0, 1.0);
    cos_theta.acos().to_degrees()
}

/// 3-state 3D joint flexion classification (scale & rotation invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FingerFlexionState {
    Extended,
    HalfBent,
    Curled,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PalmNormalInfo {
    pub normal: [f32; 3],
    pub facing_score: f32,
    pub facing_camera: bool,
}

/// Compute 3D Palm Normal via `cross(LM5 - LM0, LM17 - LM0)` with zero-division protection.
pub fn compute_palm_normal_3d(lm: &[Landmark3D; 21], min_facing_z: f32) -> PalmNormalInfo {
    let v_index = bone_vec_3d(lm[WRIST], lm[INDEX_MCP]);
    let v_pinky = bone_vec_3d(lm[WRIST], lm[PINKY_MCP]);
    let c = vec3_cross(v_index, v_pinky);
    let norm = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    if norm < 1e-6 {
        return PalmNormalInfo {
            normal: [0.0, 0.0, 0.0],
            facing_score: 0.0,
            facing_camera: false,
        };
    }
    let unit = [c[0] / norm, c[1] / norm, c[2] / norm];
    let facing_score = unit[2].abs();
    PalmNormalInfo {
        normal: unit,
        facing_score,
        facing_camera: facing_score >= min_facing_z,
    }
}

/// Classify finger flexion into `Extended`, `HalfBent`, or `Curled` using pure 3D bone angles.
pub fn classify_finger_flexion_3d(
    lm: &[Landmark3D; 21],
    mcp_idx: usize,
    pip_idx: usize,
    dip_idx: usize,
    tip_idx: usize,
) -> (FingerFlexionState, f32) {
    let palm_scale = compute_palm_scale(lm);
    let (pip_deg, dip_deg, overall_deg) =
        finger_joint_angles_deg(lm, mcp_idx, pip_idx, dip_idx, tip_idx);
    let r_pip = lm[WRIST].dist_3d(lm[pip_idx]) / palm_scale;
    let r_tip = lm[WRIST].dist_3d(lm[tip_idx]) / palm_scale;
    let radial_ratio = r_tip / r_pip.max(0.15);
    let effective_deg = pip_deg.max(overall_deg * 0.92);

    if pip_deg < 42.0 && dip_deg < 48.0 && overall_deg < 40.0 && radial_ratio > 1.12 && r_tip > 1.18
    {
        (FingerFlexionState::Extended, effective_deg)
    } else if effective_deg < 78.0 && radial_ratio > 0.92 && r_tip > 0.95 {
        (FingerFlexionState::HalfBent, effective_deg)
    } else {
        (FingerFlexionState::Curled, effective_deg)
    }
}

/// Return `(pip_angle_deg, dip_angle_deg, overall_angle_deg)` for a 4-joint finger chain
/// (`MCP -> PIP -> DIP -> TIP`) using 3D `arccos(dot(u, v) / (|u||v|))`.
#[inline]
pub fn finger_joint_angles_deg(
    lm: &[Landmark3D; 21],
    mcp_idx: usize,
    pip_idx: usize,
    dip_idx: usize,
    tip_idx: usize,
) -> (f32, f32, f32) {
    let u1 = bone_vec_3d(lm[mcp_idx], lm[pip_idx]);
    let u2 = bone_vec_3d(lm[pip_idx], lm[dip_idx]);
    let u3 = bone_vec_3d(lm[dip_idx], lm[tip_idx]);
    let u_overall = bone_vec_3d(lm[pip_idx], lm[tip_idx]);
    (
        joint_angle_3d_deg(u1, u2),
        joint_angle_3d_deg(u2, u3),
        joint_angle_3d_deg(u1, u_overall),
    )
}

/// 3D Z-aware, scale- & rotation-invariant finger extension metric combining:
/// - 3D inter-bone flexion angles `arccos(dot(u, v) / (|u||v|))` across `MCP-PIP-DIP-TIP`
/// - 3D wrist radial ratio (`dist_3d(WRIST, TIP) / dist_3d(WRIST, PIP)`)
/// - Palm-scaled 3D forward reach with asymmetric hysteresis (`was_extended`).
#[inline]
pub fn is_finger_extended_hysteresis(
    lm: &[Landmark3D; 21],
    mcp_idx: usize,
    pip_idx: usize,
    tip_idx: usize,
    palm_scale: f32,
    was_extended: bool,
) -> bool {
    let wrist = lm[WRIST];
    let dip_idx = (tip_idx.saturating_sub(1)).max(pip_idx);
    let r_pip = wrist.dist_3d(lm[pip_idx]) / palm_scale;
    let r_tip = wrist.dist_3d(lm[tip_idx]) / palm_scale;
    let radial_ratio = r_tip / r_pip.max(0.15);

    let (pip_deg, dip_deg, overall_deg) =
        finger_joint_angles_deg(lm, mcp_idx, pip_idx, dip_idx, tip_idx);
    let max_chain_deg = pip_deg.max(dip_deg);
    let forward_reach = r_tip;

    if was_extended {
        // Hysteresis hold band: tolerates slight natural jitter & 3D tilt without flickering out
        radial_ratio > 1.05 && max_chain_deg < 62.0 && overall_deg < 56.0 && forward_reach > 1.05
    } else {
        // Strict enter band: clearly straightened along full 3D bone chain & pointing outward
        radial_ratio > 1.15 && max_chain_deg < 48.0 && overall_deg < 44.0 && forward_reach > 1.24
    }
}

/// Compute 3D thumb abduction angle relative to the palm plane (`cross(LM5 - LM0, LM17 - LM0)`),
/// inter-bone IP flexion angle (`arccos(dot(u, v) / (|u||v|))`), and palm-normalized spread.
#[inline]
pub fn thumb_palm_plane_abduction_deg(
    lm: &[Landmark3D; 21],
    palm_scale: f32,
) -> (f32, f32, f32) {
    let v_index = bone_vec_3d(lm[WRIST], lm[INDEX_MCP]);
    let v_pinky = bone_vec_3d(lm[WRIST], lm[PINKY_MCP]);
    let palm_normal = vec3_cross(v_index, v_pinky);
    let v_thumb = bone_vec_3d(lm[THUMB_MCP], lm[THUMB_TIP]);

    let in_plane_abduction_deg = joint_angle_3d_deg(v_thumb, v_index);
    let sin_elev = (vec3_dot(v_thumb, palm_normal).abs()
        / (vec3_norm(v_thumb) * vec3_norm(palm_normal)))
    .clamp(0.0, 1.0);
    let palm_plane_elev_deg = sin_elev.asin().to_degrees();
    let abduction_deg = in_plane_abduction_deg.max(palm_plane_elev_deg);

    let u_cmc_mcp = bone_vec_3d(lm[THUMB_CMC], lm[THUMB_MCP]);
    let u_ip_tip = bone_vec_3d(lm[THUMB_IP], lm[THUMB_TIP]);
    let ip_flexion_deg = joint_angle_3d_deg(u_cmc_mcp, u_ip_tip);
    let spread_index = lm[THUMB_TIP].dist_3d(lm[INDEX_MCP]) / palm_scale;
    (abduction_deg, ip_flexion_deg, spread_index)
}

/// 3D rotation- and scale-invariant thumb extension metric using palm-plane abduction & joint angle.
#[inline]
pub fn is_thumb_extended_hysteresis(
    lm: &[Landmark3D; 21],
    palm_scale: f32,
    was_extended: bool,
) -> bool {
    let (abduction_deg, ip_flexion_deg, spread_index) =
        thumb_palm_plane_abduction_deg(lm, palm_scale);

    if was_extended {
        ip_flexion_deg < 72.5 && spread_index > 0.36 && abduction_deg > 12.0
    } else {
        ip_flexion_deg < 61.5 && spread_index > 0.46 && abduction_deg > 16.0
    }
}

/// Stateless distance-invariant finger check helper.
#[inline]
pub fn is_finger_extended(
    lm: &[Landmark3D; 21],
    mcp_idx: usize,
    pip_idx: usize,
    tip_idx: usize,
) -> bool {
    let palm_scale = compute_palm_scale(lm);
    is_finger_extended_hysteresis(lm, mcp_idx, pip_idx, tip_idx, palm_scale, false)
}

/// Classify raw Left Hand (Navigation) pose using normalized palm coordinates + hysteresis.
pub fn classify_left_hand_with_hysteresis(
    hand: &HandLandmarks,
    prev_fingers: &mut [bool; 4],
    was_pinched: bool,
) -> (LeftGesture, Point2D, f32) {
    let lm = &hand.landmarks;
    let palm_scale = compute_palm_scale(lm);

    prev_fingers[0] = is_finger_extended_hysteresis(
        lm, INDEX_MCP, INDEX_PIP, INDEX_TIP, palm_scale, prev_fingers[0],
    );
    prev_fingers[1] = is_finger_extended_hysteresis(
        lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, palm_scale, prev_fingers[1],
    );
    prev_fingers[2] = is_finger_extended_hysteresis(
        lm, RING_MCP, RING_PIP, RING_TIP, palm_scale, prev_fingers[2],
    );
    prev_fingers[3] = is_finger_extended_hysteresis(
        lm, PINKY_MCP, PINKY_PIP, PINKY_TIP, palm_scale, prev_fingers[3],
    );

    let thumb_index_dist = lm[THUMB_TIP].dist_3d(lm[INDEX_TIP]);
    let pinch_ratio = thumb_index_dist / palm_scale;
    let palm_center = Point2D::new(lm[MIDDLE_MCP].x, lm[MIDDLE_MCP].y);

    let pinch_enter = if was_pinched { 0.42 } else { 0.30 };
    if prev_fingers.iter().all(|&f| f) && pinch_ratio > 0.48 {
        (LeftGesture::PalmOpenAnchor, palm_center, pinch_ratio)
    } else if pinch_ratio < pinch_enter {
        let pinch_mid = Point2D::new(
            0.5 * (lm[THUMB_TIP].x + lm[INDEX_TIP].x),
            0.5 * (lm[THUMB_TIP].y + lm[INDEX_TIP].y),
        );
        (LeftGesture::PinchDragZoom, pinch_mid, pinch_ratio)
    } else {
        (LeftGesture::Idle, palm_center, pinch_ratio)
    }
}

/// Stateless Left Hand classification wrapper.
pub fn classify_left_hand_raw(hand: &HandLandmarks) -> (LeftGesture, Point2D, f32) {
    let mut tmp = [false; 4];
    classify_left_hand_with_hysteresis(hand, &mut tmp, false)
}

/// Classify Right Hand using distance-invariant palm normalization + finger hysteresis.
pub fn classify_right_hand_with_hysteresis(
    hand: &HandLandmarks,
    prev_fingers: &mut [bool; 4],
    was_pinched: bool,
) -> (RightGesture, Point2D, f32) {
    let lm = &hand.landmarks;
    let palm_scale = compute_palm_scale(lm);

    prev_fingers[0] = is_finger_extended_hysteresis(
        lm, INDEX_MCP, INDEX_PIP, INDEX_TIP, palm_scale, prev_fingers[0],
    );
    prev_fingers[1] = is_finger_extended_hysteresis(
        lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, palm_scale, prev_fingers[1],
    );
    prev_fingers[2] = is_finger_extended_hysteresis(
        lm, RING_MCP, RING_PIP, RING_TIP, palm_scale, prev_fingers[2],
    );
    prev_fingers[3] = is_finger_extended_hysteresis(
        lm, PINKY_MCP, PINKY_PIP, PINKY_TIP, palm_scale, prev_fingers[3],
    );

    let [index_up, middle_up, ring_up, pinky_up] = *prev_fingers;
    let thumb_index_ratio = lm[THUMB_TIP].dist_3d(lm[INDEX_TIP]) / palm_scale;
    let index_reach = lm[WRIST].dist_3d(lm[INDEX_TIP]) / palm_scale;
    let is_thumb_pinched =
        thumb_index_ratio < if was_pinched { PINCH_EXIT_THRESHOLD } else { PINCH_ENTER_THRESHOLD };
    let index_tip_pt = lm[INDEX_TIP].to_2d();

    // 1. Open palm (all 4 fingers extended and not pinched): CANCEL while drawing / ERASE when idle
    if index_up && middle_up && ring_up && pinky_up && thumb_index_ratio > 0.38 {
        return (RightGesture::PalmEraser, lm[MIDDLE_MCP].to_2d(), palm_scale);
    }

    // 2. Tight Fist (all 4 fingers curled tightly into palm & index reach small): CANCEL
    if !index_up && !middle_up && !ring_up && !pinky_up && index_reach < 1.15 {
        return (RightGesture::FistClench, lm[MIDDLE_MCP].to_2d(), palm_scale);
    }

    // 3. Thumb-Index Pinch (`dist(4, 8) / dist(0, 9) < 0.28` enter, `> 0.40` exit)
    if is_thumb_pinched {
        let pinch_pt = Point2D::new(
            0.5 * (lm[THUMB_TIP].x + lm[INDEX_TIP].x),
            0.5 * (lm[THUMB_TIP].y + lm[INDEX_TIP].y),
        );
        return (RightGesture::PinchToolSelect, pinch_pt, palm_scale);
    }

    // 4. Three Fingers up (Index + Middle + Ring, Pinky curled, unpinched): UNDO trigger
    if index_up && middle_up && ring_up && !pinky_up && thumb_index_ratio > PINCH_EXIT_THRESHOLD {
        let mid_cursor = Point2D::new(
            0.5 * (lm[INDEX_TIP].x + lm[MIDDLE_TIP].x),
            0.5 * (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y),
        );
        return (RightGesture::ThreeFingerUndo, mid_cursor, palm_scale);
    }

    // 5. Index + Middle up, Ring curled: Hover cursor (cuts stroke smoothly)
    if index_up && middle_up && !ring_up {
        let mid_cursor = Point2D::new(
            0.5 * (lm[INDEX_TIP].x + lm[MIDDLE_TIP].x),
            0.5 * (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y),
        );
        return (RightGesture::HoverTwoFingers, mid_cursor, palm_scale);
    }

    // 6. Only Index finger up: Index Tip pose
    if index_up && !middle_up && !ring_up {
        return (RightGesture::DrawStroke, index_tip_pt, palm_scale);
    }

    // 7. Loose fist / ambiguous pose fallback -> Hover
    if !index_up && !middle_up && !ring_up && !pinky_up {
        return (RightGesture::FistClench, lm[MIDDLE_MCP].to_2d(), palm_scale);
    }

    (RightGesture::Hover, index_tip_pt, palm_scale)
}

/// Stateless Right Hand classification wrapper.
pub fn classify_right_hand_raw(hand: &HandLandmarks) -> (RightGesture, Point2D) {
    let mut tmp = [false; 4];
    let (g, pt, _) = classify_right_hand_with_hysteresis(hand, &mut tmp, false);
    (g, pt)
}

/// Finite State Machine with:
/// - Scale- & rotation-invariant hysteresis per finger state
/// - Palm-scaled pointer Deadzone (prevents micro-oscillation while holding steady)
/// - Configurable stability hold (`5-8 frames` / `150-250ms` in production)
/// - `150ms` Grace Period holding active state across brief tracking dropouts
pub struct GestureDebounceFsm {
    pub debounce_frames: u8,
    pub min_hold_sec: f64,
    pub grace_period_sec: f64,
    stable_left: LeftGesture,
    candidate_left: LeftGesture,
    left_counter: u8,
    left_candidate_since_sec: Option<f64>,
    last_left_seen_sec: Option<f64>,
    left_fingers: [bool; 4],
    left_deadzone_cursor: Option<Point2D>,

    stable_right: RightGesture,
    candidate_right: RightGesture,
    right_counter: u8,
    right_candidate_since_sec: Option<f64>,
    last_right_seen_sec: Option<f64>,
    right_fingers: [bool; 4],
    right_deadzone_cursor: Option<Point2D>,
    right_vel_xy: (f32, f32),
    right_grace_cursor: Option<Point2D>,
    no_hand_frames: u8,
    frame_clock_sec: f64,
}

impl GestureDebounceFsm {
    /// Standard production constructor: 6 frames hold (~180ms), 175ms dwell, 150ms tracking grace period.
    pub const fn production() -> Self {
        Self {
            debounce_frames: DEFAULT_GESTURE_HOLD_FRAMES,
            min_hold_sec: DEFAULT_MIN_HOLD_SEC,
            grace_period_sec: DEFAULT_GRACE_PERIOD_SEC,
            stable_left: LeftGesture::Idle,
            candidate_left: LeftGesture::Idle,
            left_counter: 0,
            left_candidate_since_sec: None,
            last_left_seen_sec: None,
            left_fingers: [false; 4],
            left_deadzone_cursor: None,
            stable_right: RightGesture::Idle,
            candidate_right: RightGesture::Idle,
            right_counter: 0,
            right_candidate_since_sec: None,
            last_right_seen_sec: None,
            right_fingers: [false; 4],
            right_deadzone_cursor: None,
            right_vel_xy: (0.0, 0.0),
            right_grace_cursor: None,
            no_hand_frames: 3,
            frame_clock_sec: 0.0,
        }
    }

    /// Custom frame-count constructor (sets zero grace/dwell for deterministic frame tests).
    pub const fn new(debounce_frames: u8) -> Self {
        let frames = if debounce_frames == 0 { 1 } else { debounce_frames };
        Self {
            debounce_frames: frames,
            min_hold_sec: 0.0,
            grace_period_sec: 0.0,
            stable_left: LeftGesture::Idle,
            candidate_left: LeftGesture::Idle,
            left_counter: 0,
            left_candidate_since_sec: None,
            last_left_seen_sec: None,
            left_fingers: [false; 4],
            left_deadzone_cursor: None,
            stable_right: RightGesture::Idle,
            candidate_right: RightGesture::Idle,
            right_counter: 0,
            right_candidate_since_sec: None,
            last_right_seen_sec: None,
            right_fingers: [false; 4],
            right_deadzone_cursor: None,
            right_vel_xy: (0.0, 0.0),
            right_grace_cursor: None,
            no_hand_frames: 3,
            frame_clock_sec: 0.0,
        }
    }

    pub fn set_hold_frames(&mut self, hold_frames: u8) {
        self.debounce_frames = hold_frames.clamp(5, 8);
        self.min_hold_sec = ((self.debounce_frames as f64) * 0.030).clamp(0.150, 0.250);
    }

    #[inline]
    fn required_frames_for_right(&self, candidate: RightGesture) -> u8 {
        match candidate {
            RightGesture::PalmEraser => self.debounce_frames.max(6),
            RightGesture::Idle => self.debounce_frames.max(5),
            _ => self.debounce_frames,
        }
    }

    #[inline]
    fn apply_deadzone(
        raw_pt: Option<Point2D>,
        palm_scale: f32,
        slot: &mut Option<Point2D>,
    ) -> Option<Point2D> {
        let Some(pt) = raw_pt else {
            *slot = None;
            return None;
        };
        let deadzone = (palm_scale * 0.025).clamp(0.002, 0.009);
        match *slot {
            Some(prev) if pt.dist(prev) < deadzone => Some(prev),
            _ => {
                *slot = Some(pt);
                Some(pt)
            }
        }
    }

    /// Advance FSM advancing internal virtual clock at 30 FPS (`+1/30s` per call).
    pub fn update(
        &mut self,
        left_hand: Option<&HandLandmarks>,
        right_hand: Option<&HandLandmarks>,
    ) -> DualHandGestureState {
        self.frame_clock_sec += 1.0 / 30.0;
        let t = self.frame_clock_sec;
        self.update_at(left_hand, right_hand, t)
    }

    /// Advance FSM with explicit monotonic timestamp `t_sec` (enforces both frame count AND `min_hold_sec`).
    pub fn update_at(
        &mut self,
        left_hand: Option<&HandLandmarks>,
        right_hand: Option<&HandLandmarks>,
        t_sec: f64,
    ) -> DualHandGestureState {
        // --- Left Hand with 150ms Grace Period, Hysteresis & Deadzone ---
        let mut left_in_grace = false;
        let (left_cursor_norm, left_pinch_span) = if let Some(lh) = left_hand {
            self.last_left_seen_sec = Some(t_sec);
            let was_pinch = self.stable_left == LeftGesture::PinchDragZoom;
            let (raw_left, raw_left_pt, span) =
                classify_left_hand_with_hysteresis(lh, &mut self.left_fingers, was_pinch);
            let cursor = Self::apply_deadzone(
                Some(raw_left_pt),
                compute_palm_scale(&lh.landmarks),
                &mut self.left_deadzone_cursor,
            );
            if raw_left == self.stable_left {
                self.candidate_left = raw_left;
                self.left_counter = 0;
                self.left_candidate_since_sec = None;
            } else if raw_left == self.candidate_left {
                self.left_counter = self.left_counter.saturating_add(1);
                let elapsed = t_sec - self.left_candidate_since_sec.unwrap_or(t_sec);
                if self.left_counter >= self.debounce_frames && elapsed >= self.min_hold_sec {
                    self.stable_left = raw_left;
                    self.left_counter = 0;
                    self.left_candidate_since_sec = None;
                }
            } else {
                self.candidate_left = raw_left;
                self.left_counter = 1;
                self.left_candidate_since_sec = Some(t_sec);
            }
            (cursor, span)
        } else if let Some(last_l) = self.last_left_seen_sec {
            if self.grace_period_sec > 0.0 && (t_sec - last_l) <= self.grace_period_sec {
                left_in_grace = self.stable_left != LeftGesture::Idle;
                (self.left_deadzone_cursor, 0.0)
            } else {
                self.left_fingers = [false; 4];
                self.left_deadzone_cursor = None;
                if LeftGesture::Idle == self.stable_left {
                    self.candidate_left = LeftGesture::Idle;
                    self.left_counter = 0;
                    self.left_candidate_since_sec = None;
                } else if LeftGesture::Idle == self.candidate_left {
                    self.left_counter = self.left_counter.saturating_add(1);
                    let elapsed = t_sec - self.left_candidate_since_sec.unwrap_or(t_sec);
                    if self.left_counter >= self.debounce_frames && elapsed >= self.min_hold_sec {
                        self.stable_left = LeftGesture::Idle;
                        self.left_counter = 0;
                        self.left_candidate_since_sec = None;
                    }
                } else {
                    self.candidate_left = LeftGesture::Idle;
                    self.left_counter = 1;
                    self.left_candidate_since_sec = Some(t_sec);
                }
                (None, 0.0)
            }
        } else {
            self.left_fingers = [false; 4];
            self.left_deadzone_cursor = None;
            (None, 0.0)
        };

        // --- Right Hand with 150ms Grace Period, Hysteresis & Deadzone ---
        let prev_right = self.stable_right;
        let mut right_in_grace = false;
        let right_cursor_norm = if let Some(rh) = right_hand {
            let prev_t = self.last_right_seen_sec;
            let prev_c = self.right_deadzone_cursor;
            self.last_right_seen_sec = Some(t_sec);
            let was_pinch = self.stable_right == RightGesture::PinchToolSelect;
            let (raw_right, raw_right_pt, right_palm) =
                classify_right_hand_with_hysteresis(rh, &mut self.right_fingers, was_pinch);
            let cursor = Self::apply_deadzone(
                Some(raw_right_pt),
                right_palm,
                &mut self.right_deadzone_cursor,
            );
            if let (Some(pt), Some(old_c), Some(old_t)) = (cursor, prev_c, prev_t) {
                let dt = (t_sec - old_t) as f32;
                if dt > 1e-3 && dt < 0.25 {
                    let vx = ((pt.x - old_c.x) / dt).clamp(-2.5, 2.5);
                    let vy = ((pt.y - old_c.y) / dt).clamp(-2.5, 2.5);
                    self.right_vel_xy = (
                        0.55 * self.right_vel_xy.0 + 0.45 * vx,
                        0.55 * self.right_vel_xy.1 + 0.45 * vy,
                    );
                }
            }
            self.right_grace_cursor = cursor;
            let needed = self.required_frames_for_right(raw_right);
            if raw_right == self.stable_right {
                self.candidate_right = raw_right;
                self.right_counter = 0;
                self.right_candidate_since_sec = None;
            } else if raw_right == self.candidate_right {
                self.right_counter = self.right_counter.saturating_add(1);
                let elapsed = t_sec - self.right_candidate_since_sec.unwrap_or(t_sec);
                let hold_ok = raw_right == RightGesture::Idle || elapsed >= self.min_hold_sec;
                if self.right_counter >= needed && hold_ok {
                    self.stable_right = raw_right;
                    self.right_counter = 0;
                    self.right_candidate_since_sec = None;
                }
            } else {
                self.candidate_right = raw_right;
                self.right_counter = 1;
                self.right_candidate_since_sec = Some(t_sec);
                if needed <= 1 {
                    self.stable_right = raw_right;
                }
            }
            cursor
        } else if let Some(last_r) = self.last_right_seen_sec {
            if self.grace_period_sec > 0.0 && (t_sec - last_r) <= self.grace_period_sec {
                // Grace period active: extrapolate gently using damped Kalman-like constant velocity
                right_in_grace = self.stable_right != RightGesture::Idle;
                if let Some(base) = self.right_grace_cursor.or(self.right_deadzone_cursor) {
                    let dt = ((t_sec - last_r) as f32).clamp(0.0, 0.16);
                    let pred = Point2D::new(
                        (base.x + self.right_vel_xy.0 * dt * 0.65).clamp(0.0, 1.0),
                        (base.y + self.right_vel_xy.1 * dt * 0.65).clamp(0.0, 1.0),
                    );
                    Some(pred)
                } else {
                    self.right_deadzone_cursor
                }
            } else {
                self.right_fingers = [false; 4];
                self.right_deadzone_cursor = None;
                self.right_grace_cursor = None;
                self.right_vel_xy = (0.0, 0.0);
                let needed = self.required_frames_for_right(RightGesture::Idle);
                if self.stable_right == RightGesture::Idle {
                    self.candidate_right = RightGesture::Idle;
                    self.right_counter = 0;
                    self.right_candidate_since_sec = None;
                } else if self.candidate_right == RightGesture::Idle {
                    self.right_counter = self.right_counter.saturating_add(1);
                    if self.right_counter >= needed {
                        self.stable_right = RightGesture::Idle;
                        self.right_counter = 0;
                        self.right_candidate_since_sec = None;
                    }
                } else {
                    self.candidate_right = RightGesture::Idle;
                    self.right_counter = 1;
                    self.right_candidate_since_sec = Some(t_sec);
                    if needed <= 1 {
                        self.stable_right = RightGesture::Idle;
                    }
                }
                None
            }
        } else {
            self.right_fingers = [false; 4];
            self.right_deadzone_cursor = None;
            self.right_grace_cursor = None;
            self.right_vel_xy = (0.0, 0.0);
            None
        };

        let in_grace_period = left_in_grace || right_in_grace;
        if left_hand.is_none() && right_hand.is_none() && !in_grace_period {
            self.no_hand_frames = self.no_hand_frames.saturating_add(1);
        } else {
            self.no_hand_frames = 0;
        }

        if self.no_hand_frames >= 5 && !in_grace_period {
            self.stable_left = LeftGesture::Idle;
            self.stable_right = RightGesture::Idle;
        }

        let right_hold_progress = if self.candidate_right == self.stable_right {
            1.0
        } else {
            let needed = self.required_frames_for_right(self.candidate_right).max(1) as f32;
            (self.right_counter as f32 / needed).clamp(0.0, 1.0)
        };

        let right_event = match (prev_right, self.stable_right) {
            (a, RightGesture::DrawStroke) if a != RightGesture::DrawStroke => {
                RightTransitionEvent::BeganStroke
            }
            (RightGesture::DrawStroke, b) if b != RightGesture::DrawStroke => {
                RightTransitionEvent::EndedStrokeAndSnap
            }
            (a, RightGesture::SelectBoxVShape) if a != RightGesture::SelectBoxVShape => {
                RightTransitionEvent::BeganSelection
            }
            (RightGesture::SelectBoxVShape, b) if b != RightGesture::SelectBoxVShape => {
                RightTransitionEvent::CompletedSelection
            }
            _ => RightTransitionEvent::None,
        };

        DualHandGestureState {
            left_gesture: self.stable_left,
            right_gesture: self.stable_right,
            left_cursor_norm,
            right_cursor_norm,
            left_pinch_span,
            right_event,
            no_hand_idle: self.no_hand_frames >= 5 && !in_grace_period,
            in_grace_period,
            right_hold_progress,
        }
    }
}

/// Timestamped board point inside the pre-release ring buffer.
#[derive(Debug, Clone, Copy)]
pub struct TimedBoardPoint {
    pub pt: Point2D,
    pub t_ms: f64,
    pub interpolated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DrawingFsmAction {
    None,
    BeginStroke,
    AppendPoint,
    HoldGrace,
    CommitStrokeTrimmed(Vec<Point2D>),
    CancelStrokeDiscard,
    RollbackLastStroke,
    UndoWithCooldown,
    PalmErase,
    PanActive,
}

#[derive(Debug, Clone)]
pub struct DrawingStepResult {
    pub hud_mode: DrawingHudMode,
    pub action: DrawingFsmAction,
    pub cooldown_remaining_ms: f32,
    pub undo_cooldown_remaining_ms: f32,
    pub cancel_hold_progress: f32,
    pub cancel_reason: &'static str,
    pub in_grace_period: bool,
    pub gap_bridged: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawTriggerSource {
    None,
    Pinch,
    Index,
}

/// 4-Tier Zero-Stray-Stroke Drawing FSM Controller (Rust runtime parity with cv_engine/drawing_fsm.py).
/// - Schmitt trigger on pinch_ratio: enter DRAWING < 0.28 for >= 3 frames; release to HOVER > 0.40 (optional INDEX draw with >= 3 frames / >= 85 ms release hysteresis).
/// - Transient dropout Grace Period (`180ms`): holds DRAWING state when tracking drops briefly.
/// - Gap Bridging & Velocity Interpolation (`<= 260px` max jump guard): avoids stray cross-screen lines while smoothing fast sweeps.
/// - Pre-release ring buffer tail trimming: drops points in the final 105ms (90-120ms) on release/cancel.
/// - Instant Cancel via OPEN_PALM (150ms), FIST (150ms), or Esc -> discards/rolls back + 300ms pen lock.
/// - Undo gesture (3 fingers >= 220ms) or Ctrl+Z / UI Undo -> 400ms cooldown.
pub struct DrawingController4Tier {
    pub hud_mode: DrawingHudMode,
    pub ring_buffer: Vec<TimedBoardPoint>,
    pub hold_to_snap_ready: bool,
    pub grace_period_ms: f64,
    pub max_jump_distance_px: f32,
    pub allow_index_point_draw: bool,
    draw_trigger_source: DrawTriggerSource,
    index_release_streak: u8,
    index_release_since_ms: Option<f64>,
    pinch_enter_count: u8,
    locked_until_ms: f64,
    last_commit_ms: f64,
    last_undo_ms: f64,
    last_drawing_seen_ms: f64,
    in_grace_dropout: bool,
    cancel_candidate: Option<RightGesture>,
    cancel_since_ms: Option<f64>,
    undo_since_ms: Option<f64>,
    undo_fired_for_hold: bool,
    eraser_suppress_until_ms: f64,
    last_motion_ms: f64,
    last_motion_pt: Option<Point2D>,
}

impl Default for DrawingController4Tier {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawingController4Tier {
    pub fn new() -> Self {
        Self {
            hud_mode: DrawingHudMode::Hover,
            ring_buffer: Vec::with_capacity(2048),
            hold_to_snap_ready: false,
            grace_period_ms: DRAWING_GRACE_PERIOD_MS,
            max_jump_distance_px: MAX_JUMP_DISTANCE_PX,
            allow_index_point_draw: false,
            draw_trigger_source: DrawTriggerSource::None,
            index_release_streak: 0,
            index_release_since_ms: None,
            pinch_enter_count: 0,
            locked_until_ms: -1e9,
            last_commit_ms: -1e9,
            last_undo_ms: -1e9,
            last_drawing_seen_ms: -1e9,
            in_grace_dropout: false,
            cancel_candidate: None,
            cancel_since_ms: None,
            undo_since_ms: None,
            undo_fired_for_hold: false,
            eraser_suppress_until_ms: -1e9,
            last_motion_ms: 0.0,
            last_motion_pt: None,
        }
    }

    pub fn set_allow_index_point_draw(&mut self, allow: bool) {
        self.allow_index_point_draw = allow;
    }

    pub fn active_points(&self) -> Vec<Point2D> {
        self.ring_buffer.iter().map(|p| p.pt).collect()
    }

    fn append_with_interpolation(&mut self, pt: Point2D, t_ms: f64) -> (bool, bool) {
        let Some(last) = self.ring_buffer.last().copied() else {
            self.ring_buffer.push(TimedBoardPoint {
                pt,
                t_ms,
                interpolated: false,
            });
            return (false, false);
        };
        let dist = last.pt.dist(pt);
        if dist < 0.78 {
            return (false, false);
        }
        if dist > self.max_jump_distance_px {
            return (true, false);
        }
        if dist > STROKE_INTERP_STEP_PX {
            let p_before = if self.ring_buffer.len() >= 2 {
                Some(self.ring_buffer[self.ring_buffer.len() - 2].pt)
            } else {
                None
            };
            let pts = interpolate_bridge_points_2d(p_before, last.pt, pt, STROKE_INTERP_STEP_PX);
            let n = pts.len().max(1);
            let t_start = last.t_ms;
            for (idx, ip) in pts.into_iter().enumerate() {
                let frac = (idx + 1) as f64 / n as f64;
                let it_ms = t_start + (t_ms - t_start) * frac;
                let is_final = idx + 1 == n;
                self.ring_buffer.push(TimedBoardPoint {
                    pt: ip,
                    t_ms: it_ms,
                    interpolated: !is_final,
                });
            }
            return (false, n > 1);
        }
        self.ring_buffer.push(TimedBoardPoint {
            pt,
            t_ms,
            interpolated: false,
        });
        (false, false)
    }

    fn trim_ring_tail_and_extract(&mut self) -> Vec<Point2D> {
        if self.ring_buffer.is_empty() {
            return Vec::new();
        }
        let t_end = self.ring_buffer.last().unwrap().t_ms;
        let cutoff = t_end - TAIL_TRIM_MS;
        let mut removed_real = 0usize;
        while let Some(last) = self.ring_buffer.last().copied() {
            if last.t_ms > cutoff {
                if removed_real >= 6 && self.ring_buffer.len() >= 2 {
                    break;
                }
                self.ring_buffer.pop();
                if !last.interpolated {
                    removed_real += 1;
                }
            } else {
                break;
            }
        }
        if removed_real == 0 && self.ring_buffer.len() >= 5 {
            self.ring_buffer.pop();
        }
        let out: Vec<Point2D> = if self.ring_buffer.len() >= 2 {
            self.ring_buffer.iter().map(|tp| tp.pt).collect()
        } else {
            Vec::new()
        };
        self.ring_buffer.clear();
        self.hold_to_snap_ready = false;
        self.last_motion_pt = None;
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        t_ms: f64,
        hand_present: bool,
        cursor_board: Option<Point2D>,
        pinch_ratio: Option<f32>,
        raw_pose: RightGesture,
        left_pan_active: bool,
        esc_pressed: bool,
        undo_requested: bool,
        hold_to_snap_mode: bool,
    ) -> DrawingStepResult {
        let was_drawing = self.hud_mode == DrawingHudMode::Drawing;
        let recently_committed = (t_ms - self.last_commit_ms) <= POST_COMMIT_CANCEL_WINDOW_MS;

        // 1. Keyboard Esc -> Immediate Cancel + 300ms Pen Lock Cooldown
        if esc_pressed {
            self.pinch_enter_count = 0;
            self.draw_trigger_source = DrawTriggerSource::None;
            self.index_release_streak = 0;
            self.index_release_since_ms = None;
            self.in_grace_dropout = false;
            self.locked_until_ms = t_ms + PEN_LOCK_COOLDOWN_MS;
            self.hud_mode = DrawingHudMode::LockedCooldown;
            self.ring_buffer.clear();
            self.hold_to_snap_ready = false;
            self.last_motion_pt = None;
            let action = if was_drawing {
                DrawingFsmAction::CancelStrokeDiscard
            } else if recently_committed {
                self.last_commit_ms = -1e9;
                DrawingFsmAction::RollbackLastStroke
            } else {
                DrawingFsmAction::None
            };
            return DrawingStepResult {
                hud_mode: self.hud_mode,
                action,
                cooldown_remaining_ms: PEN_LOCK_COOLDOWN_MS as f32,
                undo_cooldown_remaining_ms: (UNDO_COOLDOWN_MS - (t_ms - self.last_undo_ms)).max(0.0) as f32,
                cancel_hold_progress: 1.0,
                cancel_reason: "ESC",
                in_grace_period: false,
                gap_bridged: false,
            };
        }

        // 2. Active Post-Cancel Pen Lock Cooldown (300ms)
        if t_ms < self.locked_until_ms {
            self.hud_mode = DrawingHudMode::LockedCooldown;
            self.pinch_enter_count = 0;
            self.in_grace_dropout = false;
            self.ring_buffer.clear();
            let rem = (self.locked_until_ms - t_ms) as f32;
            let undo_rem = (UNDO_COOLDOWN_MS - (t_ms - self.last_undo_ms)).max(0.0) as f32;
            if undo_requested && undo_rem <= 0.0 {
                self.last_undo_ms = t_ms;
                return DrawingStepResult {
                    hud_mode: self.hud_mode,
                    action: DrawingFsmAction::UndoWithCooldown,
                    cooldown_remaining_ms: rem,
                    undo_cooldown_remaining_ms: UNDO_COOLDOWN_MS as f32,
                    cancel_hold_progress: 0.0,
                    cancel_reason: "",
                    in_grace_period: false,
                    gap_bridged: false,
                };
            }
            return DrawingStepResult {
                hud_mode: self.hud_mode,
                action: DrawingFsmAction::None,
                cooldown_remaining_ms: rem,
                undo_cooldown_remaining_ms: undo_rem,
                cancel_hold_progress: 0.0,
                cancel_reason: "",
                in_grace_period: false,
                gap_bridged: false,
            };
        }

        // 3. Cancel Gesture Hold (`OPEN_PALM` or `FIST` held >= 150ms) while drawing or recently committed
        let mut cancel_progress = 0.0_f32;
        let can_cancel = was_drawing || recently_committed;
        let is_cancel_pose = matches!(raw_pose, RightGesture::PalmEraser | RightGesture::FistClench);
        if hand_present && is_cancel_pose && can_cancel {
            if self.cancel_candidate != Some(raw_pose) {
                self.cancel_candidate = Some(raw_pose);
                self.cancel_since_ms = Some(t_ms);
            }
            let held = t_ms - self.cancel_since_ms.unwrap_or(t_ms);
            cancel_progress = (held / CANCEL_HOLD_MS).clamp(0.0, 1.0) as f32;
            if held >= CANCEL_HOLD_MS {
                let reason = if raw_pose == RightGesture::PalmEraser {
                    "OPEN_PALM"
                } else {
                    "FIST"
                };
                self.cancel_candidate = None;
                self.cancel_since_ms = None;
                self.pinch_enter_count = 0;
                self.draw_trigger_source = DrawTriggerSource::None;
                self.index_release_streak = 0;
                self.index_release_since_ms = None;
                self.in_grace_dropout = false;
                self.locked_until_ms = t_ms + PEN_LOCK_COOLDOWN_MS;
                self.eraser_suppress_until_ms = t_ms + 550.0;
                self.hud_mode = DrawingHudMode::LockedCooldown;
                self.ring_buffer.clear();
                self.hold_to_snap_ready = false;
                self.last_motion_pt = None;
                let action = if was_drawing {
                    DrawingFsmAction::CancelStrokeDiscard
                } else {
                    self.last_commit_ms = -1e9;
                    DrawingFsmAction::RollbackLastStroke
                };
                return DrawingStepResult {
                    hud_mode: self.hud_mode,
                    action,
                    cooldown_remaining_ms: PEN_LOCK_COOLDOWN_MS as f32,
                    undo_cooldown_remaining_ms: (UNDO_COOLDOWN_MS - (t_ms - self.last_undo_ms)).max(0.0) as f32,
                    cancel_hold_progress: 1.0,
                    cancel_reason: reason,
                    in_grace_period: false,
                    gap_bridged: false,
                };
            }
        } else {
            self.cancel_candidate = None;
            self.cancel_since_ms = None;
        }

        // 4. Undo Gesture (3 Fingers >= 220ms) or Ctrl+Z / UI Undo button with 400ms cooldown
        let mut gesture_undo = false;
        if hand_present && !was_drawing && raw_pose == RightGesture::ThreeFingerUndo {
            if self.undo_since_ms.is_none() {
                self.undo_since_ms = Some(t_ms);
                self.undo_fired_for_hold = false;
            }
            if (t_ms - self.undo_since_ms.unwrap_or(t_ms)) >= UNDO_HOLD_MS && !self.undo_fired_for_hold {
                self.undo_fired_for_hold = true;
                gesture_undo = true;
            }
        } else {
            self.undo_since_ms = None;
            self.undo_fired_for_hold = false;
        }

        if (undo_requested || gesture_undo) && (t_ms - self.last_undo_ms) >= UNDO_COOLDOWN_MS {
            self.last_undo_ms = t_ms;
            self.hud_mode = DrawingHudMode::Hover;
            return DrawingStepResult {
                hud_mode: self.hud_mode,
                action: DrawingFsmAction::UndoWithCooldown,
                cooldown_remaining_ms: 0.0,
                undo_cooldown_remaining_ms: UNDO_COOLDOWN_MS as f32,
                cancel_hold_progress: cancel_progress,
                cancel_reason: "",
                in_grace_period: false,
                gap_bridged: false,
            };
        }

        let undo_rem = (UNDO_COOLDOWN_MS - (t_ms - self.last_undo_ms)).max(0.0) as f32;

        // 5. Schmitt Trigger State Transitions (`< 0.28` >= 3 frames -> Drawing; `> 0.40` -> Hover;
        //    INDEX trigger requires `>= 3` flicker frames or `>= 85 ms` before release)
        if was_drawing {
            let should_release = if !hand_present || cursor_board.is_none() {
                if (t_ms - self.last_drawing_seen_ms) <= self.grace_period_ms {
                    self.in_grace_dropout = true;
                    self.hud_mode = DrawingHudMode::Drawing;
                    return DrawingStepResult {
                        hud_mode: self.hud_mode,
                        action: DrawingFsmAction::HoldGrace,
                        cooldown_remaining_ms: 0.0,
                        undo_cooldown_remaining_ms: undo_rem,
                        cancel_hold_progress: cancel_progress,
                        cancel_reason: "",
                        in_grace_period: true,
                        gap_bridged: false,
                    };
                }
                true
            } else if self.draw_trigger_source == DrawTriggerSource::Index {
                let is_pinch_keep = pinch_ratio.map(|r| r < PINCH_ENTER_THRESHOLD).unwrap_or(false);
                if is_pinch_keep {
                    self.draw_trigger_source = DrawTriggerSource::Pinch;
                    self.index_release_streak = 0;
                    self.index_release_since_ms = None;
                    false
                } else if matches!(raw_pose, RightGesture::DrawStroke | RightGesture::PinchToolSelect)
                    || self.cancel_candidate.is_some()
                {
                    self.index_release_streak = 0;
                    self.index_release_since_ms = None;
                    false
                } else if matches!(
                    raw_pose,
                    RightGesture::HoverTwoFingers
                        | RightGesture::ThreeFingerUndo
                        | RightGesture::PalmEraser
                        | RightGesture::FistClench
                ) {
                    self.index_release_streak = 0;
                    self.index_release_since_ms = None;
                    true
                } else {
                    // Hover / Idle / LaserPointer pose flicker: require >= 3 frames OR >= 85 ms
                    self.index_release_streak = self.index_release_streak.saturating_add(1);
                    if self.index_release_since_ms.is_none() {
                        self.index_release_since_ms = Some(t_ms);
                    }
                    let rel_elapsed = t_ms - self.index_release_since_ms.unwrap_or(t_ms);
                    self.index_release_streak >= INDEX_RELEASE_MIN_FRAMES
                        || rel_elapsed >= INDEX_RELEASE_MIN_MS
                }
            } else {
                pinch_ratio.map(|r| r > PINCH_EXIT_THRESHOLD).unwrap_or(true)
                    && !(self.allow_index_point_draw && raw_pose == RightGesture::DrawStroke)
                    && self.cancel_candidate.is_none()
            };
            if should_release {
                self.in_grace_dropout = false;
                let committed = self.trim_ring_tail_and_extract();
                self.pinch_enter_count = 0;
                self.draw_trigger_source = DrawTriggerSource::None;
                self.index_release_streak = 0;
                self.index_release_since_ms = None;
                self.hud_mode = DrawingHudMode::Hover;
                if committed.len() >= 2 {
                    self.last_commit_ms = t_ms;
                    return DrawingStepResult {
                        hud_mode: self.hud_mode,
                        action: DrawingFsmAction::CommitStrokeTrimmed(committed),
                        cooldown_remaining_ms: 0.0,
                        undo_cooldown_remaining_ms: undo_rem,
                        cancel_hold_progress: cancel_progress,
                        cancel_reason: "",
                        in_grace_period: false,
                        gap_bridged: false,
                    };
                }
                return DrawingStepResult {
                    hud_mode: self.hud_mode,
                    action: DrawingFsmAction::CancelStrokeDiscard,
                    cooldown_remaining_ms: 0.0,
                    undo_cooldown_remaining_ms: undo_rem,
                    cancel_hold_progress: cancel_progress,
                    cancel_reason: "SHORT_FLICK",
                    in_grace_period: false,
                    gap_bridged: false,
                };
            }

            self.last_drawing_seen_ms = t_ms;
            let mut gap_bridged = false;
            if let Some(pt) = cursor_board {
                if self.cancel_candidate.is_none() {
                    let (jump_overflow, did_bridge) = self.append_with_interpolation(pt, t_ms);
                    gap_bridged = did_bridge || self.in_grace_dropout;
                    if jump_overflow {
                        self.in_grace_dropout = false;
                        let committed = self.trim_ring_tail_and_extract();
                        self.pinch_enter_count = 0;
                        self.draw_trigger_source = DrawTriggerSource::None;
                        self.index_release_streak = 0;
                        self.index_release_since_ms = None;
                        self.hud_mode = DrawingHudMode::Hover;
                        if committed.len() >= 2 {
                            self.last_commit_ms = t_ms;
                            return DrawingStepResult {
                                hud_mode: self.hud_mode,
                                action: DrawingFsmAction::CommitStrokeTrimmed(committed),
                                cooldown_remaining_ms: 0.0,
                                undo_cooldown_remaining_ms: undo_rem,
                                cancel_hold_progress: cancel_progress,
                                cancel_reason: "JUMP_GUARD",
                                in_grace_period: false,
                                gap_bridged: false,
                            };
                        }
                        return DrawingStepResult {
                            hud_mode: self.hud_mode,
                            action: DrawingFsmAction::CancelStrokeDiscard,
                            cooldown_remaining_ms: 0.0,
                            undo_cooldown_remaining_ms: undo_rem,
                            cancel_hold_progress: cancel_progress,
                            cancel_reason: "JUMP_GUARD",
                            in_grace_period: false,
                            gap_bridged: false,
                        };
                    }
                    if hold_to_snap_mode {
                        let moved = self
                            .last_motion_pt
                            .map(|prev| prev.dist(pt) > 5.0)
                            .unwrap_or(true);
                        if moved {
                            self.last_motion_pt = Some(pt);
                            self.last_motion_ms = t_ms;
                        } else if (t_ms - self.last_motion_ms) >= 350.0 {
                            self.hold_to_snap_ready = true;
                        }
                    } else {
                        self.hold_to_snap_ready = true;
                    }
                }
            }
            self.in_grace_dropout = false;
            self.hud_mode = DrawingHudMode::Drawing;
            return DrawingStepResult {
                hud_mode: self.hud_mode,
                action: DrawingFsmAction::AppendPoint,
                cooldown_remaining_ms: 0.0,
                undo_cooldown_remaining_ms: undo_rem,
                cancel_hold_progress: cancel_progress,
                cancel_reason: "",
                in_grace_period: false,
                gap_bridged,
            };
        }

        // Not drawing -> check Schmitt Pinch Entry (`pinch_ratio < 0.28` held >= 3 frames)
        // or optional INDEX pointing draw entry
        let pinch_down = hand_present
            && cursor_board.is_some()
            && pinch_ratio.map(|r| r < PINCH_ENTER_THRESHOLD).unwrap_or(false)
            && !matches!(
                raw_pose,
                RightGesture::PalmEraser | RightGesture::FistClench | RightGesture::ThreeFingerUndo
            );
        let index_down = hand_present
            && cursor_board.is_some()
            && self.allow_index_point_draw
            && raw_pose == RightGesture::DrawStroke;
        if pinch_down || index_down {
            self.pinch_enter_count = self.pinch_enter_count.saturating_add(1);
            if self.pinch_enter_count >= PINCH_ENTER_MIN_FRAMES {
                self.pinch_enter_count = 0;
                self.draw_trigger_source = if pinch_down {
                    DrawTriggerSource::Pinch
                } else {
                    DrawTriggerSource::Index
                };
                self.index_release_streak = 0;
                self.index_release_since_ms = None;
                self.in_grace_dropout = false;
                self.last_drawing_seen_ms = t_ms;
                self.hud_mode = DrawingHudMode::Drawing;
                self.ring_buffer.clear();
                self.hold_to_snap_ready = !hold_to_snap_mode;
                if let Some(pt) = cursor_board {
                    self.ring_buffer.push(TimedBoardPoint {
                        pt,
                        t_ms,
                        interpolated: false,
                    });
                    self.last_motion_pt = Some(pt);
                    self.last_motion_ms = t_ms;
                }
                return DrawingStepResult {
                    hud_mode: self.hud_mode,
                    action: DrawingFsmAction::BeginStroke,
                    cooldown_remaining_ms: 0.0,
                    undo_cooldown_remaining_ms: undo_rem,
                    cancel_hold_progress: 0.0,
                    cancel_reason: "",
                    in_grace_period: false,
                    gap_bridged: false,
                };
            }
        } else {
            self.pinch_enter_count = 0;
        }

        if hand_present
            && raw_pose == RightGesture::PalmEraser
            && !can_cancel
            && t_ms >= self.eraser_suppress_until_ms
        {
            self.hud_mode = DrawingHudMode::PanErase;
            return DrawingStepResult {
                hud_mode: self.hud_mode,
                action: DrawingFsmAction::PalmErase,
                cooldown_remaining_ms: 0.0,
                undo_cooldown_remaining_ms: undo_rem,
                cancel_hold_progress: cancel_progress,
                cancel_reason: "",
                in_grace_period: false,
                gap_bridged: false,
            };
        }

        if left_pan_active {
            self.hud_mode = DrawingHudMode::PanErase;
            return DrawingStepResult {
                hud_mode: self.hud_mode,
                action: DrawingFsmAction::PanActive,
                cooldown_remaining_ms: 0.0,
                undo_cooldown_remaining_ms: undo_rem,
                cancel_hold_progress: cancel_progress,
                cancel_reason: "",
                in_grace_period: false,
                gap_bridged: false,
            };
        }

        self.hud_mode = DrawingHudMode::Hover;
        DrawingStepResult {
            hud_mode: self.hud_mode,
            action: DrawingFsmAction::None,
            cooldown_remaining_ms: 0.0,
            undo_cooldown_remaining_ms: undo_rem,
            cancel_hold_progress: cancel_progress,
            cancel_reason: "",
            in_grace_period: false,
            gap_bridged: false,
        }
    }
}

/// Slide / Scroll Navigation Swipe Detector matching `RustSwipeDetector`:
/// Excludes active drawing & action poses (`"INDEX"`, `"PINCH"`, `"FIST"`, `"THREE_FINGERS"`,
/// `"QUESTION_HOLD"`) from both horizontal and vertical swipe triggers.
pub struct SwipeDetector {
    pub swipe_cooldown_sec: f64,
    pub swipe_min_dx: f64,
    pub swipe_min_vel: f64,
    pub swipe_window_sec: f64,
    pub vertical_cooldown_sec: f64,
    pub vertical_min_dy: f64,
    pub vertical_min_vel: f64,
    trail: VecDeque<(f64, f64, f64)>,
    last_trigger_ts: f64,
    last_vert_trigger_ts: f64,
}

impl Default for SwipeDetector {
    fn default() -> Self {
        Self::new(0.60, 0.16, 0.85, 0.28, 0.45, 0.14, 0.75)
    }
}

impl SwipeDetector {
    pub fn new(
        swipe_cooldown_sec: f64,
        swipe_min_dx: f64,
        swipe_min_vel: f64,
        swipe_window_sec: f64,
        vertical_cooldown_sec: f64,
        vertical_min_dy: f64,
        vertical_min_vel: f64,
    ) -> Self {
        Self {
            swipe_cooldown_sec: swipe_cooldown_sec.max(0.25),
            swipe_min_dx: swipe_min_dx.max(0.08),
            swipe_min_vel: swipe_min_vel.max(0.35),
            swipe_window_sec: swipe_window_sec.max(0.12),
            vertical_cooldown_sec: vertical_cooldown_sec.max(0.25),
            vertical_min_dy: vertical_min_dy.max(0.07),
            vertical_min_vel: vertical_min_vel.max(0.30),
            trail: VecDeque::with_capacity(24),
            last_trigger_ts: -1e9,
            last_vert_trigger_ts: -1e9,
        }
    }

    pub fn reset(&mut self) {
        self.trail.clear();
    }

    pub fn push_and_check_gesture(
        &mut self,
        x: f64,
        y: f64,
        now: f64,
        gesture: RightGesture,
    ) -> (Option<&'static str>, Option<&'static str>, f64) {
        let tag = match gesture {
            RightGesture::DrawStroke => "INDEX",
            RightGesture::PinchToolSelect => "PINCH",
            RightGesture::FistClench => "FIST",
            RightGesture::ThreeFingerUndo => "THREE_FINGERS",
            RightGesture::SelectBoxVShape => "QUESTION_HOLD",
            RightGesture::PalmEraser => "OPEN_PALM",
            RightGesture::HoverTwoFingers => "TWO_FINGERS",
            RightGesture::Hover => "HOVER",
            RightGesture::Idle | RightGesture::LaserPointer => "UNKNOWN",
        };
        self.push_and_check(x, y, now, tag)
    }

    pub fn push_and_check(
        &mut self,
        x: f64,
        y: f64,
        now: f64,
        pose_tag: &str,
    ) -> (Option<&'static str>, Option<&'static str>, f64) {
        let pose_up = pose_tag.to_ascii_uppercase();
        if matches!(
            pose_up.as_str(),
            "INDEX" | "PINCH" | "FIST" | "THREE_FINGERS" | "QUESTION_HOLD"
        ) {
            self.trail.clear();
            return (None, None, 0.0);
        }

        if self.trail.len() >= 24 {
            self.trail.pop_front();
        }
        self.trail.push_back((x, y, now));
        while let Some(&(_, _, ot)) = self.trail.front() {
            if now - ot > self.swipe_window_sec {
                self.trail.pop_front();
            } else {
                break;
            }
        }

        let cooldown_ok = (now - self.last_trigger_ts) >= self.swipe_cooldown_sec;
        let vert_ok = (now - self.last_vert_trigger_ts) >= self.vertical_cooldown_sec;
        let allow_nav =
            pose_up == "OPEN_PALM" || pose_up == "TWO_FINGERS" || pose_up == "HOVER";
        let allow_vert = allow_nav;

        if allow_nav && self.trail.len() >= 3 {
            for &(ox, oy, ot) in &self.trail {
                let dt = now - ot;
                if dt < 0.04 || dt > self.swipe_window_sec {
                    continue;
                }
                let dx = x - ox;
                let dy = y - oy;
                let vel_x = dx.abs() / dt;
                let vel_y = dy.abs() / dt;
                if cooldown_ok
                    && dx.abs() >= self.swipe_min_dx
                    && vel_x >= self.swipe_min_vel
                    && dx.abs() >= 1.8 * dy.abs()
                {
                    self.last_trigger_ts = now;
                    self.trail.clear();
                    return if dx < 0.0 {
                        (Some("SLIDE_NEXT"), Some("LEFT"), 0.0)
                    } else {
                        (Some("SLIDE_PREV"), Some("RIGHT"), 0.0)
                    };
                }
                if allow_vert
                    && vert_ok
                    && dy.abs() >= self.vertical_min_dy
                    && vel_y >= self.vertical_min_vel
                    && dy.abs() >= 1.8 * dx.abs()
                {
                    self.last_vert_trigger_ts = now;
                    self.trail.clear();
                    return if dy < 0.0 {
                        (Some("SCROLL_DOWN"), Some("UP"), 0.38)
                    } else {
                        (Some("SCROLL_UP"), Some("DOWN"), -0.38)
                    };
                }
            }
        }
        (None, None, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::hand_tracker::Handedness;

    #[test]
    fn test_distance_invariant_classification_across_scales() {
        for scale in [0.30_f32, 0.75, 1.0, 2.1] {
            let draw = HandLandmarks::from_pose_preset(
                Handedness::Right,
                0.5,
                0.5,
                scale,
                true,
                true,
                false,
                false,
                false,
            );
            assert_eq!(
                classify_right_hand_raw(&draw).0,
                RightGesture::DrawStroke,
                "Draw gesture must remain invariant at scale {scale}"
            );

            let hover = HandLandmarks::from_pose_preset(
                Handedness::Right,
                0.5,
                0.5,
                scale,
                false,
                true,
                true,
                false,
                false,
            );
            assert_eq!(
                classify_right_hand_raw(&hover).0,
                RightGesture::HoverTwoFingers,
                "Hover gesture must remain invariant at scale {scale}"
            );

            let erase = HandLandmarks::from_pose_preset(
                Handedness::Right,
                0.5,
                0.5,
                scale,
                false,
                true,
                true,
                true,
                true,
            );
            assert_eq!(
                classify_right_hand_raw(&erase).0,
                RightGesture::PalmEraser,
                "Eraser gesture must remain invariant at scale {scale}"
            );
        }
    }

    #[test]
    fn test_production_fsm_requires_hold_window_and_blocks_transient_glitches() {
        let mut fsm = GestureDebounceFsm::production();
        let draw_hand = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.7,
            0.5,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );

        // First 4 frames (<150ms & <6 frames) must NOT trigger DrawStroke prematurely
        for i in 1..=5 {
            let st = fsm.update_at(None, Some(&draw_hand), i as f64 * 0.030);
            assert_eq!(st.right_gesture, RightGesture::Idle, "Triggered too early at frame {i}");
        }

        // Frame 7 reaches 6 candidate repeats AND >=175ms elapsed -> confirmed transition!
        let s6 = fsm.update_at(None, Some(&draw_hand), 7.0 * 0.030);
        assert_eq!(s6.right_gesture, RightGesture::DrawStroke);
        assert_eq!(s6.right_event, RightTransitionEvent::BeganStroke);

        // Single-frame accidental eraser spike while drawing must be rejected
        let erase_spike = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.7,
            0.5,
            1.0,
            false,
            true,
            true,
            true,
            true,
        );
        let spike_state = fsm.update_at(None, Some(&erase_spike), 8.0 * 0.030);
        assert_eq!(spike_state.right_gesture, RightGesture::DrawStroke);
    }

    #[test]
    fn test_deadzone_ignores_stationary_micro_tremor() {
        let mut fsm = GestureDebounceFsm::new(2);
        let hand1 = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.500,
            0.500,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );
        let s1 = fsm.update_at(None, Some(&hand1), 0.1);
        let c1 = s1.right_cursor_norm.unwrap();

        // Micro tremor of 0.001 (below palm-scaled deadzone)
        let hand_tremor = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.501,
            0.501,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );
        let s2 = fsm.update_at(None, Some(&hand_tremor), 0.13);
        let c2 = s2.right_cursor_norm.unwrap();
        assert_eq!(c1, c2, "Micro tremor below deadzone must keep exact stationary cursor");

        // Larger intentional motion exceeds deadzone and updates cursor
        let hand_move = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.54,
            0.53,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );
        let s3 = fsm.update_at(None, Some(&hand_move), 0.16);
        let c3 = s3.right_cursor_norm.unwrap();
        assert_ne!(c1, c3, "Intentional motion above deadzone must move cursor");
    }

    #[test]
    fn test_rotation_invariant_tilted_hand_classification() {
        let mut draw_tilted = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.5,
            0.5,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );
        // Rotate entire 21-landmark skeleton by +40 degrees around (0.5, 0.5)
        let angle = 40.0_f32.to_radians();
        let (sin_a, cos_a) = angle.sin_cos();
        for lm in &mut draw_tilted.landmarks {
            let dx = lm.x - 0.5;
            let dy = lm.y - 0.5;
            lm.x = 0.5 + dx * cos_a - dy * sin_a;
            lm.y = 0.5 + dx * sin_a + dy * cos_a;
        }
        assert_eq!(
            classify_right_hand_raw(&draw_tilted).0,
            RightGesture::DrawStroke,
            "Rotated 40-deg Draw pose must still classify via joint dot-products"
        );
    }

    #[test]
    fn test_grace_period_150ms_survives_brief_dropout_then_releases() {
        let mut fsm = GestureDebounceFsm::production();
        let draw_hand = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.65,
            0.52,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );
        for i in 1..=7 {
            fsm.update_at(None, Some(&draw_hand), i as f64 * 0.030);
        }
        let locked = fsm.update_at(None, Some(&draw_hand), 0.240);
        assert_eq!(locked.right_gesture, RightGesture::DrawStroke);

        // Brief 110ms tracking dropout (< 150ms grace period) must preserve DrawStroke
        let dropout = fsm.update_at(None, None, 0.350);
        assert_eq!(dropout.right_gesture, RightGesture::DrawStroke);
        assert!(dropout.in_grace_period);
        assert!(!dropout.no_hand_idle);

        // Once > 150ms passes cleanly without hand + idle hold finishes, release cleanly to Idle
        let mut t = 0.420;
        let mut released = dropout;
        for _ in 0..8 {
            released = fsm.update_at(None, None, t);
            t += 0.035;
        }
        assert_eq!(released.right_gesture, RightGesture::Idle);
    }

    #[test]
    fn test_3d_depth_tilted_hand_gestures_remain_invariant() {
        let mut pitched = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.5,
            0.5,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );
        // Pitch hand 45 degrees toward camera around X axis (foreshortens Y while expanding Z)
        let pitch = 45.0_f32.to_radians();
        let (sin_p, cos_p) = pitch.sin_cos();
        for lm in &mut pitched.landmarks {
            let dy = lm.y - 0.5;
            let dz = lm.z;
            lm.y = 0.5 + dy * cos_p - dz * sin_p;
            lm.z = dy * sin_p + dz * cos_p;
        }
        assert_eq!(
            classify_right_hand_raw(&pitched).0,
            RightGesture::DrawStroke,
            "3D Z-aware dot products must classify Draw pose even when pitched 45 deg in depth"
        );
    }

    #[test]
    fn test_180_deg_inverted_hand_and_pinch_ratio_3d_vectors() {
        let mut inverted = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.5,
            0.5,
            1.0,
            true,
            true,
            false,
            false,
            false,
        );
        // Invert hand 180 degrees upside-down (where naive Y-coordinate checks fail)
        for lm in &mut inverted.landmarks {
            lm.x = 1.0 - lm.x;
            lm.y = 1.0 - lm.y;
        }
        assert_eq!(
            classify_right_hand_raw(&inverted).0,
            RightGesture::DrawStroke,
            "180-deg inverted hand must still classify as DrawStroke via 3D arccos joint angles"
        );

        let open_hand = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.5,
            0.5,
            1.0,
            false,
            true,
            true,
            true,
            true,
        );
        let palm_s = compute_palm_scale(&open_hand.landmarks);
        assert!(is_thumb_extended_hysteresis(&open_hand.landmarks, palm_s, false));
        assert!(compute_pinch_ratio(&open_hand.landmarks) > 0.45);

        // "OK" Pinch Click pose (thumb-index pinched while middle/ring/pinky are relaxed/open)
        let mut ok_pinch = HandLandmarks::from_pose_preset(
            Handedness::Right,
            0.5,
            0.5,
            1.0,
            true,
            false,
            true,
            true,
            true,
        );
        assert_eq!(
            classify_right_hand_raw(&ok_pinch).0,
            RightGesture::PinchToolSelect,
            "OK-style thumb-index pinch must classify as PinchToolSelect"
        );

        // Zigzag / hooked index finger must be rejected by true 3D joint angle check
        ok_pinch.landmarks[6].x += 0.08;
        ok_pinch.landmarks[7].x -= 0.08;
        assert!(
            !is_finger_extended(&ok_pinch.landmarks, INDEX_MCP, INDEX_PIP, INDEX_TIP),
            "Zigzag hooked finger must not pass 3D bone joint angle check"
        );
    }

    #[test]
    fn test_4tier_schmitt_trigger_tail_trim_cancel_and_cooldowns() {
        let mut ctrl = DrawingController4Tier::new();
        // 1. Schmitt trigger requires >= 3 frames below 0.28 to start drawing
        for frame in 0..2 {
            let res = ctrl.step(
                frame as f64 * 16.0,
                true,
                Some(Point2D { x: 100.0 + frame as f32 * 5.0, y: 200.0 }),
                Some(0.22),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
            assert_eq!(res.action, DrawingFsmAction::None);
            assert_eq!(res.hud_mode, DrawingHudMode::Hover);
        }
        let begin_res = ctrl.step(
            32.0,
            true,
            Some(Point2D { x: 115.0, y: 200.0 }),
            Some(0.22),
            RightGesture::DrawStroke,
            false,
            false,
            false,
            false,
        );
        assert_eq!(begin_res.action, DrawingFsmAction::BeginStroke);
        assert_eq!(begin_res.hud_mode, DrawingHudMode::Drawing);

        // 2. Hysteresis holds drawing in [0.28, 0.40]
        for (i, t) in [60.0_f64, 95.0, 130.0, 175.0, 210.0, 240.0].iter().enumerate() {
            let ratio = if i < 2 { 0.34 } else { 0.36 };
            let y_hook = if *t >= 170.0 { 200.0 - (*t as f32 - 170.0) } else { 200.0 };
            let r = ctrl.step(
                *t,
                true,
                Some(Point2D { x: 130.0 + i as f32 * 10.0, y: y_hook }),
                Some(ratio),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
            assert_eq!(r.action, DrawingFsmAction::AppendPoint);
            assert_eq!(r.hud_mode, DrawingHudMode::Drawing);
        }

        // 3. Releasing pinch (> 0.40) commits stroke with 105ms tail trim removing hook points >= 170ms
        let commit_res = ctrl.step(
            275.0,
            true,
            Some(Point2D { x: 220.0, y: 80.0 }),
            Some(0.48),
            RightGesture::HoverTwoFingers,
            false,
            false,
            false,
            false,
        );
        assert_eq!(commit_res.hud_mode, DrawingHudMode::Hover);
        match commit_res.action {
            DrawingFsmAction::CommitStrokeTrimmed(trimmed) => {
                assert!(!trimmed.is_empty());
                for pt in &trimmed {
                    assert!(
                        (pt.y - 200.0).abs() < 1e-3,
                        "Tail points from last 105ms must be trimmed, got {:?}",
                        pt
                    );
                }
            }
            other => panic!("Expected CommitStrokeTrimmed, got {other:?}"),
        }

        // 4. Cancel gesture (OpenPalm held >= 150ms) cancels active stroke + activates 300ms pen lock
        let mut ctrl2 = DrawingController4Tier::new();
        for i in 0..3 {
            ctrl2.step(
                i as f64 * 20.0,
                true,
                Some(Point2D { x: 50.0 + i as f32 * 4.0, y: 50.0 }),
                Some(0.21),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
        }
        let early_palm = ctrl2.step(
            100.0,
            true,
            Some(Point2D { x: 80.0, y: 50.0 }),
            Some(0.65),
            RightGesture::PalmEraser,
            false,
            false,
            false,
            false,
        );
        assert_ne!(early_palm.action, DrawingFsmAction::CancelStrokeDiscard);
        let cancel_res = ctrl2.step(
            265.0,
            true,
            Some(Point2D { x: 80.0, y: 50.0 }),
            Some(0.65),
            RightGesture::PalmEraser,
            false,
            false,
            false,
            false,
        );
        assert_eq!(cancel_res.action, DrawingFsmAction::CancelStrokeDiscard);
        assert_eq!(cancel_res.hud_mode, DrawingHudMode::LockedCooldown);
        assert!(cancel_res.cooldown_remaining_ms > 290.0);

        // 5. During 300ms pen lock, even pinching <0.28 for multiple frames stays LockedCooldown
        for dt in [300.0_f64, 340.0, 380.0, 420.0] {
            let blocked = ctrl2.step(
                dt,
                true,
                Some(Point2D { x: 100.0, y: 100.0 }),
                Some(0.18),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
            assert_eq!(blocked.hud_mode, DrawingHudMode::LockedCooldown);
            assert_ne!(blocked.action, DrawingFsmAction::BeginStroke);
        }

        // 6. After 300ms lock expires, pinching can enter drawing normally
        for k in 0..3 {
            let dt = 600.0 + k as f64 * 20.0;
            let res = ctrl2.step(
                dt,
                true,
                Some(Point2D { x: 110.0 + k as f32 * 5.0, y: 110.0 }),
                Some(0.20),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
            if k == 2 {
                assert_eq!(res.action, DrawingFsmAction::BeginStroke);
            }
        }

        // 7. Esc immediate cancel activates 300ms lock & cancels active stroke
        let esc_res = ctrl2.step(
            700.0,
            true,
            Some(Point2D { x: 120.0, y: 110.0 }),
            Some(0.20),
            RightGesture::DrawStroke,
            false,
            true,
            false,
            false,
        );
        assert_eq!(esc_res.action, DrawingFsmAction::CancelStrokeDiscard);
        assert_eq!(esc_res.hud_mode, DrawingHudMode::LockedCooldown);
        assert!((esc_res.cooldown_remaining_ms - PEN_LOCK_COOLDOWN_MS as f32).abs() < 1e-3);

        // 8. 400ms Undo cooldown via UI / Ctrl+Z request after lock clears
        let u1 = ctrl2.step(
            1100.0,
            true,
            Some(Point2D { x: 120.0, y: 110.0 }),
            Some(0.50),
            RightGesture::HoverTwoFingers,
            false,
            false,
            true,
            false,
        );
        assert_eq!(u1.action, DrawingFsmAction::UndoWithCooldown);
        let u2 = ctrl2.step(
            1250.0,
            true,
            Some(Point2D { x: 120.0, y: 110.0 }),
            Some(0.50),
            RightGesture::HoverTwoFingers,
            false,
            false,
            true,
            false,
        );
        assert_ne!(u2.action, DrawingFsmAction::UndoWithCooldown);
        let u3 = ctrl2.step(
            1520.0,
            true,
            Some(Point2D { x: 120.0, y: 110.0 }),
            Some(0.50),
            RightGesture::HoverTwoFingers,
            false,
            false,
            true,
            false,
        );
        assert_eq!(u3.action, DrawingFsmAction::UndoWithCooldown);
    }

    #[test]
    fn test_drawing_fsm_grace_period_and_max_jump_guard() {
        let mut ctrl = DrawingController4Tier::new();
        for i in 0..3 {
            ctrl.step(
                i as f64 * 20.0,
                true,
                Some(Point2D::new(50.0 + i as f32 * 5.0, 100.0)),
                Some(0.20),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
        }
        assert_eq!(ctrl.hud_mode, DrawingHudMode::Drawing);

        // Brief occlusion (80ms <= 150ms Grace Period) must hold DRAWING & HoldGrace
        let grace = ctrl.step(
            120.0,
            false,
            None,
            None,
            RightGesture::Idle,
            false,
            false,
            false,
            false,
        );
        assert_eq!(grace.hud_mode, DrawingHudMode::Drawing);
        assert_eq!(grace.action, DrawingFsmAction::HoldGrace);
        assert!(grace.in_grace_period);

        // Tracking recovers 95px away (<= 260px max_jump): bridges gap cleanly
        let bridged = ctrl.step(
            150.0,
            true,
            Some(Point2D::new(155.0, 100.0)),
            Some(0.22),
            RightGesture::DrawStroke,
            false,
            false,
            false,
            false,
        );
        assert_eq!(bridged.hud_mode, DrawingHudMode::Drawing);
        assert_eq!(bridged.action, DrawingFsmAction::AppendPoint);
        assert!(bridged.gap_bridged);
        assert!(ctrl.ring_buffer.len() >= 10);

        // Huge jump (> 260px) splits stroke rather than drawing a stray line across screen
        let jump_split = ctrl.step(
            180.0,
            true,
            Some(Point2D::new(720.0, 500.0)),
            Some(0.20),
            RightGesture::DrawStroke,
            false,
            false,
            false,
            false,
        );
        assert_eq!(jump_split.hud_mode, DrawingHudMode::Hover);
        assert_eq!(jump_split.cancel_reason, "JUMP_GUARD");
    }

    #[test]
    fn test_finger_flexion_states_and_palm_normal_zero_div_safe() {
        let mut h_ext = HandLandmarks::from_pose_preset(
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
        let (st_idx, ang_idx) =
            classify_finger_flexion_3d(&h_ext.landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP);
        assert_eq!(st_idx, FingerFlexionState::Extended);
        assert!(ang_idx < 40.0);

        let (st_mid, ang_mid) = classify_finger_flexion_3d(
            &h_ext.landmarks,
            MIDDLE_MCP,
            MIDDLE_PIP,
            MIDDLE_DIP,
            MIDDLE_TIP,
        );
        assert_eq!(st_mid, FingerFlexionState::Curled);
        assert!(ang_mid >= 45.0);

        // Palm normal check with normal frontal pose
        let pn = compute_palm_normal_3d(&h_ext.landmarks, 0.20);
        assert!(pn.facing_camera);
        assert!(pn.facing_score > 0.20);

        // Zero-length degenerate landmarks must NEVER NaN or panic
        for lm in &mut h_ext.landmarks {
            *lm = Landmark3D::new(0.5, 0.5, 0.0);
        }
        let pn_zero = compute_palm_normal_3d(&h_ext.landmarks, 0.20);
        assert!(!pn_zero.facing_camera);
        assert!(pn_zero.facing_score.is_finite());
        let (_, ang_zero) =
            classify_finger_flexion_3d(&h_ext.landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP);
        assert!(ang_zero.is_finite());
    }

    #[test]
    fn test_index_release_hysteresis_and_swipe_pose_exclusions() {
        let mut ctrl = DrawingController4Tier::new();
        ctrl.set_allow_index_point_draw(true);

        // Enter via INDEX pose (unpinched, pinch_ratio = 0.65)
        for i in 0..3 {
            let r = ctrl.step(
                i as f64 * 20.0,
                true,
                Some(Point2D::new(100.0 + i as f32 * 8.0, 200.0)),
                Some(0.65),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
            if i == 2 {
                assert_eq!(r.action, DrawingFsmAction::BeginStroke);
            }
        }

        // 2 frames of HOVER / Idle flicker (< 3 frames and < 85ms) must NOT drop stroke
        for (k, pose) in [RightGesture::Hover, RightGesture::Idle].iter().enumerate() {
            let r = ctrl.step(
                60.0 + k as f64 * 20.0,
                true,
                Some(Point2D::new(130.0 + k as f32 * 5.0, 200.0)),
                Some(0.65),
                *pose,
                false,
                false,
                false,
                false,
            );
            assert_eq!(r.hud_mode, DrawingHudMode::Drawing);
            assert_eq!(r.action, DrawingFsmAction::AppendPoint);
        }

        // Recover INDEX resets flicker counter and continue drawing past 105ms tail-trim window
        for step in 0..8 {
            let t = 95.0 + step as f64 * 25.0;
            let recover = ctrl.step(
                t,
                true,
                Some(Point2D::new(145.0 + step as f32 * 8.0, 200.0)),
                Some(0.65),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
            assert_eq!(recover.action, DrawingFsmAction::AppendPoint);
        }

        // Explicit HoverTwoFingers commits immediately in 1 step
        let explicit_stop = ctrl.step(
            310.0,
            true,
            Some(Point2D::new(220.0, 200.0)),
            Some(0.65),
            RightGesture::HoverTwoFingers,
            false,
            false,
            false,
            false,
        );
        assert_eq!(explicit_stop.hud_mode, DrawingHudMode::Hover);
        assert!(matches!(explicit_stop.action, DrawingFsmAction::CommitStrokeTrimmed(_)));

        // Re-enter INDEX and verify >= 3 consecutive Hover flicker frames commit cleanly
        for i in 0..3 {
            let t = 400.0 + i as f64 * 20.0;
            let r = ctrl.step(
                t,
                true,
                Some(Point2D::new(100.0 + i as f32 * 8.0, 200.0)),
                Some(0.65),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
            if i == 2 {
                assert_eq!(r.action, DrawingFsmAction::BeginStroke);
            }
        }
        for step in 0..8 {
            let t = 460.0 + step as f64 * 25.0;
            ctrl.step(
                t,
                true,
                Some(Point2D::new(130.0 + step as f32 * 8.0, 200.0)),
                Some(0.65),
                RightGesture::DrawStroke,
                false,
                false,
                false,
                false,
            );
        }
        // Frame 1 and 2 of Hover flicker hold Drawing; Frame 3 commits
        let f1 = ctrl.step(660.0, true, Some(Point2D::new(210.0, 200.0)), Some(0.65), RightGesture::Hover, false, false, false, false);
        assert_eq!(f1.hud_mode, DrawingHudMode::Drawing);
        let f2 = ctrl.step(680.0, true, Some(Point2D::new(215.0, 200.0)), Some(0.65), RightGesture::Hover, false, false, false, false);
        assert_eq!(f2.hud_mode, DrawingHudMode::Drawing);
        let f3 = ctrl.step(700.0, true, Some(Point2D::new(220.0, 200.0)), Some(0.65), RightGesture::Hover, false, false, false, false);
        assert_eq!(f3.hud_mode, DrawingHudMode::Hover);
        assert!(matches!(f3.action, DrawingFsmAction::CommitStrokeTrimmed(_)));

        // SwipeDetector must ignore INDEX, PINCH, FIST, THREE_FINGERS, QUESTION_HOLD
        let mut swipe = SwipeDetector::default();
        for excluded in ["INDEX", "PINCH", "FIST", "THREE_FINGERS", "QUESTION_HOLD"] {
            swipe.reset();
            for step in 0..8 {
                let t = step as f64 * 0.025;
                let x = 0.85 - step as f64 * 0.09;
                let (h_ev, v_ev, _) = swipe.push_and_check(x, 0.5, t, excluded);
                assert!(h_ev.is_none() && v_ev.is_none(), "{excluded} falsely triggered swipe");
            }
        }
        // OPEN_PALM fast leftward swipe must still trigger SLIDE_NEXT
        swipe.reset();
        let mut triggered = None;
        for step in 0..8 {
            let t = 5.0 + step as f64 * 0.025;
            let x = 0.85 - step as f64 * 0.09;
            let (h_ev, _, _) = swipe.push_and_check(x, 0.5, t, "OPEN_PALM");
            if h_ev.is_some() {
                triggered = h_ev;
                break;
            }
        }
        assert_eq!(triggered, Some("SLIDE_NEXT"));
    }
}
