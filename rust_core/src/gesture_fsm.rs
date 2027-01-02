use crate::ffi_guard::catch_ffi_panic;
use crate::filters::{
    map_workspace_with_sensitivity_core, RustDualProfileOneEuro2D, RustKalmanVelocityPredictor2D,
    RustOneEuroFilter1D, RustOneEuroFilter3D,
};
use crate::stroke_engine::interpolate_bridge_points_core;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{HashMap, VecDeque};

const WRIST: usize = 0;
const THUMB_CMC: usize = 1;
const THUMB_MCP: usize = 2;
const THUMB_IP: usize = 3;
const THUMB_TIP: usize = 4;
const INDEX_MCP: usize = 5;
const INDEX_PIP: usize = 6;
const INDEX_DIP: usize = 7;
const INDEX_TIP: usize = 8;
const MIDDLE_MCP: usize = 9;
const MIDDLE_PIP: usize = 10;
const MIDDLE_DIP: usize = 11;
const MIDDLE_TIP: usize = 12;
const RING_MCP: usize = 13;
const RING_PIP: usize = 14;
const RING_DIP: usize = 15;
const RING_TIP: usize = 16;
const PINKY_MCP: usize = 17;
const PINKY_PIP: usize = 18;
const PINKY_DIP: usize = 19;
const PINKY_TIP: usize = 20;

#[inline]
pub fn pt3(lm: &[Vec<f64>], idx: usize) -> (f64, f64, f64) {
    let clean = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
    if let Some(p) = lm.get(idx) {
        let x = p.first().copied().map(|v| clean(v, 0.5)).unwrap_or(0.5);
        let y = p.get(1).copied().map(|v| clean(v, 0.5)).unwrap_or(0.5);
        let z = p.get(2).copied().map(|v| clean(v, 0.0)).unwrap_or(0.0);
        (x, y, z)
    } else {
        (0.5, 0.5, 0.0)
    }
}

#[inline]
pub fn vec3(a: (f64, f64, f64), b: (f64, f64, f64)) -> (f64, f64, f64) {
    (b.0 - a.0, b.1 - a.1, b.2 - a.2)
}

#[inline]
pub fn dist3(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    let dz = a.2 - b.2;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
pub fn dot3(u: (f64, f64, f64), v: (f64, f64, f64)) -> f64 {
    u.0 * v.0 + u.1 * v.1 + u.2 * v.2
}

#[inline]
pub fn norm3(u: (f64, f64, f64)) -> f64 {
    (u.0 * u.0 + u.1 * u.1 + u.2 * u.2).sqrt()
}

#[inline]
pub fn cross3(u: (f64, f64, f64), v: (f64, f64, f64)) -> (f64, f64, f64) {
    (
        u.1 * v.2 - u.2 * v.1,
        u.2 * v.0 - u.0 * v.2,
        u.0 * v.1 - u.1 * v.0,
    )
}

pub fn vec_angle_deg(u: (f64, f64, f64), v: (f64, f64, f64)) -> f64 {
    let nu = norm3(u);
    let nv = norm3(v);
    if nu < 1e-7 || nv < 1e-7 {
        return 0.0;
    }
    let c = (dot3(u, v) / (nu * nv)).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

#[pyfunction]
pub fn joint_angle_3d_deg(a: (f64, f64, f64), b: (f64, f64, f64), c: (f64, f64, f64)) -> f64 {
    vec_angle_deg(vec3(b, a), vec3(b, c))
}

#[pyfunction]
pub fn cosine_similarity_vec(a: Vec<f32>, b: Vec<f32>) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
        let av = a[i] as f64;
        let bv = b[i] as f64;
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-8 {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0) as f32
}

fn finger_angles_3d(
    lm: &[Vec<f64>],
    mcp: usize,
    pip: usize,
    dip: usize,
    tip: usize,
) -> (f64, f64, f64) {
    let p_mcp = pt3(lm, mcp);
    let p_pip = pt3(lm, pip);
    let p_dip = pt3(lm, dip);
    let p_tip = pt3(lm, tip);
    let u1 = vec3(p_mcp, p_pip);
    let u2 = vec3(p_pip, p_dip);
    let u3 = vec3(p_dip, p_tip);
    let u_ov = vec3(p_pip, p_tip);
    (
        vec_angle_deg(u1, u2),
        vec_angle_deg(u2, u3),
        vec_angle_deg(u1, u_ov),
    )
}

fn classify_finger_flexion(
    lm: &[Vec<f64>],
    palm_scale: f64,
    mcp: usize,
    pip: usize,
    dip: usize,
    tip: usize,
) -> (&'static str, f64) {
    let wrist = pt3(lm, WRIST);
    let (pip_ang, dip_ang, ov_ang) = finger_angles_3d(lm, mcp, pip, dip, tip);
    let r_pip = dist3(wrist, pt3(lm, pip)) / palm_scale;
    let r_tip = dist3(wrist, pt3(lm, tip)) / palm_scale;
    let radial_ratio = r_tip / r_pip.max(0.15);
    let eff = pip_ang.max(ov_ang * 0.92);
    let eff_r = (eff * 10.0).round() / 10.0;
    if pip_ang < 42.0
        && dip_ang < 48.0
        && ov_ang < 42.0
        && radial_ratio > 1.12
        && r_tip > 1.18
    {
        return ("EXTENDED", eff_r);
    }
    if eff < 80.0 && radial_ratio > 0.92 && r_tip > 0.95 {
        return ("HALF_BENT", eff_r);
    }
    ("CURLED", eff_r)
}

fn is_finger_ext(
    lm: &[Vec<f64>],
    palm_scale: f64,
    mcp: usize,
    pip: usize,
    dip: usize,
    tip: usize,
    was_ext: bool,
) -> bool {
    let wrist = pt3(lm, WRIST);
    let (pip_ang, dip_ang, ov_ang) = finger_angles_3d(lm, mcp, pip, dip, tip);
    let r_pip = dist3(wrist, pt3(lm, pip)) / palm_scale;
    let r_tip = dist3(wrist, pt3(lm, tip)) / palm_scale;
    let radial_ratio = r_tip / r_pip.max(0.15);
    if was_ext {
        pip_ang < 54.0 && dip_ang < 58.0 && ov_ang < 48.0 && radial_ratio > 1.05 && r_tip > 1.05
    } else {
        pip_ang < 42.0 && dip_ang < 46.0 && ov_ang < 36.0 && radial_ratio > 1.14 && r_tip > 1.22
    }
}

fn thumb_geom(lm: &[Vec<f64>], palm_scale: f64) -> (f64, f64, f64) {
    let wrist = pt3(lm, WRIST);
    let v_idx = vec3(wrist, pt3(lm, INDEX_MCP));
    let v_pinky = vec3(wrist, pt3(lm, PINKY_MCP));
    let palm_n = cross3(v_idx, v_pinky);
    let n_norm = norm3(palm_n);
    let v_thumb = vec3(pt3(lm, THUMB_MCP), pt3(lm, THUMB_TIP));
    let t_norm = norm3(v_thumb);
    let mut abd = vec_angle_deg(v_thumb, v_idx);
    if n_norm > 1e-7 && t_norm > 1e-7 {
        let sin_el = (dot3(v_thumb, palm_n).abs() / (t_norm * n_norm)).clamp(0.0, 1.0);
        abd = abd.max(sin_el.asin().to_degrees());
    }
    let ip_deg = vec_angle_deg(
        vec3(pt3(lm, THUMB_CMC), pt3(lm, THUMB_MCP)),
        vec3(pt3(lm, THUMB_IP), pt3(lm, THUMB_TIP)),
    );
    let spread = dist3(pt3(lm, THUMB_TIP), pt3(lm, INDEX_MCP)) / palm_scale;
    (abd, ip_deg, spread)
}

#[inline]
pub fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[inline]
fn map_workspace_default(x: f64, y: f64) -> (f64, f64) {
    map_workspace_with_sensitivity_core(x, y, 0.12, 0.88, 1.0, 0.5, 0.5)
}

/// Primary Hand / Teacher Lock priority selector:
/// Picks the hand with largest palm area / closest to camera inside the active teaching zone,
/// automatically ignoring background student hands further away from the camera.
pub fn select_primary_teacher_hand_core(
    hands: &[(f64, f64, f64, f64, f64)],
    zone: (f64, f64, f64, f64),
) -> Option<usize> {
    if hands.is_empty() {
        return None;
    }
    let (zx0, zy0, zx1, zy1) = zone;
    let zcx = 0.5 * (zx0 + zx1);
    let zcy = 0.5 * (zy0 + zy1);
    let mut best_idx = None;
    let mut best_score = f64::NEG_INFINITY;

    for (idx, &(min_x, min_y, max_x, max_y, conf)) in hands.iter().enumerate() {
        let bw = (max_x - min_x).max(0.0);
        let bh = (max_y - min_y).max(0.0);
        let area = bw * bh;
        if area <= 1e-6 || conf < 0.20 {
            continue;
        }
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let in_zone = cx >= zx0 && cx <= zx1 && cy >= zy0 && cy <= zy1;
        let zone_weight = if in_zone { 1.0 } else { 0.42 };
        let center_dist = (cx - zcx).hypot(cy - zcy);
        let proximity_bonus = (1.0 - center_dist * 0.45).clamp(0.5, 1.0);
        // Area dominates (closest to camera = largest palm in pixels), modulated by zone & confidence
        let rank_score = area.sqrt() * 2.2 * zone_weight * proximity_bonus * conf.clamp(0.3, 1.0);
        if rank_score > best_score {
            best_score = rank_score;
            best_idx = Some(idx);
        }
    }
    best_idx
}

#[pyfunction]
#[pyo3(signature = (hands, zone = (0.04, 0.04, 0.96, 0.96)))]
pub fn select_primary_teacher_hand_rs(
    hands: Vec<(f64, f64, f64, f64, f64)>,
    zone: (f64, f64, f64, f64),
) -> PyResult<Option<usize>> {
    catch_ffi_panic("select_primary_teacher_hand_rs", || {
        Ok(select_primary_teacher_hand_core(&hands, zone))
    })
}

#[pyfunction]
#[pyo3(signature = (
    lm,
    prev_fingers = None,
    was_pinched = false,
    pinch_enter_ratio = 0.28,
    pinch_exit_ratio = 0.42,
    handedness = "right",
    palm_facing_min_z = 0.20,
    apply_margin = false
))]
#[allow(clippy::too_many_arguments)]
pub fn classify_hand_3d_rs<'py>(
    py: Python<'py>,
    lm: Vec<Vec<f64>>,
    prev_fingers: Option<Vec<bool>>,
    was_pinched: bool,
    pinch_enter_ratio: f64,
    pinch_exit_ratio: f64,
    handedness: &str,
    palm_facing_min_z: f64,
    apply_margin: bool,
) -> PyResult<Bound<'py, PyDict>> {
    catch_ffi_panic("classify_hand_3d_rs", || {
        classify_hand_3d_inner(
            py,
            lm,
            prev_fingers,
            was_pinched,
            pinch_enter_ratio,
            pinch_exit_ratio,
            handedness,
            palm_facing_min_z,
            apply_margin,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn classify_hand_3d_inner<'py>(
    py: Python<'py>,
    lm: Vec<Vec<f64>>,
    prev_fingers: Option<Vec<bool>>,
    was_pinched: bool,
    pinch_enter_ratio: f64,
    pinch_exit_ratio: f64,
    handedness: &str,
    palm_facing_min_z: f64,
    apply_margin: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    if lm.len() < 21 || lm.iter().any(|p| p.len() < 2) {
        out.set_item("gesture", "IDLE")?;
        out.set_item("pose_tag", "IDLE")?;
        out.set_item("cursor_norm", (0.5_f64, 0.5_f64))?;
        out.set_item("raw_cursor_norm", (0.5_f64, 0.5_f64))?;
        out.set_item("pinch_ratio", 1.0_f64)?;
        out.set_item("palm_scale", 0.1_f64)?;
        out.set_item("fingers", vec![false; 5])?;
        out.set_item("finger_states", vec!["CURLED"; 5])?;
        out.set_item("finger_angles_deg", vec![0.0_f64; 5])?;
        out.set_item("palm_normal", (0.0_f64, 0.0_f64, 0.0_f64))?;
        out.set_item("palm_facing_score", 0.0_f64)?;
        out.set_item("palm_facing_ok", false)?;
        out.set_item("palm_orientation", "SIDE")?;
        return Ok(out);
    }

    let state: [bool; 5] = match prev_fingers {
        Some(ref pf) if pf.len() == 5 => [pf[0], pf[1], pf[2], pf[3], pf[4]],
        _ => [false; 5],
    };

    let wrist = pt3(&lm, WRIST);
    let mid_mcp = pt3(&lm, MIDDLE_MCP);
    let palm_scale = dist3(wrist, mid_mcp).max(1e-4);
    let (t_abd, t_ip, t_spread) = thumb_geom(&lm, palm_scale);

    let thumb_up = if state[0] {
        t_ip < 62.0 && t_spread > 0.36 && t_abd > 14.0
    } else {
        t_ip < 48.0 && t_spread > 0.45 && t_abd > 18.0
    };
    let idx_up = is_finger_ext(
        &lm, palm_scale, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, state[1],
    );
    let mid_up = is_finger_ext(
        &lm, palm_scale, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, state[2],
    );
    let ring_up = is_finger_ext(
        &lm, palm_scale, RING_MCP, RING_PIP, RING_DIP, RING_TIP, state[3],
    );
    let pinky_up = is_finger_ext(
        &lm, palm_scale, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, state[4],
    );

    let t_ang_r = (t_ip * 10.0).round() / 10.0;
    let t_state = if t_ip < 48.0 && t_spread > 0.45 && t_abd > 18.0 {
        "EXTENDED"
    } else if t_ip < 76.0 && t_spread > 0.30 {
        "HALF_BENT"
    } else {
        "CURLED"
    };
    let (i_state, i_ang) =
        classify_finger_flexion(&lm, palm_scale, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP);
    let (m_state, m_ang) =
        classify_finger_flexion(&lm, palm_scale, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP);
    let (r_state, r_ang) =
        classify_finger_flexion(&lm, palm_scale, RING_MCP, RING_PIP, RING_DIP, RING_TIP);
    let (p_state, p_ang) =
        classify_finger_flexion(&lm, palm_scale, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP);

    let thumb_tip = pt3(&lm, THUMB_TIP);
    let index_tip = pt3(&lm, INDEX_TIP);
    let mid_tip = pt3(&lm, MIDDLE_TIP);
    let pinky_tip = pt3(&lm, PINKY_TIP);

    let pinch_ratio = dist3(thumb_tip, index_tip) / palm_scale;
    let pinch_thresh = if was_pinched {
        pinch_exit_ratio
    } else {
        pinch_enter_ratio
    };
    let index_reach = dist3(wrist, index_tip) / palm_scale;
    let hand_span = palm_scale.max(dist3(thumb_tip, pinky_tip));

    let v_idx = vec3(wrist, pt3(&lm, INDEX_MCP));
    let v_pinky = vec3(wrist, pt3(&lm, PINKY_MCP));
    let cvec = cross3(v_idx, v_pinky);
    let cnorm = norm3(cvec);
    let _ = handedness;
    let (palm_normal, facing_score, facing_ok, orientation) = if cnorm < 1e-7 {
        ((0.0_f64, 0.0_f64, 0.0_f64), 0.0_f64, false, "SIDE")
    } else {
        let ux = cvec.0 / cnorm;
        let uy = cvec.1 / cnorm;
        let uz = cvec.2 / cnorm;
        let fs = uz.abs();
        let ori = if fs < (palm_facing_min_z * 0.7).max(0.08) {
            "SIDE"
        } else if fs >= palm_facing_min_z {
            "FRONT"
        } else {
            "ANGLED"
        };
        (
            (round4(ux), round4(uy), round4(uz)),
            round4(fs),
            fs >= palm_facing_min_z,
            ori,
        )
    };

    out.set_item("pinch_ratio", round4(pinch_ratio))?;
    out.set_item("palm_scale", round4(palm_scale))?;
    out.set_item("hand_span", round4(hand_span))?;
    out.set_item("fingers", vec![thumb_up, idx_up, mid_up, ring_up, pinky_up])?;
    out.set_item(
        "finger_states",
        vec![t_state, i_state, m_state, r_state, p_state],
    )?;
    out.set_item(
        "finger_angles_deg",
        vec![t_ang_r, i_ang, m_ang, r_ang, p_ang],
    )?;
    out.set_item("palm_normal", palm_normal)?;
    out.set_item("palm_facing_score", facing_score)?;
    out.set_item("palm_facing_ok", facing_ok)?;
    out.set_item("palm_orientation", orientation)?;

    let (gesture, pose_tag, raw_pt) = if idx_up && mid_up && ring_up && pinky_up && pinch_ratio > 0.38
    {
        ("ERASE", "OPEN_PALM", (mid_mcp.0, mid_mcp.1))
    } else if !idx_up && !mid_up && !ring_up && !pinky_up && index_reach < 1.15 {
        ("FIST", "FIST", (mid_mcp.0, mid_mcp.1))
    } else if pinch_ratio < pinch_thresh {
        let px = 0.5 * (thumb_tip.0 + index_tip.0);
        let py = 0.5 * (thumb_tip.1 + index_tip.1);
        ("CLICK", "PINCH", (px, py))
    } else if idx_up && mid_up && ring_up && !pinky_up && pinch_ratio > 0.40 {
        let cx = 0.5 * (index_tip.0 + mid_tip.0);
        let cy = 0.5 * (index_tip.1 + mid_tip.1);
        ("UNDO", "THREE_FINGERS", (cx, cy))
    } else if idx_up && mid_up && !ring_up {
        let cx = 0.5 * (index_tip.0 + mid_tip.0);
        let cy = 0.5 * (index_tip.1 + mid_tip.1);
        ("HOVER", "TWO_FINGERS", (cx, cy))
    } else if idx_up && !mid_up && !ring_up {
        ("DRAW", "INDEX", (index_tip.0, index_tip.1))
    } else if pinky_up && !idx_up && !mid_up && !ring_up && pinch_ratio > 0.40 {
        ("HOVER", "QUESTION_HOLD", (pinky_tip.0, pinky_tip.1))
    } else if !idx_up && !mid_up && !ring_up && !pinky_up {
        ("FIST", "FIST", (mid_mcp.0, mid_mcp.1))
    } else {
        ("HOVER", "HOVER", (index_tip.0, index_tip.1))
    };

    let raw_clamped = (raw_pt.0.clamp(0.0, 1.0), raw_pt.1.clamp(0.0, 1.0));
    let cursor = if apply_margin {
        map_workspace_default(raw_clamped.0, raw_clamped.1)
    } else {
        raw_clamped
    };

    out.set_item("gesture", gesture)?;
    out.set_item("pose_tag", pose_tag)?;
    out.set_item("raw_cursor_norm", raw_clamped)?;
    out.set_item("cursor_norm", cursor)?;
    Ok(out)
}

#[pyclass]
pub struct RustSwipeDetector {
    swipe_cooldown_sec: f64,
    swipe_min_dx: f64,
    swipe_min_vel: f64,
    swipe_window_sec: f64,
    vertical_cooldown_sec: f64,
    vertical_min_dy: f64,
    vertical_min_vel: f64,
    trail: VecDeque<(f64, f64, f64)>,
    last_trigger_ts: f64,
    last_vert_trigger_ts: f64,
}

impl RustSwipeDetector {
    pub fn new_inner(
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

    pub fn push_and_check_inner(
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

#[pymethods]
impl RustSwipeDetector {
    #[new]
    #[pyo3(signature = (
        swipe_cooldown_sec = 0.60,
        swipe_min_dx = 0.16,
        swipe_min_vel = 0.85,
        swipe_window_sec = 0.28,
        vertical_cooldown_sec = 0.45,
        vertical_min_dy = 0.14,
        vertical_min_vel = 0.75
    ))]
    fn new(
        swipe_cooldown_sec: f64,
        swipe_min_dx: f64,
        swipe_min_vel: f64,
        swipe_window_sec: f64,
        vertical_cooldown_sec: f64,
        vertical_min_dy: f64,
        vertical_min_vel: f64,
    ) -> Self {
        Self::new_inner(
            swipe_cooldown_sec,
            swipe_min_dx,
            swipe_min_vel,
            swipe_window_sec,
            vertical_cooldown_sec,
            vertical_min_dy,
            vertical_min_vel,
        )
    }

    fn reset(&mut self) {
        self.trail.clear();
    }

    fn push_and_check(
        &mut self,
        x: f64,
        y: f64,
        now: f64,
        pose_tag: &str,
    ) -> (Option<&'static str>, Option<&'static str>, f64) {
        self.push_and_check_inner(x, y, now, pose_tag)
    }
}

#[pyfunction]
#[pyo3(signature = (p_xy, s_xy, prev_pinch_dist = None, prev_pan_center = None))]
pub fn compute_dual_hand_kinematics_rs(
    p_xy: (f64, f64),
    s_xy: (f64, f64),
    prev_pinch_dist: Option<f64>,
    prev_pan_center: Option<(f64, f64)>,
) -> (f64, (f64, f64), f64, (f64, f64), (f64, f64)) {
    let dist = (p_xy.0 - s_xy.0).hypot(p_xy.1 - s_xy.1).max(0.03);
    let mid = (0.5 * (p_xy.0 + s_xy.0), 0.5 * (p_xy.1 + s_xy.1));
    let mut zf = 1.0_f64;
    if let Some(prev_d) = prev_pinch_dist {
        if (dist - prev_d).abs() > 0.005 {
            zf = (dist / prev_d.max(0.03)).clamp(0.85, 1.15);
        }
    }
    let mut dx = 0.0_f64;
    let mut dy = 0.0_f64;
    if let Some(prev_mid) = prev_pan_center {
        let rdx = mid.0 - prev_mid.0;
        let rdy = mid.1 - prev_mid.1;
        if rdx.hypot(rdy) > 0.003 {
            dx = rdx.clamp(-0.15, 0.15);
            dy = rdy.clamp(-0.15, 0.15);
        }
    }
    let zf_r = (zf * 10_000.0).round() / 10_000.0;
    let dx_r = (dx * 100_000.0).round() / 100_000.0;
    let dy_r = (dy * 100_000.0).round() / 100_000.0;
    (zf_r, mid, dist, (dx_r, dy_r), mid)
}

#[pyclass]
pub struct RustGestureStateMachine {
    min_hold_frames: usize,
    min_hold_sec: f64,
    grace_period_sec: f64,
    frame_w: usize,
    frame_h: usize,
    deadzone_px: f64,
    dpi_scale: f64,
    voting_window_size: usize,
    voting_min_votes: usize,
    pinch_enter_ratio: f64,
    pinch_exit_ratio: f64,
    palm_facing_min_z: f64,
    sensitivity: f64,
    margin_min: f64,
    margin_max: f64,
    use_workspace_margin: bool,
    enable_velocity_prediction: bool,
    cursor_filter: RustDualProfileOneEuro2D,
    thumb_tip_filter: RustOneEuroFilter3D,
    index_tip_filter: RustOneEuroFilter3D,
    pinch_filter: RustOneEuroFilter1D,
    kalman: RustKalmanVelocityPredictor2D,
    fsm_state: String,
    active_gesture: String,
    candidate_gesture: String,
    candidate_count: usize,
    candidate_since_sec: Option<f64>,
    last_seen_sec: Option<f64>,
    last_cursor: Option<(f64, f64)>,
    deadzone_cursor: Option<(f64, f64)>,
    prev_fingers: [bool; 5],
    vote_window: VecDeque<String>,
    raw_first_seen: HashMap<String, f64>,
}

#[pymethods]
impl RustGestureStateMachine {
    #[new]
    #[pyo3(signature = (
        min_hold_frames = 3,
        min_hold_sec = 0.135,
        grace_period_sec = 0.150,
        min_cutoff = 1.2,
        beta = 0.04,
        d_cutoff = 1.0,
        frame_w = 640,
        frame_h = 480,
        deadzone_px = 2.5,
        voting_window_size = 7,
        voting_min_votes = 3,
        pinch_enter_ratio = 0.28,
        pinch_exit_ratio = 0.42,
        palm_facing_min_z = 0.20,
        draw_min_cutoff = 1.5,
        draw_beta = 0.015,
        enable_velocity_prediction = false,
        use_workspace_margin = false,
        dpi_scale = 1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        min_hold_frames: usize,
        min_hold_sec: f64,
        grace_period_sec: f64,
        min_cutoff: f64,
        beta: f64,
        d_cutoff: f64,
        frame_w: usize,
        frame_h: usize,
        deadzone_px: f64,
        voting_window_size: usize,
        voting_min_votes: usize,
        pinch_enter_ratio: f64,
        pinch_exit_ratio: f64,
        palm_facing_min_z: f64,
        draw_min_cutoff: f64,
        draw_beta: f64,
        enable_velocity_prediction: bool,
        use_workspace_margin: bool,
        dpi_scale: f64,
    ) -> Self {
        let win = voting_window_size.max(3);
        Self {
            min_hold_frames: min_hold_frames.max(1),
            min_hold_sec: min_hold_sec.max(0.050),
            grace_period_sec: grace_period_sec.clamp(0.080, 0.400),
            frame_w: frame_w.max(1),
            frame_h: frame_h.max(1),
            deadzone_px: deadzone_px.max(0.0),
            dpi_scale: if dpi_scale.is_finite() && dpi_scale > 1e-3 {
                dpi_scale
            } else {
                1.0
            },
            voting_window_size: win,
            voting_min_votes: voting_min_votes.clamp(2, win),
            pinch_enter_ratio,
            pinch_exit_ratio,
            palm_facing_min_z,
            sensitivity: 1.0,
            margin_min: 0.0,
            margin_max: 1.0,
            use_workspace_margin,
            enable_velocity_prediction,
            cursor_filter: RustDualProfileOneEuro2D::new_inner(
                min_cutoff,
                beta,
                draw_min_cutoff,
                draw_beta,
                d_cutoff,
            ),
            thumb_tip_filter: RustOneEuroFilter3D::new_inner(min_cutoff, beta, d_cutoff),
            index_tip_filter: RustOneEuroFilter3D::new_inner(min_cutoff, beta, d_cutoff),
            pinch_filter: RustOneEuroFilter1D::new_inner(min_cutoff, beta, d_cutoff),
            kalman: RustKalmanVelocityPredictor2D::new_inner(0.04, 0.0015),
            fsm_state: "IDLE".to_string(),
            active_gesture: "IDLE".to_string(),
            candidate_gesture: "IDLE".to_string(),
            candidate_count: 0,
            candidate_since_sec: None,
            last_seen_sec: None,
            last_cursor: None,
            deadzone_cursor: None,
            prev_fingers: [false; 5],
            vote_window: VecDeque::with_capacity(win + 1),
            raw_first_seen: HashMap::new(),
        }
    }

    fn set_frame_size(&mut self, w: usize, h: usize) {
        self.frame_w = w.max(1);
        self.frame_h = h.max(1);
    }

    fn set_dpi_scale(&mut self, dpi_scale: f64) {
        if dpi_scale.is_finite() && dpi_scale > 1e-3 {
            self.dpi_scale = dpi_scale;
        }
    }

    fn set_velocity_prediction(&mut self, enabled: bool) {
        self.enable_velocity_prediction = enabled;
    }

    fn set_use_workspace_margin(&mut self, enabled: bool) {
        self.use_workspace_margin = enabled;
    }

    fn set_drawing_profile(&mut self, min_cutoff: f64, beta: f64, d_cutoff: f64) {
        self.cursor_filter
            .set_drawing_params_inner(min_cutoff, beta, d_cutoff);
    }

    fn set_one_euro_min_cutoff(&mut self, min_cutoff: f64) {
        if min_cutoff.is_finite() && min_cutoff > 0.0 {
            self.cursor_filter.pointer_min_cutoff = min_cutoff;
            self.cursor_filter.draw_min_cutoff = min_cutoff;
            self.cursor_filter.fx.min_cutoff = min_cutoff;
            self.cursor_filter.fy.min_cutoff = min_cutoff;
        }
    }

    fn set_sensitivity(&mut self, sensitivity: f64) {
        if sensitivity.is_finite() {
            self.sensitivity = sensitivity.clamp(0.6, 1.5);
        }
    }

    fn set_workspace_margin(&mut self, margin_min: f64, margin_max: f64) {
        if margin_min.is_finite() && margin_max.is_finite() && margin_max > margin_min + 0.2 {
            self.margin_min = margin_min.clamp(0.0, 0.35);
            self.margin_max = margin_max.clamp(0.65, 1.0);
        }
    }

    fn set_grace_period_sec(&mut self, grace_sec: f64) {
        if grace_sec.is_finite() {
            self.grace_period_sec = grace_sec.clamp(0.080, 0.400);
        }
    }

    fn reset(&mut self) {
        self.fsm_state = "IDLE".to_string();
        self.active_gesture = "IDLE".to_string();
        self.candidate_gesture = "IDLE".to_string();
        self.candidate_count = 0;
        self.candidate_since_sec = None;
        self.last_seen_sec = None;
        self.last_cursor = None;
        self.deadzone_cursor = None;
        self.prev_fingers = [false; 5];
        self.vote_window.clear();
        self.raw_first_seen.clear();
        self.cursor_filter.reset_inner();
        self.thumb_tip_filter.reset_inner();
        self.index_tip_filter.reset_inner();
        self.pinch_filter.reset_inner();
        self.kalman.reset_inner();
    }

    #[pyo3(signature = (landmarks, t_sec, handedness = "right"))]
    fn update<'py>(
        &mut self,
        py: Python<'py>,
        landmarks: Option<Vec<Vec<f64>>>,
        t_sec: f64,
        handedness: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        if let Some(mut lm) = landmarks {
            if lm.len() >= 21 && !lm.iter().any(|p| p.len() < 3) {
                self.last_seen_sec = Some(t_sec);
                let t_filt = self.thumb_tip_filter.filter_inner(
                    lm[THUMB_TIP][0],
                    lm[THUMB_TIP][1],
                    lm[THUMB_TIP][2],
                    t_sec,
                );
                let i_filt = self.index_tip_filter.filter_inner(
                    lm[INDEX_TIP][0],
                    lm[INDEX_TIP][1],
                    lm[INDEX_TIP][2],
                    t_sec,
                );
                lm[THUMB_TIP] = vec![t_filt.0, t_filt.1, t_filt.2];
                lm[INDEX_TIP] = vec![i_filt.0, i_filt.1, i_filt.2];

                let was_pinched = self.active_gesture == "CLICK";
                let palm_scale = dist3(pt3(&lm, WRIST), pt3(&lm, MIDDLE_MCP)).max(1e-4);
                let raw_pr = dist3(pt3(&lm, THUMB_TIP), pt3(&lm, INDEX_TIP)) / palm_scale;
                let smoothed_pr = self.pinch_filter.filter_inner(raw_pr, t_sec).clamp(0.01, 3.0);

                let cls = classify_hand_3d_rs(
                    py,
                    lm,
                    Some(self.prev_fingers.to_vec()),
                    was_pinched,
                    self.pinch_enter_ratio,
                    self.pinch_exit_ratio,
                    handedness,
                    self.palm_facing_min_z,
                    false,
                )?;

                let mut raw_gesture: String = match cls.get_item("gesture")? {
                    Some(v) => v.extract().unwrap_or_else(|_| "IDLE".to_string()),
                    None => "IDLE".to_string(),
                };
                let mut pose_tag: String = match cls.get_item("pose_tag")? {
                    Some(v) => v.extract().unwrap_or_else(|_| "IDLE".to_string()),
                    None => "IDLE".to_string(),
                };
                let orig_cursor: (f64, f64) = match cls.get_item("raw_cursor_norm")? {
                    Some(v) => v.extract().unwrap_or((0.5, 0.5)),
                    None => (0.5, 0.5),
                };
                let raw_cursor = if self.use_workspace_margin
                    || (self.sensitivity - 1.0).abs() > 1e-4
                {
                    let eff_min = if self.use_workspace_margin {
                        self.margin_min
                    } else {
                        0.0
                    };
                    let eff_max = if self.use_workspace_margin {
                        self.margin_max
                    } else {
                        1.0
                    };
                    map_workspace_with_sensitivity_core(
                        orig_cursor.0,
                        orig_cursor.1,
                        eff_min,
                        eff_max,
                        self.sensitivity,
                        0.5,
                        0.5,
                    )
                } else {
                    orig_cursor
                };

                let fingers: Vec<bool> = match cls.get_item("fingers")? {
                    Some(v) => v.extract().unwrap_or_default(),
                    None => Vec::new(),
                };
                if fingers.len() == 5 {
                    self.prev_fingers = [fingers[0], fingers[1], fingers[2], fingers[3], fingers[4]];
                }

                let pinch_thresh = if was_pinched {
                    self.pinch_exit_ratio
                } else {
                    self.pinch_enter_ratio
                };
                if smoothed_pr < pinch_thresh
                    && pose_tag != "OPEN_PALM"
                    && pose_tag != "FIST"
                    && pose_tag != "THREE_FINGERS"
                    && pose_tag != "QUESTION_HOLD"
                {
                    raw_gesture = "CLICK".to_string();
                    pose_tag = "PINCH".to_string();
                    cls.set_item("gesture", "CLICK")?;
                    cls.set_item("pose_tag", "PINCH")?;
                }
                cls.set_item("pinch_ratio", round4(smoothed_pr))?;

                if self.vote_window.len() >= self.voting_window_size {
                    self.vote_window.pop_front();
                }
                self.vote_window.push_back(raw_gesture.clone());
                if raw_gesture != self.active_gesture {
                    self.raw_first_seen.entry(raw_gesture.clone()).or_insert(t_sec);
                }

                let mut counts: HashMap<String, usize> = HashMap::new();
                for g in &self.vote_window {
                    *counts.entry(g.clone()).or_insert(0) += 1;
                }
                let mut voted_gesture = raw_gesture.clone();
                let mut voted_count = 0usize;
                for (k, &v) in &counts {
                    if v > voted_count || (v == voted_count && k == &raw_gesture) {
                        voted_count = v;
                        voted_gesture = k.clone();
                    }
                }

                let is_drawing_profile =
                    matches!(self.active_gesture.as_str(), "DRAW" | "CLICK");
                let filt_2d = self.cursor_filter.filter_inner(
                    raw_cursor.0,
                    raw_cursor.1,
                    t_sec,
                    is_drawing_profile,
                );
                let tracked_2d = if self.enable_velocity_prediction {
                    self.kalman.update_inner(filt_2d.0, filt_2d.1, t_sec)
                } else {
                    filt_2d
                };

                // Micro-jitter deadzone suppression normalized to 2.5px at current DPI
                let max_dim = (self.frame_w.max(self.frame_h) as f64).max(1.0);
                let px_thresh = self.deadzone_px / (max_dim * self.dpi_scale.max(0.5));
                let smoothed_cursor = match self.deadzone_cursor {
                    Some(prev) if (tracked_2d.0 - prev.0).hypot(tracked_2d.1 - prev.1) < px_thresh => {
                        prev
                    }
                    _ => {
                        self.deadzone_cursor = Some(tracked_2d);
                        tracked_2d
                    }
                };
                self.last_cursor = Some(smoothed_cursor);

                if voted_gesture == self.active_gesture {
                    self.candidate_gesture = voted_gesture.clone();
                    self.candidate_count = voted_count;
                    self.candidate_since_sec = None;
                    self.fsm_state = if self.active_gesture == "IDLE" {
                        "IDLE".to_string()
                    } else {
                        "ACTIVE".to_string()
                    };
                } else {
                    if voted_gesture == self.candidate_gesture {
                        self.candidate_count += 1;
                    } else {
                        self.candidate_gesture = voted_gesture.clone();
                        self.candidate_count = voted_count;
                        self.candidate_since_sec =
                            Some(*self.raw_first_seen.get(&voted_gesture).unwrap_or(&t_sec));
                    }
                    let since = *self
                        .raw_first_seen
                        .get(&voted_gesture)
                        .unwrap_or(&self.candidate_since_sec.unwrap_or(t_sec));
                    let elapsed = t_sec - since;
                    self.fsm_state = "CANDIDATE".to_string();
                    let frames_ok = if self.min_hold_frames <= self.voting_window_size {
                        voted_count >= self.min_hold_frames
                    } else {
                        self.candidate_count >= self.min_hold_frames
                    };
                    if voted_count >= self.voting_min_votes
                        && frames_ok
                        && elapsed >= self.min_hold_sec
                    {
                        self.active_gesture = voted_gesture.clone();
                        self.candidate_count = 0;
                        self.candidate_since_sec = None;
                        self.raw_first_seen.clear();
                        self.fsm_state = if voted_gesture == "IDLE" {
                            "IDLE".to_string()
                        } else {
                            "ACTIVE".to_string()
                        };
                    }
                }

                let counts_py = PyDict::new(py);
                for (k, v) in counts {
                    counts_py.set_item(k, v)?;
                }
                out.set_item("fsm_state", self.fsm_state.as_str())?;
                out.set_item("active_gesture", self.active_gesture.as_str())?;
                out.set_item("candidate_gesture", self.candidate_gesture.as_str())?;
                out.set_item("cursor_norm", smoothed_cursor)?;
                out.set_item("hold_frames", self.candidate_count)?;
                out.set_item("in_grace_period", false)?;
                out.set_item("kalman_predicted", false)?;
                out.set_item("voting_counts", counts_py)?;
                out.set_item("pinch_ratio", round4(smoothed_pr))?;
                out.set_item("pose_tag", pose_tag)?;
                out.set_item("classify_meta", cls)?;
                return Ok(out);
            }
        }

        // Occlusion Grace Period (150ms default): hold last real filtered position stationary
        // (zero velocity extrapolation / zero forward drift when velocity prediction is disabled).
        if let Some(last_seen) = self.last_seen_sec {
            if self.active_gesture != "IDLE" && (t_sec - last_seen) <= self.grace_period_sec {
                self.fsm_state = "GRACE_PERIOD".to_string();
                let (pred_cursor, used_kalman) = if self.enable_velocity_prediction {
                    let predicted = self.kalman.predict_dropout_inner(t_sec, 0.72);
                    (predicted.or(self.last_cursor), predicted.is_some())
                } else {
                    (self.last_cursor, false)
                };
                self.last_cursor = pred_cursor;
                let counts_py = PyDict::new(py);
                let mut counts: HashMap<String, usize> = HashMap::new();
                for g in &self.vote_window {
                    *counts.entry(g.clone()).or_insert(0) += 1;
                }
                for (k, v) in counts {
                    counts_py.set_item(k, v)?;
                }
                out.set_item("fsm_state", "GRACE_PERIOD")?;
                out.set_item("active_gesture", self.active_gesture.as_str())?;
                out.set_item("candidate_gesture", self.candidate_gesture.as_str())?;
                out.set_item("cursor_norm", pred_cursor)?;
                out.set_item("hold_frames", self.candidate_count)?;
                out.set_item("in_grace_period", true)?;
                out.set_item("kalman_predicted", used_kalman)?;
                out.set_item("voting_counts", counts_py)?;
                return Ok(out);
            }
        }

        self.reset();
        out.set_item("fsm_state", "IDLE")?;
        out.set_item("active_gesture", "IDLE")?;
        out.set_item("candidate_gesture", "IDLE")?;
        out.set_item("cursor_norm", py.None())?;
        out.set_item("hold_frames", 0usize)?;
        out.set_item("in_grace_period", false)?;
        out.set_item("kalman_predicted", false)?;
        out.set_item("voting_counts", PyDict::new(py))?;
        Ok(out)
    }
}

/// Pure-Rust Stroke Drawing FSM with Dual-Threshold Hysteresis, Occlusion Grace Period (180-250ms),
/// C1 Hermite Gap Bridging, and Global Heavy-Gesture Debounce (150-250ms).
#[derive(Clone, Debug, PartialEq)]
pub struct StrokeFsmStepOutput {
    pub hud_mode: String,
    pub action: String,
    pub cursor_xy: Option<(f64, f64)>,
    pub committed_points: Vec<(f64, f64)>,
    pub active_points: Vec<(f64, f64)>,
    pub in_grace_period: bool,
    pub gap_bridged: bool,
}

#[pyclass]
pub struct RustDrawingStrokeFsm {
    pub pinch_enter: f64,
    pub pinch_exit: f64,
    pub pinch_enter_frames: usize,
    pub hysteresis_ms: f64,
    pub grace_period_ms: f64,
    pub tail_trim_ms: f64,
    pub max_jump_px: f64,
    pub interp_step_px: f64,
    pub heavy_debounce_ms: f64,
    drawing: bool,
    pinch_streak: usize,
    pinch_since_ms: Option<f64>,
    last_drawing_ms: f64,
    in_grace: bool,
    buffer: Vec<(f64, f64, f64, bool)>,
    heavy_pose_cand: String,
    heavy_pose_since_ms: Option<f64>,
}

impl RustDrawingStrokeFsm {
    #[allow(clippy::too_many_arguments)]
    pub fn new_inner(
        pinch_enter: f64,
        pinch_exit: f64,
        pinch_enter_frames: usize,
        grace_period_ms: f64,
        tail_trim_ms: f64,
        max_jump_px: f64,
        interp_step_px: f64,
        heavy_debounce_ms: f64,
    ) -> Self {
        Self::new_inner_with_hysteresis(
            pinch_enter,
            pinch_exit,
            pinch_enter_frames,
            0.0,
            grace_period_ms,
            tail_trim_ms,
            max_jump_px,
            interp_step_px,
            heavy_debounce_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_inner_with_hysteresis(
        pinch_enter: f64,
        pinch_exit: f64,
        pinch_enter_frames: usize,
        hysteresis_ms: f64,
        grace_period_ms: f64,
        tail_trim_ms: f64,
        max_jump_px: f64,
        interp_step_px: f64,
        heavy_debounce_ms: f64,
    ) -> Self {
        Self {
            pinch_enter: pinch_enter.clamp(0.15, 0.55),
            pinch_exit: pinch_exit.clamp(pinch_enter + 0.08, 0.85),
            pinch_enter_frames: pinch_enter_frames.max(1),
            hysteresis_ms: if hysteresis_ms.is_finite() {
                hysteresis_ms.clamp(0.0, 250.0)
            } else {
                0.0
            },
            grace_period_ms: grace_period_ms.clamp(120.0, 320.0),
            tail_trim_ms: tail_trim_ms.clamp(60.0, 140.0),
            max_jump_px: max_jump_px.max(60.0),
            interp_step_px: interp_step_px.clamp(3.0, 24.0),
            heavy_debounce_ms: heavy_debounce_ms.clamp(150.0, 350.0),
            drawing: false,
            pinch_streak: 0,
            pinch_since_ms: None,
            last_drawing_ms: -1e9,
            in_grace: false,
            buffer: Vec::with_capacity(256),
            heavy_pose_cand: String::new(),
            heavy_pose_since_ms: None,
        }
    }

    pub fn reset_inner(&mut self) {
        self.drawing = false;
        self.pinch_streak = 0;
        self.pinch_since_ms = None;
        self.last_drawing_ms = -1e9;
        self.in_grace = false;
        self.buffer.clear();
        self.heavy_pose_cand.clear();
        self.heavy_pose_since_ms = None;
    }

    fn trim_and_take(&mut self) -> Vec<(f64, f64)> {
        let t_end = match self.buffer.last() {
            Some(last) => last.2,
            None => return Vec::new(),
        };
        let cutoff = t_end - self.tail_trim_ms;
        let mut trimmed = std::mem::take(&mut self.buffer);
        let mut removed_real = 0usize;
        while let Some(&last_pt) = trimmed.last() {
            if last_pt.2 <= cutoff {
                break;
            }
            if removed_real >= 6 && trimmed.len() >= 2 {
                break;
            }
            if let Some(popped) = trimmed.pop() {
                if !popped.3 {
                    removed_real += 1;
                }
            } else {
                break;
            }
        }
        if trimmed.len() < 2 {
            return Vec::new();
        }
        trimmed.into_iter().map(|(x, y, _, _)| (x, y)).collect()
    }

    pub fn step_inner(
        &mut self,
        t_ms: f64,
        hand_present: bool,
        cursor_xy: Option<(f64, f64)>,
        pinch_ratio: Option<f64>,
        pose_tag: &str,
    ) -> StrokeFsmStepOutput {
        let pose_up = pose_tag.to_ascii_uppercase();

        if self.drawing {
            // Brief occlusion dropout -> hold stroke alive up to grace_period_ms (180-250ms)
            if !hand_present || cursor_xy.is_none() {
                if (t_ms - self.last_drawing_ms) <= self.grace_period_ms {
                    self.in_grace = true;
                    let last = self.buffer.last().map(|p| (p.0, p.1));
                    return StrokeFsmStepOutput {
                        hud_mode: "DRAWING".to_string(),
                        action: "HOLD_GRACE".to_string(),
                        cursor_xy: last,
                        committed_points: Vec::new(),
                        active_points: self.buffer.iter().map(|p| (p.0, p.1)).collect(),
                        in_grace_period: true,
                        gap_bridged: false,
                    };
                }
                self.drawing = false;
                self.in_grace = false;
                let committed = self.trim_and_take();
                let act = if committed.len() >= 2 {
                    "COMMIT_STROKE"
                } else {
                    "CANCEL_STROKE"
                };
                return StrokeFsmStepOutput {
                    hud_mode: "HOVER".to_string(),
                    action: act.to_string(),
                    cursor_xy,
                    committed_points: committed,
                    active_points: Vec::new(),
                    in_grace_period: false,
                    gap_bridged: false,
                };
            }

            // Hysteresis release check: only stop drawing when pinch_ratio > pinch_exit
            if let Some(pr) = pinch_ratio {
                if pr > self.pinch_exit && pose_up != "INDEX" {
                    self.drawing = false;
                    self.in_grace = false;
                    let committed = self.trim_and_take();
                    let act = if committed.len() >= 2 {
                        "COMMIT_STROKE"
                    } else {
                        "CANCEL_STROKE"
                    };
                    return StrokeFsmStepOutput {
                        hud_mode: "HOVER".to_string(),
                        action: act.to_string(),
                        cursor_xy,
                        committed_points: committed,
                        active_points: Vec::new(),
                        in_grace_period: false,
                        gap_bridged: false,
                    };
                }
            }

            let pt = match cursor_xy {
                Some(p) if p.0.is_finite() && p.1.is_finite() => p,
                _ => {
                    self.drawing = false;
                    self.in_grace = false;
                    let committed = self.trim_and_take();
                    return StrokeFsmStepOutput {
                        hud_mode: "HOVER".to_string(),
                        action: if committed.len() >= 2 {
                            "COMMIT_STROKE".to_string()
                        } else {
                            "CANCEL_STROKE".to_string()
                        },
                        cursor_xy: None,
                        committed_points: committed,
                        active_points: Vec::new(),
                        in_grace_period: false,
                        gap_bridged: false,
                    };
                }
            };
            self.last_drawing_ms = t_ms;
            let was_in_grace = self.in_grace;
            self.in_grace = false;

            if let Some(&(lx, ly, lt, _)) = self.buffer.last() {
                let dist = (pt.0 - lx).hypot(pt.1 - ly);
                if dist > self.max_jump_px {
                    self.drawing = false;
                    let committed = self.trim_and_take();
                    return StrokeFsmStepOutput {
                        hud_mode: "HOVER".to_string(),
                        action: if committed.len() >= 2 {
                            "COMMIT_STROKE".to_string()
                        } else {
                            "CANCEL_STROKE".to_string()
                        },
                        cursor_xy: Some(pt),
                        committed_points: committed,
                        active_points: Vec::new(),
                        in_grace_period: false,
                        gap_bridged: false,
                    };
                }
                if dist > self.interp_step_px {
                    let p_before = if self.buffer.len() >= 2 {
                        let b = self.buffer[self.buffer.len() - 2];
                        Some((b.0, b.1))
                    } else {
                        None
                    };
                    let bridged =
                        interpolate_bridge_points_core(p_before, (lx, ly), pt, self.interp_step_px);
                    let n_b = bridged.len();
                    for (idx, (bx, by)) in bridged.into_iter().enumerate() {
                        let frac = ((idx + 1) as f64) / (n_b as f64);
                        let bt = lt + (t_ms - lt) * frac;
                        self.buffer.push((bx, by, bt, idx + 1 < n_b));
                    }
                    return StrokeFsmStepOutput {
                        hud_mode: "DRAWING".to_string(),
                        action: "APPEND_POINT".to_string(),
                        cursor_xy: Some(pt),
                        committed_points: Vec::new(),
                        active_points: self.buffer.iter().map(|p| (p.0, p.1)).collect(),
                        in_grace_period: false,
                        gap_bridged: was_in_grace || n_b > 1,
                    };
                }
            }
            self.buffer.push((pt.0, pt.1, t_ms, false));
            return StrokeFsmStepOutput {
                hud_mode: "DRAWING".to_string(),
                action: "APPEND_POINT".to_string(),
                cursor_xy: Some(pt),
                committed_points: Vec::new(),
                active_points: self.buffer.iter().map(|p| (p.0, p.1)).collect(),
                in_grace_period: false,
                gap_bridged: was_in_grace,
            };
        }

        // Not drawing -> check heavy gesture debounce (150-250ms) for RADIAL_MENU / CLEAR_BOARD / ERASE
        if hand_present && matches!(pose_up.as_str(), "RADIAL_MENU" | "CLEAR_BOARD" | "OPEN_PALM") {
            if self.heavy_pose_cand != pose_up {
                self.heavy_pose_cand = pose_up.clone();
                self.heavy_pose_since_ms = Some(t_ms);
            }
            let held = t_ms - self.heavy_pose_since_ms.unwrap_or(t_ms);
            if held >= self.heavy_debounce_ms {
                let act = match pose_up.as_str() {
                    "RADIAL_MENU" => "OPEN_RADIAL_MENU",
                    "CLEAR_BOARD" => "CLEAR_BOARD",
                    _ => "ERASE",
                };
                return StrokeFsmStepOutput {
                    hud_mode: "PAN_ERASE".to_string(),
                    action: act.to_string(),
                    cursor_xy,
                    committed_points: Vec::new(),
                    active_points: Vec::new(),
                    in_grace_period: false,
                    gap_bridged: false,
                };
            }
        } else {
            self.heavy_pose_cand.clear();
            self.heavy_pose_since_ms = None;
        }

        // Pinch hysteresis entry check (`pinch_ratio < pinch_enter` held >= pinch_enter_frames and >= hysteresis_ms)
        let pinch_intent = pinch_ratio.map(|pr| pr < self.pinch_enter).unwrap_or(false)
            && !matches!(pose_up.as_str(), "OPEN_PALM" | "FIST" | "THREE_FINGERS");
        if hand_present && pinch_intent {
            if let Some(pt) = cursor_xy.filter(|p| p.0.is_finite() && p.1.is_finite()) {
                if self.pinch_streak == 0 {
                    self.pinch_since_ms = Some(t_ms);
                }
                self.pinch_streak += 1;
                let held_ms = t_ms - self.pinch_since_ms.unwrap_or(t_ms);
                if self.pinch_streak >= self.pinch_enter_frames && held_ms >= self.hysteresis_ms {
                    self.pinch_streak = 0;
                    self.pinch_since_ms = None;
                    self.drawing = true;
                    self.in_grace = false;
                    self.last_drawing_ms = t_ms;
                    self.buffer.clear();
                    self.buffer.push((pt.0, pt.1, t_ms, false));
                    return StrokeFsmStepOutput {
                        hud_mode: "DRAWING".to_string(),
                        action: "BEGIN_STROKE".to_string(),
                        cursor_xy: Some(pt),
                        committed_points: Vec::new(),
                        active_points: vec![pt],
                        in_grace_period: false,
                        gap_bridged: false,
                    };
                }
                return StrokeFsmStepOutput {
                    hud_mode: "HOVER".to_string(),
                    action: "NONE".to_string(),
                    cursor_xy: Some(pt),
                    committed_points: Vec::new(),
                    active_points: Vec::new(),
                    in_grace_period: false,
                    gap_bridged: false,
                };
            }
            self.pinch_streak = 0;
            self.pinch_since_ms = None;
        } else {
            self.pinch_streak = 0;
            self.pinch_since_ms = None;
        }

        StrokeFsmStepOutput {
            hud_mode: "HOVER".to_string(),
            action: "NONE".to_string(),
            cursor_xy,
            committed_points: Vec::new(),
            active_points: Vec::new(),
            in_grace_period: false,
            gap_bridged: false,
        }
    }
}

#[pymethods]
impl RustDrawingStrokeFsm {
    #[new]
    #[pyo3(signature = (
        pinch_enter = 0.28,
        pinch_exit = 0.40,
        pinch_enter_frames = 3,
        grace_period_ms = 150.0,
        tail_trim_ms = 90.0,
        max_jump_px = 260.0,
        interp_step_px = 10.0,
        heavy_debounce_ms = 200.0,
        hysteresis_ms = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pinch_enter: f64,
        pinch_exit: f64,
        pinch_enter_frames: usize,
        grace_period_ms: f64,
        tail_trim_ms: f64,
        max_jump_px: f64,
        interp_step_px: f64,
        heavy_debounce_ms: f64,
        hysteresis_ms: f64,
    ) -> Self {
        Self::new_inner_with_hysteresis(
            pinch_enter,
            pinch_exit,
            pinch_enter_frames,
            hysteresis_ms,
            grace_period_ms,
            tail_trim_ms,
            max_jump_px,
            interp_step_px,
            heavy_debounce_ms,
        )
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    #[pyo3(signature = (t_ms, hand_present, cursor_xy, pinch_ratio, pose_tag = "HOVER"))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        t_ms: f64,
        hand_present: bool,
        cursor_xy: Option<(f64, f64)>,
        pinch_ratio: Option<f64>,
        pose_tag: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        catch_ffi_panic("RustDrawingStrokeFsm::step", || {
            let res = self.step_inner(t_ms, hand_present, cursor_xy, pinch_ratio, pose_tag);
            let d = PyDict::new(py);
            d.set_item("hud_mode", res.hud_mode)?;
            d.set_item("action", res.action)?;
            d.set_item("cursor_xy", res.cursor_xy)?;
            d.set_item("committed_points", res.committed_points)?;
            d.set_item("active_points", res.active_points)?;
            d.set_item("in_grace_period", res.in_grace_period)?;
            d.set_item("gap_bridged", res.gap_bridged)?;
            Ok(d)
        })
    }
}

#[pyclass]
pub struct RustDualHandStateMachine {
    prev_pinch_dist: Option<f64>,
    smoothed_dist: Option<f64>,
    prev_pan_center: Option<(f64, f64)>,
    prev_fist_pan_xy: Option<(f64, f64)>,
    fist_pan_until: f64,
    offhand_cand: String,
    offhand_cand_count: usize,
    last_offhand_cmd_ts: f64,
}

#[pymethods]
impl RustDualHandStateMachine {
    #[new]
    fn new() -> Self {
        Self {
            prev_pinch_dist: None,
            smoothed_dist: None,
            prev_pan_center: None,
            prev_fist_pan_xy: None,
            fist_pan_until: 0.0,
            offhand_cand: String::new(),
            offhand_cand_count: 0,
            last_offhand_cmd_ts: -1e9,
        }
    }

    fn reset(&mut self) {
        self.prev_pinch_dist = None;
        self.smoothed_dist = None;
        self.prev_pan_center = None;
        self.prev_fist_pan_xy = None;
        self.fist_pan_until = 0.0;
        self.offhand_cand.clear();
        self.offhand_cand_count = 0;
    }

    #[pyo3(signature = (p_pose, p_pr, p_xy, s_pose, s_pr, s_xy, now_sec))]
    #[allow(clippy::too_many_arguments)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        p_pose: &str,
        p_pr: f64,
        p_xy: (f64, f64),
        s_pose: &str,
        s_pr: f64,
        s_xy: (f64, f64),
        now_sec: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let p_up = p_pose.to_ascii_uppercase();
        let s_up = s_pose.to_ascii_uppercase();

        let both_pinch = (p_up == "PINCH" || p_pr < 0.33) && (s_up == "PINCH" || s_pr < 0.33);
        if both_pinch {
            self.prev_pan_center = None;
            self.prev_fist_pan_xy = None;
            self.offhand_cand.clear();
            self.offhand_cand_count = 0;

            let raw_dist = (p_xy.0 - s_xy.0).hypot(p_xy.1 - s_xy.1).max(0.03);
            let dist = match self.smoothed_dist {
                Some(sd) => 0.45 * sd + 0.55 * raw_dist,
                None => raw_dist,
            };
            self.smoothed_dist = Some(dist);
            let mid = (0.5 * (p_xy.0 + s_xy.0), 0.5 * (p_xy.1 + s_xy.1));
            let mut zf = 1.0_f64;
            if let Some(prev_d) = self.prev_pinch_dist {
                if (dist - prev_d).abs() > 0.004 {
                    zf = (dist / prev_d.max(0.03)).clamp(0.84, 1.18);
                }
            }
            self.prev_pinch_dist = Some(dist);

            out.set_item("two_hand_mode", "DUAL_PINCH_ZOOM")?;
            out.set_item("modifier_mode", "NONE")?;
            out.set_item("zoom_factor", round4(zf))?;
            out.set_item("zoom_center_norm", mid)?;
            out.set_item("pan_delta_norm", (0.0_f64, 0.0_f64))?;
            out.set_item("offhand_command", py.None())?;
            out.set_item("suppress_primary_drawing", true)?;
            out.set_item("status_label_vi", "2 Tay: Thu/Phóng bảng")?;
            return Ok(out);
        }
        self.prev_pinch_dist = None;
        self.smoothed_dist = None;

        if (p_up == "OPEN_PALM" && s_up == "OPEN_PALM") || (p_up == "FIST" && s_up == "FIST") {
            self.prev_fist_pan_xy = None;
            self.offhand_cand.clear();
            self.offhand_cand_count = 0;
            let mid = (0.5 * (p_xy.0 + s_xy.0), 0.5 * (p_xy.1 + s_xy.1));
            let mut dx = 0.0_f64;
            let mut dy = 0.0_f64;
            if let Some(prev_mid) = self.prev_pan_center {
                let rdx = mid.0 - prev_mid.0;
                let rdy = mid.1 - prev_mid.1;
                if rdx.hypot(rdy) > 0.0025 {
                    dx = rdx.clamp(-0.15, 0.15);
                    dy = rdy.clamp(-0.15, 0.15);
                }
            }
            self.prev_pan_center = Some(mid);
            let lbl = if p_up == "FIST" {
                "2 Tay: Kéo trượt bảng (2 Tay Nắm)"
            } else {
                "2 Tay: Kéo trượt bảng (2 Tay Xòe)"
            };
            out.set_item("two_hand_mode", "DUAL_PALM_PAN")?;
            out.set_item("modifier_mode", "NONE")?;
            out.set_item("zoom_factor", 1.0_f64)?;
            out.set_item("zoom_center_norm", py.None())?;
            out.set_item(
                "pan_delta_norm",
                (
                    (dx * 100_000.0).round() / 100_000.0,
                    (dy * 100_000.0).round() / 100_000.0,
                ),
            )?;
            out.set_item("offhand_command", py.None())?;
            out.set_item("suppress_primary_drawing", true)?;
            out.set_item("status_label_vi", lbl)?;
            return Ok(out);
        }
        self.prev_pan_center = None;

        let p_is_drawing = p_up == "PINCH" || p_pr < 0.34;
        if s_up == "FIST" && !p_is_drawing {
            if let Some(prev_xy) = self.prev_fist_pan_xy {
                let fdx = p_xy.0 - prev_xy.0;
                let fdy = p_xy.1 - prev_xy.1;
                let fstep = fdx.hypot(fdy);
                let is_moving =
                    fstep > 0.010 || (now_sec <= self.fist_pan_until && fstep > 0.002);
                if is_moving {
                    self.prev_fist_pan_xy = Some(p_xy);
                    self.fist_pan_until = now_sec + 0.28;
                    self.offhand_cand.clear();
                    self.offhand_cand_count = 0;
                    out.set_item("two_hand_mode", "DUAL_PALM_PAN")?;
                    out.set_item("modifier_mode", "NONE")?;
                    out.set_item("zoom_factor", 1.0_f64)?;
                    out.set_item("zoom_center_norm", py.None())?;
                    out.set_item(
                        "pan_delta_norm",
                        (
                            (fdx.clamp(-0.15, 0.15) * 100_000.0).round() / 100_000.0,
                            (fdy.clamp(-0.15, 0.15) * 100_000.0).round() / 100_000.0,
                        ),
                    )?;
                    out.set_item("offhand_command", py.None())?;
                    out.set_item("suppress_primary_drawing", true)?;
                    out.set_item("status_label_vi", "2 Tay: Kéo trượt bảng")?;
                    return Ok(out);
                }
            }
            self.prev_fist_pan_xy = Some(p_xy);
        } else {
            self.prev_fist_pan_xy = None;
            self.fist_pan_until = 0.0;
        }

        if p_is_drawing && (s_up == "FIST" || s_up == "TWO_FINGERS") {
            self.offhand_cand.clear();
            self.offhand_cand_count = 0;
            let (mod_str, lbl) = if s_up == "FIST" {
                ("LINE_LOCK", "2 Tay: Khóa Nét Thẳng")
            } else {
                ("SHAPE_LOCK", "2 Tay: Khóa Hình Học Chuẩn")
            };
            out.set_item("two_hand_mode", "MODIFIER_DRAW")?;
            out.set_item("modifier_mode", mod_str)?;
            out.set_item("zoom_factor", 1.0_f64)?;
            out.set_item("zoom_center_norm", py.None())?;
            out.set_item("pan_delta_norm", (0.0_f64, 0.0_f64))?;
            out.set_item("offhand_command", py.None())?;
            out.set_item("suppress_primary_drawing", false)?;
            out.set_item("status_label_vi", lbl)?;
            return Ok(out);
        }

        let mapped_cmd = match s_up.as_str() {
            "FIST" => Some("TOGGLE_PEN_ERASER"),
            "TWO_FINGERS" => Some("CYCLE_COLOR"),
            "THREE_FINGERS" => Some("UNDO"),
            "PINCH" => Some("SET_PEN"),
            _ => None,
        };
        let mut triggered_cmd: Option<&'static str> = None;
        if let Some(cmd) = mapped_cmd {
            if self.offhand_cand == cmd {
                self.offhand_cand_count += 1;
            } else {
                self.offhand_cand = cmd.to_string();
                self.offhand_cand_count = 1;
            }
            if self.offhand_cand_count >= 2 && (now_sec - self.last_offhand_cmd_ts) >= 0.70 {
                self.last_offhand_cmd_ts = now_sec;
                triggered_cmd = Some(cmd);
                self.offhand_cand_count = 0;
            }
        } else {
            self.offhand_cand.clear();
            self.offhand_cand_count = 0;
        }

        let mode_str = if triggered_cmd.is_some() {
            "OFFHAND_COMMAND"
        } else {
            "NONE"
        };
        let status = match triggered_cmd {
            Some(c) => format!("2 Tay: {}", c),
            None => "2 Tay sẵn sàng".to_string(),
        };
        out.set_item("two_hand_mode", mode_str)?;
        out.set_item("modifier_mode", "NONE")?;
        out.set_item("zoom_factor", 1.0_f64)?;
        out.set_item("zoom_center_norm", py.None())?;
        out.set_item("pan_delta_norm", (0.0_f64, 0.0_f64))?;
        out.set_item("offhand_command", triggered_cmd)?;
        out.set_item("suppress_primary_drawing", false)?;
        out.set_item("status_label_vi", status)?;
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
struct HandInteraction3DState {
    #[serde(default)]
    prev_mode: String,
    #[serde(default)]
    prev_mid: Option<(f64, f64, f64)>,
    #[serde(default)]
    prev_dist: Option<f64>,
    #[serde(default)]
    prev_angle_deg: Option<f64>,
    #[serde(default)]
    prev_single_xy: Option<(f64, f64)>,
    #[serde(default)]
    smoothed_dist: Option<f64>,
}

#[derive(Clone, Debug, serde::Serialize)]
struct HandInteraction3DOutput {
    mode: String,
    orbit_yaw_deg: f64,
    orbit_pitch_deg: f64,
    scale_factor: f64,
    pan_dx: f64,
    pan_dy: f64,
    ray_extend_delta: f64,
    neon_finger_pairs: Vec<((f64, f64, f64), (f64, f64, f64))>,
    next_state: HandInteraction3DState,
}

#[derive(Clone, Debug)]
struct SingleHand3DInfo {
    is_open_palm: bool,
    is_pinch: bool,
    is_fist: bool,
    is_index_only: bool,
    is_two_fingers: bool,
    center: (f64, f64, f64),
    pointer_xy: (f64, f64),
}

fn analyze_single_hand_3d(lm: &[Vec<f64>]) -> Option<SingleHand3DInfo> {
    if lm.len() < 21 || lm.iter().any(|p| p.len() < 2) {
        return None;
    }
    let wrist = pt3(lm, WRIST);
    let mid_mcp = pt3(lm, MIDDLE_MCP);
    let palm_scale = dist3(wrist, mid_mcp).max(1e-4);

    let idx_up = is_finger_ext(
        lm, palm_scale, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, false,
    );
    let mid_up = is_finger_ext(
        lm, palm_scale, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, false,
    );
    let ring_up = is_finger_ext(
        lm, palm_scale, RING_MCP, RING_PIP, RING_DIP, RING_TIP, false,
    );
    let pinky_up = is_finger_ext(
        lm, palm_scale, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, false,
    );

    let thumb_tip = pt3(lm, THUMB_TIP);
    let index_tip = pt3(lm, INDEX_TIP);
    let pinch_ratio = dist3(thumb_tip, index_tip) / palm_scale;

    let is_open_palm = idx_up && mid_up && ring_up && pinky_up && pinch_ratio > 0.36;
    let is_pinch = !is_open_palm && pinch_ratio < 0.35;
    let is_fist = !is_open_palm && !is_pinch && !idx_up && !mid_up && !ring_up && !pinky_up;
    let is_index_only = idx_up && !mid_up && !ring_up && !pinky_up && !is_pinch;
    let is_two_fingers = idx_up && mid_up && !ring_up && !pinky_up && !is_pinch;

    let pointer_xy = if is_pinch {
        (
            0.5 * (thumb_tip.0 + index_tip.0),
            0.5 * (thumb_tip.1 + index_tip.1),
        )
    } else if is_open_palm || is_fist {
        (mid_mcp.0, mid_mcp.1)
    } else {
        (index_tip.0, index_tip.1)
    };

    Some(SingleHand3DInfo {
        is_open_palm,
        is_pinch,
        is_fist,
        is_index_only,
        is_two_fingers,
        center: mid_mcp,
        pointer_xy,
    })
}

fn parse_prev_3d_state(prev_state_json: &str) -> HandInteraction3DState {
    let trimmed = prev_state_json.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return HandInteraction3DState::default();
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(inner) = val.get("next_state") {
            if let Ok(st) = serde_json::from_value::<HandInteraction3DState>(inner.clone()) {
                return st;
            }
        }
        if let Ok(st) = serde_json::from_value::<HandInteraction3DState>(val) {
            return st;
        }
    }
    HandInteraction3DState::default()
}

fn wrap_angle_delta_deg(delta: f64) -> f64 {
    let mut d = delta;
    while d > 180.0 {
        d -= 360.0;
    }
    while d < -180.0 {
        d += 360.0;
    }
    d
}

/// Core 3D single-hand & dual-hand interaction engine returning deterministic JSON:
/// Modes: `IDLE` | `SINGLE_POINTER` | `SINGLE_DRAW` | `SINGLE_ERASE` |
///        `TWO_HAND_ORBIT_3D` | `TWO_HAND_ZOOM_3D` | `TWO_HAND_EXTEND_EDGE` | `NEON_STRINGS`
pub fn compute_3d_hand_interaction_core(
    left_lm: Option<&[Vec<f64>]>,
    right_lm: Option<&[Vec<f64>]>,
    prev_state_json: &str,
    dt_sec: f64,
) -> String {
    let _dt = if dt_sec.is_finite() && dt_sec > 1e-4 {
        dt_sec.clamp(0.001, 0.25)
    } else {
        0.016
    };
    let prev = parse_prev_3d_state(prev_state_json);

    let left_info = left_lm.and_then(analyze_single_hand_3d);
    let right_info = right_lm.and_then(analyze_single_hand_3d);

    let mut orbit_yaw_deg = 0.0_f64;
    let mut orbit_pitch_deg = 0.0_f64;
    let mut scale_factor = 1.0_f64;
    let mut pan_dx = 0.0_f64;
    let mut pan_dy = 0.0_f64;
    let mut ray_extend_delta = 0.0_f64;
    let mut neon_finger_pairs: Vec<((f64, f64, f64), (f64, f64, f64))> = Vec::new();
    let mut next_state = HandInteraction3DState::default();

    let mode: &'static str = match (left_lm, left_info, right_lm, right_info) {
        (Some(llm), Some(li), Some(rlm), Some(ri)) => {
            // Extract all 5 fingertip pairs [4, 8, 12, 16, 20] whenever both hands are tracked
            const FINGERTIPS: [usize; 5] = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP];
            for &tip_idx in &FINGERTIPS {
                neon_finger_pairs.push((pt3(llm, tip_idx), pt3(rlm, tip_idx)));
            }

            let dx = ri.center.0 - li.center.0;
            let dy = ri.center.1 - li.center.1;
            let dz = ri.center.2 - li.center.2;
            let raw_dist = (dx * dx + dy * dy + 0.25 * dz * dz).sqrt().max(0.02);
            let dist = match prev.smoothed_dist {
                Some(sd) => 0.45 * sd + 0.55 * raw_dist,
                None => raw_dist,
            };
            let mid = (
                0.5 * (li.center.0 + ri.center.0),
                0.5 * (li.center.1 + ri.center.1),
                0.5 * (li.center.2 + ri.center.2),
            );
            let angle_deg = dy.atan2(dx).to_degrees();

            let m = if (li.is_pinch && ri.is_index_only)
                || (ri.is_pinch && li.is_index_only)
                || (li.is_index_only && ri.is_index_only)
            {
                if prev.prev_mode == "TWO_HAND_EXTEND_EDGE" {
                    if let Some(pd) = prev.prev_dist {
                        let d_ext = dist - pd;
                        if d_ext.abs() > 0.002 {
                            ray_extend_delta = d_ext.clamp(-0.35, 0.35);
                        }
                    }
                }
                "TWO_HAND_EXTEND_EDGE"
            } else if li.is_pinch && ri.is_pinch {
                if prev.prev_mode == "TWO_HAND_ZOOM_3D" {
                    if let Some(pd) = prev.prev_dist {
                        if (dist - pd).abs() > 0.002 {
                            scale_factor = (dist / pd.max(0.02)).clamp(0.75, 1.35);
                        }
                    }
                    if let Some(pm) = prev.prev_mid {
                        let mdx = mid.0 - pm.0;
                        let mdy = mid.1 - pm.1;
                        if mdx.hypot(mdy) > 0.002 {
                            pan_dx = mdx.clamp(-0.20, 0.20);
                            pan_dy = mdy.clamp(-0.20, 0.20);
                        }
                    }
                }
                "TWO_HAND_ZOOM_3D"
            } else if li.is_open_palm && ri.is_open_palm {
                if prev.prev_mode == "NEON_STRINGS" {
                    if let Some(pm) = prev.prev_mid {
                        let mdx = mid.0 - pm.0;
                        let mdy = mid.1 - pm.1;
                        if mdx.hypot(mdy) > 0.002 {
                            pan_dx = mdx.clamp(-0.18, 0.18);
                            pan_dy = mdy.clamp(-0.18, 0.18);
                        }
                    }
                }
                "NEON_STRINGS"
            } else {
                // Both fists, fist + open/pinch, two fingers, or mixed dual-hand -> 3D Orbit
                let _ = (li.is_fist, li.is_two_fingers, ri.is_fist, ri.is_two_fingers);
                if prev.prev_mode == "TWO_HAND_ORBIT_3D" {
                    if let Some(pm) = prev.prev_mid {
                        let mdx = mid.0 - pm.0;
                        let mdy = mid.1 - pm.1;
                        if mdx.abs() > 0.0015 {
                            orbit_yaw_deg = (mdx * 240.0).clamp(-35.0, 35.0);
                        }
                        if mdy.abs() > 0.0015 {
                            orbit_pitch_deg = (mdy * 200.0).clamp(-30.0, 30.0);
                        }
                    }
                    if let Some(pa) = prev.prev_angle_deg {
                        let da = wrap_angle_delta_deg(angle_deg - pa);
                        if da.abs() > 0.5 && orbit_yaw_deg.abs() < 1e-4 {
                            orbit_yaw_deg = (da * 0.65).clamp(-35.0, 35.0);
                        }
                    }
                }
                "TWO_HAND_ORBIT_3D"
            };

            next_state.prev_mode = m.to_string();
            next_state.prev_mid = Some(mid);
            next_state.prev_dist = Some(dist);
            next_state.smoothed_dist = Some(dist);
            next_state.prev_angle_deg = Some(angle_deg);
            next_state.prev_single_xy = None;
            m
        }
        (_, Some(single), _, None) | (_, None, _, Some(single)) => {
            let m = if single.is_open_palm {
                "SINGLE_ERASE"
            } else if single.is_pinch {
                "SINGLE_DRAW"
            } else {
                "SINGLE_POINTER"
            };
            if prev.prev_mode == m {
                if let Some(pxy) = prev.prev_single_xy {
                    let sdx = single.pointer_xy.0 - pxy.0;
                    let sdy = single.pointer_xy.1 - pxy.1;
                    if sdx.hypot(sdy) > 0.0015 {
                        pan_dx = sdx.clamp(-0.20, 0.20);
                        pan_dy = sdy.clamp(-0.20, 0.20);
                    }
                }
            }
            next_state.prev_mode = m.to_string();
            next_state.prev_single_xy = Some(single.pointer_xy);
            m
        }
        _ => {
            next_state.prev_mode = "IDLE".to_string();
            "IDLE"
        }
    };

    let out = HandInteraction3DOutput {
        mode: mode.to_string(),
        orbit_yaw_deg: round4(orbit_yaw_deg),
        orbit_pitch_deg: round4(orbit_pitch_deg),
        scale_factor: round4(scale_factor),
        pan_dx: round4(pan_dx),
        pan_dy: round4(pan_dy),
        ray_extend_delta: round4(ray_extend_delta),
        neon_finger_pairs,
        next_state,
    };
    serde_json::to_string(&out).unwrap_or_else(|_| {
        "{\"mode\":\"IDLE\",\"orbit_yaw_deg\":0.0,\"orbit_pitch_deg\":0.0,\"scale_factor\":1.0,\"pan_dx\":0.0,\"pan_dy\":0.0,\"ray_extend_delta\":0.0,\"neon_finger_pairs\":[],\"next_state\":{}}".to_string()
    })
}

#[pyfunction]
#[pyo3(signature = (left_lm = None, right_lm = None, prev_state_json = "{}", dt_sec = 0.016))]
pub fn compute_3d_hand_interaction_rs(
    left_lm: Option<Vec<Vec<f64>>>,
    right_lm: Option<Vec<Vec<f64>>>,
    prev_state_json: &str,
    dt_sec: f64,
) -> PyResult<String> {
    catch_ffi_panic("compute_3d_hand_interaction_rs", || {
        Ok(compute_3d_hand_interaction_core(
            left_lm.as_deref(),
            right_lm.as_deref(),
            prev_state_json,
            dt_sec,
        ))
    })
}
