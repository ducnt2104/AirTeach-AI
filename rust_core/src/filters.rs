use pyo3::prelude::*;

#[inline]
pub fn smoothing_factor(t_e: f64, cutoff: f64) -> f64 {
    let r = 2.0 * std::f64::consts::PI * cutoff * t_e;
    r / (r + 1.0)
}

#[inline]
pub fn exponential_smoothing(a: f64, x: f64, x_prev: f64) -> f64 {
    a * x + (1.0 - a) * x_prev
}

/// Map normalized camera coordinates into `[0.0, 1.0]` screen coordinates using a Safe Active Margin
/// `[margin_min..margin_max]` and a teacher-tunable Pointer Sensitivity (`0.6..=1.5`) centered on
/// `(center_x, center_y)`. Zero overshoot and natural 1:1 tracking inside the safe zone.
#[inline]
pub fn map_workspace_with_sensitivity_core(
    x: f64,
    y: f64,
    margin_min: f64,
    margin_max: f64,
    sensitivity: f64,
    center_x: f64,
    center_y: f64,
) -> (f64, f64) {
    let m_min = if margin_min.is_finite() {
        margin_min.clamp(0.0, 0.40)
    } else {
        0.12
    };
    let m_max = if margin_max.is_finite() {
        margin_max.clamp((m_min + 0.20).min(0.98), 1.0)
    } else {
        0.88
    };
    let span = (m_max - m_min).max(0.20);
    let sens = if sensitivity.is_finite() {
        sensitivity.clamp(0.6, 1.5)
    } else {
        1.0
    };
    let cx = if center_x.is_finite() {
        center_x.clamp(0.2, 0.8)
    } else {
        0.5
    };
    let cy = if center_y.is_finite() {
        center_y.clamp(0.2, 0.8)
    } else {
        0.5
    };

    let base_x = (x - m_min) / span;
    let base_y = (y - m_min) / span;
    let mapped_x = (cx + (base_x - cx) * sens).clamp(0.0, 1.0);
    let mapped_y = (cy + (base_y - cy) * sens).clamp(0.0, 1.0);
    (mapped_x, mapped_y)
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    margin_min = 0.12,
    margin_max = 0.88,
    sensitivity = 1.0,
    center_x = 0.5,
    center_y = 0.5
))]
pub fn map_workspace_with_sensitivity_rs(
    x: f64,
    y: f64,
    margin_min: f64,
    margin_max: f64,
    sensitivity: f64,
    center_x: f64,
    center_y: f64,
) -> (f64, f64) {
    map_workspace_with_sensitivity_core(
        x,
        y,
        margin_min,
        margin_max,
        sensitivity,
        center_x,
        center_y,
    )
}

#[pyclass]
pub struct RustOneEuroFilter1D {
    #[pyo3(get, set)]
    pub min_cutoff: f64,
    #[pyo3(get, set)]
    pub beta: f64,
    #[pyo3(get, set)]
    pub d_cutoff: f64,
    x_prev: Option<f64>,
    dx_prev: f64,
    t_prev: Option<f64>,
}

impl RustOneEuroFilter1D {
    pub fn new_inner(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            min_cutoff: if min_cutoff.is_finite() && min_cutoff > 0.0 {
                min_cutoff
            } else {
                1.35
            },
            beta: if beta.is_finite() && beta >= 0.0 {
                beta
            } else {
                0.015
            },
            d_cutoff: if d_cutoff.is_finite() && d_cutoff > 0.0 {
                d_cutoff
            } else {
                1.0
            },
            x_prev: None,
            dx_prev: 0.0,
            t_prev: None,
        }
    }

    pub fn reset_inner(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
        self.t_prev = None;
    }

    pub fn filter_inner(&mut self, x: f64, t_sec: f64) -> f64 {
        if !x.is_finite() || !t_sec.is_finite() {
            return self.x_prev.unwrap_or(0.0);
        }
        let (Some(xp), Some(tp)) = (self.x_prev, self.t_prev) else {
            self.x_prev = Some(x);
            self.t_prev = Some(t_sec);
            self.dx_prev = 0.0;
            return x;
        };
        let t_e = (t_sec - tp).max(1e-4);
        self.t_prev = Some(t_sec);
        let a_d = smoothing_factor(t_e, self.d_cutoff);
        let dx = (x - xp) / t_e;
        let dx_hat = exponential_smoothing(a_d, dx, self.dx_prev);
        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = smoothing_factor(t_e, cutoff);
        let x_hat = exponential_smoothing(a, x, xp);
        self.x_prev = Some(x_hat);
        self.dx_prev = dx_hat;
        x_hat
    }
}

#[pymethods]
impl RustOneEuroFilter1D {
    #[new]
    #[pyo3(signature = (min_cutoff = 1.35, beta = 0.015, d_cutoff = 1.0))]
    fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self::new_inner(min_cutoff, beta, d_cutoff)
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    fn filter(&mut self, x: f64, t_sec: f64) -> f64 {
        self.filter_inner(x, t_sec)
    }
}

#[pyclass]
pub struct RustOneEuroFilter2D {
    pub(crate) fx: RustOneEuroFilter1D,
    pub(crate) fy: RustOneEuroFilter1D,
}

impl RustOneEuroFilter2D {
    pub fn new_inner(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            fx: RustOneEuroFilter1D::new_inner(min_cutoff, beta, d_cutoff),
            fy: RustOneEuroFilter1D::new_inner(min_cutoff, beta, d_cutoff),
        }
    }

    pub fn reset_inner(&mut self) {
        self.fx.reset_inner();
        self.fy.reset_inner();
    }

    pub fn filter_inner(&mut self, x: f64, y: f64, t_sec: f64) -> (f64, f64) {
        (self.fx.filter_inner(x, t_sec), self.fy.filter_inner(y, t_sec))
    }
}

#[pymethods]
impl RustOneEuroFilter2D {
    #[new]
    #[pyo3(signature = (min_cutoff = 1.35, beta = 0.015, d_cutoff = 1.0))]
    fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self::new_inner(min_cutoff, beta, d_cutoff)
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    fn filter(&mut self, x: f64, y: f64, t_sec: f64) -> (f64, f64) {
        self.filter_inner(x, y, t_sec)
    }
}

#[pyclass]
pub struct RustOneEuroFilter3D {
    pub(crate) fx: RustOneEuroFilter1D,
    pub(crate) fy: RustOneEuroFilter1D,
    pub(crate) fz: RustOneEuroFilter1D,
}

impl RustOneEuroFilter3D {
    pub fn new_inner(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            fx: RustOneEuroFilter1D::new_inner(min_cutoff, beta, d_cutoff),
            fy: RustOneEuroFilter1D::new_inner(min_cutoff, beta, d_cutoff),
            fz: RustOneEuroFilter1D::new_inner(min_cutoff, beta, d_cutoff),
        }
    }

    pub fn reset_inner(&mut self) {
        self.fx.reset_inner();
        self.fy.reset_inner();
        self.fz.reset_inner();
    }

    pub fn filter_inner(&mut self, x: f64, y: f64, z: f64, t_sec: f64) -> (f64, f64, f64) {
        (
            self.fx.filter_inner(x, t_sec),
            self.fy.filter_inner(y, t_sec),
            self.fz.filter_inner(z, t_sec),
        )
    }
}

#[pymethods]
impl RustOneEuroFilter3D {
    #[new]
    #[pyo3(signature = (min_cutoff = 1.35, beta = 0.015, d_cutoff = 1.0))]
    fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self::new_inner(min_cutoff, beta, d_cutoff)
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    fn filter(&mut self, x: f64, y: f64, z: f64, t_sec: f64) -> (f64, f64, f64) {
        self.filter_inner(x, y, z, t_sec)
    }
}

/// Strictly Causal Dual-Profile One-Euro Filter (Zero Overshoot):
/// - Pointer Hover Mode: `min_cutoff = 1.2`, `beta = 0.04`, `d_cutoff = 1.0`
/// - Active Drawing Pen Mode: `min_cutoff = 1.5`, `beta = 0.015`, `d_cutoff = 1.0`
/// Switches filter profile seamlessly on pen-down / pen-up without resetting filter state
/// so there is zero step discontinuity and mathematically 0.0 forward overshoot.
#[pyclass]
pub struct RustDualProfileOneEuro2D {
    #[pyo3(get, set)]
    pub pointer_min_cutoff: f64,
    #[pyo3(get, set)]
    pub pointer_beta: f64,
    #[pyo3(get, set)]
    pub draw_min_cutoff: f64,
    #[pyo3(get, set)]
    pub draw_beta: f64,
    #[pyo3(get, set)]
    pub d_cutoff: f64,
    #[pyo3(get)]
    pub is_drawing: bool,
    pub(crate) fx: RustOneEuroFilter1D,
    pub(crate) fy: RustOneEuroFilter1D,
}

impl RustDualProfileOneEuro2D {
    pub fn new_inner(
        pointer_min_cutoff: f64,
        pointer_beta: f64,
        draw_min_cutoff: f64,
        draw_beta: f64,
        d_cutoff: f64,
    ) -> Self {
        let p_mc = if pointer_min_cutoff.is_finite() && pointer_min_cutoff > 0.0 {
            pointer_min_cutoff
        } else {
            1.2
        };
        let p_beta = if pointer_beta.is_finite() && pointer_beta >= 0.0 {
            pointer_beta
        } else {
            0.04
        };
        let d_mc = if draw_min_cutoff.is_finite() && draw_min_cutoff > 0.0 {
            draw_min_cutoff
        } else {
            1.5
        };
        let d_beta = if draw_beta.is_finite() && draw_beta >= 0.0 {
            draw_beta
        } else {
            0.015
        };
        let dc = if d_cutoff.is_finite() && d_cutoff > 0.0 {
            d_cutoff
        } else {
            1.0
        };
        Self {
            pointer_min_cutoff: p_mc,
            pointer_beta: p_beta,
            draw_min_cutoff: d_mc,
            draw_beta: d_beta,
            d_cutoff: dc,
            is_drawing: false,
            fx: RustOneEuroFilter1D::new_inner(p_mc, p_beta, dc),
            fy: RustOneEuroFilter1D::new_inner(p_mc, p_beta, dc),
        }
    }

    pub fn reset_inner(&mut self) {
        self.is_drawing = false;
        self.fx.reset_inner();
        self.fy.reset_inner();
    }

    pub fn set_pointer_params_inner(&mut self, min_cutoff: f64, beta: f64, d_cutoff: f64) {
        if min_cutoff.is_finite() && min_cutoff > 0.0 {
            self.pointer_min_cutoff = min_cutoff;
        }
        if beta.is_finite() && beta >= 0.0 {
            self.pointer_beta = beta;
        }
        if d_cutoff.is_finite() && d_cutoff > 0.0 {
            self.d_cutoff = d_cutoff;
        }
    }

    pub fn set_drawing_params_inner(&mut self, min_cutoff: f64, beta: f64, d_cutoff: f64) {
        if min_cutoff.is_finite() && min_cutoff > 0.0 {
            self.draw_min_cutoff = min_cutoff;
        }
        if beta.is_finite() && beta >= 0.0 {
            self.draw_beta = beta;
        }
        if d_cutoff.is_finite() && d_cutoff > 0.0 {
            self.d_cutoff = d_cutoff;
        }
    }

    pub fn filter_inner(&mut self, x: f64, y: f64, t_sec: f64, is_drawing: bool) -> (f64, f64) {
        self.is_drawing = is_drawing;
        let (mc, beta) = if is_drawing {
            (self.draw_min_cutoff, self.draw_beta)
        } else {
            (self.pointer_min_cutoff, self.pointer_beta)
        };
        self.fx.min_cutoff = mc;
        self.fx.beta = beta;
        self.fx.d_cutoff = self.d_cutoff;
        self.fy.min_cutoff = mc;
        self.fy.beta = beta;
        self.fy.d_cutoff = self.d_cutoff;
        (self.fx.filter_inner(x, t_sec), self.fy.filter_inner(y, t_sec))
    }
}

#[pymethods]
impl RustDualProfileOneEuro2D {
    #[new]
    #[pyo3(signature = (
        pointer_min_cutoff = 1.2,
        pointer_beta = 0.04,
        draw_min_cutoff = 1.5,
        draw_beta = 0.015,
        d_cutoff = 1.0
    ))]
    fn new(
        pointer_min_cutoff: f64,
        pointer_beta: f64,
        draw_min_cutoff: f64,
        draw_beta: f64,
        d_cutoff: f64,
    ) -> Self {
        Self::new_inner(
            pointer_min_cutoff,
            pointer_beta,
            draw_min_cutoff,
            draw_beta,
            d_cutoff,
        )
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    fn set_pointer_params(&mut self, min_cutoff: f64, beta: f64, d_cutoff: f64) {
        self.set_pointer_params_inner(min_cutoff, beta, d_cutoff);
    }

    fn set_drawing_params(&mut self, min_cutoff: f64, beta: f64, d_cutoff: f64) {
        self.set_drawing_params_inner(min_cutoff, beta, d_cutoff);
    }

    #[pyo3(signature = (x, y, t_sec, is_drawing = false))]
    fn filter(&mut self, x: f64, y: f64, t_sec: f64, is_drawing: bool) -> (f64, f64) {
        self.filter_inner(x, y, t_sec, is_drawing)
    }
}

/// Zero-Overshoot Velocity-Adaptive Damped One-Euro Tracker for 1:1 natural handwriting.
/// Eliminates forward overshoot completely (strictly causal convex blend between last state and
/// filtered measurement) while adapting damping smoothly to finger velocity so strokes neither
/// race ahead of the finger nor lag sluggishly behind it.
#[pyclass]
pub struct RustVelocityDampedTracker2D {
    filter: RustOneEuroFilter2D,
    #[pyo3(get, set)]
    pub deadzone_norm: f64,
    #[pyo3(get, set)]
    pub slow_damp: f64,
    #[pyo3(get, set)]
    pub fast_damp: f64,
    #[pyo3(get, set)]
    pub fast_speed_norm: f64,
    #[pyo3(get, set)]
    pub margin_min: f64,
    #[pyo3(get, set)]
    pub margin_max: f64,
    #[pyo3(get, set)]
    pub sensitivity: f64,
    last_out: Option<(f64, f64)>,
    last_t: Option<f64>,
    #[pyo3(get)]
    pub speed_norm: f64,
}

impl RustVelocityDampedTracker2D {
    pub fn new_inner(
        min_cutoff: f64,
        beta: f64,
        d_cutoff: f64,
        deadzone_norm: f64,
        slow_damp: f64,
        fast_damp: f64,
        fast_speed_norm: f64,
        margin_min: f64,
        margin_max: f64,
        sensitivity: f64,
    ) -> Self {
        Self {
            filter: RustOneEuroFilter2D::new_inner(min_cutoff, beta, d_cutoff),
            deadzone_norm: deadzone_norm.clamp(0.0, 0.02),
            slow_damp: slow_damp.clamp(0.35, 0.98),
            fast_damp: fast_damp.clamp(0.70, 1.0),
            fast_speed_norm: fast_speed_norm.clamp(0.05, 5.0),
            margin_min: margin_min.clamp(0.0, 0.35),
            margin_max: margin_max.clamp(0.65, 1.0),
            sensitivity: sensitivity.clamp(0.6, 1.5),
            last_out: None,
            last_t: None,
            speed_norm: 0.0,
        }
    }

    pub fn reset_inner(&mut self) {
        self.filter.reset_inner();
        self.last_out = None;
        self.last_t = None;
        self.speed_norm = 0.0;
    }

    pub fn update_inner(&mut self, raw_x: f64, raw_y: f64, t_sec: f64, apply_margin: bool) -> (f64, f64) {
        if !raw_x.is_finite() || !raw_y.is_finite() || !t_sec.is_finite() {
            return self.last_out.unwrap_or((0.5, 0.5));
        }
        let (mx, my) = if apply_margin {
            map_workspace_with_sensitivity_core(
                raw_x,
                raw_y,
                self.margin_min,
                self.margin_max,
                self.sensitivity,
                0.5,
                0.5,
            )
        } else {
            (raw_x.clamp(0.0, 1.0), raw_y.clamp(0.0, 1.0))
        };

        let (fx, fy) = self.filter.filter_inner(mx, my, t_sec);
        let (Some(prev), Some(tp)) = (self.last_out, self.last_t) else {
            let init = (fx.clamp(0.0, 1.0), fy.clamp(0.0, 1.0));
            self.last_out = Some(init);
            self.last_t = Some(t_sec);
            self.speed_norm = 0.0;
            return init;
        };

        let dt = (t_sec - tp).clamp(1e-3, 0.25);
        self.last_t = Some(t_sec);
        let dx = fx - prev.0;
        let dy = fy - prev.1;
        let dist = dx.hypot(dy);
        if dist < self.deadzone_norm {
            self.speed_norm *= 0.5;
            return prev;
        }

        let inst_speed = dist / dt;
        self.speed_norm = 0.45 * self.speed_norm + 0.55 * inst_speed;
        let blend_t = (self.speed_norm / self.fast_speed_norm).clamp(0.0, 1.0);
        // Velocity-adaptive damping gain in [slow_damp..fast_damp] <= 1.0 -> mathematically zero overshoot!
        let gain = (self.slow_damp + (self.fast_damp - self.slow_damp) * blend_t).clamp(0.35, 1.0);
        let nx = (prev.0 + gain * dx).clamp(0.0, 1.0);
        let ny = (prev.1 + gain * dy).clamp(0.0, 1.0);
        let out = (nx, ny);
        self.last_out = Some(out);
        out
    }
}

#[pymethods]
impl RustVelocityDampedTracker2D {
    #[new]
    #[pyo3(signature = (
        min_cutoff = 1.8,
        beta = 4.2,
        d_cutoff = 1.0,
        deadzone_norm = 0.0014,
        slow_damp = 0.62,
        fast_damp = 0.96,
        fast_speed_norm = 0.65,
        margin_min = 0.12,
        margin_max = 0.88,
        sensitivity = 1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        min_cutoff: f64,
        beta: f64,
        d_cutoff: f64,
        deadzone_norm: f64,
        slow_damp: f64,
        fast_damp: f64,
        fast_speed_norm: f64,
        margin_min: f64,
        margin_max: f64,
        sensitivity: f64,
    ) -> Self {
        Self::new_inner(
            min_cutoff,
            beta,
            d_cutoff,
            deadzone_norm,
            slow_damp,
            fast_damp,
            fast_speed_norm,
            margin_min,
            margin_max,
            sensitivity,
        )
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    #[pyo3(signature = (raw_x, raw_y, t_sec, apply_margin = false))]
    fn update(&mut self, raw_x: f64, raw_y: f64, t_sec: f64, apply_margin: bool) -> (f64, f64) {
        self.update_inner(raw_x, raw_y, t_sec, apply_margin)
    }
}

#[pyclass]
pub struct RustKinematic60HzExtrapolator {
    fx: RustOneEuroFilter1D,
    fy: RustOneEuroFilter1D,
    max_stale_sec: f64,
    #[pyo3(get, set)]
    pub precision_lock: bool,
    anchor_xy: Option<(f64, f64)>,
    anchor_t: f64,
    has_anchor: bool,
    #[pyo3(get)]
    pub velocity: (f64, f64),
    last_output: Option<(f64, f64)>,
    settle_start: Option<(f64, f64)>,
}

impl RustKinematic60HzExtrapolator {
    pub fn new_inner(min_cutoff: f64, beta: f64, d_cutoff: f64, max_stale_sec: f64) -> Self {
        let eff_cutoff = min_cutoff.max(8.0);
        Self {
            fx: RustOneEuroFilter1D::new_inner(eff_cutoff, beta, d_cutoff),
            fy: RustOneEuroFilter1D::new_inner(eff_cutoff, beta, d_cutoff),
            max_stale_sec: max_stale_sec.max(0.05),
            precision_lock: false,
            anchor_xy: None,
            anchor_t: 0.0,
            has_anchor: false,
            velocity: (0.0, 0.0),
            last_output: None,
            settle_start: None,
        }
    }

    pub fn reset_inner(&mut self) {
        self.fx.reset_inner();
        self.fy.reset_inner();
        self.anchor_xy = None;
        self.anchor_t = 0.0;
        self.has_anchor = false;
        self.velocity = (0.0, 0.0);
        self.last_output = None;
        self.settle_start = None;
    }

    pub fn ingest_vision_inner(
        &mut self,
        cursor_norm: Option<(f64, f64)>,
        t_sec: f64,
    ) -> Option<(f64, f64)> {
        let Some(pt) = cursor_norm else {
            self.reset_inner();
            return None;
        };
        if !pt.0.is_finite() || !pt.1.is_finite() || !t_sec.is_finite() {
            return self.last_output;
        }
        let cx = pt.0.clamp(0.0, 1.0);
        let cy = pt.1.clamp(0.0, 1.0);

        let mut stale_reset = true;
        if let Some(anc) = self.anchor_xy {
            if self.has_anchor {
                let dt = (t_sec - self.anchor_t).max(1e-3);
                if dt <= self.max_stale_sec.max(0.25) {
                    stale_reset = false;
                    let inst_vx = ((cx - anc.0) / dt).clamp(-3.5, 3.5);
                    let inst_vy = ((cy - anc.1) / dt).clamp(-3.5, 3.5);
                    self.velocity = (
                        0.55 * self.velocity.0 + 0.45 * inst_vx,
                        0.55 * self.velocity.1 + 0.45 * inst_vy,
                    );
                } else {
                    self.velocity = (0.0, 0.0);
                }
            }
        } else {
            self.velocity = (0.0, 0.0);
        }

        let latched = if !stale_reset {
            if let (Some(anc), Some(s0)) = (self.anchor_xy, self.settle_start) {
                let dt_prev = (t_sec - self.anchor_t).max(0.0);
                if dt_prev <= self.max_stale_sec {
                    let decay = (-55.0 * dt_prev).exp();
                    let cur = (
                        (anc.0 + (s0.0 - anc.0) * decay).clamp(0.0, 1.0),
                        (anc.1 + (s0.1 - anc.1) * decay).clamp(0.0, 1.0),
                    );
                    Some(cur)
                } else {
                    self.last_output.or(Some((cx, cy)))
                }
            } else {
                self.last_output.or(Some((cx, cy)))
            }
        } else {
            Some((cx, cy))
        };

        self.settle_start = latched;
        self.anchor_xy = Some((cx, cy));
        self.anchor_t = t_sec;
        self.has_anchor = true;
        self.last_output = latched;
        self.last_output
    }

    pub fn sample_60hz_inner(&mut self, t_sec: f64) -> (Option<(f64, f64)>, bool) {
        if !t_sec.is_finite() || !self.has_anchor {
            return (None, false);
        }
        let Some(anc) = self.anchor_xy else {
            return (None, false);
        };
        let elapsed = (t_sec - self.anchor_t).max(0.0);
        if elapsed > self.max_stale_sec {
            return (None, false);
        }
        if self.precision_lock {
            self.last_output = Some(anc);
            return (Some(anc), false);
        }
        // Causal zero-overshoot critically damped settle along `settle_start -> curr_anc`
        let start = self.settle_start.unwrap_or(anc);
        let decay = (-55.0 * elapsed).exp();
        let px = (anc.0 + (start.0 - anc.0) * decay).clamp(0.0, 1.0);
        let py = (anc.1 + (start.1 - anc.1) * decay).clamp(0.0, 1.0);
        self.last_output = Some((px, py));
        (self.last_output, true)
    }
}

#[pymethods]
impl RustKinematic60HzExtrapolator {
    #[new]
    #[pyo3(signature = (min_cutoff = 8.0, beta = 6.5, d_cutoff = 1.0, max_stale_sec = 0.16))]
    fn new(min_cutoff: f64, beta: f64, d_cutoff: f64, max_stale_sec: f64) -> Self {
        Self::new_inner(min_cutoff, beta, d_cutoff, max_stale_sec)
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    #[pyo3(signature = (cursor_norm = None, t_sec = 0.0))]
    fn ingest_vision(
        &mut self,
        cursor_norm: Option<(f64, f64)>,
        t_sec: f64,
    ) -> Option<(f64, f64)> {
        self.ingest_vision_inner(cursor_norm, t_sec)
    }

    fn sample_60hz(&mut self, t_sec: f64) -> (Option<(f64, f64)>, bool) {
        self.sample_60hz_inner(t_sec)
    }
}

#[pyclass]
pub struct RustKalmanVelocityPredictor2D {
    q: f64,
    r: f64,
    #[pyo3(get)]
    pub initialized: bool,
    #[pyo3(get)]
    pub x: f64,
    #[pyo3(get)]
    pub y: f64,
    #[pyo3(get)]
    pub vx: f64,
    #[pyo3(get)]
    pub vy: f64,
    p_pos: f64,
    p_vel: f64,
    last_t: Option<f64>,
    last_meas: Option<(f64, f64)>,
}

impl RustKalmanVelocityPredictor2D {
    pub fn new_inner(process_noise: f64, meas_noise: f64) -> Self {
        Self {
            q: process_noise,
            r: meas_noise,
            initialized: false,
            x: 0.5,
            y: 0.5,
            vx: 0.0,
            vy: 0.0,
            p_pos: 1.0,
            p_vel: 1.0,
            last_t: None,
            last_meas: None,
        }
    }

    pub fn reset_inner(&mut self) {
        self.initialized = false;
        self.vx = 0.0;
        self.vy = 0.0;
        self.p_pos = 1.0;
        self.p_vel = 1.0;
        self.last_t = None;
        self.last_meas = None;
    }

    pub fn update_inner(&mut self, meas_x: f64, meas_y: f64, t_sec: f64) -> (f64, f64) {
        if !meas_x.is_finite() || !meas_y.is_finite() || !t_sec.is_finite() {
            return if self.initialized {
                (self.x.clamp(0.0, 1.0), self.y.clamp(0.0, 1.0))
            } else {
                (0.5, 0.5)
            };
        }
        if !self.initialized || self.last_t.is_none() {
            self.initialized = true;
            self.x = meas_x;
            self.y = meas_y;
            self.vx = 0.0;
            self.vy = 0.0;
            self.p_pos = 0.02;
            self.p_vel = 0.1;
            self.last_t = Some(t_sec);
            self.last_meas = Some((meas_x, meas_y));
            return (meas_x, meas_y);
        }
        let prev_t = match self.last_t {
            Some(t) if t.is_finite() => t,
            _ => {
                self.last_t = Some(t_sec);
                self.last_meas = Some((meas_x, meas_y));
                return (meas_x.clamp(0.0, 1.0), meas_y.clamp(0.0, 1.0));
            }
        };
        let dt = (t_sec - prev_t).clamp(1e-3, 0.25);
        self.last_t = Some(t_sec);
        let (prev_mx, prev_my) = self.last_meas.unwrap_or((self.x, self.y));
        self.last_meas = Some((meas_x, meas_y));

        let px = self.x + self.vx * dt;
        let py = self.y + self.vy * dt;
        self.p_pos = self.p_pos + self.p_vel * (dt * dt) + self.q * dt;
        self.p_vel += self.q;

        // Zero forward overshoot on deceleration / corners, >=0.96 active measurement trust
        let prev_vx = self.vx;
        let prev_vy = self.vy;
        let raw_k = self.p_pos / (self.p_pos + self.r * 0.02).max(1e-9);
        let mut k_pos = raw_k.clamp(0.96, 1.0);
        if (px - meas_x) * prev_vx + (py - meas_y) * prev_vy > 0.0 {
            k_pos = 1.0;
        }
        self.x = px + k_pos * (meas_x - px);
        self.y = py + k_pos * (meas_y - py);
        let raw_vx = (meas_x - prev_mx) / dt;
        let raw_vy = (meas_y - prev_my) / dt;
        self.vx = (0.35 * self.vx + 0.65 * raw_vx).clamp(-2.5, 2.5);
        self.vy = (0.35 * self.vy + 0.65 * raw_vy).clamp(-2.5, 2.5);
        self.p_pos = ((1.0 - k_pos) * self.p_pos).max(1e-4);

        (self.x.clamp(0.0, 1.0), self.y.clamp(0.0, 1.0))
    }

    /// Heavily damped dropout hold preventing wild velocity overshoot when tracking drops briefly.
    pub fn predict_dropout_inner(&mut self, t_sec: f64, damping: f64) -> Option<(f64, f64)> {
        if !self.initialized {
            return None;
        }
        if !t_sec.is_finite() || !damping.is_finite() {
            return Some((self.x.clamp(0.0, 1.0), self.y.clamp(0.0, 1.0)));
        }
        let last_t = self.last_t?;
        let dt = (t_sec - last_t).clamp(0.0, 0.06);
        self.last_t = Some(t_sec);
        // Clamp per-step dropout drift to <= 0.006 normalized units to eliminate overshoot spikes
        let step_x = (self.vx * dt * 0.35).clamp(-0.006, 0.006);
        let step_y = (self.vy * dt * 0.35).clamp(-0.006, 0.006);
        self.x = (self.x + step_x).clamp(0.0, 1.0);
        self.y = (self.y + step_y).clamp(0.0, 1.0);
        let eff_damp = damping.clamp(0.0, 0.75);
        self.vx *= eff_damp;
        self.vy *= eff_damp;
        Some((self.x, self.y))
    }
}

#[pymethods]
impl RustKalmanVelocityPredictor2D {
    #[new]
    #[pyo3(signature = (process_noise = 0.04, meas_noise = 0.0015))]
    fn new(process_noise: f64, meas_noise: f64) -> Self {
        Self::new_inner(process_noise, meas_noise)
    }

    fn reset(&mut self) {
        self.reset_inner();
    }

    fn update(&mut self, meas_x: f64, meas_y: f64, t_sec: f64) -> (f64, f64) {
        self.update_inner(meas_x, meas_y, t_sec)
    }

    #[pyo3(signature = (t_sec, damping = 0.86))]
    fn predict_dropout(&mut self, t_sec: f64, damping: f64) -> Option<(f64, f64)> {
        self.predict_dropout_inner(t_sec, damping)
    }
}
