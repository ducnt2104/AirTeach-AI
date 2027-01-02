use pyo3::prelude::*;

#[inline]
fn vec_angle_2d_deg(u: (f64, f64), v: (f64, f64)) -> f64 {
    let nu = u.0.hypot(u.1);
    let nv = v.0.hypot(v.1);
    if nu < 1e-7 || nv < 1e-7 {
        return 0.0;
    }
    let c = ((u.0 * v.0 + u.1 * v.1) / (nu * nv)).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

#[inline]
pub fn perpendicular_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-12 {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len_sq).clamp(0.0, 1.0);
    let px = a.0 + t * dx;
    let py = a.1 + t * dy;
    (p.0 - px).hypot(p.1 - py)
}

/// Tier 1: Deadzone Micro-Jitter Filter (strips micro-tremor under `deadzone_px`, preserves endpoints).
pub fn deadzone_filter_core(points: &[(f64, f64)], deadzone_px: f64) -> Vec<(f64, f64)> {
    if points.len() <= 2 {
        return points
            .iter()
            .copied()
            .filter(|p| p.0.is_finite() && p.1.is_finite())
            .collect();
    }
    let dz = deadzone_px.max(0.0);
    let dz_sq = dz * dz;
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(points.len());
    for &p in points {
        if !p.0.is_finite() || !p.1.is_finite() {
            continue;
        }
        if let Some(&last) = out.last() {
            let dx = p.0 - last.0;
            let dy = p.1 - last.1;
            if dx * dx + dy * dy < dz_sq {
                continue;
            }
        }
        out.push(p);
    }
    if let Some(&orig_last) = points.last() {
        if orig_last.0.is_finite() && orig_last.1.is_finite() {
            if let Some(&kept_last) = out.last() {
                if (orig_last.0 - kept_last.0).hypot(orig_last.1 - kept_last.1) > 1e-4 {
                    out.push(orig_last);
                }
            }
        }
    }
    out
}

/// Tier 2: Iterative Ramer-Douglas-Peucker simplification.
pub fn rdp_simplify_core(points: Vec<(f64, f64)>, epsilon: f64) -> Vec<(f64, f64)> {
    let n = points.len();
    if n <= 2 || epsilon <= 0.0 {
        return points;
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack: Vec<(usize, usize)> = vec![(0, n - 1)];

    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = points[start];
        let b = points[end];
        let mut best_idx = None;
        let mut best_dist = -1.0_f64;
        for (idx, pt) in points.iter().enumerate().take(end).skip(start + 1) {
            let d = perpendicular_distance(*pt, a, b);
            if d > best_dist {
                best_dist = d;
                best_idx = Some(idx);
            }
        }
        if let Some(split) = best_idx {
            if best_dist > epsilon {
                keep[split] = true;
                stack.push((start, split));
                stack.push((split, end));
            }
        }
    }

    points
        .into_iter()
        .zip(keep)
        .filter_map(|(pt, k)| if k { Some(pt) } else { None })
        .collect()
}

#[pyfunction]
pub fn rdp_simplify_rs(py: Python<'_>, points: Vec<(f64, f64)>, epsilon: f64) -> Vec<(f64, f64)> {
    py.allow_threads(|| rdp_simplify_core(points, epsilon))
}

#[pyfunction]
pub fn rdp_simplify_2d(py: Python<'_>, points: Vec<(f64, f64)>, epsilon: f64) -> Vec<(f64, f64)> {
    py.allow_threads(|| rdp_simplify_core(points, epsilon))
}

pub fn resample_arc_length_core(pts: Vec<(f64, f64)>, n: usize) -> Vec<(f64, f64)> {
    if pts.is_empty() {
        return Vec::new();
    }
    if pts.len() == 1 || n <= 1 {
        return vec![pts[0]; n.max(1)];
    }
    let mut total_len = 0.0_f64;
    for w in pts.windows(2) {
        total_len += (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
    }
    if total_len < 1e-6 {
        return vec![pts[0]; n];
    }

    let step = total_len / ((n - 1) as f64);
    let mut cum = 0.0_f64;
    let mut out = Vec::with_capacity(n);
    out.push(pts[0]);
    let mut i = 1usize;
    let mut prev = pts[0];
    while i < pts.len() && out.len() < n {
        let cur = pts[i];
        let seg = (cur.0 - prev.0).hypot(cur.1 - prev.1);
        if cum + seg >= step {
            let t = (step - cum) / seg.max(1e-9);
            let q = (prev.0 + t * (cur.0 - prev.0), prev.1 + t * (cur.1 - prev.1));
            out.push(q);
            prev = q;
            cum = 0.0;
        } else {
            cum += seg;
            prev = cur;
            i += 1;
        }
    }
    if let Some(&tail_pt) = pts.last() {
        while out.len() < n {
            out.push(tail_pt);
        }
    }
    out.truncate(n);
    out
}

#[pyfunction]
#[pyo3(signature = (pts, n = 64))]
pub fn resample_arc_length_rs(py: Python<'_>, pts: Vec<(f64, f64)>, n: usize) -> Vec<(f64, f64)> {
    py.allow_threads(|| resample_arc_length_core(pts, n))
}

/// Tier 3: Barry-Goldman Centripetal Catmull-Rom Spline (`alpha=0.5` default).
pub fn catmull_rom_spline_core(
    pts: Vec<(f64, f64)>,
    subdivisions: usize,
    alpha: f64,
) -> Vec<(f64, f64)> {
    if pts.is_empty() {
        return Vec::new();
    }
    let alpha_c = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mut clean: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for p in pts {
        if !p.0.is_finite() || !p.1.is_finite() {
            continue;
        }
        if let Some(last) = clean.last() {
            let dx = p.0 - last.0;
            let dy = p.1 - last.1;
            if dx * dx + dy * dy < 1e-8 {
                continue;
            }
        }
        clean.push(p);
    }
    if clean.len() < 3 {
        return clean;
    }
    let sub = subdivisions.max(3);
    let n = clean.len();
    let mut out = Vec::with_capacity((n - 1) * sub + 1);
    out.push(clean[0]);

    #[inline]
    fn lerp_t(a: (f64, f64), b: (f64, f64), ta: f64, tb: f64, tc: f64) -> (f64, f64) {
        let denom = tb - ta;
        if denom.abs() < 1e-12 {
            return a;
        }
        let w1 = (tb - tc) / denom;
        let w2 = (tc - ta) / denom;
        (w1 * a.0 + w2 * b.0, w1 * a.1 + w2 * b.1)
    }

    for i in 0..(n - 1) {
        let p1 = clean[i];
        let p2 = clean[i + 1];
        let p0 = if i > 0 {
            clean[i - 1]
        } else {
            (2.0 * p1.0 - p2.0, 2.0 * p1.1 - p2.1)
        };
        let p3 = if i + 2 < n {
            clean[i + 2]
        } else {
            (2.0 * p2.0 - p1.0, 2.0 * p2.1 - p1.1)
        };

        let dt01 = (p1.0 - p0.0).hypot(p1.1 - p0.1).max(1e-4).powf(alpha_c);
        let dt12 = (p2.0 - p1.0).hypot(p2.1 - p1.1).max(1e-4).powf(alpha_c);
        let dt23 = (p3.0 - p2.0).hypot(p3.1 - p2.1).max(1e-4).powf(alpha_c);

        let t0 = 0.0_f64;
        let t1 = t0 + dt01;
        let t2 = t1 + dt12;
        let t3 = t2 + dt23;

        for s in 1..=sub {
            let u = (s as f64) / (sub as f64);
            let t = t1 + u * (t2 - t1);
            let a1 = lerp_t(p0, p1, t0, t1, t);
            let a2 = lerp_t(p1, p2, t1, t2, t);
            let a3 = lerp_t(p2, p3, t2, t3, t);
            let b1 = lerp_t(a1, a2, t0, t2, t);
            let b2 = lerp_t(a2, a3, t1, t3, t);
            let c = lerp_t(b1, b2, t1, t2, t);
            out.push(c);
        }
    }
    out
}

#[pyfunction]
#[pyo3(signature = (pts, subdivisions = 4, alpha = 0.5))]
pub fn catmull_rom_spline_rs(
    py: Python<'_>,
    pts: Vec<(f64, f64)>,
    subdivisions: usize,
    alpha: f64,
) -> Vec<(f64, f64)> {
    py.allow_threads(|| catmull_rom_spline_core(pts, subdivisions, alpha))
}

/// Tier 4: Dynamic Calligraphy Stroke Widths modulated smoothly by local motion speed.
/// Fast sweeps taper slightly thinner; slow deliberate curves & pen stops stay crisp and fuller,
/// with subtle start/end tip taper for natural whiteboard handwriting.
pub fn compute_calligraphy_widths_core(
    pts: &[(f64, f64)],
    base_thickness: f64,
    min_ratio: f64,
    max_ratio: f64,
) -> Vec<f64> {
    let n = pts.len();
    let base = base_thickness.clamp(1.0, 48.0);
    if n == 0 {
        return Vec::new();
    }
    if n <= 2 {
        return vec![base; n];
    }
    let lo = (base * min_ratio.clamp(0.45, 1.0)).max(1.0);
    let hi = (base * max_ratio.clamp(1.0, 1.55)).max(lo);

    // Estimate local segment spacing (correlates with pen speed) and normalize against median spacing
    let mut segs = Vec::with_capacity(n - 1);
    for w in pts.windows(2) {
        segs.push((w[1].0 - w[0].0).hypot(w[1].1 - w[0].1));
    }
    let mut sorted = segs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted[sorted.len() / 2].max(1.5);

    let mut raw_w = Vec::with_capacity(n);
    for i in 0..n {
        let local_step = if i == 0 {
            segs[0]
        } else if i == n - 1 {
            segs[n - 2]
        } else {
            0.5 * (segs[i - 1] + segs[i])
        };
        // Higher relative step -> faster movement -> slightly thinner calligraphic stroke
        let speed_factor = (local_step / (med * 1.9)).clamp(0.0, 1.0);
        let mut w = hi - (hi - lo) * speed_factor;
        // Subtle natural entry/exit taper on first/last 2 points
        if i == 0 || i + 1 == n {
            w = (w * 0.86).max(lo);
        }
        raw_w.push(w);
    }

    // Bidirectional exponential smoothing so widths flow organically without bulges
    let mut fwd = raw_w.clone();
    for i in 1..n {
        fwd[i] = 0.65 * fwd[i - 1] + 0.35 * raw_w[i];
    }
    let mut out = fwd.clone();
    for i in (0..(n - 1)).rev() {
        out[i] = 0.65 * out[i + 1] + 0.35 * fwd[i];
    }
    out
}

#[pyfunction]
#[pyo3(signature = (pts, base_thickness = 4.0, min_ratio = 0.72, max_ratio = 1.18))]
pub fn compute_calligraphy_widths_rs(
    py: Python<'_>,
    pts: Vec<(f64, f64)>,
    base_thickness: f64,
    min_ratio: f64,
    max_ratio: f64,
) -> Vec<f64> {
    py.allow_threads(|| {
        compute_calligraphy_widths_core(&pts, base_thickness, min_ratio, max_ratio)
    })
}

/// Complete 4-Tier Rust Smart Ink Pipeline:
/// 1. Deadzone Micro-Jitter Filter (`deadzone_px`, default `1.75px`)
/// 2. Corner-Preserving RDP simplification (`rdp_epsilon`, default `1.1px`)
/// 3. Centripetal Catmull-Rom Spline Fitting (`alpha = 0.5`, `subdivisions = 3`)
/// 4. Dynamic Calligraphy Stroke Widths (`base_thickness`)
pub fn process_smart_ink_core(
    pts: &[(f64, f64)],
    base_thickness: f64,
    deadzone_px: f64,
    rdp_epsilon: f64,
    corner_angle_deg: f64,
    subdivisions: usize,
) -> (Vec<(f64, f64)>, Vec<f64>) {
    let dz = deadzone_filter_core(pts, deadzone_px);
    if dz.len() <= 2 {
        let widths = compute_calligraphy_widths_core(&dz, base_thickness, 0.72, 1.18);
        return (dz, widths);
    }

    // Detect sharp handwriting corners (like 'A', 'M', 'W', 'L', '7', '2') while keeping smooth curves intact
    let angle_thresh = corner_angle_deg.clamp(15.0, 165.0);
    let n = dz.len();
    let mut local_turns = vec![0.0_f64; n];
    for i in 1..(n - 1) {
        let v_in = (dz[i].0 - dz[i - 1].0, dz[i].1 - dz[i - 1].1);
        let v_out = (dz[i + 1].0 - dz[i].0, dz[i + 1].1 - dz[i].1);
        local_turns[i] = vec_angle_2d_deg(v_in, v_out);
    }
    let mut is_corner = vec![false; n];
    for i in 1..(n - 1) {
        let turn = local_turns[i];
        if turn >= angle_thresh {
            let prev_t = if i > 1 { local_turns[i - 1] } else { 0.0 };
            let next_t = if i + 2 < n { local_turns[i + 1] } else { 0.0 };
            let flank_avg = 0.5 * (prev_t + next_t);
            let is_local_peak = turn >= 68.0 || (turn > prev_t && turn >= next_t && flank_avg < turn * 0.55);
            if is_local_peak {
                is_corner[i] = true;
            }
        }
    }

    let mut splits = Vec::new();
    splits.push(0usize);
    for (i, &c) in is_corner.iter().enumerate().take(n - 1).skip(1) {
        if c {
            splits.push(i);
        }
    }
    splits.push(n - 1);

    let mut final_pts: Vec<(f64, f64)> = Vec::with_capacity(n * 2);
    for win in splits.windows(2) {
        let seg = dz[win[0]..=win[1]].to_vec();
        if seg.len() < 2 {
            continue;
        }
        let p_first = seg[0];
        let p_last = match seg.last() {
            Some(&pt) => pt,
            None => continue,
        };
        let simplified = if seg.len() >= 4 && rdp_epsilon > 0.05 {
            rdp_simplify_core(seg, rdp_epsilon)
        } else {
            seg
        };
        let mut smoothed = if simplified.len() >= 3 {
            catmull_rom_spline_core(simplified, subdivisions.clamp(2, 6), 0.5)
        } else {
            simplified
        };
        if let Some(first) = smoothed.first_mut() {
            *first = p_first;
        }
        if let Some(last) = smoothed.last_mut() {
            *last = p_last;
        }
        if final_pts.is_empty() {
            final_pts.extend(smoothed);
        } else {
            final_pts.extend(smoothed.into_iter().skip(1));
        }
    }

    let widths = compute_calligraphy_widths_core(&final_pts, base_thickness, 0.72, 1.18);
    (final_pts, widths)
}

#[pyfunction]
#[pyo3(signature = (
    pts,
    base_thickness = 4.0,
    deadzone_px = 1.75,
    rdp_epsilon = 1.1,
    corner_angle_deg = 38.0,
    subdivisions = 3
))]
pub fn process_smart_ink_rs(
    py: Python<'_>,
    pts: Vec<(f64, f64)>,
    base_thickness: f64,
    deadzone_px: f64,
    rdp_epsilon: f64,
    corner_angle_deg: f64,
    subdivisions: usize,
) -> (Vec<(f64, f64)>, Vec<f64>) {
    py.allow_threads(|| {
        process_smart_ink_core(
            &pts,
            base_thickness,
            deadzone_px,
            rdp_epsilon,
            corner_angle_deg,
            subdivisions,
        )
    })
}

/// Smooth C1 Hermite gap bridge between `(p_start -> p_end)` used after brief hand occlusion dropouts.
pub fn interpolate_bridge_points_core(
    p_before: Option<(f64, f64)>,
    p_start: (f64, f64),
    p_end: (f64, f64),
    max_step_px: f64,
) -> Vec<(f64, f64)> {
    let dx = p_end.0 - p_start.0;
    let dy = p_end.1 - p_start.1;
    let dist = dx.hypot(dy);
    let step = max_step_px.max(2.0);
    if dist <= step {
        return vec![p_end];
    }
    let steps = ((dist / step) as usize + 1).clamp(2, 48);
    let (tx0, ty0) = if let Some(pb) = p_before {
        let vx0 = p_start.0 - pb.0;
        let vy0 = p_start.1 - pb.1;
        let v0_len = vx0.hypot(vy0);
        if v0_len > 1e-4 {
            let scale = (0.45 * dist).min(v0_len * 2.0) / v0_len;
            (vx0 * scale, vy0 * scale)
        } else {
            (dx, dy)
        }
    } else {
        (dx, dy)
    };
    let (tx1, ty1) = (dx, dy);
    let mut out = Vec::with_capacity(steps);
    for k in 1..=steps {
        let t = (k as f64) / (steps as f64);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        out.push((
            h00 * p_start.0 + h10 * tx0 + h01 * p_end.0 + h11 * tx1,
            h00 * p_start.1 + h10 * ty0 + h01 * p_end.1 + h11 * ty1,
        ));
    }
    out
}

#[pyfunction]
#[pyo3(signature = (p_before, p_start, p_end, max_step_px = 10.0))]
pub fn interpolate_bridge_points_rs(
    p_before: Option<(f64, f64)>,
    p_start: (f64, f64),
    p_end: (f64, f64),
    max_step_px: f64,
) -> Vec<(f64, f64)> {
    interpolate_bridge_points_core(p_before, p_start, p_end, max_step_px)
}

pub fn snap_geometric_shape_core(
    pts: Vec<(f64, f64)>,
    closed_gap_ratio: f64,
    confidence_gate: f64,
) -> (String, f64, bool, Vec<(f64, f64)>) {
    if pts.len() < 3 {
        return ("FREEHAND".to_string(), 0.0, false, pts);
    }
    let mut clean = vec![pts[0]];
    for p in pts.into_iter().skip(1) {
        if !p.0.is_finite() || !p.1.is_finite() {
            continue;
        }
        if let Some(last) = clean.last() {
            let dx = p.0 - last.0;
            let dy = p.1 - last.1;
            if dx * dx + dy * dy >= 0.36 {
                clean.push(p);
            }
        }
    }
    if clean.len() < 3 {
        return ("FREEHAND".to_string(), 0.0, false, clean);
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &clean {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let bbox_diag = (max_x - min_x).hypot(max_y - min_y);
    if bbox_diag < 18.0 {
        return ("FREEHAND".to_string(), 0.0, false, clean);
    }
    let mut total_len = 0.0_f64;
    for w in clean.windows(2) {
        total_len += (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
    }
    let clean_tail = match clean.last() {
        Some(&pt) => pt,
        None => return ("FREEHAND".to_string(), 0.0, false, clean),
    };
    let gap = (clean[0].0 - clean_tail.0).hypot(clean[0].1 - clean_tail.1);
    let is_closed =
        gap <= closed_gap_ratio * total_len.min(bbox_diag * 2.2) || gap <= 0.22 * bbox_diag;

    if !is_closed {
        let resampled = resample_arc_length_core(clean.clone(), 64);
        let rn = resampled.len() as f64;
        let mx = resampled.iter().map(|p| p.0).sum::<f64>() / rn;
        let my = resampled.iter().map(|p| p.1).sum::<f64>() / rn;
        let mut sxx = 0.0_f64;
        let mut syy = 0.0_f64;
        let mut sxy = 0.0_f64;
        for &(x, y) in &resampled {
            let dx = x - mx;
            let dy = y - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        sxx /= rn;
        syy /= rn;
        sxy /= rn;
        let trace = sxx + syy;
        let disc = ((sxx - syy).powi(2) + 4.0 * sxy * sxy).sqrt();
        let l1 = 0.5 * (trace + disc);
        let l2 = (0.5 * (trace - disc)).max(0.0);
        let eig_ratio = l2 / l1.max(1e-9);

        // 1A. Detect Arrow (straight shaft + barb near tip)
        if resampled.len() >= 10 && bbox_diag >= 24.0 {
            let split_idx = ((resampled.len() as f64) * 0.65).floor() as usize;
            let split_idx = split_idx.clamp(5, resampled.len() - 3);
            let shaft = &resampled[..split_idx];
            let sn = shaft.len() as f64;
            let smx = shaft.iter().map(|p| p.0).sum::<f64>() / sn;
            let smy = shaft.iter().map(|p| p.1).sum::<f64>() / sn;
            let mut ssxx = 0.0_f64;
            let mut ssyy = 0.0_f64;
            let mut ssxy = 0.0_f64;
            for &(x, y) in shaft {
                let dx = x - smx;
                let dy = y - smy;
                ssxx += dx * dx;
                ssyy += dy * dy;
                ssxy += dx * dy;
            }
            ssxx /= sn;
            ssyy /= sn;
            ssxy /= sn;
            let strace = ssxx + ssyy;
            let sdisc = ((ssxx - ssyy).powi(2) + 4.0 * ssxy * ssxy).sqrt();
            let sl1 = 0.5 * (strace + sdisc);
            let sl2 = (0.5 * (strace - sdisc)).max(0.0);
            let shaft_ratio = sl2 / sl1.max(1e-9);
            if shaft_ratio < 0.045 {
                let (mut sux, mut suy) = if ssxy.abs() > 1e-12 {
                    let vx = sl1 - ssyy;
                    let vy = ssxy;
                    let nrm = vx.hypot(vy).max(1e-12);
                    (vx / nrm, vy / nrm)
                } else if ssxx >= ssyy {
                    (1.0, 0.0)
                } else {
                    (0.0, 1.0)
                };
                let p0 = resampled[0];
                if (resampled[split_idx - 1].0 - p0.0) * sux
                    + (resampled[split_idx - 1].1 - p0.1) * suy
                    < 0.0
                {
                    sux = -sux;
                    suy = -suy;
                }
                let aprojs: Vec<f64> = resampled
                    .iter()
                    .map(|p| (p.0 - p0.0) * sux + (p.1 - p0.1) * suy)
                    .collect();
                let mut tip_idx = 0usize;
                let mut tip_proj = f64::NEG_INFINITY;
                for (i, &val) in aprojs.iter().enumerate() {
                    if val > tip_proj {
                        tip_proj = val;
                        tip_idx = i;
                    }
                }
                if tip_idx >= 3 && tip_idx + 2 < resampled.len() {
                    let min_before = aprojs[..=tip_idx]
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min);
                    let shaft_len = tip_proj - min_before;
                    let tip_pt = resampled[tip_idx];
                    let max_perp = resampled[tip_idx..]
                        .iter()
                        .map(|p| ((p.0 - tip_pt.0) * (-suy) + (p.1 - tip_pt.1) * sux).abs())
                        .fold(0.0_f64, f64::max);
                    let min_tail_proj = aprojs[tip_idx..]
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min);
                    let backtrack = tip_proj - min_tail_proj;
                    if shaft_len >= 22.0
                        && max_perp >= (0.06 * shaft_len).max(6.0)
                        && max_perp <= 0.45 * shaft_len
                        && backtrack >= (0.05 * shaft_len).max(5.0)
                    {
                        let raw_ang = (tip_pt.1 - p0.1).atan2(tip_pt.0 - p0.0).to_degrees();
                        let mut snap_ang = raw_ang;
                        for &anchor in
                            &[-180.0_f64, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0]
                        {
                            if (raw_ang - anchor).abs() <= 6.0 {
                                snap_ang = anchor;
                                break;
                            }
                        }
                        let rad = snap_ang.to_radians();
                        let len = (tip_pt.0 - p0.0).hypot(tip_pt.1 - p0.1);
                        let mid = (0.5 * (p0.0 + tip_pt.0), 0.5 * (p0.1 + tip_pt.1));
                        let (ux, uy) = (rad.cos(), rad.sin());
                        let s_snap = (mid.0 - 0.5 * len * ux, mid.1 - 0.5 * len * uy);
                        let e_snap = (mid.0 + 0.5 * len * ux, mid.1 + 0.5 * len * uy);
                        let wing = (0.14 * len).clamp(14.0, 34.0);
                        let barb = 28.0_f64.to_radians();
                        let (ca, sa) = (barb.cos(), barb.sin());
                        let (bx, by) = (-ux, -uy);
                        let left_w = (
                            e_snap.0 + wing * (bx * ca - by * sa),
                            e_snap.1 + wing * (bx * sa + by * ca),
                        );
                        let right_w = (
                            e_snap.0 + wing * (bx * ca + by * sa),
                            e_snap.1 + wing * (-bx * sa + by * ca),
                        );
                        let arrow_conf = (0.96 - shaft_ratio * 2.5).clamp(0.80, 0.97);
                        if arrow_conf >= confidence_gate {
                            return (
                                "ARROW".to_string(),
                                arrow_conf,
                                false,
                                vec![s_snap, e_snap, left_w, e_snap, right_w],
                            );
                        }
                    }
                }
            }
        }

        let simplified = rdp_simplify_core(clean.clone(), (bbox_diag * 0.025).max(3.0));
        if eig_ratio < 0.035 && simplified.len() <= 6 {
            let (mut ux, mut uy) = if sxy.abs() > 1e-12 {
                let vx = l1 - syy;
                let vy = sxy;
                let nrm = vx.hypot(vy).max(1e-12);
                (vx / nrm, vy / nrm)
            } else if sxx >= syy {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            };
            let p0_proj = (clean[0].0 - mx) * ux + (clean[0].1 - my) * uy;
            let p1_proj = (clean_tail.0 - mx) * ux + (clean_tail.1 - my) * uy;
            if p1_proj < p0_proj {
                ux = -ux;
                uy = -uy;
            }
            let projs: Vec<f64> = resampled
                .iter()
                .map(|p| (p.0 - mx) * ux + (p.1 - my) * uy)
                .collect();
            let t_min = projs.iter().copied().fold(f64::INFINITY, f64::min);
            let t_max = projs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let line_len = (t_max - t_min).max(1e-6);
            let mut max_backtrack = 0.0_f64;
            let mut running_max = projs[0];
            for &tp in &projs[1..] {
                if tp > running_max {
                    running_max = tp;
                } else {
                    max_backtrack = max_backtrack.max(running_max - tp);
                }
            }
            if max_backtrack <= 0.08 * line_len {
                let raw_ang = uy.atan2(ux).to_degrees();
                let mut snap_ang = raw_ang;
                for &anchor in &[-180.0_f64, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0] {
                    if (raw_ang - anchor).abs() <= 6.0 {
                        snap_ang = anchor;
                        break;
                    }
                }
                let mid_proj = 0.5 * (t_min + t_max);
                let mid_x = mx + mid_proj * ux;
                let mid_y = my + mid_proj * uy;
                let rad = snap_ang.to_radians();
                let sx = rad.cos();
                let sy = rad.sin();
                let p_start = (mid_x - 0.5 * line_len * sx, mid_y - 0.5 * line_len * sy);
                let p_end = (mid_x + 0.5 * line_len * sx, mid_y + 0.5 * line_len * sy);
                let line_conf = (1.0 - (eig_ratio / 0.035) * 0.18).clamp(0.80, 0.99);
                if line_conf >= confidence_gate {
                    return ("LINE".to_string(), line_conf, false, vec![p_start, p_end]);
                }
            }
        }
        return ("FREEHAND".to_string(), 0.0, false, clean);
    }

    let resampled = resample_arc_length_core(clean.clone(), 64);
    let n = resampled.len();
    let mut area2 = 0.0_f64;
    let mut peri = 0.0_f64;
    for i in 0..n {
        let a = resampled[i];
        let b = resampled[(i + 1) % n];
        area2 += a.0 * b.1 - b.0 * a.1;
        peri += (b.0 - a.0).hypot(b.1 - a.1);
    }
    let area = (area2 * 0.5).abs();
    let circularity = (4.0 * std::f64::consts::PI * area) / (peri * peri).max(1e-6);

    let cx = resampled.iter().map(|p| p.0).sum::<f64>() / (n as f64);
    let cy = resampled.iter().map(|p| p.1).sum::<f64>() / (n as f64);
    let radii: Vec<f64> = resampled
        .iter()
        .map(|p| (p.0 - cx).hypot(p.1 - cy))
        .collect();
    let r = radii.iter().sum::<f64>() / (n as f64);
    if r > 4.0 {
        let var_r = radii.iter().map(|rv| (rv - r) * (rv - r)).sum::<f64>() / (n as f64);
        let radial_cv = var_r.sqrt() / r.max(1e-6);
        if radial_cv < 0.088 && circularity >= 0.855 {
            let conf = (1.0 - (radial_cv / 0.14) * 0.22).clamp(0.80, 0.99);
            if conf >= confidence_gate {
                let circle_pts = (0..=64)
                    .map(|k| {
                        let ang = 2.0 * std::f64::consts::PI * (k as f64) / 64.0;
                        (cx + r * ang.cos(), cy + r * ang.sin())
                    })
                    .collect();
                return ("CIRCLE".to_string(), conf, true, circle_pts);
            }
        }
    }

    let mut closed_loop = clean.clone();
    if let (Some(&first), Some(&last)) = (closed_loop.first(), closed_loop.last()) {
        if (first.0 - last.0).hypot(first.1 - last.1) > 1.0 {
            closed_loop.push(first);
        }
    }
    let mut best_poly: Option<Vec<(f64, f64)>> = None;
    let mut best_rms = f64::INFINITY;
    for &frac in &[0.032_f64, 0.045, 0.058, 0.072] {
        let mut verts = rdp_simplify_core(closed_loop.clone(), (peri * frac).max(5.0));
        if let (Some(&f), Some(&l)) = (verts.first(), verts.last()) {
            if verts.len() >= 2 && (f.0 - l.0).hypot(f.1 - l.1) < (bbox_diag * 0.12).max(8.0) {
                verts.pop();
            }
        }
        let mut changed = true;
        while changed && verts.len() > 3 {
            changed = false;
            for i in 0..verts.len() {
                let j = (i + 1) % verts.len();
                if (verts[i].0 - verts[j].0).hypot(verts[i].1 - verts[j].1)
                    < (bbox_diag * 0.08).max(8.0)
                {
                    verts[i] = (
                        0.5 * (verts[i].0 + verts[j].0),
                        0.5 * (verts[i].1 + verts[j].1),
                    );
                    verts.remove(j);
                    changed = true;
                    break;
                }
            }
            if changed {
                continue;
            }
            let vn = verts.len();
            for i in 0..vn {
                let prev = verts[(i + vn - 1) % vn];
                let cur = verts[i];
                let nxt = verts[(i + 1) % vn];
                let ang = vec_angle_2d_deg(
                    (prev.0 - cur.0, prev.1 - cur.1),
                    (nxt.0 - cur.0, nxt.1 - cur.1),
                );
                if ang > 160.0 {
                    verts.remove(i);
                    changed = true;
                    break;
                }
            }
        }
        if verts.len() == 3 || verts.len() == 4 {
            let vcx = verts.iter().map(|p| p.0).sum::<f64>() / (verts.len() as f64);
            let vcy = verts.iter().map(|p| p.1).sum::<f64>() / (verts.len() as f64);
            verts.sort_by(|a, b| {
                let aa = (a.1 - vcy).atan2(a.0 - vcx);
                let ba = (b.1 - vcy).atan2(b.0 - vcx);
                aa.partial_cmp(&ba).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut sum_sq = 0.0_f64;
            for &p in &resampled {
                let mut md = f64::INFINITY;
                for i in 0..verts.len() {
                    let d = perpendicular_distance(p, verts[i], verts[(i + 1) % verts.len()]);
                    md = md.min(d);
                }
                sum_sq += md * md;
            }
            let rms = (sum_sq / (resampled.len() as f64)).sqrt() / bbox_diag.max(1.0);
            if rms < best_rms {
                best_rms = rms;
                best_poly = Some(verts);
            }
        }
    }

    if let Some(verts) = best_poly {
        if best_rms <= 0.055 {
            if verts.len() == 3 {
                let conf = (0.97 - best_rms * 2.8).clamp(0.80, 0.97);
                if conf >= confidence_gate {
                    let mut out = verts.clone();
                    out.push(verts[0]);
                    return ("TRIANGLE".to_string(), conf, true, out);
                }
            } else if verts.len() == 4 {
                let mut angles = [0.0_f64; 4];
                let mut edges = [0.0_f64; 4];
                for i in 0..4 {
                    let prev = verts[(i + 3) % 4];
                    let cur = verts[i];
                    let nxt = verts[(i + 1) % 4];
                    angles[i] = vec_angle_2d_deg(
                        (prev.0 - cur.0, prev.1 - cur.1),
                        (nxt.0 - cur.0, nxt.1 - cur.1),
                    );
                    edges[i] = (nxt.0 - cur.0).hypot(nxt.1 - cur.1);
                }
                let right_cnt = angles.iter().filter(|&&a| (78.0..=102.0).contains(&a)).count();
                if right_cnt >= 3 {
                    let min_e = edges.iter().copied().fold(f64::INFINITY, f64::min);
                    let max_e = edges.iter().copied().fold(0.0_f64, f64::max);
                    let uniformity = min_e / max_e.max(1e-6);
                    let e0 = (verts[1].0 - verts[0].0, verts[1].1 - verts[0].1);
                    let mut ang_deg = e0.1.atan2(e0.0).to_degrees();
                    for &anchor in
                        &[-180.0_f64, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0]
                    {
                        if (ang_deg - anchor).abs() <= 6.0 {
                            ang_deg = anchor;
                            break;
                        }
                    }
                    let rad = ang_deg.to_radians();
                    let (ux, uy) = (rad.cos(), rad.sin());
                    let (vx, vy) = (-uy, ux);
                    let qcx = verts.iter().map(|p| p.0).sum::<f64>() * 0.25;
                    let qcy = verts.iter().map(|p| p.1).sum::<f64>() * 0.25;
                    let mut w_avg = 0.5 * (edges[0] + edges[2]);
                    let mut h_avg = 0.5 * (edges[1] + edges[3]);
                    let is_square = uniformity >= 0.82
                        && (w_avg.min(h_avg) / w_avg.max(h_avg).max(1e-6)) >= 0.83;
                    if is_square {
                        let s = 0.5 * (w_avg + h_avg);
                        w_avg = s;
                        h_avg = s;
                    }
                    let (hw, hh) = (0.5 * w_avg, 0.5 * h_avg);
                    let c0 = (qcx - hw * ux - hh * vx, qcy - hw * uy - hh * vy);
                    let c1 = (qcx + hw * ux - hh * vx, qcy + hw * uy - hh * vy);
                    let c2 = (qcx + hw * ux + hh * vx, qcy + hw * uy + hh * vy);
                    let c3 = (qcx - hw * ux + hh * vx, qcy - hw * uy + hh * vy);
                    let conf = (0.96 - best_rms * 2.5).clamp(0.80, 0.96);
                    if conf >= confidence_gate {
                        let label = if is_square { "SQUARE" } else { "RECTANGLE" };
                        return (label.to_string(), conf, true, vec![c0, c1, c2, c3, c0]);
                    }
                }
            }
        }
    }
    ("FREEHAND".to_string(), 0.0, true, clean)
}

#[pyfunction]
#[pyo3(signature = (pts, closed_gap_ratio = 0.18, confidence_gate = 0.78))]
pub fn snap_geometric_shape_rs(
    py: Python<'_>,
    pts: Vec<(f64, f64)>,
    closed_gap_ratio: f64,
    confidence_gate: f64,
) -> (String, f64, bool, Vec<(f64, f64)>) {
    py.allow_threads(|| snap_geometric_shape_core(pts, closed_gap_ratio, confidence_gate))
}

#[inline]
fn world_to_local_rotated(
    px: f64,
    py: f64,
    cx: f64,
    cy: f64,
    rotation_deg: f64,
) -> (f64, f64) {
    if rotation_deg.abs() < 1e-4 {
        return (px, py);
    }
    let rad = (-rotation_deg).to_radians();
    let (c, s) = (rad.cos(), rad.sin());
    let dx = px - cx;
    let dy = py - cy;
    (cx + dx * c - dy * s, cy + dx * s + dy * c)
}

#[pyfunction]
#[pyo3(signature = (px, py, pts, radius = 10.0))]
pub fn hit_test_polyline_rs(px: f64, py: f64, pts: Vec<(f64, f64)>, radius: f64) -> bool {
    if pts.is_empty() {
        return false;
    }
    let r = radius.max(1.0);
    if pts.len() == 1 {
        return (px - pts[0].0).hypot(py - pts[0].1) <= r;
    }
    for w in pts.windows(2) {
        if perpendicular_distance((px, py), w[0], w[1]) <= r {
            return true;
        }
    }
    false
}

#[pyfunction]
#[pyo3(signature = (px, py, objects, tolerance = 10.0))]
pub fn hit_test_objects_rs(
    py_gil: Python<'_>,
    px: f64,
    py: f64,
    objects: Vec<(String, String, f64, f64, f64, f64, f64, i64, Vec<(f64, f64)>)>,
    tolerance: f64,
) -> Option<String> {
    py_gil.allow_threads(|| {
        let tol = tolerance.max(2.0);
        let mut order: Vec<usize> = (0..objects.len()).collect();
        order.sort_by(|&a, &b| objects[b].7.cmp(&objects[a].7).then_with(|| b.cmp(&a)));

        for idx in order {
            let (ref id, ref obj_type, x, y, w, h, rot_deg, _, ref pts) = objects[idx];
            let bw = w.max(4.0);
            let bh = h.max(4.0);
            let cx = x + 0.5 * bw;
            let cy = y + 0.5 * bh;
            let (lx, ly) = world_to_local_rotated(px, py, cx, cy, rot_deg);

            if lx < x - tol || lx > x + bw + tol || ly < y - tol || ly > y + bh + tol {
                continue;
            }

            if (obj_type == "stroke" || obj_type == "shape") && !pts.is_empty() {
                if hit_test_polyline_rs(lx, ly, pts.clone(), tol) {
                    return Some(id.clone());
                }
                if obj_type == "shape" && pts.len() >= 4 {
                    let (first, last) = match (pts.first(), pts.last()) {
                        (Some(&f), Some(&l)) => (f, l),
                        _ => continue,
                    };
                    if (first.0 - last.0).hypot(first.1 - last.1) <= 12.0 {
                        let mut inside = false;
                        let mut j = pts.len() - 1;
                        for i in 0..pts.len() {
                            let (xi, yi) = pts[i];
                            let (xj, yj) = pts[j];
                            if ((yi > ly) != (yj > ly))
                                && (lx < (xj - xi) * (ly - yi) / ((yj - yi) + 1e-12) + xi)
                            {
                                inside = !inside;
                            }
                            j = i;
                        }
                        if inside {
                            return Some(id.clone());
                        }
                    }
                }
            } else {
                return Some(id.clone());
            }
        }
        None
    })
}

#[pyfunction]
pub fn marquee_select_objects_rs(
    py: Python<'_>,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    objects: Vec<(String, f64, f64, f64, f64, f64)>,
) -> Vec<String> {
    py.allow_threads(|| {
        let mx0 = rx.min(rx + rw);
        let my0 = ry.min(ry + rh);
        let mx1 = rx.max(rx + rw);
        let my1 = ry.max(ry + rh);
        let mut hits = Vec::new();
        for (id, x, y, w, h, rot_deg) in objects {
            let bw = w.max(2.0);
            let bh = h.max(2.0);
            let (ox0, oy0, ox1, oy1) = if rot_deg.abs() < 1e-4 {
                (x, y, x + bw, y + bh)
            } else {
                let cx = x + 0.5 * bw;
                let cy = y + 0.5 * bh;
                let rad = rot_deg.to_radians();
                let (c, s) = (rad.cos(), rad.sin());
                let corners = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)];
                let mut min_x = f64::INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for (px, py) in corners {
                    let dx = px - cx;
                    let dy = py - cy;
                    let wx = cx + dx * c - dy * s;
                    let wy = cy + dx * s + dy * c;
                    min_x = min_x.min(wx);
                    min_y = min_y.min(wy);
                    max_x = max_x.max(wx);
                    max_y = max_y.max(wy);
                }
                (min_x, min_y, max_x, max_y)
            };
            if ox1 >= mx0 && ox0 <= mx1 && oy1 >= my0 && oy0 <= my1 {
                hits.push(id);
            }
        }
        hits
    })
}
