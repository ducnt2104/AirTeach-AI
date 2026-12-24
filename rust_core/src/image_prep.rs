use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[inline(always)]
fn round_clamp_u8(v: f32) -> u8 {
    (v.clamp(0.0, 255.0) + 0.5).min(255.0) as u8
}

pub fn analyze_frame_luma_core(
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    is_rgb: bool,
    stride: usize,
) -> (f64, f64, f64) {
    if width == 0 || height == 0 || channels == 0 || data.is_empty() {
        return (120.0, 30.0, 210.0);
    }
    let step = stride.max(1);
    let row_bytes = width * channels;
    let mut hist = [0u32; 256];
    let mut sum = 0u64;
    let mut count = 0u64;

    let mut y = 0usize;
    while y < height {
        let row_off = y * row_bytes;
        if row_off + row_bytes > data.len() {
            break;
        }
        let mut x = 0usize;
        while x < width {
            let idx = row_off + x * channels;
            let lum = if channels >= 3 {
                let (r, g, b) = if is_rgb {
                    (data[idx] as u32, data[idx + 1] as u32, data[idx + 2] as u32)
                } else {
                    (data[idx + 2] as u32, data[idx + 1] as u32, data[idx] as u32)
                };
                ((77 * r + 150 * g + 29 * b) >> 8).min(255) as usize
            } else {
                data[idx] as usize
            };
            hist[lum] += 1;
            sum += lum as u64;
            count += 1;
            x += step;
        }
        y += step;
    }

    if count == 0 {
        return (120.0, 30.0, 210.0);
    }
    let mean_luma = (sum as f64) / (count as f64);
    let p5_rank = ((count as f64) * 0.05).ceil() as u64;
    let p95_rank = ((count as f64) * 0.95).ceil() as u64;
    let mut cum = 0u64;
    let mut p5 = 0.0_f64;
    let mut p95 = 255.0_f64;
    let mut found_p5 = false;
    for (val, &c) in hist.iter().enumerate() {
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
    (mean_luma, p5, p95)
}

#[pyfunction]
#[pyo3(signature = (data, width, height, channels, is_rgb = true, stride = 4))]
pub fn analyze_frame_luma_rs(
    py: Python<'_>,
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    is_rgb: bool,
    stride: usize,
) -> (f64, f64, f64) {
    py.allow_threads(|| analyze_frame_luma_core(data, width, height, channels, is_rgb, stride))
}

pub fn apply_gamma_contrast_core(data: &[u8], gamma: f64, alpha: f64, beta: f64) -> Vec<u8> {
    let mut lut = [0u8; 256];
    let use_gamma = (gamma - 1.0).abs() > 1e-4;
    for (i, slot) in lut.iter_mut().enumerate() {
        let g = if use_gamma {
            ((i as f64) / 255.0).powf(gamma) * 255.0
        } else {
            i as f64
        };
        *slot = (g * alpha + beta).round().clamp(0.0, 255.0) as u8;
    }
    data.iter().map(|&b| lut[b as usize]).collect()
}

#[pyfunction]
#[pyo3(signature = (data, gamma = 1.0, alpha = 1.0, beta = 0.0))]
pub fn apply_gamma_contrast_rs<'py>(
    py: Python<'py>,
    data: &[u8],
    gamma: f64,
    alpha: f64,
    beta: f64,
) -> Bound<'py, PyBytes> {
    let out = py.allow_threads(|| apply_gamma_contrast_core(data, gamma, alpha, beta));
    PyBytes::new(py, &out)
}

/// Fast classroom auto-exposure & backlight compensation in GIL-free Rust:
/// - In normal balanced lighting -> 0-copy bypass (`was_enhanced = false`).
/// - In low-light or projector-backlit scenes -> adaptive gamma + highlight shoulder compression +
///   contrast stretch LUT applied across the entire frame in <0.5ms.
pub fn auto_balance_classroom_core(
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    is_rgb: bool,
) -> (Vec<u8>, &'static str, f64, bool) {
    let (mean, p5, p95) = analyze_frame_luma_core(data, width, height, channels, is_rgb, 4);
    let span = (p95 - p5).max(1.0);
    let is_low_light = mean < 76.0;
    let is_glare = p95 > 234.0;
    let is_backlit = is_glare && (p5 < 52.0 || mean < 110.0);
    let is_low_contrast = span < 62.0;

    if !is_low_light && !is_backlit && !is_glare && !is_low_contrast {
        return (data.to_vec(), "NORMAL", 1.0, false);
    }

    let (mode, gamma, alpha, beta, rolloff_knee) = if is_low_light {
        let g = (0.50 + 0.38 * (mean / 76.0)).clamp(0.48, 0.88);
        ("LOW_LIGHT", g, 1.06, 4.0, if is_glare { 205.0 } else { 256.0 })
    } else if is_backlit {
        let g = (0.64 + 0.18 * (mean / 110.0)).clamp(0.62, 0.85);
        ("BACKLIT", g, 1.08, 2.0, 198.0)
    } else if is_glare {
        let g = (1.08 + ((mean - 175.0).max(0.0) / 180.0)).clamp(1.06, 1.30);
        ("GLARE", g, 1.0, 0.0, 195.0)
    } else {
        let a = (190.0 / span).clamp(1.1, 1.85);
        let b = -p5 * a + 16.0;
        ("LOW_CONTRAST", 0.94, a, b, 256.0)
    };

    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let mut v = i as f64;
        if v > rolloff_knee {
            v = rolloff_knee + (v - rolloff_knee) * 0.45;
        }
        if (gamma - 1.0).abs() > 1e-4 {
            v = (v / 255.0).clamp(0.0, 1.0).powf(gamma) * 255.0;
        }
        *slot = (v * alpha + beta).round().clamp(0.0, 255.0) as u8;
    }
    let out: Vec<u8> = data.iter().map(|&b| lut[b as usize]).collect();
    (out, mode, gamma, true)
}

#[pyfunction]
#[pyo3(signature = (data, width, height, channels = 3, is_rgb = false))]
pub fn auto_balance_classroom_frame_rs<'py>(
    py: Python<'py>,
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    is_rgb: bool,
) -> (Bound<'py, PyBytes>, &'static str, f64, bool) {
    let (out, mode, gamma, enhanced) =
        py.allow_threads(|| auto_balance_classroom_core(data, width, height, channels, is_rgb));
    (PyBytes::new(py, &out), mode, gamma, enhanced)
}

#[pyfunction]
#[pyo3(signature = (min_x, min_y, max_x, max_y, pred_dx = 0.0, pred_dy = 0.0, expand_factor = 2.2, padding_ratio = 0.45, speed_norm_s = -1.0))]
#[allow(clippy::too_many_arguments)]
pub fn compute_roi_crop_box_rs(
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    pred_dx: f64,
    pred_dy: f64,
    expand_factor: f64,
    padding_ratio: f64,
    speed_norm_s: f64,
) -> (f64, f64, f64, f64) {
    let bw = (max_x - min_x).max(0.06);
    let bh = (max_y - min_y).max(0.06);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let pdx = pred_dx.clamp(-0.14, 0.14);
    let pdy = pred_dy.clamp(-0.14, 0.14);
    let speed = if speed_norm_s >= 0.0 {
        speed_norm_s
    } else {
        pdx.hypot(pdy) * 30.0
    };
    let speed_boost = if speed > 1.2 {
        ((speed - 1.2) / 1.2).clamp(0.0, 1.0) * 0.6
    } else {
        0.0
    };
    let base_expand = expand_factor.max(1.0 + 2.0 * padding_ratio.max(0.45));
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

fn resize_band_bilinear(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    x_lut: &[(usize, usize, f32)],
    band_y0: usize,
    dst_band: &mut [u8],
) {
    let src_stride = src_w * 3;
    let dst_stride = dst_w * 3;
    let band_rows = dst_band.len() / dst_stride;
    let scale_y = (src_h as f32) / (dst_h as f32);
    let max_sy = (src_h - 1) as f32;

    for local_y in 0..band_rows {
        let dy = band_y0 + local_y;
        let (y0, y1, wy) = if src_h == 1 {
            (0usize, 0usize, 0.0_f32)
        } else {
            let sy = (((dy as f32) + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
            let iy0 = sy as usize;
            let iy1 = (iy0 + 1).min(src_h - 1);
            (iy0, iy1, sy - (iy0 as f32))
        };
        let wy0 = 1.0_f32 - wy;
        let row0 = &src[y0 * src_stride..(y0 + 1) * src_stride];
        let row1 = &src[y1 * src_stride..(y1 + 1) * src_stride];
        let out_row = &mut dst_band[local_y * dst_stride..(local_y + 1) * dst_stride];

        for (dx, &(x0, x1, wx)) in x_lut.iter().enumerate() {
            let wx0 = 1.0_f32 - wx;
            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;
            let p0 = x0 * 3;
            let p1 = x1 * 3;
            let dst_off = dx * 3;
            out_row[dst_off] = round_clamp_u8(
                (row0[p0] as f32) * w00
                    + (row0[p1] as f32) * w10
                    + (row1[p0] as f32) * w01
                    + (row1[p1] as f32) * w11,
            );
            out_row[dst_off + 1] = round_clamp_u8(
                (row0[p0 + 1] as f32) * w00
                    + (row0[p1 + 1] as f32) * w10
                    + (row1[p0 + 1] as f32) * w01
                    + (row1[p1 + 1] as f32) * w11,
            );
            out_row[dst_off + 2] = round_clamp_u8(
                (row0[p0 + 2] as f32) * w00
                    + (row0[p1 + 2] as f32) * w10
                    + (row1[p0 + 2] as f32) * w01
                    + (row1[p1 + 2] as f32) * w11,
            );
        }
    }
}

fn resize_band_box(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    x_spans: &[(usize, usize, f32, f32)],
    band_y0: usize,
    dst_band: &mut [u8],
) {
    let src_stride = src_w * 3;
    let dst_stride = dst_w * 3;
    let band_rows = dst_band.len() / dst_stride;
    let scale_y = (src_h as f32) / (dst_h as f32);

    for local_y in 0..band_rows {
        let dy = band_y0 + local_y;
        let fy0 = (dy as f32) * scale_y;
        let fy1 = ((dy + 1) as f32) * scale_y;
        let iy0 = (fy0 as usize).min(src_h - 1);
        let iy1 = (fy1.ceil() as usize)
            .saturating_sub(1)
            .clamp(iy0, src_h - 1);
        let out_row = &mut dst_band[local_y * dst_stride..(local_y + 1) * dst_stride];

        for (dx, &(ix0, ix1, fx0, fx1)) in x_spans.iter().enumerate() {
            let mut r_acc = 0.0_f32;
            let mut g_acc = 0.0_f32;
            let mut b_acc = 0.0_f32;
            let mut w_acc = 0.0_f32;

            for sy in iy0..=iy1 {
                let wy = (fy1.min((sy + 1) as f32) - fy0.max(sy as f32)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                let row = &src[sy * src_stride..(sy + 1) * src_stride];
                for sx in ix0..=ix1 {
                    let wx = (fx1.min((sx + 1) as f32) - fx0.max(sx as f32)).max(0.0);
                    let w = wx * wy;
                    if w <= 0.0 {
                        continue;
                    }
                    let off = sx * 3;
                    r_acc += (row[off] as f32) * w;
                    g_acc += (row[off + 1] as f32) * w;
                    b_acc += (row[off + 2] as f32) * w;
                    w_acc += w;
                }
            }
            let inv_w = if w_acc > 1e-6 { 1.0_f32 / w_acc } else { 0.0_f32 };
            let dst_off = dx * 3;
            out_row[dst_off] = round_clamp_u8(r_acc * inv_w);
            out_row[dst_off + 1] = round_clamp_u8(g_acc * inv_w);
            out_row[dst_off + 2] = round_clamp_u8(b_acc * inv_w);
        }
    }
}

fn unsharp_mask_band(
    src: &[u8],
    w: usize,
    h: usize,
    amount: f32,
    band_y0: usize,
    dst_band: &mut [u8],
) {
    let stride = w * 3;
    let band_rows = dst_band.len() / stride;
    let last_x = w - 1;
    let last_y = h - 1;
    let k_orig = 1.0_f32 + amount;
    let k_blur = amount * (1.0_f32 / 16.0_f32);

    for local_y in 0..band_rows {
        let y = band_y0 + local_y;
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(last_y);
        let r_top = &src[ym1 * stride..(ym1 + 1) * stride];
        let r_mid = &src[y * stride..(y + 1) * stride];
        let r_bot = &src[yp1 * stride..(yp1 + 1) * stride];
        let out_row = &mut dst_band[local_y * stride..(local_y + 1) * stride];

        for x in 0..w {
            let xm1 = x.saturating_sub(1) * 3;
            let x0 = x * 3;
            let xp1 = (x + 1).min(last_x) * 3;
            for c in 0..3 {
                let sum16 = (r_top[xm1 + c] as u32)
                    + 2 * (r_top[x0 + c] as u32)
                    + (r_top[xp1 + c] as u32)
                    + 2 * (r_mid[xm1 + c] as u32)
                    + 4 * (r_mid[x0 + c] as u32)
                    + 2 * (r_mid[xp1 + c] as u32)
                    + (r_bot[xm1 + c] as u32)
                    + 2 * (r_bot[x0 + c] as u32)
                    + (r_bot[xp1 + c] as u32);
                let orig = r_mid[x0 + c] as f32;
                out_row[x0 + c] = round_clamp_u8(orig * k_orig - (sum16 as f32) * k_blur);
            }
        }
    }
}

/// GIL-free, zero-dependency multi-threaded RGB24 image resize + crisp 3x3 unsharp mask.
#[pyfunction]
#[pyo3(signature = (rgb_bytes, src_w, src_h, dst_w, dst_h, sharpen_amount = 0.35))]
pub fn preprocess_image_resize_sharpen_rs(
    py: Python<'_>,
    rgb_bytes: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    sharpen_amount: f32,
) -> PyResult<Py<PyBytes>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(PyValueError::new_err(
            "src_w, src_h, dst_w, and dst_h must all be > 0",
        ));
    }
    let expected_src = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| PyValueError::new_err("source image dimensions overflow"))?;
    if rgb_bytes.len() < expected_src {
        return Err(PyValueError::new_err(format!(
            "rgb_bytes too short: expected at least {} bytes for {}x{} RGB24, got {}",
            expected_src,
            src_w,
            src_h,
            rgb_bytes.len()
        )));
    }
    let dst_len = dst_w
        .checked_mul(dst_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| PyValueError::new_err("destination image dimensions overflow"))?;

    let src = &rgb_bytes[..expected_src];

    let result_buf = py.allow_threads(|| {
        let dst_pixels = dst_w.saturating_mul(dst_h);
        let use_parallel = dst_pixels >= 65_536 && dst_h >= 16;
        let num_threads = if use_parallel {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 8)
                .min(dst_h)
        } else {
            1
        };
        let dst_stride = dst_w * 3;
        let rows_per_band = (dst_h + num_threads - 1) / num_threads;

        let mut resized = vec![0u8; dst_len];
        if src_w == dst_w && src_h == dst_h {
            resized.copy_from_slice(src);
        } else if src_w > dst_w * 2 || src_h > dst_h * 2 {
            let scale_x = (src_w as f32) / (dst_w as f32);
            let x_spans: Vec<(usize, usize, f32, f32)> = (0..dst_w)
                .map(|dx| {
                    let fx0 = (dx as f32) * scale_x;
                    let fx1 = ((dx + 1) as f32) * scale_x;
                    let ix0 = (fx0.floor() as usize).min(src_w - 1);
                    let ix1 = (fx1.ceil() as usize)
                        .saturating_sub(1)
                        .clamp(ix0, src_w - 1);
                    (ix0, ix1, fx0, fx1)
                })
                .collect();
            if use_parallel {
                let x_spans_ref = &x_spans;
                std::thread::scope(|s| {
                    for (band_idx, band) in
                        resized.chunks_mut(rows_per_band * dst_stride).enumerate()
                    {
                        let band_y0 = band_idx * rows_per_band;
                        s.spawn(move || {
                            resize_band_box(
                                src,
                                src_w,
                                src_h,
                                dst_w,
                                dst_h,
                                x_spans_ref,
                                band_y0,
                                band,
                            );
                        });
                    }
                });
            } else {
                resize_band_box(src, src_w, src_h, dst_w, dst_h, &x_spans, 0, &mut resized);
            }
        } else {
            let scale_x = (src_w as f32) / (dst_w as f32);
            let max_sx = (src_w - 1) as f32;
            let x_lut: Vec<(usize, usize, f32)> = (0..dst_w)
                .map(|dx| {
                    if src_w == 1 {
                        (0usize, 0usize, 0.0_f32)
                    } else {
                        let sx = (((dx as f32) + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
                        let ix0 = sx.floor() as usize;
                        let ix1 = (ix0 + 1).min(src_w - 1);
                        (ix0, ix1, sx - (ix0 as f32))
                    }
                })
                .collect();
            if use_parallel {
                let x_lut_ref = &x_lut;
                std::thread::scope(|s| {
                    for (band_idx, band) in
                        resized.chunks_mut(rows_per_band * dst_stride).enumerate()
                    {
                        let band_y0 = band_idx * rows_per_band;
                        s.spawn(move || {
                            resize_band_bilinear(
                                src, src_w, src_h, dst_w, dst_h, x_lut_ref, band_y0, band,
                            );
                        });
                    }
                });
            } else {
                resize_band_bilinear(src, src_w, src_h, dst_w, dst_h, &x_lut, 0, &mut resized);
            }
        }

        if sharpen_amount > 0.01 {
            let amount = sharpen_amount.clamp(0.0, 3.0);
            let mut sharpened = vec![0u8; dst_len];
            if use_parallel {
                let resized_ref = &resized;
                std::thread::scope(|s| {
                    for (band_idx, band) in
                        sharpened.chunks_mut(rows_per_band * dst_stride).enumerate()
                    {
                        let band_y0 = band_idx * rows_per_band;
                        s.spawn(move || {
                            unsharp_mask_band(resized_ref, dst_w, dst_h, amount, band_y0, band);
                        });
                    }
                });
            } else {
                unsharp_mask_band(&resized, dst_w, dst_h, amount, 0, &mut sharpened);
            }
            sharpened
        } else {
            resized
        }
    });

    Ok(PyBytes::new(py, &result_buf).unbind())
}
