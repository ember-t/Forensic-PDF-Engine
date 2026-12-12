use image::{Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Continuous non-rigid geometric distortion parameters estimated via coarse-to-fine optimization.
/// Models global rotation (`skew_deg`) plus two orthogonal harmonic page-curl modes:
/// `curve_sym_px * sin(pi * x)` (symmetric spine arch) and `curve_asym_px * sin(2 * pi * x)` (asymmetric curl).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DewarpEstimate {
    pub skew_deg: f32,
    pub curve_amp_px: f32,
    pub curve_asym_px: f32,
}

/// Catmull-Rom cubic kernel (a = -0.5) for edge-preserving bicubic resampling.
#[inline]
pub fn catmull_rom(t: f32) -> f32 {
    let t = t.abs();
    if t < 1.0 {
        1.5 * t * t * t - 2.5 * t * t + 1.0
    } else if t < 2.0 {
        -0.5 * t * t * t + 2.5 * t * t - 4.0 * t + 2.0
    } else {
        0.0
    }
}

/// Sample an RGB image at fractional coordinates `(sx, sy)` using edge-preserving bicubic interpolation.
pub fn sample_bicubic(img: &RgbImage, sx: f32, sy: f32) -> [u8; 3] {
    let (w, h) = img.dimensions();
    let ix = sx.floor() as i32;
    let iy = sy.floor() as i32;
    let fx = sx - ix as f32;
    let fy = sy - iy as f32;

    let wx = [
        catmull_rom(fx + 1.0),
        catmull_rom(fx),
        catmull_rom(fx - 1.0),
        catmull_rom(fx - 2.0),
    ];
    let wy = [
        catmull_rom(fy + 1.0),
        catmull_rom(fy),
        catmull_rom(fy - 1.0),
        catmull_rom(fy - 2.0),
    ];

    let mut acc = [0.0f32; 3];
    for j in 0..4 {
        let py = (iy + j as i32 - 1).clamp(0, h as i32 - 1) as u32;
        let wy_j = wy[j];
        for i in 0..4 {
            let px = (ix + i as i32 - 1).clamp(0, w as i32 - 1) as u32;
            let weight = wx[i] * wy_j;
            let p = img.get_pixel(px, py).0;
            acc[0] += p[0] as f32 * weight;
            acc[1] += p[1] as f32 * weight;
            acc[2] += p[2] as f32 * weight;
        }
    }
    [
        acc[0].round().clamp(0.0, 255.0) as u8,
        acc[1].round().clamp(0.0, 255.0) as u8,
        acc[2].round().clamp(0.0, 255.0) as u8,
    ]
}

/// Build a stain-agnostic achromatic dark-ink energy map using Beer-Lambert max-channel reflectance
/// combined with continuous chromaticity suppression:
/// Any chromatic stamp/watermark/highlighter (red, blue, green, violet, teal, yellow) has high
/// channel spread `chroma = max - min` and/or high `max(R,G,B)`, whereas carbon ink absorbs ALL
/// channels uniformly (low `max(R,G,B)` AND low `chroma`).
fn build_achromatic_ink_map(img: &RgbImage, stride: u32) -> (Vec<f32>, usize, usize) {
    let (w, h) = img.dimensions();
    let sw = (w / stride).max(1) as usize;
    let sh = (h / stride).max(1) as usize;
    let mut rgb_ds = Vec::with_capacity(sw * sh);
    for sy in 0..sh {
        let y = (sy as u32 * stride).min(h - 1);
        for sx in 0..sw {
            let x = (sx as u32 * stride).min(w - 1);
            rgb_ds.push(img.get_pixel(x, y).0);
        }
    }

    // Separable per-channel local max filter (radius ~8 downsampled px) estimates local paper
    // illumination (Br, Bg, Bb) — cancels BOTH yellowed paper tint AND book-spine shadows!
    let rad = 8usize;
    let mut tmp_max = vec![[0u8; 3]; sw * sh];
    for sy in 0..sh {
        let row = sy * sw;
        for sx in 0..sw {
            let x0 = sx.saturating_sub(rad);
            let x1 = (sx + rad).min(sw - 1);
            let mut m = [0u8; 3];
            for x in x0..=x1 {
                let p = rgb_ds[row + x];
                m[0] = m[0].max(p[0]);
                m[1] = m[1].max(p[1]);
                m[2] = m[2].max(p[2]);
            }
            tmp_max[row + sx] = m;
        }
    }
    let mut local_bg = vec![[64u8; 3]; sw * sh];
    for sy in 0..sh {
        let y0 = sy.saturating_sub(rad);
        let y1 = (sy + rad).min(sh - 1);
        for sx in 0..sw {
            let mut m = [0u8; 3];
            for y in y0..=y1 {
                let p = tmp_max[y * sw + sx];
                m[0] = m[0].max(p[0]);
                m[1] = m[1].max(p[1]);
                m[2] = m[2].max(p[2]);
            }
            local_bg[sy * sw + sx] = [m[0].max(64), m[1].max(64), m[2].max(64)];
        }
    }

    let map = rgb_ds
        .into_iter()
        .zip(local_bg)
        .map(|(p, bg)| {
            // White-balanced transmittance T_c = I_c / B_c in [0, 1]
            let tr = (p[0] as f32 / bg[0] as f32).clamp(0.0, 1.0);
            let tg = (p[1] as f32 / bg[1] as f32).clamp(0.0, 1.0);
            let tb = (p[2] as f32 / bg[2] as f32).clamp(0.0, 1.0);
            let t_max = tr.max(tg).max(tb);
            let t_min = tr.min(tg).min(tb);
            let achromatic_abs = (1.0 - t_max).max(0.0);
            let wb_chroma = (t_max - t_min).max(0.0);
            let sat_suppress = (1.0 - (wb_chroma / 0.25).clamp(0.0, 1.0)).powi(2);
            let energy = achromatic_abs * achromatic_abs * sat_suppress;
            if achromatic_abs > 0.22 && energy > 0.03 {
                energy
            } else {
                0.0
            }
        })
        .collect();
    (map, sw, sh)
}

/// Evaluate horizontal projection energy sharpness (row-variance + gradient sharpness) using
/// the exact Euclidean inverse of the dewarp transform `(skew_deg, curve_sym_px, curve_asym_px)`.
fn projection_sharpness(
    ink: &[f32],
    sw: usize,
    sh: usize,
    stride: f32,
    skew_deg: f32,
    curve_sym_px: f32,
    curve_asym_px: f32,
) -> f32 {
    let theta = skew_deg.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let sym_scaled = curve_sym_px / stride;
    let asym_scaled = curve_asym_px / stride;
    let cx = sw as f32 * 0.5;
    let cy = sh as f32 * 0.5;
    let mut row_sums = vec![0.0f32; sh];

    for y in 0..sh {
        let row_off = y * sw;
        for x in 0..sw {
            let v = ink[row_off + x];
            if v <= 0.0 {
                continue;
            }
            let nx = x as f32 / sw as f32;
            let curve = sym_scaled * (std::f32::consts::PI * nx).sin()
                + asym_scaled * (2.0 * std::f32::consts::PI * nx).sin();
            let ry0 = y as f32 - curve;
            let ty_f = (x as f32 - cx) * sin_t + (ry0 - cy) * cos_t + cy;
            let ty = ty_f.round() as i32;
            if ty >= 0 && (ty as usize) < sh {
                row_sums[ty as usize] += v;
            }
        }
    }

    let mean: f32 = row_sums.iter().sum::<f32>() / sh.max(1) as f32;
    let mut var = 0.0f32;
    let mut grad_energy = 0.0f32;
    for i in 0..sh {
        let d = row_sums[i] - mean;
        var += d * d;
        if i > 0 {
            let g = row_sums[i] - row_sums[i - 1];
            grad_energy += g * g;
        }
    }
    var + 0.35 * grad_energy
}

/// Estimate page rotation (up to ±15°) and 2-mode harmonic book-binding deflection via
/// coarse Radon/projection sweep + continuous Hooke-Jeeves coordinate pattern search, then unwarp
/// with edge-preserving Catmull-Rom bicubic resampling.
pub fn dewarp_page(img: &RgbImage) -> (RgbImage, DewarpEstimate) {
    let stride = (img.width().min(img.height()) / 220).clamp(2, 6);
    let (ink, sw, sh) = build_achromatic_ink_map(img, stride);
    let stride_f = stride as f32;

    let baseline_score = projection_sharpness(&ink, sw, sh, stride_f, 0.0, 0.0, 0.0);
    let mut best_skew = 0.0f32;
    let mut best_sym = 0.0f32;
    let mut best_asym = 0.0f32;
    let mut best_score = baseline_score;

    // Stage 1: Wide parallel Radon skew sweep in [-15°, +15°] (step 0.75°)
    let coarse_skew: (f32, f32) = (-20..=20)
        .into_par_iter()
        .map(|si| {
            let s = si as f32 * 0.75;
            let sc = projection_sharpness(&ink, sw, sh, stride_f, s, 0.0, 0.0);
            (s, sc)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0.0, baseline_score));

    if coarse_skew.1 > best_score {
        best_skew = coarse_skew.0;
        best_score = coarse_skew.1;
    }

    // Stage 2: Joint coarse sweep around best skew + symmetric curve amplitude in [-28, +28] px
    let s0 = best_skew;
    let ink_slice = ink.as_slice();
    let coarse_joint: (f32, f32, f32) = (-4..=4)
        .into_par_iter()
        .flat_map(|si| {
            let s = s0 + si as f32 * 0.35;
            (-5..=5)
                .map(move |ci| {
                    let c = ci as f32 * 5.5;
                    let sc = projection_sharpness(ink_slice, sw, sh, stride_f, s, c, 0.0);
                    (s, c, sc)
                })
                .collect::<Vec<_>>()
        })
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .unwrap_or((best_skew, 0.0, best_score));

    if coarse_joint.2 > best_score {
        best_skew = coarse_joint.0;
        best_sym = coarse_joint.1;
        best_score = coarse_joint.2;
    }

    // Stage 3: Continuous Hooke-Jeeves / Coordinate Pattern Search over (skew, sym_curve, asym_curve)
    let mut step_skew = 0.4f32;
    let mut step_sym = 4.0f32;
    let mut step_asym = 4.0f32;

    for _iter in 0..7 {
        let mut improved = false;

        for &dir in &[-1.0f32, 1.0] {
            let cand = (best_skew + dir * step_skew).clamp(-16.0, 16.0);
            let sc = projection_sharpness(&ink, sw, sh, stride_f, cand, best_sym, best_asym);
            if sc > best_score {
                best_score = sc;
                best_skew = cand;
                improved = true;
            }
        }
        for &dir in &[-1.0f32, 1.0] {
            let cand = (best_sym + dir * step_sym).clamp(-36.0, 36.0);
            let sc = projection_sharpness(&ink, sw, sh, stride_f, best_skew, cand, best_asym);
            if sc > best_score {
                best_score = sc;
                best_sym = cand;
                improved = true;
            }
        }
        for &dir in &[-1.0f32, 1.0] {
            let cand = (best_asym + dir * step_asym).clamp(-18.0, 18.0);
            // Small regularization penalty on higher-order asymmetric mode to avoid overfitting flat pages
            let sc = projection_sharpness(&ink, sw, sh, stride_f, best_skew, best_sym, cand) * 0.996;
            if sc > best_score {
                best_score = sc;
                best_asym = cand;
                improved = true;
            }
        }

        if !improved {
            step_skew *= 0.5;
            step_sym *= 0.5;
            step_asym *= 0.5;
        }
    }

    // Only apply resampling if continuous optimization yields genuine sharpness gain (> 3.5%)
    if best_score < baseline_score * 1.035
        || (best_skew.abs() < 0.18 && best_sym.abs() < 2.2 && best_asym.abs() < 2.2)
    {
        return (
            img.clone(),
            DewarpEstimate {
                skew_deg: 0.0,
                curve_amp_px: 0.0,
                curve_asym_px: 0.0,
            },
        );
    }

    let (w, h) = img.dimensions();
    let theta = best_skew.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;

    // Estimate paper border color from bright border percentiles instead of hardcoded RGB
    let mut border_r = Vec::with_capacity(256);
    let mut border_g = Vec::with_capacity(256);
    let mut border_b = Vec::with_capacity(256);
    for x in (0..w).step_by((w as usize / 64).max(1)) {
        for &y in &[2u32.min(h - 1), h.saturating_sub(3)] {
            let p = img.get_pixel(x, y).0;
            border_r.push(p[0]);
            border_g.push(p[1]);
            border_b.push(p[2]);
        }
    }
    border_r.sort_unstable();
    border_g.sort_unstable();
    border_b.sort_unstable();
    let paper_fill = if !border_r.is_empty() {
        let idx = (border_r.len() * 80 / 100).min(border_r.len() - 1);
        [border_r[idx], border_g[idx], border_b[idx]]
    } else {
        [250, 250, 248]
    };

    let rows: Vec<Vec<[u8; 3]>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let rx = dx * cos_t + dy * sin_t + cx;
                let ry = -dx * sin_t + dy * cos_t + cy;
                let nx = (rx / w as f32).clamp(0.0, 1.0);
                let sy = ry
                    + best_sym * (std::f32::consts::PI * nx).sin()
                    + best_asym * (2.0 * std::f32::consts::PI * nx).sin();

                if rx >= 1.0 && sy >= 1.0 && rx < (w - 2) as f32 && sy < (h - 2) as f32 {
                    row.push(sample_bicubic(img, rx, sy));
                } else {
                    row.push(paper_fill);
                }
            }
            row
        })
        .collect();

    let mut out = RgbImage::new(w, h);
    for (y, row) in rows.into_iter().enumerate() {
        for (x, rgb) in row.into_iter().enumerate() {
            out.put_pixel(x as u32, y as u32, Rgb(rgb));
        }
    }

    (
        out,
        DewarpEstimate {
            skew_deg: best_skew,
            curve_amp_px: best_sym,
            curve_asym_px: best_asym,
        },
    )
}
