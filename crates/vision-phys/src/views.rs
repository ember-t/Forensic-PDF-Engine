use crate::dewarp::{dewarp_page, sample_bicubic, DewarpEstimate};
use doc_ir::BBoxNorm;
use image::{GrayImage, Luma, Rgb, RgbImage};
use rayon::prelude::*;

/// Four complementary non-destructive physical views of a page plus measured continuous optical signals.
#[derive(Debug, Clone)]
pub struct PhysicalViewSet {
    pub dewarp: DewarpEstimate,
    /// Geometrically dewarped full-color original image.
    pub view_raw: RgbImage,
    /// Data-driven Beer-Lambert SVD/NNLS chromatic-unmixed view (removes ANY color stamp, watermark, pen, or highlighter).
    pub view_destamp: RgbImage,
    /// Local illumination-normalized view removing spine shadows, yellowing & faint reverse bleed-through.
    pub view_illum_norm: RgbImage,
    /// Continuous measured chromatic stain energy in [0.0, 1.0] (data-driven, hue-agnostic).
    pub chromatic_stain_energy: f32,
}

/// Compute Otsu's optimal adaptive threshold maximizing inter-class variance on an 8-bit luminance histogram.
/// Eliminates arbitrary hardcoded luma thresholds across scans of varying contrast and exposure.
pub fn otsu_threshold_rgb(img: &RgbImage) -> u8 {
    let mut hist = [0u64; 256];
    let mut total = 0u64;
    for p in img.pixels() {
        let luma = ((p.0[0] as u32 * 299 + p.0[1] as u32 * 587 + p.0[2] as u32 * 114) / 1000) as usize;
        hist[luma.min(255)] += 1;
        total += 1;
    }
    if total == 0 {
        return 160;
    }
    let mut sum_all = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += i as f64 * c as f64;
    }
    let mut sum_bg = 0.0f64;
    let mut weight_bg = 0.0f64;
    let mut max_var = -1.0f64;
    let mut best_t = 160u8;

    for (t, &c) in hist.iter().enumerate() {
        weight_bg += c as f64;
        if weight_bg <= 0.0 {
            continue;
        }
        let weight_fg = total as f64 - weight_bg;
        if weight_fg <= 0.0 {
            break;
        }
        sum_bg += t as f64 * c as f64;
        let mean_bg = sum_bg / weight_bg;
        let mean_fg = (sum_all - sum_bg) / weight_fg;
        let diff = mean_bg - mean_fg;
        let between_var = weight_bg * weight_fg * diff * diff;
        if between_var > max_var {
            max_var = between_var;
            best_t = t as u8;
        }
    }
    best_t.clamp(70, 215)
}

/// Synthesize all core physical views in parallel without destructive hard binarization.
pub fn synthesize_physical_views(raw_page: &RgbImage) -> PhysicalViewSet {
    let (view_raw, dewarp) = dewarp_page(raw_page);
    let ((view_destamp, chromatic_stain_energy), view_illum_norm) = rayon::join(
        || build_beer_lambert_svd_unmixed_view(&view_raw),
        || build_illum_norm_view(&view_raw),
    );
    PhysicalViewSet {
        dewarp,
        view_raw,
        view_destamp,
        view_illum_norm,
        chromatic_stain_energy,
    }
}

/// Estimate smooth local paper background illumination field via coarse-grid chromatic-filtered
/// high-percentile estimation + bilinear upsampling. Hue-agnostic: filters out ANY highly chromatic
/// stamp/watermark pixel (regardless of whether red, green, blue, purple, cyan, or yellow) before
/// computing local paper white luminance.
fn estimate_background_field(img: &RgbImage, block: u32) -> (Vec<[f32; 3]>, usize, usize, u32) {
    let (w, h) = img.dimensions();
    let gw = (w.div_ceil(block)).max(2) as usize;
    let gh = (h.div_ceil(block)).max(2) as usize;

    let grid: Vec<[f32; 3]> = (0..gh)
        .into_par_iter()
        .flat_map(|gy| {
            let y0 = (gy as u32 * block).min(h - 1);
            let y1 = ((gy as u32 + 1) * block).min(h);
            (0..gw)
                .map(|gx| {
                    let x0 = (gx as u32 * block).min(w - 1);
                    let x1 = ((gx as u32 + 1) * block).min(w);
                    let mut rs = Vec::with_capacity(64);
                    let mut gs = Vec::with_capacity(64);
                    let mut bs = Vec::with_capacity(64);
                    let step = 3u32;
                    let mut y = y0;
                    while y < y1 {
                        let mut x = x0;
                        while x < x1 {
                            let p = img.get_pixel(x, y).0;
                            let max_c = p[0].max(p[1]).max(p[2]) as i32;
                            let min_c = p[0].min(p[1]).min(p[2]) as i32;
                            // Hue-agnostic chroma filter: exclude ANY strongly colored stamp/watermark
                            if (max_c - min_c) < 42 {
                                rs.push(p[0]);
                                gs.push(p[1]);
                                bs.push(p[2]);
                            }
                            x += step;
                        }
                        y += step;
                    }
                    if rs.is_empty() {
                        // Fallback: sample brightest pixels in the block
                        let mut y2 = y0;
                        while y2 < y1 {
                            let mut x2 = x0;
                            while x2 < x1 {
                                let p = img.get_pixel(x2, y2).0;
                                rs.push(p[0]);
                                gs.push(p[1]);
                                bs.push(p[2]);
                                x2 += step;
                            }
                            y2 += step;
                        }
                    }
                    if rs.is_empty() {
                        return [235.0, 235.0, 232.0];
                    }
                    rs.sort_unstable();
                    gs.sort_unstable();
                    bs.sort_unstable();
                    let idx = ((rs.len() as f32 * 0.88) as usize).min(rs.len() - 1);
                    [
                        (rs[idx] as f32).max(60.0),
                        (gs[idx] as f32).max(60.0),
                        (bs[idx] as f32).max(60.0),
                    ]
                })
                .collect::<Vec<_>>()
        })
        .collect();

    // Smooth 3x3 box pass over coarse grid to eliminate block seams
    let mut smooth = grid.clone();
    for gy in 0..gh {
        for gx in 0..gw {
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let ny = (gy as i32 + dy).clamp(0, gh as i32 - 1) as usize;
                    let nx = (gx as i32 + dx).clamp(0, gw as i32 - 1) as usize;
                    let v = grid[ny * gw + nx];
                    sum[0] += v[0];
                    sum[1] += v[1];
                    sum[2] += v[2];
                    cnt += 1.0;
                }
            }
            smooth[gy * gw + gx] = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt];
        }
    }

    (smooth, gw, gh, block)
}

#[inline]
fn sample_bg(grid: &[[f32; 3]], gw: usize, gh: usize, block: u32, x: u32, y: u32) -> [f32; 3] {
    let gx = (x as f32 / block as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
    let gy = (y as f32 / block as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
    let x0 = gx.floor() as usize;
    let y0 = gy.floor() as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let fx = gx - x0 as f32;
    let fy = gy - y0 as f32;

    let c00 = grid[y0 * gw + x0];
    let c10 = grid[y0 * gw + x1];
    let c01 = grid[y1 * gw + x0];
    let c11 = grid[y1 * gw + x1];

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = c00[c] * (1.0 - fx) + c10[c] * fx;
        let bot = c01[c] * (1.0 - fx) + c11[c] * fx;
        out[c] = (top * (1.0 - fy) + bot * fy).max(40.0);
    }
    out
}

/// Data-Driven Beer-Lambert Optical Density SVD/NNLS Unmixing (`View_DeStamp`).
///
/// ZERO hardcoded color names or RGB hue branches!
/// Physics & Linear Algebra:
/// 1. Compute local paper reflectance `r_c = I_c / B_c` and transform to Beer-Lambert Optical Density:
///    `d_c = -ln(clamp(r_c, 0.015, 1.0)) >= 0`.
/// 2. True dark neutral text (carbon ink) absorbs all channels approximately equally along the
///    achromatic unit axis `u0 = (1, 1, 1) / sqrt(3)`, whereas ANY colored stamp, watermark, pen,
///    or highlighter lies on a chromatic absorption vector `u1` with a non-zero component orthogonal
///    to `u0` (i.e. at least one channel has low optical density / high transmittance!).
/// 3. Estimate the dominant page chromatic stain vector `u1` directly from the page's high-chroma
///    pixels via 3x3 covariance Power Iteration (principal singular vector in Beer-Lambert OD space).
/// 4. Solve exact 2x2 Non-Negative Least Squares (NNLS): `min_{a0, a1 >= 0} ||d - a0*u0 - a1*u1||^2`,
///    and blend smoothly with the min-OD bound `min(d_r, d_g, d_b) * sqrt(3)` for secondary stain hues
///    (handling multi-color pages with e.g. BOTH a red stamp AND a purple/teal watermark simultaneously!).
/// 5. Reconstruct pure carbon-ink reflectance `R_ink = exp(-a_ink / sqrt(3))` with continuous anti-aliased edges.
fn build_beer_lambert_svd_unmixed_view(img: &RgbImage) -> (RgbImage, f32) {
    let (w, h) = img.dimensions();
    let (bg_grid, gw, gh, block) = estimate_background_field(img, 48);
    const INV_SQRT3: f32 = 0.577_350_26;

    // Pass 1: Estimate dominant chromatic stain vector u1 in Beer-Lambert OD space via Power-Iteration SVD
    let step = 4u32;
    let mut cov = [[0.0f64; 3]; 3];
    let mut stain_sum = [0.0f64; 3];
    let mut chroma_px_count = 0u64;
    let mut sampled_total = 0u64;

    let mut y = 0u32;
    while y < h {
        let mut x = 0u32;
        while x < w {
            sampled_total += 1;
            let p = img.get_pixel(x, y).0;
            let bg = sample_bg(&bg_grid, gw, gh, block, x, y);
            let rn = (p[0] as f32 / bg[0]).clamp(0.015, 1.0);
            let gn = (p[1] as f32 / bg[1]).clamp(0.015, 1.0);
            let bn = (p[2] as f32 / bg[2]).clamp(0.015, 1.0);
            let chroma = rn.max(gn).max(bn) - rn.min(gn).min(bn);
            if chroma > 0.16 {
                let d = [-rn.ln() as f64, -gn.ln() as f64, -bn.ln() as f64];
                // Subtract baseline minimum channel so stain direction captures pure chromatic dye
                let d_min = d[0].min(d[1]).min(d[2]);
                let s = [d[0] - d_min, d[1] - d_min, d[2] - d_min];
                let norm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if norm > 0.08 {
                    chroma_px_count += 1;
                    for i in 0..3 {
                        stain_sum[i] += s[i];
                        for j in 0..3 {
                            cov[i][j] += s[i] * s[j];
                        }
                    }
                }
            }
            x += step;
        }
        y += step;
    }

    let stain_energy = (chroma_px_count as f32 / sampled_total.max(1) as f32 * 8.0).clamp(0.0, 1.0);

    // Power iteration for principal chromatic dye singular vector u1 (non-negative octant)
    let mut u1 = [0.0f32; 3];
    let has_dominant_stain = if chroma_px_count >= 16 {
        let mut v = [stain_sum[0], stain_sum[1], stain_sum[2]];
        let n0 = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
        v = [v[0] / n0, v[1] / n0, v[2] / n0];
        for _ in 0..8 {
            let mut nxt = [0.0f64; 3];
            for i in 0..3 {
                nxt[i] = cov[i][0] * v[0] + cov[i][1] * v[1] + cov[i][2] * v[2];
            }
            let n = (nxt[0] * nxt[0] + nxt[1] * nxt[1] + nxt[2] * nxt[2]).sqrt().max(1e-9);
            v = [nxt[0] / n, nxt[1] / n, nxt[2] / n];
        }
        // Ensure non-negative Beer-Lambert absorption direction
        u1 = [v[0].abs() as f32, v[1].abs() as f32, v[2].abs() as f32];
        let norm = (u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]).sqrt().max(1e-6);
        u1 = [u1[0] / norm, u1[1] / norm, u1[2] / norm];
        true
    } else {
        false
    };

    // Precompute Gram matrix terms for 2x2 NNLS between u0 = (1,1,1)/sqrt(3) and u1
    let g01 = (u1[0] + u1[1] + u1[2]) * INV_SQRT3;
    let det = (1.0 - g01 * g01).max(1e-4);

    // Pass 2: Parallel pixel-wise Beer-Lambert NNLS unmixing
    let rows: Vec<Vec<[u8; 3]>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                let p = img.get_pixel(x, y).0;
                let bg = sample_bg(&bg_grid, gw, gh, block, x, y);

                let rn = (p[0] as f32 / bg[0]).clamp(0.015, 1.05);
                let gn = (p[1] as f32 / bg[1]).clamp(0.015, 1.05);
                let bn = (p[2] as f32 / bg[2]).clamp(0.015, 1.05);

                let max_c = rn.max(gn).max(bn).min(1.0);
                let min_c = rn.min(gn).min(bn).min(1.0);
                let chroma = (max_c - min_c).max(0.0);
                let luma_neutral = (0.299 * rn + 0.587 * gn + 0.114 * bn).clamp(0.0, 1.0);

                // Smooth chromaticity gate: zero effect on clean neutral ink, full physical unmixing on stained regions
                let chroma_weight = ((chroma - 0.08) / 0.18).clamp(0.0, 1.0);

                let clean_reflectance = if chroma_weight > 0.01 {
                    let dr = -rn.min(1.0).ln();
                    let dg = -gn.min(1.0).ln();
                    let db = -bn.min(1.0).ln();

                    // Universal multi-hue Beer-Lambert bound: achromatic ink density <= min_c(d_c) * sqrt(3)
                    let d_min = dr.min(dg).min(db);
                    let r_universal = (-d_min).exp().clamp(0.0, 1.0);

                    let r_unmixed = if has_dominant_stain {
                        // Exact 2x2 NNLS: solve [1, g01; g01, 1] [a0; a1] = [u0·d; u1·d]
                        let b0 = (dr + dg + db) * INV_SQRT3;
                        let b1 = u1[0] * dr + u1[1] * dg + u1[2] * db;
                        let mut a0 = (b0 - g01 * b1) / det;
                        let a1 = (b1 - g01 * b0) / det;
                        if a1 < 0.0 {
                            a0 = b0.max(0.0);
                        } else if a0 < 0.0 {
                            a0 = 0.0;
                        }
                        // Compute NNLS residual to detect secondary stain hues orthogonal to primary u1
                        let a1_pos = a1.max(0.0);
                        let res0 = dr - a0 * INV_SQRT3 - a1_pos * u1[0];
                        let res1 = dg - a0 * INV_SQRT3 - a1_pos * u1[1];
                        let res2 = db - a0 * INV_SQRT3 - a1_pos * u1[2];
                        let nnls_err = (res0 * res0 + res1 * res1 + res2 * res2).sqrt();
                        let r_nnls = (-(a0 * INV_SQRT3)).exp().clamp(0.0, 1.0);
                        // If secondary hue is present (high NNLS residual), smoothly favor r_universal
                        let sec_w = (nnls_err * 2.5).clamp(0.0, 1.0);
                        r_nnls * (1.0 - sec_w) + r_universal * sec_w
                    } else {
                        r_universal
                    };

                    // Normalize contrast slightly under heavy translucent dye while preserving strokes
                    let r_boosted = ((r_unmixed - 0.06) / 0.88).clamp(0.0, 1.0);
                    luma_neutral * (1.0 - chroma_weight) + r_boosted * chroma_weight
                } else {
                    luma_neutral
                };

                let shaped = soft_bleed_suppress(clean_reflectance);
                let v = (shaped * 255.0).round().clamp(0.0, 255.0) as u8;
                row.push([v, v, v]);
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
    (out, stain_energy)
}

/// `View_IllumNorm`: Local illumination normalization removing spine shadows, yellowing,
/// and faint reverse-page bleed-through while preserving color fidelity & continuous stroke edges.
fn build_illum_norm_view(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let (bg_grid, gw, gh, block) = estimate_background_field(img, 48);

    let rows: Vec<Vec<[u8; 3]>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                let p = img.get_pixel(x, y).0;
                let bg = sample_bg(&bg_grid, gw, gh, block, x, y);
                let mut out_rgb = [0u8; 3];
                for c in 0..3 {
                    let norm = (p[c] as f32 / bg[c]).clamp(0.0, 1.05);
                    let shaped = soft_bleed_suppress(norm);
                    out_rgb[c] = (shaped * 255.0).round().clamp(0.0, 255.0) as u8;
                }
                row.push(out_rgb);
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
    out
}

#[inline]
fn soft_bleed_suppress(r: f32) -> f32 {
    let t = ((r - 0.14) / 0.70).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    0.45 * t + 0.55 * smooth
}

/// `View_HighResCrop`: Extract a normalized bounding box, upscale by `scale_factor` (2x–4x) via
/// edge-preserving bicubic interpolation, and apply gentle unsharp masking for dense/small typography.
pub fn make_high_res_crop(img: &RgbImage, bbox: BBoxNorm, scale_factor: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let (rx, ry, rw, rh) = bbox.to_pixel_rect(w, h);
    let sf = scale_factor.clamp(1.0, 4.0);
    let out_w = ((rw as f32 * sf).round() as u32).clamp(16, 4096);
    let out_h = ((rh as f32 * sf).round() as u32).clamp(16, 2048);

    let mut up = RgbImage::new(out_w, out_h);
    for y in 0..out_h {
        let sy = ry as f32 + (y as f32 + 0.5) / sf - 0.5;
        for x in 0..out_w {
            let sx = rx as f32 + (x as f32 + 0.5) / sf - 0.5;
            up.put_pixel(x, y, Rgb(sample_bicubic(img, sx, sy)));
        }
    }

    let mut sharp = up.clone();
    for y in 1..out_h.saturating_sub(1) {
        for x in 1..out_w.saturating_sub(1) {
            let center = up.get_pixel(x, y).0;
            let mut blur = [0.0f32; 3];
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let p = up.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32).0;
                    blur[0] += p[0] as f32;
                    blur[1] += p[1] as f32;
                    blur[2] += p[2] as f32;
                }
            }
            let mut out = [0u8; 3];
            for c in 0..3 {
                let b = blur[c] / 9.0;
                let v = center[c] as f32 + 0.35 * (center[c] as f32 - b);
                out[c] = v.round().clamp(0.0, 255.0) as u8;
            }
            sharp.put_pixel(x, y, Rgb(out));
        }
    }
    sharp
}

/// Detect text-line regions in reading order via Recursive XY-Cut multi-column decomposition
/// (delegated to `crate::layout::detect_reading_order_lines`).
pub fn detect_text_line_regions(clean_view: &RgbImage, exclude_boxes: &[BBoxNorm]) -> Vec<BBoxNorm> {
    crate::layout::detect_reading_order_lines(clean_view, exclude_boxes)
        .into_iter()
        .map(|l| l.bbox_norm)
        .collect()
}

/// Quantitative Peak Signal-to-Noise Ratio (dB) between two images of identical size.
pub fn compute_psnr(reference: &RgbImage, candidate: &RgbImage) -> f64 {
    let (w, h) = reference.dimensions();
    let mut mse = 0.0f64;
    let total = (w as f64 * h as f64 * 3.0).max(1.0);
    for y in 0..h.min(candidate.height()) {
        for x in 0..w.min(candidate.width()) {
            let r = reference.get_pixel(x, y).0;
            let c = candidate.get_pixel(x, y).0;
            for ch in 0..3 {
                let d = r[ch] as f64 - c[ch] as f64;
                mse += d * d;
            }
        }
    }
    mse /= total;
    if mse <= 1e-12 {
        return 99.0;
    }
    10.0 * (255.0 * 255.0 / mse).log10()
}

/// Quantitative Foreground Ink IoU comparing dark ink pixels (`luma < threshold`) of candidate vs clean reference.
pub fn compute_foreground_iou(reference: &RgbImage, candidate: &RgbImage, threshold: u8) -> f64 {
    let (w, h) = reference.dimensions();
    let mut inter = 0u64;
    let mut uni = 0u64;
    for y in 0..h.min(candidate.height()) {
        for x in 0..w.min(candidate.width()) {
            let r = reference.get_pixel(x, y).0;
            let c = candidate.get_pixel(x, y).0;
            let rl = ((r[0] as u32 * 3 + r[1] as u32 * 6 + r[2] as u32) / 10) as u8;
            let cl = ((c[0] as u32 * 3 + c[1] as u32 * 6 + c[2] as u32) / 10) as u8;
            let r_ink = rl < threshold;
            let c_ink = cl < threshold;
            if r_ink && c_ink {
                inter += 1;
            }
            if r_ink || c_ink {
                uni += 1;
            }
        }
    }
    if uni == 0 {
        1.0
    } else {
        inter as f64 / uni as f64
    }
}

/// Convert GrayImage to RgbImage convenience helper.
pub fn gray_to_rgb(g: &GrayImage) -> RgbImage {
    let (w, h) = g.dimensions();
    let mut out = RgbImage::new(w, h);
    for (x, y, Luma([v])) in g.enumerate_pixels() {
        out.put_pixel(x, y, Rgb([*v, *v, *v]));
    }
    out
}
