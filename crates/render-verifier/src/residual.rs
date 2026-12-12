use image::{GrayImage, Luma, Rgb, RgbImage};
use rustfft::{num_complex::Complex, FftPlanner};

#[derive(Debug, Clone)]
pub struct ResidualMetrics {
    /// Overall normalized visual residual score in [0.0, 1.0] (0.0 = exact visual agreement).
    pub render_residual_score: f32,
    /// Mean Chamfer distance (px) from original ink to nearest rendered ink (missed text / occlusion).
    pub forward_chamfer_px: f32,
    /// Mean Chamfer distance (px) from rendered ink to nearest original ink (hallucinated text).
    pub backward_chamfer_px: f32,
    /// Stroke-tolerant (2px dilated) IoU between aligned rendered ink and original ink.
    pub edge_iou: f32,
    /// Ratio of rendered ink area vs original ink area.
    pub ink_area_ratio: f32,
    /// Detected FFT phase-correlation micro-alignment shift (dx, dy) in pixels.
    pub alignment_shift: (i32, i32),
    /// Color-coded residual heatmap: green = matched, red = unexplained original ink, blue = extra rendered ink.
    pub heatmap: RgbImage,
}

/// Extract a clean binary foreground ink mask (255 = ink, 0 = paper) from an RGB crop using
/// adaptive percentile background thresholding (robust to illumination gradients).
pub fn extract_foreground_ink_mask(crop: &RgbImage) -> GrayImage {
    let (w, h) = crop.dimensions();
    let mut lums = Vec::with_capacity((w * h) as usize);
    for p in crop.pixels() {
        let lum = (0.299 * p.0[0] as f32 + 0.587 * p.0[1] as f32 + 0.114 * p.0[2] as f32) as u8;
        lums.push(lum);
    }
    if lums.is_empty() {
        return GrayImage::new(w, h);
    }
    let mut sorted = lums.clone();
    sorted.sort_unstable();
    let bg_p85 = sorted[(sorted.len() * 85 / 100).min(sorted.len() - 1)] as f32;
    let fg_p05 = sorted[(sorted.len() * 5 / 100).min(sorted.len() - 1)] as f32;
    let contrast = (bg_p85 - fg_p05).max(1.0);
    let thresh = if contrast < 25.0 {
        // Low-contrast crop (nearly blank or solid blot)
        (bg_p85 - 20.0).max(90.0)
    } else {
        (bg_p85 - contrast * 0.42).clamp(60.0, 210.0)
    };

    let mut mask = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let lum = lums[(y * w + x) as usize] as f32;
            mask.put_pixel(x, y, Luma([if lum < thresh { 255 } else { 0 }]));
        }
    }
    mask
}

/// Bounding box `(x0, y0, width, height)` of foreground ink pixels (>128) in a binary mask.
pub fn ink_bounding_box(mask: &GrayImage) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = mask.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
    let mut count = 0u64;
    for y in 0..h {
        for x in 0..w {
            if mask.get_pixel(x, y).0[0] > 128 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                count += 1;
            }
        }
    }
    if count < 8 || x0 >= x1 || y0 >= y1 {
        None
    } else {
        Some((x0, y0, x1 - x0 + 1, y1 - y0 + 1))
    }
}

/// Simulate physical scanner degradation (PSF blur + optional stroke thickening) on the clean
/// rendered bitmap so it matches the stroke weight of the original scanned crop.
pub fn simulate_scan_degradation(rendered_gray: &GrayImage, orig_ink: &GrayImage) -> GrayImage {
    let (w, h) = rendered_gray.dimensions();
    let orig_ink_count = orig_ink.pixels().filter(|p| p.0[0] > 128).count() as f32;
    let synth_ink_count = rendered_gray.pixels().filter(|p| p.0[0] < 190).count() as f32;

    // Lightweight 5-tap separable Gaussian PSF blur (sigma ~ 0.85, zero external deps)
    let blurred = gaussian_blur_5tap(rendered_gray);
    let mut mask = GrayImage::new(w, h);
    let thresh = if orig_ink_count > synth_ink_count * 1.25 {
        215u8 // slightly thicker strokes to match ink spread / scan bleed
    } else {
        185u8
    };
    for y in 0..h {
        for x in 0..w {
            mask.put_pixel(
                x,
                y,
                Luma([if blurred.get_pixel(x, y).0[0] < thresh { 255 } else { 0 }]),
            );
        }
    }
    mask
}

fn gaussian_blur_5tap(src: &GrayImage) -> GrayImage {
    let (w, h) = (src.width() as i32, src.height() as i32);
    let kernel = [0.06136f32, 0.24477, 0.38774, 0.24477, 0.06136];
    let mut tmp = vec![0.0f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (x + ki as i32 - 2).clamp(0, w - 1) as u32;
                acc += src.get_pixel(sx, y as u32).0[0] as f32 * kw;
            }
            tmp[(y * w + x) as usize] = acc;
        }
    }
    let mut out = GrayImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = (y + ki as i32 - 2).clamp(0, h - 1);
                acc += tmp[(sy * w + x) as usize] * kw;
            }
            out.put_pixel(x as u32, y as u32, Luma([acc.round().clamp(0.0, 255.0) as u8]));
        }
    }
    out
}

/// 2D FFT Phase Correlation micro-alignment between original ink mask and simulated rendered mask.
/// Returns optimal `(dx, dy)` shift to apply to `synth_mask` (clamped to ±max_shift).
pub fn fft_phase_align(orig: &GrayImage, synth: &GrayImage, max_shift: i32) -> (i32, i32) {
    let (w, h) = orig.dimensions();
    let fw = (w as usize).next_power_of_two().clamp(32, 1024);
    let fh = (h as usize).next_power_of_two().clamp(32, 256);

    let mut a = vec![Complex::new(0.0f32, 0.0); fw * fh];
    let mut b = vec![Complex::new(0.0f32, 0.0); fw * fh];
    let copy_w = (w as usize).min(fw);
    let copy_h = (h as usize).min(fh);

    for y in 0..copy_h {
        for x in 0..copy_w {
            a[y * fw + x].re = orig.get_pixel(x as u32, y as u32).0[0] as f32 / 255.0;
            b[y * fw + x].re = synth.get_pixel(x as u32, y as u32).0[0] as f32 / 255.0;
        }
    }

    let mut planner = FftPlanner::<f32>::new();
    fft2d(&mut planner, &mut a, fw, fh, false);
    fft2d(&mut planner, &mut b, fw, fh, false);

    // Cross-power spectrum: (A * conj(B)) / (|A * conj(B)| + eps)
    let mut cps = vec![Complex::new(0.0f32, 0.0); fw * fh];
    for i in 0..(fw * fh) {
        let prod = a[i] * b[i].conj();
        let mag = prod.norm().max(1e-6);
        cps[i] = prod / mag;
    }

    fft2d(&mut planner, &mut cps, fw, fh, true);

    let mut best_val = f32::NEG_INFINITY;
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;

    for dy in -max_shift..=max_shift {
        let sy = dy.rem_euclid(fh as i32) as usize;
        for dx in -max_shift..=max_shift {
            let sx = dx.rem_euclid(fw as i32) as usize;
            let v = cps[sy * fw + sx].re;
            if v > best_val {
                best_val = v;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }
    (best_dx, best_dy)
}

fn fft2d(planner: &mut FftPlanner<f32>, buf: &mut [Complex<f32>], w: usize, h: usize, inverse: bool) {
    let row_fft = if inverse {
        planner.plan_fft_inverse(w)
    } else {
        planner.plan_fft_forward(w)
    };
    for y in 0..h {
        row_fft.process(&mut buf[y * w..(y + 1) * w]);
    }

    let col_fft = if inverse {
        planner.plan_fft_inverse(h)
    } else {
        planner.plan_fft_forward(h)
    };
    let mut col = vec![Complex::new(0.0f32, 0.0); h];
    for x in 0..w {
        for y in 0..h {
            col[y] = buf[y * w + x];
        }
        col_fft.process(&mut col);
        for y in 0..h {
            buf[y * w + x] = col[y];
        }
    }
}

pub fn shift_mask(mask: &GrayImage, dx: i32, dy: i32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        let sy = y as i32 - dy;
        if sy < 0 || sy >= h as i32 {
            continue;
        }
        for x in 0..w {
            let sx = x as i32 - dx;
            if sx < 0 || sx >= w as i32 {
                continue;
            }
            out.put_pixel(x, y, *mask.get_pixel(sx as u32, sy as u32));
        }
    }
    out
}

/// Fast 2-pass Chamfer (3-4 / L1-L2 approximation) distance transform on a binary mask (255 = feature).
fn chamfer_distance_transform(mask: &GrayImage) -> Vec<f32> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let inf = (w + h) as f32;
    let mut dist = vec![inf; w * h];
    for y in 0..h {
        for x in 0..w {
            if mask.get_pixel(x as u32, y as u32).0[0] > 128 {
                dist[y * w + x] = 0.0;
            }
        }
    }

    // Forward pass
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let mut d = dist[idx];
            if x > 0 {
                d = d.min(dist[idx - 1] + 1.0);
            }
            if y > 0 {
                d = d.min(dist[idx - w] + 1.0);
                if x > 0 {
                    d = d.min(dist[idx - w - 1] + 1.414);
                }
                if x + 1 < w {
                    d = d.min(dist[idx - w + 1] + 1.414);
                }
            }
            dist[idx] = d;
        }
    }

    // Backward pass
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let idx = y * w + x;
            let mut d = dist[idx];
            if x + 1 < w {
                d = d.min(dist[idx + 1] + 1.0);
            }
            if y + 1 < h {
                d = d.min(dist[idx + w] + 1.0);
                if x + 1 < w {
                    d = d.min(dist[idx + w + 1] + 1.414);
                }
                if x > 0 {
                    d = d.min(dist[idx + w - 1] + 1.414);
                }
            }
            dist[idx] = d;
        }
    }
    dist
}

/// Dilate binary ink mask by `radius` pixels (Chebyshev neighborhood) for font-tolerant Edge IoU.
fn dilate_binary(mask: &GrayImage, radius: i32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            if mask.get_pixel(x, y).0[0] > 128 {
                let y0 = (y as i32 - radius).max(0) as u32;
                let y1 = (y as i32 + radius).min(h as i32 - 1) as u32;
                let x0 = (x as i32 - radius).max(0) as u32;
                let x1 = (x as i32 + radius).min(w as i32 - 1) as u32;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        out.put_pixel(nx, ny, Luma([255]));
                    }
                }
            }
        }
    }
    out
}

/// Compute FFT-aligned bidirectional Chamfer distance, stroke-tolerant Edge IoU, area consistency,
/// and color-coded residual heatmap between original ink mask and simulated reverse-rendered ink.
pub fn compute_visual_residual(orig_ink: &GrayImage, synth_ink: &GrayImage) -> ResidualMetrics {
    let (w, h) = orig_ink.dimensions();
    let (dx, dy) = fft_phase_align(orig_ink, synth_ink, 14);
    let aligned = shift_mask(synth_ink, dx, dy);

    let dt_orig = chamfer_distance_transform(orig_ink);
    let dt_synth = chamfer_distance_transform(&aligned);

    let mut fwd_sum = 0.0f64;
    let mut orig_cnt = 0u64;
    let mut bwd_sum = 0.0f64;
    let mut synth_cnt = 0u64;

    let wu = w as usize;
    for y in 0..h as usize {
        for x in 0..wu {
            let idx = y * wu + x;
            let o = orig_ink.get_pixel(x as u32, y as u32).0[0] > 128;
            let s = aligned.get_pixel(x as u32, y as u32).0[0] > 128;
            if o {
                fwd_sum += dt_synth[idx] as f64;
                orig_cnt += 1;
            }
            if s {
                bwd_sum += dt_orig[idx] as f64;
                synth_cnt += 1;
            }
        }
    }

    let line_h = h.max(16) as f32;
    let forward_chamfer_px = if orig_cnt > 0 {
        (fwd_sum / orig_cnt as f64) as f32
    } else {
        line_h
    };
    let backward_chamfer_px = if synth_cnt > 0 {
        (bwd_sum / synth_cnt as f64) as f32
    } else {
        line_h
    };

    // Scale-adaptive stroke dilation: 1px for standard-DPI lines (h <= 64px) preserves fine glyph
    // shape & case sensitivity (a/A, t/T, b/6, ^/~), 2px for 600 DPI crops absorbs thick strokes.
    let dil_radius = if h <= 64 { 1 } else { 2 };
    let orig_dil = dilate_binary(orig_ink, dil_radius);
    let synth_dil = dilate_binary(&aligned, dil_radius);
    let mut inter_o = 0u64;
    let mut inter_s = 0u64;
    let mut exact_inter = 0u64;
    let mut exact_union = 0u64;
    for y in 0..h {
        for x in 0..w {
            let o = orig_ink.get_pixel(x, y).0[0] > 128;
            let s = aligned.get_pixel(x, y).0[0] > 128;
            if o && s {
                exact_inter += 1;
            }
            if o || s {
                exact_union += 1;
            }
            if o && synth_dil.get_pixel(x, y).0[0] > 128 {
                inter_o += 1;
            }
            if s && orig_dil.get_pixel(x, y).0[0] > 128 {
                inter_s += 1;
            }
        }
    }
    let recall = inter_o as f32 / orig_cnt.max(1) as f32;
    let precision = inter_s as f32 / synth_cnt.max(1) as f32;
    let dilated_iou = if recall + precision > 1e-6 {
        (recall * precision) / (recall + precision - recall * precision).max(1e-6)
    } else {
        0.0
    };
    let exact_iou = exact_inter as f32 / exact_union.max(1) as f32;
    let edge_iou = (0.72 * dilated_iou + 0.28 * exact_iou).clamp(0.0, 1.0);

    let ink_area_ratio = synth_cnt as f32 / orig_cnt.max(1) as f32;
    // Normalized Chamfer penalty (as fraction of character height ~ 0.55 * line_h)
    let char_h = (line_h * 0.55).max(12.0);
    let bidir_chamfer = (forward_chamfer_px.max(backward_chamfer_px) * 0.65
        + 0.35 * (forward_chamfer_px + backward_chamfer_px) * 0.5)
        / char_h;
    let area_mismatch = (ink_area_ratio.max(0.05).ln().abs() / 1.5).clamp(0.0, 1.0);

    let render_residual_score =
        (0.42 * bidir_chamfer.clamp(0.0, 1.0) + 0.43 * (1.0 - edge_iou) + 0.15 * area_mismatch)
            .clamp(0.0, 1.0);

    // Build visual residual heatmap overlay
    let mut heatmap = RgbImage::from_pixel(w, h, Rgb([250, 250, 248]));
    for y in 0..h {
        for x in 0..w {
            let o = orig_ink.get_pixel(x, y).0[0] > 128;
            let s = aligned.get_pixel(x, y).0[0] > 128;
            let o_near = orig_dil.get_pixel(x, y).0[0] > 128;
            let s_near = synth_dil.get_pixel(x, y).0[0] > 128;
            let px = match (o, s) {
                (true, true) => Rgb([26, 148, 92]),                 // exact matched stroke (emerald)
                (true, false) if s_near => Rgb([92, 184, 132]),     // within 2px tolerance (soft green)
                (false, true) if o_near => Rgb([92, 184, 132]),     // within 2px tolerance (soft green)
                (true, false) => Rgb([225, 45, 58]),                // unexplained original ink (crimson: missed/blot)
                (false, true) => Rgb([42, 108, 232]),               // unexplained rendered ink (cobalt: hallucination)
                (false, false) => Rgb([250, 250, 248]),             // clean paper
            };
            heatmap.put_pixel(x, y, px);
        }
    }

    ResidualMetrics {
        render_residual_score,
        forward_chamfer_px,
        backward_chamfer_px,
        edge_iou,
        ink_area_ratio,
        alignment_shift: (dx, dy),
        heatmap,
    }
}
