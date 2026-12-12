//! Cross-Page "Lucky Imaging" Glyph Archaeology (`rustfft` + `rayon`).
//! Segments repeated glyph connected components across multi-page scans, clusters visually
//! congruent glyph families, estimates subpixel translations via 2D FFT phase correlation
//! with parabolic peak interpolation, and fuses Top-K sharpest instances onto a 2x super-resolved
//! median prototype to eliminate random speckle noise, low-DPI quantization, and stroke dropouts.
use image::{imageops::FilterType, GrayImage, Luma};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// A single segmented glyph occurrence extracted from a document page.
#[derive(Debug, Clone)]
pub struct GlyphInstance {
    pub id: usize,
    pub page_index: usize,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    /// Grayscale patch (255 = paper, 0 = ink) with 2px border padding.
    pub patch: GrayImage,
    /// Laplacian variance sharpness score (higher = sharper strokes).
    pub sharpness: f32,
    /// Unit-normalized 16x16 inverted-ink feature vector for fast cosine clustering.
    pub feature: [f32; 256],
}

/// A cross-page cluster of visually matching glyph occurrences.
#[derive(Debug, Clone)]
pub struct GlyphCluster {
    pub cluster_id: usize,
    pub member_indices: Vec<usize>,
    pub prototype_2x: GrayImage,
    pub mean_sharpness: f32,
    pub distinct_pages: usize,
}

/// Summary telemetry for reporting in audit JSON and benchmarks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchaeologyReport {
    pub total_glyphs_extracted: usize,
    pub total_clusters: usize,
    pub multi_occurrence_clusters: usize,
    pub cross_page_clusters: usize,
    pub reconstructed_glyph_count: usize,
}

/// Full cross-page Lucky Imaging output.
pub struct ArchaeologyOutput {
    pub instances: Vec<GlyphInstance>,
    pub clusters: Vec<GlyphCluster>,
    pub enhanced_pages: Vec<GrayImage>,
    pub report: ArchaeologyReport,
}

/// Run end-to-end cross-page Lucky Imaging across a sequence of grayscale document pages.
pub fn run_cross_page_lucky_imaging(pages: &[GrayImage]) -> ArchaeologyOutput {
    // 1. Segment glyph connected components in parallel across all pages
    let per_page: Vec<Vec<GlyphInstance>> = pages
        .par_iter()
        .enumerate()
        .map(|(p_idx, gray)| extract_page_glyphs(gray, p_idx))
        .collect();

    let mut instances: Vec<GlyphInstance> = Vec::new();
    for mut list in per_page {
        for inst in &mut list {
            inst.id = instances.len();
            instances.push(inst.clone());
        }
    }

    // 2. Cluster repeated glyph families across all pages (high cosine threshold prevents merging distinct letters!)
    let raw_clusters = cluster_glyphs(&instances, 0.89);

    // 3. Fuse Top-K sharpest instances per cluster via 2D FFT subpixel phase correlation onto a 2x super-res grid
    let clusters: Vec<GlyphCluster> = raw_clusters
        .into_par_iter()
        .enumerate()
        .map(|(cid, members)| {
            let prototype_2x = fuse_lucky_prototype(&instances, &members, 12);
            let mean_sharpness = members
                .iter()
                .map(|&i| instances[i].sharpness)
                .sum::<f32>()
                / members.len().max(1) as f32;
            let mut page_set: Vec<usize> = members.iter().map(|&i| instances[i].page_index).collect();
            page_set.sort_unstable();
            page_set.dedup();
            GlyphCluster {
                cluster_id: cid,
                member_indices: members,
                prototype_2x,
                mean_sharpness,
                distinct_pages: page_set.len(),
            }
        })
        .collect();

    // 4. Reconstruct denoised / super-resolved pages:
    //    (a) Suppress isolated salt-and-pepper background noise speckles outside text strokes
    //    (b) Project multi-occurrence super-resolved Lucky Imaging prototypes onto each matched glyph
    let mut enhanced_pages: Vec<GrayImage> = pages
        .par_iter()
        .map(|p| suppress_isolated_background_noise(p))
        .collect();
    let mut reconstructed_glyph_count = 0usize;

    for cluster in &clusters {
        if cluster.member_indices.len() < 3 {
            continue;
        }
        for &idx in &cluster.member_indices {
            let inst = &instances[idx];
            let page = &mut enhanced_pages[inst.page_index];
            stamp_prototype_onto_page(page, inst, &cluster.prototype_2x);
            reconstructed_glyph_count += 1;
        }
    }

    let multi_occurrence_clusters = clusters.iter().filter(|c| c.member_indices.len() >= 3).count();
    let cross_page_clusters = clusters.iter().filter(|c| c.distinct_pages >= 2).count();

    let report = ArchaeologyReport {
        total_glyphs_extracted: instances.len(),
        total_clusters: clusters.len(),
        multi_occurrence_clusters,
        cross_page_clusters,
        reconstructed_glyph_count,
    };

    ArchaeologyOutput {
        instances,
        clusters,
        enhanced_pages,
        report,
    }
}

/// Gently lift random paper background grain & isolated 1px speckles without blurring glyph strokes.
fn suppress_isolated_background_noise(src: &GrayImage) -> GrayImage {
    let (w, h) = src.dimensions();
    let mut out = src.clone();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let c = src.get_pixel(x, y).0[0];
            if c > 195 {
                // Bright paper background with Gaussian grain -> pull gently toward clean paper white
                let mut sum = 0u32;
                let mut dark_neighbors = 0u8;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let v = src.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32).0[0];
                        sum += v as u32;
                        if v < 170 {
                            dark_neighbors += 1;
                        }
                    }
                }
                if dark_neighbors == 0 {
                    let mean = (sum / 9) as u8;
                    out.put_pixel(x, y, Luma([mean.max(248)]));
                }
            } else if c < 150 {
                // Isolated dark salt-and-pepper speckle (0-1 dark 8-neighbors) -> replace with median of neighbors
                let mut dark_neighbors = 0u8;
                let mut nvals = [0u8; 8];
                let mut k = 0usize;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let v = src.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32).0[0];
                        nvals[k] = v;
                        k += 1;
                        if v < 175 {
                            dark_neighbors += 1;
                        }
                    }
                }
                if dark_neighbors <= 1 {
                    nvals.sort_unstable();
                    out.put_pixel(x, y, Luma([nvals[5].max(245)]));
                }
            }
        }
    }
    out
}

/// Extract glyph connected components from a single grayscale page using adaptive thresholding + 8-connected BFS.
pub fn extract_page_glyphs(gray: &GrayImage, page_index: usize) -> Vec<GlyphInstance> {
    let (w, h) = gray.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let mut lums: Vec<u8> = gray.pixels().map(|p| p.0[0]).collect();
    if lums.is_empty() {
        return Vec::new();
    }
    lums.sort_unstable();
    let p85 = lums[(lums.len() * 85 / 100).min(lums.len() - 1)] as f32;
    let p02 = lums[(lums.len() * 2 / 100).min(lums.len() - 1)] as f32;
    let thresh = (p85 - (p85 - p02).max(20.0) * 0.42).clamp(70.0, 210.0) as u8;

    let mut visited = vec![false; wu * hu];
    let mut queue = VecDeque::new();
    let mut instances = Vec::new();

    for y in 0..hu {
        for x in 0..wu {
            let idx = y * wu + x;
            if visited[idx] || gray.get_pixel(x as u32, y as u32).0[0] >= thresh {
                continue;
            }
            visited[idx] = true;
            queue.push_back((x, y));

            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
            let mut area = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                area += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);

                let ny0 = cy.saturating_sub(1);
                let ny1 = (cy + 1).min(hu - 1);
                let nx0 = cx.saturating_sub(1);
                let nx1 = (cx + 1).min(wu - 1);
                for ny in ny0..=ny1 {
                    for nx in nx0..=nx1 {
                        let nidx = ny * wu + nx;
                        if !visited[nidx] && gray.get_pixel(nx as u32, ny as u32).0[0] < thresh {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (x1 - x0 + 1) as u32;
            let bh = (y1 - y0 + 1) as u32;
            // Filter out tiny random noise speckles and giant borders/lines
            if bw >= 5 && bh >= 7 && bw <= 64 && bh <= 72 && area >= 12 {
                let px0 = (x0 as u32).saturating_sub(2);
                let py0 = (y0 as u32).saturating_sub(2);
                let px1 = (x1 as u32 + 3).min(w);
                let py1 = (y1 as u32 + 3).min(h);
                let pw = px1 - px0;
                let ph = py1 - py0;

                let patch = image::imageops::crop_imm(gray, px0, py0, pw, ph).to_image();
                let sharpness = compute_laplacian_sharpness(&patch);
                let feature = compute_glyph_feature(&patch);

                instances.push(GlyphInstance {
                    id: 0,
                    page_index,
                    x: px0,
                    y: py0,
                    w: pw,
                    h: ph,
                    patch,
                    sharpness,
                    feature,
                });
            }
        }
    }

    instances
}

/// Laplacian variance sharpness metric for Lucky Imaging frame selection.
fn compute_laplacian_sharpness(patch: &GrayImage) -> f32 {
    let (w, h) = patch.dimensions();
    if w < 3 || h < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut cnt = 0u64;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = patch.get_pixel(x, y).0[0] as f64;
            let l = patch.get_pixel(x - 1, y).0[0] as f64;
            let r = patch.get_pixel(x + 1, y).0[0] as f64;
            let u = patch.get_pixel(x, y - 1).0[0] as f64;
            let d = patch.get_pixel(x, y + 1).0[0] as f64;
            let lap = l + r + u + d - 4.0 * c;
            sum += lap;
            sum_sq += lap * lap;
            cnt += 1;
        }
    }
    let mean = sum / cnt.max(1) as f64;
    ((sum_sq / cnt.max(1) as f64) - mean * mean).max(0.0) as f32
}

/// Unit-normalized 16x16 inverted-ink feature vector for fast glyph clustering.
fn compute_glyph_feature(patch: &GrayImage) -> [f32; 256] {
    let small = image::imageops::resize(patch, 16, 16, FilterType::Triangle);
    let mut vec = [0.0f32; 256];
    let mut norm_sq = 0.0f32;
    for y in 0..16u32 {
        for x in 0..16u32 {
            // Invert so ink is positive and paper is near 0
            let v = (255.0 - small.get_pixel(x, y).0[0] as f32) / 255.0;
            let i = (y * 16 + x) as usize;
            vec[i] = v;
            norm_sq += v * v;
        }
    }
    let inv_norm = if norm_sq > 1e-8 { 1.0 / norm_sq.sqrt() } else { 0.0 };
    for v in &mut vec {
        *v *= inv_norm;
    }
    vec
}

/// Greedy centroid-based glyph clustering with aspect-ratio & size gating.
fn cluster_glyphs(instances: &[GlyphInstance], cos_threshold: f32) -> Vec<Vec<usize>> {
    struct Centroid {
        feat: [f32; 256],
        avg_w: f32,
        avg_h: f32,
        members: Vec<usize>,
    }

    let mut centroids: Vec<Centroid> = Vec::new();
    for (idx, inst) in instances.iter().enumerate() {
        let mut best_c: Option<usize> = None;
        let mut best_sim = cos_threshold;

        for (ci, c) in centroids.iter().enumerate() {
            // Strict size compatibility gate (prevents merging 'c'/'o', 'n'/'h', or 'l'/'I')
            let rw = (inst.w as f32 / c.avg_w.max(1.0)).max(c.avg_w / (inst.w as f32).max(1.0));
            let rh = (inst.h as f32 / c.avg_h.max(1.0)).max(c.avg_h / (inst.h as f32).max(1.0));
            if rw > 1.16 || rh > 1.16 {
                continue;
            }
            let sim: f32 = inst
                .feature
                .iter()
                .zip(c.feat.iter())
                .map(|(a, b)| a * b)
                .sum();
            if sim > best_sim {
                best_sim = sim;
                best_c = Some(ci);
            }
        }

        if let Some(ci) = best_c {
            let c = &mut centroids[ci];
            let n = c.members.len() as f32;
            c.avg_w = (c.avg_w * n + inst.w as f32) / (n + 1.0);
            c.avg_h = (c.avg_h * n + inst.h as f32) / (n + 1.0);
            // Running unit-normalized centroid update
            let mut norm_sq = 0.0f32;
            for k in 0..256 {
                c.feat[k] = c.feat[k] * n + inst.feature[k];
                norm_sq += c.feat[k] * c.feat[k];
            }
            let inv = if norm_sq > 1e-8 { 1.0 / norm_sq.sqrt() } else { 0.0 };
            for k in 0..256 {
                c.feat[k] *= inv;
            }
            c.members.push(idx);
        } else {
            centroids.push(Centroid {
                feat: inst.feature,
                avg_w: inst.w as f32,
                avg_h: inst.h as f32,
                members: vec![idx],
            });
        }
    }

    centroids.into_iter().map(|c| c.members).collect()
}

/// 2D FFT subpixel phase correlation between two grayscale glyph patches (inverted ink).
/// Uses parabolic peak interpolation around the integer FFT peak to achieve ~0.1px accuracy.
pub fn fft_subpixel_shift(reference: &GrayImage, target: &GrayImage) -> (f32, f32) {
    let fw = reference.width().max(target.width()).next_power_of_two().clamp(16, 128) as usize;
    let fh = reference.height().max(target.height()).next_power_of_two().clamp(16, 128) as usize;

    let mut a = vec![Complex::new(0.0f32, 0.0); fw * fh];
    let mut b = vec![Complex::new(0.0f32, 0.0); fw * fh];

    for y in 0..(reference.height() as usize).min(fh) {
        for x in 0..(reference.width() as usize).min(fw) {
            a[y * fw + x].re = (255.0 - reference.get_pixel(x as u32, y as u32).0[0] as f32) / 255.0;
        }
    }
    for y in 0..(target.height() as usize).min(fh) {
        for x in 0..(target.width() as usize).min(fw) {
            b[y * fw + x].re = (255.0 - target.get_pixel(x as u32, y as u32).0[0] as f32) / 255.0;
        }
    }

    let mut planner = FftPlanner::<f32>::new();
    fft2d(&mut planner, &mut a, fw, fh, false);
    fft2d(&mut planner, &mut b, fw, fh, false);

    let mut cps = vec![Complex::new(0.0f32, 0.0); fw * fh];
    for i in 0..(fw * fh) {
        let prod = a[i] * b[i].conj();
        let mag = prod.norm().max(1e-6);
        cps[i] = prod / mag;
    }
    fft2d(&mut planner, &mut cps, fw, fh, true);

    let max_shift = 4i32;
    let mut best_v = f32::NEG_INFINITY;
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;

    for dy in -max_shift..=max_shift {
        let sy = dy.rem_euclid(fh as i32) as usize;
        for dx in -max_shift..=max_shift {
            let sx = dx.rem_euclid(fw as i32) as usize;
            let v = cps[sy * fw + sx].re;
            if v > best_v {
                best_v = v;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    // Parabolic subpixel refinement along X and Y
    let sample = |dx: i32, dy: i32| -> f32 {
        let sx = dx.rem_euclid(fw as i32) as usize;
        let sy = dy.rem_euclid(fh as i32) as usize;
        cps[sy * fw + sx].re
    };

    let xl = sample(best_dx - 1, best_dy);
    let xc = best_v;
    let xr = sample(best_dx + 1, best_dy);
    let sub_x = parabolic_offset(xl, xc, xr);

    let yu = sample(best_dx, best_dy - 1);
    let yd = sample(best_dx, best_dy + 1);
    let sub_y = parabolic_offset(yu, xc, yd);

    ((best_dx as f32 + sub_x).clamp(-4.0, 4.0), (best_dy as f32 + sub_y).clamp(-4.0, 4.0))
}

fn parabolic_offset(left: f32, center: f32, right: f32) -> f32 {
    let denom = left - 2.0 * center + right;
    if denom.abs() < 1e-6 {
        0.0
    } else {
        (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    }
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

/// Fuse Top-K sharpest instances in a cluster onto a 2x super-resolved grid using subpixel FFT
/// registration + robust trimmed median fusion (eliminating random speckles & stroke dropouts!).
fn fuse_lucky_prototype(instances: &[GlyphInstance], members: &[usize], top_k: usize) -> GrayImage {
    let mut ranked = members.to_vec();
    ranked.sort_by(|&a, &b| instances[b].sharpness.total_cmp(&instances[a].sharpness));
    ranked.truncate(top_k.max(1));

    let ref_inst = &instances[ranked[0]];
    let out_w = (ref_inst.w * 2).max(2);
    let out_h = (ref_inst.h * 2).max(2);

    if ranked.len() == 1 {
        return image::imageops::resize(&ref_inst.patch, out_w, out_h, FilterType::CatmullRom);
    }

    // Subpixel-align each Top-K instance to the sharpest reference frame
    let mut aligned_stack: Vec<GrayImage> = Vec::with_capacity(ranked.len());
    for &idx in &ranked {
        let inst = &instances[idx];
        let resized = image::imageops::resize(&inst.patch, ref_inst.w, ref_inst.h, FilterType::Triangle);
        let (dx, dy) = if idx == ranked[0] {
            (0.0, 0.0)
        } else {
            fft_subpixel_shift(&ref_inst.patch, &resized)
        };
        let shifted_2x = sample_subpixel_2x(&resized, out_w, out_h, dx, dy);
        aligned_stack.push(shifted_2x);
    }

    // Per-pixel trimmed median across the Top-K aligned frames + crisp ink/paper contrast restoration
    let mut proto = GrayImage::new(out_w, out_h);
    let mut vals = Vec::with_capacity(aligned_stack.len());
    for y in 0..out_h {
        for x in 0..out_w {
            vals.clear();
            for img in &aligned_stack {
                vals.push(img.get_pixel(x, y).0[0]);
            }
            vals.sort_unstable();
            let n = vals.len();
            let lo = n / 4;
            let hi = (n - lo).max(lo + 1);
            let avg = vals[lo..hi].iter().map(|&v| v as f32).sum::<f32>() / (hi - lo) as f32;
            // Restore crisp paper-white (>=228 -> 255) and deep ink contrast without harsh binarization
            let restored = if avg >= 225.0 {
                255.0
            } else if avg <= 75.0 {
                (avg * 0.45).clamp(0.0, 40.0)
            } else {
                ((avg - 40.0) * (255.0 / 185.0)).clamp(0.0, 255.0)
            };
            proto.put_pixel(x, y, Luma([restored.round() as u8]));
        }
    }
    proto
}

/// Bilinear subpixel resampling of `src` onto a `(out_w, out_h)` 2x grid shifted by `(dx, dy)` in src coords.
fn sample_subpixel_2x(src: &GrayImage, out_w: u32, out_h: u32, dx: f32, dy: f32) -> GrayImage {
    let (sw, sh) = (src.width() as f32, src.height() as f32);
    let mut out = GrayImage::from_pixel(out_w, out_h, Luma([255]));
    for y in 0..out_h {
        let sy = (y as f32 + 0.5) * (sh / out_h as f32) - 0.5 - dy;
        for x in 0..out_w {
            let sx = (x as f32 + 0.5) * (sw / out_w as f32) - 0.5 - dx;
            let v = sample_bilinear_gray(src, sx, sy);
            out.put_pixel(x, y, Luma([v]));
        }
    }
    out
}

fn sample_bilinear_gray(img: &GrayImage, x: f32, y: f32) -> u8 {
    let (w, h) = (img.width() as i32, img.height() as i32);
    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return 255;
    }
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let v00 = img.get_pixel(x0 as u32, y0 as u32).0[0] as f32;
    let v10 = img.get_pixel(x1 as u32, y0 as u32).0[0] as f32;
    let v01 = img.get_pixel(x0 as u32, y1 as u32).0[0] as f32;
    let v11 = img.get_pixel(x1 as u32, y1 as u32).0[0] as f32;

    let top = v00 * (1.0 - fx) + v10 * fx;
    let bot = v01 * (1.0 - fx) + v11 * fx;
    (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8
}

/// Stamp the fused 2x Lucky Imaging prototype directly onto the page at the glyph's exact subpixel position
/// via single-step bilinear sampling from the 2x super-resolved prototype.
fn stamp_prototype_onto_page(page: &mut GrayImage, inst: &GlyphInstance, proto_2x: &GrayImage) {
    let down_ref = image::imageops::resize(proto_2x, inst.w, inst.h, FilterType::Triangle);
    let (dx, dy) = fft_subpixel_shift(&inst.patch, &down_ref);
    let (pw, ph) = page.dimensions();
    let sx_scale = proto_2x.width() as f32 / inst.w.max(1) as f32;
    let sy_scale = proto_2x.height() as f32 / inst.h.max(1) as f32;

    for ly in 1..inst.h.saturating_sub(1) {
        let py = inst.y + ly;
        if py >= ph {
            continue;
        }
        let sample_y = ((ly as f32 - dy) + 0.5) * sy_scale - 0.5;
        for lx in 1..inst.w.saturating_sub(1) {
            let px = inst.x + lx;
            if px >= pw {
                continue;
            }
            let sample_x = ((lx as f32 - dx) + 0.5) * sx_scale - 0.5;
            let v = sample_bilinear_gray(proto_2x, sample_x, sample_y);
            // Blend 75% Lucky Imaging super-resolved prototype + 25% original sharp anchor
            let orig = page.get_pixel(px, py).0[0] as f32;
            let fused = (0.75 * v as f32 + 0.25 * orig).round().clamp(0.0, 255.0) as u8;
            page.put_pixel(px, py, Luma([fused]));
        }
    }
}

/// Convert GrayImage to RgbImage for downstream OCR / PSNR measurement.
pub fn gray_to_rgb(gray: &GrayImage) -> image::RgbImage {
    let (w, h) = gray.dimensions();
    let mut rgb = image::RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = gray.get_pixel(x, y).0[0];
            rgb.put_pixel(x, y, image::Rgb([v, v, v]));
        }
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use vision_phys::{compute_foreground_iou, compute_psnr};

    fn testbed_dir() -> PathBuf {
        let p = PathBuf::from("/tmp/forensic-pdf-testbed");
        if !p.join("case_05_multipage_lucky_book.pdf").exists() {
            bench_synth::generate_full_testbed(&p).unwrap();
        }
        p
    }

    #[test]
    fn phase4_lucky_imaging_improves_psnr_and_iou_on_4page_noisy_book() {
        let dir = testbed_dir();
        let unpacker = pdf_forensics::PdfForensicUnpacker::from_file(
            &dir.join("case_05_multipage_lucky_book.pdf"),
        )
        .unwrap();
        assert_eq!(unpacker.page_count(), 4);

        let mut raw_pages_gray = Vec::new();
        for p in 0..4 {
            let assets = unpacker.unpack_page(p).unwrap();
            let raw_rgb = &assets.raw_raster_images[0];
            let gray = image::DynamicImage::ImageRgb8(raw_rgb.clone()).to_luma8();
            raw_pages_gray.push(gray);
        }

        let out = run_cross_page_lucky_imaging(&raw_pages_gray);
        println!("Case 05 Cross-Page Lucky Imaging Report: {:?}", out.report);

        assert!(
            out.report.cross_page_clusters >= 10,
            "expected >=10 cross-page glyph clusters across 4 pages, got {}",
            out.report.cross_page_clusters
        );
        assert!(
            out.report.reconstructed_glyph_count >= 100,
            "expected >=100 reconstructed glyphs, got {}",
            out.report.reconstructed_glyph_count
        );

        // Compare Page 0 BEFORE vs AFTER Lucky Imaging against Clean GT PNG
        let clean_gt = image::open(dir.join("case_05_p0_clean_gt.png"))
            .unwrap()
            .to_rgb8();
        let raw_p0_rgb = gray_to_rgb(&raw_pages_gray[0]);
        let lucky_p0_rgb = gray_to_rgb(&out.enhanced_pages[0]);

        let psnr_before = compute_psnr(&clean_gt, &raw_p0_rgb);
        let psnr_after = compute_psnr(&clean_gt, &lucky_p0_rgb);
        let iou_before = compute_foreground_iou(&clean_gt, &raw_p0_rgb, 175);
        let iou_after = compute_foreground_iou(&clean_gt, &lucky_p0_rgb, 175);

        println!(
            "Case 05 Page 0 vs Clean GT | PSNR: {:.2} dB -> {:.2} dB ({:+.2} dB) | Ink IoU: {:.4} -> {:.4} ({:+.4})",
            psnr_before,
            psnr_after,
            psnr_after - psnr_before,
            iou_before,
            iou_after,
            iou_after - iou_before
        );

        assert!(
            psnr_after > psnr_before + 0.3,
            "Cross-page Lucky Imaging PSNR ({:.2}) must strictly beat single-page noisy scan ({:.2})",
            psnr_after,
            psnr_before
        );
        assert!(
            iou_after >= iou_before,
            "Cross-page Lucky Imaging Ink IoU ({:.4}) must not degrade vs noisy scan ({:.4})",
            iou_after,
            iou_before
        );
    }
}
