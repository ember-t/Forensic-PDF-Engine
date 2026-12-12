use crate::views::otsu_threshold_rgb;
use doc_ir::BBoxNorm;
use image::RgbImage;
use serde::{Deserialize, Serialize};

/// A detected text or formula line in true topological reading order, discovered purely
/// by Recursive XY-Cut + connected-component geometric analysis (zero hardcoded column layouts).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedLayoutLine {
    pub reading_order_index: usize,
    pub column_depth: usize,
    pub bbox_norm: BBoxNorm,
    /// Continuous [0.0, 1.0] algorithmic indicator of 2D mathematical structure
    /// (raised superscripts / lowered subscripts / multi-level fraction geometry).
    pub math_structure_score: f32,
}

#[derive(Debug, Clone, Copy)]
struct RectPx {
    x0: u32,
    y0: u32,
    x1: u32, // exclusive
    y1: u32, // exclusive
}

/// Detect all non-table text/formula lines in exact human reading order across arbitrary
/// single-column, multi-column, or mixed banner + multi-column pages via Recursive XY-Cut.
pub fn detect_reading_order_lines(
    clean_view: &RgbImage,
    exclude_boxes: &[BBoxNorm],
) -> Vec<DetectedLayoutLine> {
    let (w, h) = clean_view.dimensions();
    if w < 16 || h < 16 {
        return Vec::new();
    }

    let thresh = otsu_threshold_rgb(clean_view).min(185);
    let mut ink = vec![false; (w * h) as usize];

    for y in 0..h {
        let ny = y as f32 / h as f32;
        for x in 0..w {
            let nx = x as f32 / w as f32;
            if exclude_boxes
                .iter()
                .any(|b| nx >= b.x0 && nx <= b.x1 && ny >= b.y0 && ny <= b.y1)
            {
                continue;
            }
            let p = clean_view.get_pixel(x, y).0;
            let luma = ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000) as u8;
            if luma < thresh {
                ink[(y * w + x) as usize] = true;
            }
        }
    }

    let root = RectPx {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h,
    };
    let mut leaf_boxes: Vec<(RectPx, usize)> = Vec::new();
    recursive_xy_cut(&ink, w, h, root, 0, &mut leaf_boxes);

    // Filter tiny noise boxes & extract individual line bands cleanly within each ordered leaf block
    let mut out = Vec::new();
    for (block, col_depth) in leaf_boxes {
        let lines = extract_lines_in_block(&ink, w, h, block);
        for line_rect in lines {
            let math_score = estimate_line_math_structure_score(&ink, w, line_rect);
            let pad_x = 8.0f32;
            let pad_y = 6.0f32;
            let bbox = BBoxNorm::new(
                (line_rect.x0 as f32 - pad_x) / w as f32,
                (line_rect.y0 as f32 - pad_y) / h as f32,
                (line_rect.x1 as f32 + pad_x) / w as f32,
                (line_rect.y1 as f32 + pad_y) / h as f32,
            );
            out.push(DetectedLayoutLine {
                reading_order_index: out.len(),
                column_depth: col_depth,
                bbox_norm: bbox,
                math_structure_score: math_score,
            });
        }
    }

    out
}

/// Tighten a rectangle to its exact bounding ink pixels; returns None if empty or pure noise.
fn tighten_rect(ink: &[bool], w: u32, r: RectPx) -> Option<(RectPx, u32)> {
    let mut min_x = r.x1;
    let mut max_x = r.x0;
    let mut min_y = r.y1;
    let mut max_y = r.y0;
    let mut count = 0u32;

    for y in r.y0..r.y1 {
        let row = (y * w) as usize;
        for x in r.x0..r.x1 {
            if ink[row + x as usize] {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                count += 1;
            }
        }
    }
    if count < 24 || max_x <= min_x + 4 || max_y <= min_y + 4 {
        None
    } else {
        Some((
            RectPx {
                x0: min_x,
                y0: min_y,
                x1: max_x + 1,
                y1: max_y + 1,
            },
            count,
        ))
    }
}

/// Find the widest interior zero-valley (whitespace gutter) along a 1D projection profile.
/// Returns `Some((cut_pos, valley_width))` if an interior valley >= `min_valley` exists with
/// sufficient ink mass on BOTH sides.
fn find_best_valley(
    proj: &[u32],
    min_valley: usize,
    min_side_ink: u32,
    min_side_span: usize,
) -> Option<(usize, usize)> {
    let n = proj.len();
    if n < min_valley + 2 * min_side_span {
        return None;
    }

    // Prefix sums for O(1) left/right mass checks
    let mut prefix = vec![0u32; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + proj[i];
    }
    let total = prefix[n];

    let mut best: Option<(usize, usize)> = None;
    let mut i = min_side_span;
    while i < n.saturating_sub(min_side_span) {
        if proj[i] == 0 {
            let start = i;
            while i < n && proj[i] == 0 {
                i += 1;
            }
            let end = i;
            let width = end - start;
            if width >= min_valley && end <= n.saturating_sub(min_side_span) {
                let left_mass = prefix[start];
                let right_mass = total - prefix[end];
                if left_mass >= min_side_ink && right_mass >= min_side_ink {
                    let mid = (start + end) / 2;
                    if best.map_or(true, |(_, bw)| width > bw) {
                        best = Some((mid, width));
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    best
}

/// Recursive XY-Cut algorithm:
/// - Automatically separates full-width banners/titles/footers (horizontal cut) from multi-column bodies
///   (vertical column gutter cut), then recursively orders each column top-to-bottom!
/// - Zero hardcoded column counts or layout enums.
fn recursive_xy_cut(
    ink: &[bool],
    page_w: u32,
    page_h: u32,
    region: RectPx,
    depth: usize,
    out: &mut Vec<(RectPx, usize)>,
) {
    let Some((tight, mass)) = tighten_rect(ink, page_w, region) else {
        return;
    };

    let rw = (tight.x1 - tight.x0) as usize;
    let rh = (tight.y1 - tight.y0) as usize;

    if depth >= 8 || rh < 24 || rw < 24 {
        out.push((tight, depth));
        return;
    }

    // Compute X (vertical gutter) and Y (horizontal band) projections inside `tight`
    let mut x_proj = vec![0u32; rw];
    let mut y_proj = vec![0u32; rh];
    for dy in 0..rh {
        let row = ((tight.y0 as usize + dy) * page_w as usize) + tight.x0 as usize;
        let mut row_cnt = 0u32;
        for dx in 0..rw {
            if ink[row + dx] {
                x_proj[dx] += 1;
                row_cnt += 1;
            }
        }
        y_proj[dy] = row_cnt;
    }

    // Check for a genuine vertical column gutter first when region spans multiple text lines
    // (a column gutter is wider than inter-word spacing: >= max(24px, 3.2% of page width),
    // and both sides have substantial multi-line height and ink mass).
    let min_col_gutter = ((page_w as f32 * 0.032) as usize).max(24);
    let min_col_width = ((page_w as f32 * 0.16) as usize).max(80);
    let min_col_mass = (mass / 12).max(120);

    // Estimate if region is tall enough to be multi-line (> 60px)
    let v_cut = if rh >= 64 && rw >= 2 * min_col_width + min_col_gutter {
        // Allow at most 1 stray noise pixel per vertical column
        let x_clean: Vec<u32> = x_proj.iter().map(|&c| if c <= 1 { 0 } else { c }).collect();
        find_best_valley(&x_clean, min_col_gutter, min_col_mass, min_col_width)
    } else {
        None
    };

    // Check for major horizontal section/banner separator (larger than standard inter-line gap)
    let min_h_section_gap = ((page_h as f32 * 0.022) as usize).max(22);
    let y_clean: Vec<u32> = y_proj.iter().map(|&c| if c <= 2 { 0 } else { c }).collect();
    let h_cut = find_best_valley(&y_clean, min_h_section_gap, 40, 10);

    // Decision rule (purely geometric):
    // 1. If there is a clear vertical column gutter spanning the entire region, split horizontally into columns (L -> R).
    // 2. Otherwise, if there is a major horizontal section separator (e.g. full-width title above a 2-column body!),
    //    split top -> bottom so the lower sub-region can then cleanly discover its vertical column gutter!
    if let Some((vx, v_width)) = v_cut {
        // Prefer horizontal split ONLY if the horizontal gap is massively larger AND separates a short banner
        let prefer_h_banner = h_cut.map_or(false, |(hy, h_width)| {
            h_width > v_width * 2 && (hy < rh / 4 || rh - hy < rh / 4)
        });
        if !prefer_h_banner {
            let cut_x = tight.x0 + vx as u32;
            recursive_xy_cut(
                ink,
                page_w,
                page_h,
                RectPx {
                    x0: tight.x0,
                    y0: tight.y0,
                    x1: cut_x,
                    y1: tight.y1,
                },
                depth + 1,
                out,
            );
            recursive_xy_cut(
                ink,
                page_w,
                page_h,
                RectPx {
                    x0: cut_x,
                    y0: tight.y0,
                    x1: tight.x1,
                    y1: tight.y1,
                },
                depth + 1,
                out,
            );
            return;
        }
    }

    if let Some((hy, _)) = h_cut {
        let cut_y = tight.y0 + hy as u32;
        recursive_xy_cut(
            ink,
            page_w,
            page_h,
            RectPx {
                x0: tight.x0,
                y0: tight.y0,
                x1: tight.x1,
                y1: cut_y,
            },
            depth + 1,
            out,
        );
        recursive_xy_cut(
            ink,
            page_w,
            page_h,
            RectPx {
                x0: tight.x0,
                y0: cut_y,
                x1: tight.x1,
                y1: tight.y1,
            },
            depth + 1,
            out,
        );
        return;
    }

    // Leaf block (single column paragraph or header)
    out.push((tight, depth));
}

/// Extract clean individual horizontal text lines inside an already column-isolated block.
fn extract_lines_in_block(ink: &[bool], page_w: u32, page_h: u32, block: RectPx) -> Vec<RectPx> {
    let bw = (block.x1 - block.x0) as usize;
    let bh = (block.y1 - block.y0) as usize;
    if bw < 8 || bh < 8 {
        return Vec::new();
    }

    let mut row_counts = vec![0u32; bh];
    for dy in 0..bh {
        let row = (block.y0 as usize + dy) * page_w as usize + block.x0 as usize;
        let mut c = 0u32;
        for dx in 0..bw {
            if ink[row + dx] {
                c += 1;
            }
        }
        row_counts[dy] = c;
    }

    let min_row_ink = (bw as u32 / 140).max(3);
    let max_gap = (page_h / 200).clamp(3, 10);

    let mut bands = Vec::new();
    let mut in_band = false;
    let mut start = 0usize;
    let mut gap = 0u32;

    for dy in 0..bh {
        if row_counts[dy] >= min_row_ink {
            if !in_band {
                in_band = true;
                start = dy;
            }
            gap = 0;
        } else if in_band {
            gap += 1;
            if gap > max_gap {
                let end = dy.saturating_sub(gap as usize);
                if end >= start + 7 {
                    bands.push((block.y0 + start as u32, block.y0 + end as u32 + 1));
                }
                in_band = false;
                gap = 0;
            }
        }
    }
    if in_band && bh.saturating_sub(start) >= 8 {
        bands.push((block.y0 + start as u32, block.y1));
    }

    let mut lines = Vec::new();
    for (y0, y1) in bands {
        let band_h = y1 - y0;
        if band_h < 8 || band_h > page_h / 4 {
            continue;
        }
        if let Some((tight, mass)) = tighten_rect(
            ink,
            page_w,
            RectPx {
                x0: block.x0,
                y0,
                x1: block.x1,
                y1,
            },
        ) {
            if tight.x1 - tight.x0 >= 12 && mass >= 32 {
                lines.push(tight);
            }
        }
    }
    lines
}

/// Algorithmically estimate whether a line contains 2D mathematical typography (raised superscripts,
/// lowered subscripts, horizontal fraction bars) purely from glyph connected-component geometry.
fn estimate_line_math_structure_score(ink: &[bool], page_w: u32, line: RectPx) -> f32 {
    let lw = (line.x1 - line.x0) as usize;
    let lh = (line.y1 - line.y0) as usize;
    if lw < 16 || lh < 10 {
        return 0.0;
    }

    // Segment horizontal glyph runs (fast 1D column projection inside the line)
    let mut col_has_ink = vec![false; lw];
    for dy in 0..lh {
        let row = (line.y0 as usize + dy) * page_w as usize + line.x0 as usize;
        for dx in 0..lw {
            if ink[row + dx] {
                col_has_ink[dx] = true;
            }
        }
    }

    let mut glyph_boxes: Vec<(usize, usize, usize)> = Vec::new(); // (min_y, max_y, width)
    let mut x = 0usize;
    while x < lw {
        if col_has_ink[x] {
            let gx0 = x;
            while x < lw && col_has_ink[x] {
                x += 1;
            }
            let gx1 = x;
            let mut min_y = lh;
            let mut max_y = 0usize;
            for dy in 0..lh {
                let row = (line.y0 as usize + dy) * page_w as usize + line.x0 as usize;
                for dx in gx0..gx1 {
                    if ink[row + dx] {
                        min_y = min_y.min(dy);
                        max_y = max_y.max(dy);
                    }
                }
            }
            if max_y >= min_y {
                glyph_boxes.push((min_y, max_y, gx1 - gx0));
            }
        } else {
            x += 1;
        }
    }

    if glyph_boxes.len() < 4 {
        return 0.0;
    }

    let mut heights: Vec<usize> = glyph_boxes.iter().map(|g| g.1 - g.0 + 1).collect();
    heights.sort_unstable();
    let median_h = heights[heights.len() / 2].max(6) as f32;

    let mut elevated_or_lowered = 0usize;
    let mut wide_thin_bars = 0usize;
    for &(y0, y1, gw) in &glyph_boxes {
        let gh = (y1 - y0 + 1) as f32;
        let cy = 0.5 * (y0 + y1) as f32;
        let line_mid = lh as f32 * 0.5;
        // Raised superscript / lowered subscript: noticeably smaller & vertically displaced
        if gh < median_h * 0.68 && (cy - line_mid).abs() > median_h * 0.24 {
            elevated_or_lowered += 1;
        }
        // Horizontal operator / equals / fraction bar
        if gw as f32 > median_h * 0.55 && gh < median_h * 0.35 {
            wide_thin_bars += 1;
        }
    }

    let script_signal = (elevated_or_lowered as f32 / 2.0).min(1.0);
    let bar_signal = (wide_thin_bars as f32 / 2.0).min(1.0);
    (0.65 * script_signal + 0.35 * bar_signal).clamp(0.0, 1.0)
}
