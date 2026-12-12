use crate::views::otsu_threshold_rgb;
use doc_ir::BBoxNorm;
use image::RgbImage;
use rstar::{RTree, AABB};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalTableCell {
    pub row: usize,
    pub col: usize,
    pub rowspan: usize,
    pub colspan: usize,
    pub bbox_norm: BBoxNorm,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalTableGrid {
    pub table_id: usize,
    pub bbox_norm: BBoxNorm,
    pub num_rows: usize,
    pub num_cols: usize,
    pub cells: Vec<PhysicalTableCell>,
    pub has_whitespace_rivers: bool,
    /// True when column topology was inferred algorithmically via R*-Tree whitespace rivers
    /// (e.g. academic three-line / booktabs or borderless tables without vertical lines).
    pub inferred_borderless_cols: bool,
}

/// An R*-Tree indexed ink rectangle for whitespace-river detection and cell bridging checks.
#[derive(Debug, Clone)]
struct InkRect {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

impl rstar::RTreeObject for InkRect {
    type Envelope = AABB<[f32; 2]>;
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.x0, self.y0], [self.x1, self.y1])
    }
}

/// Extract physical table skeletons supporting BOTH:
/// 1. Fully-ruled grid tables (morphological horizontal + vertical rulings + merged span verification), AND
/// 2. Academic Three-Line (Booktabs) / Horizontal-Rule-Only tables (ZERO vertical lines!) via
///    R*-Tree Vertical Whitespace-River column inference + header-span bridge detection for `colspan`.
pub fn extract_table_skeleton(clean_view: &RgbImage) -> Vec<PhysicalTableGrid> {
    let (w, h) = clean_view.dimensions();
    if w < 64 || h < 64 {
        return Vec::new();
    }

    // Otsu-adaptive dark-pixel grid (zero hardcoded luminance magic number!)
    let thresh = otsu_threshold_rgb(clean_view).min(175);
    let mut dark = vec![false; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = clean_view.get_pixel(x, y).0;
            let luma = ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000) as u8;
            dark[(y * w + x) as usize] = luma < thresh;
        }
    }

    // 1. Morphological horizontal line detection: contiguous dark runs >= 35% of page width
    let min_h_run = (w as f32 * 0.35) as u32;
    let mut h_lines: Vec<(u32, u32, u32)> = Vec::new();
    for y in 0..h {
        let mut run_start = None;
        let mut gap = 0u32;
        for x in 0..w {
            if dark[(y * w + x) as usize] {
                if run_start.is_none() {
                    run_start = Some(x);
                }
                gap = 0;
            } else if let Some(sx) = run_start {
                gap += 1;
                if gap > 4 {
                    let ex = x - gap;
                    if ex.saturating_sub(sx) >= min_h_run {
                        h_lines.push((y, sx, ex));
                    }
                    run_start = None;
                    gap = 0;
                }
            }
        }
        if let Some(sx) = run_start {
            let ex = w - 1;
            if ex.saturating_sub(sx) >= min_h_run {
                h_lines.push((y, sx, ex));
            }
        }
    }

    let h_clusters = cluster_lines_1d(&h_lines);
    if h_clusters.len() < 3 {
        return Vec::new();
    }

    let tx0 = h_clusters.iter().map(|c| c.1).min().unwrap_or(0);
    let tx1 = h_clusters.iter().map(|c| c.2).max().unwrap_or(w - 1);
    let ty0 = h_clusters.first().unwrap().0;
    let ty1 = h_clusters.last().unwrap().0;
    let table_h = ty1.saturating_sub(ty0);
    if table_h < 40 {
        return Vec::new();
    }

    // 2. Morphological vertical line detection inside [ty0..=ty1]
    let min_v_run = (table_h as f32 * 0.35).max(30.0) as u32;
    let mut v_lines: Vec<(u32, u32, u32)> = Vec::new();
    for x in tx0.saturating_sub(6)..=(tx1 + 6).min(w - 1) {
        let mut run_start = None;
        let mut gap = 0u32;
        for y in ty0..=ty1 {
            if dark[(y * w + x) as usize] {
                if run_start.is_none() {
                    run_start = Some(y);
                }
                gap = 0;
            } else if let Some(sy) = run_start {
                gap += 1;
                if gap > 4 {
                    let ey = y - gap;
                    if ey.saturating_sub(sy) >= min_v_run {
                        v_lines.push((x, sy, ey));
                    }
                    run_start = None;
                    gap = 0;
                }
            }
        }
        if let Some(sy) = run_start {
            if ty1.saturating_sub(sy) >= min_v_run {
                v_lines.push((x, sy, ty1));
            }
        }
    }

    let v_clusters = cluster_lines_1d(&v_lines);
    let h_rule_ys: Vec<u32> = h_clusters.iter().map(|c| c.0).collect();

    // Branch A: Fully-ruled table (vertical lines present)
    if v_clusters.len() >= 2 {
        let col_xs: Vec<u32> = v_clusters.iter().map(|c| c.0).collect();
        return solve_ruled_table(&dark, w, h, tx0, tx1, ty0, ty1, &h_rule_ys, &col_xs);
    }

    // Branch B: Academic Three-Line (Booktabs) / Horizontal-Rule-Only Table (ZERO vertical lines!)
    // Infer row bands inside each horizontal rule interval + R*-Tree vertical whitespace rivers for columns!
    solve_booktabs_table(&dark, w, h, tx0, tx1, ty0, ty1, &h_rule_ys)
}

fn solve_ruled_table(
    dark: &[bool],
    w: u32,
    h: u32,
    tx0: u32,
    tx1: u32,
    ty0: u32,
    ty1: u32,
    row_ys: &[u32],
    col_xs: &[u32],
) -> Vec<PhysicalTableGrid> {
    let num_rows = row_ys.len() - 1;
    let num_cols = col_xs.len() - 1;

    let rtree = build_interior_rtree(dark, w, tx0, tx1, ty0, ty1, row_ys, col_xs);
    let mut rivers_found = 0usize;
    for &cx in col_xs.iter().skip(1).take(col_xs.len().saturating_sub(2)) {
        let query = AABB::from_corners(
            [cx as f32 - 3.0, ty0 as f32 + 8.0],
            [cx as f32 + 3.0, ty1 as f32 - 8.0],
        );
        if rtree.locate_in_envelope_intersecting(query).next().is_none() {
            rivers_found += 1;
        }
    }

    let has_v_divider = |r: usize, c_border: usize| -> bool {
        let x = col_xs[c_border];
        let y_start = row_ys[r] + 8;
        let y_end = row_ys[r + 1].saturating_sub(8);
        if y_end <= y_start {
            return true;
        }
        let mut hits = 0u32;
        let total = y_end - y_start;
        for y in y_start..y_end {
            let mut found = false;
            for dx in -3i32..=3 {
                let px = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
                if dark[(y * w + px) as usize] {
                    found = true;
                    break;
                }
            }
            if found {
                hits += 1;
            }
        }
        (hits as f32 / total as f32) >= 0.55
    };

    let has_h_divider = |r_border: usize, c: usize| -> bool {
        let y = row_ys[r_border];
        let x_start = col_xs[c] + 8;
        let x_end = col_xs[c + 1].saturating_sub(8);
        if x_end <= x_start {
            return true;
        }
        let mut hits = 0u32;
        let total = x_end - x_start;
        for x in x_start..x_end {
            let mut found = false;
            for dy in -3i32..=3 {
                let py = (y as i32 + dy).clamp(0, h as i32 - 1) as u32;
                if dark[(py * w + x) as usize] {
                    found = true;
                    break;
                }
            }
            if found {
                hits += 1;
            }
        }
        (hits as f32 / total as f32) >= 0.55
    };

    let mut visited = vec![vec![false; num_cols]; num_rows];
    let mut cells = Vec::new();

    for r in 0..num_rows {
        for c in 0..num_cols {
            if visited[r][c] {
                continue;
            }
            let mut colspan = 1usize;
            while c + colspan < num_cols && !has_v_divider(r, c + colspan) {
                colspan += 1;
            }
            let mut rowspan = 1usize;
            'row_expand: while r + rowspan < num_rows {
                for cc in c..(c + colspan) {
                    if has_h_divider(r + rowspan, cc) {
                        break 'row_expand;
                    }
                }
                rowspan += 1;
            }
            for rr in r..(r + rowspan) {
                for cc in c..(c + colspan) {
                    visited[rr][cc] = true;
                }
            }
            let cx0 = col_xs[c] + 5;
            let cy0 = row_ys[r] + 5;
            let cx1 = col_xs[c + colspan].saturating_sub(5);
            let cy1 = row_ys[r + rowspan].saturating_sub(5);
            cells.push(PhysicalTableCell {
                row: r,
                col: c,
                rowspan,
                colspan,
                bbox_norm: tighten_cell_bbox_in_rules(dark, w, h, cx0, cy0, cx1, cy1),
            });
        }
    }

    vec![PhysicalTableGrid {
        table_id: 0,
        bbox_norm: BBoxNorm::new(
            (tx0.saturating_sub(4)) as f32 / w as f32,
            (ty0.saturating_sub(4)) as f32 / h as f32,
            (tx1 + 4).min(w) as f32 / w as f32,
            (ty1 + 4).min(h) as f32 / h as f32,
        ),
        num_rows,
        num_cols,
        cells,
        has_whitespace_rivers: rivers_found > 0,
        inferred_borderless_cols: false,
    }]
}

/// Algorithmic solver for Academic Three-Line (Booktabs) and horizontal-rule-only tables:
/// 1. Subdivides each rule-bounded band into individual text rows via horizontal ink-projection valleys.
/// 2. Discovers atomic column boundaries from the table body rows via vertical whitespace rivers
///    (contiguous empty X-gutters wider than inter-character gaps).
/// 3. Detects merged header cells (`colspan > 1`) purely from geometry: if a row's horizontal ink
///    connected component physically bridges across an inferred body-column gutter, those atomic
///    columns merge into a single `colspan` cell!
fn solve_booktabs_table(
    dark: &[bool],
    w: u32,
    h: u32,
    tx0: u32,
    tx1: u32,
    ty0: u32,
    ty1: u32,
    h_rule_ys: &[u32],
) -> Vec<PhysicalTableGrid> {
    // Step 1: Discover all text row bands between consecutive horizontal rules
    let mut row_bands: Vec<(u32, u32)> = Vec::new();
    for pair in h_rule_ys.windows(2) {
        let band_y0 = pair[0] + 6;
        let band_y1 = pair[1].saturating_sub(6);
        if band_y1 <= band_y0 + 10 {
            continue;
        }
        let mut y_proj = vec![0u32; (band_y1 - band_y0) as usize];
        for y in band_y0..band_y1 {
            let mut cnt = 0u32;
            for x in tx0..=tx1 {
                if dark[(y * w + x) as usize] {
                    cnt += 1;
                }
            }
            y_proj[(y - band_y0) as usize] = cnt;
        }
        let mut in_row = false;
        let mut r_start = 0u32;
        let mut gap = 0u32;
        for (dy, &cnt) in y_proj.iter().enumerate() {
            if cnt >= 4 {
                if !in_row {
                    in_row = true;
                    r_start = band_y0 + dy as u32;
                }
                gap = 0;
            } else if in_row {
                gap += 1;
                if gap > 8 {
                    let r_end = band_y0 + dy as u32 - gap;
                    if r_end > r_start + 8 {
                        row_bands.push((r_start, r_end));
                    }
                    in_row = false;
                    gap = 0;
                }
            }
        }
        if in_row && band_y1 > r_start + 8 {
            row_bands.push((r_start, band_y1));
        }
    }

    if row_bands.len() < 2 {
        return Vec::new();
    }

    // Build contiguous row_ys separators mid-way between detected text row bands
    let mut row_ys = Vec::with_capacity(row_bands.len() + 1);
    row_ys.push(ty0);
    for pair in row_bands.windows(2) {
        row_ys.push((pair[0].1 + pair[1].0) / 2);
    }
    row_ys.push(ty1);

    // Step 2: Infer atomic column gutters from body rows (skipping row 0 in case row 0 has merged colspan headers!)
    let body_start_row = if row_bands.len() >= 3 { 1 } else { 0 };
    let tw = (tx1 - tx0 + 1) as usize;
    let mut body_x_proj = vec![0u32; tw];
    for &(ry0, ry1) in &row_bands[body_start_row..] {
        for y in ry0..=ry1 {
            for x in tx0..=tx1 {
                if dark[(y * w + x) as usize] {
                    body_x_proj[(x - tx0) as usize] += 1;
                }
            }
        }
    }

    // Find vertical whitespace rivers >= max(24px, 3.8% of table width) separating genuine ink columns
    let min_gutter = ((tw as f32 * 0.038) as usize).max(24);
    let mut col_xs = vec![tx0];
    let mut i = 0usize;
    // Skip leading left margin
    while i < tw && body_x_proj[i] <= 1 {
        i += 1;
    }
    while i < tw {
        // Advance through ink column
        while i < tw && body_x_proj[i] > 1 {
            i += 1;
        }
        let g_start = i;
        while i < tw && body_x_proj[i] <= 1 {
            i += 1;
        }
        let g_end = i;
        if g_end < tw && g_end.saturating_sub(g_start) >= min_gutter {
            col_xs.push(tx0 + ((g_start + g_end) / 2) as u32);
        }
    }
    col_xs.push(tx1);

    let num_rows = row_ys.len() - 1;
    let num_cols = col_xs.len() - 1;
    if num_cols < 2 {
        return Vec::new();
    }

    // Step 3: Verify whitespace rivers via R*-Tree AND detect colspan merging on rows where text bridges a gutter!
    let rtree = build_interior_rtree(dark, w, tx0, tx1, ty0, ty1, h_rule_ys, &[]);

    let row_bridges_gutter = |r: usize, c_border: usize| -> bool {
        let gx = col_xs[c_border] as f32;
        let ry0 = row_bands[r].0 as f32;
        let ry1 = row_bands[r].1 as f32;
        // Check if ink exists directly across the gutter band [gx - 10, gx + 10] in this row
        let query = AABB::from_corners([gx - 10.0, ry0], [gx + 10.0, ry1]);
        if rtree.locate_in_envelope_intersecting(query).next().is_some() {
            return true;
        }
        // Also detect centered merged header sitting directly over a gutter or bridging adjacent columns
        // when the right column has zero ink of its own in this row!
        let left_q = AABB::from_corners([col_xs[c_border - 1] as f32 + 4.0, ry0], [gx - 6.0, ry1]);
        let right_q = AABB::from_corners([gx + 6.0, ry0], [col_xs[c_border + 1] as f32 - 4.0, ry1]);
        let left_has = rtree.locate_in_envelope_intersecting(left_q).next().is_some();
        let right_has = rtree.locate_in_envelope_intersecting(right_q).next().is_some();
        // If text straddles the gutter (both sides have ink near the gutter within 28px), it's a merged header!
        if left_has && right_has {
            let near_left = AABB::from_corners([gx - 28.0, ry0], [gx, ry1]);
            let near_right = AABB::from_corners([gx, ry0], [gx + 28.0, ry1]);
            if rtree.locate_in_envelope_intersecting(near_left).next().is_some()
                && rtree.locate_in_envelope_intersecting(near_right).next().is_some()
            {
                return true;
            }
        }
        false
    };

    let mut cells = Vec::new();
    for r in 0..num_rows {
        let mut c = 0usize;
        while c < num_cols {
            let mut colspan = 1usize;
            while c + colspan < num_cols && row_bridges_gutter(r, c + colspan) {
                colspan += 1;
            }
            let cx0 = col_xs[c] + 4;
            let cx1 = col_xs[c + colspan].saturating_sub(4);
            let cy0 = row_ys[r] + 5;
            let cy1 = row_ys[r + 1].saturating_sub(5);
            cells.push(PhysicalTableCell {
                row: r,
                col: c,
                rowspan: 1,
                colspan,
                bbox_norm: tighten_cell_bbox_in_rules(dark, w, h, cx0, cy0, cx1, cy1),
            });
            c += colspan;
        }
    }

    vec![PhysicalTableGrid {
        table_id: 0,
        bbox_norm: BBoxNorm::new(
            (tx0.saturating_sub(4)) as f32 / w as f32,
            (ty0.saturating_sub(4)) as f32 / h as f32,
            (tx1 + 4).min(w) as f32 / w as f32,
            (ty1 + 4).min(h) as f32 / h as f32,
        ),
        num_rows,
        num_cols,
        cells,
        has_whitespace_rivers: true,
        inferred_borderless_cols: true,
    }]
}

/// Strip any residual border rule rows/columns touching a cell perimeter and tighten the crop
/// to the true foreground text ink bounding box with clean padding (eliminates huge empty margins
/// on wide merged colspan cells and prevents border lines from leaking into OCR!).
fn tighten_cell_bbox_in_rules(
    dark: &[bool],
    w: u32,
    h: u32,
    cx0: u32,
    cy0: u32,
    cx1: u32,
    cy1: u32,
) -> BBoxNorm {
    if cx1 <= cx0 + 4 || cy1 <= cy0 + 4 {
        return BBoxNorm::new(
            cx0 as f32 / w as f32,
            cy0 as f32 / h as f32,
            cx1.max(cx0 + 1) as f32 / w as f32,
            cy1.max(cy0 + 1) as f32 / h as f32,
        );
    }

    let mut ix0 = cx0;
    let mut ix1 = cx1;
    let mut iy0 = cy0;
    let mut iy1 = cy1;

    // 1. Peel off any residual horizontal rule lines touching top/bottom perimeter (>55% filled)
    let cell_w = (ix1 - ix0).max(1);
    while iy0 + 6 < iy1 {
        let row_cnt = (ix0..ix1)
            .filter(|&x| dark[(iy0 * w + x) as usize])
            .count() as u32;
        if row_cnt * 100 > cell_w * 55 {
            iy0 += 1;
        } else {
            break;
        }
    }
    while iy1 > iy0 + 6 {
        let row_cnt = (ix0..ix1)
            .filter(|&x| dark[((iy1 - 1) * w + x) as usize])
            .count() as u32;
        if row_cnt * 100 > cell_w * 55 {
            iy1 -= 1;
        } else {
            break;
        }
    }

    // 2. Peel off any residual vertical rule lines touching left/right perimeter (>55% filled)
    let cell_h = (iy1 - iy0).max(1);
    while ix0 + 6 < ix1 {
        let col_cnt = (iy0..iy1)
            .filter(|&y| dark[(y * w + ix0) as usize])
            .count() as u32;
        if col_cnt * 100 > cell_h * 55 {
            ix0 += 1;
        } else {
            break;
        }
    }
    while ix1 > ix0 + 6 {
        let col_cnt = (iy0..iy1)
            .filter(|&y| dark[(y * w + (ix1 - 1)) as usize])
            .count() as u32;
        if col_cnt * 100 > cell_h * 55 {
            ix1 -= 1;
        } else {
            break;
        }
    }

    // 3. Find tight bounding box of interior foreground text ink
    let mut min_x = ix1;
    let mut max_x = ix0;
    let mut min_y = iy1;
    let mut max_y = iy0;
    let mut ink_cnt = 0u32;
    for y in iy0..iy1 {
        let row = (y * w) as usize;
        for x in ix0..ix1 {
            if dark[row + x as usize] {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                ink_cnt += 1;
            }
        }
    }

    if ink_cnt >= 16 && max_x > min_x + 3 && max_y > min_y + 3 {
        let tx0 = min_x.saturating_sub(14).max(ix0);
        let tx1 = (max_x + 15).min(ix1);
        let ty0 = min_y.saturating_sub(10).max(iy0);
        let ty1 = (max_y + 11).min(iy1);
        BBoxNorm::new(
            tx0 as f32 / w as f32,
            ty0 as f32 / h as f32,
            tx1 as f32 / w as f32,
            ty1 as f32 / h as f32,
        )
    } else {
        BBoxNorm::new(
            ix0 as f32 / w as f32,
            iy0 as f32 / h as f32,
            ix1 as f32 / w as f32,
            iy1 as f32 / h as f32,
        )
    }
}

fn build_interior_rtree(
    dark: &[bool],
    w: u32,
    tx0: u32,
    tx1: u32,
    ty0: u32,
    ty1: u32,
    row_ys: &[u32],
    col_xs: &[u32],
) -> RTree<InkRect> {
    let mut ink_rects = Vec::new();
    let step = 4u32;
    for y in (ty0 + 4..ty1.saturating_sub(4)).step_by(step as usize) {
        for x in (tx0 + 4..tx1.saturating_sub(4)).step_by(step as usize) {
            let near_h = row_ys.iter().any(|&ry| ry.abs_diff(y) <= 5);
            let near_v = col_xs.iter().any(|&cx| cx.abs_diff(x) <= 5);
            if !near_h && !near_v && dark[(y * w + x) as usize] {
                ink_rects.push(InkRect {
                    x0: x as f32,
                    y0: y as f32,
                    x1: (x + step) as f32,
                    y1: (y + step) as f32,
                });
            }
        }
    }
    RTree::bulk_load(ink_rects)
}

/// Cluster adjacent 1D ruling coordinates within 8px into `(center_pos, min_span, max_span)`.
fn cluster_lines_1d(lines: &[(u32, u32, u32)]) -> Vec<(u32, u32, u32)> {
    if lines.is_empty() {
        return Vec::new();
    }
    let mut sorted = lines.to_vec();
    sorted.sort_by_key(|l| l.0);

    let mut clusters: Vec<(u32, u32, u32, u32)> = Vec::new();
    for (pos, s0, s1) in sorted {
        if let Some(last) = clusters.last_mut() {
            let center = last.0 / last.1;
            if pos.abs_diff(center) <= 8 {
                last.0 += pos;
                last.1 += 1;
                last.2 = last.2.min(s0);
                last.3 = last.3.max(s1);
                continue;
            }
        }
        clusters.push((pos, 1, s0, s1));
    }

    clusters
        .into_iter()
        .map(|(sum, cnt, s0, s1)| (sum / cnt, s0, s1))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::views::{compute_foreground_iou, compute_psnr, synthesize_physical_views};
    use std::path::PathBuf;

    fn testbed_dir() -> PathBuf {
        let p = PathBuf::from("/tmp/forensic-pdf-testbed");
        if !p.join("case_04_stamp_warp_bleed_scan.pdf").exists() {
            bench_synth::generate_full_testbed(&p).unwrap();
        }
        p
    }

    #[test]
    fn phase1_destamp_and_illumnorm_significantly_beat_raw_scan() {
        let dir = testbed_dir();
        let clean_gt = image::open(dir.join("case_04_clean_gt.png")).unwrap().to_rgb8();

        let unpacker = pdf_forensics::PdfForensicUnpacker::from_file(
            &dir.join("case_04_stamp_warp_bleed_scan.pdf"),
        )
        .unwrap();
        let assets = unpacker.unpack_page(0).unwrap();
        assert_eq!(assets.raw_raster_images.len(), 1);
        let raw_scan = &assets.raw_raster_images[0];

        let views = synthesize_physical_views(raw_scan);

        let psnr_raw = compute_psnr(&clean_gt, raw_scan);
        let psnr_illum = compute_psnr(&clean_gt, &views.view_illum_norm);
        let psnr_destamp = compute_psnr(&clean_gt, &views.view_destamp);

        let iou_raw = compute_foreground_iou(&clean_gt, raw_scan, 150);
        let iou_destamp = compute_foreground_iou(&clean_gt, &views.view_destamp, 150);

        println!(
            "Case 04 Dewarp={:?} | stain_energy={:.3} | PSNR: raw={:.2}dB -> illum={:.2}dB -> SVD_destamp={:.2}dB | Ink IoU: raw={:.4} -> destamp={:.4}",
            views.dewarp, views.chromatic_stain_energy, psnr_raw, psnr_illum, psnr_destamp, iou_raw, iou_destamp
        );

        assert!(psnr_destamp > psnr_raw + 3.0);
        assert!(psnr_illum > psnr_raw + 2.0);
        assert!(iou_destamp > iou_raw + 0.05);
    }

    #[test]
    fn phase1_table_skeleton_detects_merged_colspan_header() {
        let dir = testbed_dir();
        let unpacker = pdf_forensics::PdfForensicUnpacker::from_file(
            &dir.join("case_06_complex_table_math.pdf"),
        )
        .unwrap();
        let assets = unpacker.unpack_page(0).unwrap();
        let views = synthesize_physical_views(&assets.raw_raster_images[0]);

        let grids = extract_table_skeleton(&views.view_destamp);
        assert_eq!(grids.len(), 1);
        let g = &grids[0];
        assert_eq!(g.num_rows, 4);
        assert_eq!(g.num_cols, 3);
        assert_eq!(g.cells.len(), 11);
        assert!(g
            .cells
            .iter()
            .any(|c| c.row == 0 && c.col == 1 && c.colspan == 2 && c.rowspan == 1));
    }
}
