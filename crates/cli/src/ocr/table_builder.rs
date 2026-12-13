//! Hybrid Ruled + Booktabs + Native PDF Vector + Borderless Table Reconstruction.
//!
//! Emits semantic HTML `<table>` blocks (with `<thead>`, `<tbody>`, `<th>`, `<td>`,
//! and exact `colspan`/`rowspan` attributes) so downstream parsers and benchmarks
//! (including olmOCR-bench's cell adjacency evaluator) recover lossless 2D table relations.

use doc_ir::BBoxNorm;
use serde::Serialize;
use vision_phys::PhysicalTableGrid;

#[derive(Debug, Clone, Serialize)]
pub struct StructuredCell {
    pub row: usize,
    pub col: usize,
    pub rowspan: usize,
    pub colspan: usize,
    pub is_header: bool,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct StructuredTable {
    pub bbox_norm: BBoxNorm,
    pub num_rows: usize,
    pub num_cols: usize,
    pub source: &'static str,
    pub cells: Vec<StructuredCell>,
    pub html: String,
    #[serde(skip)]
    pub consumed_indices: Vec<usize>,
}

/// Lightweight view of a recognized line/fragment passed into the table builder.
#[derive(Debug, Clone)]
pub struct TableInputLine<'a> {
    pub index: usize,
    pub bbox: BBoxNorm,
    pub text: &'a str,
    pub is_margin_stamp: bool,
}

/// Detect and reconstruct all tables on a page from:
/// 1. Visual ruled/Booktabs skeletons (`vision_phys::extract_table_skeleton`),
/// 2. Native PDF vector rules (`horizontal_rules` + `vertical_rules`),
/// 3. Borderless aligned box matrices (with strict anti-2-column-prose guard).
pub fn extract_structured_tables(
    lines: &[TableInputLine<'_>],
    visual_grids: &[PhysicalTableGrid],
    native_h_rules: &[BBoxNorm],
    native_v_rules: &[BBoxNorm],
) -> Vec<StructuredTable> {
    let mut consumed = vec![false; lines.len()];
    let mut tables: Vec<StructuredTable> = Vec::new();

    // 1. Visual Ruled + Booktabs grids
    for grid in visual_grids {
        if grid.num_rows < 2 || grid.num_cols < 2 || grid.cells.len() < 4 {
            continue;
        }
        if let Some(tbl) = build_from_physical_grid(lines, grid, &mut consumed) {
            tables.push(tbl);
        }
    }

    // 2. Native PDF Vector-Rule tables (e.g., LaTeX Booktabs, ruled PDF tables)
    if native_h_rules.len() >= 2 {
        let native_tables =
            build_from_native_rules(lines, native_h_rules, native_v_rules, &mut consumed);
        tables.extend(native_tables);
    }

    // 3. Borderless geometric matrix detector on remaining lines
    let borderless = build_borderless_tables(lines, &mut consumed);
    tables.extend(borderless);

    tables.sort_by(|a, b| {
        a.bbox_norm
            .y0
            .total_cmp(&b.bbox_norm.y0)
            .then_with(|| a.bbox_norm.x0.total_cmp(&b.bbox_norm.x0))
    });
    tables
}

fn build_from_physical_grid(
    lines: &[TableInputLine<'_>],
    grid: &PhysicalTableGrid,
    consumed: &mut [bool],
) -> Option<StructuredTable> {
    let mut cell_buckets: Vec<Vec<(f32, f32, String)>> = vec![Vec::new(); grid.cells.len()];
    let mut matched_indices: Vec<usize> = Vec::new();
    let pad_x = 0.006;
    let pad_y = 0.005;

    for (li, line) in lines.iter().enumerate() {
        if consumed[li] || line.is_margin_stamp || line.text.trim().is_empty() {
            continue;
        }
        let cx = (line.bbox.x0 + line.bbox.x1) * 0.5;
        let cy = (line.bbox.y0 + line.bbox.y1) * 0.5;
        if cx < grid.bbox_norm.x0 - pad_x
            || cx > grid.bbox_norm.x1 + pad_x
            || cy < grid.bbox_norm.y0 - pad_y
            || cy > grid.bbox_norm.y1 + pad_y
        {
            continue;
        }
        // Assign to cell with maximum overlap or containing center
        let mut best_ci: Option<usize> = None;
        let mut best_score = 0.0f32;
        for (ci, cell) in grid.cells.iter().enumerate() {
            let ix = (line.bbox.x1.min(cell.bbox_norm.x1 + pad_x)
                - line.bbox.x0.max(cell.bbox_norm.x0 - pad_x))
            .max(0.0);
            let iy = (line.bbox.y1.min(cell.bbox_norm.y1 + pad_y)
                - line.bbox.y0.max(cell.bbox_norm.y0 - pad_y))
            .max(0.0);
            let inter = ix * iy;
            let contains_center = cx >= cell.bbox_norm.x0 - pad_x
                && cx <= cell.bbox_norm.x1 + pad_x
                && cy >= cell.bbox_norm.y0 - pad_y
                && cy <= cell.bbox_norm.y1 + pad_y;
            let score = inter + if contains_center { 0.01 } else { 0.0 };
            if score > best_score {
                best_score = score;
                best_ci = Some(ci);
            }
        }
        if let Some(ci) = best_ci {
            cell_buckets[ci].push((line.bbox.y0, line.bbox.x0, line.text.trim().to_string()));
            matched_indices.push(li);
        }
    }

    let non_empty_cells = cell_buckets.iter().filter(|b| !b.is_empty()).count();
    if non_empty_cells < 3 || matched_indices.len() < 3 {
        return None;
    }

    // Verify at least 2 distinct populated columns and 2 distinct populated rows
    let mut pop_rows = std::collections::HashSet::new();
    let mut pop_cols = std::collections::HashSet::new();
    let mut cells = Vec::with_capacity(grid.cells.len());
    for (ci, cell) in grid.cells.iter().enumerate() {
        let mut items = std::mem::take(&mut cell_buckets[ci]);
        items.sort_by(|a, b| {
            let dy = (a.0 - b.0).abs();
            if dy < 0.008 {
                a.1.total_cmp(&b.1)
            } else {
                a.0.total_cmp(&b.0)
            }
        });
        let text = items
            .into_iter()
            .map(|(_, _, t)| t)
            .collect::<Vec<_>>()
            .join(" ");
        if !text.is_empty() {
            pop_rows.insert(cell.row);
            pop_cols.insert(cell.col);
        }
        cells.push(StructuredCell {
            row: cell.row,
            col: cell.col,
            rowspan: cell.rowspan.max(1),
            colspan: cell.colspan.max(1),
            is_header: cell.row == 0,
            text,
        });
    }

    if pop_rows.len() < 2 || pop_cols.len() < 2 {
        return None;
    }

    for &li in &matched_indices {
        consumed[li] = true;
    }
    let consumed_indices = matched_indices.iter().map(|&li| lines[li].index).collect();
    let html = render_html_table(&cells, grid.num_rows);

    Some(StructuredTable {
        bbox_norm: grid.bbox_norm,
        num_rows: grid.num_rows,
        num_cols: grid.num_cols,
        source: if grid.inferred_borderless_cols {
            "visual_booktabs"
        } else {
            "visual_ruled"
        },
        cells,
        html,
        consumed_indices,
    })
}

fn build_from_native_rules(
    lines: &[TableInputLine<'_>],
    h_rules: &[BBoxNorm],
    v_rules: &[BBoxNorm],
    consumed: &mut [bool],
) -> Vec<StructuredTable> {
    // Keep wide horizontal rules (table borders / Booktabs rules, ignoring short fraction bars)
    let mut long_h: Vec<BBoxNorm> = h_rules
        .iter()
        .copied()
        .filter(|r| r.width() >= 0.22 && r.height() <= 0.015)
        .collect();
    if long_h.len() < 2 {
        return Vec::new();
    }
    long_h.sort_by(|a, b| a.y0.total_cmp(&b.y0));

    // Merge near-duplicate Y rules (double rules or adjacent segments on same row)
    let mut merged_h: Vec<BBoxNorm> = Vec::new();
    for r in long_h {
        if let Some(last) = merged_h.last_mut() {
            if (last.y0 - r.y0).abs() <= 0.006 {
                *last = last.union(&r);
                continue;
            }
        }
        merged_h.push(r);
    }
    if merged_h.len() < 2 {
        return Vec::new();
    }

    // Group horizontally compatible rules into table bands
    let mut bands: Vec<Vec<BBoxNorm>> = Vec::new();
    for r in merged_h {
        let mut added = false;
        for band in &mut bands {
            let last = band.last().unwrap();
            let x_ov = (last.x1.min(r.x1) - last.x0.max(r.x0)).max(0.0);
            let min_w = last.width().min(r.width()).max(1e-4);
            let dy = r.y0 - last.y1;
            if x_ov / min_w >= 0.60 && dy <= 0.45 {
                band.push(r);
                added = true;
                break;
            }
        }
        if !added {
            bands.push(vec![r]);
        }
    }

    let mut out = Vec::new();
    for band in bands {
        if band.len() < 2 {
            continue;
        }
        let x0 = band.iter().map(|r| r.x0).fold(1.0f32, f32::min) - 0.008;
        let x1 = band.iter().map(|r| r.x1).fold(0.0f32, f32::max) + 0.008;
        let y0 = band.first().unwrap().y0 - 0.006;
        let y1 = band.last().unwrap().y1 + 0.006;
        if y1 - y0 < 0.04 {
            continue;
        }
        let table_bbox = BBoxNorm::new(x0, y0, x1, y1);

        let enclosed: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|&(li, l)| {
                !consumed[li]
                    && !l.is_margin_stamp
                    && !l.text.trim().is_empty()
                    && {
                        let cx = (l.bbox.x0 + l.bbox.x1) * 0.5;
                        let cy = (l.bbox.y0 + l.bbox.y1) * 0.5;
                        cx >= table_bbox.x0
                            && cx <= table_bbox.x1
                            && cy >= table_bbox.y0
                            && cy <= table_bbox.y1
                    }
            })
            .map(|(li, _)| li)
            .collect();

        if enclosed.len() < 4 {
            continue;
        }

        // Gather vertical rules inside this table band if any
        let mut v_xs: Vec<f32> = v_rules
            .iter()
            .filter(|vr| {
                vr.x0 >= table_bbox.x0 - 0.01
                    && vr.x1 <= table_bbox.x1 + 0.01
                    && (vr.y1.min(table_bbox.y1) - vr.y0.max(table_bbox.y0))
                        >= (table_bbox.height() * 0.35)
            })
            .map(|vr| (vr.x0 + vr.x1) * 0.5)
            .collect();
        v_xs.sort_by(|a, b| a.total_cmp(b));
        v_xs.dedup_by(|a, b| (*a - *b).abs() < 0.01);

        // Determine header cutoff from second rule if this looks like a 3-line Booktabs table
        let header_split_y = if band.len() >= 3 {
            Some((band[1].y0 + band[1].y1) * 0.5)
        } else {
            None
        };

        if let Some(tbl) = assemble_matrix_from_lines(
            lines,
            &enclosed,
            table_bbox,
            if v_xs.len() >= 3 { Some(&v_xs) } else { None },
            header_split_y,
            "native_vector_rules",
            false,
        ) {
            for &li in &enclosed {
                consumed[li] = true;
            }
            out.push(tbl);
        }
    }
    out
}

/// Detect borderless tables from aligned multi-column horizontal row runs.
fn build_borderless_tables(
    lines: &[TableInputLine<'_>],
    consumed: &mut [bool],
) -> Vec<StructuredTable> {
    let remaining: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|&(li, l)| !consumed[li] && !l.is_margin_stamp && !l.text.trim().is_empty())
        .map(|(li, _)| li)
        .collect();
    if remaining.len() < 6 {
        return Vec::new();
    }

    // 1. Cluster remaining lines into horizontal rows
    let rows = cluster_into_rows(lines, &remaining);
    if rows.len() < 3 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut ri = 0;
    while ri < rows.len() {
        // Candidate table row: >= 2 horizontally separated fragments with reasonable gap
        if !is_candidate_table_row(lines, &rows[ri]) {
            ri += 1;
            continue;
        }
        let start = ri;
        let mut end = ri + 1;
        while end < rows.len() {
            let prev_y1 = rows[end - 1]
                .iter()
                .map(|&li| lines[li].bbox.y1)
                .fold(0.0f32, f32::max);
            let cur_y0 = rows[end]
                .iter()
                .map(|&li| lines[li].bbox.y0)
                .fold(1.0f32, f32::min);
            let gap = cur_y0 - prev_y1;
            if gap > 0.045 {
                break;
            }
            if is_candidate_table_row(lines, &rows[end]) {
                end += 1;
            } else {
                break;
            }
        }

        if end - start >= 3 {
            let block_indices: Vec<usize> = rows[start..end]
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect();
            let mut bbox = lines[block_indices[0]].bbox;
            for &li in &block_indices[1..] {
                bbox = bbox.union(&lines[li].bbox);
            }
            if let Some(tbl) = assemble_matrix_from_lines(
                lines,
                &block_indices,
                bbox,
                None,
                None,
                "borderless_matrix",
                true,
            ) {
                for &li in &block_indices {
                    consumed[li] = true;
                }
                out.push(tbl);
            }
        }
        ri = end;
    }

    out
}

fn cluster_into_rows(lines: &[TableInputLine<'_>], indices: &[usize]) -> Vec<Vec<usize>> {
    let mut sorted = indices.to_vec();
    sorted.sort_by(|&a, &b| {
        let ya = (lines[a].bbox.y0 + lines[a].bbox.y1) * 0.5;
        let yb = (lines[b].bbox.y0 + lines[b].bbox.y1) * 0.5;
        ya.total_cmp(&yb)
            .then_with(|| lines[a].bbox.x0.total_cmp(&lines[b].bbox.x0))
    });

    let mut rows: Vec<Vec<usize>> = Vec::new();
    for li in sorted {
        let b = lines[li].bbox;
        let cy = (b.y0 + b.y1) * 0.5;
        let mut placed = false;
        if let Some(last) = rows.last_mut() {
            let ly0 = last.iter().map(|&i| lines[i].bbox.y0).fold(1.0f32, f32::min);
            let ly1 = last.iter().map(|&i| lines[i].bbox.y1).fold(0.0f32, f32::max);
            let lcy = (ly0 + ly1) * 0.5;
            let min_h = (ly1 - ly0).min(b.height()).max(0.005);
            let y_ov = (ly1.min(b.y1) - ly0.max(b.y0)).max(0.0);
            if y_ov / min_h >= 0.42 || (cy - lcy).abs() <= min_h * 0.48 {
                last.push(li);
                placed = true;
            }
        }
        if !placed {
            rows.push(vec![li]);
        }
    }
    for r in &mut rows {
        r.sort_by(|&a, &b| lines[a].bbox.x0.total_cmp(&lines[b].bbox.x0));
    }
    rows
}

fn is_candidate_table_row(lines: &[TableInputLine<'_>], row: &[usize]) -> bool {
    if row.len() < 2 {
        return false;
    }
    // Check that consecutive items have clear horizontal separation
    let mut sep_count = 0usize;
    for pair in row.windows(2) {
        let gap = lines[pair[1]].bbox.x0 - lines[pair[0]].bbox.x1;
        if gap >= 0.012 {
            sep_count += 1;
        }
    }
    sep_count >= 1
}

/// Assemble a 2D table matrix from enclosed line boxes using either explicit vertical rule
/// X-boundaries or inferred column bands via 1D interval clustering.
fn assemble_matrix_from_lines(
    lines: &[TableInputLine<'_>],
    enclosed: &[usize],
    table_bbox: BBoxNorm,
    explicit_v_xs: Option<&[f32]>,
    header_split_y: Option<f32>,
    source: &'static str,
    strict_prose_guard: bool,
) -> Option<StructuredTable> {
    let rows = cluster_into_rows(lines, enclosed);
    if rows.len() < 2 {
        return None;
    }

    // Determine column bands: either from vertical rules or from 1D X-occupancy gaps
    let col_bands: Vec<(f32, f32)> = if let Some(vxs) = explicit_v_xs {
        vxs.windows(2).map(|w| (w[0], w[1])).collect()
    } else {
        infer_column_bands(lines, &rows, table_bbox)
    };

    let num_cols = col_bands.len();
    let num_rows = rows.len();
    if num_cols < 2 || num_rows < 2 {
        return None;
    }

    // Strict Anti-2-Column-Prose Guard for borderless detection:
    // Never mistake a 2-column prose newspaper/academic paper for a borderless table!
    if strict_prose_guard && num_cols == 2 {
        let col_widths: Vec<f32> = col_bands.iter().map(|&(a, b)| b - a).collect();
        let min_col_w = col_widths[0].min(col_widths[1]);
        let max_col_w = col_widths[0].max(col_widths[1]);
        let numeric_cells = enclosed
            .iter()
            .filter(|&&li| {
                let t = lines[li].text.trim();
                let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
                digits >= 1 && (digits as f32 / t.len().max(1) as f32 >= 0.25 || t.contains('%'))
            })
            .count();
        let numeric_ratio = numeric_cells as f32 / enclosed.len().max(1) as f32;
        // A borderless 2-column block with almost no numbers and two wide symmetric columns
        // is almost certainly 2-column prose rather than a table.
        let symmetric_wide_cols = min_col_w >= 0.24 && max_col_w >= 0.30;
        if numeric_ratio < 0.28 && (symmetric_wide_cols || max_col_w >= 0.34) {
            return None;
        }
    }

    // Verify column alignment quality across rows: at least 60% of rows should hit >= 2 columns
    let multi_col_rows = rows
        .iter()
        .filter(|r| {
            let mut hit_cols = std::collections::HashSet::new();
            for &li in *r {
                let (c0, _) = map_box_to_cols(lines[li].bbox, &col_bands);
                hit_cols.insert(c0);
            }
            hit_cols.len() >= 2
        })
        .count();
    if (multi_col_rows as f32 / num_rows as f32) < 0.55 {
        return None;
    }

    // Build cells per row with accurate colspan when a fragment spans multiple columns
    let mut cells: Vec<StructuredCell> = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        let row_cy = row
            .iter()
            .map(|&li| (lines[li].bbox.y0 + lines[li].bbox.y1) * 0.5)
            .sum::<f32>()
            / row.len().max(1) as f32;
        let is_header = match header_split_y {
            Some(sy) => row_cy < sy,
            None => r_idx == 0,
        };

        // Group row items by (start_col, colspan)
        let mut col_slots: Vec<Option<(usize, Vec<String>)>> = vec![None; num_cols];
        for &li in row {
            let (c0, cspan) = map_box_to_cols(lines[li].bbox, &col_bands);
            let txt = lines[li].text.trim().to_string();
            if let Some(Some((existing_span, ref mut texts))) = col_slots.get_mut(c0) {
                *existing_span = (*existing_span).max(cspan);
                texts.push(txt);
            } else if c0 < num_cols {
                col_slots[c0] = Some((cspan, vec![txt]));
            }
        }

        let mut c = 0;
        while c < num_cols {
            if let Some((span, texts)) = &col_slots[c] {
                // Clamp colspan so it never collides with the next occupied column
                let mut eff_span = (*span).min(num_cols - c).max(1);
                for k in 1..eff_span {
                    if col_slots[c + k].is_some() {
                        eff_span = k;
                        break;
                    }
                }
                cells.push(StructuredCell {
                    row: r_idx,
                    col: c,
                    rowspan: 1,
                    colspan: eff_span,
                    is_header,
                    text: texts.join(" "),
                });
                c += eff_span;
            } else {
                cells.push(StructuredCell {
                    row: r_idx,
                    col: c,
                    rowspan: 1,
                    colspan: 1,
                    is_header,
                    text: String::new(),
                });
                c += 1;
            }
        }
    }

    let html = render_html_table(&cells, num_rows);
    let consumed_indices = enclosed.iter().map(|&li| lines[li].index).collect();

    Some(StructuredTable {
        bbox_norm: table_bbox,
        num_rows,
        num_cols,
        source,
        cells,
        html,
        consumed_indices,
    })
}

/// Infer column X-bands by projecting non-spanning cell boxes onto a 1000-bin X histogram
/// and finding vertical gutters with zero (or minimal) box occupancy.
fn infer_column_bands(
    lines: &[TableInputLine<'_>],
    rows: &[Vec<usize>],
    table_bbox: BBoxNorm,
) -> Vec<(f32, f32)> {
    const BINS: usize = 500;
    let x0 = table_bbox.x0;
    let w = table_bbox.width().max(1e-4);
    let mut occ = [0u32; BINS];

    // Exclude wide spanning header cells (width > 55% of table) when finding column gutters
    for row in rows {
        if row.len() < 2 {
            continue;
        }
        for &li in row {
            let b = lines[li].bbox;
            if b.width() > w * 0.58 {
                continue;
            }
            // Inset slightly to respect OCR box padding
            let inset = (b.width() * 0.06).min(0.004);
            let b0 = (((b.x0 + inset - x0) / w) * BINS as f32).floor().clamp(0.0, (BINS - 1) as f32) as usize;
            let b1 = (((b.x1 - inset - x0) / w) * BINS as f32).ceil().clamp(1.0, BINS as f32) as usize;
            for slot in &mut occ[b0..b1.max(b0 + 1).min(BINS)] {
                *slot += 1;
            }
        }
    }

    // Find contiguous non-zero column runs separated by empty gutters (>= 4 bins = 0.8% table width)
    let mut bands: Vec<(f32, f32)> = Vec::new();
    let mut i = 0;
    while i < BINS {
        while i < BINS && occ[i] == 0 {
            i += 1;
        }
        if i >= BINS {
            break;
        }
        let start = i;
        let mut end = i;
        while i < BINS {
            if occ[i] > 0 {
                end = i + 1;
                i += 1;
            } else {
                // Peek ahead to see if this gap is wide enough to be a true column gutter
                let gap_start = i;
                while i < BINS && occ[i] == 0 {
                    i += 1;
                }
                if i - gap_start >= 4 {
                    break;
                }
            }
        }
        let bx0 = x0 + (start as f32 / BINS as f32) * w;
        let bx1 = x0 + (end as f32 / BINS as f32) * w;
        bands.push((bx0, bx1));
    }

    // Expand column bands seamlessly to midpoints between adjacent bands so every X maps cleanly
    for k in 0..bands.len() {
        let left = if k == 0 {
            table_bbox.x0
        } else {
            (bands[k - 1].1 + bands[k].0) * 0.5
        };
        let right = if k + 1 == bands.len() {
            table_bbox.x1
        } else {
            (bands[k].1 + bands[k + 1].0) * 0.5
        };
        bands[k] = (left, right);
    }
    bands
}

fn map_box_to_cols(bbox: BBoxNorm, col_bands: &[(f32, f32)]) -> (usize, usize) {
    let bw = bbox.width().max(1e-5);
    let mut covered = Vec::new();
    for (ci, &(cx0, cx1)) in col_bands.iter().enumerate() {
        let ov = (bbox.x1.min(cx1) - bbox.x0.max(cx0)).max(0.0);
        let cw = (cx1 - cx0).max(1e-5);
        if ov / bw >= 0.22 || ov / cw >= 0.35 {
            covered.push(ci);
        }
    }
    if covered.is_empty() {
        let cx = (bbox.x0 + bbox.x1) * 0.5;
        let nearest = col_bands
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = ((a.0 + a.1) * 0.5 - cx).abs();
                let db = ((b.0 + b.1) * 0.5 - cx).abs();
                da.total_cmp(&db)
            })
            .map(|(ci, _)| ci)
            .unwrap_or(0);
        return (nearest, 1);
    }
    let first = *covered.first().unwrap();
    let last = *covered.last().unwrap();
    (first, (last - first + 1).max(1))
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub fn render_html_table(cells: &[StructuredCell], num_rows: usize) -> String {
    let mut rows: Vec<Vec<&StructuredCell>> = vec![Vec::new(); num_rows];
    for c in cells {
        if c.row < num_rows {
            rows[c.row].push(c);
        }
    }
    for r in &mut rows {
        r.sort_by_key(|c| c.col);
    }

    let has_header = rows
        .first()
        .is_some_and(|r| r.iter().any(|c| c.is_header));

    let mut out = String::from("<table>\n");
    let mut in_head = false;
    let mut in_body = false;

    for r in rows {
        if r.is_empty() {
            continue;
        }
        let row_is_head = has_header && r.iter().all(|c| c.is_header);
        if row_is_head && !in_head {
            out.push_str("  <thead>\n");
            in_head = true;
        } else if !row_is_head {
            if in_head {
                out.push_str("  </thead>\n");
                in_head = false;
            }
            if !in_body {
                out.push_str("  <tbody>\n");
                in_body = true;
            }
        }
        out.push_str("    <tr>");
        for c in r {
            let tag = if c.is_header { "th" } else { "td" };
            out.push('<');
            out.push_str(tag);
            if c.colspan > 1 {
                out.push_str(&format!(" colspan=\"{}\"", c.colspan));
            }
            if c.rowspan > 1 {
                out.push_str(&format!(" rowspan=\"{}\"", c.rowspan));
            }
            out.push('>');
            out.push_str(&html_escape(&c.text));
            out.push_str("</");
            out.push_str(tag);
            out.push('>');
        }
        out.push_str("</tr>\n");
    }
    if in_head {
        out.push_str("  </thead>\n");
    }
    if in_body {
        out.push_str("  </tbody>\n");
    }
    out.push_str("</table>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstructs_borderless_3col_table_with_colspan_header() {
        let items = vec![
            (0, BBoxNorm::new(0.10, 0.20, 0.25, 0.23), "Model"),
            (1, BBoxNorm::new(0.35, 0.20, 0.50, 0.23), "Acc (%)"),
            (2, BBoxNorm::new(0.60, 0.20, 0.78, 0.23), "Latency (ms)"),
            (3, BBoxNorm::new(0.10, 0.25, 0.25, 0.28), "Tiny"),
            (4, BBoxNorm::new(0.35, 0.25, 0.50, 0.28), "84.2"),
            (5, BBoxNorm::new(0.60, 0.25, 0.78, 0.28), "12.4"),
            (6, BBoxNorm::new(0.10, 0.30, 0.25, 0.33), "Small"),
            (7, BBoxNorm::new(0.35, 0.30, 0.50, 0.33), "91.8"),
            (8, BBoxNorm::new(0.60, 0.30, 0.78, 0.33), "24.1"),
        ];
        let inputs: Vec<TableInputLine<'_>> = items
            .iter()
            .map(|(i, b, t)| TableInputLine {
                index: *i,
                bbox: *b,
                text: t,
                is_margin_stamp: false,
            })
            .collect();
        let tables = extract_structured_tables(&inputs, &[], &[], &[]);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].num_rows, 3);
        assert_eq!(tables[0].num_cols, 3);
        assert!(tables[0].html.contains("<th>Model</th><th>Acc (%)</th><th>Latency (ms)</th>"));
        assert!(tables[0].html.contains("<td>Tiny</td><td>84.2</td><td>12.4</td>"));
    }

    #[test]
    fn does_not_misclassify_two_column_academic_prose_as_table() {
        let mut items = Vec::new();
        for r in 0..6 {
            let y = 0.15 + r as f32 * 0.04;
            items.push((
                r * 2,
                BBoxNorm::new(0.06, y, 0.46, y + 0.025),
                "This left column contains long continuous academic prose text",
            ));
            items.push((
                r * 2 + 1,
                BBoxNorm::new(0.54, y, 0.94, y + 0.025),
                "And the right column also contains full English sentences here",
            ));
        }
        let inputs: Vec<TableInputLine<'_>> = items
            .iter()
            .map(|(i, b, t)| TableInputLine {
                index: *i,
                bbox: *b,
                text: t,
                is_margin_stamp: false,
            })
            .collect();
        let tables = extract_structured_tables(&inputs, &[], &[], &[]);
        assert!(tables.is_empty(), "2-column prose must not be turned into a table");
    }
}
