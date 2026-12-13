//! General N-Column Recursive XY-Cut Reading Order Engine.
//!
//! Automatically decomposes 1, 2, 3, and 4+ column layouts while preserving full-width
//! titles, banners, abstracts, spanning tables, and footers in natural human reading order.

use doc_ir::BBoxNorm;

/// Reorder `lines` into natural multi-column reading order via Recursive XY-Cut.
/// Returns the primary vertical column split X coordinate if any multi-column split was found.
pub(super) fn columns<T>(lines: &mut [T], bounds: impl Fn(&T) -> BBoxNorm) -> Option<f32> {
    if lines.len() < 4 {
        sort_row_major(lines, &bounds);
        return None;
    }

    let boxes: Vec<BBoxNorm> = lines.iter().map(&bounds).collect();
    let indices: Vec<usize> = (0..lines.len()).collect();
    let mut ordered_indices: Vec<usize> = Vec::with_capacity(lines.len());
    let mut first_col_split: Option<f32> = None;

    xy_cut_recursive(&boxes, &indices, 0, &mut ordered_indices, &mut first_col_split);

    // Apply permutation in-place
    let mut perm = ordered_indices;
    let mut visited = vec![false; perm.len()];
    for i in 0..perm.len() {
        if visited[i] || perm[i] == i {
            continue;
        }
        let mut cur = i;
        while !visited[perm[cur]] {
            visited[cur] = true;
            let next = perm[cur];
            if next == i {
                break;
            }
            lines.swap(cur, next);
            cur = next;
        }
        visited[cur] = true;
    }
    let _ = &mut perm;

    first_col_split
}

fn xy_cut_recursive(
    boxes: &[BBoxNorm],
    indices: &[usize],
    depth: usize,
    out: &mut Vec<usize>,
    first_col_split: &mut Option<f32>,
) {
    if indices.len() <= 3 || depth >= 8 {
        let mut leaf = indices.to_vec();
        sort_indices_row_major(boxes, &mut leaf);
        out.extend(leaf);
        return;
    }

    // 1. First try clean horizontal (Y) band splitting across spanning full-width elements
    // (titles, abstracts, banners, wide tables, footers) so column bands isolate cleanly!
    if let Some(bands) = find_horizontal_bands_around_spanners(boxes, indices) {
        if bands.len() >= 2 {
            for band in bands {
                xy_cut_recursive(boxes, &band, depth + 1, out, first_col_split);
            }
            return;
        }
    }

    // 2. Try vertical (X) column gutter splitting (supports 2, 3, 4+ columns!)
    if let Some((splits, col_groups)) = find_vertical_column_splits(boxes, indices) {
        if col_groups.len() >= 2 {
            if first_col_split.is_none() {
                *first_col_split = splits.first().copied();
            }
            for grp in col_groups {
                xy_cut_recursive(boxes, &grp, depth + 1, out, first_col_split);
            }
            return;
        }
    }

    // 3. Fallback: try a strong clean horizontal whitespace cut (separating top/bottom sections)
    if let Some(bands) = find_whitespace_y_cut(boxes, indices) {
        if bands.len() >= 2 {
            for band in bands {
                xy_cut_recursive(boxes, &band, depth + 1, out, first_col_split);
            }
            return;
        }
    }

    // Leaf block: sort top-to-bottom with row-band left-to-right clustering
    let mut leaf = indices.to_vec();
    sort_indices_row_major(boxes, &mut leaf);
    out.extend(leaf);
}

/// Separate full-width spanning items (width > 58% of block span) that sit strictly above
/// or below multi-column sections, so titles and footers are NEVER pulled into one column.
fn find_horizontal_bands_around_spanners(
    boxes: &[BBoxNorm],
    indices: &[usize],
) -> Option<Vec<Vec<usize>>> {
    if indices.len() < 6 {
        return None;
    }
    let left = indices.iter().map(|&i| boxes[i].x0).fold(1.0f32, f32::min);
    let right = indices.iter().map(|&i| boxes[i].x1).fold(0.0f32, f32::max);
    let span = right - left;
    if span < 0.35 {
        return None;
    }

    // Identify genuinely wide elements and narrow (column-candidate) elements
    let mut wide: Vec<usize> = Vec::new();
    let mut narrow: Vec<usize> = Vec::new();
    for &i in indices {
        if boxes[i].width() >= span * 0.58 {
            wide.push(i);
        } else {
            narrow.push(i);
        }
    }
    // Only split around spanners if we actually have BOTH spanners AND enough narrow lines
    if wide.is_empty() || narrow.len() < 4 {
        return None;
    }

    // Collect Y intervals of wide elements that don't vertically overlap narrow column lines
    let mut cut_ys: Vec<f32> = Vec::new();
    for &wi in &wide {
        let wb = boxes[wi];
        let overlaps_narrow = narrow.iter().any(|&ni| {
            let nb = boxes[ni];
            let ov = (wb.y1.min(nb.y1) - wb.y0.max(nb.y0)).max(0.0);
            ov > wb.height().min(nb.height()) * 0.35
        });
        if !overlaps_narrow {
            cut_ys.push(wb.y0 - 0.001);
            cut_ys.push(wb.y1 + 0.001);
        }
    }
    if cut_ys.is_empty() {
        return None;
    }
    cut_ys.sort_by(|a, b| a.total_cmp(b));
    cut_ys.dedup_by(|a, b| (*a - *b).abs() < 0.002);

    let mut bands: Vec<Vec<usize>> = vec![Vec::new(); cut_ys.len() + 1];
    for &i in indices {
        let cy = (boxes[i].y0 + boxes[i].y1) * 0.5;
        let slot = cut_ys.partition_point(|&y| y < cy);
        bands[slot].push(i);
    }
    bands.retain(|b| !b.is_empty());
    if bands.len() >= 2 {
        Some(bands)
    } else {
        None
    }
}

/// Detect 1, 2, or 3 vertical column gutters via continuous X-occupancy projection.
/// Handles 2-column, 3-column, and 4-column layouts without restricting to a single 50% split!
fn find_vertical_column_splits(
    boxes: &[BBoxNorm],
    indices: &[usize],
) -> Option<(Vec<f32>, Vec<Vec<usize>>)> {
    if indices.len() < 6 {
        return None;
    }
    let left = indices.iter().map(|&i| boxes[i].x0).fold(1.0f32, f32::min);
    let right = indices.iter().map(|&i| boxes[i].x1).fold(0.0f32, f32::max);
    let span = right - left;
    if span < 0.30 {
        return None;
    }

    // Scan 100 candidate X positions across [15%, 85%] of block span
    let mut crossing_counts = [0usize; 101];
    let mut left_hits = [0usize; 101];
    let mut right_hits = [0usize; 101];

    for p in 15..=85 {
        let x = left + span * (p as f32 / 100.0);
        for &i in indices {
            let b = boxes[i];
            let inset = (b.width() * 0.08).min(span * 0.012);
            if b.x0 + inset < x && b.x1 - inset > x {
                crossing_counts[p] += 1;
            } else if (b.x0 + b.x1) * 0.5 <= x {
                left_hits[p] += 1;
            } else {
                right_hits[p] += 1;
            }
        }
    }

    // Find all local minima gutters with very low crossings (<= max(1, 8% of lines))
    let max_cross = (indices.len() / 12).max(1);
    let mut candidate_gutters: Vec<(usize, usize)> = Vec::new(); // (p, crossings)
    let mut p = 18;
    while p <= 82 {
        if crossing_counts[p] <= max_cross && left_hits[p] >= 2 && right_hits[p] >= 2 {
            let start = p;
            let mut min_c = crossing_counts[p];
            while p <= 82 && crossing_counts[p] <= max_cross {
                min_c = min_c.min(crossing_counts[p]);
                p += 1;
            }
            let end = p - 1;
            // Pick center of minimum-crossing valley
            let valley: Vec<usize> = (start..=end)
                .filter(|&k| crossing_counts[k] == min_c)
                .collect();
            let mid = valley[valley.len() / 2];
            candidate_gutters.push((mid, min_c));
        } else {
            p += 1;
        }
    }

    if candidate_gutters.is_empty() {
        return None;
    }

    // Keep gutters separated by at least 16% of block span (supports up to 4 columns)
    candidate_gutters.sort_by_key(|&(pos, c)| (c, pos));
    let mut chosen_p: Vec<usize> = Vec::new();
    for (pos, _c) in candidate_gutters {
        if chosen_p.iter().all(|&prev| prev.abs_diff(pos) >= 16) && chosen_p.len() < 3 {
            chosen_p.push(pos);
        }
    }
    chosen_p.sort_unstable();
    let splits: Vec<f32> = chosen_p
        .iter()
        .map(|&k| left + span * (k as f32 / 100.0))
        .collect();

    // Assign non-crossing lines to columns and verify each column has substantial ink & vertical overlap
    let num_cols = splits.len() + 1;
    let mut col_groups: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
    let mut col_top = vec![1.0f32; num_cols];
    let mut col_bot = vec![0.0f32; num_cols];
    let mut col_ink = vec![0.0f32; num_cols];
    let mut crossing_lines: Vec<usize> = Vec::new();

    for &i in indices {
        let b = boxes[i];
        let inset = (b.width() * 0.08).min(span * 0.012);
        let crosses = splits.iter().any(|&s| b.x0 + inset < s && b.x1 - inset > s);
        if crosses {
            crossing_lines.push(i);
            continue;
        }
        let cx = (b.x0 + b.x1) * 0.5;
        let col = splits.partition_point(|&s| s < cx);
        col_groups[col].push(i);
        col_top[col] = col_top[col].min(b.y0);
        col_bot[col] = col_bot[col].max(b.y1);
        col_ink[col] += b.width();
    }

    // Validate column structure: at least 2 populated columns with vertical overlap and balanced ink
    let valid_cols: Vec<usize> = (0..num_cols)
        .filter(|&c| col_groups[c].len() >= 3)
        .collect();
    if valid_cols.len() < 2 {
        return None;
    }

    // Check vertical overlap between adjacent columns
    let mut any_overlap = false;
    for pair in valid_cols.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let ov = col_bot[a].min(col_bot[b]) - col_top[a].max(col_top[b]);
        let max_ink = col_ink[a].max(col_ink[b]).max(1e-4);
        let min_ink = col_ink[a].min(col_ink[b]);
        if ov >= 0.14 && min_ink >= 0.25 * max_ink {
            any_overlap = true;
        }
    }
    if !any_overlap {
        return None;
    }
    if crossing_lines.len() * 6 > indices.len() {
        return None;
    }

    // Re-attach any rare crossing lines (e.g., an over-wide heading missed by spanner step)
    // to the nearest column by center X so zero lines are ever dropped!
    for i in crossing_lines {
        let cx = (boxes[i].x0 + boxes[i].x1) * 0.5;
        let col = splits.partition_point(|&s| s < cx);
        col_groups[col].push(i);
    }

    col_groups.retain(|g| !g.is_empty());
    if col_groups.len() >= 2 {
        Some((splits, col_groups))
    } else {
        None
    }
}

/// Find a strong horizontal whitespace gap separating distinct vertical bands (e.g. header/body).
fn find_whitespace_y_cut(boxes: &[BBoxNorm], indices: &[usize]) -> Option<Vec<Vec<usize>>> {
    if indices.len() < 8 {
        return None;
    }
    let mut heights: Vec<f32> = indices.iter().map(|&i| boxes[i].height()).collect();
    heights.sort_by(|a, b| a.total_cmp(b));
    let med_h = heights[heights.len() / 2].max(0.008);

    // Project Y intervals to find empty gaps >= 3.2 * median_height
    let mut y_intervals: Vec<(f32, f32)> = indices
        .iter()
        .map(|&i| (boxes[i].y0, boxes[i].y1))
        .collect();
    y_intervals.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_gap = 0.0f32;
    let mut best_y = 0.0f32;
    let mut cur_end = y_intervals[0].1;
    for &(y0, y1) in &y_intervals[1..] {
        if y0 > cur_end {
            let gap = y0 - cur_end;
            if gap > best_gap {
                best_gap = gap;
                best_y = (cur_end + y0) * 0.5;
            }
        }
        cur_end = cur_end.max(y1);
    }

    if best_gap < (med_h * 3.2).max(0.045) {
        return None;
    }

    let mut top = Vec::new();
    let mut bot = Vec::new();
    for &i in indices {
        if (boxes[i].y0 + boxes[i].y1) * 0.5 < best_y {
            top.push(i);
        } else {
            bot.push(i);
        }
    }
    if top.is_empty() || bot.is_empty() {
        return None;
    }
    Some(vec![top, bot])
}

fn sort_row_major<T>(lines: &mut [T], bounds: &impl Fn(&T) -> BBoxNorm) {
    lines.sort_by(|a, b| {
        let ba = bounds(a);
        let bb = bounds(b);
        let ca = (ba.y0 + ba.y1) * 0.5;
        let cb = (bb.y0 + bb.y1) * 0.5;
        ca.total_cmp(&cb).then_with(|| ba.x0.total_cmp(&bb.x0))
    });
}

fn sort_indices_row_major(boxes: &[BBoxNorm], indices: &mut [usize]) {
    indices.sort_by(|&a, &b| {
        let ca = (boxes[a].y0 + boxes[a].y1) * 0.5;
        let cb = (boxes[b].y0 + boxes[b].y1) * 0.5;
        ca.total_cmp(&cb)
    });
    let mut start = 0;
    while start < indices.len() {
        let first = boxes[indices[start]];
        let first_cy = (first.y0 + first.y1) * 0.5;
        let mut end = start + 1;
        while end < indices.len() {
            let cur = boxes[indices[end]];
            let cur_cy = (cur.y0 + cur.y1) * 0.5;
            let min_h = first.height().min(cur.height()).max(0.006);
            if cur_cy - first_cy < 0.45 * min_h {
                end += 1;
            } else {
                break;
            }
        }
        indices[start..end].sort_by(|&a, &b| boxes[a].x0.total_cmp(&boxes[b].x0));
        start = end;
    }
}

#[test]
fn two_columns_preserve_a_title_and_a_footer() {
    let mut boxes = vec![BBoxNorm::new(0.08, 0.02, 0.91, 0.07)];
    for row in 0..9 {
        let top = 0.12 + row as f32 * 0.08;
        boxes.push(BBoxNorm::new(0.08, top, 0.48, top + 0.05));
        boxes.push(BBoxNorm::new(0.53, top, 0.91, top + 0.05));
    }
    boxes.push(BBoxNorm::new(0.05, 0.95, 0.95, 0.99));
    assert!(columns(&mut boxes, |b| *b).is_some());
    assert_eq!(boxes[0].y0, 0.02);
    assert!(boxes[1..10].iter().all(|b| b.x1 < 0.5));
    assert!(boxes[10..19].iter().all(|b| b.x0 > 0.5));
    assert_eq!(boxes[19].y0, 0.95);
}

#[test]
fn three_columns_preserve_banner_and_order_left_mid_right() {
    let mut boxes = vec![BBoxNorm::new(0.05, 0.03, 0.95, 0.08)];
    for row in 0..6 {
        let top = 0.14 + row as f32 * 0.10;
        boxes.push(BBoxNorm::new(0.05, top, 0.30, top + 0.04));
        boxes.push(BBoxNorm::new(0.37, top, 0.62, top + 0.04));
        boxes.push(BBoxNorm::new(0.69, top, 0.95, top + 0.04));
    }
    assert!(columns(&mut boxes, |b| *b).is_some());
    assert_eq!(boxes[0].y0, 0.03);
    assert!(boxes[1..7].iter().all(|b| b.x1 <= 0.31));
    assert!(boxes[7..13].iter().all(|b| b.x0 >= 0.36 && b.x1 <= 0.63));
    assert!(boxes[13..19].iter().all(|b| b.x0 >= 0.68));
}

#[test]
fn full_width_lines_and_sparse_rows_are_not_split() {
    let mut boxes = vec![BBoxNorm::new(0.1, 0.1, 0.9, 0.9); 24];
    assert_eq!(columns(&mut boxes, |b| *b), None);
    assert_eq!(columns(&mut boxes[..3], |b| *b), None);
}
