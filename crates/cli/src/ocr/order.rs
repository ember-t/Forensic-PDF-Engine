use doc_ir::BBoxNorm;

/// Look for a persistent vertical gutter with substantial text on either side.
/// The input is already in row order. Ignore a few cross-gutter headings or
/// over-wide detections, but keep top/bottom matter outside the two columns.
pub(super) fn columns<T>(lines: &mut [T], bounds: impl Fn(&T) -> BBoxNorm) -> Option<f32> {
    if lines.len() < 10 {
        return None;
    }
    let boxes: Vec<_> = lines.iter().map(&bounds).collect();
    let left = boxes.iter().map(|b| b.x0).fold(1., f32::min);
    let right = boxes.iter().map(|b| b.x1).fold(0., f32::max);
    let span = right - left;
    if span < 0.3 {
        return None;
    }
    let mut best = None;
    let mut best_cost = f32::INFINITY;
    for i in 25..=75 {
        let split = left + span * i as f32 / 100.;
        let mut hits = [0usize; 2];
        let mut ink = [0f32; 2];
        let mut top = [1f32; 2];
        let mut bottom = [0f32; 2];
        let mut crossing = 0;
        let mut crossing_width = 0.;
        for b in &boxes {
            // The detector pads individual crops. Test the inner text bounds.
            let inset = (b.width() * 0.08).min(span * 0.01);
            if b.x0 + inset < split && b.x1 - inset > split {
                crossing += 1;
                crossing_width += b.width();
                continue;
            }
            let side = usize::from((b.x0 + b.x1) * 0.5 > split);
            hits[side] += 1;
            ink[side] += b.width();
            top[side] = top[side].min(b.y0);
            bottom[side] = bottom[side].max(b.y1);
        }
        // Repeated spanning lines are typical of forms and questionnaires.
        // A few full-width headings should not outweigh the body text.
        if hits[0].min(hits[1]) < 5
            || (crossing > 2 && crossing_width > 0.2 * (ink[0] + ink[1]))
            || crossing * 6 > boxes.len()
            || ink[0].min(ink[1]) < 0.4 * ink[0].max(ink[1])
            || bottom[0].min(bottom[1]) - top[0].max(top[1]) < 0.22
        {
            continue;
        }
        let cost = 3. * crossing as f32 / boxes.len() as f32
            + (ink[0] - ink[1]).abs() / (ink[0] + ink[1])
            + ((i - 50) as f32).abs() / 100.;
        if cost < best_cost {
            best_cost = cost;
            best = Some((split, top[0].max(top[1]), bottom[0].min(bottom[1])));
        }
    }
    let (split, start, end) = best?;
    lines.sort_by_key(|line| {
        let b = bounds(line);
        let y = (b.y0 + b.y1) * 0.5;
        if y < start {
            0
        } else if y > end {
            3
        } else if (b.x0 + b.x1) * 0.5 <= split {
            1
        } else {
            2
        }
    });
    Some(split)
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
fn full_width_lines_and_sparse_rows_are_not_split() {
    let mut boxes = vec![BBoxNorm::new(0.1, 0.1, 0.9, 0.9); 24];
    assert_eq!(columns(&mut boxes, |b| *b), None);
    assert_eq!(columns(&mut boxes[..3], |b| *b), None);
}
