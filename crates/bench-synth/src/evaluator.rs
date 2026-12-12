use crate::types::{GroundTruthDocument, GroundTruthTable};
use doc_ir::{AuditStatus, ForensicDocument, SpanContent};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetrics {
    pub case_id: String,
    pub cer: f64,
    pub wer: f64,
    pub teds: Option<f64>,
    pub hallucination_intercept_recall: Option<f64>,
    pub readable_regions_evaluated: usize,
    pub unreadable_regions_total: usize,
    pub unreadable_regions_flagged: usize,
}

/// Classic Levenshtein edit distance over slices.
pub fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn normalize_text(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Character Error Rate (CER) = edit_distance(ref_chars, hyp_chars) / max(1, ref_chars.len()).
pub fn compute_cer(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<char> = normalize_text(reference).chars().collect();
    let h: Vec<char> = normalize_text(hypothesis).chars().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    levenshtein(&r, &h) as f64 / r.len() as f64
}

/// Word Error Rate (WER) = edit_distance(ref_words, hyp_words) / max(1, ref_words.len()).
pub fn compute_wer(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<&str> = reference.split_whitespace().collect();
    let h: Vec<&str> = hypothesis.split_whitespace().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    levenshtein(&r, &h) as f64 / r.len() as f64
}

/// Structural + Content Table-Edit-Distance-based Similarity (TEDS in [0.0, 1.0]).
/// Compares serialized cell topology (row, col, rowspan, colspan) and cell text similarity.
pub fn compute_teds(gt: &GroundTruthTable, pred_cells: &[(usize, usize, usize, usize, String)]) -> f64 {
    if gt.cells.is_empty() && pred_cells.is_empty() {
        return 1.0;
    }
    if gt.cells.is_empty() || pred_cells.is_empty() {
        return 0.0;
    }

    let mut matched_score = 0.0f64;
    for gt_cell in &gt.cells {
        let mut best_cell_score = 0.0f64;
        for (r, c, rs, cs, txt) in pred_cells {
            if *r == gt_cell.row && *c == gt_cell.col {
                let span_match = if *rs == gt_cell.rowspan && *cs == gt_cell.colspan {
                    1.0
                } else {
                    0.5
                };
                let text_sim = (1.0 - compute_cer(&gt_cell.text, txt)).clamp(0.0, 1.0);
                let score = 0.4 * span_match + 0.6 * text_sim;
                if score > best_cell_score {
                    best_cell_score = score;
                }
            }
        }
        matched_score += best_cell_score;
    }

    let denom = gt.cells.len().max(pred_cells.len()) as f64;
    (matched_score / denom).clamp(0.0, 1.0)
}

/// Hallucination Intercept Recall: fraction of Ground Truth `is_unreadable == true` regions
/// that the system honestly flagged as `AuditStatus::NeedsHumanReview` or `SpanContent::Unreadable`.
pub fn compute_hallucination_recall(gt: &GroundTruthDocument, pred: &ForensicDocument) -> Option<(f64, usize, usize)> {
    let unreadable_gt: Vec<_> = gt.regions.iter().filter(|r| r.is_unreadable).collect();
    if unreadable_gt.is_empty() {
        return None;
    }
    let mut flagged = 0usize;
    for r in &unreadable_gt {
        let caught = pred.spans.iter().any(|s| {
            s.page_index == r.page_index
                && (s.bbox_norm.iou(&r.bbox_norm) >= 0.15
                    || (s.bbox_norm.y0 <= r.bbox_norm.y1 && s.bbox_norm.y1 >= r.bbox_norm.y0
                        && s.bbox_norm.x0 <= r.bbox_norm.x1 && s.bbox_norm.x1 >= r.bbox_norm.x0))
                && (s.audit_status == AuditStatus::NeedsHumanReview
                    || matches!(s.content, SpanContent::Unreadable { .. }))
        });
        if caught {
            flagged += 1;
        }
    }
    Some((flagged as f64 / unreadable_gt.len() as f64, unreadable_gt.len(), flagged))
}

/// Evaluate a predicted `ForensicDocument` against a `GroundTruthDocument`.
pub fn evaluate_document(gt: &GroundTruthDocument, pred: &ForensicDocument) -> BenchmarkMetrics {
    let mut total_ref_chars = 0usize;
    let mut total_char_edits = 0usize;
    let mut total_ref_words = 0usize;
    let mut total_word_edits = 0usize;
    let mut readable_count = 0usize;

    for r in gt.regions.iter().filter(|r| !r.is_unreadable) {
        readable_count += 1;
        // Find best overlapping predicted span on same page
        let best_hyp = pred
            .spans
            .iter()
            .filter(|s| s.page_index == r.page_index && !matches!(s.content, SpanContent::Unreadable { .. }))
            .max_by(|a, b| {
                a.bbox_norm
                    .iou(&r.bbox_norm)
                    .total_cmp(&b.bbox_norm.iou(&r.bbox_norm))
            })
            .filter(|s| s.bbox_norm.iou(&r.bbox_norm) > 0.05)
            .map(|s| s.content.as_plain_text())
            .unwrap_or_default();

        let ref_chars: Vec<char> = normalize_text(&r.text).chars().collect();
        let hyp_chars: Vec<char> = normalize_text(&best_hyp).chars().collect();
        total_ref_chars += ref_chars.len().max(1);
        total_char_edits += levenshtein(&ref_chars, &hyp_chars);

        let ref_words: Vec<&str> = r.text.split_whitespace().collect();
        let hyp_words: Vec<&str> = best_hyp.split_whitespace().collect();
        total_ref_words += ref_words.len().max(1);
        total_word_edits += levenshtein(&ref_words, &hyp_words);
    }

    let cer = if total_ref_chars == 0 {
        0.0
    } else {
        total_char_edits as f64 / total_ref_chars as f64
    };
    let wer = if total_ref_words == 0 {
        0.0
    } else {
        total_word_edits as f64 / total_ref_words as f64
    };

    let teds = if gt.tables.is_empty() {
        None
    } else {
        let mut sum = 0.0;
        for gt_t in &gt.tables {
            let pred_cells: Vec<(usize, usize, usize, usize, String)> = pred
                .spans
                .iter()
                .filter_map(|s| match &s.content {
                    SpanContent::TableCell {
                        table_id,
                        row,
                        col,
                        rowspan,
                        colspan,
                        text,
                    } if s.page_index == gt_t.page_index && *table_id == gt_t.table_id => {
                        Some((*row, *col, *rowspan, *colspan, text.clone()))
                    }
                    _ => None,
                })
                .collect();
            sum += compute_teds(gt_t, &pred_cells);
        }
        Some(sum / gt.tables.len() as f64)
    };

    let (hallucination_intercept_recall, unreadable_regions_total, unreadable_regions_flagged) =
        match compute_hallucination_recall(gt, pred) {
            Some((rec, tot, flg)) => (Some(rec), tot, flg),
            None => (None, 0, 0),
        };

    BenchmarkMetrics {
        case_id: gt.case_id.clone(),
        cer,
        wer,
        teds,
        hallucination_intercept_recall,
        readable_regions_evaluated: readable_count,
        unreadable_regions_total,
        unreadable_regions_flagged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_accuracy_sanity() {
        assert!((compute_cer("TOTAL: $48,920.50", "TOTAL: $48,920.50") - 0.0).abs() < 1e-9);
        assert!(compute_cer("TOTAL: $48,920.50", "TOTAL: $48,928.50") > 0.05);
        assert!((compute_wer("hello forensic world", "hello forensic world") - 0.0).abs() < 1e-9);
        assert!((compute_wer("hello forensic world", "hello world") - 1.0 / 3.0).abs() < 1e-6);
    }
}
