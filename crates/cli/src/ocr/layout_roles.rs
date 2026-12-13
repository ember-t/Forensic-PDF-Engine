//! Geometric & Structural Document Role Classifier:
//! Separates running headers, footers, page numbers, rotated margin stamps (e.g. arXiv IDs),
//! headings, display equations, and body prose — plus visual math region scoring for scanned pages.

use doc_ir::BBoxNorm;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LineRole {
    Body,
    Heading,
    DisplayMath,
    Header,
    Footer,
    PageNumber,
    MarginStamp,
    TableCell,
}

impl LineRole {
    /// True for running chrome (headers, footers, page numbers, margin stamps) that should be
    /// omitted from clean body Markdown while staying preserved in `audit.json` & `review.html`.
    pub fn is_chrome(self) -> bool {
        matches!(
            self,
            LineRole::Header | LineRole::Footer | LineRole::PageNumber | LineRole::MarginStamp
        )
    }
}

pub struct RoleInput<'a> {
    pub text: &'a str,
    pub bbox: BBoxNorm,
    pub angle_deg: f32,
    pub is_table_cell: bool,
    pub is_display_math: bool,
    pub is_margin_stamp: bool,
}

/// Classify all lines on a page using vertical margins, vertical whitespace separation,
/// rotation angles, page-number patterns, and relative typography scale.
pub fn classify_page_roles(items: &[RoleInput<'_>]) -> Vec<LineRole> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }

    // Compute median line height of non-rotated, non-empty lines for heading/gap calibration
    let mut heights: Vec<f32> = items
        .iter()
        .filter(|it| !it.is_margin_stamp && it.angle_deg.abs() <= 35.0 && !it.text.trim().is_empty())
        .map(|it| it.bbox.height())
        .collect();
    heights.sort_by(|a, b| a.total_cmp(b));
    let med_h = if heights.is_empty() {
        0.018
    } else {
        heights[heights.len() / 2].clamp(0.008, 0.05)
    };

    // Find body content vertical extent (excluding extreme 9% margins and rotated stamps)
    let body_ys: Vec<(f32, f32)> = items
        .iter()
        .filter(|it| {
            !it.is_margin_stamp
                && it.angle_deg.abs() <= 35.0
                && it.bbox.y0 > 0.095
                && it.bbox.y1 < 0.905
        })
        .map(|it| (it.bbox.y0, it.bbox.y1))
        .collect();
    let body_top = body_ys.iter().map(|&(y0, _)| y0).fold(0.15f32, f32::min);
    let body_bot = body_ys.iter().map(|&(_, y1)| y1).fold(0.85f32, f32::max);

    let mut roles = Vec::with_capacity(n);
    for it in items {
        let txt = it.text.trim();
        if it.is_table_cell {
            roles.push(LineRole::TableCell);
            continue;
        }
        if it.is_margin_stamp || is_vertical_margin_stamp(it.bbox, it.angle_deg, txt) {
            roles.push(LineRole::MarginStamp);
            continue;
        }
        if it.is_display_math {
            roles.push(LineRole::DisplayMath);
            continue;
        }

        // 1. Page number detection in top 12% or bottom 12% margin
        let in_top_margin = it.bbox.y1 <= 0.115;
        let in_bot_margin = it.bbox.y0 >= 0.885;
        if (in_top_margin || in_bot_margin) && is_page_number_text(txt) {
            roles.push(LineRole::PageNumber);
            continue;
        }

        // 2. Running header in top 7.8% margin: short, small/normal height, separated from main body
        if it.bbox.y1 <= 0.078
            && (body_top - it.bbox.y1) >= (med_h * 0.75).max(0.012)
            && it.bbox.height() <= med_h * 1.18
            && txt.chars().count() <= 95
            && !looks_like_document_title(txt, it.bbox, med_h)
        {
            roles.push(LineRole::Header);
            continue;
        }

        // 3. Running footer in bottom 9.5% margin: separated from main body
        if it.bbox.y0 >= 0.905
            && (it.bbox.y0 - body_bot) >= (med_h * 0.75).max(0.012)
            && it.bbox.height() <= med_h * 1.35
            && txt.chars().count() <= 110
            && !looks_like_footnote_body(txt)
        {
            roles.push(LineRole::Footer);
            continue;
        }

        // 4. Section heading heuristic: significantly taller than median body text & concise
        if it.bbox.height() >= med_h * 1.38
            && txt.chars().count() <= 110
            && !txt.ends_with('.')
            && !txt.ends_with(',')
            && !looks_like_math_line(txt)
        {
            roles.push(LineRole::Heading);
            continue;
        }

        roles.push(LineRole::Body);
    }

    roles
}

/// Detect rotated arXiv / Bates / archive margin stamps hugging left or right page edges.
fn is_vertical_margin_stamp(bbox: BBoxNorm, angle_deg: f32, text: &str) -> bool {
    let near_left = bbox.x1 <= 0.09;
    let near_right = bbox.x0 >= 0.91;
    let vertical_shape = bbox.height() > bbox.width() * 2.4;
    let rotated = angle_deg.abs() >= 45.0;
    if (near_left || near_right) && (rotated || vertical_shape) {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    (near_left || near_right) && lower.contains("arxiv:")
}

/// Match standalone page numbers: `12`, `- 12 -`, `— 4 —`, `Page 3`, `Page 3 of 10`,
/// `3 / 12`, `[12]`, `iv`, `XIV`.
pub fn is_page_number_text(raw: &str) -> bool {
    let s = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '-' | '–' | '—' | '[' | ']' | '(' | ')' | '|' | '·' | '.'))
        .trim();
    if s.is_empty() || s.len() > 24 {
        return false;
    }
    // Pure Arabic page number (1..=9999)
    if s.len() <= 4 && s.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    // `Page 3`, `p. 12`, `Page 3 of 10`, `3 of 10`, `3 / 10`
    let lower = s.to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("page ")
        .or_else(|| lower.strip_prefix("p. "))
        .or_else(|| lower.strip_prefix("pp. "))
        .or_else(|| lower.strip_prefix("pg. "))
        .unwrap_or(&lower)
        .trim();
    if !stripped.is_empty() && stripped.len() <= 4 && stripped.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    if let Some((a, b)) = stripped
        .split_once(" of ")
        .or_else(|| stripped.split_once('/'))
    {
        let (a, b) = (a.trim(), b.trim());
        if !a.is_empty()
            && !b.is_empty()
            && a.len() <= 4
            && b.len() <= 4
            && a.chars().all(|c| c.is_ascii_digit())
            && b.chars().all(|c| c.is_ascii_digit())
        {
            return true;
        }
    }
    // Roman numerals (i..xxxix / I..XXXIX)
    if s.len() <= 6
        && s.chars()
            .all(|c| matches!(c, 'i' | 'v' | 'x' | 'l' | 'I' | 'V' | 'X' | 'L'))
    {
        return true;
    }
    false
}

fn looks_like_document_title(txt: &str, bbox: BBoxNorm, med_h: f32) -> bool {
    bbox.height() >= med_h * 1.4 && bbox.x0 > 0.12 && bbox.x1 < 0.88 && txt.len() >= 12
}

fn looks_like_footnote_body(txt: &str) -> bool {
    // Footnotes typically start with a footnote marker followed by a full sentence
    let t = txt.trim();
    if t.len() >= 45
        && (t.starts_with('*')
            || t.starts_with('†')
            || t.starts_with("1 ")
            || t.starts_with("2 ")
            || t.starts_with("3 "))
    {
        return true;
    }
    false
}

/// Detect whether a visually OCR'd line looks like a mathematical formula candidate that
/// should be re-decoded by the dedicated ONNX formula recognizer (`Pix2Text-MFR-1.5`).
pub fn looks_like_math_line(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return false;
    }
    if t.contains("\\frac")
        || t.contains("\\sum")
        || t.contains("\\int")
        || t.contains("\\sqrt")
        || t.contains("$$")
    {
        return true;
    }
    let mut math_ops = 0usize;
    let mut greek_or_sym = 0usize;
    let mut digits = 0usize;
    let mut letters = 0usize;
    let mut long_words = 0usize;

    for w in t.split_whitespace() {
        let alpha_len = w.chars().filter(|c| c.is_alphabetic()).count();
        if alpha_len >= 5 {
            long_words += 1;
        }
    }
    for ch in t.chars() {
        if matches!(
            ch,
            '=' | '+' | '<' | '>' | '^' | '_' | '≤' | '≥' | '≠' | '≈' | '±' | '×' | '÷'
        ) {
            math_ops += 1;
        } else if ('α'..='ω').contains(&ch)
            || ('Α'..='Ω').contains(&ch)
            || matches!(
                ch,
                '∑' | '∫' | '∏' | '√' | '∞' | '∂' | '∇' | '∈' | '⊂' | '∀' | '∃' | '→' | '⇒'
            )
        {
            greek_or_sym += 1;
        } else if ch.is_ascii_digit() {
            digits += 1;
        } else if ch.is_alphabetic() {
            letters += 1;
        }
    }

    if greek_or_sym >= 2 && long_words <= 2 {
        return true;
    }
    if math_ops >= 2 && long_words <= 2 && (letters + digits) >= 2 {
        return true;
    }
    if math_ops >= 1 && greek_or_sym >= 1 && long_words <= 1 {
        return true;
    }
    false
}

/// Stronger visual-geometry gate for triggering expensive Pix2Text-MFR-1.5 ONNX inference
/// on scanned pages: triggers on isolated centered equations, low-confidence garbled formula
/// crops, or high math-symbol density lines.
pub fn should_run_visual_formula_ocr(
    text: &str,
    bbox: BBoxNorm,
    confidence: f32,
    med_h: f32,
    visual_math_score: f32,
) -> bool {
    if visual_math_score >= 0.50 {
        return true;
    }
    if looks_like_math_line(text) {
        return true;
    }
    // Centered tall isolated block (typical of displayed fractions/integrals/matrices where
    // 1D PP-OCRv6 CTC drops confidence or emits short garble)
    let is_centered = bbox.x0 >= 0.14 && bbox.x1 <= 0.88 && bbox.width() <= 0.68;
    let is_tall_eq = bbox.height() >= med_h * 1.45 && bbox.height() <= 0.18;
    if is_centered && is_tall_eq && confidence < 0.88 && text.split_whitespace().count() <= 8 {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_headers_footers_page_numbers_and_arxiv_stamps() {
        let items = vec![
            RoleInput {
                text: "arXiv:2401.12345v2 [cs.CV] 12 Jan 2024",
                bbox: BBoxNorm::new(0.01, 0.20, 0.04, 0.78),
                angle_deg: 90.0,
                is_table_cell: false,
                is_display_math: false,
                is_margin_stamp: false,
            },
            RoleInput {
                text: "Journal of Document Analysis, Vol. 18",
                bbox: BBoxNorm::new(0.15, 0.03, 0.60, 0.05),
                angle_deg: 0.0,
                is_table_cell: false,
                is_display_math: false,
                is_margin_stamp: false,
            },
            RoleInput {
                text: "1 Introduction",
                bbox: BBoxNorm::new(0.10, 0.12, 0.35, 0.16),
                angle_deg: 0.0,
                is_table_cell: false,
                is_display_math: false,
                is_margin_stamp: false,
            },
            RoleInput {
                text: "This is standard body text in the main column of the paper.",
                bbox: BBoxNorm::new(0.10, 0.20, 0.88, 0.22),
                angle_deg: 0.0,
                is_table_cell: false,
                is_display_math: false,
                is_margin_stamp: false,
            },
            RoleInput {
                text: "Another standard line of body text inside the paragraph.",
                bbox: BBoxNorm::new(0.10, 0.24, 0.88, 0.26),
                angle_deg: 0.0,
                is_table_cell: false,
                is_display_math: false,
                is_margin_stamp: false,
            },
            RoleInput {
                text: "- 42 -",
                bbox: BBoxNorm::new(0.47, 0.94, 0.53, 0.96),
                angle_deg: 0.0,
                is_table_cell: false,
                is_display_math: false,
                is_margin_stamp: false,
            },
        ];
        let roles = classify_page_roles(&items);
        assert_eq!(roles[0], LineRole::MarginStamp);
        assert_eq!(roles[1], LineRole::Header);
        assert_eq!(roles[2], LineRole::Heading);
        assert_eq!(roles[3], LineRole::Body);
        assert_eq!(roles[5], LineRole::PageNumber);
    }

    #[test]
    fn recognizes_diverse_page_number_formats() {
        for s in ["1", "42", "- 7 -", "Page 3", "Page 12 of 40", "3/15", "iv", "XIV", "[9]"] {
            assert!(is_page_number_text(s), "expected page number: {s}");
        }
        for s in ["2024 Annual Report", "Figure 1: Results", "Introduction"] {
            assert!(!is_page_number_text(s), "should NOT be page number: {s}");
        }
    }
}
