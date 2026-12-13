//! Pure-Rust Native PDF Text, Tiny-Text, and 2D Vector Math-to-LaTeX Reconstructor.
//!
//! Converts positioned PDF glyphs (`NativeGlyphAudit`) + PDF vector rules (`horizontal_rules`)
//! into column/cell-preserving text fragments, inline `$...$` math, display `$$...$$` equations,
//! and signals (`FormulaNeedsVisualOcr`) when an ArXiv Type-1 math font has missing/unmapped glyphs
//! so the visual ONNX formula recognizer can decode that exact region at high DPI.

use crate::NativeGlyphAudit;
use doc_ir::BBoxNorm;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeSpanKind {
    Text,
    DisplayMath,
    /// Math region containing unmapped/PUA Type-1 glyphs; should be cropped & decoded by visual MFR.
    FormulaNeedsVisualOcr,
    /// Rotated margin stamp (e.g. vertical arXiv identifier along page edge).
    MarginStamp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeLineFragment {
    pub bbox_norm: BBoxNorm,
    pub text: String,
    pub font_size_pt: f32,
    pub kind: NativeSpanKind,
    pub missing_unicode_ratio: f32,
    pub math_score: f32,
}

/// Normalize Unicode mathematical alphanumeric symbols (U+1D400..U+1D7FF) and common
/// typographic ligatures (ﬁ, ﬂ, ﬀ, ﬃ, ﬄ, −, –, —) into clean ASCII / LaTeX equivalents.
pub fn normalize_glyph_unicode(raw: &str, in_math: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        // Common PDF ligatures
        match ch {
            '\u{FB00}' => { out.push_str("ff"); continue; }
            '\u{FB01}' => { out.push_str("fi"); continue; }
            '\u{FB02}' => { out.push_str("fl"); continue; }
            '\u{FB03}' => { out.push_str("ffi"); continue; }
            '\u{FB04}' => { out.push_str("ffl"); continue; }
            '\u{00A0}' | '\u{2009}' | '\u{200A}' | '\u{202F}' => { out.push(' '); continue; }
            '\u{2212}' => { out.push('-'); continue; }
            _ => {}
        }

        if let Some(mapped) = map_math_alphanumeric(ch, in_math) {
            out.push_str(&mapped);
            continue;
        }

        if in_math {
            if let Some(latex) = unicode_to_latex_symbol(ch) {
                out.push_str(latex);
                out.push(' ');
                continue;
            }
        }
        out.push(ch);
    }
    out
}

fn map_math_alphanumeric(ch: char, in_math: bool) -> Option<String> {
    let cp = ch as u32;
    // Mathematical Bold / Italic / Bold Italic / Sans / Monospace Latin uppercase & lowercase
    let latin_ranges: &[(u32, u32, char, bool)] = &[
        (0x1D400, 0x1D419, 'A', true),  // Bold A-Z
        (0x1D41A, 0x1D433, 'a', true),  // Bold a-z
        (0x1D434, 0x1D44D, 'A', false), // Italic A-Z
        (0x1D44E, 0x1D467, 'a', false), // Italic a-z
        (0x1D468, 0x1D481, 'A', true),  // Bold Italic A-Z
        (0x1D482, 0x1D49B, 'a', true),  // Bold Italic a-z
        (0x1D5A0, 0x1D5B9, 'A', false), // Sans A-Z
        (0x1D5BA, 0x1D5D3, 'a', false), // Sans a-z
        (0x1D670, 0x1D689, 'A', false), // Mono A-Z
        (0x1D68A, 0x1D6A3, 'a', false), // Mono a-z
    ];
    for &(lo, hi, base, is_bold) in latin_ranges {
        if (lo..=hi).contains(&cp) {
            let c = char::from_u32(base as u32 + (cp - lo))?;
            return Some(if in_math && is_bold {
                format!("\\mathbf{{{c}}}")
            } else {
                c.to_string()
            });
        }
    }
    // Blackboard bold (Double-struck)
    if (0x1D538..=0x1D551).contains(&cp) {
        let c = char::from_u32('A' as u32 + (cp - 0x1D538))?;
        return Some(if in_math { format!("\\mathbb{{{c}}}") } else { c.to_string() });
    }
    // Mathematical digits
    for base_lo in [0x1D7CEu32, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6] {
        if (base_lo..=base_lo + 9).contains(&cp) {
            let c = char::from_u32('0' as u32 + (cp - base_lo))?;
            return Some(c.to_string());
        }
    }
    // Planck constant italic h
    if cp == 0x210E {
        return Some("h".to_string());
    }
    // Mathematical Italic Greek lowercase (U+1D6FC..=U+1D714)
    const GREEK_LOWER: [&str; 25] = [
        "\\alpha", "\\beta", "\\gamma", "\\delta", "\\varepsilon", "\\zeta", "\\eta", "\\theta",
        "\\iota", "\\kappa", "\\lambda", "\\mu", "\\nu", "\\xi", "o", "\\pi", "\\rho",
        "\\varsigma", "\\sigma", "\\tau", "\\upsilon", "\\varphi", "\\chi", "\\psi", "\\omega",
    ];
    for base in [0x1D6FCu32, 0x1D6C2, 0x1D736] {
        if (base..base + 25).contains(&cp) {
            return Some(format!("{} ", GREEK_LOWER[(cp - base) as usize]));
        }
    }
    None
}

pub fn unicode_to_latex_symbol(ch: char) -> Option<&'static str> {
    Some(match ch {
        'α' => "\\alpha", 'β' => "\\beta", 'γ' => "\\gamma", 'δ' => "\\delta",
        'ε' | 'ϵ' => "\\epsilon", 'ζ' => "\\zeta", 'η' => "\\eta", 'θ' | 'ϑ' => "\\theta",
        'ι' => "\\iota", 'κ' => "\\kappa", 'λ' => "\\lambda", 'μ' => "\\mu",
        'ν' => "\\nu", 'ξ' => "\\xi", 'π' | 'ϖ' => "\\pi", 'ρ' | 'ϱ' => "\\rho",
        'σ' | 'ς' => "\\sigma", 'τ' => "\\tau", 'υ' => "\\upsilon", 'φ' | 'ϕ' => "\\phi",
        'χ' => "\\chi", 'ψ' => "\\psi", 'ω' => "\\omega",
        'Γ' => "\\Gamma", 'Δ' => "\\Delta", 'Θ' => "\\Theta", 'Λ' => "\\Lambda",
        'Ξ' => "\\Xi", 'Π' => "\\Pi", 'Σ' => "\\Sigma", 'Υ' => "\\Upsilon",
        'Φ' => "\\Phi", 'Ψ' => "\\Psi", 'Ω' => "\\Omega",
        '∑' => "\\sum", '∏' => "\\prod", '∫' => "\\int", '∬' => "\\iint", '∮' => "\\oint",
        '√' => "\\sqrt", '∞' => "\\infty", '∂' => "\\partial", '∇' => "\\nabla",
        '±' => "\\pm", '∓' => "\\mp", '×' => "\\times", '÷' => "\\div", '·' | '⋅' => "\\cdot",
        '≤' | '⩽' => "\\leq", '≥' | '⩾' => "\\geq", '≠' => "\\neq", '≈' => "\\approx",
        '≡' => "\\equiv", '∼' | '˜' => "\\sim", '≃' => "\\simeq", '≅' => "\\cong",
        '∝' => "\\propto", '≪' => "\\ll", '≫' => "\\gg",
        '∈' => "\\in", '∉' => "\\notin", '∋' => "\\ni", '⊂' => "\\subset",
        '⊃' => "\\supset", '⊆' => "\\subseteq", '⊇' => "\\supseteq",
        '∪' => "\\cup", '∩' => "\\cap", '∅' => "\\emptyset",
        '∀' => "\\forall", '∃' => "\\exists", '¬' => "\\neg", '∧' => "\\land", '∨' => "\\lor",
        '→' => "\\to", '←' => "\\leftarrow", '↔' => "\\leftrightarrow",
        '⇒' => "\\Rightarrow", '⇐' => "\\Leftarrow", '⇔' => "\\Leftrightarrow",
        '↦' => "\\mapsto", '⊥' => "\\perp", '∥' => "\\parallel", '∠' => "\\angle",
        '⊗' => "\\otimes", '⊕' => "\\oplus", '∘' => "\\circ", '†' => "\\dagger",
        'ℓ' => "\\ell", 'ℏ' => "\\hbar", '…' | '⋯' => "\\cdots",
        'ℝ' => "\\mathbb{R}", 'ℕ' => "\\mathbb{N}", 'ℤ' => "\\mathbb{Z}",
        'ℂ' => "\\mathbb{C}", 'ℚ' => "\\mathbb{Q}", '𝔼' => "\\mathbb{E}", 'ℙ' => "\\mathbb{P}",
        '⟨' => "\\langle", '⟩' => "\\rangle", '⌈' => "\\lceil", '⌉' => "\\rceil",
        '⌊' => "\\lfloor", '⌋' => "\\rfloor",
        _ => return None,
    })
}

fn is_math_unicode_char(ch: char) -> bool {
    unicode_to_latex_symbol(ch).is_some()
        || ('\u{1D400}'..='\u{1D7FF}').contains(&ch)
        || ('\u{2200}'..='\u{22FF}').contains(&ch)
        || ('\u{2A00}'..='\u{2AFF}').contains(&ch)
}

fn is_missing_or_pua(g: &NativeGlyphAudit) -> bool {
    match &g.unicode_text {
        None => true,
        Some(s) if s.is_empty() => true,
        Some(s) => s.chars().any(|c| {
            c == '\u{FFFD}'
                || ('\u{E000}'..='\u{F8FF}').contains(&c)
                || (c.is_control() && c != '\t' && c != '\n' && c != '\r')
        }),
    }
}

/// Reconstruct clean native text lines, column/cell fragments, and 2D math expressions
/// from a page's positioned PDF glyphs and vector horizontal rules.
pub fn reconstruct_native_page_lines(
    glyphs: &[NativeGlyphAudit],
    horizontal_rules: &[BBoxNorm],
    page_w_pt: f32,
    page_h_pt: f32,
) -> Vec<NativeLineFragment> {
    if glyphs.is_empty() {
        return Vec::new();
    }

    let pw = page_w_pt.max(1.0);
    let ph = page_h_pt.max(1.0);

    // 1. Separate visible horizontal glyphs from rotated margin stamps (e.g. vertical arXiv stamps)
    let mut horiz_glyphs: Vec<usize> = Vec::with_capacity(glyphs.len());
    let mut rotated_glyphs: Vec<usize> = Vec::new();
    for (idx, g) in glyphs.iter().enumerate() {
        if g.is_invisible {
            continue;
        }
        // Skip pure whitespace-only glyphs unless needed; spaces are reconstructed geometrically
        let angle = g.angle_deg.rem_euclid(360.0);
        let near_horiz = angle <= 20.0 || angle >= 340.0;
        if near_horiz {
            horiz_glyphs.push(idx);
        } else {
            rotated_glyphs.push(idx);
        }
    }

    let mut out: Vec<NativeLineFragment> = Vec::new();

    // Emit rotated margin stamps (tagged so layout_roles can omit them from body Markdown)
    if !rotated_glyphs.is_empty() {
        let mut bx = glyphs[rotated_glyphs[0]].bbox_norm;
        let mut txt = String::new();
        for &idx in &rotated_glyphs {
            bx = bx.union(&glyphs[idx].bbox_norm);
            if let Some(u) = &glyphs[idx].unicode_text {
                txt.push_str(u);
            }
        }
        let cleaned = txt.trim().to_string();
        if !cleaned.is_empty() {
            out.push(NativeLineFragment {
                bbox_norm: bx,
                text: cleaned,
                font_size_pt: glyphs[rotated_glyphs[0]].font_size_pt,
                kind: NativeSpanKind::MarginStamp,
                missing_unicode_ratio: 0.0,
                math_score: 0.0,
            });
        }
    }

    if horiz_glyphs.is_empty() {
        return out;
    }

    // 2. Identify 2D vector fraction bars: short horizontal rules with glyphs directly above & below
    #[derive(Clone)]
    struct FractionNode {
        bbox: BBoxNorm,
        baseline_y: f32,
        font_size_pt: f32,
        latex: String,
        missing_count: usize,
        total_count: usize,
    }

    let mut consumed = vec![false; glyphs.len()];
    let mut fractions: Vec<FractionNode> = Vec::new();

    for rule in horizontal_rules {
        let rule_w_pt = rule.width() * pw;
        let rule_h_pt = rule.height() * ph;
        // Fraction bars are thin horizontal rules (typically 5pt..260pt wide, <= 2.5pt thick)
        if !(5.0..=260.0).contains(&rule_w_pt) || rule_h_pt > 2.5 {
            continue;
        }
        let ry = (rule.y0 + rule.y1) * 0.5;
        let x_pad = (4.0 / pw).max(rule.width() * 0.10);
        let y_reach = (28.0 / ph).clamp(0.015, 0.065);

        let mut num_idxs = Vec::new();
        let mut den_idxs = Vec::new();
        for &idx in &horiz_glyphs {
            if consumed[idx] {
                continue;
            }
            let g = &glyphs[idx];
            let gx = (g.bbox_norm.x0 + g.bbox_norm.x1) * 0.5;
            let gy = (g.bbox_norm.y0 + g.bbox_norm.y1) * 0.5;
            if gx < rule.x0 - x_pad || gx > rule.x1 + x_pad {
                continue;
            }
            if gy < ry && (ry - gy) <= y_reach && g.bbox_norm.y1 <= ry + (4.0 / ph) {
                num_idxs.push(idx);
            } else if gy > ry && (gy - ry) <= y_reach && g.bbox_norm.y0 >= ry - (4.0 / ph) {
                den_idxs.push(idx);
            }
        }

        // Guard against table horizontal borders: a fraction has compact numerator & denominator
        // tightly hugging the bar (within ~2.2x font size) and not spanning half the page width
        if !num_idxs.is_empty() && !den_idxs.is_empty() && rule.width() < 0.42 {
            let num_max_y = num_idxs.iter().map(|&i| glyphs[i].bbox_norm.y1).fold(0.0f32, f32::max);
            let den_min_y = den_idxs.iter().map(|&i| glyphs[i].bbox_norm.y0).fold(1.0f32, f32::min);
            let max_gap = (12.0 / ph).max(0.008);
            if (ry - num_max_y).abs() <= max_gap && (den_min_y - ry).abs() <= max_gap {
                let (num_str, num_miss) = render_glyph_sequence(glyphs, &num_idxs, pw, true);
                let (den_str, den_miss) = render_glyph_sequence(glyphs, &den_idxs, pw, true);
                if !num_str.trim().is_empty() && !den_str.trim().is_empty() {
                    let mut bbox = *rule;
                    let mut sz_sum = 0.0f32;
                    for &i in num_idxs.iter().chain(den_idxs.iter()) {
                        consumed[i] = true;
                        bbox = bbox.union(&glyphs[i].bbox_norm);
                        sz_sum += glyphs[i].font_size_pt;
                    }
                    let total_count = num_idxs.len() + den_idxs.len();
                    fractions.push(FractionNode {
                        bbox,
                        baseline_y: ry,
                        font_size_pt: (sz_sum / total_count as f32).max(6.0),
                        latex: format!("\\frac{{{}}}{{{}}}", num_str.trim(), den_str.trim()),
                        missing_count: num_miss + den_miss,
                        total_count,
                    });
                }
            }
        }
    }

    // 3. Build unified horizontal atoms (either a remaining glyph or a reconstructed FractionNode)
    #[derive(Clone)]
    enum Atom {
        Glyph(usize),
        Fraction(usize),
    }
    struct AtomItem {
        atom: Atom,
        bbox: BBoxNorm,
        baseline_y: f32,
        font_size_pt: f32,
    }

    let mut atoms: Vec<AtomItem> = Vec::with_capacity(horiz_glyphs.len() + fractions.len());
    for &idx in &horiz_glyphs {
        if consumed[idx] {
            continue;
        }
        let g = &glyphs[idx];
        atoms.push(AtomItem {
            atom: Atom::Glyph(idx),
            bbox: g.bbox_norm,
            baseline_y: g.baseline_y_norm,
            font_size_pt: g.font_size_pt,
        });
    }
    for (fi, f) in fractions.iter().enumerate() {
        atoms.push(AtomItem {
            atom: Atom::Fraction(fi),
            bbox: f.bbox,
            baseline_y: f.baseline_y,
            font_size_pt: f.font_size_pt,
        });
    }

    // Sort atoms top-to-bottom, left-to-right
    atoms.sort_by(|a, b| {
        a.baseline_y
            .total_cmp(&b.baseline_y)
            .then_with(|| a.bbox.x0.total_cmp(&b.bbox.x0))
    });

    // 4. Cluster atoms into horizontal line fragments (splitting across large horizontal gaps
    // so multi-column layouts and borderless tables keep separate per-column / per-cell boxes!)
    struct RawFragment {
        items: Vec<usize>, // indices into `atoms`
        bbox: BBoxNorm,
        anchor_y: f32,
        anchor_sz: f32,
        has_fraction: bool,
    }

    let mut fragments: Vec<RawFragment> = Vec::new();
    for (ai, item) in atoms.iter().enumerate() {
        // Find best matching existing fragment on the same vertical band & horizontally adjacent
        let mut best_fi: Option<usize> = None;
        let mut best_dx = f32::MAX;

        for (fi, frag) in fragments.iter().enumerate() {
            let ref_sz = frag.anchor_sz.max(item.font_size_pt).max(5.0);
            let ref_h_norm = ref_sz / ph;
            // Allow superscripts/subscripts within +/- 0.72 * line_height of anchor baseline
            let dy = (item.baseline_y - frag.anchor_y).abs();
            let y_overlap = (frag.bbox.y1.min(item.bbox.y1) - frag.bbox.y0.max(item.bbox.y0)).max(0.0);
            let same_band = dy <= ref_h_norm * 0.72
                || (y_overlap > 0.0 && dy <= ref_h_norm * 1.05)
                || (frag.has_fraction && dy <= ref_h_norm * 1.35);
            if !same_band {
                continue;
            }
            // Horizontal adjacency gate: don't bridge across column gutters or table cell gaps!
            let max_gap_norm = ((ref_sz * 1.95) / pw).clamp(0.012, 0.048);
            let dx = if item.bbox.x0 >= frag.bbox.x1 {
                item.bbox.x0 - frag.bbox.x1
            } else if frag.bbox.x0 >= item.bbox.x1 {
                frag.bbox.x0 - item.bbox.x1
            } else {
                0.0
            };
            if dx <= max_gap_norm && dx < best_dx {
                best_dx = dx;
                best_fi = Some(fi);
            }
        }

        if let Some(fi) = best_fi {
            let frag = &mut fragments[fi];
            frag.items.push(ai);
            frag.bbox = frag.bbox.union(&item.bbox);
            if matches!(item.atom, Atom::Fraction(_)) {
                frag.has_fraction = true;
            }
            // Keep anchor_y tied to normal-sized glyphs (avoid drifting onto a superscript)
            if item.font_size_pt >= frag.anchor_sz * 0.92 {
                let n = frag.items.len().min(6) as f32;
                frag.anchor_y = (frag.anchor_y * (n - 1.0) + item.baseline_y) / n;
                frag.anchor_sz = frag.anchor_sz.max(item.font_size_pt);
            }
        } else {
            fragments.push(RawFragment {
                items: vec![ai],
                bbox: item.bbox,
                anchor_y: item.baseline_y,
                anchor_sz: item.font_size_pt,
                has_fraction: matches!(item.atom, Atom::Fraction(_)),
            });
        }
    }

    // 4b. Merge any horizontally adjacent fragments on the same line (handles fractions or
    // superscripts whose slightly shifted baseline_y caused out-of-order clustering)
    let mut merged_any = true;
    while merged_any {
        merged_any = false;
        'merge_loop: for i in 0..fragments.len() {
            for j in (i + 1)..fragments.len() {
                let ref_sz = fragments[i].anchor_sz.max(fragments[j].anchor_sz).max(5.0);
                let ref_h_norm = ref_sz / ph;
                let dy = (fragments[i].anchor_y - fragments[j].anchor_y).abs();
                let y_ov = (fragments[i].bbox.y1.min(fragments[j].bbox.y1)
                    - fragments[i].bbox.y0.max(fragments[j].bbox.y0))
                .max(0.0);
                let min_h = fragments[i]
                    .bbox
                    .height()
                    .min(fragments[j].bbox.height())
                    .max(1e-4);
                let has_frac = fragments[i].has_fraction || fragments[j].has_fraction;
                let same_band = dy <= ref_h_norm * 0.85
                    || y_ov / min_h >= 0.40
                    || (has_frac && dy <= ref_h_norm * 1.35);
                if !same_band {
                    continue;
                }
                let dx = if fragments[j].bbox.x0 >= fragments[i].bbox.x1 {
                    fragments[j].bbox.x0 - fragments[i].bbox.x1
                } else if fragments[i].bbox.x0 >= fragments[j].bbox.x1 {
                    fragments[i].bbox.x0 - fragments[j].bbox.x1
                } else {
                    0.0
                };
                let max_gap_norm = ((ref_sz * 2.10) / pw).clamp(0.014, 0.048);
                if dx <= max_gap_norm {
                    let other = fragments.remove(j);
                    fragments[i].items.extend(other.items);
                    fragments[i].bbox = fragments[i].bbox.union(&other.bbox);
                    fragments[i].has_fraction |= other.has_fraction;
                    fragments[i].anchor_sz = fragments[i].anchor_sz.max(other.anchor_sz);
                    merged_any = true;
                    break 'merge_loop;
                }
            }
        }
    }

    // 5. Render each fragment into text / LaTeX (with superscripts, subscripts, & math scoring)
    for mut frag in fragments {
        frag.items.sort_by(|&a, &b| {
            atoms[a]
                .bbox
                .x0
                .total_cmp(&atoms[b].bbox.x0)
                .then_with(|| atoms[a].baseline_y.total_cmp(&atoms[b].baseline_y))
        });

        // Compute median baseline and dominant font size for this fragment
        let mut sizes: Vec<f32> = frag.items.iter().map(|&i| atoms[i].font_size_pt).collect();
        sizes.sort_by(|a, b| a.total_cmp(b));
        let dom_sz = sizes[(sizes.len() * 2 / 3).min(sizes.len() - 1)].max(4.0);

        let mut base_ys: Vec<f32> = frag
            .items
            .iter()
            .filter(|&&i| atoms[i].font_size_pt >= dom_sz * 0.85)
            .map(|&i| atoms[i].baseline_y)
            .collect();
        if base_ys.is_empty() {
            base_ys = frag.items.iter().map(|&i| atoms[i].baseline_y).collect();
        }
        base_ys.sort_by(|a, b| a.total_cmp(b));
        let base_y = base_ys[base_ys.len() / 2];

        // Count missing Unicode glyphs and math signal indicators
        let mut total_g = 0usize;
        let mut missing_g = 0usize;
        let mut math_char_count = 0usize;
        let mut op_count = 0usize;
        let mut alpha_word_chars = 0usize;
        let mut script_count = 0usize;

        for &ai in &frag.items {
            match atoms[ai].atom {
                Atom::Fraction(fi) => {
                    total_g += fractions[fi].total_count;
                    missing_g += fractions[fi].missing_count;
                    math_char_count += 4;
                }
                Atom::Glyph(gi) => {
                    total_g += 1;
                    let g = &glyphs[gi];
                    if is_missing_or_pua(g) {
                        missing_g += 1;
                    }
                    let dy = (g.baseline_y_norm - base_y) * ph;
                    if g.font_size_pt < dom_sz * 0.84 && dy.abs() > dom_sz * 0.16 {
                        script_count += 1;
                    }
                    if let Some(u) = &g.unicode_text {
                        for ch in u.chars() {
                            if is_math_unicode_char(ch) {
                                math_char_count += 1;
                            } else if matches!(ch, '=' | '+' | '<' | '>' | '^' | '_' | '{' | '}' | '|') {
                                op_count += 1;
                            } else if ch.is_alphabetic() {
                                alpha_word_chars += 1;
                            }
                        }
                    }
                }
            }
        }

        let missing_ratio = if total_g > 0 {
            missing_g as f32 / total_g as f32
        } else {
            0.0
        };

        // Heuristic math score in [0, 1]
        let frac_bonus = if frag.has_fraction { 0.65 } else { 0.0 };
        let sym_density = (math_char_count * 2 + op_count + script_count) as f32
            / total_g.max(1) as f32;
        let centered_bonus = if frag.bbox.x0 > 0.16 && frag.bbox.x1 < 0.86 && frag.bbox.width() < 0.62
        {
            0.18
        } else {
            0.0
        };
        let math_score = (frac_bonus + sym_density * 0.85 + centered_bonus).clamp(0.0, 1.0);

        let is_display_math = frag.has_fraction
            || (math_score >= 0.52 && (math_char_count >= 1 || op_count >= 1))
            || (centered_bonus > 0.0 && op_count >= 1 && alpha_word_chars <= 18 && total_g >= 3);

        // Render text with sub/superscript grouping
        let mut rendered = String::new();
        let mut prev_x1: Option<f32> = None;
        let mut cur_script: i8 = 0; // 0 = baseline, 1 = sup, -1 = sub
        let mut script_buf = String::new();

        let flush_script = |cur: &mut i8, buf: &mut String, dst: &mut String| {
            let trimmed = buf.trim();
            if !trimmed.is_empty() {
                if *cur == 1 {
                    dst.push_str(&format!("^{{{trimmed}}}"));
                } else if *cur == -1 {
                    dst.push_str(&format!("_{{{trimmed}}}"));
                }
            }
            buf.clear();
            *cur = 0;
        };

        for &ai in &frag.items {
            let item = &atoms[ai];
            match item.atom {
                Atom::Fraction(fi) => {
                    flush_script(&mut cur_script, &mut script_buf, &mut rendered);
                    if !rendered.is_empty() && !rendered.ends_with(' ') {
                        rendered.push(' ');
                    }
                    rendered.push_str(&fractions[fi].latex);
                    rendered.push(' ');
                    prev_x1 = Some(item.bbox.x1);
                }
                Atom::Glyph(gi) => {
                    let g = &glyphs[gi];
                    let raw = g.unicode_text.as_deref().unwrap_or("");
                    if raw.is_empty() {
                        prev_x1 = Some(item.bbox.x1);
                        continue;
                    }
                    let dy_pt = (g.baseline_y_norm - base_y) * ph;
                    let is_smaller = g.font_size_pt <= dom_sz * 0.85;
                    let next_script = if (is_smaller && dy_pt < -dom_sz * 0.18)
                        || dy_pt < -dom_sz * 0.34
                    {
                        1
                    } else if (is_smaller && dy_pt > dom_sz * 0.14) || dy_pt > dom_sz * 0.30 {
                        -1
                    } else {
                        0
                    };

                    if next_script != cur_script {
                        flush_script(&mut cur_script, &mut script_buf, &mut rendered);
                        cur_script = next_script;
                    }

                    let piece = normalize_glyph_unicode(raw, is_display_math || cur_script != 0);
                    if cur_script != 0 {
                        script_buf.push_str(&piece);
                    } else {
                        if let Some(px1) = prev_x1 {
                            let gap_pt = (item.bbox.x0 - px1) * pw;
                            let space_thresh = (dom_sz * 0.20).clamp(1.2, 6.0);
                            if gap_pt > space_thresh
                                && !rendered.is_empty()
                                && !rendered.ends_with(' ')
                                && !piece.starts_with(' ')
                            {
                                rendered.push(' ');
                            }
                        }
                        rendered.push_str(&piece);
                    }
                    prev_x1 = Some(item.bbox.x1);
                }
            }
        }
        flush_script(&mut cur_script, &mut script_buf, &mut rendered);

        let cleaned = collapse_spaces(&rendered);
        if cleaned.is_empty() && missing_g == 0 {
            continue;
        }

        // Determine if visual MFR is needed (e.g., ArXiv Type-1 CMMI/CMSY font with unmapped glyphs!)
        let kind = if missing_ratio >= 0.15 && (total_g >= 2) {
            NativeSpanKind::FormulaNeedsVisualOcr
        } else if is_display_math {
            NativeSpanKind::DisplayMath
        } else {
            NativeSpanKind::Text
        };

        // Wrap standalone inline math tokens cleanly for prose lines if they contain LaTeX scripts/macros
        let final_text = if kind == NativeSpanKind::Text {
            wrap_inline_math_if_needed(&cleaned)
        } else {
            cleaned
        };

        out.push(NativeLineFragment {
            bbox_norm: frag.bbox,
            text: final_text,
            font_size_pt: dom_sz,
            kind,
            missing_unicode_ratio: missing_ratio,
            math_score,
        });
    }

    out
}

fn render_glyph_sequence(
    glyphs: &[NativeGlyphAudit],
    idxs: &[usize],
    pw: f32,
    in_math: bool,
) -> (String, usize) {
    let mut sorted = idxs.to_vec();
    sorted.sort_by(|&a, &b| glyphs[a].bbox_norm.x0.total_cmp(&glyphs[b].bbox_norm.x0));
    let mut sizes: Vec<f32> = sorted.iter().map(|&i| glyphs[i].font_size_pt).collect();
    sizes.sort_by(|a, b| a.total_cmp(b));
    let dom_sz = sizes[(sizes.len() * 2 / 3).min(sizes.len().saturating_sub(1))].max(4.0);
    let mut base_ys: Vec<f32> = sorted
        .iter()
        .filter(|&&i| glyphs[i].font_size_pt >= dom_sz * 0.85)
        .map(|&i| glyphs[i].baseline_y_norm)
        .collect();
    if base_ys.is_empty() {
        base_ys = sorted.iter().map(|&i| glyphs[i].baseline_y_norm).collect();
    }
    base_ys.sort_by(|a, b| a.total_cmp(b));
    let base_y = base_ys[base_ys.len() / 2];

    let mut out = String::new();
    let mut missing = 0usize;
    let mut prev_x1: Option<f32> = None;
    let mut cur_script: i8 = 0;
    let mut script_buf = String::new();

    let flush = |cur: &mut i8, buf: &mut String, dst: &mut String| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            if *cur == 1 {
                dst.push_str(&format!("^{{{trimmed}}}"));
            } else if *cur == -1 {
                dst.push_str(&format!("_{{{trimmed}}}"));
            }
        }
        buf.clear();
        *cur = 0;
    };

    for &gi in &sorted {
        let g = &glyphs[gi];
        if is_missing_or_pua(g) {
            missing += 1;
            continue;
        }
        if let Some(u) = &g.unicode_text {
            let is_smaller = g.font_size_pt <= dom_sz * 0.85;
            let dy_norm = g.baseline_y_norm - base_y;
            let next_script = if is_smaller && dy_norm < -0.002 {
                1
            } else if is_smaller && dy_norm > 0.002 {
                -1
            } else {
                0
            };
            if next_script != cur_script {
                flush(&mut cur_script, &mut script_buf, &mut out);
                cur_script = next_script;
            }
            let piece = normalize_glyph_unicode(u, in_math);
            if cur_script != 0 {
                script_buf.push_str(&piece);
            } else {
                if let Some(px1) = prev_x1 {
                    let gap_pt = (g.bbox_norm.x0 - px1) * pw;
                    if gap_pt > (g.font_size_pt * 0.24).clamp(1.2, 5.0)
                        && !out.ends_with(' ')
                        && !piece.starts_with(' ')
                    {
                        out.push(' ');
                    }
                }
                out.push_str(&piece);
            }
            prev_x1 = Some(g.bbox_norm.x1);
        }
    }
    flush(&mut cur_script, &mut script_buf, &mut out);
    (collapse_spaces(&out), missing)
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_sp = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_sp {
                out.push(' ');
                prev_sp = true;
            }
        } else {
            out.push(ch);
            prev_sp = false;
        }
    }
    out
}

/// If a prose line contains reconstructed superscripts/subscripts or math Unicode symbols
/// (like `x^{2}` or `α + β`), wrap those contiguous math expressions in `$...$` without
/// breaking normal English words or citation brackets like `[1]`.
fn wrap_inline_math_if_needed(line: &str) -> String {
    if line.contains('$') {
        return line.to_string();
    }
    let has_latex_or_math = line.contains("^{")
        || line.contains("_{")
        || line.contains("\\frac{")
        || line.chars().any(is_math_unicode_char);
    if !has_latex_or_math {
        return line.to_string();
    }

    // Tokenize by whitespace and wrap contiguous math tokens in `$...$`
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if is_math_token(tokens[i]) {
            let start = i;
            i += 1;
            while i < tokens.len()
                && (is_math_token(tokens[i])
                    || matches!(tokens[i], "=" | "+" | "-" | "<" | ">" | "/" | ","))
            {
                i += 1;
            }
            // Don't swallow trailing sentence punctuation inside `$...$`
            let mut joined = tokens[start..i]
                .iter()
                .map(|t| normalize_glyph_unicode(t, true))
                .collect::<Vec<_>>()
                .join(" ");
            let mut trail = String::new();
            while let Some(last) = joined.chars().last() {
                if matches!(last, '.' | ',' | ';' | ':' | ')') && !joined.contains('(') {
                    trail.insert(0, last);
                    joined.pop();
                } else {
                    break;
                }
            }
            let inner = collapse_spaces(&joined);
            if !inner.is_empty() {
                out.push(format!("${inner}${trail}"));
            }
        } else {
            out.push(tokens[i].to_string());
            i += 1;
        }
    }
    out.join(" ")
}

fn is_math_token(tok: &str) -> bool {
    // Avoid wrapping plain citation superscripts like `word^{1}` unless variable-like
    if tok.contains("\\frac{") || tok.contains('\\') || tok.chars().any(is_math_unicode_char) {
        return true;
    }
    if tok.contains("^{") || tok.contains("_{") {
        // Distinguish `x^{2}` / `f_{i}` from English prose footnote `theorem^{1}`
        let prefix = tok.split(&['^', '_'][..]).next().unwrap_or("");
        return prefix.len() <= 3;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_glyph(text: &str, x0: f32, y_base: f32, sz: f32, pw: f32, ph: f32) -> NativeGlyphAudit {
        let w = (sz * 0.55) / pw;
        NativeGlyphAudit {
            char_code: text.chars().next().map(|c| c as u32).unwrap_or(0),
            unicode_text: Some(text.to_string()),
            bbox_norm: BBoxNorm::new(x0, y_base - (sz * 0.85) / ph, x0 + w, y_base + (sz * 0.2) / ph),
            font_size_pt: sz,
            baseline_y_norm: y_base,
            angle_deg: 0.0,
            is_invisible: false,
        }
    }

    #[test]
    fn reconstructs_2d_fraction_and_superscripts() {
        let (pw, ph) = (600.0, 800.0);
        // Build `E = \frac{a + b}{c^{2}}` centered on page
        let glyphs = vec![
            mk_glyph("E", 0.30, 0.40, 12.0, pw, ph),
            mk_glyph("=", 0.33, 0.40, 12.0, pw, ph),
            // Numerator above y=0.395
            mk_glyph("a", 0.38, 0.385, 10.0, pw, ph),
            mk_glyph("+", 0.40, 0.385, 10.0, pw, ph),
            mk_glyph("b", 0.42, 0.385, 10.0, pw, ph),
            // Denominator below y=0.395
            mk_glyph("c", 0.39, 0.415, 10.0, pw, ph),
            mk_glyph("2", 0.405, 0.408, 7.0, pw, ph),
        ];
        let rule = BBoxNorm::new(0.375, 0.394, 0.435, 0.396);
        let lines = reconstruct_native_page_lines(&glyphs, &[rule], pw, ph);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].kind, NativeSpanKind::DisplayMath);
        assert!(
            lines[0].text.contains("\\frac{a + b}"),
            "expected reconstructed fraction, got: {}",
            lines[0].text
        );
    }

    #[test]
    fn splits_two_column_glyphs_without_merging_gutter() {
        let (pw, ph) = (600.0, 800.0);
        let glyphs = vec![
            mk_glyph("L", 0.10, 0.20, 10.0, pw, ph),
            mk_glyph("1", 0.112, 0.20, 10.0, pw, ph),
            mk_glyph("R", 0.55, 0.20, 10.0, pw, ph),
            mk_glyph("1", 0.562, 0.20, 10.0, pw, ph),
        ];
        let lines = reconstruct_native_page_lines(&glyphs, &[], pw, ph);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "L1");
        assert_eq!(lines[1].text, "R1");
    }

    #[test]
    fn flags_missing_type1_math_glyphs_for_visual_mfr() {
        let (pw, ph) = (600.0, 800.0);
        let mut g1 = mk_glyph("x", 0.35, 0.50, 11.0, pw, ph);
        g1.unicode_text = None;
        let mut g2 = mk_glyph("=", 0.37, 0.50, 11.0, pw, ph);
        g2.unicode_text = None;
        let g3 = mk_glyph("1", 0.39, 0.50, 11.0, pw, ph);
        let lines = reconstruct_native_page_lines(&[g1, g2, g3], &[], pw, ph);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].kind, NativeSpanKind::FormulaNeedsVisualOcr);
    }
}
