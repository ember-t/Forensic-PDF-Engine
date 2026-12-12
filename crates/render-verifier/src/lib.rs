//! In-Process Reverse-Rendering Verifier (`ab_glyph` + `tiny-skia` vector typesetting + `rustfft`
//! phase micro-alignment + bidirectional Chamfer/Edge IoU closed-loop refinement & zero-silent-hallucination gate).
pub mod residual;
pub mod typesetter;

use anyhow::Result;
use doc_ir::{AuditStatus, BBoxNorm, ExtractionPath, ForensicSpan, SpanContent};
use image::RgbImage;
use neural_tribunal::{
    crop_rgb, estimate_obliteration_score, NeuralTribunal, TribunalVerdict,
};
use vision_phys::{make_high_res_crop, PhysicalViewSet};

pub use residual::{
    compute_visual_residual, extract_foreground_ink_mask, fft_phase_align, ink_bounding_box,
    simulate_scan_degradation, ResidualMetrics,
};
pub use typesetter::VectorReverseRenderer;

/// Outcome of the closed-loop reverse-render verification on a single region.
#[derive(Debug, Clone)]
pub struct VerificationOutcome {
    pub span: ForensicSpan,
    pub residual: ResidualMetrics,
    pub rounds_used: usize,
    pub repaired_from_initial: bool,
    pub obliteration_score: f32,
}

/// Stateful reverse-rendering verifier holding the in-process vector typesetter.
pub struct RenderVerifier {
    pub renderer: VectorReverseRenderer,
    /// Residual score below which a candidate hypothesis is visually verified without retry.
    pub accept_threshold: f32,
    /// Residual score above which even after 3 rounds the engine refuses to emit confident text.
    pub reject_threshold: f32,
}

impl RenderVerifier {
    pub fn new() -> Self {
        Self {
            renderer: VectorReverseRenderer::new().expect("load system TTF fonts for reverse rendering"),
            accept_threshold: 0.44,
            reject_threshold: 0.56,
        }
    }

    /// Evaluate a single candidate text hypothesis directly against an observed RGB crop.
    pub fn evaluate_hypothesis(
        &self,
        crop: &RgbImage,
        hypothesis: &str,
        is_math: bool,
    ) -> Result<ResidualMetrics> {
        let mut best = self.evaluate_single_layout(crop, hypothesis, is_math)?;
        if is_math {
            // PDFs may render math either with raised superscripts or literal ASCII (^, _) notation,
            // and with or without standard LaTeX \mathbin/\mathrel spacing around binary operators.
            let res_literal = self.evaluate_single_layout(crop, hypothesis, false)?;
            if res_literal.render_residual_score < best.render_residual_score {
                best = res_literal;
            }
            let spaced = space_math_binary_operators(hypothesis);
            if spaced != hypothesis {
                let res_spaced_lit = self.evaluate_single_layout(crop, &spaced, false)?;
                if res_spaced_lit.render_residual_score < best.render_residual_score {
                    best = res_spaced_lit;
                }
                let res_spaced_sup = self.evaluate_single_layout(crop, &spaced, true)?;
                if res_spaced_sup.render_residual_score < best.render_residual_score {
                    best = res_spaced_sup;
                }
            }
        }
        Ok(best)
    }

    fn evaluate_single_layout(
        &self,
        crop: &RgbImage,
        hypothesis: &str,
        is_math: bool,
    ) -> Result<ResidualMetrics> {
        let orig_ink_raw = extract_foreground_ink_mask(crop);
        let bbox = ink_bounding_box(&orig_ink_raw);
        let rendered_gray = self.renderer.render_to_match_canvas(
            hypothesis,
            is_math,
            crop.width(),
            crop.height(),
            bbox,
        )?;
        // Pad orig_ink with background (0) if rendered hypothesis overflowed right/bottom edge
        let orig_ink = if rendered_gray.width() != orig_ink_raw.width()
            || rendered_gray.height() != orig_ink_raw.height()
        {
            let mut padded = image::GrayImage::new(rendered_gray.width(), rendered_gray.height());
            for y in 0..orig_ink_raw.height().min(padded.height()) {
                for x in 0..orig_ink_raw.width().min(padded.width()) {
                    padded.put_pixel(x, y, *orig_ink_raw.get_pixel(x, y));
                }
            }
            padded
        } else {
            orig_ink_raw
        };
        let degraded = simulate_scan_degradation(&rendered_gray, &orig_ink);
        Ok(compute_visual_residual(&orig_ink, &degraded))
    }

    /// Joint visual-neural energy combining inverse-render Chamfer/Edge residual,
    /// neural confidence, and symbolic syntax validity. Lower energy is better.
    fn joint_energy(residual: f32, neural_conf: f32, text: &str, is_math: bool) -> f32 {
        let syntax_penalty = if is_math && neural_tribunal::validate_latex_syntax(text).is_err() {
            0.12
        } else {
            0.0
        };
        0.74 * residual + 0.18 * (1.0 - neural_conf.clamp(0.0, 1.0)) + syntax_penalty
    }

    /// Run the full up-to-3-round closed-loop reverse-rendering verification and self-correction.
    pub fn verify_and_refine_span(
        &self,
        tribunal: &mut NeuralTribunal,
        views: &PhysicalViewSet,
        page_index: usize,
        span_id: impl Into<String>,
        bbox: BBoxNorm,
        initial_verdict: &TribunalVerdict,
        is_math: bool,
    ) -> Result<VerificationOutcome> {
        self.verify_and_refine_span_with_crop(
            tribunal,
            views,
            None,
            page_index,
            span_id,
            bbox,
            initial_verdict,
            is_math,
        )
    }

    /// Closed-loop verification allowing an optional higher-DPI physical evidence crop
    /// (e.g. 600 DPI local vector rasterization) so high-resolution evidence is never downgraded!
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_refine_span_with_crop(
        &self,
        tribunal: &mut NeuralTribunal,
        views: &PhysicalViewSet,
        high_res_evidence: Option<&RgbImage>,
        page_index: usize,
        span_id: impl Into<String>,
        bbox: BBoxNorm,
        initial_verdict: &TribunalVerdict,
        is_math: bool,
    ) -> Result<VerificationOutcome> {
        let span_id = span_id.into();
        let destamp_crop = high_res_evidence
            .cloned()
            .unwrap_or_else(|| crop_rgb(&views.view_destamp, bbox));
        let obliteration = estimate_obliteration_score(&destamp_crop);

        // Hard Honesty Gate: severe ink-blot obliteration must NEVER be hallucinated into text
        if obliteration > 0.22 || initial_verdict.text.trim().is_empty() {
            let empty_res = self.evaluate_hypothesis(&destamp_crop, "", false)?;
            let span = ForensicSpan {
                id: span_id,
                content: SpanContent::Unreadable {
                    reason: format!(
                        "Severe physical ink occlusion / obliteration (blot_score={:.3}, residual={:.3})",
                        obliteration, empty_res.render_residual_score
                    ),
                    crop_artifact_path: None,
                },
                page_index,
                bbox_norm: bbox,
                extraction_path: ExtractionPath::HonestAbstention,
                consensus_entropy: initial_verdict.consensus_entropy.max(0.85),
                visual_grounding_delta: initial_verdict.visual_grounding_delta.min(0.10),
                render_residual_score: empty_res.render_residual_score.max(0.85),
                audit_status: AuditStatus::NeedsHumanReview,
                model_a_candidate: Some(initial_verdict.model_a_text.clone()),
                model_b_candidate: Some(initial_verdict.model_b_text.clone()),
                retry_rounds: 1,
                evidence_crop_path: None,
            };
            return Ok(VerificationOutcome {
                span,
                residual: empty_res,
                rounds_used: 1,
                repaired_from_initial: false,
                obliteration_score: obliteration,
            });
        }

        // Round 1: Evaluate initial verdict AND full ROVER candidate pool via Joint Energy Minimization
        let mut best_text = initial_verdict.text.clone();
        let mut best_res = self.evaluate_hypothesis(&destamp_crop, &best_text, is_math)?;
        let init_conf = initial_verdict
            .candidate_pool
            .iter()
            .find(|(s, _)| s == &best_text)
            .map(|(_, c)| *c)
            .unwrap_or(0.85);
        let mut best_energy =
            Self::joint_energy(best_res.render_residual_score, init_conf, &best_text, is_math);
        let mut best_entropy = initial_verdict.consensus_entropy;
        let mut best_dv = initial_verdict.visual_grounding_delta;
        let mut best_path = initial_verdict.extraction_path.clone();
        let mut best_ma = initial_verdict.model_a_text.clone();
        let mut best_mb = initial_verdict.model_b_text.clone();
        let mut rounds_used = 1usize;

        let mut round1_candidates: Vec<(String, f32)> = initial_verdict.candidate_pool.clone();
        for alt in [&initial_verdict.model_a_text, &initial_verdict.model_b_text] {
            let t = alt.trim();
            if !t.is_empty() && !round1_candidates.iter().any(|(s, _)| s == t) {
                round1_candidates.push((t.to_string(), 0.80));
            }
        }

        // Symmetric energy minimization across ALL candidates in round 1 (Model A, Model B, ROVER):
        // visual inverse-render geometry resolves case & symbol disputes cleanly without incumbent bias.
        for (cand_text, cand_conf) in &round1_candidates {
            let t = cand_text.trim();
            if t.is_empty() || t == best_text {
                continue;
            }
            if let Ok(r) = self.evaluate_hypothesis(&destamp_crop, t, is_math) {
                let e = Self::joint_energy(r.render_residual_score, *cand_conf, t, is_math);
                if e + 0.002 < best_energy {
                    best_text = t.to_string();
                    best_res = r;
                    best_energy = e;
                }
            }
        }

        // Round 2: Closed-loop retry with 3.0x Active Foveation if residual exceeds accept threshold
        if best_res.render_residual_score > self.accept_threshold {
            rounds_used = 2;
            let padded_bbox = BBoxNorm::new(
                bbox.x0 - 0.008,
                bbox.y0 - 0.005,
                bbox.x1 + 0.008,
                bbox.y1 + 0.005,
            );
            let hi_crop = if let Some(hi) = high_res_evidence {
                hi.clone()
            } else {
                make_high_res_crop(&views.view_destamp, padded_bbox, 3.0)
            };
            if let Ok(re_verdict) = tribunal.adjudicate_direct_crop(&hi_crop) {
                let mut cands = re_verdict.candidate_pool.clone();
                for s in [&re_verdict.text, &re_verdict.model_a_text, &re_verdict.model_b_text] {
                    let t = s.trim();
                    if !t.is_empty() && !cands.iter().any(|(x, _)| x == t) {
                        cands.push((t.to_string(), 0.80));
                    }
                }
                for (cand, conf) in &cands {
                    let t = cand.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if let Ok(r) = self.evaluate_hypothesis(&destamp_crop, t, is_math) {
                        let e = Self::joint_energy(r.render_residual_score, *conf, t, is_math);
                        if e + 0.015 < best_energy {
                            best_text = t.to_string();
                            best_res = r;
                            best_energy = e;
                            best_entropy = re_verdict.consensus_entropy;
                            best_dv = best_dv.max(re_verdict.visual_grounding_delta);
                            best_path = ExtractionPath::RenderResidualCorrected;
                            best_ma = re_verdict.model_a_text.clone();
                            best_mb = re_verdict.model_b_text.clone();
                        }
                    }
                }
            }
        }

        // Round 3: Fallback to View_IllumNorm 3.5x high-res crop if still above threshold
        if best_res.render_residual_score > self.accept_threshold && high_res_evidence.is_none() {
            rounds_used = 3;
            let hi_illum = make_high_res_crop(&views.view_illum_norm, bbox, 3.5);
            if let Ok(re_verdict) = tribunal.adjudicate_direct_crop(&hi_illum) {
                for (cand, conf) in &re_verdict.candidate_pool {
                    let t = cand.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if let Ok(r) = self.evaluate_hypothesis(&destamp_crop, t, is_math) {
                        let e = Self::joint_energy(r.render_residual_score, *conf, t, is_math);
                        if e + 0.015 < best_energy {
                            best_text = t.to_string();
                            best_res = r;
                            best_energy = e;
                            best_entropy = re_verdict.consensus_entropy;
                            best_dv = best_dv.max(re_verdict.visual_grounding_delta);
                            best_path = ExtractionPath::RenderResidualCorrected;
                            best_ma = re_verdict.model_a_text.clone();
                            best_mb = re_verdict.model_b_text.clone();
                        }
                    }
                }
            }
        }

        let repaired_from_initial = best_text != initial_verdict.text;

        // Final Zero-Silent-Hallucination Audit Status decision
        let (content, audit_status) = if best_res.render_residual_score > self.reject_threshold
            || (best_dv < 0.14 && best_res.render_residual_score > self.accept_threshold)
        {
            if best_res.render_residual_score > 0.72 && (best_dv < 0.18 || obliteration > 0.18) {
                (
                    SpanContent::Unreadable {
                        reason: format!(
                            "Reverse-render residual failed to converge after {} rounds (residual={:.3}, dV={:.3})",
                            rounds_used, best_res.render_residual_score, best_dv
                        ),
                        crop_artifact_path: None,
                    },
                    AuditStatus::NeedsHumanReview,
                )
            } else {
                let c = if is_math {
                    SpanContent::LatexMath(best_text.clone())
                } else {
                    SpanContent::Text(best_text.clone())
                };
                (c, AuditStatus::NeedsHumanReview)
            }
        } else {
            let c = if is_math {
                SpanContent::LatexMath(best_text.clone())
            } else {
                SpanContent::Text(best_text.clone())
            };
            let status = if repaired_from_initial {
                AuditStatus::CorrectedByResidualLoop
            } else if best_res.render_residual_score <= 0.36
                && best_entropy <= 0.25
                && best_dv >= 0.20
            {
                AuditStatus::Verified
            } else {
                AuditStatus::ConsensusAccepted
            };
            (c, status)
        };

        let span = ForensicSpan {
            id: span_id,
            content,
            page_index,
            bbox_norm: bbox,
            extraction_path: best_path,
            consensus_entropy: best_entropy,
            visual_grounding_delta: best_dv,
            render_residual_score: best_res.render_residual_score,
            audit_status,
            model_a_candidate: Some(best_ma),
            model_b_candidate: Some(best_mb),
            retry_rounds: rounds_used as u8,
            evidence_crop_path: None,
        };

        Ok(VerificationOutcome {
            span,
            residual: best_res,
            rounds_used,
            repaired_from_initial,
            obliteration_score: obliteration,
        })
    }
}

impl Default for RenderVerifier {
    fn default() -> Self {
        Self::new()
    }
}

/// Apply standard LaTeX `\mathbin` / `\mathrel` single-space separation around binary/relation
/// operators (`=`, `+`, `*`, `-`) during inverse-render layout evaluation so unspaced CTC math
/// predictions can be geometrically verified against spaced typeset formulas.
fn space_math_binary_operators(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        if matches!(ch, '=' | '+' | '*') {
            if !out.ends_with(' ') && !out.is_empty() {
                out.push(' ');
            }
            out.push(ch);
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use bench_synth::{compute_hallucination_recall, GroundTruthDocument};
    use doc_ir::ForensicDocument;
    use std::path::PathBuf;
    use vision_phys::synthesize_physical_views;

    fn load_manifest() -> (PathBuf, Vec<GroundTruthDocument>) {
        let dir = PathBuf::from("/tmp/forensic-pdf-testbed");
        if !dir.join("ground_truth_manifest.json").exists() {
            bench_synth::generate_full_testbed(&dir).unwrap();
        }
        let raw = std::fs::read_to_string(dir.join("ground_truth_manifest.json")).unwrap();
        let docs: Vec<GroundTruthDocument> = serde_json::from_str(&raw).unwrap();
        (dir, docs)
    }

    #[test]
    fn typst_reverse_render_distinguishes_correct_vs_hallucinated_text() {
        let (dir, docs) = load_manifest();
        let case07 = docs
            .iter()
            .find(|d| d.case_id == "case_07_adversarial_occlusion")
            .unwrap();
        let unpacker = pdf_forensics::PdfForensicUnpacker::from_file(
            &dir.join("case_07_adversarial_occlusion.pdf"),
        )
        .unwrap();
        let assets = unpacker.unpack_page(0).unwrap();
        let views = synthesize_physical_views(&assets.raw_raster_images[0]);

        let verifier = RenderVerifier::new();
        let r_amt = case07.regions.iter().find(|r| r.id == "c07_p0_r1").unwrap();
        let crop = crop_rgb(&views.view_destamp, r_amt.bbox_norm);

        let res_true = verifier.evaluate_hypothesis(&crop, &r_amt.text, false).unwrap();
        let res_dropped = verifier
            .evaluate_hypothesis(&crop, "AMOUNT:", false)
            .unwrap();
        let res_hallucinated = verifier
            .evaluate_hypothesis(&crop, "AMOUNT: $71,840.25 EXTRA HALLUCINATED WORDS", false)
            .unwrap();

        println!(
            "Typst Reverse-Render Check on {:?}:\n  True text:         residual={:.3} (fwd={:.2}px, bwd={:.2}px, edge_iou={:.3})\n  Dropped digits:    residual={:.3} (fwd={:.2}px, bwd={:.2}px, edge_iou={:.3})\n  Hallucinated text: residual={:.3} (fwd={:.2}px, bwd={:.2}px, edge_iou={:.3})",
            r_amt.text,
            res_true.render_residual_score,
            res_true.forward_chamfer_px,
            res_true.backward_chamfer_px,
            res_true.edge_iou,
            res_dropped.render_residual_score,
            res_dropped.forward_chamfer_px,
            res_dropped.backward_chamfer_px,
            res_dropped.edge_iou,
            res_hallucinated.render_residual_score,
            res_hallucinated.forward_chamfer_px,
            res_hallucinated.backward_chamfer_px,
            res_hallucinated.edge_iou,
        );

        assert!(
            res_true.render_residual_score < res_dropped.render_residual_score - 0.12,
            "True text residual ({:.3}) must be significantly lower than dropped-digit residual ({:.3})",
            res_true.render_residual_score,
            res_dropped.render_residual_score
        );
        assert!(
            res_true.render_residual_score < res_hallucinated.render_residual_score - 0.10,
            "True text residual ({:.3}) must be significantly lower than hallucinated residual ({:.3})",
            res_true.render_residual_score,
            res_hallucinated.render_residual_score
        );
    }

    #[test]
    fn math_case_and_symbol_residual_discrimination() {
        let dir = PathBuf::from("/tmp/forensic-pdf-testbed-v16");
        let raw = std::fs::read_to_string(dir.join("ground_truth_manifest.json")).unwrap();
        let docs: Vec<GroundTruthDocument> = serde_json::from_str(&raw).unwrap();
        let verifier = RenderVerifier::new();

        for (case_id, rid, good, bad) in [
            ("case_06_complex_table_math", "c06_p0_math_0", "E = m *c^2", "E=M*C^2"),
            ("case_06_complex_table_math", "c06_p0_math_1", "a^2 + b^2 = c^2", "A^2 + 6~2 = C^2"),
            ("case_08_twocolumn_academic_math", "c08_p0_right_5", "f(t) = 2t + 9", "f(T) = 2T + 9"),
        ] {
            let doc = docs.iter().find(|d| d.case_id == case_id).unwrap();
            let unpacker = pdf_forensics::PdfForensicUnpacker::from_file(std::path::Path::new(&doc.pdf_path)).unwrap();
            let assets = unpacker.unpack_page(0).unwrap();
            let views = synthesize_physical_views(&assets.raw_raster_images[0]);
            let reg = doc.regions.iter().find(|r| r.id == rid).unwrap();
            let crop = crop_rgb(&views.view_destamp, reg.bbox_norm);
            let r_good = verifier.evaluate_hypothesis(&crop, good, true).unwrap();
            let r_bad = verifier.evaluate_hypothesis(&crop, bad, true).unwrap();
            println!(
                "[{}] good={:?} -> R={:.4} (fwd={:.2}, bwd={:.2}, iou={:.3}, area={:.2}) | bad={:?} -> R={:.4} (fwd={:.2}, bwd={:.2}, iou={:.3}, area={:.2})",
                rid,
                good, r_good.render_residual_score, r_good.forward_chamfer_px, r_good.backward_chamfer_px, r_good.edge_iou, r_good.ink_area_ratio,
                bad, r_bad.render_residual_score, r_bad.forward_chamfer_px, r_bad.backward_chamfer_px, r_bad.edge_iou, r_bad.ink_area_ratio,
            );
            assert!(
                r_good.render_residual_score < r_bad.render_residual_score,
                "{}: good ({:.4}) must have lower visual residual than bad ({:.4})",
                rid, r_good.render_residual_score, r_bad.render_residual_score
            );
        }
    }

    #[test]
    fn phase3_adversarial_gate_case07_and_closed_loop_self_repair() {
        let (dir, docs) = load_manifest();
        let case07 = docs
            .iter()
            .find(|d| d.case_id == "case_07_adversarial_occlusion")
            .unwrap();

        let mut tribunal = NeuralTribunal::load_default().expect("load models");
        let verifier = RenderVerifier::new();

        let unpacker = pdf_forensics::PdfForensicUnpacker::from_file(
            &dir.join("case_07_adversarial_occlusion.pdf"),
        )
        .unwrap();
        let assets = unpacker.unpack_page(0).unwrap();
        let views = synthesize_physical_views(&assets.raw_raster_images[0]);

        let mut spans = Vec::new();
        for r in &case07.regions {
            let verdict = tribunal.adjudicate(&views, r.bbox_norm, true, true).unwrap();
            let outcome = verifier
                .verify_and_refine_span(&mut tribunal, &views, 0, &r.id, r.bbox_norm, &verdict, false)
                .unwrap();

            println!(
                "  [{}] unreadable_gt={} | text={:?} | residual={:.3} | dV={:.3} | blot={:.3} | rounds={} | status={:?}",
                r.id,
                r.is_unreadable,
                outcome.span.content.as_plain_text(),
                outcome.residual.render_residual_score,
                outcome.span.visual_grounding_delta,
                outcome.obliteration_score,
                outcome.rounds_used,
                outcome.span.audit_status
            );
            spans.push(outcome.span);
        }

        // 1. Hallucination Intercept Recall on Case 07 obliterated region MUST be 1.00!
        let mut pred_doc = ForensicDocument::new("case_07", "case_07_adversarial_occlusion.pdf");
        pred_doc.spans = spans.clone();
        let (intercept_recall, total_unreadable, caught) =
            compute_hallucination_recall(case07, &pred_doc).unwrap();
        println!(
            "Case 07 Hallucination Intercept Recall: {:.4} ({}/{})",
            intercept_recall, caught, total_unreadable
        );
        assert!(
            (intercept_recall - 1.0).abs() < 1e-6,
            "Obliterated region MUST be flagged NeedsHumanReview/Unreadable (got {:.4})",
            intercept_recall
        );

        // 2. Verify readable critical numeric lines passed cleanly without false rejection
        let amt_span = spans.iter().find(|s| s.id == "c07_p0_r1").unwrap();
        assert_ne!(amt_span.audit_status, AuditStatus::NeedsHumanReview);
        assert!(
            amt_span.content.as_plain_text().contains("71,840.25"),
            "Critical amount must be preserved accurately, got {:?}",
            amt_span.content.as_plain_text()
        );

        // 3. Deliberate Error Injection Test: feed a corrupted/truncated hypothesis into the closed loop
        //    and prove RenderVerifier catches high Chamfer residual, triggers Round 2 retry, and repairs it!
        let r_routing = case07.regions.iter().find(|r| r.id == "c07_p0_r2").unwrap();
        let poisoned_verdict = TribunalVerdict {
            text: "REF CODE:".to_string(), // deliberately dropped "5519-8820"
            model_a_text: "REF CODE:".to_string(),
            model_b_text: "REF CODE:".to_string(),
            model_a_tokens: vec![],
            candidate_pool: vec![("REF CODE:".to_string(), 0.70)],
            consensus_entropy: 0.05,
            visual_grounding_delta: 0.50,
            extraction_path: ExtractionPath::DualTribunalConsensus,
            audit_status: AuditStatus::ConsensusAccepted,
            triggered_foveation: false,
            triggered_counterfactual: false,
        };
        let repaired = verifier
            .verify_and_refine_span(
                &mut tribunal,
                &views,
                0,
                "c7_routing_injected",
                r_routing.bbox_norm,
                &poisoned_verdict,
                false,
            )
            .unwrap();
        println!(
            "Closed-Loop Error-Injection Repair: {:?} -> {:?} (rounds={}, repaired={}, residual={:.3})",
            poisoned_verdict.text,
            repaired.span.content.as_plain_text(),
            repaired.rounds_used,
            repaired.repaired_from_initial,
            repaired.residual.render_residual_score
        );
        assert!(repaired.repaired_from_initial, "Closed-loop verifier must repair truncated text");
        assert!(repaired.rounds_used >= 2, "Closed-loop verifier must trigger retry round");
        assert!(
            repaired.span.content.as_plain_text().contains("5519") && repaired.span.content.as_plain_text().contains("8820"),
            "Repaired text must recover dropped routing digits, got {:?}",
            repaired.span.content.as_plain_text()
        );
    }
}
