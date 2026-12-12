//! Pure-Rust Heterogeneous Neural Tribunal (`candle` TrOCR + `ort` PP-OCRv5)
//! with Myers Diff Consensus Entropy, Active Foveation, Counterfactual Grounding ΔV,
//! and Neuro-Symbolic Constraints.
pub mod consensus;
pub mod ppocr_ort;
pub mod trocr_candle;
pub mod weights;

use anyhow::Result;
use doc_ir::BBoxNorm;
use image::RgbImage;
use std::path::Path;
use vision_phys::PhysicalViewSet;

pub use consensus::{
    adjudicate_region, apply_counterfactual_occlusion, compute_consensus_entropy, crop_rgb,
    estimate_obliteration_score, is_critical_numeric_or_math, measure_counterfactual_grounding,
    myers_char_disagreement, rover_lattice_fuse, validate_latex_syntax, validate_table_conservation,
    TribunalVerdict,
};
pub use ppocr_ort::PaddleOcrOrtEngine;
pub use trocr_candle::{ModelPrediction, TokenScore, TrOcrCandleEngine};
pub use weights::{default_cache_dir, ensure_all_weights, ModelWeightPaths};

/// Stateful pure-Rust heterogeneous neural tribunal holding both orthogonal OCR architectures in memory.
pub struct NeuralTribunal {
    pub model_a: TrOcrCandleEngine,
    pub model_b: PaddleOcrOrtEngine,
}

impl NeuralTribunal {
    /// Download/cache weights if needed and load BOTH architecturally heterogeneous engines on CPU/accelerator.
    pub fn load_default() -> Result<Self> {
        let dir = default_cache_dir();
        Self::load_from_cache(&dir)
    }

    pub fn load_from_cache(cache_dir: &Path) -> Result<Self> {
        let paths = ensure_all_weights(cache_dir)?;
        let model_a =
            TrOcrCandleEngine::load(&paths.trocr_safetensors, &paths.trocr_tokenizer)?;
        let model_b = PaddleOcrOrtEngine::load(
            &paths.ppocr_rec_onnx,
            &paths.ppocr_dict_txt,
            &paths.ort_dylib,
        )?;
        Ok(Self { model_a, model_b })
    }

    /// Baseline single-model direct inference on a raw crop (for ablation comparison).
    pub fn recognize_single_model_a(&mut self, crop: &RgbImage) -> Result<ModelPrediction> {
        self.model_a.recognize_crop(crop, 64)
    }

    /// Baseline single-model B (CNN-CTC) direct inference on a raw crop.
    pub fn recognize_single_model_b(&mut self, crop: &RgbImage) -> Result<ModelPrediction> {
        self.model_b.recognize_crop(crop)
    }

    /// Full dual-model heterogeneous consensus + active foveation + counterfactual visual grounding.
    pub fn adjudicate(
        &mut self,
        views: &PhysicalViewSet,
        bbox: BBoxNorm,
        enable_foveation: bool,
        enable_counterfactual: bool,
    ) -> Result<TribunalVerdict> {
        adjudicate_region(
            &mut self.model_a,
            &mut self.model_b,
            views,
            bbox,
            enable_foveation,
            enable_counterfactual,
        )
    }

    /// Direct dual-model recognition on a pre-cropped high-DPI image (e.g. 600 DPI PDF vector crop or MRC mask crop).
    pub fn adjudicate_direct_crop(&mut self, crop: &RgbImage) -> Result<TribunalVerdict> {
        let pred_a = self.model_a.recognize_crop(crop, 64)?;
        let pred_b = self.model_b.recognize_crop(crop)?;
        let entropy = compute_consensus_entropy(&pred_a, &pred_b);

        let score_a = pred_a.mean_prob * (1.0 - 0.5 * pred_a.mean_entropy);
        let score_b = pred_b.mean_prob * (1.0 - 0.5 * pred_b.mean_entropy);
        let fused = rover_lattice_fuse(&[(&pred_a.text, score_a), (&pred_b.text, score_b)]);

        let chosen = if myers_char_disagreement(&pred_a.text, &pred_b.text) < 0.01 {
            pred_a.text.clone()
        } else if score_a >= score_b && !pred_a.text.is_empty() {
            pred_a.text.clone()
        } else {
            pred_b.text.clone()
        };

        let mut candidate_pool = Vec::new();
        for (txt, conf) in [
            (chosen.clone(), score_a.max(score_b)),
            (fused, (score_a + score_b) * 0.5),
            (pred_a.text.clone(), score_a),
            (pred_b.text.clone(), score_b),
        ] {
            let norm = txt.split_whitespace().collect::<Vec<_>>().join(" ");
            if !norm.is_empty() && !candidate_pool.iter().any(|(s, _)| *s == norm) {
                candidate_pool.push((norm, conf.clamp(0.0, 1.0)));
            }
        }

        let model_a_tokens: Vec<u32> = pred_a.token_scores.iter().map(|t| t.token_id).collect();
        let dv = if is_critical_numeric_or_math(&chosen) {
            measure_counterfactual_grounding(
                &mut self.model_a,
                &mut self.model_b,
                crop,
                &model_a_tokens,
                &chosen,
            )?
        } else {
            0.85
        };

        let status = if chosen.is_empty() || entropy > 0.65 {
            doc_ir::AuditStatus::NeedsHumanReview
        } else if entropy <= 0.12 {
            doc_ir::AuditStatus::Verified
        } else {
            doc_ir::AuditStatus::ConsensusAccepted
        };

        Ok(TribunalVerdict {
            text: chosen,
            model_a_text: pred_a.text,
            model_b_text: pred_b.text,
            model_a_tokens,
            candidate_pool,
            consensus_entropy: entropy,
            visual_grounding_delta: dv,
            extraction_path: doc_ir::ExtractionPath::DualTribunalConsensus,
            audit_status: status,
            triggered_foveation: false,
            triggered_counterfactual: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bench_synth::{compute_cer, compute_wer, GroundTruthDocument};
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
    fn neuro_symbolic_constraints_unit_check() {
        assert!(validate_latex_syntax("E = m * c^2").is_ok());
        assert!(validate_latex_syntax("f(x) = \\frac{3x + 7}{2}").is_ok());
        assert!(validate_latex_syntax("f(x = 3x + 7").is_err());
    }

    #[test]
    fn phase2_gate_dual_tribunal_beats_single_model_on_red_stamp_scan() {
        let (dir, docs) = load_manifest();
        let case04 = docs
            .iter()
            .find(|d| d.case_id == "case_04_stamp_warp_bleed_scan")
            .unwrap();

        let mut tribunal = NeuralTribunal::load_default().expect("load heterogeneous models");
        println!(
            "Loaded Model A: {} | Model B: {}",
            tribunal.model_a.device_name(),
            tribunal.model_b.device_name()
        );

        let unpacker =
            pdf_forensics::PdfForensicUnpacker::from_file(&dir.join("case_04_stamp_warp_bleed_scan.pdf"))
                .unwrap();
        let assets = unpacker.unpack_page(0).unwrap();
        let raw_scan = &assets.raw_raster_images[0];
        let views = synthesize_physical_views(raw_scan);

        // Compare:
        // (1) Baseline: Single model directly on raw degraded scan (no dewarping/destamp/consensus)
        // (2) Full Phase 2: Multi-Physical Views + Dual Heterogeneous Consensus + Active Foveation
        let mut base_a_refs = String::new();
        let mut base_a_hyps = String::new();
        let mut base_b_hyps = String::new();
        let mut full_hyps = String::new();

        for r in &case04.regions {
            let raw_crop = crop_rgb(raw_scan, r.bbox_norm);
            let single_a = tribunal.recognize_single_model_a(&raw_crop).unwrap();
            let single_b = tribunal.recognize_single_model_b(&raw_crop).unwrap();
            let verdict = tribunal.adjudicate(&views, r.bbox_norm, true, true).unwrap();

            println!(
                "  [{}] GT={:?}\n    SingleA(raw)={:?}\n    SingleB(raw)={:?}\n    Tribunal(views+foveation)={:?} (H={:.3}, dV={:.3}, fov={}, status={:?})",
                r.id,
                r.text,
                single_a.text,
                single_b.text,
                verdict.text,
                verdict.consensus_entropy,
                verdict.visual_grounding_delta,
                verdict.triggered_foveation,
                verdict.audit_status
            );

            base_a_refs.push_str(&r.text);
            base_a_refs.push(' ');
            base_a_hyps.push_str(&single_a.text);
            base_a_hyps.push(' ');
            base_b_hyps.push_str(&single_b.text);
            base_b_hyps.push(' ');
            full_hyps.push_str(&verdict.text);
            full_hyps.push(' ');
        }

        let cer_base_a = compute_cer(&base_a_refs, &base_a_hyps);
        let wer_base_a = compute_wer(&base_a_refs, &base_a_hyps);
        let cer_base_b = compute_cer(&base_a_refs, &base_b_hyps);
        let wer_base_b = compute_wer(&base_a_refs, &base_b_hyps);
        let cer_full = compute_cer(&base_a_refs, &full_hyps);
        let wer_full = compute_wer(&base_a_refs, &full_hyps);

        println!(
            "=== PHASE 2 ABLATION ON CASE 04 (RED STAMP + WARP + BLEED) ===\n\
             Baseline Model A (TrOCR raw):       CER={:.4}, WER={:.4}\n\
             Baseline Model B (PP-OCRv5 raw):    CER={:.4}, WER={:.4}\n\
             Multi-View + Dual Tribunal + Fov:   CER={:.4}, WER={:.4}",
            cer_base_a, wer_base_a, cer_base_b, wer_base_b, cer_full, wer_full
        );

        assert!(
            cer_full < cer_base_a && cer_full < cer_base_b,
            "Phase 2 Tribunal CER ({:.4}) must strictly beat both single-model raw baselines (A={:.4}, B={:.4})",
            cer_full,
            cer_base_a,
            cer_base_b
        );
        assert!(
            cer_full < 0.15,
            "Phase 2 Tribunal CER ({:.4}) should be low (<0.15) on Case 04",
            cer_full
        );
    }
}
