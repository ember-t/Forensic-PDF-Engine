//! Pure-Rust ONNX Mathematical Formula Recognition (Pix2Text-MFR-1.5: DeiT encoder + TrOCR decoder).
//!
//! Runs 100% in-process via `ort` + `tokenizers` against the shared ORT Environment.
//! Converts cropped printed or scanned mathematical equations (fractions, integrals, sums,
//! matrices, superscripts/subscripts, Greek letters) directly into clean LaTeX strings.

use crate::weights::FormulaPaths;
use anyhow::{ensure, Context, Result};
use image::{
    imageops::{resize, FilterType},
    Rgb, RgbImage,
};
use ndarray::{Array2, Array4};
use ort::{
    environment::Environment,
    session::Session,
    value::Tensor,
};
use std::path::Path;
use tokenizers::Tokenizer;

const MODEL_IMAGE_SIZE: u32 = 384;
const BOS_TOKEN_ID: i64 = 1; // <s>
const EOS_TOKEN_ID: i64 = 2; // </s>

pub struct FormulaRecognizer {
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    encoder_input_name: String,
    decoder_ids_name: String,
    decoder_hidden_name: String,
}

#[derive(Debug, Clone)]
pub struct FormulaPrediction {
    pub latex: String,
    pub mean_prob: f32,
    pub token_count: usize,
}

impl FormulaRecognizer {
    /// Load Pix2Text-MFR-1.5 encoder/decoder sessions sharing an existing `ort::Environment`.
    pub fn load_with_env(env: &Environment, paths: &FormulaPaths, threads: usize) -> Result<Self> {
        let open = |p: &Path| -> Result<Session> {
            let mut opts = Session::builder(env)?
                .with_intra_threads(threads)
                .and_then(|b| b.with_inter_threads(1))
                .and_then(|b| b.with_intra_op_spinning(false))
                .and_then(|b| b.with_inter_op_spinning(false))
                .and_then(|b| b.with_memory_pattern(false))
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::CPU::default()
                        .with_arena_allocator(false)
                        .build()])
                })
                .map_err(|e| anyhow::anyhow!("ORT formula options: {e}"))?;
            Ok(opts.commit_from_file(p)?)
        };

        let encoder = open(&paths.encoder).context("load Pix2Text-MFR-1.5 encoder")?;
        let decoder = open(&paths.decoder).context("load Pix2Text-MFR-1.5 decoder")?;
        let tokenizer = Tokenizer::from_file(&paths.tokenizer)
            .map_err(|e| anyhow::anyhow!("load Pix2Text-MFR-1.5 tokenizer: {e}"))?;

        let encoder_input_name = encoder
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "pixel_values".to_string());

        let mut decoder_ids_name = "input_ids".to_string();
        let mut decoder_hidden_name = "encoder_hidden_states".to_string();
        for inp in decoder.inputs() {
            let n = inp.name();
            if n.contains("input_ids") || n.contains("decoder_input") {
                decoder_ids_name = n.to_string();
            } else if n.contains("encoder") || n.contains("hidden") {
                decoder_hidden_name = n.to_string();
            }
        }

        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            encoder_input_name,
            decoder_ids_name,
            decoder_hidden_name,
        })
    }

    /// Recognize a cropped formula image and return cleaned LaTeX plus mean token probability.
    pub fn recognize(&mut self, crop: &RgbImage, max_tokens: usize) -> Result<FormulaPrediction> {
        ensure!(crop.width() > 0 && crop.height() > 0, "empty formula crop");
        let max_steps = max_tokens.clamp(16, 384);

        // Preprocess: pad lightly with white border to preserve extreme aspect ratios, then resize
        // to 384x384 (matching TrOCRProcessor / DeiTImageProcessor: mean=0.5, std=0.5).
        let prepared = pad_formula_crop(crop);
        let resized = resize(
            &prepared,
            MODEL_IMAGE_SIZE,
            MODEL_IMAGE_SIZE,
            FilterType::CatmullRom,
        );

        let mut pixel_values =
            Array4::<f32>::zeros((1, 3, MODEL_IMAGE_SIZE as usize, MODEL_IMAGE_SIZE as usize));
        for (x, y, p) in resized.enumerate_pixels() {
            pixel_values[[0, 0, y as usize, x as usize]] = (p[0] as f32 / 255.0 - 0.5) / 0.5;
            pixel_values[[0, 1, y as usize, x as usize]] = (p[1] as f32 / 255.0 - 0.5) / 0.5;
            pixel_values[[0, 2, y as usize, x as usize]] = (p[2] as f32 / 255.0 - 0.5) / 0.5;
        }

        let enc_tensor = Tensor::from_array(pixel_values)?;
        let enc_out = self
            .encoder
            .run(ort::inputs![self.encoder_input_name.as_str() => enc_tensor])?;
        let enc_view = enc_out[0].try_extract_array::<f32>()?;
        let enc_hidden = enc_view.to_owned().into_dyn();

        let mut ids: Vec<i64> = Vec::with_capacity(max_steps + 1);
        ids.push(BOS_TOKEN_ID);
        let mut prob_sum = 0.0f32;
        let mut gen_count = 0usize;

        for _ in 0..max_steps {
            let seq_len = ids.len();
            let ids_arr = Array2::from_shape_vec((1, seq_len), ids.clone())?;
            let ids_tensor = Tensor::from_array(ids_arr)?;
            let hidden_tensor = Tensor::from_array(enc_hidden.clone())?;

            let dec_out = self.decoder.run(ort::inputs![
                self.decoder_ids_name.as_str() => ids_tensor,
                self.decoder_hidden_name.as_str() => hidden_tensor,
            ])?;
            let logits = dec_out[0].try_extract_array::<f32>()?;
            let shape = logits.shape();
            ensure!(
                shape.len() == 3 && shape[0] == 1 && shape[1] == seq_len,
                "unexpected formula decoder logits shape: {:?}",
                shape
            );
            let vocab = shape[2];
            let slice = logits.as_slice().context("non-contiguous decoder logits")?;
            let last_row = &slice[(seq_len - 1) * vocab..seq_len * vocab];

            // Greedy argmax + softmax probability for confidence scoring
            let mut best_id = 0usize;
            let mut best_logit = f32::NEG_INFINITY;
            for (i, &v) in last_row.iter().enumerate() {
                if v.is_finite() && v > best_logit {
                    best_logit = v;
                    best_id = i;
                }
            }
            let denom: f32 = last_row
                .iter()
                .map(|&v| if v.is_finite() { (v - best_logit).exp() } else { 0.0 })
                .sum::<f32>()
                .max(1e-9);
            let prob = (1.0 / denom).clamp(0.0, 1.0);

            let next_id = best_id as i64;
            if next_id == EOS_TOKEN_ID {
                break;
            }
            ids.push(next_id);
            prob_sum += prob;
            gen_count += 1;

            // Guard against degenerate repetition loops on noisy non-formula crops
            if has_repetition_loop(&ids) {
                break;
            }
        }

        let decode_ids: Vec<u32> = ids
            .iter()
            .skip(1)
            .filter_map(|&id| u32::try_from(id).ok())
            .collect();
        let decoded = self
            .tokenizer
            .decode(&decode_ids, true)
            .map_err(|e| anyhow::anyhow!("formula tokenizer decode error: {e}"))?;
        let cleaned = clean_mfr_latex(&decoded);

        Ok(FormulaPrediction {
            latex: cleaned,
            mean_prob: if gen_count > 0 {
                prob_sum / gen_count as f32
            } else {
                0.0
            },
            token_count: gen_count,
        })
    }
}

/// Add a modest white margin around the crop so symbols touching crop edges are fully visible
/// to ViT patch embeddings (16x16 patches).
fn pad_formula_crop(crop: &RgbImage) -> RgbImage {
    let (w, h) = crop.dimensions();
    let pad = (h.min(w) / 10).clamp(4, 24);
    let mut out = RgbImage::from_pixel(w + pad * 2, h + pad * 2, Rgb([255, 255, 255]));
    for y in 0..h {
        for x in 0..w {
            out.put_pixel(x + pad, y + pad, *crop.get_pixel(x, y));
        }
    }
    out
}

/// Detect 4x repeated 1..6-token suffix cycles to abort hallucinated loops early.
fn has_repetition_loop(ids: &[i64]) -> bool {
    let n = ids.len();
    for period in 1..=6 {
        if n >= period * 5 {
            let tail = &ids[n - period..n];
            let mut repeats = 1;
            for k in 1..5 {
                if &ids[n - (k + 1) * period..n - k * period] == tail {
                    repeats += 1;
                } else {
                    break;
                }
            }
            if repeats >= 5 {
                return true;
            }
        }
    }
    false
}

/// Normalize spacing and strip stray outer math delimiters emitted by MFR models.
pub fn clean_mfr_latex(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    for (prefix, suffix) in [("$$", "$$"), ("$", "$"), ("\\[", "\\]"), ("\\(", "\\)")] {
        if s.starts_with(prefix) && s.ends_with(suffix) && s.len() > prefix.len() + suffix.len() {
            s = s[prefix.len()..s.len() - suffix.len()].trim().to_string();
        }
    }
    // Collapse redundant whitespace
    let mut out = String::with_capacity(s.len());
    let mut prev_sp = false;
    for ch in s.chars() {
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
    // Tighten ByteLevel BPE spaces around LaTeX grouping tokens (e.g. `^ { 2 }` -> `^{2}`)
    for (from, to) in [
        (" { ", "{"),
        ("{ ", "{"),
        (" }", "}"),
        (" ^ {", "^{"),
        ("^ {", "^{"),
        (" _ {", "_{"),
        ("_ {", "_{"),
        (" ( ", "("),
        ("( ", "("),
        (" )", ")"),
        (" , ", ", "),
    ] {
        out = out.replace(from, to);
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_outer_delimiters_and_detects_loops() {
        assert_eq!(clean_mfr_latex("  $$ \\frac{1}{2}  + x $$ "), "\\frac{1}{2} + x");
        assert_eq!(clean_mfr_latex("\\[ E = mc^2 \\]"), "E = mc^2");
        assert!(has_repetition_loop(&[1, 5, 6, 5, 6, 5, 6, 5, 6, 5, 6]));
        assert!(!has_repetition_loop(&[1, 5, 6, 7, 8, 9, 10]));
    }
}
