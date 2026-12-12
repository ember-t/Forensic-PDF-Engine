use crate::trocr_candle::{ModelPrediction, TokenScore};
use anyhow::{anyhow, Context, Result};
use image::{imageops::FilterType, RgbImage};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use std::fs;
use std::path::Path;

/// Pure-Rust `ort` (load-dynamic) Model B: PaddleOCR PP-OCRv5 Mobile Recognition
/// (PPLCNetV3 CNN backbone + SVTR-CTC non-autoregressive decoder).
/// Architecturally orthogonal to TrOCR (zero autoregressive language-model hallucination!).
pub struct PaddleOcrOrtEngine {
    session: Session,
    vocab: Vec<String>,
    input_height: u32,
}

impl PaddleOcrOrtEngine {
    pub fn load(onnx_path: &Path, dict_path: &Path, ort_dylib: &Path) -> Result<Self> {
        let env = ort::init_from(ort_dylib)
            .map_err(|e| anyhow!("ort init_from({}) failed: {}", ort_dylib.display(), e))?
            .with_name("forensic-pdf-ppocr")
            .build()
            .map_err(|e| anyhow!("ort env build failed: {}", e))?;

        let session = Session::builder(&env)
            .map_err(|e| anyhow!("ort session builder failed: {}", e))?
            .with_intra_threads(2)
            .map_err(|e| anyhow!("ort intra_threads failed: {}", e))?
            .commit_from_file(onnx_path)
            .with_context(|| format!("failed to load ONNX model {}", onnx_path.display()))?;

        // Load dictionary: index 0 is CTC blank; indices 1..=N are characters from dict.txt (+ space)
        let dict_raw = fs::read_to_string(dict_path)
            .with_context(|| format!("failed to read PaddleOCR dict {}", dict_path.display()))?;
        let mut vocab = Vec::with_capacity(200);
        vocab.push(String::new()); // 0 = CTC blank
        for line in dict_raw.lines() {
            vocab.push(line.to_string());
        }
        vocab.push(" ".to_string()); // PaddleOCR trailing space token

        // Inspect actual ONNX input height (32 or 48)
        let mut input_height = 48u32;
        if let Some(inp) = session.inputs().first() {
            if let Some(shape) = inp.dtype().tensor_shape() {
                if shape.len() == 4 && shape[2] > 0 {
                    input_height = shape[2] as u32;
                }
            }
        }

        Ok(Self {
            session,
            vocab,
            input_height,
        })
    }

    pub fn device_name(&self) -> &'static str {
        "ORT 1.20 CPU EP (PP-OCRv5 CNN+SVTR-CTC)"
    }

    /// Preprocess text-line crop to (1, 3, H, W) in [-1, 1], preserving aspect ratio with white paper padding.
    fn preprocess(&self, img: &RgbImage) -> Array4<f32> {
        let (orig_w, orig_h) = img.dimensions();
        let target_h = self.input_height;
        let aspect = orig_w as f32 / orig_h.max(1) as f32;
        let scaled_w = ((target_h as f32 * aspect).ceil() as u32).clamp(16, 1600);
        let pad_w = ((scaled_w + 16).div_ceil(8) * 8).max(target_h * 3);

        let resized = image::imageops::resize(img, scaled_w, target_h, FilterType::Triangle);

        let mut arr = Array4::<f32>::from_elem((1, 3, target_h as usize, pad_w as usize), 1.0f32);
        for y in 0..target_h as usize {
            for x in 0..scaled_w as usize {
                let p = resized.get_pixel(x as u32, y as u32).0;
                // PaddleOCR BGR normalized to [-1, 1]
                arr[[0, 0, y, x]] = (p[2] as f32 / 127.5) - 1.0;
                arr[[0, 1, y, x]] = (p[1] as f32 / 127.5) - 1.0;
                arr[[0, 2, y, x]] = (p[0] as f32 / 127.5) - 1.0;
            }
        }
        arr
    }

    /// Run CNN + SVTR-CTC forward pass and return decoded prediction + raw per-timestep probability rows.
    pub fn recognize_with_probs(
        &mut self,
        img: &RgbImage,
    ) -> Result<(ModelPrediction, Vec<Vec<f32>>)> {
        let input_arr = self.preprocess(img);
        let input_tensor = Tensor::from_array(input_arr)
            .map_err(|e| anyhow!("ort tensor creation failed: {}", e))?;

        let outputs = self
            .session
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow!("ort session run failed: {}", e))?;

        let out_val = &outputs[0];
        let view = out_val
            .try_extract_array::<f32>()
            .map_err(|e| anyhow!("ort output extract failed: {}", e))?;
        let shape = view.shape();
        if shape.len() != 3 {
            anyhow::bail!("unexpected PP-OCR output shape: {:?}", shape);
        }
        let t_steps = shape[1];
        let num_classes = shape[2];

        let mut timestep_probs: Vec<Vec<f32>> = Vec::with_capacity(t_steps);
        let mut text = String::new();
        let mut token_scores = Vec::new();
        let mut prev_idx = 0usize;

        for t in 0..t_steps {
            let mut row = Vec::with_capacity(num_classes);
            let mut sum = 0.0f32;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for c in 0..num_classes {
                let v = view[[0, t, c]];
                row.push(v);
                sum += v;
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            if min_v < -1e-4 || (sum - 1.0).abs() > 0.05 {
                let mut exp_sum = 0.0f32;
                for v in &mut row {
                    *v = (*v - max_v).exp();
                    exp_sum += *v;
                }
                for v in &mut row {
                    *v /= exp_sum.max(1e-9);
                }
            }

            let mut best_c = 0usize;
            let mut best_p = -1.0f32;
            let mut entropy = 0.0f32;
            for (c, &p) in row.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_c = c;
                }
                if p > 1e-8 {
                    entropy -= p * p.ln();
                }
            }

            if best_c > 0 && best_c != prev_idx {
                let ch_str = self
                    .vocab
                    .get(best_c)
                    .cloned()
                    .unwrap_or_else(|| " ".to_string());
                text.push_str(&ch_str);
                let norm_entropy = (entropy / 2.7726).clamp(0.0, 1.0);
                token_scores.push(TokenScore {
                    token_id: best_c as u32,
                    text: ch_str,
                    prob: best_p,
                    entropy: norm_entropy,
                });
            }
            prev_idx = best_c;
            timestep_probs.push(row);
        }

        let clean_text = text.trim().to_string();
        let mean_prob = if token_scores.is_empty() {
            0.0
        } else {
            token_scores.iter().map(|t| t.prob).sum::<f32>() / token_scores.len() as f32
        };
        let mean_entropy = if token_scores.is_empty() {
            1.0
        } else {
            token_scores.iter().map(|t| t.entropy).sum::<f32>() / token_scores.len() as f32
        };

        Ok((
            ModelPrediction {
                model_name: "ort::ppocrv5-en (PPLCNetV3+SVTR-CTC)".into(),
                text: clean_text,
                token_scores,
                mean_prob,
                mean_entropy,
            },
            timestep_probs,
        ))
    }

    pub fn recognize_crop(&mut self, img: &RgbImage) -> Result<ModelPrediction> {
        let (pred, _) = self.recognize_with_probs(img)?;
        Ok(pred)
    }
}
