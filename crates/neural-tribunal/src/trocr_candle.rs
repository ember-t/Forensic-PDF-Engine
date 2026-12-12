use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{
    conv2d, embedding, layer_norm, linear, linear_no_bias, ops::softmax_last_dim, Conv2d,
    Conv2dConfig, Embedding, LayerNorm, Linear, Module, VarBuilder,
};
use image::{imageops::FilterType, RgbImage};
use std::path::Path;
use tokenizers::Tokenizer;

/// Per-token prediction score with exact softmax probability & Shannon entropy.
#[derive(Debug, Clone)]
pub struct TokenScore {
    pub token_id: u32,
    pub text: String,
    pub prob: f32,
    pub entropy: f32,
}

/// Unified OCR model prediction returned by both heterogeneous engines.
#[derive(Debug, Clone)]
pub struct ModelPrediction {
    pub model_name: String,
    pub text: String,
    pub token_scores: Vec<TokenScore>,
    pub mean_prob: f32,
    pub mean_entropy: f32,
}

struct VitConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    layer_norm_eps: f64,
    image_size: usize,
    patch_size: usize,
    num_channels: usize,
}

struct VitSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    dense: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl VitSelfAttention {
    fn load(cfg: &VitConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = h / cfg.num_attention_heads;
        let vb_attn = vb.pp("attention");
        Ok(Self {
            query: linear(h, h, vb_attn.pp("query"))?,
            key: linear(h, h, vb_attn.pp("key"))?,
            value: linear(h, h, vb_attn.pp("value"))?,
            dense: linear(h, h, vb.pp("output.dense"))?,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, seq_len, h) = xs.dims3()?;
        let q = self
            .query
            .forward(xs)?
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .key
            .forward(xs)?
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .value
            .forward(xs)?
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        let probs = softmax_last_dim(&scores)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, seq_len, h))?;
        Ok(self.dense.forward(&ctx)?)
    }
}

struct VitLayer {
    attention: VitSelfAttention,
    intermediate: Linear,
    output: Linear,
    layernorm_before: LayerNorm,
    layernorm_after: LayerNorm,
}

impl VitLayer {
    fn load(cfg: &VitConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            attention: VitSelfAttention::load(cfg, vb.pp("attention"))?,
            intermediate: linear(cfg.hidden_size, cfg.intermediate_size, vb.pp("intermediate.dense"))?,
            output: linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("output.dense"))?,
            layernorm_before: layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layernorm_before"))?,
            layernorm_after: layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layernorm_after"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let norm1 = self.layernorm_before.forward(xs)?;
        let xs = (xs + self.attention.forward(&norm1)?)?;
        let norm2 = self.layernorm_after.forward(&xs)?;
        let mlp = self.output.forward(&self.intermediate.forward(&norm2)?.gelu_erf()?)?;
        Ok((xs + mlp)?)
    }
}

struct VitEncoder {
    layers: Vec<VitLayer>,
}

impl VitEncoder {
    fn new(cfg: &VitConfig, vb: VarBuilder) -> Result<Self> {
        let vb_l = vb.pp("layer");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(VitLayer::load(cfg, vb_l.pp(i))?);
        }
        Ok(Self { layers })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut h = xs.clone();
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        Ok(h)
    }
}

/// DeiT Vision Embeddings for `microsoft/trocr-small-printed`
/// (includes both `cls_token` and `distillation_token` -> 578 positions for 384x384 / patch 16).
struct DeitEmbeddings {
    cls_token: Tensor,
    distillation_token: Tensor,
    patch_projection: Conv2d,
    position_embeddings: Tensor,
}

impl DeitEmbeddings {
    fn load(cfg: &VitConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let num_patches = (cfg.image_size / cfg.patch_size) * (cfg.image_size / cfg.patch_size);
        let cls_token = vb.get((1, 1, h), "cls_token")?;
        let distillation_token = vb.get((1, 1, h), "distillation_token")?;
        let conv_cfg = Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let patch_projection = conv2d(
            cfg.num_channels,
            h,
            cfg.patch_size,
            conv_cfg,
            vb.pp("patch_embeddings.projection"),
        )?;
        let position_embeddings = vb.get((1, num_patches + 2, h), "position_embeddings")?;
        Ok(Self {
            cls_token,
            distillation_token,
            patch_projection,
            position_embeddings,
        })
    }

    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let b = pixel_values.dim(0)?;
        let patches = self
            .patch_projection
            .forward(pixel_values)?
            .flatten_from(2)?
            .transpose(1, 2)?;
        let cls = self.cls_token.broadcast_as((b, 1, self.cls_token.dim(2)?))?;
        let dist = self
            .distillation_token
            .broadcast_as((b, 1, self.distillation_token.dim(2)?))?;
        let seq = Tensor::cat(&[&cls, &dist, &patches], 1)?;
        Ok(seq.broadcast_add(&self.position_embeddings)?)
    }
}

struct DeitEncoder {
    embeddings: DeitEmbeddings,
    encoder: VitEncoder,
    layernorm: LayerNorm,
}

impl DeitEncoder {
    fn load(cfg: &VitConfig, vb: VarBuilder) -> Result<Self> {
        let embeddings = DeitEmbeddings::load(cfg, vb.pp("embeddings"))?;
        let encoder = VitEncoder::new(cfg, vb.pp("encoder"))?;
        let layernorm = layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layernorm"))?;
        Ok(Self {
            embeddings,
            encoder,
            layernorm,
        })
    }

    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let emb = self.embeddings.forward(pixel_values)?;
        let enc = self.encoder.forward(&emb)?;
        Ok(self.layernorm.forward(&enc)?)
    }
}

struct MultiHeadAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
    kv_cache: Option<(Tensor, Tensor)>,
}

impl MultiHeadAttn {
    fn load(embed_dim: usize, kv_dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = embed_dim / num_heads;
        Ok(Self {
            q_proj: linear(embed_dim, embed_dim, vb.pp("q_proj"))?,
            k_proj: linear(kv_dim, embed_dim, vb.pp("k_proj"))?,
            v_proj: linear(kv_dim, embed_dim, vb.pp("v_proj"))?,
            out_proj: linear(embed_dim, embed_dim, vb.pp("out_proj"))?,
            num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
            kv_cache: None,
        })
    }

    fn reset_cache(&mut self) {
        self.kv_cache = None;
    }

    fn forward(
        &mut self,
        hidden_states: &Tensor,
        key_value_states: Option<&Tensor>,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, tgt_len, embed_dim) = hidden_states.dims3()?;
        let q = (self.q_proj.forward(hidden_states)? * self.scale)?;

        let (k, v) = if let Some(enc) = key_value_states {
            // Cross-attention: cache encoder K/V once per image!
            if let Some((ck, cv)) = &self.kv_cache {
                (ck.clone(), cv.clone())
            } else {
                let k = self
                    .k_proj
                    .forward(enc)?
                    .reshape((b, enc.dim(1)?, self.num_heads, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = self
                    .v_proj
                    .forward(enc)?
                    .reshape((b, enc.dim(1)?, self.num_heads, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                self.kv_cache = Some((k.clone(), v.clone()));
                (k, v)
            }
        } else {
            // Self-attention with incremental KV cache
            let k_new = self
                .k_proj
                .forward(hidden_states)?
                .reshape((b, tgt_len, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let v_new = self
                .v_proj
                .forward(hidden_states)?
                .reshape((b, tgt_len, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let (k, v) = if let Some((pk, pv)) = &self.kv_cache {
                (Tensor::cat(&[pk, &k_new], 2)?, Tensor::cat(&[pv, &v_new], 2)?)
            } else {
                (k_new, v_new)
            };
            self.kv_cache = Some((k.clone(), v.clone()));
            (k, v)
        };

        let q = q
            .reshape((b, tgt_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let mut attn_weights = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        if let Some(mask) = causal_mask {
            attn_weights = attn_weights.broadcast_add(mask)?;
        }
        let attn_probs = softmax_last_dim(&attn_weights)?;
        let attn_out = attn_probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, tgt_len, embed_dim))?;
        Ok(self.out_proj.forward(&attn_out)?)
    }
}

struct TrOcrSmallDecoderLayer {
    self_attn: MultiHeadAttn,
    self_attn_layer_norm: LayerNorm,
    encoder_attn: MultiHeadAttn,
    encoder_attn_layer_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: LayerNorm,
}

impl TrOcrSmallDecoderLayer {
    fn load(d_model: usize, cross_dim: usize, heads: usize, ffn_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            self_attn: MultiHeadAttn::load(d_model, d_model, heads, vb.pp("self_attn"))?,
            self_attn_layer_norm: layer_norm(d_model, 1e-5, vb.pp("self_attn_layer_norm"))?,
            encoder_attn: MultiHeadAttn::load(d_model, cross_dim, heads, vb.pp("encoder_attn"))?,
            encoder_attn_layer_norm: layer_norm(d_model, 1e-5, vb.pp("encoder_attn_layer_norm"))?,
            fc1: linear(d_model, ffn_dim, vb.pp("fc1"))?,
            fc2: linear(ffn_dim, d_model, vb.pp("fc2"))?,
            final_layer_norm: layer_norm(d_model, 1e-5, vb.pp("final_layer_norm"))?,
        })
    }

    fn reset_cache(&mut self) {
        self.self_attn.reset_cache();
        self.encoder_attn.reset_cache();
    }

    fn forward(
        &mut self,
        xs: &Tensor,
        encoder_hidden: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let residual = xs;
        let h = self.self_attn.forward(xs, None, causal_mask)?;
        let xs = self.self_attn_layer_norm.forward(&(h + residual)?)?;

        let residual = &xs;
        let h = self.encoder_attn.forward(&xs, Some(encoder_hidden), None)?;
        let xs = self.encoder_attn_layer_norm.forward(&(h + residual)?)?;

        let residual = &xs;
        let h = self.fc2.forward(&self.fc1.forward(&xs)?.relu()?)?;
        Ok(self.final_layer_norm.forward(&(h + residual)?)?)
    }
}

/// Pure-Rust `candle` Model A: `microsoft/trocr-small-printed`
/// (DeiT-Small ViT Encoder + 6-layer Autoregressive Transformer Decoder).
pub struct TrOcrCandleEngine {
    device: Device,
    encoder: DeitEncoder,
    embed_tokens: Embedding,
    embed_positions: Embedding,
    layernorm_embedding: LayerNorm,
    layers: Vec<TrOcrSmallDecoderLayer>,
    output_projection: Linear,
    embed_scale: f64,
    tokenizer: Tokenizer,
    decoder_start_token_id: u32,
    eos_token_id: u32,
}

impl TrOcrCandleEngine {
    pub fn load(safetensors_path: &Path, tokenizer_path: &Path) -> Result<Self> {
        let device = Device::Cpu;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[safetensors_path], DType::F32, &device)
                .with_context(|| format!("failed to mmap {}", safetensors_path.display()))?
        };

        let enc_cfg = VitConfig {
            hidden_size: 384,
            num_hidden_layers: 12,
            num_attention_heads: 6,
            intermediate_size: 1536,
            layer_norm_eps: 1e-12,
            image_size: 384,
            patch_size: 16,
            num_channels: 3,
        };
        let encoder = DeitEncoder::load(&enc_cfg, vb.pp("encoder"))?;

        let vocab_size = 64044usize;
        let d_model = 256usize;
        let cross_dim = 384usize;
        let ffn_dim = 1024usize;
        let heads = 8usize;
        let num_layers = 6usize;

        let dec_vb = vb.pp("decoder.model.decoder");
        let embed_tokens = embedding(vocab_size, d_model, dec_vb.pp("embed_tokens"))?;
        let embed_positions = embedding(514, d_model, dec_vb.pp("embed_positions"))?;
        let layernorm_embedding = layer_norm(d_model, 1e-5, dec_vb.pp("layernorm_embedding"))?;

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(TrOcrSmallDecoderLayer::load(
                d_model,
                cross_dim,
                heads,
                ffn_dim,
                dec_vb.pp("layers").pp(i),
            )?);
        }
        let output_projection = linear_no_bias(d_model, vocab_size, vb.pp("decoder.output_projection"))?;

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load TrOCR tokenizer: {}", e))?;

        Ok(Self {
            device,
            encoder,
            embed_tokens,
            embed_positions,
            layernorm_embedding,
            layers,
            output_projection,
            embed_scale: (d_model as f64).sqrt(),
            tokenizer,
            decoder_start_token_id: 2,
            eos_token_id: 2,
        })
    }

    pub fn device_name(&self) -> &'static str {
        "Candle CPU (f32)"
    }

    fn preprocess_image(&self, img: &RgbImage) -> Result<Tensor> {
        let resized = image::imageops::resize(img, 384, 384, FilterType::Triangle);
        let mut data = vec![0.0f32; 3 * 384 * 384];
        let plane = 384 * 384;
        for y in 0..384usize {
            for x in 0..384usize {
                let p = resized.get_pixel(x as u32, y as u32).0;
                let idx = y * 384 + x;
                data[idx] = (p[0] as f32 / 127.5) - 1.0;
                data[plane + idx] = (p[1] as f32 / 127.5) - 1.0;
                data[2 * plane + idx] = (p[2] as f32 / 127.5) - 1.0;
            }
        }
        Ok(Tensor::from_vec(data, (1, 3, 384, 384), &self.device)?)
    }

    fn reset_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.reset_cache();
        }
    }

    fn decode_step(
        &mut self,
        token_ids: &[u32],
        past_len: usize,
        encoder_hidden: &Tensor,
    ) -> Result<Tensor> {
        let seq_len = token_ids.len();
        let ids_t = Tensor::from_slice(token_ids, (1, seq_len), &self.device)?;
        // BART/TrOCR learned positional embedding offset is 2
        let pos_ids: Vec<u32> = (0..seq_len).map(|i| (past_len + i + 2) as u32).collect();
        let pos_t = Tensor::from_slice(&pos_ids, (1, seq_len), &self.device)?;

        let tok_emb = (self.embed_tokens.forward(&ids_t)? * self.embed_scale)?;
        let pos_emb = self.embed_positions.forward(&pos_t)?;
        let mut xs = self.layernorm_embedding.forward(&(tok_emb + pos_emb)?)?;

        let causal_mask = if seq_len > 1 {
            let mut m = vec![0.0f32; seq_len * seq_len];
            for i in 0..seq_len {
                for j in (i + 1)..seq_len {
                    m[i * seq_len + j] = f32::NEG_INFINITY;
                }
            }
            Some(Tensor::from_vec(m, (1, 1, seq_len, seq_len), &self.device)?)
        } else {
            None
        };

        for layer in &mut self.layers {
            xs = layer.forward(&xs, encoder_hidden, causal_mask.as_ref())?;
        }
        Ok(self.output_projection.forward(&xs)?)
    }

    /// Run autoregressive TrOCR decoding on a text-line crop, returning exact per-token softmax probabilities & entropies.
    pub fn recognize_crop(&mut self, img: &RgbImage, max_tokens: usize) -> Result<ModelPrediction> {
        self.reset_kv_cache();
        let pixel_values = self.preprocess_image(img)?;
        let encoder_hidden = self.encoder.forward(&pixel_values)?;

        let mut generated_ids: Vec<u32> = Vec::new();
        let mut token_scores: Vec<TokenScore> = Vec::new();
        let mut current_token = self.decoder_start_token_id;

        for step in 0..max_tokens.clamp(4, 96) {
            let logits = self.decode_step(&[current_token], step, &encoder_hidden)?;
            let last_logits = logits.i((0, 0))?;
            let probs = softmax_last_dim(&last_logits)?.to_vec1::<f32>()?;

            let mut best_id = 0u32;
            let mut best_prob = -1.0f32;
            let mut entropy = 0.0f32;
            for (idx, &p) in probs.iter().enumerate() {
                if p > best_prob {
                    best_prob = p;
                    best_id = idx as u32;
                }
                if p > 1e-8 {
                    entropy -= p * p.ln();
                }
            }

            if best_id == self.eos_token_id {
                break;
            }
            generated_ids.push(best_id);
            let piece = self
                .tokenizer
                .decode(&[best_id], true)
                .unwrap_or_default();
            // Normalize Shannon entropy by ln(16) ~ 2.77 so typical uncertain top-16 choices map into ~[0, 1]
            let norm_entropy = (entropy / 2.7726).clamp(0.0, 1.0);
            token_scores.push(TokenScore {
                token_id: best_id,
                text: piece,
                prob: best_prob,
                entropy: norm_entropy,
            });
            current_token = best_id;
        }

        let full_text = self
            .tokenizer
            .decode(&generated_ids, true)
            .unwrap_or_default()
            .trim()
            .to_string();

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

        Ok(ModelPrediction {
            model_name: "candle::trocr-small-printed (DeiT+Transformer)".into(),
            text: full_text,
            token_scores,
            mean_prob,
            mean_entropy,
        })
    }

    /// Teacher-forced next-token probability evaluation for Counterfactual Visual Grounding (Phase 3):
    /// Given a target sequence `target_ids`, computes the exact softmax probability of each target token
    /// on the given image (original vs occluded) so we can compute exact probability drop & KL divergence ΔV!
    pub fn evaluate_target_token_probs(
        &mut self,
        img: &RgbImage,
        target_ids: &[u32],
    ) -> Result<Vec<(f32, Vec<f32>)>> {
        if target_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.reset_kv_cache();
        let pixel_values = self.preprocess_image(img)?;
        let encoder_hidden = self.encoder.forward(&pixel_values)?;

        let mut input_seq = Vec::with_capacity(target_ids.len());
        input_seq.push(self.decoder_start_token_id);
        for &tid in &target_ids[..target_ids.len() - 1] {
            input_seq.push(tid);
        }

        let logits = self.decode_step(&input_seq, 0, &encoder_hidden)?;
        let mut results = Vec::with_capacity(target_ids.len());
        for (i, &tid) in target_ids.iter().enumerate() {
            let step_logits = logits.i((0, i))?;
            let probs = softmax_last_dim(&step_logits)?.to_vec1::<f32>()?;
            let p_target = probs.get(tid as usize).copied().unwrap_or(1e-7);
            // Keep top-32 mass + target prob for fast KL calculation
            results.push((p_target, probs));
        }
        Ok(results)
    }
}
