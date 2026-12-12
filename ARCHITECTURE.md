# `forensic-pdf` Architecture Specification

> These notes describe the original research prototype and include design proposals. For the current offline OCR pipeline, resource limits and validated results see [the runtime guide](README.md) and [engineering report](docs/production.zh-CN.md). Cargo.lock records the resolved dependencies.


## 1. Historical environment probe (Phase 0)

| Resource | Detected Value | Engineering Implication |
|---|---|---|
| OS / Kernel | Linux x86_64 (`4.19.0-gvisor`) | Pure Linux ELF runtime |
| CPU | 4 vCPU cores | Parallelism via `rayon`; Cargo `jobs = 2` to cap peak RSS |
| RAM | 4.0 GiB (3.5 GiB available, 0 swap) | Must keep combined model weights + compile peak RSS well under 3.0 GiB |
| GPU / Accelerator | None (CPU-only; no CUDA/Metal) | CPU backend (`candle` CPU + `ort` CPU EP), optimized for Test-Time Compute (5–30s/page) |
| Disk | 189 GiB free | Plenty of space for Cargo build cache, HF weights, and visual evidence |
| Rust Toolchain | `rustc 1.100.1` / `cargo 1.100.1` (stable) | Modern Rust 2024/2021 edition support |
| System Fonts | DejaVu Sans/Serif/Mono, JetBrains Mono, Unifont | Used by `bench-synth` for realistic font embedding & vector-outline synthesis |

## 2. Workspace Topology

```
forensic-pdf/
├── Cargo.toml                 # Workspace manifest (8 crates)
├── crates/
│   ├── doc-ir/                # Typed auditable Document AST + petgraph cross-page stitching + JSON/MD/HTML export
│   ├── pdf-forensics/         # hayro-* PDF container forensics: species classifier, MRC mask剥离, JBIG2 symbol table, custom Device for poisoned CMap & outlined glyphs (600–800 DPI crop render)
│   ├── vision-phys/           # Edge-preserving TPS/polynomial dewarping, 4 parallel physical views (Raw, DeStamp, IllumNorm, HighResCrop), morphology + R*-Tree whitespace rivers table skeleton
│   ├── glyph-archaeology/     # Cross-page lucky-imaging: connected-component/vector clustering, rustfft subpixel phase correlation, top-K multi-frame super-resolution prototype synthesis
│   ├── neural-tribunal/       # Pure-Rust heterogeneous dual-model tribunal (candle + ort), Myers Diff consensus entropy, active foveation, counterfactual visual grounding ΔV, neuro-symbolic constraints
│   ├── render-verifier/       # In-process Typst + tiny-skia reverse rendering, scan degradation simulation, FFT phase micro-alignment, bidirectional Chamfer distance / Edge IoU residual closed loop
│   ├── bench-synth/           # Pure-Rust degraded PDF testbed generator (A/B/C/D + adversarial) with exact Ground Truth + CER/WER/TEDS/Hallucination-Recall evaluator
│   └── cli/                   # Unified CLI entrypoint exporting audit JSON, Markdown, HTML, physical views, and residual heatmaps
└── src/                       # Static React viewer with synthetic fixtures
```

## 3. Originally proposed dependencies

| Layer | Crates & Versions |
|---|---|
| PDF Forensics | `hayro = "0.10"`, `hayro-syntax = "0.10"`, `hayro-interpret = "0.10"`, `hayro-jbig2 = "0.5"`, `hayro-ccitt = "0.6"`, `hayro-cmap = "0.1"` |
| Vision & Geometry | `image = "0.25"`, `imageproc = "0.27"`, `nalgebra = "0.35"`, `rayon = "1.12"`, `rstar = "0.14"`, `rustfft = "6.4"` |
| Neural Inference (Pure Rust) | `candle-core = "0.11"`, `candle-nn = "0.11"`, `candle-transformers = "0.11"`, `ort = "2.0.0-rc.15"`, `hf-hub = "1.0"`, `tokenizers = "0.23"`, `ureq = "3.6"` |
| Reverse Rendering | `typst = "0.15"`, `typst-render = "0.15"`, `typst-assets = "0.15"`, `tiny-skia = "0.12"` |
| IR, Alignment & Synth | `petgraph = "0.8"`, `similar = "3.2"`, `pdf-writer = "0.15"`, `ab_glyph = "0.2"`, `serde = "1.0"`, `serde_json = "1.0"`, `clap = "4.6"` |

## 4. Historical dual-model proposal (`neural-tribunal`)

Given the 4.0 GiB CPU-only memory ceiling, two architecturally orthogonal open-source OCR models are selected so that BOTH fit simultaneously in < 350 MB RAM with real per-token/per-timestep probability distributions:

1. **Model A — Vision Transformer + Autoregressive Transformer Decoder (Pure Rust `candle`)**:
   - Weights: `microsoft/trocr-small-printed` (`model.safetensors`, 234.45 MB) + tokenizer (`Xenova/trocr-small-printed/tokenizer.json`).
   - Architecture: DeiT/ViT patch-embedding encoder + RoBERTa-style autoregressive cross-attention decoder.
   - Input View: Primarily `View_Raw` / `View_HighResCrop` (plus `View_IllumNorm` on shadow pages).
   - Output: Token sequence + exact per-token softmax entropy & log-probabilities.

2. **Model B — CNN Backbone + SVTR-CTC Non-Autoregressive Decoder (Pure Rust `ort`)**:
   - Weights: `monkt/paddleocr-onnx` (`languages/english/rec.onnx`, 7.47 MB + `dict.txt`, plus `SWHL/RapidOCR` `PP-OCRv4/ch_PP-OCRv4_det_infer.onnx`, 4.53 MB & `ch_PP-OCRv4_rec_infer.onnx`, 10.35 MB for CJK/mixed documents).
   - Architecture: MobileNetV3/PPLCNetV3 convolutional feature extractor + SVTR sequence head + CTC decoding (zero autoregressive language-prior hallucination!).
   - Input View: Primarily `View_DeStamp` / `View_IllumNorm` (complementary physical view to Model A!).
   - Output: Character sequence + exact per-timestep CTC probability distribution & entropy.

### Why This Pair Maximizes Epistemic Safety
- Model A (Autoregressive Transformer) excels at degraded/broken strokes via contextual attention, but can hallucinate numbers/dates under occlusion.
- Model B (CNN + CTC) has **no autoregressive language model head**, making it structurally immune to LLM hallucination while producing orthogonal failure modes on broken strokes.
- Comparing Model A (`View_Raw`) against Model B (`View_DeStamp`) via Myers Diff immediately exposes red-stamp interference, CMap corruption, and hallucination candidates, which then undergo Counterfactual Visual Grounding ($\Delta V$) and Typst Reverse-Render Verification.
