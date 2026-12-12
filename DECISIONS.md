# Architectural Decisions Log (`DECISIONS.md`)

> These notes describe the original research prototype and include design proposals. For the current offline OCR pipeline, resource limits and validated results see [the runtime guide](README.md) and [engineering report](docs/production.zh-CN.md). Cargo.lock records the resolved dependencies.


## ADR-001: CPU-Only 4 GiB Memory Budget & Cargo Build Tuning
- **Context**: Target container has 4 vCPUs, 4.0 GiB RAM (0 swap), and no GPU.
- **Decision**: Configure `.cargo/config.toml` with `jobs = 2` and `debug = 0` for dev/test profiles to prevent `rustc`/`ld` OOM while keeping fast incremental checks. Run inference strictly on CPU with test-time compute budgeting (5–30s/page).
- **Consequences**: Reliable builds and deterministic CPU execution across all 8 crates.

## ADR-002: Heterogeneous Dual-Model Selection (`candle` TrOCR + `ort` PP-OCRv4)
- **Context**: Loading two 3B–7B quantized VLMs simultaneously exceeds 4.0 GiB RAM. The architecture requires two genuinely heterogeneous open-source document models with accessible token/character logits for consensus entropy and counterfactual KL-divergence.
- **Decision**: Pair (1) `microsoft/trocr-small-printed` (DeiT/ViT Encoder + Autoregressive Transformer Decoder, ~234 MB `.safetensors`) running in pure Rust `candle`, with (2) `monkt/paddleocr-onnx` / `SWHL/RapidOCR` PP-OCRv4 (PPLCNetV3 CNN + SVTR-CTC non-autoregressive decoder, ~7.5–10.4 MB `.onnx`) running in pure Rust `ort`.
- **Consequences**: Combined model RAM stays under ~350 MB, zero Python or external CLI dependencies, true architectural orthogonality (autoregressive ViT-Transformer vs non-autoregressive CNN-CTC), and full access to logits for $\Delta V$ counterfactual grounding.

## ADR-003: Pure-Rust PDF Synthesis in `bench-synth` via `pdf-writer` + `ab_glyph` + `image`
- **Context**: Need reproducible Ground Truth test PDFs covering MRC layered scans, JBIG2/repeated-symbol multi-page books, poisoned ToUnicode CMap, vector-outlined text, red-stamp + warp + bleed-through scans, complex merged-cell tables, math expressions, and adversarial occluded/unreadable regions—without calling any external PDF/LaTeX CLI.
- **Decision**: Use `pdf-writer` + `ab_glyph` (loading system DejaVu/JetBrains TTF fonts) + `image` to emit valid, standards-compliant PDF streams directly from Rust, including real Type0/CID poisoned CMaps, pure path-stroked/filled outline glyphs, multi-layer XObject MRC masks, and synthetic JBIG2/CCITT/Flate compressed image XObjects.
- **Consequences**: 100% deterministic Ground Truth coordinates (`bbox_norm`), text, tables, and degradation ground truth (clean reference images for PSNR/IoU verification in Phase 1).

## ADR-004: Inlined `candle` DeiT-TrOCR + `ort` `load-dynamic` (`api-20`) + `/tmp` Artifact Strategy
- **Context**: `candle-transformers` 0.11 compiles ~80 models unconditionally (exceeding 4 GiB RAM with 0 swap), and `ort-sys` prebuilt static archives link against glibc 2.38 symbols unavailable on Debian glibc 2.36.
- **Decision**:
  1. Implement the exact 12-layer DeiT/ViT encoder (including `distillation_token` + 578 positional embeddings) and 6-layer BART decoder directly on `candle-core` + `candle-nn`, exposing raw next-token logits for exact softmax entropy and counterfactual teacher-forced KL divergence.
  2. Configure `ort` 2.0-rc.15 with `load-dynamic` + `api-20`, dynamically loading official Microsoft `libonnxruntime.so.1.20.1` (glibc 2.31 compatible) for `en_PP-OCRv5_mobile_rec`.
  3. Direct Cargo `target-dir`, downloaded model weights, and generated testbeds into `/tmp/forensic-pdf-*` to keep the workspace filesystem fast and clean.
- **Consequences**: Sub-2-second incremental builds, <350 MB runtime RAM, and 0.0000 CER/WER verified on Case 04.

## ADR-005: Pure-Rust `ab_glyph` + `tiny-skia` Vector Reverse-Renderer
- **Context**: Full `typst` 0.15 (`typst-library`, `typst-eval`, `typst-layout`, `typst-html`, `wasmi`, `biblatex`, `usvg`, `icu_*`) pulls ~250 crates whose `rustc` codegen exceeds the 4.0 GiB / 0-swap container RAM budget.
- **Decision**: Implement `VectorReverseRenderer` directly in pure Rust using `ab_glyph` (TrueType outline extraction + kerning + superscript/subscript math layout + Greek/operator normalization) and `tiny-skia` (anti-aliased vector rendering & ruled table paths), combined with scanner PSF blur simulation, `rustfft` 2D phase-correlation micro-alignment, bidirectional Chamfer distance, and stroke-tolerant Edge IoU.
- **Consequences**: Zero external binaries, <3 second compile time, <20 MB memory overhead, and sub-millisecond reverse-render residual evaluation per span.
