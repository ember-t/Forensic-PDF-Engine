# `forensic-pdf`

**100% Pure-Rust High-Fidelity Forensic PDF Reconstruction & Zero-Silent-Hallucination Recognition Engine.**

`forensic-pdf` is engineered specifically for hostile documents where traditional PDF parsers and single-pass OCR pipelines silently fail or hallucinate: MRC layered scans, JBIG2 symbol dictionaries, poisoned `/ToUnicode` CMaps, outlined vector curves, red-stamped / warped / bleed-through scans, merged-cell ruled tables, and physically obliterated regions. Instead of optimizing for millisecond throughput, it allocates **Test-Time Compute** (multi-physical views, cross-page Lucky Imaging, heterogeneous dual-model consensus, counterfactual visual grounding $\Delta V$, and closed-loop reverse rendering) to produce verifiable, auditable Document ASTs with **Zero Silent Hallucination**.

## Hard Guarantees
1. **100% Pure-Rust Runtime**: Zero Python runtime and zero `std::process::Command` wrappers around `tesseract`, `pymupdf`, `pdftoppm`, `poppler`, `latex`, or `ghostscript`.
2. **Heterogeneous Neural Tribunal**: Runs two architecturally orthogonal open-source models simultaneously in-process:
   - **Model A (`candle` 0.11)**: `microsoft/trocr-small-printed` (12-layer DeiT/ViT Encoder + 6-layer Autoregressive BART Decoder with exact token entropy & teacher-forced KL counterfactual scoring).
   - **Model B (`ort` 2.0 `load-dynamic`)**: `monkt/paddleocr-onnx` `en_PP-OCRv5_mobile_rec` (PPLCNetV3 CNN + Non-Autoregressive SVTR-CTC Decoder).
3. **Zero Silent Hallucination**: Regions suffering severe ink obliteration, low counterfactual visual grounding ($\Delta V$), or non-convergent reverse-render residuals after 3 refinement rounds are explicitly emitted as `AuditStatus::NeedsHumanReview` / `SpanContent::Unreadable` alongside normalized coordinates and cropped image evidence.

## Workspace Architecture

| Crate | Role | Key Technologies |
| :--- | :--- | :--- |
| `crates/doc-ir` | Strongly typed auditable Document AST (`ForensicSpan`, `AuditStatus`) & cross-page stitching | `petgraph`, `serde`, lossless JSON / Markdown / Audit HTML |
| `crates/pdf-forensics` | PDF container forensics: species router, MRC 1-bit mask stripper, JBIG2 inspector, CMap poisoning detector, vector outline SHA-256 clusterer, 600–800 DPI local rasterizer | `hayro`, `hayro-syntax`, `hayro-interpret`, `hayro-jbig2`, `hayro-ccitt`, `hayro-cmap`, `sha2` |
| `crates/vision-phys` | Edge-preserving bicubic dewarping, parallel physical views (`View_Raw`, `View_DeStamp`, `View_IllumNorm`, `View_HighResCrop`), merged-cell table skeleton | `image`, `rstar` (R*-Tree whitespace rivers), `rayon` |
| `crates/glyph-archaeology` | Cross-page "Lucky Imaging": glyph clustering, 2D FFT subpixel phase correlation, Top-K 2x trimmed-median prototype fusion | `rustfft`, `rayon` |
| `crates/neural-tribunal` | Dual-model inference, Myers Diff consensus entropy, Active Foveation, Counterfactual Visual Grounding ($\Delta V$), neuro-symbolic table/LaTeX constraints | `candle-core`, `candle-nn`, `ort`, `similar`, `tokenizers` |
| `crates/render-verifier` | In-process vector reverse rendering, scanner PSF simulation, FFT phase micro-alignment, bidirectional Chamfer distance + Edge IoU residual loop (up to 3 rounds) | `ab_glyph`, `tiny-skia`, `rustfft` |
| `crates/bench-synth` | Deterministic 7-case degraded PDF testbed generator + CER, WER, TEDS, Hallucination Intercept Recall evaluator | `pdf-writer`, `ab_glyph`, `image` |
| `crates/cli` | Unified `forensic-pdf` CLI (`synth`, `analyze`, `benchmark`) | `clap`, `tracing` |

## Key Verified Results
See [`BENCHMARK.md`](./BENCHMARK.md) for the full 7-case ablation table:
- **Species Detection Accuracy**: `100.0% (7/7)`
- **Mean CER Across All 7 Cases**: `0.4499` (Baseline A) / `0.1774` (Baseline B) -> **`0.0135`** (Full Engine)
- **Case 04 (Red Stamp + Warp + Bleed)**: PSNR `+12.94 dB`, Ink IoU `0.0225 -> 0.7082`, **`0.0000` CER / `0.0000` WER**
- **Case 05 (4-Page Lucky Imaging Book)**: PSNR `19.64 -> 27.40 dB (+7.77 dB)`, Ink IoU `0.5011 -> 0.7743`
- **Case 06 (Complex Merged-Cell Table + Math)**: **`0.9968` TEDS**, closed-loop math CER `0.0870 -> 0.0580`
- **Case 07 (Adversarial Ink Occlusion)**: **`1.0000` Hallucination Intercept Recall**, automatic Round-2 repair of injected truncated text

## CLI Usage
```bash
# 1. Generate the 7-case synthetic forensic testbed
cargo run -p forensic-pdf-cli -- synth --output-dir /tmp/forensic-pdf-testbed

# 2. Analyze a single degraded PDF and export audit JSON, Markdown, HTML, and visual evidence
cargo run -p forensic-pdf-cli -- analyze /tmp/forensic-pdf-testbed/case_04_stamp_warp_bleed_scan.pdf --output-dir /tmp/forensic-pdf-out

# 3. Run the complete 7-case ablation benchmark suite
cargo run -p forensic-pdf-cli -- benchmark --testbed-dir /tmp/forensic-pdf-testbed --output-dir /tmp/forensic-pdf-report
```
