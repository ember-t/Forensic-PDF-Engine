# `forensic-pdf` Development Progress

> These notes describe the original research prototype and include design proposals. For the current offline OCR pipeline, resource limits and validated results see [the runtime guide](README.md) and [engineering report](docs/production.zh-CN.md). Cargo.lock records the resolved dependencies.


## Historical experiment log for phases 0–4

### Completed Milestones
- [x] **Phase 0**: Environment probed (4 vCPU, 4.0 GiB RAM, CPU-only, `rustc 1.100.1`), 8-crate Cargo Workspace + `doc-ir` AST & `petgraph` cross-page stitching + 7-case `bench-synth` degraded PDF testbed & evaluator.
- [x] **Phase 1**: Implemented `pdf-forensics` (`hayro-*` 0.10 species classifier, MRC 1-bit foreground mask extraction, JBIG2 inspection, CMap poisoning detector, vector outline SHA-256 clustering, 600–800 DPI local crop rasterizer) and `vision-phys` (edge-preserving bicubic dewarping, parallel `View_Raw`/`View_DeStamp`/`View_IllumNorm`/`View_HighResCrop`, morphological + `rstar` R*-Tree merged-cell table skeleton).
  - **Phase 1 Gate PASSED**: Case 01 MRC Mask IoU = `0.9508`; Case 02 CMap poison = `0.919`; Case 03 72 paths -> 25 SHA-256 clusters; Case 04 Dewarp `(-1.375°, 14.0px)`, PSNR `11.13 -> 24.07 dB (+12.94 dB)`, Ink IoU `0.0225 -> 0.7082`; Case 06 `4x3` grid, 11 cells, `colspan=2` header exact.
- [x] **Phase 2**: Implemented `neural-tribunal` (inlined `candle` DeiT/BART `microsoft/trocr-small-printed` + `ort` `load-dynamic` `en_PP-OCRv5_mobile_rec`, Myers Diff consensus entropy, Active Foveation, Counterfactual Visual Grounding $\Delta V$, neuro-symbolic constraints).
  - **Phase 2 Gate PASSED**: Case 04 CER `0.1654` (A) / `0.0677` (B) -> **`0.0000`** (`WER = 0.0000`).
- [x] **Phase 3**: Implemented `render-verifier` (pure-Rust `ab_glyph` + `tiny-skia` vector reverse renderer, scanner PSF degradation simulation, `rustfft` 2D phase micro-alignment, bidirectional Chamfer distance + stroke-tolerant Edge IoU + residual heatmap, up-to-3-round closed-loop refinement).
  - **Phase 3 Adversarial Gate PASSED**: True text residual `0.282` vs Dropped `0.708` vs Hallucinated `0.846`; Case 07 Hallucination Intercept Recall = **`1.0000` (1/1)**; Error-injected `"REF CODE:"` automatically repaired in Round 2 to `"REF CODE: 5519-8820"`.
- [x] **Phase 4**:
  - Implemented `glyph-archaeology` (`rustfft` subpixel phase correlation + 2x trimmed-median Lucky Imaging): Case 05 4-page book `32` cross-page clusters, `269` super-resolved glyphs, PSNR `19.64 -> 27.40 dB (+7.77 dB)`, Ink IoU `0.5011 -> 0.7743`.
  - Wired unified `crates/cli` (`synth`, `analyze`, `benchmark`) and executed full 7-case ablation suite: **100.0% species accuracy**, **0.0135 mean CER** (`0.4499` Baseline A, `0.1774` Baseline B, `0.0150` Tribunal-only), **0.9968 TEDS** on Case 06, **1.0000 Hallucination Intercept Recall** on Case 07.
  - Published `BENCHMARK.md`, `README.md`, and interactive Forensic Audit Workbench UI.
