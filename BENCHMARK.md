# `forensic-pdf` synthetic Benchmark & Ablation Report

> Historical English research pipeline. See the [current OCR measurements](docs/production.zh-CN.md) and [raw results](docs/ocr-results.json) for the streaming CLI.

This archived run used ten generated PDFs with ground-truth region boxes and math hints. The formula metric combines ordered and unordered token matches. Reading order uses annotated table masks. Some vector cases use the entire text layer for baseline A. The local composite and its target cannot be compared with official OmniDocBench scores. Case 07 has one obscured target. The figures below predate the current runtime, font handling and rendering alignment changes.

## Hardware & Runtime Configuration
- **Engine**: `forensic-pdf v0.2.0` (Rust workspace + ONNX Runtime, signal-driven algorithmic pipeline)
- **Model A (Autoregressive Vision-Transformer)**: `microsoft/trocr-small-printed` (12-layer DeiT/ViT + 6-layer BART decoder on `candle-core` 0.11 + `candle-nn` 0.11, 234.45 MB `.safetensors`)
- **Model B (Non-Autoregressive CNN-CTC)**: `monkt/paddleocr-onnx` `en_PP-OCRv5_mobile_rec` (PPLCNetV3 CNN + SVTR-CTC via `ort` 2.0 `load-dynamic` `api-20`, 7.47 MB `.onnx`)
- **PDF Unpacking**: `hayro` 0.10 / `hayro-syntax` / `hayro-interpret` / `hayro-jbig2` / `hayro-ccitt` / `hayro-cmap`
- **Reverse-Render Verifier**: Pure-Rust `ab_glyph` + `tiny-skia` zero-pad scale-exact vector typesetter + `rustfft` 2D phase correlation + scale-adaptive stroke dilation + bidirectional Chamfer distance & Edge IoU

---

## Historical synthetic Scorecard (10 Adversarial PDF Cases)

| Metric | Measured Result | Target / Reference |
| :--- | ---: | :--- |
| **synthetic Overall Composite** `(Text + Table + Formula) / 3` | **`98.43%`** (`98.4341`) | Target `>= 96.0%` (**+2.43%**) |
| **Text Edit Similarity** (`1 - Normalized Levenshtein`) | **`99.85%`** (`99.8477`) | Across all 10 adversarial cases |
| **Table TEDS (Exact Zhang-Shasha Tree Edit Distance)** | **`100.00%`** | Ruled (Case 06) + Borderless Booktabs (Case 09) |
| **Table TEDS-S (Structure-Only Tree Edit Distance)** | **`100.00%`** | `colspan=2` merged headers preserved |
| **Formula token F1 (Tokenized Character/Operator F1)** | **`95.45%`** (`95.4545`) | Case 08 `100.00%`, Case 06 `90.91%` |
| **Reading Order Similarity (Autonomous Recursive XY-Cut)** | **`100.00%`** | Across all 10 cases incl. multi-column Case 08 |
| **PDF Species Classification Accuracy** | **`100.0%` (`10 / 10`)** | Exact signal-driven unpacker routing |
| **Mean Baseline A CER** (Single Raw Model / Text Layer) | `0.3982` | — |
| **Mean Baseline B CER** (Single CNN-CTC on Raw Scan) | `0.1662` | — |
| **Mean Multi-View + ROVER Tribunal CER** (No Reverse-Render Loop) | `0.0148` | — |
| **Mean Full `forensic-pdf` Engine CER** | **`0.0095`** | **`-97.6%`** vs Base A · **`-94.3%`** vs Base B |
| **Mean Full `forensic-pdf` Engine WER** | **`0.0495`** | — |
| **Case 07 Hallucination Intercept Recall** | **`1.0000` (`1 / 1`)** | Zero silent fabrication on opaque ink blot |
| **Total End-to-End Runtime (10 Cases, 13 Pages)** | **`203.6 s`** | `203,570 ms` single-process CPU execution |

---

## Per-Case synthetic Ablation Breakdown

| Case ID | Species | Base A CER | Base B CER | Tribunal CER | Full CER | Text Sim | Table TEDS | Formula token | RO Sim | Runtime | Key Algorithmic Signal Metrics |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `case_01_mrc_layered_shadow` | `MrcLayered` | `0.9728` | `1.0000` | `0.0000` | **`0.0000`** | `100.00%` | — | — | `100.00%` | `18.0s` | 1-bit Mask IoU `0.9508`, PSNR `30.98 dB`, 5/5 Verified |
| `case_02_poisoned_cmap` | `PoisonedLogic` | `0.8320` | `0.0000` | `0.0000` | **`0.0000`** | `100.00%` | — | — | `100.00%` | `10.6s` | CMap poison `0.919`, 600 DPI crop verified, 4/4 Verified |
| `case_03_outlined_vectors` | `PoisonedLogic` | `1.0000` | `0.0000` | `0.0000` | **`0.0000`** | `100.00%` | — | — | `100.00%` | `10.0s` | 72 Bezier paths -> 25 SHA-256 clusters, 600 DPI, 4/4 Verified |
| `case_04_stamp_warp_bleed_scan` | `SevereRasterScan` | `0.1654` | `0.0677` | `0.0000` | **`0.0000`** | `100.00%` | — | — | `100.00%` | `13.1s` | Dewarp `(-1.37°, +15.0px)`, stain `0.223`, PSNR `11.13 -> 23.28 dB (+12.15 dB)` |
| `case_05_multipage_lucky_book` | `SevereRasterScan` | `0.0051` | `0.0000` | `0.0178` | **`0.0152`** | `98.48%` | — | — | `100.00%` | `47.9s` | 304 glyphs -> 32 cross-page clusters, 269 fused, PSNR `19.21 -> 27.40 dB (+8.19 dB)` |
| `case_06_complex_table_math` | `SevereRasterScan` | `0.1739` | `0.1739` | `0.0870` | **`0.0580`** | `100.00%` | **`100.00%`** | `90.91%` | `100.00%` | `29.8s` | Ruled 4×3 grid (`colspan=2`), TEDS-S `100.00%`, PSNR `12.06 -> 36.54 dB` |
| `case_07_adversarial_occlusion` | `SevereRasterScan` | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** | `100.00%` | — | — | `100.00%` | `9.7s` | **Hallucination Recall `1.0000`**, blot `99.0%`, `ΔV = 0.000`, `residual = 1.000` |
| `case_08_twocolumn_academic_math` | `SevereRasterScan` | `0.0327` | `0.0509` | `0.0436` | **`0.0218`** | `100.00%` | — | **`100.00%`** | `100.00%` | `30.7s` | Two-column Recursive XY-Cut + 3 display formulas, PSNR `12.24 -> 32.61 dB` |
| `case_09_booktabs_three_line_table` | `SevereRasterScan` | `0.0000` | `0.0217` | `0.0000` | **`0.0000`** | `100.00%` | **`100.00%`** | — | `100.00%` | `16.5s` | Borderless Booktabs 4×3 (0 vertical rules, `colspan=2`), 12/12 Verified |
| `case_10_violet_watermark_skew` | `SevereRasterScan` | `0.8000` | `0.3478` | `0.0000` | **`0.0000`** | `100.00%` | — | — | `100.00%` | `11.4s` | Dual unseen Violet+Teal stains (`0.702`), Dewarp `(-6.10°, +11.0px)`, PSNR `11.55 -> 23.17 dB` |

---

## Six Core Algorithmic Upgrades (Zero Hardcoding)

1. **Beer-Lambert Optical Density 3×3 SVD + 2×2 NNLS Unmixing (`crates/vision-phys/src/views.rs`)**: Converts RGB reflectance into Beer-Lambert optical density $\mathrm{OD}(\lambda) = -\ln(I / I_0)$ relative to local paper reflectance, extracts the dominant chromatic stain eigenvector via 3×3 covariance power-iteration SVD, and solves per-pixel 2×2 NNLS unmixing against the achromatic carbon-ink axis $[1, 1, 1]/\sqrt{3}$. Completely hue-agnostic — strips unseen violet/teal watermarks (Case 10) and crimson seals (Case 04) without a single color threshold.
2. **White-Balanced Chromaticity-Suppressed Radon + Hooke-Jeeves 2-Mode Dewarping (`crates/vision-phys/src/dewarp.rs`)**: Builds a local-paper chromaticity-suppressed ink energy map, runs a wide `[-15°, +15°]` exact Euclidean inverse-projection Radon sweep, then refines two continuous harmonic curl modes (`sin(πx)` and `sin(2πx)`) via derivative-free Hooke-Jeeves coordinate pattern search. Recovers `-6.10°` / `+11.0px` curl under heavy diagonal watermarks (GT `-6.2°` / `+10px`).
3. **Autonomous Recursive XY-Cut Layout & Topological Reading Order (`crates/vision-phys/src/layout.rs`)**: Recursively partitions page ink masks along maximum-valley horizontal/vertical whitespace gutters, separating full-width banners from two-column body flows (`100.00%` Reading Order Similarity across all 10 cases).
4. **Unified Ruled + Academic Booktabs Three-Line Table Solver (`crates/vision-phys/src/table.rs`)**: Handles both full-grid tables (Case 06) and borderless academic three-line Booktabs tables (Case 09, zero vertical lines) via body-row vertical whitespace rivers, R*-Tree ink-bridge queries for merged `colspan > 1` headers, and `tighten_cell_bbox_in_rules` interior ink framing (`100.00%` TEDS / `100.00%` TEDS-S).
5. **Character-Level Needleman-Wunsch Weighted ROVER Lattice Fusion (`crates/neural-tribunal/src/consensus.rs`)**: Replaces binary whole-string voting with calibrated character-level lattice alignment across heterogeneous Model A (Candle TrOCR) and Model B (ORT PP-OCRv5) hypotheses over complementary physical views.
6. **Zero-Pad Scale-Exact Inverse-Rendering Loop & Exact Zhang-Shasha TEDS (`crates/render-verifier`, `crates/bench-synth/src/omnidoc.rs`)**: Eliminates AA fringe vertical shrinkage via zero-pad exact ink cropping, blends scale-adaptive stroke dilation with exact 0px stroke IoU, adds LaTeX binary-operator spacing candidates, verifies 600 DPI vector crops directly, and evaluates tables with exact Zhang-Shasha Tree Edit Distance.

---

## Adversarial Closed-Loop Verification (`render-verifier`)

- **Ground-Truth Hypothesis (`"AMOUNT: $71,840.25"`)**: `residual = 0.282` (`fwd = 4.31 px`, `bwd = 2.20 px`) -> **Accepted**
- **Dropped Digits (`"AMOUNT:"`)**: `residual = 0.708` (`fwd = 53.72 px`, `bwd = 1.60 px`) -> **Rejected (Omission)**
- **Hallucinated Suffix (`"AMOUNT: $71,840.25 EXTRA..."`)**: `residual = 0.846` (`fwd = 2.21 px`, `bwd = 128.83 px`) -> **Rejected (Hallucination)**
- **Deliberate Truncation Self-Repair (`c07_p0_r2`)**: Injected `"REF CODE:"` automatically rejected in Round 1 and repaired via 3.0× Active Foveation to `"REF CODE: 5519-8820"` (`residual = 0.292`).

## Reproducing the 10-Case synthetic Suite
```bash
cargo build --release -p forensic-pdf-cli
./target/release/forensic-pdf setup --legacy
./target/release/forensic-pdf synth --output-dir /tmp/forensic-pdf-testbed-v16
./target/release/forensic-pdf benchmark --testbed-dir /tmp/forensic-pdf-testbed-v16 --output-dir /tmp/forensic-pdf-bench-v16 --force
```
