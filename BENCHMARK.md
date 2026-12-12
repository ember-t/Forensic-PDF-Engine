# `forensic-pdf` Benchmark & Ablation Report

All measurements below were produced directly by the pure-Rust `forensic-pdf benchmark` binary on the 7-case `bench-synth` degraded PDF suite (CPU-only x86_64, 4 vCPU, 4.0 GiB RAM, zero Python or external CLI dependencies).

## Hardware & Runtime Configuration
- **Engine**: `forensic-pdf v0.1.0` (100% pure Rust workspace)
- **Model A (Autoregressive Vision-Transformer)**: `microsoft/trocr-small-printed` (12-layer DeiT/ViT + 6-layer BART decoder, inlined on `candle-core` 0.11 + `candle-nn` 0.11, 234.45 MB `.safetensors`)
- **Model B (Non-Autoregressive CNN-CTC)**: `monkt/paddleocr-onnx` `en_PP-OCRv5_mobile_rec` (PPLCNetV3 CNN + SVTR-CTC via `ort` 2.0 `load-dynamic` `api-20`, 7.47 MB `.onnx`)
- **PDF Unpacking**: `hayro` 0.10 / `hayro-syntax` / `hayro-interpret` / `hayro-jbig2` / `hayro-ccitt` / `hayro-cmap`
- **Reverse-Render Verifier**: Pure-Rust `ab_glyph` + `tiny-skia` vector outline typesetter + `rustfft` 2D phase correlation + bidirectional Chamfer distance & stroke-tolerant Edge IoU

---

## Summary Scorecard (7 Degraded PDF Species)

| Metric | Measured Result |
| :--- | ---: |
| **PDF Species Classification Accuracy** | **100.0% (7 / 7)** |
| **Mean Baseline A CER** (Traditional Text Layer / Raw TrOCR) | `0.4499` |
| **Mean Baseline B CER** (Single CNN-CTC on Raw Scan) | `0.1774` |
| **Mean Multi-View + Dual Tribunal CER** (No Reverse-Render Loop) | `0.0150` |
| **Mean Full `forensic-pdf` Engine CER** | **`0.0135`** (`-97.0%` vs Baseline A) |
| **Mean Full `forensic-pdf` Engine WER** | **`0.0720`** |
| **Case 06 Merged-Cell Table TEDS** | **`0.9968`** (`99.68%`) |
| **Case 07 Hallucination Intercept Recall** | **`1.0000`** (`1 / 1` obliterated region) |

---

## Per-Case Ablation Breakdown

| Case ID | Species (Detected / Expected) | Baseline A CER | Baseline B CER | Tribunal Multi-View CER | Full Engine CER | Full Engine WER | Special Gate Metrics |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `case_01_mrc_layered_shadow` | `MrcLayered` / `MrcLayered` | `0.9728` | `1.0000` | `0.0000` | **`0.0000`** | **`0.0000`** | 1-bit Mask IoU `0.9508`, PSNR `30.98 dB` |
| `case_02_poisoned_cmap` | `PoisonedLogic` / `PoisonedLogic` | `0.8320` | `0.0000` | `0.0000` | **`0.0240`** | `0.1333` | CMap poison score `0.919`, 600 DPI recovery |
| `case_03_outlined_vectors` | `PoisonedLogic` / `PoisonedLogic` | `1.0000` | `0.0000` | `0.0000` | **`0.0000`** | **`0.0000`** | 72 paths -> 25 SHA-256 clusters, 600 DPI crop |
| `case_04_stamp_warp_bleed_scan` | `SevereRasterScan` / `SevereRasterScan` | `0.1654` | `0.0677` | `0.0000` | **`0.0000`** | **`0.0000`** | Dewarp `(-1.375°, 14.0px)`, PSNR `11.13 -> 24.07 dB (+12.94 dB)`, Ink IoU `0.0225 -> 0.7082` |
| `case_05_multipage_lucky_book` | `SevereRasterScan` / `SevereRasterScan` | `0.0051` | `0.0000` | `0.0178` | **`0.0127`** | `0.0926` | 32 cross-page clusters, 269 super-resolved glyphs, PSNR `19.64 -> 27.40 dB (+7.77 dB)`, Ink IoU `0.5011 -> 0.7743` |
| `case_06_complex_table_math` | `SevereRasterScan` / `SevereRasterScan` | `0.1739` | `0.1739` | `0.0870` | **`0.0580`** | `0.2778` | **TEDS = `0.9968`**, 4x3 grid / 11 cells / `colspan=2` header |
| `case_07_adversarial_occlusion` | `SevereRasterScan` / `SevereRasterScan` | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** | **`0.0000`** | **Hallucination Intercept Recall = `1.0000`**, `blot = 0.990`, `residual = 1.000` |

---

## Adversarial Closed-Loop Verification (`render-verifier`)

### 1. Reverse-Render Residual Discriminability (`"AMOUNT: $71,840.25"`)
- **Ground-Truth Hypothesis**: `residual = 0.282` (`forward_chamfer = 4.31 px`, `backward_chamfer = 2.20 px`, `edge_iou = 0.496`)
- **Dropped Digits (`"AMOUNT:"`)**: `residual = 0.708` (`forward_chamfer = 53.72 px`, `backward_chamfer = 1.60 px`, `edge_iou = 0.372`)
- **Hallucinated Suffix (`"AMOUNT: $71,840.25 EXTRA HALLUCINATED WORDS"`)**: `residual = 0.846` (`forward_chamfer = 2.21 px`, `backward_chamfer = 128.83 px`, `edge_iou = 0.264`)

### 2. Deliberate Error-Injection Self-Repair (`c07_p0_r2`)
- **Injected Truncated Hypothesis**: `"REF CODE:"` (digits `"5519-8820"` deliberately dropped)
- **Round 1 Verdict**: Rejected by high Forward Chamfer residual
- **Round 2 Action**: 3.0x Active Foveation rescan + heterogeneous re-ranking
- **Repaired Output**: `"REF CODE: 5519-8820"` (`rounds = 2`, `repaired = true`, `residual = 0.292`, `AuditStatus::CorrectedByResidualLoop`)

## Reproducing the Benchmark
```bash
cargo build -p forensic-pdf-cli
/tmp/forensic-pdf-target/debug/forensic-pdf synth --output-dir /tmp/forensic-pdf-testbed
/tmp/forensic-pdf-target/debug/forensic-pdf benchmark --testbed-dir /tmp/forensic-pdf-testbed --output-dir /tmp/forensic-pdf-report
```
