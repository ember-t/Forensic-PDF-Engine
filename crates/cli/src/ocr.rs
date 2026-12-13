//! Bounded offline inference. Queue paths, never decoded pages. stdout is NDJSON.
//!
//! Hybrid pure-Rust pipeline:
//! - Born-digital clean PDFs: lossless native glyph & 2D vector math reconstruction +
//!   high-DPI visual MFR fallback on unmapped Type-1 math regions + native/borderless tables.
//! - Scanned PDFs / images / poisoned CMaps: adaptive DPI rendering (zero 24 MP crashes),
//!   signal-gated physical deskew/illumination/Beer-Lambert cleanup, bilinear PP-OCRv6 with
//!   adaptive tiny-text tiling, Pix2Text-MFR-1.5 ONNX formula decoding, hybrid ruled +
//!   Booktabs + borderless HTML table extraction, N-column Recursive XY-Cut reading order,
//!   and header/footer/margin-stamp classification.

mod isolate;
mod layout_roles;
mod order;
mod raster;
mod report;
mod table_builder;
#[cfg(windows)]
mod windows_limits;

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use doc_ir::BBoxNorm;
use image::{imageops, ImageDecoder, ImageFormat, ImageReader, Rgb, RgbImage};
use layout_roles::{classify_page_roles, should_run_visual_formula_ocr, LineRole, RoleInput};
use neural_tribunal::ppocr_v6::PageOcr;
use pdf_forensics::{ForensicPageAssets, NativeSpanKind, PdfForensicUnpacker};
use report::Report;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, Cursor, Read, Write};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use table_builder::{extract_structured_tables, StructuredTable, TableInputLine};
use vision_phys::{
    diffusion::denoise_line, extract_table_skeleton, synthesize_physical_views,
};

#[derive(Args, Debug)]
pub struct Options {
    /// Files or non-recursive directories (PDF, PNG and JPEG)
    #[arg(required_unless_present = "stdin", conflicts_with = "stdin")]
    inputs: Vec<PathBuf>,
    /// Use PP-OCRv6 Tiny and a lighter detector budget for low-power machines
    #[arg(long)]
    tiny: bool,
    /// Read one JSON object per line with "id" and "path" until EOF
    #[arg(long)]
    stdin: bool,
    /// Publish each successful job under OUTPUT_DIR/ID (never overwrite)
    #[arg(short, long, default_value = "artifacts/ocr")]
    output_dir: PathBuf,
    /// Only emit NDJSON events, without writing reports
    #[arg(long)]
    stream_only: bool,
    /// Additionally emit each recognized line immediately, before the page event
    #[arg(long)]
    stream_lines: bool,
    /// Read left-to-right across rows, disabling automatic multi-column XY-Cut ordering
    #[arg(long)]
    row_order: bool,
    /// Force visual raster OCR even on born-digital PDFs with clean Unicode text layers
    #[arg(long)]
    force_ocr: bool,
    /// Disable loading the optional Pix2Text-MFR-1.5 ONNX formula recognizer even if cached
    #[arg(long)]
    no_formula: bool,
    /// Keep running headers, footers, page numbers, and vertical margin stamps in document.md
    #[arg(long)]
    keep_headers: bool,
    /// Page timeout in seconds. Cooperative in-process, enforced externally with --isolate
    #[arg(long, default_value_t = 90, value_parser = clap::value_parser!(u32).range(1..=3600))]
    page_timeout: u32,
    /// Concurrent documents. Each worker holds its own model sessions
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=4))]
    jobs: u32,
    /// Reuse a separate child process per worker. Replace it on crash or hard page timeout
    #[arg(long)]
    isolate: bool,
    /// Total inference thread budget, divided between workers
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..=16))]
    threads: u32,
    /// Windows Job Object CPU hard cap as a percentage of aggregate CPU time
    #[cfg(windows)]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=100))]
    cpu_percent: Option<u32>,
    /// Windows commit cap in MiB. Split equally per worker with --isolate
    #[cfg(windows)]
    #[arg(long, value_parser = clap::value_parser!(u32).range(512..=65536))]
    commit_limit_mib: Option<u32>,
    #[arg(long, default_value_t = 150, value_parser = clap::value_parser!(u32).range(72..=300))]
    dpi: u32,
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..=512))]
    max_mib: u32,
    #[arg(long, default_value_t = 500, value_parser = clap::value_parser!(u32).range(1..=5000))]
    max_pages: u32,
    /// Mean recognition score below which a line requires review
    #[arg(long, default_value_t = 0.90)]
    review_below: f32,
    /// Maximum uncertain crops per page to re-read after anisotropic diffusion
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(0..=32))]
    diffusion_retries: u32,
    /// Exit 3 if any successful job needs review, after all jobs finish
    #[arg(long)]
    fail_on_review: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Job {
    id: String,
    path: PathBuf,
}

#[derive(Serialize)]
struct Line {
    text: String,
    bbox_norm: BBoxNorm,
    angle_deg: f32,
    detection_score: f32,
    confidence: f32,
    weakest_token: f32,
    needs_review: bool,
    role: LineRole,
    #[serde(skip_serializing_if = "Option::is_none")]
    table_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    evidence_crop: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diffusion_candidate: Option<Candidate>,
}

#[derive(Serialize)]
struct Candidate {
    text: String,
    confidence: f32,
}

#[derive(Serialize)]
struct Page {
    page_index: usize,
    width_px: u32,
    height_px: u32,
    effective_dpi: f32,
    extraction_mode: &'static str,
    elapsed_ms: u128,
    review_count: usize,
    no_text_detected: bool,
    column_split_x: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tables: Vec<StructuredTable>,
    lines: Vec<Line>,
}

// Serialize f32 fields directly, just as audit.json does. Converting to
// serde_json::Value first would widen them to f64 and change their decimals.
#[derive(Serialize)]
#[serde(tag = "event", rename_all = "lowercase")]
enum Preview<'a> {
    Line {
        id: &'a str,
        page_index: usize,
        line_index: usize,
        line: &'a Line,
    },
    Page {
        id: &'a str,
        page: &'a Page,
    },
}

fn emit(event: impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &event)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

pub(super) fn validate_id(id: &str) -> Result<()> {
    ensure!(
        !id.is_empty()
            && id.len() <= 200
            && id != "."
            && id != ".."
            && !id.ends_with([' ', '.'])
            && !id
                .chars()
                .any(|c| c.is_control() || "/\\:*?\"<>|".contains(c)),
        "invalid job id: use a single filename component, up to 200 UTF-8 bytes"
    );
    Ok(())
}

fn image_from_bytes(bytes: &[u8]) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    ensure!(
        matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)),
        "expected PDF, PNG or JPEG"
    );
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    let orientation = decoder.orientation()?;
    let pixels = u64::from(w) * u64::from(h);
    let mut img = if pixels > 12_000_000 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        drop(decoder);
        ensure!(pixels <= 100_000_000, "PNG exceeds 100 MP");
        image::DynamicImage::ImageRgb8(raster::reduce_png(bytes, 6_000_000)?)
    } else {
        ensure!(pixels <= 24_000_000, "image exceeds 24 MP");
        image::DynamicImage::from_decoder(decoder)?
    };
    img.apply_orientation(orientation);
    if !img.color().has_alpha() {
        return Ok(img.into_rgb8());
    }
    let rgba = img.into_rgba8();
    Ok(RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let p = rgba.get_pixel(x, y);
        let a = p[3] as u16;
        Rgb([0, 1, 2].map(|c| (255 - (255 - p[c] as u16) * a / 255) as u8))
    }))
}

fn check_time(start: Instant, opts: &Options) -> Result<()> {
    ensure!(
        start.elapsed().as_secs() < u64::from(opts.page_timeout),
        "page exceeded {} s timeout",
        opts.page_timeout
    );
    Ok(())
}

/// Fast signal-driven check deciding whether a raster scan needs physical preprocessing
/// (deskew, local illumination normalization, or Beer-Lambert SVD stain removal).
/// Avoids wasting CPU on crisp clean born-digital rasters or blank pages.
fn preprocess_scan_if_needed(image: &RgbImage) -> std::borrow::Cow<'_, RgbImage> {
    let (w, h) = image.dimensions();
    if w < 300 || h < 300 {
        return std::borrow::Cow::Borrowed(image);
    }

    // Coarse 20x20 grid sampling (< 0.2ms)
    let sx = (w / 20).max(1);
    let sy = (h / 20).max(1);
    let mut samples = 0u32;
    let mut dark_bg = 0u32;
    let mut chroma_hits = 0u32;
    let mut ink_hits = 0u32;
    let mut quad_sum = [0f64; 4];
    let mut quad_cnt = [0u32; 4];

    let mut y = sy / 2;
    while y < h {
        let mut x = sx / 2;
        while x < w {
            let p = image.get_pixel(x, y).0;
            let luma = (p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000;
            let chroma = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            samples += 1;
            if luma < 225 {
                dark_bg += 1;
            }
            if luma < 150 {
                ink_hits += 1;
            }
            if chroma > 34 {
                chroma_hits += 1;
            }
            let q = (usize::from(y >= h / 2) << 1) | usize::from(x >= w / 2);
            if luma > 130 {
                quad_sum[q] += luma as f64;
                quad_cnt[q] += 1;
            }
            x += sx;
        }
        y += sy;
    }

    if samples == 0 || ink_hits == 0 {
        return std::borrow::Cow::Borrowed(image);
    }

    let dark_bg_frac = dark_bg as f32 / samples as f32;
    let chroma_frac = chroma_hits as f32 / samples as f32;
    let q_means: Vec<f64> = (0..4)
        .filter(|&q| quad_cnt[q] > 0)
        .map(|q| quad_sum[q] / quad_cnt[q] as f64)
        .collect();
    let illum_spread = if q_means.len() >= 2 {
        let mn = q_means.iter().copied().fold(255.0f64, f64::min);
        let mx = q_means.iter().copied().fold(0.0f64, f64::max);
        (mx - mn) as f32
    } else {
        0.0
    };

    // Only run full geometric dewarp + Beer-Lambert + illum norm on degraded scans
    let looks_degraded = dark_bg_frac > 0.22 || chroma_frac > 0.04 || illum_spread > 15.0;
    if !looks_degraded {
        return std::borrow::Cow::Borrowed(image);
    }

    let views = synthesize_physical_views(image);
    if views.chromatic_stain_energy >= 0.07 {
        std::borrow::Cow::Owned(views.view_destamp)
    } else if dark_bg_frac > 0.22 || illum_spread > 15.0 {
        std::borrow::Cow::Owned(views.view_illum_norm)
    } else if views.dewarp.skew_deg.abs() >= 0.6 {
        std::borrow::Cow::Owned(views.view_raw)
    } else {
        std::borrow::Cow::Borrowed(image)
    }
}

/// Check if an image has meaningful dark foreground ink (prevents unnecessary rotation checks on blank pages).
fn has_visible_ink(image: &RgbImage) -> bool {
    let (w, h) = image.dimensions();
    let step = (w.max(h) / 64).max(1);
    let mut dark = 0u32;
    let mut y = 0;
    while y < h {
        let mut x = 0;
        while x < w {
            let p = image.get_pixel(x, y).0;
            if p[0] < 190 || p[1] < 190 || p[2] < 190 {
                dark += 1;
                if dark >= 12 {
                    return true;
                }
            }
            x += step;
        }
        y += step;
    }
    false
}

/// Crop a normalized bbox from an RGB image with generous padding for formula MFR recognition.
fn crop_norm_padded(img: &RgbImage, bbox: BBoxNorm, pad_x_frac: f32, pad_y_frac: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let padded = BBoxNorm::new(
        bbox.x0 - pad_x_frac,
        bbox.y0 - pad_y_frac,
        bbox.x1 + pad_x_frac,
        bbox.y1 + pad_y_frac,
    );
    let (rx, ry, rw, rh) = padded.to_pixel_rect(w, h);
    imageops::crop_imm(img, rx, ry, rw.max(4), rh.max(4)).to_image()
}

/// Native born-digital PDF fast path: recovers lossless Unicode prose, tiny 4-7pt footnotes,
/// 2D vector fractions/superscripts/subscripts, high-DPI visual MFR for unmapped Type-1 math
/// regions, native + borderless tables, N-column XY-Cut reading order, and header/footer roles.
fn recognize_native_pdf_page(
    doc: &PdfForensicUnpacker,
    assets: &ForensicPageAssets,
    ocr: &mut PageOcr,
    page_index: usize,
    opts: &Options,
    id: &str,
    start: Instant,
) -> Result<Page> {
    check_time(start, opts)?;
    let native_frags = assets.extract_native_lines();
    let mut raw_lines: Vec<(Line, bool, bool)> = Vec::with_capacity(native_frags.len());

    let mut formula_budget = 24usize;
    for frag in native_frags {
        check_time(start, opts)?;
        let mut text = frag.text;
        let mut is_display_math = frag.kind == NativeSpanKind::DisplayMath;
        let is_margin_stamp = frag.kind == NativeSpanKind::MarginStamp;
        let mut confidence = if frag.missing_unicode_ratio > 0.0 {
            (1.0 - frag.missing_unicode_ratio).clamp(0.4, 0.99)
        } else {
            0.99
        };
        let mut needs_review = false;

        // If this formula line has unmapped Type-1 math glyphs (ArXiv CMMI/CMSY/CMEX) OR is a
        // complex display equation and Pix2Text-MFR-1.5 is installed, render ONLY this equation
        // region at 240 DPI and decode exact LaTeX via in-process ONNX!
        let wants_mfr = frag.kind == NativeSpanKind::FormulaNeedsVisualOcr
            || frag.missing_unicode_ratio > 0.0
            || (is_display_math && frag.bbox_norm.height() >= 0.045 && !text.contains("\\frac"));
        if wants_mfr && formula_budget > 0 && ocr.has_formula_model() {
            formula_budget -= 1;
            let padded = BBoxNorm::new(
                frag.bbox_norm.x0 - 0.012,
                frag.bbox_norm.y0 - 0.012,
                frag.bbox_norm.x1 + 0.012,
                frag.bbox_norm.y1 + 0.012,
            );
            if let Ok(hi_crop) = doc.render_region_high_dpi(page_index, padded, 240.0) {
                if let Ok(Some(mfr)) = ocr.recognize_formula(&hi_crop) {
                    if !mfr.latex.is_empty() && mfr.mean_prob >= 0.45 {
                        text = mfr.latex;
                        is_display_math = true;
                        confidence = mfr.mean_prob.clamp(0.50, 0.99);
                    }
                }
            }
        } else if frag.kind == NativeSpanKind::FormulaNeedsVisualOcr && text.is_empty() {
            // Fallback without formula model: run PP-OCRv6 on high-DPI crop
            let padded = BBoxNorm::new(
                frag.bbox_norm.x0 - 0.008,
                frag.bbox_norm.y0 - 0.006,
                frag.bbox_norm.x1 + 0.008,
                frag.bbox_norm.y1 + 0.006,
            );
            if let Ok(hi_crop) = doc.render_region_high_dpi(page_index, padded, 220.0) {
                if let Ok(pred) = ocr.recognize(&hi_crop) {
                    if !pred.text.is_empty() {
                        text = pred.text;
                        confidence = pred.mean;
                    }
                }
            }
            needs_review = confidence < opts.review_below;
        }

        raw_lines.push((
            Line {
                text,
                bbox_norm: frag.bbox_norm,
                angle_deg: if is_margin_stamp { 90.0 } else { 0.0 },
                detection_score: 1.0,
                confidence,
                weakest_token: confidence,
                needs_review,
                role: LineRole::Body,
                table_id: None,
                evidence_crop: None,
                diffusion_candidate: None,
            },
            is_display_math,
            is_margin_stamp,
        ));
    }

    finalize_structured_page(
        raw_lines,
        &[],
        &assets.horizontal_rules,
        &assets.vertical_rules,
        page_index,
        (assets.page_width_pt * opts.dpi as f32 / 72.0).round() as u32,
        (assets.page_height_pt * opts.dpi as f32 / 72.0).round() as u32,
        opts.dpi as f32,
        "native_pdf",
        opts,
        id,
        start,
    )
}

/// Visual OCR pipeline for scanned PDFs, standalone images, and CMap-poisoned PDFs.
fn recognize_visual_page(
    ocr: &mut PageOcr,
    image: &RgbImage,
    effective_dpi: f32,
    native_h_rules: &[BBoxNorm],
    native_v_rules: &[BBoxNorm],
    page_index: usize,
    opts: &Options,
    report: &mut Option<Report>,
    id: &str,
    start: Instant,
) -> Result<Page> {
    check_time(start, opts)?;

    // 1. Signal-gated physical preprocessing (deskew + illumination norm + Beer-Lambert destamp)
    let clean_cow = preprocess_scan_if_needed(image);
    let mut work_img: std::borrow::Cow<'_, RgbImage> = clean_cow;

    // 2. Adaptive multi-scale detection (handles tiny text via 2x overlapping strip tiling)
    let mut detections = ocr.detect_adaptive(&work_img)?;

    // 3. Automatic 90°/270°/180° scan orientation recovery if upright detection fails on inked page
    if detections.is_empty() && has_visible_ink(&work_img) {
        for rot in [1u8, 3, 2] {
            check_time(start, opts)?;
            let rotated = match rot {
                1 => imageops::rotate90(work_img.as_ref()),
                2 => imageops::rotate180(work_img.as_ref()),
                _ => imageops::rotate270(work_img.as_ref()),
            };
            let cand = ocr.detect(&rotated)?;
            if !cand.is_empty() {
                work_img = std::borrow::Cow::Owned(rotated);
                detections = cand;
                break;
            }
        }
    }

    // 4. Visual ruled + Booktabs table skeleton extraction directly from cleaned scan
    let visual_grids = if work_img.width() >= 300 && work_img.height() >= 300 && !detections.is_empty()
    {
        extract_table_skeleton(&work_img)
    } else {
        Vec::new()
    };

    // Estimate median detected line height for visual formula gating
    let mut det_heights: Vec<f32> = detections.iter().map(|d| d.bbox.height()).collect();
    det_heights.sort_by(|a, b| a.total_cmp(b));
    let med_h = if det_heights.is_empty() {
        0.018
    } else {
        det_heights[det_heights.len() / 2].clamp(0.008, 0.05)
    };

    // 5. Recognize every detected line (with diffusion retry + Pix2Text-MFR-1.5 visual math upgrade)
    let mut raw_lines: Vec<(Line, bool, bool)> = Vec::with_capacity(detections.len());
    let mut retries = opts.diffusion_retries;
    let mut formula_budget = 16usize;

    for (index, det) in detections.into_iter().enumerate() {
        check_time(start, opts)?;
        let crop = det.crop(&work_img);
        let pred = ocr.recognize(&crop)?;
        let mut text = pred.text;
        let mut mean_conf = pred.mean;
        let weakest = pred.weakest;
        let mut is_display_math = false;

        // Check if this visual block looks like a mathematical formula (Old Scan Math!)
        if formula_budget > 0
            && ocr.has_formula_model()
            && det.angle.abs() <= 25.0
            && should_run_visual_formula_ocr(&text, det.bbox, mean_conf, med_h, 0.0)
        {
            formula_budget -= 1;
            let eq_crop = crop_norm_padded(&work_img, det.bbox, 0.015, 0.012);
            if let Ok(Some(mfr)) = ocr.recognize_formula(&eq_crop) {
                if !mfr.latex.is_empty() && mfr.mean_prob >= 0.45 {
                    text = mfr.latex;
                    mean_conf = mfr.mean_prob.max(mean_conf);
                    is_display_math = true;
                }
            }
        }

        let needs_review = text.is_empty()
            || mean_conf < opts.review_below
            || (!is_display_math && weakest < 0.50)
            || det.score < 0.60
            || det.bbox.height() > det.bbox.width() * 2.;

        let mut line = Line {
            text,
            bbox_norm: det.bbox,
            angle_deg: det.angle,
            detection_score: det.score,
            confidence: mean_conf,
            weakest_token: weakest,
            needs_review,
            role: LineRole::Body,
            table_id: None,
            evidence_crop: None,
            diffusion_candidate: None,
        };

        if needs_review {
            if let Some(writer) = report {
                line.evidence_crop = Some(writer.crop(&crop, page_index, index)?);
            }
            // Keep both readings. A locally higher score alone never clears the review flag.
            if retries > 0 && crop.width() * crop.height() <= 512_000 {
                check_time(start, opts)?;
                retries -= 1;
                let alt = ocr.recognize(&denoise_line(&crop))?;
                line.diffusion_candidate = Some(Candidate {
                    text: alt.text,
                    confidence: alt.mean,
                });
            }
        }

        let is_margin_stamp = det.angle.abs() >= 45.0 && (det.bbox.x1 <= 0.09 || det.bbox.x0 >= 0.91);
        raw_lines.push((line, is_display_math, is_margin_stamp));
    }

    finalize_structured_page(
        raw_lines,
        &visual_grids,
        native_h_rules,
        native_v_rules,
        page_index,
        work_img.width(),
        work_img.height(),
        effective_dpi,
        "visual_ocr",
        opts,
        id,
        start,
    )
}

/// Shared structural postprocessing for BOTH native PDF and visual OCR paths:
/// 1. N-column Recursive XY-Cut reading order (unless `--row-order`),
/// 2. Hybrid ruled + Booktabs + native-rule + borderless HTML table reconstruction,
/// 3. Header / footer / page number / margin stamp / heading / math role classification,
/// 4. Consistent `--stream-lines` emission matching `Page.lines` 1:1.
#[allow(clippy::too_many_arguments)]
fn finalize_structured_page(
    mut raw_lines: Vec<(Line, bool, bool)>,
    visual_grids: &[vision_phys::PhysicalTableGrid],
    native_h_rules: &[BBoxNorm],
    native_v_rules: &[BBoxNorm],
    page_index: usize,
    width_px: u32,
    height_px: u32,
    effective_dpi: f32,
    extraction_mode: &'static str,
    opts: &Options,
    id: &str,
    start: Instant,
) -> Result<Page> {
    check_time(start, opts)?;

    // 1. N-column Recursive XY-Cut reading order
    let column_split_x = if opts.row_order {
        None
    } else {
        order::columns(&mut raw_lines, |(l, _, _)| l.bbox_norm)
    };

    // 2. Hybrid table reconstruction (visual ruled/Booktabs + native vector rules + borderless)
    let table_inputs: Vec<TableInputLine<'_>> = raw_lines
        .iter()
        .enumerate()
        .map(|(idx, (l, _, is_stamp))| TableInputLine {
            index: idx,
            bbox: l.bbox_norm,
            text: l.text.as_str(),
            is_margin_stamp: *is_stamp,
        })
        .collect();

    let tables = extract_structured_tables(&table_inputs, visual_grids, native_h_rules, native_v_rules);

    let mut line_to_table: HashMap<usize, usize> = HashMap::new();
    for (tid, tbl) in tables.iter().enumerate() {
        for &li in &tbl.consumed_indices {
            line_to_table.insert(li, tid);
        }
    }

    // 3. Structural role classification (Header, Footer, PageNumber, MarginStamp, Heading, Math, Body)
    let role_inputs: Vec<RoleInput<'_>> = raw_lines
        .iter()
        .enumerate()
        .map(|(idx, (l, is_math, is_stamp))| RoleInput {
            text: l.text.as_str(),
            bbox: l.bbox_norm,
            angle_deg: l.angle_deg,
            is_table_cell: line_to_table.contains_key(&idx),
            is_display_math: *is_math,
            is_margin_stamp: *is_stamp,
        })
        .collect();
    let roles = classify_page_roles(&role_inputs);

    let mut lines: Vec<Line> = Vec::with_capacity(raw_lines.len());
    for (idx, (mut line, _, _)) in raw_lines.into_iter().enumerate() {
        line.role = roles[idx];
        line.table_id = line_to_table.get(&idx).copied();
        if opts.stream_lines {
            emit(Preview::Line {
                id,
                page_index,
                line_index: idx,
                line: &line,
            })?;
        }
        lines.push(line);
    }

    let no_text_detected = lines.iter().all(|l| l.text.is_empty());
    let review_count = lines
        .iter()
        .filter(|l| l.needs_review)
        .count()
        .max(no_text_detected as usize);

    Ok(Page {
        page_index,
        width_px,
        height_px,
        effective_dpi,
        extraction_mode,
        elapsed_ms: start.elapsed().as_millis(),
        review_count,
        no_text_detected,
        column_split_x,
        tables,
        lines,
    })
}

fn process(job: &Job, opts: &Options, engine: &mut PageOcr) -> Result<usize> {
    let start = Instant::now();
    validate_id(&job.id)?;
    ensure!(job.path.is_file(), "expected a regular input file");
    let file = File::open(&job.path)?;
    let limit = u64::from(opts.max_mib) << 20;
    ensure!(
        file.metadata()?.len() <= limit,
        "input exceeds {} MiB",
        opts.max_mib
    );
    let mut bytes = Vec::with_capacity(file.metadata()?.len().min(limit) as usize);
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= limit, "input grew beyond size limit");
    let hash = hex::encode(Sha256::digest(&bytes));
    let (pdf, mut image) = if bytes.starts_with(b"%PDF-") {
        (Some(PdfForensicUnpacker::from_bytes(bytes)?), None)
    } else {
        let image = image_from_bytes(&bytes)?;
        drop(bytes);
        (None, Some(image))
    };
    let count = pdf.as_ref().map_or(1, PdfForensicUnpacker::page_count);
    ensure!(
        (1..=opts.max_pages as usize).contains(&count),
        "page count {count} outside 1..{}",
        opts.max_pages
    );
    let mut report = if opts.stream_only {
        None
    } else {
        Some(Report::new(&opts.output_dir, &job.id, &hash, opts)?)
    };
    emit(
        json!({"event":"start","id":job.id,"pages":count,"source_sha256":hash,
        "model":if opts.tiny { "PP-OCRv6_tiny" } else { "PP-OCRv6_small" },
        "formula_model":if engine.has_formula_model() { "pix2text-mfr-1.5" } else { "native_2d_only" }}),
    )?;
    let mut reviews = 0;
    // Memory-safe adaptive pixel budget: eliminates 24 MP oversized failures & 512 MiB OOMs
    let max_pixels: u64 = if opts.tiny { 10_000_000 } else { 16_000_000 };

    for page_index in 0..count {
        let t0 = if page_index == 0 {
            start
        } else {
            Instant::now()
        };

        let (page, evidence_rgb): (Page, Option<RgbImage>) = match &pdf {
            Some(doc) => {
                // Inspect forensic assets first: fast & lossless on clean born-digital PDFs
                let assets = doc.unpack_page(page_index).ok();
                if !opts.force_ocr {
                    if let Some(ref a) = assets {
                        if a.is_native_text_reliable() {
                            let page = recognize_native_pdf_page(
                                doc, a, engine, page_index, opts, &job.id, t0,
                            )
                            .with_context(|| format!("native extract page {}", page_index + 1))?;
                            let ev_img = if page.no_text_detected && report.is_some() {
                                doc.render_page_rgb_adaptive(page_index, 100.0, 4_000_000, 4096)
                                    .ok()
                                    .map(|(img, _)| img)
                            } else {
                                None
                            };
                            (page, ev_img)
                        } else {
                            // Scanned / MRC / CMap-poisoned PDF -> adaptive DPI visual OCR
                            let (rgb, eff_dpi) = doc
                                .render_page_rgb_adaptive(
                                    page_index,
                                    opts.dpi as f32,
                                    max_pixels,
                                    12_000,
                                )
                                .with_context(|| format!("render page {}", page_index + 1))?;
                            let page = recognize_visual_page(
                                engine,
                                &rgb,
                                eff_dpi,
                                &a.horizontal_rules,
                                &a.vertical_rules,
                                page_index,
                                opts,
                                &mut report,
                                &job.id,
                                t0,
                            )
                            .with_context(|| format!("recognize page {}", page_index + 1))?;
                            (page, Some(rgb))
                        }
                    } else {
                        let (rgb, eff_dpi) = doc
                            .render_page_rgb_adaptive(
                                page_index,
                                opts.dpi as f32,
                                max_pixels,
                                12_000,
                            )
                            .with_context(|| format!("render page {}", page_index + 1))?;
                        let page = recognize_visual_page(
                            engine,
                            &rgb,
                            eff_dpi,
                            &[],
                            &[],
                            page_index,
                            opts,
                            &mut report,
                            &job.id,
                            t0,
                        )
                        .with_context(|| format!("recognize page {}", page_index + 1))?;
                        (page, Some(rgb))
                    }
                } else {
                    let (rgb, eff_dpi) = doc
                        .render_page_rgb_adaptive(page_index, opts.dpi as f32, max_pixels, 12_000)
                        .with_context(|| format!("render page {}", page_index + 1))?;
                    let h_rules = assets
                        .as_ref()
                        .map(|a| a.horizontal_rules.as_slice())
                        .unwrap_or(&[]);
                    let v_rules = assets
                        .as_ref()
                        .map(|a| a.vertical_rules.as_slice())
                        .unwrap_or(&[]);
                    let page = recognize_visual_page(
                        engine,
                        &rgb,
                        eff_dpi,
                        h_rules,
                        v_rules,
                        page_index,
                        opts,
                        &mut report,
                        &job.id,
                        t0,
                    )
                    .with_context(|| format!("recognize page {}", page_index + 1))?;
                    (page, Some(rgb))
                }
            }
            None => {
                let rgb = image.take().context("missing image")?;
                let page = recognize_visual_page(
                    engine,
                    &rgb,
                    opts.dpi as f32,
                    &[],
                    &[],
                    page_index,
                    opts,
                    &mut report,
                    &job.id,
                    t0,
                )
                .with_context(|| format!("recognize page {}", page_index + 1))?;
                (page, Some(rgb))
            }
        };

        reviews += page.review_count;
        if let Some(writer) = &mut report {
            let fallback;
            let img_ref = match &evidence_rgb {
                Some(img) => img,
                None => {
                    fallback = RgbImage::from_pixel(1, 1, Rgb([255; 3]));
                    &fallback
                }
            };
            writer.page(&page, img_ref)?;
        }
        emit(Preview::Page {
            id: &job.id,
            page: &page,
        })?;
    }
    let output = report.map(|writer| writer.commit(reviews)).transpose()?;
    emit(
        json!({"event":"done","id":job.id,"pages":count,"review_count":reviews,
                "elapsed_ms":start.elapsed().as_millis(),"output_dir":output}),
    )?;
    Ok(reviews)
}

fn read_request(reader: &mut impl BufRead) -> io::Result<Option<Result<Job>>> {
    // Cap even a malformed or unterminated request. Drain its remainder before resuming.
    const LIMIT: u64 = 16384;
    let mut line = Vec::new();
    if reader.take(LIMIT + 1).read_until(b'\n', &mut line)? == 0 {
        return Ok(None);
    }
    if line.len() as u64 > LIMIT {
        if !line.ends_with(b"\n") {
            reader.skip_until(b'\n')?;
        }
        return Ok(Some(Err(anyhow::anyhow!("request exceeds 16 KiB"))));
    }
    Ok(Some(
        serde_json::from_slice(&line).context("expected JSON with id and path"),
    ))
}

fn enqueue(opts: &Options, sender: mpsc::SyncSender<Result<Job>>) -> Result<()> {
    let mut submitted = 0;
    let mut send = |job| -> Result<()> {
        sender
            .send(job)
            .map_err(|_| anyhow::anyhow!("workers stopped"))?;
        submitted += 1;
        Ok(())
    };
    if opts.stdin {
        let mut stdin = io::stdin().lock();
        while let Some(request) = read_request(&mut stdin)? {
            send(request)?;
        }
    } else {
        let submit = |path: PathBuf| -> Result<Job> {
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .context("invalid filename")?
                .to_owned();
            Ok(Job { id, path })
        };
        for path in &opts.inputs {
            if path.is_dir() {
                for entry in fs::read_dir(path)? {
                    let entry = entry?;
                    let file = entry.path();
                    if entry.file_type()?.is_file()
                        && file.extension().and_then(|s| s.to_str()).is_some_and(|s| {
                            matches!(
                                s.to_ascii_lowercase().as_str(),
                                "pdf" | "jpg" | "jpeg" | "png"
                            )
                        })
                    {
                        send(submit(file))?;
                    }
                }
            } else {
                send(submit(path.to_owned()))?;
            }
        }
    }
    ensure!(submitted > 0 || opts.stdin, "no supported inputs");
    Ok(())
}

pub fn run(opts: Options) -> Result<u8> {
    ensure!(
        (0.0..=1.0).contains(&opts.review_below),
        "--review-below must be 0..1"
    );
    ensure!(
        opts.threads >= opts.jobs,
        "--threads must be at least --jobs"
    );
    #[cfg(windows)]
    let _job = windows_limits::apply(&opts)?;
    let engines = if opts.isolate {
        (0..opts.jobs).map(|_| None).collect::<Vec<_>>()
    } else {
        PageOcr::load_workers_with_formula(
            &neural_tribunal::default_cache_dir(),
            (opts.threads / opts.jobs) as usize,
            opts.tiny,
            opts.jobs as usize,
            !opts.no_formula,
        )?
        .into_iter()
        .map(Some)
        .collect()
    };
    let (sender, receiver) = mpsc::sync_channel::<Result<Job>>(opts.jobs as usize);
    let inbox = Arc::new(Mutex::new(receiver));
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for mut engine in engines {
            let (inbox, opts) = (Arc::clone(&inbox), &opts);
            workers.push(scope.spawn(move || -> Result<(usize, usize)> {
                let mut slot = isolate::Slot::default();
                let (mut errors, mut reviews) = (0, 0);
                loop {
                    let request = inbox.lock().unwrap().recv();
                    let Ok(request) = request else { break };
                    let id = request.as_ref().ok().map(|job| job.id.clone());
                    let result = request.and_then(|job| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                            || match &mut engine {
                                Some(local) => process(&job, opts, local),
                                None => slot.process(&job, opts),
                            },
                        ))
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("document processing panicked")))
                    });
                    match result {
                        Ok(count) => reviews += count,
                        Err(error) => {
                            errors += 1;
                            emit(json!({"event":"error","id":id,"error":format!("{error:#}")}))?;
                        }
                    }
                }
                Ok((errors, reviews))
            }));
        }
        drop(inbox);
        let queued = enqueue(&opts, sender);
        let (mut errors, mut reviews) = (0, 0);
        for worker in workers {
            let Ok(result) = worker.join() else {
                bail!("worker panicked")
            };
            let (e, r) = result?;
            errors += e;
            reviews += r;
        }
        queued?;
        Ok(if errors > 0 {
            1
        } else if opts.fail_on_review && reviews > 0 {
            3
        } else {
            0
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_input_resumes_after_invalid_requests() {
        let mut s = vec![b'a'; 20000];
        s.extend_from_slice(b"\n{}\n{\"id\":\"x\",\"path\":\"in.pdf\"}\n");
        let mut reader = Cursor::new(s);
        assert!(read_request(&mut reader).unwrap().unwrap().is_err());
        assert!(read_request(&mut reader).unwrap().unwrap().is_err());
        assert_eq!(read_request(&mut reader).unwrap().unwrap().unwrap().id, "x");
        assert!(read_request(&mut reader).unwrap().is_none());
    }
    #[test]
    fn output_id_is_one_component() {
        for id in ["", "..", "../oops", "a/b", "a\\b", "D:x", "\n", "x."] {
            assert!(validate_id(id).is_err());
        }
        assert!(validate_id("档案 001").is_ok());
    }
}
