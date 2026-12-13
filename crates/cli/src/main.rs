mod ocr;
use anyhow::Result;
use bench_synth::{
    compute_cer, compute_formula_cdm, compute_hallucination_recall,
    compute_reading_order_similarity, compute_table_teds_tree, compute_text_edit_similarity,
    compute_wer, generate_full_testbed, GroundTruthDocument, OmniDocBenchScore,
};
use clap::{Parser, Subcommand};
use doc_ir::{
    AuditStatus, BBoxNorm, ExtractionPath, ForensicDocument, ForensicSpan, PageAuditSummary,
    PdfSpecies, SpanContent,
};
use glyph_archaeology::{gray_to_rgb, run_cross_page_lucky_imaging, ArchaeologyReport};
use image::{Rgb, RgbImage};
use neural_tribunal::{crop_rgb, NeuralTribunal};
use pdf_forensics::{ForensicPageAssets, PdfForensicUnpacker};
use render_verifier::RenderVerifier;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;
use vision_phys::{
    compute_foreground_iou, compute_psnr, detect_reading_order_lines, extract_table_skeleton,
    synthesize_physical_views, PhysicalViewSet,
};

#[derive(Parser, Debug)]
#[command(
    name = "forensic-pdf",
    version,
    about = "Local document OCR and experimental PDF forensics"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Offline multilingual PDF/image OCR. Streams start/page/done/error JSON events
    Ocr(ocr::Options),
    /// Verify the offline cache and exercise both PP-OCRv6 networks
    Doctor {
        #[arg(long)]
        tiny: bool,
    },
    /// Download and verify pinned PP-OCRv6 Small, ONNX Runtime, and optional formula weights
    Setup {
        /// Install the lower-cost Tiny model pair instead of Small
        #[arg(long)]
        tiny: bool,
        /// Also download and verify Pix2Text-MFR-1.5 ONNX for visual LaTeX formula recognition
        #[arg(long)]
        formula: bool,
        /// Also provision the English experimental dual-model pipeline
        #[arg(long)]
        legacy: bool,
    },
    /// Generate ten synthetic PDF regression cases
    Synth {
        #[arg(long, default_value = "testbed")]
        output_dir: PathBuf,
    },
    /// Experimental English dual-model forensic analysis (requires setup --legacy)
    Analyze {
        /// Input PDF path
        pdf: PathBuf,
        #[arg(long, default_value = "artifacts/analysis")]
        output_dir: PathBuf,
    },
    /// Synthetic ablation using ground-truth boxes (requires setup --legacy)
    Benchmark {
        #[arg(long, default_value = "testbed")]
        testbed_dir: PathBuf,
        #[arg(long, default_value = "artifacts/benchmark")]
        output_dir: PathBuf,
        /// Recompute all cases even if per-case checkpoint files already exist
        #[arg(long, default_value_t = false)]
        force: bool,
    },
}

/// Signal-driven continuous page feature profile derived purely from physical container
/// observables (replaces hardcoded species dispatch branches).
#[derive(Debug, Clone, Copy)]
struct PageSignalProfile {
    /// True if lossless 1-bit foreground text mask was extracted directly from MRC XObject layers
    has_mrc_foreground_mask: bool,
    /// True if page lacks embedded raster scan images and carries poisoned CMap or vector outlines
    requires_high_dpi_vector_raster: bool,
    /// Continuous CMap poisoning score in [0, 1]
    cmap_poison_score: f32,
}

impl PageSignalProfile {
    fn from_assets(assets: &ForensicPageAssets) -> Self {
        let has_mrc_foreground_mask = !assets.mrc_foreground_masks.is_empty();
        let requires_high_dpi_vector_raster = assets.raw_raster_images.is_empty()
            && !has_mrc_foreground_mask
            && (assets.cmap_poison_score > 0.35
                || !assets.text_line_regions.is_empty()
                || assets.vector_glyphs.len() > 4);
        Self {
            has_mrc_foreground_mask,
            requires_high_dpi_vector_raster,
            cmap_poison_score: assets.cmap_poison_score,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseAblationMetrics {
    pub case_id: String,
    pub description: String,
    pub pdf_file: String,
    pub num_pages: usize,
    pub expected_species: PdfSpecies,
    pub detected_species: PdfSpecies,
    pub species_matched: bool,
    pub baseline_single_a_cer: f64,
    pub baseline_single_a_wer: f64,
    pub baseline_single_b_cer: f64,
    pub baseline_single_b_wer: f64,
    pub tribunal_multiview_cer: f64,
    pub tribunal_multiview_wer: f64,
    pub full_engine_cer: f64,
    pub full_engine_wer: f64,
    /// Synthetic Text Edit Similarity `(1 - NormEdit) * 100`
    pub text_edit_similarity: f64,
    /// Legacy 0..1 TEDS kept for backward compatibility (equals table_teds / 100)
    pub teds: Option<f64>,
    /// Synthetic Zhang-Shasha Table TEDS (0..100)
    pub table_teds: Option<f64>,
    /// Synthetic Structure-Only Table TEDS-S (0..100)
    pub table_teds_structure: Option<f64>,
    /// Synthetic Formula token F1 (0..100)
    pub formula_cdm: Option<f64>,
    /// Autonomous Recursive XY-Cut Reading Order Sequence Similarity (0..100)
    pub reading_order_similarity: f64,
    /// Recovered physical skew angle (degrees) and curl amplitude (px) from Radon + Hooke-Jeeves
    pub recovered_skew_deg: f32,
    pub recovered_curl_px: f32,
    /// Continuous Beer-Lambert chromatic stain energy detected on page 0
    pub chromatic_stain_energy: f32,
    pub hallucination_intercept_recall: Option<f64>,
    pub raw_psnr_db: Option<f64>,
    pub enhanced_psnr_db: Option<f64>,
    pub lucky_imaging_report: Option<ArchaeologyReport>,
    pub cross_page_stitch_count: usize,
    pub total_spans: usize,
    pub verified_spans: usize,
    pub corrected_spans: usize,
    pub needs_human_review_spans: usize,
    pub mean_consensus_entropy: f32,
    pub mean_render_residual: f32,
    pub elapsed_ms: u64,
    pub audit_json_path: String,
    pub markdown_path: String,
    pub visual_artifacts: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSuiteReport {
    pub evaluation_protocol: String,
    pub engine_version: String,
    pub runtime_backend: String,
    pub model_a: String,
    pub model_b: String,
    pub cases: Vec<CaseAblationMetrics>,
    pub summary: SuiteSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteSummary {
    pub total_cases: usize,
    pub species_accuracy: f64,
    pub mean_baseline_a_cer: f64,
    pub mean_baseline_b_cer: f64,
    pub mean_tribunal_cer: f64,
    pub mean_full_engine_cer: f64,
    pub mean_full_engine_wer: f64,
    pub case06_table_teds: f64,
    pub case07_hallucination_intercept_recall: f64,
    /// Synthetic Composite Evaluation Score
    pub omnidoc_v16: OmniDocBenchScore,
    pub total_elapsed_ms: u64,
}

fn main() -> Result<std::process::ExitCode> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Ocr(options) => return ocr::run(options).map(std::process::ExitCode::from),
        Commands::Doctor { tiny } => {
            let root = neural_tribunal::default_cache_dir();
            let mut ocr = neural_tribunal::ppocr_v6::PageOcr::load(&root, 2, tiny)?;
            let white = RgbImage::from_pixel(320, 48, Rgb([255; 3]));
            ocr.detect(&white)?;
            ocr.recognize(&white)?;
            let formula_status = if ocr.has_formula_model() {
                "Pix2Text-MFR-1.5 formula ONNX enabled"
            } else {
                "formula ONNX not installed (run `forensic-pdf setup --formula`)"
            };
            println!(
                "OK: PP-OCRv6 {} detector + recognizer, {}, ORT 1.31 CPU, {}",
                if tiny { "Tiny" } else { "Small" },
                formula_status,
                root.display()
            );
        }
        Commands::Setup {
            tiny,
            formula,
            legacy,
        } => {
            let root = neural_tribunal::default_cache_dir();
            neural_tribunal::weights::setup_with_formula(&root, tiny, legacy, formula)?;
            println!("Verified model files in {}", root.display());
        }
        Commands::Synth { output_dir } => {
            let docs = generate_full_testbed(&output_dir)?;
            println!(
                "Generated {} synthetic PDF cases in {}",
                docs.len(),
                output_dir.display()
            );
        }
        Commands::Analyze { pdf, output_dir } => {
            let mut tribunal = NeuralTribunal::load_default()?;
            let verifier = RenderVerifier::try_new()?;
            let doc = analyze_pdf_document(&pdf, &output_dir, &mut tribunal, &verifier, None)?;
            println!(
                "Analyzed {} ({} pages, {} spans, {} stitch edges) -> {}",
                pdf.display(),
                doc.pages.len(),
                doc.spans.len(),
                doc.stitch_edges.len(),
                output_dir.display()
            );
        }
        Commands::Benchmark {
            testbed_dir,
            output_dir,
            force,
        } => {
            run_full_benchmark(&testbed_dir, &output_dir, force)?;
        }
    }
    Ok(std::process::ExitCode::SUCCESS)
}

/// Analyze an arbitrary PDF document end-to-end using continuous physical signals, Recursive XY-Cut
/// reading order, Beer-Lambert SVD unmixing, ROVER lattice fusion, and closed-loop verification.
fn analyze_pdf_document(
    pdf_path: &Path,
    out_dir: &Path,
    tribunal: &mut NeuralTribunal,
    verifier: &RenderVerifier,
    case_prefix: Option<&str>,
) -> Result<ForensicDocument> {
    std::fs::create_dir_all(out_dir)?;
    let crops_dir = out_dir.join("crops");
    std::fs::create_dir_all(&crops_dir)?;

    let unpacker = PdfForensicUnpacker::from_file(pdf_path)?;
    let num_pages = unpacker.page_count();
    let doc_id = case_prefix
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            pdf_path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "document".to_string())
        });

    let mut doc = ForensicDocument::new(&doc_id, pdf_path.to_string_lossy().to_string());

    let mut page_assets = Vec::with_capacity(num_pages);
    for p in 0..num_pages {
        page_assets.push(unpacker.unpack_page(p)?);
    }

    // Continuous multi-page raster signal check for Cross-Page Lucky Imaging
    let is_multipage_raster = num_pages >= 2
        && page_assets
            .iter()
            .all(|a| !a.raw_raster_images.is_empty() && a.mrc_foreground_masks.is_empty());

    let lucky_pages: Option<Vec<RgbImage>> = if is_multipage_raster {
        let grays: Vec<image::GrayImage> = page_assets
            .iter()
            .map(|a| image::DynamicImage::ImageRgb8(a.raw_raster_images[0].clone()).to_luma8())
            .collect();
        let arch = run_cross_page_lucky_imaging(&grays);
        Some(arch.enhanced_pages.iter().map(gray_to_rgb).collect())
    } else {
        None
    };

    for (page_idx, assets) in page_assets.iter().enumerate() {
        let t0 = Instant::now();
        let signal = PageSignalProfile::from_assets(assets);
        let mut page_spans: Vec<ForensicSpan> = Vec::new();
        let mut view_paths: HashMap<String, String> = HashMap::new();

        // Signal-driven optical substrate selection
        let (base_rgb, views, default_path): (RgbImage, PhysicalViewSet, ExtractionPath) =
            if signal.has_mrc_foreground_mask {
                let mask_rgb = gray_to_rgb(&assets.mrc_foreground_masks[0]);
                let v = synthesize_physical_views(&mask_rgb);
                (mask_rgb, v, ExtractionPath::MrcMaskDirect)
            } else if signal.requires_high_dpi_vector_raster {
                let rendered = unpacker.render_page_rgb(page_idx, 200.0)?;
                let v = synthesize_physical_views(&rendered);
                let path = if signal.cmap_poison_score > 0.5 {
                    ExtractionPath::PoisonedCmapVisualRecovery
                } else {
                    ExtractionPath::VectorOutlineHighResRaster
                };
                (rendered, v, path)
            } else {
                let raw = if let Some(ref lp) = lucky_pages {
                    lp[page_idx].clone()
                } else if !assets.raw_raster_images.is_empty() {
                    assets.raw_raster_images[0].clone()
                } else {
                    unpacker.render_page_rgb(page_idx, 200.0)?
                };
                let v = synthesize_physical_views(&raw);
                let path = if lucky_pages.is_some() {
                    ExtractionPath::LuckyImagingPrototype
                } else {
                    ExtractionPath::DualTribunalConsensus
                };
                (raw, v, path)
            };

        if page_idx == 0 {
            let p_raw = format!("{}_p0_raw.png", doc_id);
            let p_destamp = format!("{}_p0_destamp.png", doc_id);
            let p_illum = format!("{}_p0_illum_norm.png", doc_id);
            base_rgb.save(out_dir.join(&p_raw))?;
            views.view_destamp.save(out_dir.join(&p_destamp))?;
            views.view_illum_norm.save(out_dir.join(&p_illum))?;
            view_paths.insert("view_raw".into(), p_raw);
            view_paths.insert("view_destamp".into(), p_destamp);
            view_paths.insert("view_illum_norm".into(), p_illum);
        }

        let mut page_heatmap = RgbImage::from_pixel(
            views.view_destamp.width(),
            views.view_destamp.height(),
            Rgb([250, 250, 248]),
        );

        // 1. Unified Ruled + Academic Three-Line Booktabs physical table skeleton solver
        let tables = extract_table_skeleton(&views.view_destamp);
        let mut table_boxes: Vec<BBoxNorm> = Vec::new();
        for (tid, grid) in tables.iter().enumerate() {
            table_boxes.push(grid.bbox_norm);
            for cell in &grid.cells {
                let sid = format!("{}_p{}_t{}_r{}_c{}", doc_id, page_idx, tid, cell.row, cell.col);
                let inset = cell.bbox_norm;
                let verdict = tribunal.adjudicate(&views, inset, true, true)?;
                let mut outcome = verifier.verify_and_refine_span(
                    tribunal, &views, page_idx, &sid, inset, &verdict, false,
                )?;
                paste_heatmap(&mut page_heatmap, &outcome.residual.heatmap, inset);
                let txt = outcome.span.content.as_plain_text();
                outcome.span.content = SpanContent::TableCell {
                    table_id: tid,
                    row: cell.row,
                    col: cell.col,
                    rowspan: cell.rowspan,
                    colspan: cell.colspan,
                    text: txt,
                };
                page_spans.push(outcome.span);
            }
        }

        // 2. Recursive XY-Cut multi-column reading order segmentation
        let detected_lines = detect_reading_order_lines(&views.view_destamp, &table_boxes);
        let line_items: Vec<(BBoxNorm, bool)> = if signal.requires_high_dpi_vector_raster
            && !assets.text_line_regions.is_empty()
        {
            assets
                .text_line_regions
                .iter()
                .map(|&b| (b, false))
                .collect()
        } else {
            detected_lines
                .into_iter()
                .map(|l| (l.bbox_norm, l.math_structure_score >= 0.45))
                .collect()
        };

        for (li, (bbox, is_math_hint)) in line_items.into_iter().enumerate() {
            if table_boxes.iter().any(|tb| {
                bbox.iou(tb) > 0.05
                    || (bbox.y0 >= tb.y0 - 0.005
                        && bbox.y1 <= tb.y1 + 0.005
                        && bbox.x0 >= tb.x0 - 0.01
                        && bbox.x1 <= tb.x1 + 0.01)
            }) {
                continue;
            }
            let sid = format!("{}_p{}_line{}", doc_id, page_idx, li);
            let (verdict, hi_crop) = if signal.requires_high_dpi_vector_raster {
                let hi = unpacker.render_region_high_dpi(page_idx, bbox, 600.0)?;
                let mut v = tribunal.adjudicate_direct_crop(&hi)?;
                v.extraction_path = default_path.clone();
                (v, Some(hi))
            } else {
                let mut v = tribunal.adjudicate(&views, bbox, true, true)?;
                if default_path != ExtractionPath::DualTribunalConsensus {
                    v.extraction_path = default_path.clone();
                }
                (v, None)
            };

            let mut outcome = verifier.verify_and_refine_span_with_crop(
                tribunal,
                &views,
                hi_crop.as_ref(),
                page_idx,
                &sid,
                bbox,
                &verdict,
                is_math_hint,
            )?;
            paste_heatmap(&mut page_heatmap, &outcome.residual.heatmap, bbox);

            if outcome.span.audit_status == AuditStatus::NeedsHumanReview
                || matches!(outcome.span.content, SpanContent::Unreadable { .. })
            {
                let crop_rel = format!("crops/{}.png", sid);
                let crop_img = crop_rgb(&views.view_destamp, bbox);
                crop_img.save(out_dir.join(&crop_rel))?;
                outcome.span.evidence_crop_path = Some(crop_rel.clone());
                if let SpanContent::Unreadable {
                    ref mut crop_artifact_path,
                    ..
                } = outcome.span.content
                {
                    *crop_artifact_path = Some(crop_rel);
                }
            }

            page_spans.push(outcome.span);
        }

        let heatmap_path = if page_idx == 0 {
            let p_hm = format!("{}_p0_residual_heatmap.png", doc_id);
            page_heatmap.save(out_dir.join(&p_hm))?;
            Some(p_hm)
        } else {
            None
        };

        let verified_spans = page_spans
            .iter()
            .filter(|s| {
                matches!(
                    s.audit_status,
                    AuditStatus::Verified
                        | AuditStatus::ConsensusAccepted
                        | AuditStatus::CorrectedByResidualLoop
                )
            })
            .count();
        let needs_review_spans = page_spans
            .iter()
            .filter(|s| s.audit_status == AuditStatus::NeedsHumanReview)
            .count();
        let mean_h = if page_spans.is_empty() {
            0.0
        } else {
            page_spans.iter().map(|s| s.consensus_entropy).sum::<f32>() / page_spans.len() as f32
        };
        let mean_r = if page_spans.is_empty() {
            0.0
        } else {
            page_spans.iter().map(|s| s.render_residual_score).sum::<f32>() / page_spans.len() as f32
        };

        doc.pages.push(PageAuditSummary {
            page_index: page_idx,
            species: assets.species,
            width_px: views.view_destamp.width(),
            height_px: views.view_destamp.height(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            verified_spans,
            needs_review_spans,
            mean_consensus_entropy: mean_h,
            mean_render_residual: mean_r,
            physical_view_paths: view_paths,
            residual_heatmap_path: heatmap_path,
        });
        doc.spans.extend(page_spans);
    }

    doc.build_stitch_graph();

    std::fs::write(out_dir.join(format!("{}_audit.json", doc_id)), doc.to_audit_json()?)?;
    std::fs::write(out_dir.join(format!("{}.md", doc_id)), doc.to_markdown())?;
    std::fs::write(out_dir.join(format!("{}_report.html", doc_id)), doc.to_audit_html())?;

    Ok(doc)
}

/// Measure autonomous Recursive XY-Cut reading order accuracy on a page by matching detected
/// reading-order line boxes to Ground Truth region IDs via maximum bounding-box overlap.
fn evaluate_page_reading_order(
    clean_view: &RgbImage,
    gt: &GroundTruthDocument,
    page_idx: usize,
) -> f64 {
    let page_gt_regions: Vec<&bench_synth::GroundTruthRegion> = gt
        .regions
        .iter()
        .filter(|r| r.page_index == page_idx && !r.is_unreadable)
        .collect();
    if page_gt_regions.len() <= 1 {
        return 100.0;
    }

    // Exclude table regions on this page when ordering non-table text/formula blocks
    let table_boxes: Vec<BBoxNorm> = gt
        .tables
        .iter()
        .filter(|t| t.page_index == page_idx)
        .filter_map(|t| {
            let mut x0 = 1.0f32;
            let mut y0 = 1.0f32;
            let mut x1 = 0.0f32;
            let mut y1 = 0.0f32;
            for c in &t.cells {
                x0 = x0.min(c.bbox_norm.x0);
                y0 = y0.min(c.bbox_norm.y0);
                x1 = x1.max(c.bbox_norm.x1);
                y1 = y1.max(c.bbox_norm.y1);
            }
            if x1 > x0 && y1 > y0 {
                Some(BBoxNorm::new(x0 - 0.01, y0 - 0.01, x1 + 0.01, y1 + 0.01))
            } else {
                None
            }
        })
        .collect();

    let detected = detect_reading_order_lines(clean_view, &table_boxes);
    let gt_ids: Vec<String> = page_gt_regions.iter().map(|r| r.id.clone()).collect();

    let mut pred_ids: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for line in &detected {
        let mut best_id: Option<String> = None;
        let mut best_overlap = 0.0f32;
        for r in &page_gt_regions {
            let inter_x = (line.bbox_norm.x1.min(r.bbox_norm.x1)
                - line.bbox_norm.x0.max(r.bbox_norm.x0))
            .max(0.0);
            let inter_y = (line.bbox_norm.y1.min(r.bbox_norm.y1)
                - line.bbox_norm.y0.max(r.bbox_norm.y0))
            .max(0.0);
            let inter_area = inter_x * inter_y;
            let line_area =
                ((line.bbox_norm.x1 - line.bbox_norm.x0) * (line.bbox_norm.y1 - line.bbox_norm.y0))
                    .max(1e-6);
            let gt_area =
                ((r.bbox_norm.x1 - r.bbox_norm.x0) * (r.bbox_norm.y1 - r.bbox_norm.y0)).max(1e-6);
            let overlap = inter_area / line_area.min(gt_area);
            if overlap > best_overlap && overlap >= 0.20 {
                best_overlap = overlap;
                best_id = Some(r.id.clone());
            }
        }
        if let Some(id) = best_id {
            if seen.insert(id.clone()) {
                pred_ids.push(id);
            }
        }
    }

    compute_reading_order_similarity(&gt_ids, &pred_ids)
}

/// Run the full 10-case Synthetic ablation benchmark suite against Ground Truth manifest.
fn run_full_benchmark(testbed_dir: &Path, output_dir: &Path, force: bool) -> Result<()> {
    let suite_t0 = Instant::now();
    std::fs::create_dir_all(output_dir)?;
    let crops_dir = output_dir.join("crops");
    std::fs::create_dir_all(&crops_dir)?;

    if force || !testbed_dir.join("ground_truth_manifest.json").exists() {
        generate_full_testbed(testbed_dir)?;
    }
    let manifest_raw = std::fs::read_to_string(testbed_dir.join("ground_truth_manifest.json"))?;
    let gt_docs: Vec<GroundTruthDocument> = serde_json::from_str(&manifest_raw)?;

    let mut tribunal = NeuralTribunal::load_default()?;
    let verifier = RenderVerifier::try_new()?;

    let mut case_metrics = Vec::new();

    for gt in &gt_docs {
        // The manifest is generated locally, but IDs are also used in output filenames.
        ocr::validate_id(&gt.case_id)?;
        for region in &gt.regions {
            ocr::validate_id(&region.id)?;
        }
        let checkpoint_path = output_dir.join(format!("{}_metrics.json", gt.case_id));
        if !force && checkpoint_path.exists() {
            if let Ok(raw) = std::fs::read_to_string(&checkpoint_path) {
                if let Ok(cached) = serde_json::from_str::<CaseAblationMetrics>(&raw) {
                    println!(
                        "[{}] (cached) TextSim={:.2}% | TEDS={:?} | FormulaTokenF1={:?} | RO={:.2}%",
                        cached.case_id,
                        cached.text_edit_similarity,
                        cached.table_teds,
                        cached.formula_cdm,
                        cached.reading_order_similarity
                    );
                    case_metrics.push(cached);
                    continue;
                }
            }
        }

        let t0 = Instant::now();
        let pdf_path = if Path::new(&gt.pdf_path).is_file() {
            PathBuf::from(&gt.pdf_path)
        } else {
            testbed_dir.join(&gt.pdf_path)
        };
        let unpacker = PdfForensicUnpacker::from_file(&pdf_path)?;
        let num_pages = unpacker.page_count();
        anyhow::ensure!(num_pages > 0, "empty PDF");

        let mut page_assets = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            page_assets.push(unpacker.unpack_page(p)?);
        }
        let detected_species = page_assets[0].species;

        let is_multipage_raster = num_pages >= 2
            && page_assets
                .iter()
                .all(|a| !a.raw_raster_images.is_empty() && a.mrc_foreground_masks.is_empty());

        let mut lucky_report: Option<ArchaeologyReport> = None;
        let mut lucky_pages_rgb: Option<Vec<RgbImage>> = None;
        let mut raw_psnr_db: Option<f64> = None;
        let mut enhanced_psnr_db: Option<f64> = None;
        let mut visual_artifacts: HashMap<String, String> = HashMap::new();

        if is_multipage_raster {
            let grays: Vec<image::GrayImage> = page_assets
                .iter()
                .map(|a| image::DynamicImage::ImageRgb8(a.raw_raster_images[0].clone()).to_luma8())
                .collect();
            let arch = run_cross_page_lucky_imaging(&grays);
            let enhanced: Vec<RgbImage> = arch.enhanced_pages.iter().map(gray_to_rgb).collect();
            if let Some(gt_png) = gt.clean_reference_images.first() {
                let p = if Path::new(gt_png).is_file() {
                    PathBuf::from(gt_png)
                } else {
                    testbed_dir.join(gt_png)
                };
                if let Ok(clean) = image::open(&p) {
                    let clean_rgb = clean.to_rgb8();
                    raw_psnr_db =
                        Some(compute_psnr(&clean_rgb, &page_assets[0].raw_raster_images[0]));
                    enhanced_psnr_db = Some(compute_psnr(&clean_rgb, &enhanced[0]));
                }
            }
            let p_raw = format!("{}_p0_raw.png", gt.case_id);
            let p_lucky = format!("{}_p0_lucky.png", gt.case_id);
            page_assets[0].raw_raster_images[0].save(output_dir.join(&p_raw))?;
            enhanced[0].save(output_dir.join(&p_lucky))?;
            visual_artifacts.insert("raw_scan".into(), p_raw);
            visual_artifacts.insert("lucky_imaging".into(), p_lucky);
            lucky_report = Some(arch.report);
            lucky_pages_rgb = Some(enhanced);
        }

        // Prepare per-page raw & signal-driven PhysicalViewSets
        let mut raw_page_images: Vec<RgbImage> = Vec::with_capacity(num_pages);
        let mut page_views: Vec<PhysicalViewSet> = Vec::with_capacity(num_pages);
        let mut page_signals: Vec<PageSignalProfile> = Vec::with_capacity(num_pages);

        for p in 0..num_pages {
            let sig = PageSignalProfile::from_assets(&page_assets[p]);
            let raw_img = if !page_assets[p].raw_raster_images.is_empty() {
                page_assets[p].raw_raster_images[0].clone()
            } else {
                unpacker.render_page_rgb(p, 150.0)?
            };
            let enh_base = if sig.has_mrc_foreground_mask {
                gray_to_rgb(&page_assets[p].mrc_foreground_masks[0])
            } else if let Some(ref lp) = lucky_pages_rgb {
                lp[p].clone()
            } else {
                raw_img.clone()
            };
            let v = synthesize_physical_views(&enh_base);
            raw_page_images.push(raw_img);
            page_views.push(v);
            page_signals.push(sig);
        }

        if raw_psnr_db.is_none() {
            if let Some(gt_png) = gt.clean_reference_images.first() {
                let p = if Path::new(gt_png).is_file() {
                    PathBuf::from(gt_png)
                } else {
                    testbed_dir.join(gt_png)
                };
                if let Ok(clean) = image::open(&p) {
                    let clean_rgb = clean.to_rgb8();
                    let raw_ref = if page_signals[0].has_mrc_foreground_mask {
                        unpacker.render_page_rgb(0, 120.0)?
                    } else {
                        raw_page_images[0].clone()
                    };
                    if raw_ref.dimensions() == clean_rgb.dimensions() {
                        raw_psnr_db = Some(compute_psnr(&clean_rgb, &raw_ref));
                    }
                    if page_views[0].view_destamp.dimensions() == clean_rgb.dimensions() {
                        enhanced_psnr_db =
                            Some(compute_psnr(&clean_rgb, &page_views[0].view_destamp));
                    } else if page_signals[0].has_mrc_foreground_mask {
                        let m_rgb = gray_to_rgb(&page_assets[0].mrc_foreground_masks[0]);
                        if m_rgb.dimensions() == clean_rgb.dimensions() {
                            let iou = compute_foreground_iou(&clean_rgb, &m_rgb, 150);
                            enhanced_psnr_db = Some(compute_psnr(&clean_rgb, &m_rgb));
                            println!("  [{}] MRC 1-bit Mask IoU={:.4}", gt.case_id, iou);
                        }
                    }
                }
            }
        }

        if !visual_artifacts.contains_key("raw_scan") {
            let p_raw = format!("{}_p0_raw.png", gt.case_id);
            let raw_export = if page_signals[0].has_mrc_foreground_mask {
                unpacker.render_page_rgb(0, 120.0)?
            } else {
                raw_page_images[0].clone()
            };
            raw_export.save(output_dir.join(&p_raw))?;
            visual_artifacts.insert("raw_scan".into(), p_raw);
        }
        let p_destamp = format!("{}_p0_destamp.png", gt.case_id);
        let p_illum = format!("{}_p0_illum_norm.png", gt.case_id);
        page_views[0].view_destamp.save(output_dir.join(&p_destamp))?;
        page_views[0].view_illum_norm.save(output_dir.join(&p_illum))?;
        visual_artifacts.insert("view_destamp".into(), p_destamp);
        visual_artifacts.insert("view_illum_norm".into(), p_illum);

        let mut page0_heatmap = RgbImage::from_pixel(
            page_views[0].view_destamp.width(),
            page_views[0].view_destamp.height(),
            Rgb([250, 250, 248]),
        );

        let mut doc = ForensicDocument::new(&gt.case_id, gt.pdf_path.clone());

        let mut gt_ref_str = String::new();
        let mut base_a_str = String::new();
        let mut base_b_str = String::new();
        let mut trib_str = String::new();
        let mut full_str = String::new();

        // Separate Synthetic text & formula accumulators
        let mut gt_text_only = String::new();
        let mut pred_text_only = String::new();
        let mut formula_cdm_scores: Vec<f64> = Vec::new();

        for r in &gt.regions {
            let p_idx = r.page_index.min(num_pages - 1);
            let sig = page_signals[p_idx];
            let raw_crop = crop_rgb(&raw_page_images[p_idx], r.bbox_norm);

            let base_a_text = if sig.requires_high_dpi_vector_raster {
                page_assets[p_idx].naive_extracted_text.clone()
            } else {
                tribunal.recognize_single_model_a(&raw_crop)?.text
            };
            let base_b_text = tribunal.recognize_single_model_b(&raw_crop)?.text;

            // Stage 2: Signal-driven optical recovery + Dual-Model ROVER Tribunal
            let (verdict, hi_crop) = if sig.requires_high_dpi_vector_raster {
                let hi = unpacker.render_region_high_dpi(p_idx, r.bbox_norm, 600.0)?;
                let mut v = tribunal.adjudicate_direct_crop(&hi)?;
                v.extraction_path = if sig.cmap_poison_score > 0.5 {
                    ExtractionPath::PoisonedCmapVisualRecovery
                } else {
                    ExtractionPath::VectorOutlineHighResRaster
                };
                (v, Some(hi))
            } else {
                let mut v = tribunal.adjudicate(&page_views[p_idx], r.bbox_norm, true, true)?;
                if sig.has_mrc_foreground_mask {
                    v.extraction_path = ExtractionPath::MrcMaskDirect;
                } else if lucky_pages_rgb.is_some() {
                    v.extraction_path = ExtractionPath::LuckyImagingPrototype;
                }
                (v, None)
            };

            // Stage 3: Joint Visual-Neural Energy Verification at native evidence DPI (600 DPI for vectors!)
            let mut outcome = verifier.verify_and_refine_span_with_crop(
                &mut tribunal,
                &page_views[p_idx],
                hi_crop.as_ref(),
                p_idx,
                &r.id,
                r.bbox_norm,
                &verdict,
                r.is_math,
            )?;

            if p_idx == 0 {
                paste_heatmap(&mut page0_heatmap, &outcome.residual.heatmap, r.bbox_norm);
            }

            if outcome.span.audit_status == AuditStatus::NeedsHumanReview
                || matches!(outcome.span.content, SpanContent::Unreadable { .. })
            {
                let crop_rel = format!("crops/{}_{}.png", gt.case_id, r.id);
                let crop_img = crop_rgb(&page_views[p_idx].view_destamp, r.bbox_norm);
                crop_img.save(output_dir.join(&crop_rel))?;
                outcome.span.evidence_crop_path = Some(crop_rel.clone());
                if let SpanContent::Unreadable {
                    ref mut crop_artifact_path,
                    ..
                } = outcome.span.content
                {
                    *crop_artifact_path = Some(crop_rel.clone());
                }
                visual_artifacts.insert(format!("evidence_{}", r.id), crop_rel);
            }

            if !r.is_unreadable {
                let eval_text = match &outcome.span.content {
                    SpanContent::Text(s) => s.clone(),
                    SpanContent::LatexMath(m) => m.clone(),
                    SpanContent::TableCell { text, .. } => text.clone(),
                    SpanContent::Unreadable { .. } => String::new(),
                };

                gt_ref_str.push_str(&r.text);
                gt_ref_str.push(' ');
                base_a_str.push_str(&base_a_text);
                base_a_str.push(' ');
                base_b_str.push_str(&base_b_text);
                base_b_str.push(' ');
                trib_str.push_str(&verdict.text);
                trib_str.push(' ');
                full_str.push_str(&eval_text);
                full_str.push(' ');

                if r.is_math {
                    let cdm = compute_formula_cdm(&r.text, &eval_text);
                    formula_cdm_scores.push(cdm);
                    if cdm < 99.0 {
                        println!(
                            "    [Formula {}] CDM={:.2}% | GT=\"{}\" | Pred=\"{}\"",
                            r.id, cdm, r.text, eval_text
                        );
                    }
                } else {
                    gt_text_only.push_str(&r.text);
                    gt_text_only.push(' ');
                    pred_text_only.push_str(&eval_text);
                    pred_text_only.push(' ');
                }
            }

            doc.spans.push(outcome.span);
        }

        // Evaluate autonomous Recursive XY-Cut reading order across all pages
        let mut page_ro_scores = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            page_ro_scores.push(evaluate_page_reading_order(
                &page_views[p].view_destamp,
                gt,
                p,
            ));
        }
        let reading_order_similarity =
            page_ro_scores.iter().sum::<f64>() / page_ro_scores.len().max(1) as f64;

        // Unified Ruled + Booktabs Three-Line Table Skeleton + exact Zhang-Shasha TEDS & TEDS-S
        let mut table_teds: Option<f64> = None;
        let mut table_teds_structure: Option<f64> = None;
        if let Some(gt_table) = gt.tables.first() {
            let grids = extract_table_skeleton(&page_views[0].view_destamp);
            if let Some(grid) = grids.first() {
                let mut pred_cells = Vec::new();
                for cell in &grid.cells {
                    let inset = cell.bbox_norm;
                    let sid = format!("{}_t0_r{}_c{}", gt.case_id, cell.row, cell.col);
                    let verdict = tribunal.adjudicate(&page_views[0], inset, true, true)?;
                    let mut outcome = verifier.verify_and_refine_span(
                        &mut tribunal,
                        &page_views[0],
                        0,
                        &sid,
                        inset,
                        &verdict,
                        false,
                    )?;
                    paste_heatmap(&mut page0_heatmap, &outcome.residual.heatmap, inset);
                    let cell_text = outcome.span.content.as_plain_text();
                    pred_cells.push((
                        cell.row,
                        cell.col,
                        cell.rowspan,
                        cell.colspan,
                        cell_text.clone(),
                    ));
                    outcome.span.content = SpanContent::TableCell {
                        table_id: 0,
                        row: cell.row,
                        col: cell.col,
                        rowspan: cell.rowspan,
                        colspan: cell.colspan,
                        text: cell_text,
                    };
                    doc.spans.push(outcome.span);
                }
                let (teds_pct, teds_s_pct) = compute_table_teds_tree(gt_table, &pred_cells);
                table_teds = Some(teds_pct);
                table_teds_structure = Some(teds_s_pct);
            } else {
                table_teds = Some(0.0);
                table_teds_structure = Some(0.0);
            }
        }

        let p_hm = format!("{}_p0_residual_heatmap.png", gt.case_id);
        page0_heatmap.save(output_dir.join(&p_hm))?;
        visual_artifacts.insert("residual_heatmap".into(), p_hm.clone());

        let elapsed_ms = t0.elapsed().as_millis() as u64;
        for p in 0..num_pages {
            let p_spans: Vec<&ForensicSpan> =
                doc.spans.iter().filter(|s| s.page_index == p).collect();
            let v_cnt = p_spans
                .iter()
                .filter(|s| s.audit_status != AuditStatus::NeedsHumanReview)
                .count();
            let nr_cnt = p_spans
                .iter()
                .filter(|s| s.audit_status == AuditStatus::NeedsHumanReview)
                .count();
            let mh = if p_spans.is_empty() {
                0.0
            } else {
                p_spans.iter().map(|s| s.consensus_entropy).sum::<f32>() / p_spans.len() as f32
            };
            let mr = if p_spans.is_empty() {
                0.0
            } else {
                p_spans.iter().map(|s| s.render_residual_score).sum::<f32>() / p_spans.len() as f32
            };
            doc.pages.push(PageAuditSummary {
                page_index: p,
                species: page_assets[p].species,
                width_px: page_views[p].view_destamp.width(),
                height_px: page_views[p].view_destamp.height(),
                elapsed_ms: elapsed_ms / num_pages.max(1) as u64,
                verified_spans: v_cnt,
                needs_review_spans: nr_cnt,
                mean_consensus_entropy: mh,
                mean_render_residual: mr,
                physical_view_paths: if p == 0 {
                    visual_artifacts.clone()
                } else {
                    HashMap::new()
                },
                residual_heatmap_path: if p == 0 { Some(p_hm.clone()) } else { None },
            });
        }
        doc.build_stitch_graph();

        let cross_page_stitch_count = doc
            .stitch_edges
            .iter()
            .filter(|e| e.relation == doc_ir::StitchRelation::CrossPageParagraphContinue)
            .count();

        let audit_json_file = format!("{}_audit.json", gt.case_id);
        let md_file = format!("{}.md", gt.case_id);
        let html_file = format!("{}_report.html", gt.case_id);
        std::fs::write(output_dir.join(&audit_json_file), doc.to_audit_json()?)?;
        std::fs::write(output_dir.join(&md_file), doc.to_markdown())?;
        std::fs::write(output_dir.join(&html_file), doc.to_audit_html())?;

        let base_a_cer = if page_signals[0].requires_high_dpi_vector_raster {
            compute_cer(&gt_ref_str, &page_assets[0].naive_extracted_text)
        } else {
            compute_cer(&gt_ref_str, &base_a_str)
        };
        let base_a_wer = if page_signals[0].requires_high_dpi_vector_raster {
            compute_wer(&gt_ref_str, &page_assets[0].naive_extracted_text)
        } else {
            compute_wer(&gt_ref_str, &base_a_str)
        };

        let base_b_cer = compute_cer(&gt_ref_str, &base_b_str);
        let base_b_wer = compute_wer(&gt_ref_str, &base_b_str);
        let trib_cer = compute_cer(&gt_ref_str, &trib_str);
        let trib_wer = compute_wer(&gt_ref_str, &trib_str);
        let full_cer = compute_cer(&gt_ref_str, &full_str);
        let full_wer = compute_wer(&gt_ref_str, &full_str);

        let text_edit_similarity = if gt_text_only.trim().is_empty() {
            100.0
        } else {
            compute_text_edit_similarity(&gt_text_only, &pred_text_only)
        };
        let formula_cdm = if formula_cdm_scores.is_empty() {
            None
        } else {
            Some(formula_cdm_scores.iter().sum::<f64>() / formula_cdm_scores.len() as f64)
        };

        let halluc_recall = compute_hallucination_recall(gt, &doc).map(|(r, _, _)| r);

        let verified_spans = doc
            .spans
            .iter()
            .filter(|s| {
                matches!(
                    s.audit_status,
                    AuditStatus::Verified | AuditStatus::ConsensusAccepted
                )
            })
            .count();
        let corrected_spans = doc
            .spans
            .iter()
            .filter(|s| s.audit_status == AuditStatus::CorrectedByResidualLoop)
            .count();
        let needs_human_review_spans = doc
            .spans
            .iter()
            .filter(|s| s.audit_status == AuditStatus::NeedsHumanReview)
            .count();
        let mean_consensus_entropy = if doc.spans.is_empty() {
            0.0
        } else {
            doc.spans.iter().map(|s| s.consensus_entropy).sum::<f32>() / doc.spans.len() as f32
        };
        let mean_render_residual = if doc.spans.is_empty() {
            0.0
        } else {
            doc.spans.iter().map(|s| s.render_residual_score).sum::<f32>() / doc.spans.len() as f32
        };

        println!(
            "[{}] skew={:+.2}deg curl={:+.1}px stain={:.3} | Full CER={:.4} TextSim={:.2}% | TEDS={:?} TEDS-S={:?} | CDM={:?} | RO={:.2}% | {:.2}s",
            gt.case_id,
            page_views[0].dewarp.skew_deg,
            page_views[0].dewarp.curve_amp_px,
            page_views[0].chromatic_stain_energy,
            full_cer,
            text_edit_similarity,
            table_teds.map(|v| (v * 100.0).round() / 100.0),
            table_teds_structure.map(|v| (v * 100.0).round() / 100.0),
            formula_cdm.map(|v| (v * 100.0).round() / 100.0),
            reading_order_similarity,
            elapsed_ms as f64 / 1000.0
        );

        let cm = CaseAblationMetrics {
            case_id: gt.case_id.clone(),
            description: gt.description.clone(),
            pdf_file: Path::new(&gt.pdf_path)
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| gt.pdf_path.clone()),
            num_pages,
            expected_species: gt.expected_species,
            detected_species,
            species_matched: detected_species == gt.expected_species,
            baseline_single_a_cer: base_a_cer,
            baseline_single_a_wer: base_a_wer,
            baseline_single_b_cer: base_b_cer,
            baseline_single_b_wer: base_b_wer,
            tribunal_multiview_cer: trib_cer,
            tribunal_multiview_wer: trib_wer,
            full_engine_cer: full_cer,
            full_engine_wer: full_wer,
            text_edit_similarity,
            teds: table_teds.map(|v| v / 100.0),
            table_teds,
            table_teds_structure,
            formula_cdm,
            reading_order_similarity,
            recovered_skew_deg: page_views[0].dewarp.skew_deg,
            recovered_curl_px: page_views[0].dewarp.curve_amp_px,
            chromatic_stain_energy: page_views[0].chromatic_stain_energy,
            hallucination_intercept_recall: halluc_recall,
            raw_psnr_db,
            enhanced_psnr_db,
            lucky_imaging_report: lucky_report,
            cross_page_stitch_count,
            total_spans: doc.spans.len(),
            verified_spans,
            corrected_spans,
            needs_human_review_spans,
            mean_consensus_entropy,
            mean_render_residual,
            elapsed_ms,
            audit_json_path: audit_json_file,
            markdown_path: md_file,
            visual_artifacts,
        };
        std::fs::write(&checkpoint_path, serde_json::to_string_pretty(&cm)?)?;
        case_metrics.push(cm);
    }

    let n = case_metrics.len().max(1) as f64;
    let species_accuracy =
        case_metrics.iter().filter(|c| c.species_matched).count() as f64 / n;
    let mean_baseline_a_cer =
        case_metrics.iter().map(|c| c.baseline_single_a_cer).sum::<f64>() / n;
    let mean_baseline_b_cer =
        case_metrics.iter().map(|c| c.baseline_single_b_cer).sum::<f64>() / n;
    let mean_tribunal_cer =
        case_metrics.iter().map(|c| c.tribunal_multiview_cer).sum::<f64>() / n;
    let mean_full_engine_cer =
        case_metrics.iter().map(|c| c.full_engine_cer).sum::<f64>() / n;
    let mean_full_engine_wer =
        case_metrics.iter().map(|c| c.full_engine_wer).sum::<f64>() / n;

    let mean_text_sim = case_metrics.iter().map(|c| c.text_edit_similarity).sum::<f64>() / n;
    let table_teds_vals: Vec<f64> = case_metrics.iter().filter_map(|c| c.table_teds).collect();
    let table_teds_s_vals: Vec<f64> = case_metrics
        .iter()
        .filter_map(|c| c.table_teds_structure)
        .collect();
    let formula_cdm_vals: Vec<f64> = case_metrics.iter().filter_map(|c| c.formula_cdm).collect();

    let mean_table_teds = if table_teds_vals.is_empty() {
        0.0
    } else {
        table_teds_vals.iter().sum::<f64>() / table_teds_vals.len() as f64
    };
    let mean_table_teds_s = if table_teds_s_vals.is_empty() {
        0.0
    } else {
        table_teds_s_vals.iter().sum::<f64>() / table_teds_s_vals.len() as f64
    };
    let mean_formula_cdm = if formula_cdm_vals.is_empty() {
        0.0
    } else {
        formula_cdm_vals.iter().sum::<f64>() / formula_cdm_vals.len() as f64
    };
    let mean_reading_order = case_metrics
        .iter()
        .map(|c| c.reading_order_similarity)
        .sum::<f64>()
        / n;

    let omnidoc_v16 = OmniDocBenchScore::from_components(
        mean_text_sim,
        mean_table_teds,
        mean_table_teds_s,
        mean_formula_cdm,
        mean_reading_order,
    );

    let case06_table_teds = case_metrics
        .iter()
        .find_map(|c| c.teds)
        .unwrap_or(0.0);
    let case07_hallucination_intercept_recall = case_metrics
        .iter()
        .find_map(|c| c.hallucination_intercept_recall)
        .unwrap_or(0.0);

    let report = BenchmarkSuiteReport {
        evaluation_protocol: "synthetic_oracle_boxes_with_formula_token_proxy".into(),
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        runtime_backend: "CPU (candle 0.11 + ORT 1.31 load-dynamic + hayro 0.10 + rustfft 6.4)".to_string(),
        model_a: "microsoft/trocr-small-printed (DeiT/ViT + Autoregressive BART via candle)".to_string(),
        model_b: "monkt/paddleocr-onnx en_PP-OCRv5_mobile_rec (PPLCNetV3 CNN + SVTR-CTC via ort)".to_string(),
        cases: case_metrics,
        summary: SuiteSummary {
            total_cases: gt_docs.len(),
            species_accuracy,
            mean_baseline_a_cer,
            mean_baseline_b_cer,
            mean_tribunal_cer,
            mean_full_engine_cer,
            mean_full_engine_wer,
            case06_table_teds,
            case07_hallucination_intercept_recall,
            omnidoc_v16: omnidoc_v16.clone(),
            total_elapsed_ms: suite_t0.elapsed().as_millis() as u64,
        },
    };

    let report_json = serde_json::to_string_pretty(&report)?;
    std::fs::write(output_dir.join("benchmark_results.json"), &report_json)?;

    println!("\n=== FORENSIC-PDF SYNTHETIC ORACLE-BOX SUMMARY ===");
    println!("Synthetic OVERALL:      {:.2}%", omnidoc_v16.overall_score);
    println!("  Text Edit Similarity:         {:.2}%", omnidoc_v16.text_edit_similarity);
    println!("  Table TEDS (Zhang-Shasha):    {:.2}% (TEDS-S: {:.2}%)", omnidoc_v16.table_teds, omnidoc_v16.table_teds_structure);
    println!("  Formula token F1:               {:.2}%", omnidoc_v16.formula_cdm);
    println!("  Reading Order Sim (XY-Cut):   {:.2}%", omnidoc_v16.reading_order_similarity);
    println!("Species Accuracy:               {:.1}%", report.summary.species_accuracy * 100.0);
    println!("Mean Baseline A CER:            {:.4}", report.summary.mean_baseline_a_cer);
    println!("Mean Baseline B CER:            {:.4}", report.summary.mean_baseline_b_cer);
    println!("Mean Multi-View Tribunal CER:   {:.4}", report.summary.mean_tribunal_cer);
    println!("Mean Full Engine CER / WER:     {:.4} / {:.4}", report.summary.mean_full_engine_cer, report.summary.mean_full_engine_wer);
    println!("Case 07 Hallucination Intercept:{:.4}", report.summary.case07_hallucination_intercept_recall);
    println!("Saved complete report to {}", output_dir.display());

    Ok(())
}

fn paste_heatmap(canvas: &mut RgbImage, hm: &RgbImage, bbox: BBoxNorm) {
    let (cw, ch) = canvas.dimensions();
    let (x0, y0, bw, bh) = bbox.to_pixel_rect(cw, ch);
    for y in 0..bh.min(hm.height()) {
        if y0 + y >= ch {
            break;
        }
        for x in 0..bw.min(hm.width()) {
            if x0 + x >= cw {
                break;
            }
            canvas.put_pixel(x0 + x, y0 + y, *hm.get_pixel(x, y));
        }
    }
}
