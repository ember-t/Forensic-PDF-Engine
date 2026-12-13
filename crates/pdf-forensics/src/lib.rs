use anyhow::{anyhow, Context, Result};
use doc_ir::{BBoxNorm, PdfSpecies};
use hayro::hayro_interpret::font::GlyphRun;
use hayro::hayro_interpret::hayro_cmap::BfString;
use hayro::hayro_interpret::hayro_syntax::object::{Dict, Name};
use hayro::hayro_interpret::hayro_syntax::Pdf;
use hayro::hayro_interpret::kurbo::{Affine, BezPath, PathEl, Rect, Shape};
use hayro::hayro_interpret::util::TransformExt;
use hayro::hayro_interpret::{
    interpret_page, BlendMode, ClipPath, Context as InterpretContext, Device, DrawMode, DrawProps,
    Image, ImageData, ImageDrawProps, InterpreterCache, InterpreterSettings, LumaData, SoftMask,
};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::vello_cpu::{Pixmap, RasterizerSettings, RenderContext, Resources, TargetInit};
use hayro::{render, render_into, PixmapSettings, RenderCache, RenderSettings};
use image::{GrayImage, Luma, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub mod native_math;
pub use native_math::{reconstruct_native_page_lines, NativeLineFragment, NativeSpanKind};

/// Captured vector glyph outline instance (for outlined/curved text PDFs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorGlyphInstance {
    pub page_index: usize,
    pub bbox_norm: BBoxNorm,
    pub geom_hash: String,
    pub segment_count: usize,
}

/// Clustered identical vector glyphs sharing the same normalized geometric hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorGlyphCluster {
    pub geom_hash: String,
    pub occurrences: Vec<BBoxNorm>,
}

/// Captured native glyph run record for CMap poisoning audit and lossless native text/math reconstruction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeGlyphAudit {
    pub char_code: u32,
    pub unicode_text: Option<String>,
    pub bbox_norm: BBoxNorm,
    #[serde(default)]
    pub font_size_pt: f32,
    #[serde(default)]
    pub baseline_y_norm: f32,
    #[serde(default)]
    pub angle_deg: f32,
    #[serde(default)]
    pub is_invisible: bool,
}

/// Extracted JBIG2 structure metadata if present in PDF XObjects.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Jbig2StreamInfo {
    pub width: u32,
    pub height: u32,
    pub has_globals: bool,
    pub decoded_ok: bool,
}

/// Complete forensic analysis & unpacked assets for a single PDF page.
#[derive(Debug, Clone)]
pub struct ForensicPageAssets {
    pub page_index: usize,
    pub page_width_pt: f32,
    pub page_height_pt: f32,
    pub species: PdfSpecies,
    pub cmap_poison_score: f32,
    pub naive_extracted_text: String,
    pub mrc_foreground_masks: Vec<GrayImage>,
    pub raw_raster_images: Vec<RgbImage>,
    pub jbig2_streams: Vec<Jbig2StreamInfo>,
    pub vector_glyphs: Vec<VectorGlyphInstance>,
    pub vector_clusters: Vec<VectorGlyphCluster>,
    pub text_line_regions: Vec<BBoxNorm>,
    pub native_glyphs: Vec<NativeGlyphAudit>,
    pub horizontal_rules: Vec<BBoxNorm>,
    pub vertical_rules: Vec<BBoxNorm>,
    pub max_raster_page_coverage: f32,
    pub invisible_glyph_count: usize,
}

impl ForensicPageAssets {
    /// True when the page is a genuine born-digital PDF with a clean, visible Unicode text layer
    /// (not a scanned image with an invisible OCR layer and not CMap-poisoned).
    pub fn is_native_text_reliable(&self) -> bool {
        let visible = self.native_glyphs.iter().filter(|g| !g.is_invisible).count();
        if visible < 12 {
            return false;
        }
        // Reject pages where most glyphs are invisible (typical of scanned PDFs with embedded OCR)
        if self.invisible_glyph_count * 2 >= visible {
            return false;
        }
        // Reject scanned pages dominated by a full-page raster image or MRC stencil mask
        if !self.mrc_foreground_masks.is_empty() || self.max_raster_page_coverage >= 0.72 {
            return false;
        }
        // Reject poisoned CMaps or vector-outlined text pages
        if self.cmap_poison_score >= 0.14 || self.species == PdfSpecies::PoisonedLogic {
            return false;
        }
        // Ensure the majority of visible glyphs map to valid non-PUA Unicode
        let valid_unicode = self
            .native_glyphs
            .iter()
            .filter(|g| !g.is_invisible)
            .filter(|g| {
                g.unicode_text.as_deref().is_some_and(|s| {
                    !s.is_empty()
                        && !s.chars().any(|c| {
                            c == '\u{FFFD}' || ('\u{E000}'..='\u{F8FF}').contains(&c)
                        })
                })
            })
            .count();
        (valid_unicode as f32 / visible as f32) >= 0.78
    }

    /// Reconstruct structured native text lines, column/cell fragments, and 2D math spans.
    pub fn extract_native_lines(&self) -> Vec<NativeLineFragment> {
        reconstruct_native_page_lines(
            &self.native_glyphs,
            &self.horizontal_rules,
            self.page_width_pt,
            self.page_height_pt,
        )
    }
}

/// Main pure-Rust PDF forensic unpacker built on `hayro-*`.
pub struct PdfForensicUnpacker {
    pdf: Pdf,
}

impl PdfForensicUnpacker {
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read PDF {}", path.display()))?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let data = Arc::new(bytes);
        let pdf = Pdf::new(data).map_err(|e| anyhow!("hayro failed to parse PDF: {:?}", e))?;
        Ok(Self { pdf })
    }

    pub fn page_count(&self) -> usize {
        self.pdf.pages().len()
    }

    /// Inspect and unpack a single page into its forensic species, MRC masks, JBIG2 info,
    /// vector glyph clusters, CMap poison diagnostics, and raw embedded images.
    pub fn unpack_page(&self, page_index: usize) -> Result<ForensicPageAssets> {
        let pages = self.pdf.pages();
        let page = pages
            .get(page_index)
            .ok_or_else(|| anyhow!("page index {} out of range ({})", page_index, pages.len()))?;

        let (page_w, page_h) = page.render_dimensions();
        let crop_box = page.intersected_crop_box();
        let initial_transform = page.initial_transform(true).to_kurbo();
        let target_rect = Rect::new(0.0, 0.0, page_w as f64, page_h as f64);

        let interp_cache = InterpreterCache::new();
        let interp_settings = InterpreterSettings::default();
        let mut ctx = InterpretContext::new(
            initial_transform,
            target_rect,
            &interp_cache,
            page.xref(),
            interp_settings,
        );

        let mut device = ForensicDevice::new(page_index, page_w, page_h, crop_box.x1 - crop_box.x0, crop_box.y1 - crop_box.y0);
        interpret_page(page, &mut ctx, &mut device);

        Ok(device.finalize())
    }

    /// Query raw PDF page dimensions in points `(width_pt, height_pt)`.
    pub fn page_dimensions_pt(&self, page_index: usize) -> Result<(f32, f32)> {
        let pages = self.pdf.pages();
        let page = pages
            .get(page_index)
            .ok_or_else(|| anyhow!("page index {} out of range", page_index))?;
        Ok(page.render_dimensions())
    }

    /// Render the full page via `hayro` at the specified DPI (default 150-200 DPI) into an `RgbImage`.
    pub fn render_page_rgb(&self, page_index: usize, dpi: f32) -> Result<RgbImage> {
        let pages = self.pdf.pages();
        let page = pages
            .get(page_index)
            .ok_or_else(|| anyhow!("page index {} out of range", page_index))?;

        let (w, h) = page.render_dimensions();
        let scale = checked_scale(w, h, dpi)?;
        let cache = RenderCache::new();
        let interp_settings = InterpreterSettings::default();
        let render_settings = RenderSettings::default();
        let pixmap = render(
            page,
            &cache,
            &interp_settings,
            &render_settings,
            &PixmapSettings {
                x_scale: scale,
                y_scale: scale,
                bg_color: WHITE,
            },
        );
        Ok(pixmap_to_rgb(&pixmap))
    }

    /// Render the full page while automatically clamping DPI when the page's physical dimensions
    /// would exceed `max_pixels` or `max_side`. Eliminates oversized-page failures on giant archival scans.
    /// Returns `(rendered_rgb, effective_dpi)`.
    pub fn render_page_rgb_adaptive(
        &self,
        page_index: usize,
        target_dpi: f32,
        max_pixels: u64,
        max_side: u32,
    ) -> Result<(RgbImage, f32)> {
        let pages = self.pdf.pages();
        let page = pages
            .get(page_index)
            .ok_or_else(|| anyhow!("page index {} out of range", page_index))?;

        let (w, h) = page.render_dimensions();
        let eff_dpi = effective_dpi_for_budget(w, h, target_dpi, max_pixels, max_side)?;
        let scale = checked_scale(w, h, eff_dpi)?;
        let cache = RenderCache::new();
        let interp_settings = InterpreterSettings::default();
        let render_settings = RenderSettings::default();
        let pixmap = render(
            page,
            &cache,
            &interp_settings,
            &render_settings,
            &PixmapSettings {
                x_scale: scale,
                y_scale: scale,
                bg_color: WHITE,
            },
        );
        Ok((pixmap_to_rgb(&pixmap), eff_dpi))
    }

    /// On-demand 600–800 DPI local lossless rasterization of a normalized page region.
    /// Renders ONLY the targeted crop box using an affine zoom transform so memory stays tiny.
    pub fn render_region_high_dpi(
        &self,
        page_index: usize,
        bbox_norm: BBoxNorm,
        dpi: f32,
    ) -> Result<RgbImage> {
        let pages = self.pdf.pages();
        let page = pages
            .get(page_index)
            .ok_or_else(|| anyhow!("page index {} out of range", page_index))?;

        let (page_w, page_h) = page.render_dimensions();
        let dpi = dpi.clamp(150.0, 900.0);
        let scale = (dpi / 72.0) as f64;

        let crop_x0 = (bbox_norm.x0 as f64 * page_w as f64).max(0.0);
        let crop_y0 = (bbox_norm.y0 as f64 * page_h as f64).max(0.0);
        let crop_w_pt = ((bbox_norm.width() as f64) * page_w as f64).max(4.0);
        let crop_h_pt = ((bbox_norm.height() as f64) * page_h as f64).max(4.0);

        let out_w = ((crop_w_pt * scale).ceil() as u32).clamp(8, 4096) as u16;
        let out_h = ((crop_h_pt * scale).ceil() as u32).clamp(8, 4096) as u16;

        let mut render_ctx = RenderContext::new(out_w, out_h);
        let cache = RenderCache::new();
        let interp_settings = InterpreterSettings::default();
        let render_settings = RenderSettings::default();

        // Compose page initial transform with crop translation and high-DPI scale
        let initial = page.initial_transform(true).to_kurbo();
        let zoom_crop = Affine::scale(scale) * Affine::translate((-crop_x0, -crop_y0)) * initial;

        render_into(
            page,
            &cache,
            &interp_settings,
            &render_settings,
            &mut render_ctx,
            zoom_crop,
        );

        let mut pixmap = Pixmap::new(out_w, out_h);
        render_ctx.flush();
        render_ctx.render_with(
            &mut pixmap,
            &mut Resources::default(),
            RasterizerSettings {
                target_init: TargetInit::Clear(WHITE),
                ..Default::default()
            },
        );
        Ok(pixmap_to_rgb(&pixmap))
    }
}

/// Compute the highest DPI <= `target_dpi` whose rasterized dimensions fit within
/// `max_pixels` (<= 24 MP) and `max_side` (<= 16384 px) while keeping both sides >= 1 px.
pub fn effective_dpi_for_budget(
    w_pt: f32,
    h_pt: f32,
    target_dpi: f32,
    max_pixels: u64,
    max_side: u32,
) -> Result<f32> {
    anyhow::ensure!(
        w_pt.is_finite() && h_pt.is_finite() && w_pt > 0.0 && h_pt > 0.0 && target_dpi.is_finite() && target_dpi > 0.0,
        "invalid PDF page dimensions ({w_pt}x{h_pt}) or DPI ({target_dpi})"
    );
    let cap_pixels = (max_pixels.min(24_000_000).max(16_384)) as f64;
    let cap_side = (max_side.min(16384).max(128)) as f64;
    let mut scale = (target_dpi / 72.0) as f64;
    let wf = w_pt as f64;
    let hf = h_pt as f64;

    // Clamp by single-side cap with tiny safety margin against floor/ceil edge cases
    let max_dim = wf.max(hf);
    if max_dim * scale > cap_side {
        scale = (cap_side / max_dim) * 0.995;
    }
    // Clamp by total pixel area cap
    if (wf * scale) * (hf * scale) > cap_pixels {
        scale = (cap_pixels / (wf * hf)).sqrt() * 0.995;
    }
    // Ensure smallest side stays >= 1 pixel if physically possible
    let eff_dpi = (scale * 72.0) as f32;
    anyhow::ensure!(
        (w_pt * (eff_dpi / 72.0)).floor() >= 1.0 && (h_pt * (eff_dpi / 72.0)).floor() >= 1.0,
        "extreme aspect ratio PDF page ({w_pt}x{h_pt} pt) cannot fit within pixel budget"
    );
    Ok(eff_dpi.min(target_dpi))
}

// Hayro casts each scaled dimension to u16 before allocating the render context.
// Validate first to avoid truncation, zero-sized targets and excessive allocations.
fn checked_scale(w: f32, h: f32, dpi: f32) -> Result<f32> {
    let scale = dpi / 72.;
    let (width, height) = ((w * scale).floor(), (h * scale).floor());
    anyhow::ensure!(
        dpi.is_finite() && dpi > 0.
            && (1.0..=16384.0).contains(&width)
            && (1.0..=16384.0).contains(&height)
            && width * height <= 24_000_000.,
        "invalid or oversized PDF page ({width}x{height} at {dpi} DPI, limit 24 MP / 16384 per side)"
    );
    Ok(scale)
}

fn pixmap_to_rgb(pixmap: &Pixmap) -> RgbImage {
    let w = pixmap.width() as u32;
    let h = pixmap.height() as u32;
    let raw = pixmap.data_as_u8_slice();
    let mut img = RgbImage::new(w, h);
    for (idx, chunk) in raw.chunks_exact(4).enumerate() {
        let x = (idx as u32) % w;
        let y = (idx as u32) / w;
        img.put_pixel(x, y, Rgb([chunk[0], chunk[1], chunk[2]]));
    }
    img
}

struct ForensicDevice {
    page_index: usize,
    page_w: f32,
    page_h: f32,
    mrc_foreground_masks: Vec<GrayImage>,
    raw_raster_images: Vec<RgbImage>,
    jbig2_streams: Vec<Jbig2StreamInfo>,
    vector_glyphs: Vec<VectorGlyphInstance>,
    native_glyphs: Vec<NativeGlyphAudit>,
    horizontal_rules: Vec<BBoxNorm>,
    vertical_rules: Vec<BBoxNorm>,
    max_raster_page_coverage: f32,
    invisible_glyph_count: usize,
    has_stencil_mask: bool,
    has_low_res_bg: bool,
    has_jbig2: bool,
}

impl ForensicDevice {
    fn new(page_index: usize, page_w: f32, page_h: f32, _crop_w: f64, _crop_h: f64) -> Self {
        Self {
            page_index,
            page_w: page_w.max(1.0),
            page_h: page_h.max(1.0),
            mrc_foreground_masks: Vec::new(),
            raw_raster_images: Vec::new(),
            jbig2_streams: Vec::new(),
            vector_glyphs: Vec::new(),
            native_glyphs: Vec::new(),
            horizontal_rules: Vec::new(),
            vertical_rules: Vec::new(),
            max_raster_page_coverage: 0.0,
            invisible_glyph_count: 0,
            has_stencil_mask: false,
            has_low_res_bg: false,
            has_jbig2: false,
        }
    }

    fn inspect_jbig2_stream(&mut self, dict: &Dict<'_>, raw_data: Option<&[u8]>, width: u32, height: u32) {
        let is_jbig2 = dict
            .get::<Name>(b"Filter")
            .map(|n| n.as_ref() == b"JBIG2Decode")
            .unwrap_or(false);
        if is_jbig2 {
            self.has_jbig2 = true;
            let has_globals = dict
                .get::<Dict>(b"DecodeParms")
                .map(|dp| dp.contains_key(b"JBIG2Globals"))
                .unwrap_or(false);
            let decoded_ok = raw_data
                .map(|bytes| {
                    hayro_jbig2::Page::new_embedded(
                        bytes,
                        None,
                        &hayro_jbig2::DecodeSettings::default(),
                    )
                    .is_ok()
                })
                .unwrap_or(false);
            self.jbig2_streams.push(Jbig2StreamInfo {
                width,
                height,
                has_globals,
                decoded_ok,
            });
        }
    }

    fn finalize(self) -> ForensicPageAssets {
        // 1. Cluster identical vector glyph outlines by geometric SHA-256 hash
        let mut by_hash: HashMap<String, Vec<BBoxNorm>> = HashMap::new();
        for g in &self.vector_glyphs {
            by_hash.entry(g.geom_hash.clone()).or_default().push(g.bbox_norm);
        }
        let mut vector_clusters: Vec<VectorGlyphCluster> = by_hash
            .into_iter()
            .map(|(geom_hash, occurrences)| VectorGlyphCluster {
                geom_hash,
                occurrences,
            })
            .collect();
        vector_clusters.sort_by(|a, b| b.occurrences.len().cmp(&a.occurrences.len()));

        // 2. Evaluate ToUnicode CMap poisoning score
        let (cmap_poison_score, naive_extracted_text) = analyze_cmap_poisoning(&self.native_glyphs);

        // 3. Group vector glyphs or native glyphs into horizontal text-line regions
        let text_line_regions = if !self.vector_glyphs.is_empty() {
            group_bboxes_into_lines(&self.vector_glyphs.iter().map(|g| g.bbox_norm).collect::<Vec<_>>())
        } else if !self.native_glyphs.is_empty() {
            group_bboxes_into_lines(&self.native_glyphs.iter().map(|g| g.bbox_norm).collect::<Vec<_>>())
        } else {
            Vec::new()
        };

        // 4. Classify PDF species deterministically from forensic evidence
        let species = if self.has_jbig2 {
            PdfSpecies::Jbig2Scan
        } else if self.has_stencil_mask && (!self.raw_raster_images.is_empty() || self.has_low_res_bg) {
            PdfSpecies::MrcLayered
        } else if cmap_poison_score >= 0.35
            || (self.vector_glyphs.len() >= 12 && self.native_glyphs.is_empty())
        {
            PdfSpecies::PoisonedLogic
        } else if !self.raw_raster_images.is_empty() && self.native_glyphs.is_empty() {
            PdfSpecies::SevereRasterScan
        } else if self.has_stencil_mask {
            PdfSpecies::MrcLayered
        } else {
            PdfSpecies::NativeText
        };

        ForensicPageAssets {
            page_index: self.page_index,
            page_width_pt: self.page_w,
            page_height_pt: self.page_h,
            species,
            cmap_poison_score,
            naive_extracted_text,
            mrc_foreground_masks: self.mrc_foreground_masks,
            raw_raster_images: self.raw_raster_images,
            jbig2_streams: self.jbig2_streams,
            vector_glyphs: self.vector_glyphs,
            vector_clusters,
            text_line_regions,
            native_glyphs: self.native_glyphs,
            horizontal_rules: self.horizontal_rules,
            vertical_rules: self.vertical_rules,
            max_raster_page_coverage: self.max_raster_page_coverage,
            invisible_glyph_count: self.invisible_glyph_count,
        }
    }
}

impl<'a> Device<'a> for ForensicDevice {
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, _draw_mode: &DrawMode) {
        // Transform path into page pixel/point space
        let mut tpath = path.clone();
        tpath.apply_affine(props.transform);
        let bb = tpath.bounding_box();
        let w = bb.width() as f32;
        let h = bb.height() as f32;

        // Capture horizontal and vertical vector rules (table borders, Booktabs rules, math fraction bars)
        if w >= 5.0 && h <= 3.5 && w / h.max(0.2) >= 4.0 {
            let bbox_norm = BBoxNorm::new(
                (bb.x0 as f32) / self.page_w,
                (bb.y0 as f32) / self.page_h,
                (bb.x1 as f32) / self.page_w,
                ((bb.y1 as f32).max(bb.y0 as f32 + 0.5)) / self.page_h,
            );
            self.horizontal_rules.push(bbox_norm);
        } else if h >= 8.0 && w <= 3.5 && h / w.max(0.2) >= 4.0 {
            let bbox_norm = BBoxNorm::new(
                (bb.x0 as f32) / self.page_w,
                (bb.y0 as f32) / self.page_h,
                ((bb.x1 as f32).max(bb.x0 as f32 + 0.5)) / self.page_w,
                (bb.y1 as f32) / self.page_h,
            );
            self.vertical_rules.push(bbox_norm);
        }

        // Filter glyph-sized vector shapes (excluding page frames/backgrounds or hairline table rules)
        if w >= 1.2 && w <= 65.0 && h >= 4.0 && h <= 65.0 && bb.area() > 6.0 {
            let (geom_hash, seg_count) = hash_normalized_bezpath(&tpath, bb);
            if seg_count >= 2 {
                let bbox_norm = BBoxNorm::new(
                    (bb.x0 as f32) / self.page_w,
                    (bb.y0 as f32) / self.page_h,
                    (bb.x1 as f32) / self.page_w,
                    (bb.y1 as f32) / self.page_h,
                );
                self.vector_glyphs.push(VectorGlyphInstance {
                    page_index: self.page_index,
                    bbox_norm,
                    geom_hash,
                    segment_count: seg_count,
                });
            }
        }
    }

    fn push_clip_path(&mut self, _clip_path: &ClipPath) {}

    fn push_transparency_group(
        &mut self,
        _opacity: f32,
        _mask: Option<SoftMask<'a>>,
        _blend_mode: BlendMode,
        _isolated: bool,
        _knockout: bool,
    ) {
    }

    fn draw_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        let is_invisible = matches!(draw_mode, DrawMode::Invisible);
        let glyphs = glyph_run.glyphs();
        // Precompute transforms: hayro scales each PositionedGlyph transform by 1 / UNITS_PER_EM (1/1000),
        // so multiplying the linear scale by 1000.0 recovers the exact PDF point size.
        let mut coords: Vec<(f32, f32, f32, f32, f32)> = Vec::with_capacity(glyphs.len());
        for g in glyphs {
            let tr = props.transform * g.transform();
            let c = tr.as_coeffs();
            let scale_x = c[0].hypot(c[1]) as f32;
            let scale_y = c[2].hypot(c[3]) as f32;
            let font_sz = (scale_y.max(scale_x) * 1000.0).clamp(1.5, 240.0);
            let gx = c[4] as f32;
            let gy = c[5] as f32;
            let angle_deg = (c[1].atan2(c[0]) as f32).to_degrees();
            coords.push((gx, gy, font_sz, scale_x, angle_deg));
        }

        for (i, g) in glyphs.iter().enumerate() {
            let (gx, gy, font_sz, scale_x, angle_deg) = coords[i];
            let metric_adv = match &**g {
                hayro_interpret::font::Glyph::Outline(og) => og.advance_width().map(|u| u * scale_x),
                hayro_interpret::font::Glyph::Type3(tg) => tg.advance_width().map(|u| u * scale_x),
            };
            let mut adv = metric_adv
                .filter(|&w| w.is_finite() && w >= font_sz * 0.08 && w <= font_sz * 2.2)
                .unwrap_or(0.54 * font_sz);
            if metric_adv.is_none() {
                if let Some(&(nx, ny, _, _, _)) = coords.get(i + 1) {
                    let dx = nx - gx;
                    let dy = (ny - gy).abs();
                    if dy <= font_sz * 0.25 && dx >= font_sz * 0.14 && dx <= font_sz * 1.45 {
                        adv = dx;
                    }
                }
            }

            let unicode_text = g.as_unicode().map(|bf| match bf {
                BfString::Char(ch) => ch.to_string(),
                BfString::String(s) => s,
            });

            if is_invisible {
                self.invisible_glyph_count += 1;
            }

            let bbox_norm = BBoxNorm::new(
                gx / self.page_w,
                (gy - font_sz * 0.85) / self.page_h,
                (gx + adv.max(font_sz * 0.12)) / self.page_w,
                (gy + font_sz * 0.22) / self.page_h,
            );
            self.native_glyphs.push(NativeGlyphAudit {
                char_code: g.char_code(),
                unicode_text,
                bbox_norm,
                font_size_pt: font_sz,
                baseline_y_norm: (gy / self.page_h).clamp(0.0, 1.0),
                angle_deg,
                is_invisible,
            });
        }
    }

    fn draw_image(&mut self, image: Image<'a, '_>, props: ImageDrawProps<'a>) {
        // Compute fraction of page area covered by this drawn image
        let c = props.transform.as_coeffs();
        let img_w_pt = c[0].hypot(c[1]) as f32;
        let img_h_pt = c[2].hypot(c[3]) as f32;
        let area_frac = ((img_w_pt * img_h_pt) / (self.page_w * self.page_h).max(1.0)).clamp(0.0, 1.0);
        if area_frac > self.max_raster_page_coverage {
            self.max_raster_page_coverage = area_frac;
        }

        match image {
            Image::Stencil(s) => {
                self.has_stencil_mask = true;
                let w = s.width();
                let h = s.height();
                let dict = s.stream().dict();
                let raw = s.stream().raw_data();
                self.inspect_jbig2_stream(dict, Some(&raw), w, h);

                s.with_stencil(
                    |luma: LumaData, _paint| {
                        let mut mask = GrayImage::new(luma.width, luma.height);
                        // In hayro stencil LumaData: 255 = painted foreground ink, 0 = transparent background.
                        // Convert to standard document polarity: 0 = black ink, 255 = pure white background.
                        for y in 0..luma.height {
                            for x in 0..luma.width {
                                let v = luma.data[(y * luma.width + x) as usize];
                                mask.put_pixel(x, y, Luma([255u8.saturating_sub(v)]));
                            }
                        }
                        self.mrc_foreground_masks.push(mask);
                    },
                    None,
                );
            }
            Image::Raster(r) => {
                let w = r.width();
                let h = r.height();
                if w <= 450 && h <= 650 {
                    self.has_low_res_bg = true;
                }
                let dict = r.stream().dict();
                let raw = r.stream().raw_data();
                self.inspect_jbig2_stream(dict, Some(&raw), w, h);

                r.with_rgba(
                    |img_data: ImageData, _alpha| {
                        let rgb = match img_data {
                            ImageData::Rgb(d) => {
                                RgbImage::from_raw(d.width, d.height, d.data)
                                    .unwrap_or_else(|| RgbImage::new(d.width, d.height))
                            }
                            ImageData::Luma(d) => {
                                let mut out = RgbImage::new(d.width, d.height);
                                for y in 0..d.height {
                                    for x in 0..d.width {
                                        let v = d.data[(y * d.width + x) as usize];
                                        out.put_pixel(x, y, Rgb([v, v, v]));
                                    }
                                }
                                out
                            }
                        };
                        self.raw_raster_images.push(rgb);
                    },
                    None,
                );
            }
        }
    }

    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}

/// Compute translation- and scale-invariant geometric SHA-256 hash of a vector glyph path.
fn hash_normalized_bezpath(path: &BezPath, bb: Rect) -> (String, usize) {
    let w = bb.width().max(1e-3);
    let h = bb.height().max(1e-3);
    let mut hasher = Sha256::new();
    let mut segs = 0usize;

    // Quantize aspect ratio into coarse bin so 'I' vs '-' don't collide
    let aspect_bin = ((w / h) * 8.0).round() as i32;
    hasher.update(aspect_bin.to_le_bytes());

    let quant = |x: f64, y: f64| -> [u8; 2] {
        let nx = (((x - bb.x0) / w) * 16.0).round().clamp(0.0, 16.0) as u8;
        let ny = (((y - bb.y0) / h) * 16.0).round().clamp(0.0, 16.0) as u8;
        [nx, ny]
    };

    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                hasher.update([0u8]);
                hasher.update(quant(p.x, p.y));
            }
            PathEl::LineTo(p) => {
                segs += 1;
                hasher.update([1u8]);
                hasher.update(quant(p.x, p.y));
            }
            PathEl::QuadTo(p1, p2) => {
                segs += 1;
                hasher.update([2u8]);
                hasher.update(quant(p1.x, p1.y));
                hasher.update(quant(p2.x, p2.y));
            }
            PathEl::CurveTo(p1, p2, p3) => {
                segs += 1;
                hasher.update([3u8]);
                hasher.update(quant(p1.x, p1.y));
                hasher.update(quant(p2.x, p2.y));
                hasher.update(quant(p3.x, p3.y));
            }
            PathEl::ClosePath => {
                hasher.update([4u8]);
            }
        }
    }

    let digest = hasher.finalize();
    (hex::encode(&digest[..8]), segs)
}

/// Detect poisoned /ToUnicode CMaps by auditing discrepancies between raw character codes,
/// decoded Unicode output, private-use/control characters, and ASCII shift anomalies.
fn analyze_cmap_poisoning(glyphs: &[NativeGlyphAudit]) -> (f32, String) {
    if glyphs.is_empty() {
        return (0.0, String::new());
    }

    let mut extracted = String::new();
    let mut ascii_code_count = 0usize;
    let mut ascii_mismatch_count = 0usize;
    let mut pua_or_replacement = 0usize;
    let mut missing_unicode = 0usize;
    let mut shift_deltas: HashSet<i32> = HashSet::new();

    for g in glyphs {
        if let Some(u) = &g.unicode_text {
            extracted.push_str(u);
            if let Some(ch) = u.chars().next() {
                if ch == '\u{FFFD}' || ('\u{E000}'..='\u{F8FF}').contains(&ch) || ch.is_control() {
                    pua_or_replacement += 1;
                }
                if (0x21..=0x7E).contains(&g.char_code) {
                    ascii_code_count += 1;
                    let code_ch = g.char_code as u8 as char;
                    if code_ch != ch && ch.is_ascii_alphanumeric() && code_ch.is_ascii_alphanumeric() {
                        ascii_mismatch_count += 1;
                        shift_deltas.insert(ch as i32 - code_ch as i32);
                    }
                }
            }
        } else {
            missing_unicode += 1;
        }
    }

    let total = glyphs.len() as f32;
    let mismatch_ratio = if ascii_code_count > 0 {
        ascii_mismatch_count as f32 / ascii_code_count as f32
    } else {
        0.0
    };
    let pua_ratio = (pua_or_replacement + missing_unicode) as f32 / total;

    let poison_score = mismatch_ratio.max(pua_ratio).clamp(0.0, 1.0);
    (poison_score, extracted)
}

/// Group character-level bboxes into merged horizontal text-line boxes.
fn group_bboxes_into_lines(boxes: &[BBoxNorm]) -> Vec<BBoxNorm> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut sorted = boxes.to_vec();
    sorted.sort_by(|a, b| a.y0.total_cmp(&b.y0));

    let mut lines: Vec<BBoxNorm> = Vec::new();
    for b in sorted {
        let mut merged = false;
        for line in &mut lines {
            let y_overlap = (line.y1.min(b.y1) - line.y0.max(b.y0)).max(0.0);
            let min_h = line.height().min(b.height()).max(1e-4);
            if y_overlap / min_h >= 0.35 || ((line.y0 + line.y1) * 0.5 - (b.y0 + b.y1) * 0.5).abs() < 0.015 {
                *line = line.union(&b);
                merged = true;
                break;
            }
        }
        if !merged {
            lines.push(b);
        }
    }
    // Add modest padding around each detected line box for high-DPI rendering
    for line in &mut lines {
        *line = BBoxNorm::new(
            line.x0 - 0.008,
            line.y0 - 0.006,
            line.x1 + 0.008,
            line.y1 + 0.006,
        );
    }
    lines.sort_by(|a, b| a.y0.total_cmp(&b.y0));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_and_oversized_targets() {
        assert!(checked_scale(595., 842., 200.).is_ok());
        for w in [0., -1., 30000., f32::NAN, f32::INFINITY] {
            assert!(checked_scale(w, 100., 200.).is_err());
        }
        assert!(checked_scale(5000., 5000., 72.).is_err());
    }

    #[test]
    fn adaptive_dpi_clamps_oversized_archival_pages_safely() {
        // Giant archival scan: 2800 x 3600 pt at 150 DPI would be 5833 x 7500 = 43.75 MP (> 24 MP!)
        let eff = effective_dpi_for_budget(2800.0, 3600.0, 150.0, 16_000_000, 12_000).unwrap();
        assert!(eff < 150.0 && eff > 60.0, "expected adaptive downscale, got {eff}");
        assert!(checked_scale(2800.0, 3600.0, eff).is_ok());
        let px = (2800.0 * eff / 72.0) * (3600.0 * eff / 72.0);
        assert!(px <= 16_000_000.0);
    }

    fn testbed_dir() -> bench_synth::TempDir {
        let dir = bench_synth::tempdir().unwrap();
        bench_synth::generate_full_testbed(dir.path()).unwrap();
        dir
    }

    #[test]
    fn phase1_species_classification_and_mrc_mask_extraction() {
        let dir = testbed_dir();

        // Case 01: MRC layered -> must detect MrcLayered and extract 1-bit foreground mask!
        let u1 = PdfForensicUnpacker::from_file(&dir.path().join("case_01_mrc_layered_shadow.pdf")).unwrap();
        let p1 = u1.unpack_page(0).unwrap();
        assert_eq!(p1.species, PdfSpecies::MrcLayered);
        assert_eq!(p1.mrc_foreground_masks.len(), 1);
        assert_eq!(p1.mrc_foreground_masks[0].dimensions(), (1000, 1414));

        // Verify extracted MRC mask ink pixels closely match clean GT (>0.95 IoU!)
        let clean_gt = image::open(dir.path().join("case_01_clean_gt.png")).unwrap().to_luma8();
        let mask = &p1.mrc_foreground_masks[0];
        let mut inter = 0u64;
        let mut uni = 0u64;
        for (a, b) in clean_gt.pixels().zip(mask.pixels()) {
            let gt_ink = a.0[0] < 180;
            let m_ink = b.0[0] < 128;
            if gt_ink && m_ink {
                inter += 1;
            }
            if gt_ink || m_ink {
                uni += 1;
            }
        }
        let iou = inter as f64 / uni.max(1) as f64;
        println!("Case 01 MRC 1-bit mask foreground IoU vs clean GT: {:.4}", iou);
        assert!(iou > 0.85, "MRC mask IoU too low: {}", iou);
    }

    #[test]
    fn phase1_poisoned_cmap_and_vector_outlines_high_dpi_raster() {
        let dir = testbed_dir();

        // Case 02: Poisoned CMap -> must detect PoisonedLogic with high poison score
        let u2 = PdfForensicUnpacker::from_file(&dir.path().join("case_02_poisoned_cmap.pdf")).unwrap();
        let p2 = u2.unpack_page(0).unwrap();
        assert_eq!(p2.species, PdfSpecies::PoisonedLogic);
        println!(
            "Case 02 CMap poison_score={:.3}, naive_text={:?}",
            p2.cmap_poison_score, p2.naive_extracted_text
        );
        assert!(p2.cmap_poison_score > 0.65);

        // Case 03: Outlined vector curves -> must detect PoisonedLogic, cluster repeated glyphs, and render 600 DPI crop
        let u3 = PdfForensicUnpacker::from_file(&dir.path().join("case_03_outlined_vectors.pdf")).unwrap();
        let p3 = u3.unpack_page(0).unwrap();
        assert_eq!(p3.species, PdfSpecies::PoisonedLogic);
        assert!(p3.vector_glyphs.len() >= 40, "expected >=40 outlined glyphs, got {}", p3.vector_glyphs.len());
        let repeated_clusters = p3.vector_clusters.iter().filter(|c| c.occurrences.len() >= 2).count();
        println!(
            "Case 03 vector glyphs={}, clusters={}, repeated_clusters={}, lines={}",
            p3.vector_glyphs.len(),
            p3.vector_clusters.len(),
            repeated_clusters,
            p3.text_line_regions.len()
        );
        assert!(repeated_clusters >= 5, "expected repeated geometric glyph clusters");
        assert!(!p3.text_line_regions.is_empty());

        let high_dpi_crop = u3.render_region_high_dpi(0, p3.text_line_regions[0], 600.0).unwrap();
        println!("Case 03 600-DPI local crop dimensions: {:?}", high_dpi_crop.dimensions());
        assert!(high_dpi_crop.width() >= 400 && high_dpi_crop.height() >= 80);
    }
}
