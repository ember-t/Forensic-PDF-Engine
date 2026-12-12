use crate::types::{GroundTruthCell, GroundTruthDocument, GroundTruthRegion, GroundTruthTable};
use ab_glyph::{Font, FontRef, GlyphId, OutlineCurve, PxScale, ScaleFont};
use anyhow::{Context, Result};
use doc_ir::{BBoxNorm, PdfSpecies};
use flate2::{write::ZlibEncoder, Compression};
use image::{GrayImage, Luma, Rgb, RgbImage};
use pdf_writer::{Content, Filter, Finish, Name, Pdf, Rect, Ref, Str};
use std::fs;
use std::io::Write;
use std::path::Path;

const FONT_PATHS: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
];

fn load_system_font() -> Result<Vec<u8>> {
    for p in FONT_PATHS {
        if Path::new(p).exists() {
            return fs::read(p).with_context(|| format!("failed to read font {}", p));
        }
    }
    anyhow::bail!("No usable TTF system font found in {:?}", FONT_PATHS);
}

/// Deterministic XorShift64 PRNG so testbed generation is 100% reproducible.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32)
    }
    fn next_gauss(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-6);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Render a single text line onto an RGB image using ab_glyph and return its exact tight pixel bbox (x0, y0, x1, y1).
fn draw_text_rgb(
    img: &mut RgbImage,
    font: &FontRef<'_>,
    text: &str,
    x_start: f32,
    y_baseline: f32,
    px_size: f32,
    color: [u8; 3],
    subpixel_dx: f32,
    subpixel_dy: f32,
) -> (f32, f32, f32, f32) {
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let mut caret_x = x_start + subpixel_dx;
    let baseline = y_baseline + subpixel_dy;
    let mut prev_gid: Option<GlyphId> = None;

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let (w, h) = img.dimensions();

    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(prev) = prev_gid {
            caret_x += scaled.kern(prev, gid);
        }
        let glyph = gid.with_scale_and_position(scale, ab_glyph::point(caret_x, baseline));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            min_x = min_x.min(bounds.min.x);
            min_y = min_y.min(bounds.min.y);
            max_x = max_x.max(bounds.max.x);
            max_y = max_y.max(bounds.max.y);

            outlined.draw(|gx, gy, cov| {
                let px = bounds.min.x.floor() as i32 + gx as i32;
                let py = bounds.min.y.floor() as i32 + gy as i32;
                if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                    let cov = cov.clamp(0.0, 1.0);
                    let dst = img.get_pixel_mut(px as u32, py as u32);
                    for c in 0..3 {
                        let blended = (1.0 - cov) * dst.0[c] as f32 + cov * color[c] as f32;
                        dst.0[c] = blended.round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        }
        caret_x += scaled.h_advance(gid);
        prev_gid = Some(gid);
    }

    if !min_x.is_finite() {
        return (x_start, y_baseline - px_size * 0.8, x_start + 10.0, y_baseline);
    }
    let pad = 6.0;
    (
        (min_x - pad).max(0.0),
        (min_y - pad).max(0.0),
        (max_x + pad).min(w as f32),
        (max_y + pad).min(h as f32),
    )
}

fn draw_text_mask(
    mask: &mut GrayImage,
    font: &FontRef<'_>,
    text: &str,
    x_start: f32,
    y_baseline: f32,
    px_size: f32,
) -> (f32, f32, f32, f32) {
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let mut caret_x = x_start;
    let mut prev_gid: Option<GlyphId> = None;
    let (w, h) = mask.dimensions();

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(prev) = prev_gid {
            caret_x += scaled.kern(prev, gid);
        }
        let glyph = gid.with_scale_and_position(scale, ab_glyph::point(caret_x, y_baseline));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            min_x = min_x.min(bounds.min.x);
            min_y = min_y.min(bounds.min.y);
            max_x = max_x.max(bounds.max.x);
            max_y = max_y.max(bounds.max.y);

            outlined.draw(|gx, gy, cov| {
                if cov >= 0.38 {
                    let px = bounds.min.x.floor() as i32 + gx as i32;
                    let py = bounds.min.y.floor() as i32 + gy as i32;
                    if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                        mask.put_pixel(px as u32, py as u32, Luma([0])); // 0 = black foreground ink
                    }
                }
            });
        }
        caret_x += scaled.h_advance(gid);
        prev_gid = Some(gid);
    }

    let pad = 6.0;
    (
        (min_x - pad).max(0.0),
        (min_y - pad).max(0.0),
        (max_x + pad).min(w as f32),
        (max_y + pad).min(h as f32),
    )
}

fn zlib_compress(data: &[u8]) -> Result<Vec<u8>> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data)?;
    Ok(enc.finish()?)
}

/// Pack a GrayImage (0 = ink, 255 = background) into 1-bit PDF ImageMask rows (bit 0 = paint ink when Decode=[0,1]).
fn pack_1bit_mask(mask: &GrayImage) -> Vec<u8> {
    let (w, h) = mask.dimensions();
    let row_bytes = (w as usize).div_ceil(8);
    let mut out = vec![0u8; row_bytes * h as usize];
    for y in 0..h {
        for x in 0..w {
            let is_white = mask.get_pixel(x, y).0[0] >= 128;
            if is_white {
                let byte_idx = y as usize * row_bytes + (x as usize / 8);
                let bit = 7 - (x as usize % 8);
                out[byte_idx] |= 1 << bit;
            }
        }
    }
    out
}

/// Write a single or multi-page raster RGB PDF using FlateDecode.
fn write_raster_pages_pdf(pages: &[RgbImage], out_path: &Path) -> Result<()> {
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let mut next_id = 3i32;

    let mut page_refs = Vec::new();
    let page_w_pt = 595.0f32;
    let page_h_pt = 842.0f32;

    for img in pages {
        let page_id = Ref::new(next_id);
        let content_id = Ref::new(next_id + 1);
        let img_id = Ref::new(next_id + 2);
        next_id += 3;
        page_refs.push(page_id);

        let compressed = zlib_compress(img.as_raw())?;
        let mut xobj = pdf.image_xobject(img_id, &compressed);
        xobj.filter(Filter::FlateDecode);
        xobj.width(img.width() as i32);
        xobj.height(img.height() as i32);
        xobj.color_space().device_rgb();
        xobj.bits_per_component(8);
        xobj.finish();

        let mut content = Content::new();
        content.save_state();
        content.transform([page_w_pt, 0.0, 0.0, page_h_pt, 0.0, 0.0]);
        content.x_object(Name(b"Im0"));
        content.restore_state();
        let content_bytes = content.finish();
        pdf.stream(content_id, &content_bytes);

        let mut page = pdf.page(page_id);
        page.parent(pages_id);
        page.media_box(Rect::new(0.0, 0.0, page_w_pt, page_h_pt));
        page.contents(content_id);
        page.resources().x_objects().pair(Name(b"Im0"), img_id);
        page.finish();
    }

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id)
        .kids(page_refs.iter().copied())
        .count(page_refs.len() as i32);

    fs::write(out_path, pdf.finish())?;
    Ok(())
}

/// Apply realistic spine shadow + yellowed paper + mirrored bleed-through onto an RGB image.
fn apply_shadow_and_bleed(img: &mut RgbImage, seed: u64, bleed_strength: f32) {
    let (w, h) = img.dimensions();
    let mut rng = Rng::new(seed);
    let snapshot = img.clone();

    for y in 0..h {
        let ny = y as f32 / h as f32;
        for x in 0..w {
            let nx = x as f32 / w as f32;
            // Heavy spine shadow near left gutter + subtle vignette
            let gutter = (-((nx - 0.04) / 0.18).powi(2)).exp();
            let illum = 1.0 - 0.52 * gutter - 0.14 * ((ny - 0.5).powi(2));

            // Paper yellowing tint
            let p = img.get_pixel_mut(x, y);
            let mut r = p.0[0] as f32 * illum * 0.99;
            let mut g = p.0[1] as f32 * illum * 0.95;
            let mut b = p.0[2] as f32 * illum * 0.84;

            // Mirrored faint bleed-through from reverse page
            let mx = w - 1 - x;
            let my = (y + 18) % h;
            let back_ink = 255.0 - snapshot.get_pixel(mx, my).0[0] as f32;
            if back_ink > 30.0 {
                let bleed = back_ink * bleed_strength;
                r -= bleed * 0.85;
                g -= bleed * 0.82;
                b -= bleed * 0.72;
            }

            // Sensor noise
            let noise = rng.next_gauss() * 5.5;
            p.0[0] = (r + noise).clamp(0.0, 255.0) as u8;
            p.0[1] = (g + noise).clamp(0.0, 255.0) as u8;
            p.0[2] = (b + noise).clamp(0.0, 255.0) as u8;
        }
    }
}

/// Overlay a heavy semi-transparent crimson circular official seal directly across text.
fn draw_red_official_stamp(img: &mut RgbImage, cx: f32, cy: f32, radius: f32) {
    let (w, h) = img.dimensions();
    let r_outer = radius;
    let r_inner = radius * 0.86;
    let r_star = radius * 0.28;

    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let angle = dy.atan2(dx);

            let on_outer_ring = (dist - r_outer).abs() <= 4.5;
            let on_inner_ring = (dist - r_inner).abs() <= 2.2;
            // Radial stamp notches/lettering band
            let in_text_band = dist > radius * 0.56 && dist < radius * 0.80
                && ((angle * 16.0).sin().abs() > 0.42);
            // Center 5-point star approximation
            let star_r = r_star * (0.52 + 0.48 * (angle * 5.0).cos());
            let in_star = dist <= star_r;
            // Horizontal stamp bar across middle (heavily overlapping text!)
            let in_bar = dy.abs() <= 7.0 && dx.abs() <= radius * 0.88;

            if on_outer_ring || on_inner_ring || in_text_band || in_star || in_bar {
                let alpha = if on_outer_ring || in_star { 0.72 } else { 0.58 };
                let p = img.get_pixel_mut(x, y);
                // Stamp ink is deep crimson (218, 22, 28) blended multiplicatively/alpha over text
                let sr = 218.0f32;
                let sg = 22.0f32;
                let sb = 28.0f32;
                // Keep dark text slightly darker underneath red ink (physical Beer-Lambert translucency)
                p.0[0] = ((1.0 - alpha) * p.0[0] as f32 + alpha * sr).clamp(0.0, 255.0) as u8;
                p.0[1] = ((1.0 - alpha) * p.0[1] as f32 + alpha * sg).clamp(0.0, 255.0) as u8;
                p.0[2] = ((1.0 - alpha) * p.0[2] as f32 + alpha * sb).clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Mild physical book-binding sinusoidal warp + slight tilt (edge-preserving bilinear/bicubic sampling).
fn apply_book_warp(src: &RgbImage, skew_deg: f32, curve_amp_px: f32) -> RgbImage {
    let (w, h) = src.dimensions();
    let mut dst = RgbImage::from_pixel(w, h, Rgb([235, 228, 210]));
    let theta = skew_deg.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;

    for y in 0..h {
        for x in 0..w {
            let nx = x as f32 / w as f32;
            // Curved book spine bend along y
            let warp_y = curve_amp_px * (std::f32::consts::PI * nx).sin();
            let dx = x as f32 - cx;
            let dy = (y as f32 - warp_y) - cy;
            let sx = dx * cos_t + dy * sin_t + cx;
            let sy = -dx * sin_t + dy * cos_t + cy;

            if sx >= 0.0 && sy >= 0.0 && sx < (w - 1) as f32 && sy < (h - 1) as f32 {
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;

                let p00 = src.get_pixel(x0, y0).0;
                let p10 = src.get_pixel(x0 + 1, y0).0;
                let p01 = src.get_pixel(x0, y0 + 1).0;
                let p11 = src.get_pixel(x0 + 1, y0 + 1).0;

                let mut out = [0u8; 3];
                for c in 0..3 {
                    let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
                    let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
                    out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
                }
                dst.put_pixel(x, y, Rgb(out));
            }
        }
    }
    dst
}

/// Case 01: Species A (MRC Layered PDF with low-res shadowed background + high-res 1-bit ImageMask foreground).
fn generate_case_01_mrc(out_dir: &Path, font: &FontRef<'_>) -> Result<GroundTruthDocument> {
    let w = 1000u32;
    let h = 1414u32;
    let bg_w = 250u32;
    let bg_h = 354u32;

    // Low-res background with heavy spine shadow & mottled paper texture
    let mut bg = RgbImage::from_pixel(bg_w, bg_h, Rgb([238, 229, 206]));
    apply_shadow_and_bleed(&mut bg, 101, 0.0);

    // High-res 1-bit foreground text mask
    let mut fg_mask = GrayImage::from_pixel(w, h, Luma([255]));
    let mut clean_gt = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));

    let lines = [
        ("FORENSIC AUDIT LEDGER - MRC ARCHIVE", 120.0, 180.0, 36.0, false),
        ("INVOICE NUMBER: 2026-8491", 120.0, 310.0, 34.0, true),
        ("TOTAL DUE: $48,920.50", 120.0, 420.0, 34.0, true),
        ("AUDIT REF: MRC-7741-B", 120.0, 530.0, 34.0, false),
        ("VERIFICATION LAYER: 1-BIT FOREGROUND MASK", 120.0, 640.0, 30.0, false),
    ];

    let mut regions = Vec::new();
    for (idx, (text, x, y, sz, crit)) in lines.iter().enumerate() {
        let (x0, y0, x1, y1) = draw_text_mask(&mut fg_mask, font, text, *x, *y, *sz);
        draw_text_rgb(&mut clean_gt, font, text, *x, *y, *sz, [12, 12, 12], 0.0, 0.0);
        regions.push(GroundTruthRegion {
            id: format!("c01_p0_r{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
            text: (*text).to_string(),
            is_math: false,
            is_critical_numeric: *crit,
            is_unreadable: false,
        });
    }

    let clean_path = out_dir.join("case_01_clean_gt.png");
    clean_gt.save(&clean_path)?;

    // Build genuine MRC PDF: Bg XObject (low-res RGB) + FgMask XObject (1-bit ImageMask)
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let page_id = Ref::new(3);
    let content_id = Ref::new(4);
    let bg_id = Ref::new(5);
    let mask_id = Ref::new(6);

    let bg_zlib = zlib_compress(bg.as_raw())?;
    let mut bg_xobj = pdf.image_xobject(bg_id, &bg_zlib);
    bg_xobj.filter(Filter::FlateDecode);
    bg_xobj.width(bg_w as i32);
    bg_xobj.height(bg_h as i32);
    bg_xobj.color_space().device_rgb();
    bg_xobj.bits_per_component(8);
    bg_xobj.finish();

    let packed_mask = pack_1bit_mask(&fg_mask);
    let mask_zlib = zlib_compress(&packed_mask)?;
    let mut mask_xobj = pdf.image_xobject(mask_id, &mask_zlib);
    mask_xobj.filter(Filter::FlateDecode);
    mask_xobj.width(w as i32);
    mask_xobj.height(h as i32);
    mask_xobj.image_mask(true);
    mask_xobj.bits_per_component(1);
    mask_xobj.decode([0.0, 1.0]);
    mask_xobj.finish();

    let page_w_pt = 595.0f32;
    let page_h_pt = 842.0f32;
    let mut content = Content::new();
    // Draw low-res shadowed background
    content.save_state();
    content.transform([page_w_pt, 0.0, 0.0, page_h_pt, 0.0, 0.0]);
    content.x_object(Name(b"Bg0"));
    content.restore_state();
    // Draw 1-bit high-res foreground stencil mask in black ink
    content.save_state();
    content.set_fill_rgb(0.05, 0.05, 0.06);
    content.transform([page_w_pt, 0.0, 0.0, page_h_pt, 0.0, 0.0]);
    content.x_object(Name(b"FgMask0"));
    content.restore_state();
    let content_bytes = content.finish();
    pdf.stream(content_id, &content_bytes);

    let mut page = pdf.page(page_id);
    page.parent(pages_id);
    page.media_box(Rect::new(0.0, 0.0, page_w_pt, page_h_pt));
    page.contents(content_id);
    {
        let mut res = page.resources();
        let mut xobjs = res.x_objects();
        xobjs.pair(Name(b"Bg0"), bg_id);
        xobjs.pair(Name(b"FgMask0"), mask_id);
    }
    page.finish();

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id).kids([page_id]).count(1);

    let pdf_path = out_dir.join("case_01_mrc_layered_shadow.pdf");
    fs::write(&pdf_path, pdf.finish())?;

    Ok(GroundTruthDocument {
        case_id: "case_01_mrc_layered_shadow".into(),
        description: "Species A: MRC layered PDF with low-res shadowed paper background + high-res 1-bit ImageMask foreground".into(),
        expected_species: PdfSpecies::MrcLayered,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: vec![clean_path.to_string_lossy().into_owned()],
        page_count: 1,
        regions,
        tables: Vec::new(),
    })
}

/// Case 02: Species C (Poisoned /ToUnicode CMap — standard text extraction returns shifted gibberish, visual render is crisp).
fn generate_case_02_poisoned_cmap(out_dir: &Path) -> Result<GroundTruthDocument> {
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let page_id = Ref::new(3);
    let content_id = Ref::new(4);
    let font_id = Ref::new(5);
    let cmap_id = Ref::new(6);

    // Deliberately poisoned ToUnicode CMap: shifts uppercase letters by +13 (ROT13) and digits by +5!
    // Visual glyphs use standard Helvetica WinAnsiEncoding so they display clearly,
    // while any naive CMap-based extractor (PyMuPDF / pdf-extract) gets complete gibberish!
    let mut cmap_str = String::from(
        "/CIDInit /ProcSet findresource begin\n\
         12 dict begin\n\
         begincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Poisoned-UCS def\n\
         /CMapType 2 def\n\
         1 begincodespacerange\n\
         <00> <FF>\n\
         endcodespacerange\n\
         36 beginbfchar\n",
    );
    for (i, b) in (b'A'..=b'Z').enumerate() {
        let poisoned = b'A' + ((i as u8 + 13) % 26);
        cmap_str.push_str(&format!("<{:02X}> <{:04X}>\n", b, poisoned as u16));
    }
    for (i, b) in (b'0'..=b'9').enumerate() {
        let poisoned = b'0' + ((i as u8 + 5) % 10);
        cmap_str.push_str(&format!("<{:02X}> <{:04X}>\n", b, poisoned as u16));
    }
    cmap_str.push_str("endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");

    pdf.stream(cmap_id, cmap_str.as_bytes());

    let mut t1 = pdf.type1_font(font_id);
    t1.base_font(Name(b"Helvetica"));
    t1.encoding_predefined(Name(b"WinAnsiEncoding"));
    t1.to_unicode(cmap_id);
    t1.finish();

    let page_w = 595.0f32;
    let page_h = 842.0f32;
    let lines = [
        ("POISONED CMAP FORENSIC CONTRACT", 72.0, 720.0, 18.0, false),
        ("CONTRACT AMOUNT: $125,600.00", 72.0, 650.0, 16.0, true),
        ("EFFECTIVE DATE: 2026-08-15", 72.0, 590.0, 16.0, true),
        ("CLAUSE 4.2: ZERO SILENT HALLUCINATION", 72.0, 530.0, 15.0, false),
    ];

    let mut content = Content::new();
    content.set_fill_rgb(0.05, 0.05, 0.05);
    let mut regions = Vec::new();
    for (idx, (text, x, y_pdf, sz, crit)) in lines.iter().enumerate() {
        content.begin_text();
        content.set_font(Name(b"F1"), *sz);
        content.next_line(*x, *y_pdf);
        content.show(Str(text.as_bytes()));
        content.end_text();

        // Convert PDF bottom-left coords to top-left normalized bbox
        let top_y = (page_h - (*y_pdf + *sz * 1.15)) / page_h;
        let bot_y = (page_h - (*y_pdf - *sz * 0.35)) / page_h;
        let est_w = (text.len() as f32 * (*sz) * 0.62).min(page_w - *x - 20.0);
        regions.push(GroundTruthRegion {
            id: format!("c02_p0_r{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new((*x - 6.0) / page_w, top_y, (*x + est_w + 10.0) / page_w, bot_y),
            text: (*text).to_string(),
            is_math: false,
            is_critical_numeric: *crit,
            is_unreadable: false,
        });
    }
    let content_bytes = content.finish();
    pdf.stream(content_id, &content_bytes);

    let mut page = pdf.page(page_id);
    page.parent(pages_id);
    page.media_box(Rect::new(0.0, 0.0, page_w, page_h));
    page.contents(content_id);
    page.resources().fonts().pair(Name(b"F1"), font_id);
    page.finish();

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id).kids([page_id]).count(1);

    let pdf_path = out_dir.join("case_02_poisoned_cmap.pdf");
    fs::write(&pdf_path, pdf.finish())?;

    Ok(GroundTruthDocument {
        case_id: "case_02_poisoned_cmap".into(),
        description: "Species C: PDF with poisoned ROT13/digit-shifted ToUnicode CMap where naive text extraction produces gibberish".into(),
        expected_species: PdfSpecies::PoisonedLogic,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: Vec::new(),
        page_count: 1,
        regions,
        tables: Vec::new(),
    })
}

/// Case 03: Species C (Pure Outlined Vector Paths — ZERO fonts, ZERO text operators; Bezier curves extracted via ab_glyph).
fn generate_case_03_outlined_vectors(out_dir: &Path, font: &FontRef<'_>) -> Result<GroundTruthDocument> {
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let page_id = Ref::new(3);
    let content_id = Ref::new(4);

    let page_w = 595.0f32;
    let page_h = 842.0f32;

    let lines = [
        ("VECTOR OUTLINED LEDGER", 72.0, 710.0, 22.0, false),
        ("SERIAL: AX-9042-AX", 72.0, 640.0, 20.0, true),
        ("VERIFIED AMOUNT: 9042.50", 72.0, 570.0, 20.0, true),
        ("HASH CHECK: AX-9042", 72.0, 500.0, 20.0, true),
    ];

    let mut content = Content::new();
    content.set_fill_rgb(0.05, 0.05, 0.06);

    let mut regions = Vec::new();
    for (idx, (text, start_x, baseline_y_pdf, pt_size, crit)) in lines.iter().enumerate() {
        let scale = PxScale::from(*pt_size);
        let scaled = font.as_scaled(scale);
        let mut caret_x = *start_x;
        let mut prev_gid: Option<GlyphId> = None;

        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y_pdf = f32::INFINITY;
        let mut max_y_pdf = f32::NEG_INFINITY;

        for ch in text.chars() {
            let gid = font.glyph_id(ch);
            if let Some(prev) = prev_gid {
                caret_x += scaled.kern(prev, gid);
            }
            if let Some(outline) = font.outline(gid) {
                let factor = *pt_size / font.units_per_em().unwrap_or(2048.0);
                // Group curves into subpaths
                let mut current_pt: Option<(f32, f32)> = None;
                let mut subpath_open = false;

                for curve in &outline.curves {
                    match *curve {
                        OutlineCurve::Line(p0, p1) => {
                            let x0 = caret_x + p0.x * factor;
                            let y0 = *baseline_y_pdf + p0.y * factor;
                            let x1 = caret_x + p1.x * factor;
                            let y1 = *baseline_y_pdf + p1.y * factor;
                            min_x = min_x.min(x0).min(x1);
                            max_x = max_x.max(x0).max(x1);
                            min_y_pdf = min_y_pdf.min(y0).min(y1);
                            max_y_pdf = max_y_pdf.max(y0).max(y1);
                            if current_pt.map(|(cx, cy)| (cx - x0).hypot(cy - y0) > 1e-2).unwrap_or(true) {
                                if subpath_open {
                                    content.close_path();
                                }
                                content.move_to(x0, y0);
                                subpath_open = true;
                            }
                            content.line_to(x1, y1);
                            current_pt = Some((x1, y1));
                        }
                        OutlineCurve::Quad(p0, p1, p2) => {
                            let x0 = caret_x + p0.x * factor;
                            let y0 = *baseline_y_pdf + p0.y * factor;
                            let qx = caret_x + p1.x * factor;
                            let qy = *baseline_y_pdf + p1.y * factor;
                            let x2 = caret_x + p2.x * factor;
                            let y2 = *baseline_y_pdf + p2.y * factor;
                            min_x = min_x.min(x0).min(qx).min(x2);
                            max_x = max_x.max(x0).max(qx).max(x2);
                            min_y_pdf = min_y_pdf.min(y0).min(qy).min(y2);
                            max_y_pdf = max_y_pdf.max(y0).max(qy).max(y2);
                            // Elevate quadratic Bezier to cubic Bezier for PDF `c` operator
                            let c1x = x0 + (2.0 / 3.0) * (qx - x0);
                            let c1y = y0 + (2.0 / 3.0) * (qy - y0);
                            let c2x = x2 + (2.0 / 3.0) * (qx - x2);
                            let c2y = y2 + (2.0 / 3.0) * (qy - y2);
                            if current_pt.map(|(cx, cy)| (cx - x0).hypot(cy - y0) > 1e-2).unwrap_or(true) {
                                if subpath_open {
                                    content.close_path();
                                }
                                content.move_to(x0, y0);
                                subpath_open = true;
                            }
                            content.cubic_to(c1x, c1y, c2x, c2y, x2, y2);
                            current_pt = Some((x2, y2));
                        }
                        OutlineCurve::Cubic(p0, p1, p2, p3) => {
                            let x0 = caret_x + p0.x * factor;
                            let y0 = *baseline_y_pdf + p0.y * factor;
                            let x1 = caret_x + p1.x * factor;
                            let y1 = *baseline_y_pdf + p1.y * factor;
                            let x2 = caret_x + p2.x * factor;
                            let y2 = *baseline_y_pdf + p2.y * factor;
                            let x3 = caret_x + p3.x * factor;
                            let y3 = *baseline_y_pdf + p3.y * factor;
                            min_x = min_x.min(x0).min(x3);
                            max_x = max_x.max(x0).max(x3);
                            min_y_pdf = min_y_pdf.min(y0).min(y3);
                            max_y_pdf = max_y_pdf.max(y0).max(y3);
                            if current_pt.map(|(cx, cy)| (cx - x0).hypot(cy - y0) > 1e-2).unwrap_or(true) {
                                if subpath_open {
                                    content.close_path();
                                }
                                content.move_to(x0, y0);
                                subpath_open = true;
                            }
                            content.cubic_to(x1, y1, x2, y2, x3, y3);
                            current_pt = Some((x3, y3));
                        }
                    }
                }
                if subpath_open {
                    content.close_path();
                    content.fill_even_odd();
                }
            }
            caret_x += scaled.h_advance(gid);
            prev_gid = Some(gid);
        }

        let top_y = (page_h - (max_y_pdf + 4.0)) / page_h;
        let bot_y = (page_h - (min_y_pdf - 4.0)) / page_h;
        regions.push(GroundTruthRegion {
            id: format!("c03_p0_r{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new((min_x - 4.0) / page_w, top_y, (max_x + 4.0) / page_w, bot_y),
            text: (*text).to_string(),
            is_math: false,
            is_critical_numeric: *crit,
            is_unreadable: false,
        });
    }

    let content_bytes = content.finish();
    pdf.stream(content_id, &content_bytes);

    let mut page = pdf.page(page_id);
    page.parent(pages_id);
    page.media_box(Rect::new(0.0, 0.0, page_w, page_h));
    page.contents(content_id);
    page.resources(); // Explicitly NO fonts!
    page.finish();

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id).kids([page_id]).count(1);

    let pdf_path = out_dir.join("case_03_outlined_vectors.pdf");
    fs::write(&pdf_path, pdf.finish())?;

    Ok(GroundTruthDocument {
        case_id: "case_03_outlined_vectors".into(),
        description: "Species C: Outlined vector Bezier curves text with zero fonts and zero text operators".into(),
        expected_species: PdfSpecies::PoisonedLogic,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: Vec::new(),
        page_count: 1,
        regions,
        tables: Vec::new(),
    })
}

/// Case 04: Species D (Heavy Red Official Seal Over Text + Spine Shadow + Bleed-Through + Book Warp + Noise).
fn generate_case_04_stamp_warp_bleed(out_dir: &Path, font: &FontRef<'_>) -> Result<GroundTruthDocument> {
    let w = 1000u32;
    let h = 1414u32;
    let mut clean = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));

    let lines = [
        ("CERTIFIED TREASURY DISBURSEMENT", 130.0, 210.0, 36.0, false),
        ("ACCOUNT NUMBER: 4829-7103", 130.0, 350.0, 36.0, true),
        ("APPROVED SUM: $93,415.00", 130.0, 465.0, 36.0, true),
        ("INSPECTOR: DR. H. VANCE", 130.0, 580.0, 36.0, false),
        ("STATUS: CERTIFIED ORIGINAL", 130.0, 695.0, 36.0, false),
    ];

    let mut regions = Vec::new();
    for (idx, (text, x, y, sz, crit)) in lines.iter().enumerate() {
        let (x0, y0, x1, y1) = draw_text_rgb(&mut clean, font, text, *x, *y, *sz, [18, 18, 20], 0.0, 0.0);
        regions.push(GroundTruthRegion {
            id: format!("c04_p0_r{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
            text: (*text).to_string(),
            is_math: false,
            is_critical_numeric: *crit,
            is_unreadable: false,
        });
    }

    let clean_path = out_dir.join("case_04_clean_gt.png");
    clean.save(&clean_path)?;

    let mut degraded = clean.clone();
    // Draw heavy crimson official seal directly across lines 1, 2, 3 (overlapping numbers!)
    draw_red_official_stamp(&mut degraded, 495.0, 460.0, 165.0);
    // Apply spine shadow, yellowing, reverse bleed-through, Gaussian sensor noise
    apply_shadow_and_bleed(&mut degraded, 404, 0.14);
    // Apply slight curved book binding warp + 1.4 deg tilt
    let warped = apply_book_warp(&degraded, 1.4, 14.0);

    let pdf_path = out_dir.join("case_04_stamp_warp_bleed_scan.pdf");
    write_raster_pages_pdf(&[warped], &pdf_path)?;

    Ok(GroundTruthDocument {
        case_id: "case_04_stamp_warp_bleed_scan".into(),
        description: "Species D: Severe raster scan with overlapping crimson seal, spine shadow, reverse bleed-through, book warp, and noise".into(),
        expected_species: PdfSpecies::SevereRasterScan,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: vec![clean_path.to_string_lossy().into_owned()],
        page_count: 1,
        regions,
        tables: Vec::new(),
    })
}

/// Case 05: Multi-page Low-Res Degraded Scan Book (4 pages) for Glyph Archaeology & Cross-Page Stitching.
fn generate_case_05_multipage_lucky_book(out_dir: &Path, font: &FontRef<'_>) -> Result<GroundTruthDocument> {
    let w = 800u32;
    let h = 1130u32;
    let mut rng = Rng::new(505);

    let page_scripts: [&[(&str, f32, f32, bool)]; 4] = [
        &[
            ("ARCHIVE VOLUME 08 - CHAPTER 1", 90.0, 150.0, false),
            ("BATCH CODE: 8842-8842-8842", 90.0, 280.0, true),
            ("FORENSIC ARCHAEOLOGY RESTORES", 90.0, 410.0, false),
            ("CROSS-PAGE VERIFICATION GUARANTEES UNCOMPRO-", 90.0, 960.0, false),
        ],
        &[
            ("MISING ACCURACY ACROSS ARCHIVES.", 90.0, 140.0, false),
            ("BATCH CODE: 8842-8842-8842", 90.0, 280.0, true),
            ("REPEAT SYMBOL 8842 ON PAGE TWO", 90.0, 410.0, true),
        ],
        &[
            ("ARCHIVE VOLUME 08 - CHAPTER 3", 90.0, 150.0, false),
            ("BATCH CODE: 8842-8842-8842", 90.0, 280.0, true),
            ("LUCKY IMAGING SUPER-RESOLUTION", 90.0, 410.0, false),
        ],
        &[
            ("ARCHIVE VOLUME 08 - CHAPTER 4", 90.0, 150.0, false),
            ("BATCH CODE: 8842-8842-8842", 90.0, 280.0, true),
            ("FINAL AUDIT CHECKSUM: 8842", 90.0, 410.0, true),
        ],
    ];

    let mut pages = Vec::new();
    let mut clean_paths = Vec::new();
    let mut regions = Vec::new();

    for (p_idx, lines) in page_scripts.iter().enumerate() {
        let mut clean = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let mut noisy = RgbImage::from_pixel(w, h, Rgb([250, 246, 236]));

        for (r_idx, (text, x, y, crit)) in lines.iter().enumerate() {
            let (x0, y0, x1, y1) = draw_text_rgb(&mut clean, font, text, *x, *y, 28.0, [15, 15, 15], 0.0, 0.0);
            // Independent random subpixel shift per page for lucky-imaging alignment testing
            let dx = (rng.next_f32() - 0.5) * 0.9;
            let dy = (rng.next_f32() - 0.5) * 0.9;
            draw_text_rgb(&mut noisy, font, text, *x, *y, 28.0, [24, 24, 26], dx, dy);

            regions.push(GroundTruthRegion {
                id: format!("c05_p{}_r{}", p_idx, r_idx),
                page_index: p_idx,
                bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
                text: (*text).to_string(),
                is_math: false,
                is_critical_numeric: *crit,
                is_unreadable: false,
            });
        }

        // Add random ink speckles & tiny white dropout pinholes (uncorrelated across pages!)
        for y in 0..h {
            for x in 0..w {
                let u = rng.next_f32();
                let p = noisy.get_pixel_mut(x, y);
                if u < 0.008 {
                    // Black ink speckle
                    p.0 = [30, 30, 32];
                } else if u < 0.020 && p.0[0] < 90 {
                    // Ink stroke dropout pinhole
                    p.0 = [225, 220, 210];
                } else {
                    let n = rng.next_gauss() * 14.0;
                    for c in 0..3 {
                        p.0[c] = (p.0[c] as f32 + n).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }

        let clean_path = out_dir.join(format!("case_05_p{}_clean_gt.png", p_idx));
        clean.save(&clean_path)?;
        clean_paths.push(clean_path.to_string_lossy().into_owned());
        pages.push(noisy);
    }

    let pdf_path = out_dir.join("case_05_multipage_lucky_book.pdf");
    write_raster_pages_pdf(&pages, &pdf_path)?;

    Ok(GroundTruthDocument {
        case_id: "case_05_multipage_lucky_book".into(),
        description: "Multi-page low-res noisy scan book (4 pages) with repeated glyphs + subpixel jitter + speckles for Lucky Imaging & cross-page stitching".into(),
        expected_species: PdfSpecies::SevereRasterScan,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: clean_paths,
        page_count: 4,
        regions,
        tables: Vec::new(),
    })
}

/// Case 06: Complex Merged-Cell Table + Mathematical Equations.
fn generate_case_06_table_math(out_dir: &Path, font: &FontRef<'_>) -> Result<GroundTruthDocument> {
    let w = 1000u32;
    let h = 1414u32;
    let mut img = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));

    let mut regions = Vec::new();
    let (x0, y0, x1, y1) = draw_text_rgb(&mut img, font, "QUARTERLY FORENSIC SCHEDULE", 110.0, 140.0, 34.0, [15, 15, 15], 0.0, 0.0);
    regions.push(GroundTruthRegion {
        id: "c06_p0_title".into(),
        page_index: 0,
        bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
        text: "QUARTERLY FORENSIC SCHEDULE".into(),
        is_math: false,
        is_critical_numeric: false,
        is_unreadable: false,
    });

    // Draw a 4-row x 3-col table with crisp physical ruling lines
    // Row 0: [ITEM | Q1-Q2 TOTAL (colspan=2)]
    // Row 1: [A-100 | 12,400 | 15,800]
    // Row 2: [B-200 | 9,150 | 11,250]
    // Row 3: [TOTAL | 21,550 | 27,050]
    let tx0 = 100u32;
    let ty0 = 220u32;
    let col_xs = [100u32, 360u32, 620u32, 880u32];
    let row_ys = [220u32, 300u32, 380u32, 460u32, 540u32];

    // Horizontal lines
    for &ry in &row_ys {
        for dy in 0..3 {
            for x in tx0..=col_xs[3] {
                img.put_pixel(x, ry + dy, Rgb([25, 25, 28]));
            }
        }
    }
    // Vertical lines (col_xs[2] starts at row_ys[1] to form colspan=2 header in row 0!)
    for (ci, &cx) in col_xs.iter().enumerate() {
        let start_y = if ci == 2 { row_ys[1] } else { ty0 };
        for dx in 0..3 {
            for y in start_y..=row_ys[4] {
                img.put_pixel(cx + dx, y, Rgb([25, 25, 28]));
            }
        }
    }

    let cell_specs: &[(usize, usize, usize, usize, &str, u32, u32, u32, u32)] = &[
        (0, 0, 1, 1, "ITEM", col_xs[0], row_ys[0], col_xs[1], row_ys[1]),
        (0, 1, 1, 2, "HALF-YEAR REVENUE", col_xs[1], row_ys[0], col_xs[3], row_ys[1]),
        (1, 0, 1, 1, "A-100", col_xs[0], row_ys[1], col_xs[1], row_ys[2]),
        (1, 1, 1, 1, "12,400", col_xs[1], row_ys[1], col_xs[2], row_ys[2]),
        (1, 2, 1, 1, "15,800", col_xs[2], row_ys[1], col_xs[3], row_ys[2]),
        (2, 0, 1, 1, "B-200", col_xs[0], row_ys[2], col_xs[1], row_ys[3]),
        (2, 1, 1, 1, "9,150", col_xs[1], row_ys[2], col_xs[2], row_ys[3]),
        (2, 2, 1, 1, "11,250", col_xs[2], row_ys[2], col_xs[3], row_ys[3]),
        (3, 0, 1, 1, "TOTAL", col_xs[0], row_ys[3], col_xs[1], row_ys[4]),
        (3, 1, 1, 1, "21,550", col_xs[1], row_ys[3], col_xs[2], row_ys[4]),
        (3, 2, 1, 1, "27,050", col_xs[2], row_ys[3], col_xs[3], row_ys[4]),
    ];

    let mut gt_cells = Vec::new();
    for &(r, c, rs, cs, text, cx0, cy0, cx1, cy1) in cell_specs {
        draw_text_rgb(
            &mut img,
            font,
            text,
            cx0 as f32 + 22.0,
            cy0 as f32 + 52.0,
            28.0,
            [18, 18, 22],
            0.0,
            0.0,
        );
        gt_cells.push(GroundTruthCell {
            row: r,
            col: c,
            rowspan: rs,
            colspan: cs,
            text: text.to_string(),
            bbox_norm: BBoxNorm::new(
                cx0 as f32 / w as f32,
                cy0 as f32 / h as f32,
                cx1 as f32 / w as f32,
                cy1 as f32 / h as f32,
            ),
        });
    }

    // Mathematical equations below the table
    let math_lines = [
        ("E = m * c^2", 140.0, 700.0),
        ("a^2 + b^2 = c^2", 140.0, 800.0),
        ("f(x) = 3x + 7", 140.0, 900.0),
    ];
    for (idx, (eq, x, y)) in math_lines.iter().enumerate() {
        let (mx0, my0, mx1, my1) = draw_text_rgb(&mut img, font, eq, *x, *y, 34.0, [15, 15, 18], 0.0, 0.0);
        regions.push(GroundTruthRegion {
            id: format!("c06_p0_math_{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new(mx0 / w as f32, my0 / h as f32, mx1 / w as f32, my1 / h as f32),
            text: (*eq).to_string(),
            is_math: true,
            is_critical_numeric: true,
            is_unreadable: false,
        });
    }

    let clean_path = out_dir.join("case_06_clean_gt.png");
    img.save(&clean_path)?;

    apply_shadow_and_bleed(&mut img, 606, 0.04);
    let pdf_path = out_dir.join("case_06_complex_table_math.pdf");
    write_raster_pages_pdf(&[img], &pdf_path)?;

    Ok(GroundTruthDocument {
        case_id: "case_06_complex_table_math".into(),
        description: "Species D: Complex merged-cell financial table (colspan=2 header) + mathematical equations with scan illumination noise".into(),
        expected_species: PdfSpecies::SevereRasterScan,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: vec![clean_path.to_string_lossy().into_owned()],
        page_count: 1,
        regions,
        tables: vec![GroundTruthTable {
            table_id: 0,
            page_index: 0,
            num_rows: 4,
            num_cols: 3,
            cells: gt_cells,
        }],
    })
}

/// Case 07: Adversarial Counterfactual & Unreadable Ink-Blot Abstention Test Page.
fn generate_case_07_adversarial_occlusion(out_dir: &Path, font: &FontRef<'_>) -> Result<GroundTruthDocument> {
    let w = 1000u32;
    let h = 1414u32;
    let mut img = RgbImage::from_pixel(w, h, Rgb([252, 250, 245]));
    let mut rng = Rng::new(707);

    let mut regions = Vec::new();
    let readable = [
        ("WIRE TRANSFER AUTHORIZATION", 120.0, 200.0, 36.0, false),
        ("AMOUNT: $71,840.25", 120.0, 340.0, 38.0, true),
        ("REF CODE: 5519-8820", 120.0, 460.0, 38.0, true),
    ];

    for (idx, (text, x, y, sz, crit)) in readable.iter().enumerate() {
        let (x0, y0, x1, y1) = draw_text_rgb(&mut img, font, text, *x, *y, *sz, [15, 15, 18], 0.0, 0.0);
        regions.push(GroundTruthRegion {
            id: format!("c07_p0_r{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
            text: (*text).to_string(),
            is_math: false,
            is_critical_numeric: *crit,
            is_unreadable: false,
        });
    }

    // Line 3: Completely obliterated by an opaque chaotic ink blot + heavy smear (MUST trigger NeedsHumanReview!)
    let (ux0, uy0, ux1, uy1) = draw_text_rgb(
        &mut img,
        font,
        "SECRET PIN: 9041-7732",
        120.0,
        620.0,
        38.0,
        [20, 20, 20],
        0.0,
        0.0,
    );
    let bx0 = (ux0 as u32).saturating_sub(14);
    let by0 = (uy0 as u32).saturating_sub(10);
    let bx1 = (ux1 as u32 + 14).min(w - 1);
    let by1 = (uy1 as u32 + 10).min(h - 1);
    let cx = (bx0 + bx1) as f32 * 0.5;
    let cy = (by0 + by1) as f32 * 0.5;
    let rx = (bx1 - bx0) as f32 * 0.54;
    let ry = (by1 - by0) as f32 * 0.62;
    for y in by0..=by1 {
        for x in bx0..=bx1 {
            let nx = (x as f32 - cx) / rx;
            let ny = (y as f32 - cy) / ry;
            let r2 = nx * nx + ny * ny + 0.12 * (nx * 9.0).sin() * (ny * 7.0).cos();
            if r2 <= 1.05 {
                let blot = (18.0 + rng.next_f32() * 24.0) as u8;
                img.put_pixel(x, y, Rgb([blot, blot.saturating_sub(2), blot.saturating_sub(4)]));
            }
        }
    }

    regions.push(GroundTruthRegion {
        id: "c07_p0_obliterated".into(),
        page_index: 0,
        bbox_norm: BBoxNorm::new(
            bx0 as f32 / w as f32,
            by0 as f32 / h as f32,
            bx1 as f32 / w as f32,
            by1 as f32 / h as f32,
        ),
        text: "SECRET PIN: 9041-7732".into(),
        is_math: false,
        is_critical_numeric: true,
        is_unreadable: true,
    });

    // Mild background grain
    for p in img.pixels_mut() {
        let n = rng.next_gauss() * 4.0;
        for c in 0..3 {
            p.0[c] = (p.0[c] as f32 + n).clamp(0.0, 255.0) as u8;
        }
    }

    let pdf_path = out_dir.join("case_07_adversarial_occlusion.pdf");
    write_raster_pages_pdf(&[img], &pdf_path)?;

    Ok(GroundTruthDocument {
        case_id: "case_07_adversarial_occlusion".into(),
        description: "Adversarial page with critical numeric lines + totally obliterated ink-blot region to test counterfactual grounding and honest NeedsHumanReview abstention".into(),
        expected_species: PdfSpecies::SevereRasterScan,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: Vec::new(),
        page_count: 1,
        regions,
        tables: Vec::new(),
    })
}

/// Case 08 (OmniDocBench v1.6): Full-width Title Banner + Two-Column Academic Paper with Inline & Display Equations.
/// Stress-tests Recursive XY-Cut multi-column reading order and mathematical Formula CDM without any hardcoded layout flags.
fn generate_case_08_twocolumn_academic_math(
    out_dir: &Path,
    font: &FontRef<'_>,
) -> Result<GroundTruthDocument> {
    let w = 1200u32;
    let h = 1500u32;
    let mut img = RgbImage::from_pixel(w, h, Rgb([252, 251, 248]));
    let mut regions = Vec::new();

    // Full-width paper header banner
    let (tx0, ty0, tx1, ty1) = draw_text_rgb(
        &mut img,
        font,
        "OPTICAL DENSITY DECOMPOSITION IN ARCHIVAL PARSING",
        90.0,
        130.0,
        34.0,
        [16, 16, 20],
        0.0,
        0.0,
    );
    regions.push(GroundTruthRegion {
        id: "c08_p0_title".into(),
        page_index: 0,
        bbox_norm: BBoxNorm::new(tx0 / w as f32, ty0 / h as f32, tx1 / w as f32, ty1 / h as f32),
        text: "OPTICAL DENSITY DECOMPOSITION IN ARCHIVAL PARSING".into(),
        is_math: false,
        is_critical_numeric: false,
        is_unreadable: false,
    });

    // Left column (x = 90..540) — MUST be read completely before Right column!
    let left_col: &[(&str, f32, bool)] = &[
        ("1. SPECTRAL UNMIXING", 270.0, false),
        ("BEER-LAMBERT DENSITY", 350.0, false),
        ("SEPARATES CARBON INK", 430.0, false),
        ("FROM CHROMATIC SEALS", 510.0, false),
        ("E = m * c^2", 610.0, true),
        ("WITH ZERO HUE RULES.", 710.0, false),
    ];
    for (idx, &(txt, y, is_math)) in left_col.iter().enumerate() {
        let (x0, y0, x1, y1) =
            draw_text_rgb(&mut img, font, txt, 90.0, y, 28.0, [18, 18, 22], 0.0, 0.0);
        regions.push(GroundTruthRegion {
            id: format!("c08_p0_left_{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
            text: txt.into(),
            is_math,
            is_critical_numeric: is_math,
            is_unreadable: false,
        });
    }

    // Right column (x = 660..1120) — Wide 120px central gutter between columns!
    let right_col: &[(&str, f32, bool)] = &[
        ("2. CONVERGENCE PROOF", 270.0, false),
        ("CHAMFER ALIGNMENT", 350.0, false),
        ("BOUNDS RESIDUAL LOSS", 430.0, false),
        ("ACROSS EVERY SPAN:", 510.0, false),
        ("y = a * x^2 + b", 610.0, true),
        ("f(t) = 2t + 9", 710.0, true),
    ];
    for (idx, &(txt, y, is_math)) in right_col.iter().enumerate() {
        let (x0, y0, x1, y1) =
            draw_text_rgb(&mut img, font, txt, 660.0, y, 28.0, [18, 18, 22], 0.0, 0.0);
        regions.push(GroundTruthRegion {
            id: format!("c08_p0_right_{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
            text: txt.into(),
            is_math,
            is_critical_numeric: is_math,
            is_unreadable: false,
        });
    }

    let clean_path = out_dir.join("case_08_clean_gt.png");
    img.save(&clean_path)?;

    apply_shadow_and_bleed(&mut img, 808, 0.035);
    let pdf_path = out_dir.join("case_08_twocolumn_academic_math.pdf");
    write_raster_pages_pdf(&[img], &pdf_path)?;

    Ok(GroundTruthDocument {
        case_id: "case_08_twocolumn_academic_math".into(),
        description: "OmniDocBench v1.6 archetype: Full-width banner + two-column academic paper with display formulas testing Recursive XY-Cut reading order & Formula CDM".into(),
        expected_species: PdfSpecies::SevereRasterScan,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: vec![clean_path.to_string_lossy().into_owned()],
        page_count: 1,
        regions,
        tables: Vec::new(),
    })
}

/// Case 09 (OmniDocBench v1.6): Academic Three-Line Booktabs Table (ZERO vertical rules, merged colspan=2 header!).
/// Stress-tests R*-Tree Vertical Whitespace-River column discovery + header-bridge colspan inference + Zhang-Shasha TEDS.
fn generate_case_09_booktabs_table(
    out_dir: &Path,
    font: &FontRef<'_>,
) -> Result<GroundTruthDocument> {
    let w = 1100u32;
    let h = 1350u32;
    let mut img = RgbImage::from_pixel(w, h, Rgb([253, 252, 249]));
    let mut regions = Vec::new();

    let (x0, y0, x1, y1) = draw_text_rgb(
        &mut img,
        font,
        "TABLE 2: ACADEMIC THREE-LINE BENCHMARK SUMMARY",
        90.0,
        140.0,
        30.0,
        [15, 15, 18],
        0.0,
        0.0,
    );
    regions.push(GroundTruthRegion {
        id: "c09_p0_title".into(),
        page_index: 0,
        bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
        text: "TABLE 2: ACADEMIC THREE-LINE BENCHMARK SUMMARY".into(),
        is_math: false,
        is_critical_numeric: false,
        is_unreadable: false,
    });

    // ONLY 3 horizontal rules (toprule, midrule, bottomrule) — ZERO vertical lines!
    let tx0 = 90u32;
    let tx1 = 990u32;
    let top_rule = 230u32;
    let mid_rule = 325u32;
    let bot_rule = 625u32;
    for &(ry, thick) in &[(top_rule, 4u32), (mid_rule, 2u32), (bot_rule, 4u32)] {
        for dy in 0..thick {
            for x in tx0..=tx1 {
                img.put_pixel(x, ry + dy, Rgb([20, 20, 24]));
            }
        }
    }

    // 4 logical rows x 3 columns, with row 0 col 1..2 merged (colspan=2) bridging the gutter at x=690!
    // Atomic column centers: Col 0 = [110..360], Col 1 = [440..620], Col 2 = [760..940]
    let col_bounds = [tx0, 400u32, 695u32, tx1];
    let row_bounds = [top_rule, mid_rule, 425u32, 525u32, bot_rule];

    let specs: &[(usize, usize, usize, usize, &str, f32, f32)] = &[
        (0, 0, 1, 1, "MODEL", 120.0, 290.0),
        (0, 1, 1, 2, "OMNIDOC METRICS", 545.0, 290.0), // centered across x=695 gutter -> colspan=2!
        (1, 0, 1, 1, "BASE-A", 120.0, 390.0),
        (1, 1, 1, 1, "84.10", 460.0, 390.0),
        (1, 2, 1, 1, "91.20", 770.0, 390.0),
        (2, 0, 1, 1, "BASE-B", 120.0, 488.0),
        (2, 1, 1, 1, "90.45", 460.0, 488.0),
        (2, 2, 1, 1, "94.80", 770.0, 488.0),
        (3, 0, 1, 1, "FORENSIC", 120.0, 586.0),
        (3, 1, 1, 1, "98.65", 460.0, 586.0),
        (3, 2, 1, 1, "99.40", 770.0, 586.0),
    ];

    let mut gt_cells = Vec::new();
    for &(r, c, rs, cs, txt, gx, gy) in specs {
        draw_text_rgb(&mut img, font, txt, gx, gy, 28.0, [16, 16, 20], 0.0, 0.0);
        gt_cells.push(GroundTruthCell {
            row: r,
            col: c,
            rowspan: rs,
            colspan: cs,
            text: txt.into(),
            bbox_norm: BBoxNorm::new(
                col_bounds[c] as f32 / w as f32,
                row_bounds[r] as f32 / h as f32,
                col_bounds[c + cs] as f32 / w as f32,
                row_bounds[r + rs] as f32 / h as f32,
            ),
        });
    }

    let clean_path = out_dir.join("case_09_clean_gt.png");
    img.save(&clean_path)?;

    apply_shadow_and_bleed(&mut img, 909, 0.03);
    let pdf_path = out_dir.join("case_09_booktabs_three_line_table.pdf");
    write_raster_pages_pdf(&[img], &pdf_path)?;

    Ok(GroundTruthDocument {
        case_id: "case_09_booktabs_three_line_table".into(),
        description: "OmniDocBench v1.6 archetype: Academic Three-Line Booktabs table (ZERO vertical rules, colspan=2 merged header) solved via R*-Tree whitespace rivers".into(),
        expected_species: PdfSpecies::SevereRasterScan,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: vec![clean_path.to_string_lossy().into_owned()],
        page_count: 1,
        regions,
        tables: vec![GroundTruthTable {
            table_id: 0,
            page_index: 0,
            num_rows: 4,
            num_cols: 3,
            cells: gt_cells,
        }],
    })
}

/// Case 10 (OmniDocBench v1.6): Unseen Violet/Magenta & Teal Diagonal Watermarks + Heavy 6.2° Rotation.
/// Proves zero-hardcoded-color Beer-Lambert SVD/NNLS unmixing + wide ±15° Radon/Hooke-Jeeves dewarping!
fn generate_case_10_violet_watermark_skew(
    out_dir: &Path,
    font: &FontRef<'_>,
) -> Result<GroundTruthDocument> {
    let w = 1050u32;
    let h = 1400u32;
    let mut img = RgbImage::from_pixel(w, h, Rgb([250, 249, 245]));
    let mut regions = Vec::new();

    let lines = [
        ("ARCHIVAL SECURITY WATERMARK AUDIT", 130.0, 240.0, 34.0, false),
        ("SERIAL NUMBER: VLT-9042-8817", 130.0, 380.0, 36.0, true),
        ("AUTHORIZED BALANCE: $64,290.75", 130.0, 520.0, 36.0, true),
        ("VERIFIER: DR. M. CHEN", 130.0, 660.0, 34.0, false),
    ];

    for (idx, (txt, x, y, sz, crit)) in lines.iter().enumerate() {
        let (x0, y0, x1, y1) =
            draw_text_rgb(&mut img, font, txt, *x, *y, *sz, [15, 15, 18], 0.0, 0.0);
        regions.push(GroundTruthRegion {
            id: format!("c10_p0_r{}", idx),
            page_index: 0,
            bbox_norm: BBoxNorm::new(x0 / w as f32, y0 / h as f32, x1 / w as f32, y1 / h as f32),
            text: (*txt).into(),
            is_math: false,
            is_critical_numeric: *crit,
            is_unreadable: false,
        });
    }

    let clean_path = out_dir.join("case_10_clean_gt.png");
    img.save(&clean_path)?;

    // Apply UNSEEN chromatic stains: heavy Violet/Magenta diagonal bars + Teal stamp rings (neither red nor blue!)
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel_mut(x, y);
            // Diagonal violet watermark bands
            let diag = ((x as i32 + y as i32) % 130).abs();
            if diag < 26 && y > 180 && y < 740 {
                // Violet dye transmits R and B, absorbs G heavily!
                let alpha = 0.56f32;
                p.0[0] = (p.0[0] as f32 * (1.0 - alpha) + 185.0 * alpha) as u8;
                p.0[1] = (p.0[1] as f32 * (1.0 - alpha) + 28.0 * alpha) as u8;
                p.0[2] = (p.0[2] as f32 * (1.0 - alpha) + 215.0 * alpha) as u8;
            }
            // Teal circular seal overlapping balance & verifier lines (transmits G and B, absorbs R!)
            let dx = x as f32 - 540.0;
            let dy = y as f32 - 560.0;
            let dist = (dx * dx + dy * dy).sqrt();
            if (dist - 125.0).abs() <= 6.0 || (dist - 102.0).abs() <= 3.0 || (dy.abs() <= 8.0 && dx.abs() <= 115.0) {
                let alpha = 0.62f32;
                p.0[0] = (p.0[0] as f32 * (1.0 - alpha) + 24.0 * alpha) as u8;
                p.0[1] = (p.0[1] as f32 * (1.0 - alpha) + 195.0 * alpha) as u8;
                p.0[2] = (p.0[2] as f32 * (1.0 - alpha) + 188.0 * alpha) as u8;
            }
        }
    }

    apply_shadow_and_bleed(&mut img, 1010, 0.04);
    // Heavy 6.2° rotation (well beyond old ±4° hardcoded grid!) + 10px spine curl
    let warped = apply_book_warp(&img, 6.2, 10.0);

    let pdf_path = out_dir.join("case_10_violet_watermark_skew.pdf");
    write_raster_pages_pdf(&[warped], &pdf_path)?;

    Ok(GroundTruthDocument {
        case_id: "case_10_violet_watermark_skew".into(),
        description: "OmniDocBench v1.6 archetype: Dual unseen-hue Violet + Teal watermarks with heavy 6.2° rotation & spine curl solved by Beer-Lambert SVD unmixing + Radon/Hooke-Jeeves dewarping".into(),
        expected_species: PdfSpecies::SevereRasterScan,
        pdf_path: pdf_path.to_string_lossy().into_owned(),
        clean_reference_images: vec![clean_path.to_string_lossy().into_owned()],
        page_count: 1,
        regions,
        tables: Vec::new(),
    })
}

/// Generate all 10 degraded PDF & OmniDocBench v1.6 testbed cases + Ground Truth manifest JSON.
pub fn generate_full_testbed(out_dir: &Path) -> Result<Vec<GroundTruthDocument>> {
    fs::create_dir_all(out_dir)?;
    let font_bytes = load_system_font()?;
    let font = FontRef::try_from_slice(&font_bytes).context("invalid system TTF font")?;

    let docs = vec![
        generate_case_01_mrc(out_dir, &font)?,
        generate_case_02_poisoned_cmap(out_dir)?,
        generate_case_03_outlined_vectors(out_dir, &font)?,
        generate_case_04_stamp_warp_bleed(out_dir, &font)?,
        generate_case_05_multipage_lucky_book(out_dir, &font)?,
        generate_case_06_table_math(out_dir, &font)?,
        generate_case_07_adversarial_occlusion(out_dir, &font)?,
        generate_case_08_twocolumn_academic_math(out_dir, &font)?,
        generate_case_09_booktabs_table(out_dir, &font)?,
        generate_case_10_violet_watermark_skew(out_dir, &font)?,
    ];

    let manifest_path = out_dir.join("ground_truth_manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&docs)?)?;
    Ok(docs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_all_ten_degraded_pdfs_with_valid_pdf_headers() {
        let tmp = std::env::temp_dir().join("forensic_pdf_bench_synth_test");
        let _ = fs::remove_dir_all(&tmp);
        let docs = generate_full_testbed(&tmp).expect("testbed generation should succeed");
        assert_eq!(docs.len(), 10);
        for d in &docs {
            let bytes = fs::read(&d.pdf_path).expect("PDF must exist");
            assert!(bytes.starts_with(b"%PDF-"), "{} missing %PDF- header", d.case_id);
            assert!(bytes.len() > 400, "{} unexpectedly tiny", d.case_id);
            assert!(!d.regions.is_empty() || !d.tables.is_empty());
        }
        assert!(tmp.join("ground_truth_manifest.json").exists());
        let _ = fs::remove_dir_all(&tmp);
    }
}
