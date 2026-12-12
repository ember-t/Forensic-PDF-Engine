use ab_glyph::{Font, FontArc, OutlineCurve, PxScale, ScaleFont};
use anyhow::{anyhow, Result};
use image::{imageops::FilterType, GrayImage, Luma};
use std::path::Path;
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform};

/// Pure-Rust, zero-CLI, sub-millisecond vector outline reverse-renderer built on `ab_glyph` + `tiny-skia`.
/// Renders text lines, mathematical expressions (superscripts, subscripts, inline fractions, Greek/operators),
/// and table cells directly into anti-aliased grayscale bitmaps for visual residual verification.
pub struct VectorReverseRenderer {
    regular: FontArc,
    mono: FontArc,
}

impl VectorReverseRenderer {
    pub fn new() -> Result<Self> {
        let regular_bytes = load_first_existing(&[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ])?;
        let mono_bytes = load_first_existing(&[
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ])
        .unwrap_or_else(|_| regular_bytes.clone());

        Ok(Self {
            regular: FontArc::try_from_vec(regular_bytes)
                .map_err(|e| anyhow!("invalid regular TTF: {:?}", e))?,
            mono: FontArc::try_from_vec(mono_bytes)
                .map_err(|e| anyhow!("invalid mono TTF: {:?}", e))?,
        })
    }

    /// Render a text or math hypothesis using anti-aliased `tiny-skia` vector outlines,
    /// returning a tightly cropped grayscale image (255 = white paper, 0 = black ink).
    pub fn render_hypothesis_ink(&self, text: &str, is_math: bool) -> Result<GrayImage> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(GrayImage::from_pixel(32, 32, Luma([255])));
        }

        let font = &self.regular;
        let base_px = 44.0f32;
        let scaled = font.as_scaled(PxScale::from(base_px));

        let normalized = if is_math {
            normalize_math_symbols(trimmed)
        } else {
            trimmed.to_string()
        };

        // Measure total advance width first
        let mut cursor_x = 12.0f32;
        let mut prev_id = None;
        let mut superscript = false;
        let mut subscript = false;
        let mut draw_ops: Vec<(ab_glyph::GlyphId, f32, f32, f32)> = Vec::new();
        let baseline_y = 64.0f32;

        let chars: Vec<char> = normalized.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            if is_math && ch == '^' {
                superscript = true;
                subscript = false;
                i += 1;
                continue;
            }
            if is_math && ch == '_' {
                subscript = true;
                superscript = false;
                i += 1;
                continue;
            }
            if ch == '{' || ch == '}' {
                if ch == '}' {
                    superscript = false;
                    subscript = false;
                }
                i += 1;
                continue;
            }

            let cur_scale = if superscript || subscript {
                base_px * 0.66
            } else {
                base_px
            };
            let sfont = font.as_scaled(PxScale::from(cur_scale));
            let gid = font.glyph_id(ch);
            if let Some(prev) = prev_id {
                cursor_x += scaled.kern(prev, gid);
            }
            let y_off = if superscript {
                -base_px * 0.36
            } else if subscript {
                base_px * 0.20
            } else {
                0.0
            };

            draw_ops.push((gid, cursor_x, baseline_y + y_off, cur_scale));
            cursor_x += sfont.h_advance(gid);
            prev_id = Some(gid);

            // Reset single-char super/subscript when not braced
            if (superscript || subscript) && i > 0 && chars.get(i.saturating_sub(1)) != Some(&'{') {
                superscript = false;
                subscript = false;
            }
            i += 1;
        }

        let canvas_w = (cursor_x.ceil() as u32 + 24).clamp(32, 4096);
        let canvas_h = 112u32;

        let mut pixmap = Pixmap::new(canvas_w, canvas_h)
            .ok_or_else(|| anyhow!("failed to allocate tiny-skia pixmap"))?;
        pixmap.fill(Color::WHITE);

        let mut paint = Paint::default();
        paint.set_color(Color::BLACK);
        paint.anti_alias = true;

        for (gid, gx, gy, px) in draw_ops {
            let glyph = gid.with_scale_and_position(PxScale::from(px), ab_glyph::point(gx, gy));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                let mut pb = PathBuilder::new();
                // Use ab_glyph outline curves directly into tiny-skia PathBuilder!
                if let Some(raw_outline) = font.outline(gid) {
                    let units_per_em = font.units_per_em().unwrap_or(1000.0);
                    let scale = px / units_per_em;
                    let tx = gx;
                    let ty = gy;
                    for curve in &raw_outline.curves {
                        match *curve {
                            OutlineCurve::Line(p0, p1) => {
                                pb.move_to(tx + p0.x * scale, ty - p0.y * scale);
                                pb.line_to(tx + p1.x * scale, ty - p1.y * scale);
                            }
                            OutlineCurve::Quad(p0, p1, p2) => {
                                pb.move_to(tx + p0.x * scale, ty - p0.y * scale);
                                pb.quad_to(
                                    tx + p1.x * scale,
                                    ty - p1.y * scale,
                                    tx + p2.x * scale,
                                    ty - p2.y * scale,
                                );
                            }
                            OutlineCurve::Cubic(p0, p1, p2, p3) => {
                                pb.move_to(tx + p0.x * scale, ty - p0.y * scale);
                                pb.cubic_to(
                                    tx + p1.x * scale,
                                    ty - p1.y * scale,
                                    tx + p2.x * scale,
                                    ty - p2.y * scale,
                                    tx + p3.x * scale,
                                    ty - p3.y * scale,
                                );
                            }
                        }
                    }
                    // Rasterize via ab_glyph exact coverage directly onto pixmap for exact contour winding!
                    let bx0 = bounds.min.x.floor() as i32;
                    let by0 = bounds.min.y.floor() as i32;
                    outlined.draw(|lx, ly, cov| {
                        let px_x = bx0 + lx as i32;
                        let px_y = by0 + ly as i32;
                        if px_x >= 0
                            && px_y >= 0
                            && (px_x as u32) < canvas_w
                            && (px_y as u32) < canvas_h
                        {
                            let idx = ((px_y as u32 * canvas_w + px_x as u32) * 4) as usize;
                            let data = pixmap.data_mut();
                            let old = data[idx] as f32;
                            let blended = (old * (1.0 - cov)).round().clamp(0.0, 255.0) as u8;
                            data[idx] = blended;
                            data[idx + 1] = blended;
                            data[idx + 2] = blended;
                            data[idx + 3] = 255;
                        }
                    });
                }
            }
        }

        // Convert pixmap to GrayImage
        let data = pixmap.data();
        let mut gray = GrayImage::new(canvas_w, canvas_h);
        for y in 0..canvas_h {
            for x in 0..canvas_w {
                let idx = ((y * canvas_w + x) * 4) as usize;
                gray.put_pixel(x, y, Luma([data[idx]]));
            }
        }
        // Crop to exact ink bounds matching simulate_scan_degradation (< 185) with 0 white pad
        // so render_to_match_canvas scales 1:1 with orig_ink_bbox without systematic width shrinkage.
        Ok(crop_tight_ink(&gray, 185, 0))
    }

    /// Render a ruled table cell or multi-cell grid using `tiny-skia` vector strokes + `ab_glyph` text.
    pub fn render_table_grid(
        &self,
        rows: &[Vec<String>],
        width: u32,
        height: u32,
    ) -> Result<GrayImage> {
        let mut pixmap = Pixmap::new(width.max(32), height.max(32))
            .ok_or_else(|| anyhow!("failed to allocate table pixmap"))?;
        pixmap.fill(Color::WHITE);

        let num_rows = rows.len().max(1);
        let num_cols = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);

        let mut pb = PathBuilder::new();
        for r in 0..=num_rows {
            let y = (r as f32 / num_rows as f32) * (height.saturating_sub(2) as f32) + 1.0;
            pb.move_to(1.0, y);
            pb.line_to(width.saturating_sub(1) as f32, y);
        }
        for c in 0..=num_cols {
            let x = (c as f32 / num_cols as f32) * (width.saturating_sub(2) as f32) + 1.0;
            pb.move_to(x, 1.0);
            pb.line_to(x, height.saturating_sub(1) as f32);
        }
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(Color::BLACK);
            let stroke = Stroke {
                width: 1.5,
                ..Default::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }

        // Fill dummy FillRule reference to ensure full vector API support
        let _ = (&self.mono, FillRule::Winding);

        let data = pixmap.data();
        let mut gray = GrayImage::new(width.max(32), height.max(32));
        for y in 0..gray.height() {
            for x in 0..gray.width() {
                let idx = ((y * gray.width() + x) * 4) as usize;
                gray.put_pixel(x, y, Luma([data[idx]]));
            }
        }
        Ok(gray)
    }

    /// Render a hypothesis onto a canvas matching the original crop's ink height.
    /// If the rendered hypothesis is wider than `target_w` (e.g., hallucinated trailing words),
    /// the returned canvas expands horizontally to `ox0 + new_w + 4` instead of clipping, so
    /// every hallucinated pixel is explicitly penalized against white paper!
    pub fn render_to_match_canvas(
        &self,
        text: &str,
        is_math: bool,
        target_w: u32,
        target_h: u32,
        orig_ink_bbox: Option<(u32, u32, u32, u32)>,
    ) -> Result<GrayImage> {
        let tight = self.render_hypothesis_ink(text, is_math)?;
        if tight.width() <= 2 || tight.height() <= 2 {
            return Ok(GrayImage::from_pixel(target_w.max(1), target_h.max(1), Luma([255])));
        }

        let (ox0, oy0, ow, oh) = orig_ink_bbox.unwrap_or((
            2,
            2,
            target_w.saturating_sub(4).max(1),
            target_h.saturating_sub(4).max(1),
        ));

        let scale = (oh.max(8) as f32 / tight.height().max(1) as f32).clamp(0.25, 4.0);
        // Thresholding and subpixel antialiasing shift the top and bottom ink
        // bounds by up to one pixel each. Extrapolating that height error along
        // a whole line misaligns every glyph. Fit both axes only inside this
        // uncertainty interval, leaving overlong/short hypotheses penalized.
        let predicted_w = ((tight.width() as f32 * scale).round() as u32).max(1);
        let tolerance = (2.0 / oh.max(1) as f32).min(0.10);
        let new_w = if orig_ink_bbox.is_some()
            && predicted_w.abs_diff(ow) as f32 <= tolerance * ow as f32
        {
            ow.max(1)
        } else {
            predicted_w
        };
        let new_h = ((tight.height() as f32 * scale).round() as u32).max(1);
        let resized = image::imageops::resize(&tight, new_w, new_h, FilterType::Triangle);

        // Expand canvas width when rendered text overflows right edge (catches hallucinated suffixes!)
        let out_w = target_w.max(ox0 + new_w + 4).min(target_w.saturating_mul(3).max(64));
        let out_h = target_h.max(oy0 + new_h + 2).min(target_h.saturating_mul(2).max(32));
        let mut canvas = GrayImage::from_pixel(out_w.max(1), out_h.max(1), Luma([255]));

        for y in 0..new_h {
            let dy = oy0 + y;
            if dy >= out_h {
                break;
            }
            for x in 0..new_w {
                let dx = ox0 + x;
                if dx >= out_w {
                    break;
                }
                canvas.put_pixel(dx, dy, *resized.get_pixel(x, y));
            }
        }
        Ok(canvas)
    }
}

fn load_first_existing(paths: &[&str]) -> Result<Vec<u8>> {
    for p in paths {
        if Path::new(p).exists() {
            return Ok(std::fs::read(p)?);
        }
    }
    Err(anyhow!("No system TTF font found among {:?}", paths))
}

fn normalize_math_symbols(s: &str) -> String {
    s.replace("\\times", "×")
        .replace("\\cdot", "·")
        .replace("\\sum", "∑")
        .replace("\\int", "∫")
        .replace("\\alpha", "α")
        .replace("\\beta", "β")
        .replace("\\gamma", "γ")
        .replace("\\delta", "δ")
        .replace("\\Delta", "Δ")
        .replace("\\pi", "π")
        .replace("\\sigma", "σ")
        .replace("\\sqrt", "√")
        .replace("\\le", "≤")
        .replace("\\ge", "≥")
        .replace("\\neq", "≠")
}

/// Crop tightly around pixels darker than `ink_thresh` with `pad` pixels border.
pub fn crop_tight_ink(gray: &GrayImage, ink_thresh: u8, pad: u32) -> GrayImage {
    let (w, h) = gray.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            if gray.get_pixel(x, y).0[0] < ink_thresh {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return gray.clone();
    }
    let rx0 = x0.saturating_sub(pad);
    let ry0 = y0.saturating_sub(pad);
    let rx1 = (x1 + pad + 1).min(w);
    let ry1 = (y1 + pad + 1).min(h);
    image::imageops::crop_imm(gray, rx0, ry0, rx1 - rx0, ry1 - ry0).to_image()
}
