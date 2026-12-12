//! In-process PP-OCRv6. The DB map is grouped into oriented text lines.
//! Geometry and CTC decoding here are independent of the Python PaddleOCR pipeline.
use crate::weights::ocr_paths;
use anyhow::{ensure, Context, Result};
use doc_ir::BBoxNorm;
use image::{
    imageops::{resize, FilterType},
    Rgb, RgbImage,
};
use ndarray::Array4;
use ort::{session::Session, value::Tensor};
use std::path::Path;

pub struct PageOcr {
    detector: Session,
    recognizer: Session,
    vocab: Vec<char>,
    tiny: bool,
}

#[derive(Debug)]
pub struct Recognition {
    pub text: String,
    pub mean: f32,
    pub weakest: f32,
}

#[derive(Clone, Debug)]
pub struct Detection {
    pub bbox: BBoxNorm,
    pub score: f32,
    pub angle: f32,
    // Center and size of the deskewed rectangle in source pixels.
    center: (f32, f32),
    size: (f32, f32),
}

impl Detection {
    pub fn crop(&self, img: &RgbImage) -> RgbImage {
        let (sin, cos) = self.angle.to_radians().sin_cos();
        let (width, height) = self.size;
        let scale = (2048.0 / width.max(height)).min(1.);
        let (w, h) = (
            (width * scale).ceil() as u32,
            (height * scale).ceil() as u32,
        );
        RgbImage::from_fn(w, h, |x, y| {
            let u = (x as f32 + 0.5) / scale - width / 2.;
            let v = (y as f32 + 0.5) / scale - height / 2.;
            let sx = self.center.0 + u * cos - v * sin;
            let sy = self.center.1 + u * sin + v * cos;
            if sx < 0. || sy < 0. || sx >= img.width() as f32 || sy >= img.height() as f32 {
                Rgb([255; 3])
            } else {
                *img.get_pixel(sx as u32, sy as u32)
            }
        })
    }
}

impl PageOcr {
    pub fn load(root: &Path, threads: usize, tiny: bool) -> Result<Self> {
        Self::load_workers(root, threads, tiny, 1)?
            .pop()
            .context("no OCR worker")
    }

    /// ORT permits one Environment per process. Create a separate mutable
    /// session pair for each worker against that shared environment.
    pub fn load_workers(root: &Path, threads: usize, tiny: bool, jobs: usize) -> Result<Vec<Self>> {
        ensure!((1..=4).contains(&jobs), "jobs must be 1..4");
        ensure!((1..=32).contains(&threads), "threads must be 1..32");
        let paths = ocr_paths(root, tiny)?;
        let env = ort::init_from(&paths.runtime)?
            .with_telemetry(false)
            .with_name("forensic-pdf")
            .build()?;
        let open = |p: &Path| -> Result<Session> {
            let mut opts = Session::builder(&env)?
                .with_intra_threads(threads)
                .and_then(|b| b.with_inter_threads(1))
                .and_then(|b| b.with_intra_op_spinning(false))
                .and_then(|b| b.with_inter_op_spinning(false))
                .and_then(|b| b.with_memory_pattern(false))
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::CPU::default()
                        .with_arena_allocator(false)
                        .build()])
                })
                .map_err(|e| anyhow::anyhow!("ORT options: {e}"))?;
            Ok(opts.commit_from_file(p)?)
        };
        let vocab = dictionary(&std::fs::read_to_string(paths.dictionary)?, tiny)?;
        (0..jobs)
            .map(|_| {
                Ok(Self {
                    detector: open(&paths.detector).context("load PP-OCRv6 detector")?,
                    recognizer: open(&paths.recognizer).context("load PP-OCRv6 recognizer")?,
                    vocab: vocab.clone(),
                    tiny,
                })
            })
            .collect()
    }

    pub fn detect(&mut self, image: &RgbImage) -> Result<Vec<Detection>> {
        let (w, h) = image.dimensions();
        ensure!(w != 0 && h != 0, "empty page");
        let limit = if self.tiny { 1088. } else { 1440. };
        let ratio = (limit / w.max(h) as f32).clamp(0., 2.);
        let side = |v: u32| ((v as f32 * ratio / 32.).round() as u32).max(1) * 32;
        let (dw, dh) = (side(w), side(h));
        let small = resize(image, dw, dh, FilterType::Triangle);
        let mut input = Array4::<f32>::zeros((1, 3, dh as usize, dw as usize));
        for (x, y, p) in small.enumerate_pixels() {
            for c in 0..3 {
                input[[0, c, y as usize, x as usize]] =
                    (p[2 - c] as f32 / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
            }
        }
        let out = self
            .detector
            .run(ort::inputs![Tensor::from_array(input)?])?;
        let map = out[0].try_extract_array::<f32>()?;
        ensure!(
            map.shape() == [1, 1, dh as usize, dw as usize],
            "bad DB shape: {:?}",
            map.shape()
        );
        components(
            map.as_slice().context("non-contiguous DB map")?,
            dw as usize,
            dh as usize,
            w,
            h,
            if self.tiny { 0.40 } else { 0.45 },
        )
    }

    pub fn recognize(&mut self, crop: &RgbImage) -> Result<Recognition> {
        let w = ((48. * crop.width() as f32 / crop.height().max(1) as f32).ceil() as u32)
            .clamp(4, 2048);
        let resized = resize(crop, w, 48, FilterType::Triangle);
        let mut input = Array4::<f32>::zeros((1, 3, 48, (w.max(320).next_multiple_of(8)) as usize));
        for (x, y, p) in resized.enumerate_pixels() {
            for c in 0..3 {
                input[[0, c, y as usize, x as usize]] = p[2 - c] as f32 / 127.5 - 1.;
            }
        }
        let out = self
            .recognizer
            .run(ort::inputs![Tensor::from_array(input)?])?;
        let probs = out[0].try_extract_array::<f32>()?;
        let shape = probs.shape();
        ensure!(
            shape.len() == 3 && shape[0] == 1 && shape[2] == self.vocab.len(),
            "CTC output {:?} incompatible with {} dictionary entries",
            shape,
            self.vocab.len()
        );
        decode(
            probs.as_slice().context("non-contiguous CTC output")?,
            &self.vocab,
        )
    }
}

// Only for the SHA-256 pinned inference.yml. Each item is a single Unicode scalar,
// optionally YAML single-quoted. Fail on format drift instead of shifting token IDs.
fn dictionary(yml: &str, tiny: bool) -> Result<Vec<char>> {
    let (_, entries) = yml
        .split_once("  character_dict:\n")
        .context("missing character_dict")?;
    let mut chars = vec!['\0']; // CTC blank
    for line in entries.lines() {
        let value = line
            .strip_prefix("  - ")
            .context("invalid vocabulary list")?;
        let token = value
            .strip_prefix('\'')
            .and_then(|v| v.strip_suffix('\''))
            .unwrap_or(value);
        let token = if token == "''" { "'" } else { token };
        ensure!(token.chars().count() == 1, "invalid vocabulary entry");
        chars.push(token.chars().next().unwrap());
    }
    ensure!(
        chars.len() == if tiny { 6905 } else { 18709 },
        "PP-OCRv6 dictionary size mismatch"
    );
    chars.push(' ');
    Ok(chars)
}

fn decode(probs: &[f32], vocab: &[char]) -> Result<Recognition> {
    let mut prev = 0;
    let mut text = String::new();
    let (mut sum, mut weakest, mut count) = (0f32, 1f32, 0usize);
    for row in probs.chunks_exact(vocab.len()) {
        let mut best = 0;
        for (i, &p) in row.iter().enumerate() {
            ensure!(
                p.is_finite() && (0.0..=1.0001).contains(&p),
                "invalid CTC probability"
            );
            if p > row[best] {
                best = i;
            }
        }
        if best != 0 && best != prev {
            text.push(vocab[best]);
            sum += row[best];
            weakest = weakest.min(row[best]);
            count += 1;
        }
        prev = best;
    }
    Ok(Recognition {
        text: text.trim().into(),
        mean: sum / count.max(1) as f32,
        weakest: if count == 0 { 0. } else { weakest },
    })
}

fn components(
    map: &[f32],
    w: usize,
    h: usize,
    source_w: u32,
    source_h: u32,
    threshold: f32,
) -> Result<Vec<Detection>> {
    ensure!(map.iter().all(|p| p.is_finite()), "non-finite DB output");
    let (sx, sy) = (source_w as f32 / w as f32, source_h as f32 / h as f32);
    let mut mask: Vec<_> = map.iter().map(|&p| p >= 0.2).collect();
    let mut queue = Vec::new();
    let mut lines = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] {
            continue;
        }
        mask[start] = false;
        queue.clear();
        queue.push(start);
        let mut k = 0;
        let (mut sum, mut mx, mut my) = (0f64, 0f64, 0f64);
        while k < queue.len() {
            let i = queue[k];
            let (x, y) = (i % w, i / w);
            mx += x as f64;
            my += y as f64;
            sum += map[i] as f64;
            for r in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for c in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let next = r * w + c;
                    if mask[next] {
                        mask[next] = false;
                        queue.push(next);
                    }
                }
            }
            k += 1;
        }
        let score = (sum / k as f64) as f32;
        if k < 9 || score < threshold {
            continue;
        }
        let (cx, cy) = ((mx / k as f64) as f32, (my / k as f64) as f32);
        let coords = |&i: &usize| (((i % w) as f32 - cx) * sx, ((i / w) as f32 - cy) * sy);
        let (mut xx, mut xy, mut yy) = (0., 0., 0.);
        for (x, y) in queue.iter().map(coords) {
            xx += x * x;
            xy += x * y;
            yy += y * y;
        }
        let mut theta = 0.5 * (2. * xy).atan2(xx - yy);
        // Single characters have no stable major axis. Keep them upright.
        if xx < 2.5 * yy || theta.abs() < 0.006 {
            theta = 0.;
        }
        let (sin, cos) = theta.sin_cos();
        let (mut l, mut t, mut r, mut b) = (0f32, 0f32, 0f32, 0f32);
        for (x, y) in queue.iter().map(coords) {
            let (u, v) = (x * cos + y * sin, y * cos - x * sin);
            l = l.min(u);
            t = t.min(v);
            r = r.max(u);
            b = b.max(v);
        }
        let (width, height) = (r - l + sx, b - t + sy);
        if width < 3. * sx || height < 3. * sy {
            continue;
        }
        let margin = 1.4 * width * height / (2. * (width + height));
        let size = (width + 2. * margin, height + 2. * margin);
        let x = (cx + 0.5) * sx + ((l + r) * cos - (t + b) * sin) * 0.5;
        let y = (cy + 0.5) * sy + ((l + r) * sin + (t + b) * cos) * 0.5;
        let dx = (size.0 * cos.abs() + size.1 * sin.abs()) * 0.5;
        let dy = (size.0 * sin.abs() + size.1 * cos.abs()) * 0.5;
        let (sw, sh) = (source_w as f32, source_h as f32);
        lines.push(Detection {
            bbox: BBoxNorm::new((x - dx) / sw, (y - dy) / sh, (x + dx) / sw, (y + dy) / sh),
            score,
            angle: theta.to_degrees(),
            center: (x, y),
            size,
        });
        ensure!(lines.len() <= 1500, "too many text regions on one page");
    }
    // Group by row before ordering columns. Avoid a non-transitive tolerance comparator.
    lines.sort_by(|a, b| a.center.1.total_cmp(&b.center.1));
    let mut start = 0;
    while start < lines.len() {
        let first = &lines[start];
        let mut end = start + 1;
        while end < lines.len()
            && lines[end].center.1 - first.center.1 < 0.45 * first.size.1.min(lines[end].size.1)
        {
            end += 1;
        }
        lines[start..end].sort_by(|a, b| a.center.0.total_cmp(&b.center.0));
        start = end;
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ctc_repeats_blanks_and_uncertainty() {
        let r = decode(
            &[
                0., 1., 0., 0., 1., 0., 1., 0., 0., 0., 0.9, 0.1, 0., 0.3, 0.7,
            ],
            &['\0', '票', 'A'],
        )
        .unwrap();
        assert_eq!(r.text, "票票A");
        assert_eq!(r.weakest, 0.7);
        assert!((r.mean - 2.6 / 3.).abs() < 0.0001);
        assert!(decode(&[f32::NAN, 0.], &['\0', 'a']).is_err());
    }
    #[test]
    fn map_keeps_edges_separate_and_orders_rows() {
        let mut map = vec![0.; 40 * 30];
        for (x0, y0) in [(24, 0), (0, 1), (10, 24)] {
            for y in y0..y0 + 6 {
                map[y * 40 + x0..y * 40 + x0 + 16].fill(0.96);
            }
        }
        let lines = components(&map, 40, 30, 400, 300, 0.45).unwrap();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].bbox.x0, 0.);
        assert_eq!(lines[1].bbox.x1, 1.);
        assert_eq!(lines[2].bbox.y1, 1.);
    }
}
