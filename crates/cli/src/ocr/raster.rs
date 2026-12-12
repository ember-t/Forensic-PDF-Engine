//! Large non-interlaced PNG scans: area-average directly from the decoder.
//! Memory beyond the output is limited to a handful of scanlines.
use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage};
use std::io::Cursor;

pub(super) fn reduce_png(bytes: &[u8], max_pixels: u64) -> Result<RgbImage> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    let info = reader.info();
    ensure!(
        !info.interlaced && info.animation_control.is_none(),
        "large PNG must be non-interlaced and single-frame"
    );
    let (w, h) = (info.width, info.height);
    let mut scale = 1;
    while u64::from(w.div_ceil(scale)) * u64::from(h.div_ceil(scale)) > max_pixels {
        scale += 1;
    }
    let (color, depth) = reader.output_color_type();
    ensure!(
        depth == png::BitDepth::Eight && color != png::ColorType::Indexed,
        "unexpected PNG decoder output"
    );
    let channels = color.samples();
    let mut out = RgbImage::new(w.div_ceil(scale), h.div_ceil(scale));
    let mut sums = vec![[0u32; 3]; out.width() as usize];
    for y in 0..h {
        let row = reader.next_row()?.context("truncated PNG")?;
        for (x, block) in row.data().chunks(scale as usize * channels).enumerate() {
            let sum = &mut sums[x];
            for pixel in block.chunks_exact(channels) {
                let alpha = if channels % 2 == 0 {
                    pixel[channels - 1] as u32
                } else {
                    255
                };
                for (c, value) in sum.iter_mut().enumerate() {
                    let channel = pixel[if channels <= 2 { 0 } else { c }] as u32;
                    *value += 255 - (255 - channel) * alpha / 255;
                }
            }
        }
        if (y + 1) % scale == 0 || y + 1 == h {
            for (x, sum) in sums.iter_mut().enumerate() {
                let count = (w - x as u32 * scale).min(scale) * (y % scale + 1);
                out.put_pixel(
                    x as u32,
                    y / scale,
                    Rgb(sum.map(|v| ((v + count / 2) / count) as u8)),
                );
                *sum = [0; 3];
            }
        }
    }
    reader.finish()?;
    Ok(out)
}

#[test]
fn png_rows_handle_transparency_and_partial_blocks() {
    let mut input = image::RgbaImage::from_pixel(3, 3, image::Rgba([20, 40, 60, 255]));
    input.put_pixel(2, 2, image::Rgba([0, 0, 0, 0]));
    let mut buf = Cursor::new(Vec::new());
    input.write_to(&mut buf, image::ImageFormat::Png).unwrap();
    let out = reduce_png(buf.get_ref(), 4).unwrap();
    assert_eq!(out.dimensions(), (2, 2));
    assert_eq!(out.get_pixel(0, 0).0, [20, 40, 60]);
    assert_eq!(out.get_pixel(1, 1).0, [255; 3]);
}
