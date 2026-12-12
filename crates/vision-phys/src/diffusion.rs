//! Edge-preserving Perona–Malik diffusion for uncertain line images.
use image::{Rgb, RgbImage};

/// Three four-neighbour steps. The step size stays below the explicit 2D
/// stability limit of 1/4. Only existing intensities contribute to the result.
pub fn denoise_line(image: &RgbImage) -> RgbImage {
    let (w, h) = image.dimensions();
    if w < 3 || h < 3 {
        return image.clone();
    }
    let mut current: Vec<f32> = image
        .pixels()
        .map(|p| (77. * p[0] as f32 + 150. * p[1] as f32 + 29. * p[2] as f32) / 256.)
        .collect();
    let mut next = current.clone();
    let stride = w as usize;
    for _ in 0..3 {
        for y in 1..h as usize - 1 {
            for x in 1..stride - 1 {
                let i = y * stride + x;
                let center = current[i];
                let mut flow = 0.;
                for j in [i - 1, i + 1, i - stride, i + stride] {
                    let d = current[j] - center;
                    flow += d / (1. + (d / 24.).powi(2));
                }
                next[i] = center + 0.20 * flow;
            }
        }
        std::mem::swap(&mut next, &mut current);
    }
    RgbImage::from_fn(w, h, |x, y| {
        Rgb([current[y as usize * stride + x as usize].round() as u8; 3])
    })
}

#[test]
fn smoothes_small_variations_while_preserving_strokes() {
    let mut img = RgbImage::from_pixel(15, 15, Rgb([240; 3]));
    img.put_pixel(3, 3, Rgb([228; 3]));
    for y in 0..15 {
        img.put_pixel(7, y, Rgb([0; 3]));
    }
    let filtered = denoise_line(&img);
    assert!(filtered.get_pixel(3, 3)[0] > 234);
    assert!(filtered.get_pixel(7, 7)[0] < 6);
    assert_eq!(filtered.get_pixel(0, 0), img.get_pixel(0, 0));
}
