use crate::types::BBox;
use anyhow::{Result, ensure};
use image::{GrayImage, RgbImage, imageops};

/// Radius is Gaussian sigma in pixels. The full-image mask supplies feathering
/// (0 = untouched, 255 = full effect); only the bbox restricts the write area.
pub(crate) fn sharpen(
    base: &RgbImage,
    mask: &GrayImage,
    bbox: BBox,
    radius: f32,
    amount: f32,
) -> Result<RgbImage> {
    ensure!(base.dimensions() == mask.dimensions(), "mask size mismatch");
    let (width, height) = base.dimensions();
    ensure!(
        bbox.width > 0
            && bbox.height > 0
            && bbox.x < width
            && bbox.y < height
            && bbox.width <= width - bbox.x
            && bbox.height <= height - bbox.y,
        "empty or out-of-bounds sharpening region"
    );
    ensure!((0.5..=3.0).contains(&radius), "invalid sharpening radius");
    ensure!((0.0..=1.5).contains(&amount), "invalid sharpening amount");

    let mut output = base.clone();
    if amount == 0.0 {
        return Ok(output);
    }

    // Read unmasked context so the selection edge isn't a blur boundary.
    let halo = bbox.expand((3.0 * radius).ceil() as u32, width, height);
    let crop = imageops::crop_imm(base, halo.x, halo.y, halo.width, halo.height);
    let blurred = imageops::blur(&*crop, radius);
    for y in bbox.y..bbox.bottom() {
        for x in bbox.x..bbox.right() {
            let alpha = f32::from(mask[(x, y)][0]) / 255.0;
            if alpha == 0.0 {
                continue;
            }

            // A tighter 3x3 envelope protects flat areas even at large sigma.
            let center = base[(x, y)];
            let mut low = center;
            let mut high = center;
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let neighbor = base[(nx, ny)];
                    for c in 0..3 {
                        low[c] = low[c].min(neighbor[c]);
                        high[c] = high[c].max(neighbor[c]);
                    }
                }
            }

            let soft = blurred[(x - halo.x, y - halo.y)];
            for c in 0..3 {
                let value = f32::from(center[c]);
                let sharp = (value + amount * (value - f32::from(soft[c])))
                    .clamp(f32::from(low[c]), f32::from(high[c]));
                output[(x, y)][c] = (value + alpha * (sharp - value)).round() as u8;
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    const REGION: BBox = BBox {
        x: 1,
        y: 1,
        width: 1,
        height: 2,
    };

    #[test]
    fn blends_only_selected_pixels_using_context_outside_bbox() {
        let base = RgbImage::from_fn(3, 4, |x, _| {
            let v = [0, 180, 200][x as usize];
            Rgb([v, 200 - v, 80])
        });
        let mut mask = GrayImage::from_pixel(3, 4, Luma([255]));
        mask[(1, 2)] = Luma([0]);
        let mut expected = base.clone();
        expected[(1, 1)] = Rgb([200, 0, 80]);
        assert_eq!(sharpen(&base, &mask, REGION, 1.0, 1.5).unwrap(), expected);
        mask[(1, 1)] = Luma([128]);
        expected[(1, 1)] = Rgb([190, 10, 80]);
        assert_eq!(sharpen(&base, &mask, REGION, 1.0, 1.5).unwrap(), expected);
        assert_eq!(sharpen(&base, &mask, REGION, 0.5, 0.0).unwrap(), base);
    }

    #[test]
    fn preserves_flat_background_near_a_distant_edge() {
        let mut base = RgbImage::from_pixel(8, 1, Rgb([190, 120, 45]));
        base[(0, 0)] = Rgb([0; 3]);
        let mask = GrayImage::from_pixel(8, 1, Luma([255]));
        let bbox = BBox {
            x: 0,
            y: 0,
            width: 8,
            height: 1,
        };
        assert_eq!(sharpen(&base, &mask, bbox, 3.0, 1.5).unwrap(), base);
    }

    #[test]
    fn rejects_invalid_inputs_even_for_empty_masks() {
        let base = RgbImage::new(3, 4);
        let mask = GrayImage::new(3, 4);
        assert!(sharpen(&base, &GrayImage::new(4, 3), REGION, 1.0, 1.0).is_err());
        for bbox in [
            BBox { width: 0, ..REGION },
            BBox { y: 3, ..REGION },
            BBox {
                width: u32::MAX,
                ..REGION
            },
        ] {
            assert!(sharpen(&base, &mask, bbox, 1.0, 0.0).is_err());
        }
        for radius in [0.49, 3.01, f32::NAN] {
            assert!(sharpen(&base, &mask, REGION, radius, 1.0).is_err());
        }
        for amount in [-0.1, 1.51, f32::INFINITY, f32::NAN] {
            assert!(sharpen(&base, &mask, REGION, 1.0, amount).is_err());
        }
    }
}
