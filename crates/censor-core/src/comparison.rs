use std::path::Path;

use anyhow::{Context, Result, ensure};
use image::{GrayImage, ImageFormat, RgbImage};
use serde_json::{Value, json};

use crate::BBox;

// Four RGB panels occupy at most 96 MiB. Also bound PNG scanline sizes.
const MAX_PANEL_PIXELS: u64 = 8 * 1024 * 1024;
const MAX_EDGE: u32 = 16384;

/// Write a new PNG, never replacing an existing path. All inputs are full-size.
/// Crops are exact, in source pixels; oversized explicit crops are rejected.
pub fn render(
    original: &RgbImage,
    result: &RgbImage,
    mask: &GrayImage,
    overlay: &RgbImage,
    bbox: Option<BBox>,
    output: &Path,
) -> Result<Value> {
    let size = original.dimensions();
    ensure!(
        result.dimensions() == size && mask.dimensions() == size && overlay.dimensions() == size,
        "comparison inputs must have identical dimensions"
    );
    let crop = bbox.unwrap_or(BBox {
        x: 0,
        y: 0,
        width: size.0,
        height: size.1,
    });
    ensure!(
        crop.width > 0
            && crop.height > 0
            && crop.width <= size.0
            && crop.height <= size.1
            && crop.x <= size.0 - crop.width
            && crop.y <= size.1 - crop.height,
        "comparison crop must be nonempty and inside the image"
    );
    let parent = output.parent().context("missing comparison output path")?;
    let mut w = crop.width;
    let mut h = crop.height;
    while w.max(h) > MAX_EDGE || u64::from(w) * u64::from(h) > MAX_PANEL_PIXELS {
        ensure!(
            bbox.is_none(),
            "comparison crop too large; use a smaller bbox"
        );
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }

    let mut canvas = RgbImage::new(2 * w, 2 * h);
    for y in 0..h {
        let sy = crop.y + (u64::from(y) * u64::from(crop.height) / u64::from(h)) as u32;
        for x in 0..w {
            let sx = crop.x + (u64::from(x) * u64::from(crop.width) / u64::from(w)) as u32;
            let source = *original.get_pixel(sx, sy);
            let mut tinted = source;
            // Linear mask strength, up to 50% magenta at full coverage.
            let alpha = u32::from(mask.get_pixel(sx, sy)[0]);
            for (channel, target) in tinted.0.iter_mut().zip([255, 0, 255]) {
                let base = u32::from(*channel);
                *channel = ((base * (510 - alpha) + target * alpha + 255) / 510) as u8;
            }
            canvas.put_pixel(x, y, source);
            canvas.put_pixel(w + x, y, tinted);
            canvas.put_pixel(x, h + y, *result.get_pixel(sx, sy));
            canvas.put_pixel(w + x, h + y, *overlay.get_pixel(sx, sy));
        }
    }

    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    canvas.write_to(tmp.as_file_mut(), ImageFormat::Png)?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(output)
        .with_context(|| format!("cannot create comparison at {}", output.display()))?;
    Ok(json!({
        "output": output.to_string_lossy(),
        "crop": crop,
        "panel_width": w,
        "panel_height": h,
        "scale": {"x": w as f64 / crop.width as f64, "y": h as f64 / crop.height as f64},
        "layout": [["ORIGINAL", "EFFECTIVE MASK ON ORIGINAL"], ["RESULT", "ARTIFACT OVERLAY"]]
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn cropped_panels_and_no_clobber() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qa.png");
        let original = RgbImage::from_fn(3, 2, |x, y| Rgb([x as u8, y as u8, 255]));
        let result = RgbImage::from_pixel(3, 2, Rgb([10; 3]));
        let overlay = RgbImage::from_pixel(3, 2, Rgb([20; 3]));
        let mut mask = GrayImage::new(3, 2);
        mask.put_pixel(2, 1, Luma([255]));
        let crop = BBox {
            x: 1,
            y: 1,
            width: 2,
            height: 1,
        };
        let meta = render(&original, &result, &mask, &overlay, Some(crop), &path)?;
        assert_eq!(meta["crop"], json!(crop));
        let bytes = std::fs::read(&path)?;
        let out = image::load_from_memory(&bytes)?.to_rgb8();
        assert_eq!(out.dimensions(), (4, 2));
        assert_eq!(out[(0, 0)], Rgb([1, 1, 255]));
        assert_eq!(out[(2, 0)], out[(0, 0)]);
        assert_eq!(out[(3, 0)], Rgb([129, 1, 255]));
        assert_eq!(out[(0, 1)], Rgb([10; 3]));
        assert_eq!(out[(2, 1)], Rgb([20; 3]));
        assert!(render(&original, &result, &mask, &overlay, None, &path).is_err());
        assert_eq!(std::fs::read(path)?, bytes);
        Ok(())
    }

    #[test]
    fn validates_before_writing_and_limits_full_pages() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qa.png");
        let w = MAX_EDGE + 1;
        let rgb = RgbImage::new(w, 1);
        let mask = GrayImage::new(w, 1);
        let run = |bbox| render(&rgb, &rgb, &mask, &rgb, bbox, &path);
        for (x, width) in [(0, 0), (u32::MAX, 2), (0, w)] {
            assert!(
                run(Some(BBox {
                    x,
                    y: 0,
                    width,
                    height: 1
                }))
                .is_err()
            );
        }
        assert!(render(&rgb, &rgb, &GrayImage::new(1, 1), &rgb, None, &path).is_err());
        assert!(!path.exists());
        let meta = run(None)?;
        assert_eq!(meta["crop"]["width"], w);
        assert_eq!(meta["panel_width"], w.div_ceil(2));
        assert_eq!(meta["scale"]["y"], 1.0);
        Ok(())
    }
}
