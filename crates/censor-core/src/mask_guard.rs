//! A mask is a write permission, not a crop. Refuse broad, high-contrast
//! manual fills instead of silently erasing detail or guessing a new outline.
use crate::{BBox, Region, RegionKind, mask};
use anyhow::{Result, ensure};
use image::{GrayImage, RgbImage};
use serde::Serialize;

const SIDE: u32 = 12;
const AREA: u32 = SIDE * SIDE;

#[derive(Debug, Serialize)]
pub(crate) struct Check {
    pub manual_pixels: u32,
    pub blocked_at: Option<BBox>,
    pub reason: Option<&'static str>,
    pub overlapping_region_ids: Vec<String>,
}

impl Check {
    pub fn require_safe(&self) -> Result<()> {
        if let Some(b) = self.blocked_at {
            anyhow::bail!(
                "broad manual mask ({}) at ({}, {}), {}x{}; no generation. Review the overlay; do not fill the surrounding object or gaps between strips",
                self.reason.unwrap_or("excessive coverage"),
                b.x,
                b.y,
                b.width,
                b.height
            );
        }
        Ok(())
    }
}

pub(crate) fn check(regions: &[Region], shared: &GrayImage, image: &RgbImage) -> Result<Check> {
    ensure!(
        shared.dimensions() == image.dimensions(),
        "mask dimensions changed; reimport the source"
    );
    // Any polygon overrides detector pixels, regardless of its declared kind.
    let shapes: Vec<_> = regions
        .iter()
        .filter(|r| {
            r.enabled
                && (r.kind == RegionKind::Manual
                    || r.polygon.as_ref().is_some_and(|p| !p.is_empty()))
        })
        .collect();
    let mut check = Check {
        manual_pixels: 0,
        blocked_at: None,
        reason: None,
        overlapping_region_ids: Vec::new(),
    };
    if shapes.is_empty() {
        return Ok(check);
    }
    let mut union = GrayImage::new(image.width(), image.height());
    for r in &shapes {
        let shape = mask::region_mask(r, shared);
        for (out, &v) in union.iter_mut().zip(shape.iter()) {
            *out = (*out).max(v);
        }
    }
    check.manual_pixels = mask::count_nonzero(&union);
    if check.manual_pixels > 0 && u64::from(check.manual_pixels) * 2 >= union.len() as u64 {
        check.blocked_at = Some(BBox {
            x: 0,
            y: 0,
            width: image.width(),
            height: image.height(),
        });
        check.reason = Some("manual_mask_covers_half_page");
    } else if check.manual_pixels >= AREA {
        check.blocked_at = mixed_interior(image, &union);
        if check.blocked_at.is_some() {
            check.reason = Some("manual_mask_covers_contrasting_detail");
        }
    }
    if let Some(b) = check.blocked_at {
        check.overlapping_region_ids = shapes.iter().filter(|r| {
            let a = r.bbox;
            a.x < b.right() && a.right() > b.x && a.y < b.bottom() && a.bottom() > b.y
        }).map(|r| r.id.clone()).collect();
    }
    Ok(check)
}

// Sliding column sums give O(width) scratch and test *all* square positions,
// including the edge of a polygon or a union of several adjacent annotations.
fn mixed_interior(image: &RgbImage, union: &GrayImage) -> Option<BBox> {
    let (w, h) = image.dimensions();
    if w < SIDE || h < SIDE {
        return None;
    }
    let sample = |x, y| {
        if union[(x, y)][0] == 0 {
            return [0; 3];
        }
        let [r, g, b] = image[(x, y)].0.map(u32::from);
        let luma = (77 * r + 150 * g + 29 * b) >> 8;
        [1, luma, luma * luma]
    };
    let mut columns = vec![[0u32; 3]; w as usize];
    for y in 0..h {
        let mut total = [0u32; 3];
        for x in 0..w {
            let new = sample(x, y);
            let old = if y >= SIDE {
                sample(x, y - SIDE)
            } else {
                [0; 3]
            };
            for k in 0..3 {
                let c = &mut columns[x as usize][k];
                *c = *c + new[k] - old[k];
                total[k] += *c;
                if x >= SIDE {
                    total[k] -= columns[(x - SIDE) as usize][k];
                }
            }
            let [count, sum, squares] = total;
            if count == AREA {
                let mean = sum as f64 / AREA as f64;
                let variance = squares as f64 / AREA as f64 - mean * mean;
                // Leave uniform fills and narrow strokes alone. This is a
                // conservative damage guard, not a semantic classifier.
                if variance >= 32.0 * 32.0 {
                    return Some(BBox {
                        x: x + 1 - SIDE,
                        y: y + 1 - SIDE,
                        width: SIDE,
                        height: SIDE,
                    });
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn protects_gap_including_polygon_overrides_and_split_edits() -> Result<()> {
        let image = RgbImage::from_fn(160, 100, |_, y| {
            Rgb([if (48..54).contains(&y) || (60..66).contains(&y) {
                0
            } else {
                190
            }; 3])
        });
        let shared = GrayImage::new(160, 100);
        let rect = |y, height| {
            Region::new(
                RegionKind::Manual,
                BBox {
                    x: 10,
                    y,
                    width: 140,
                    height,
                },
            )
        };
        let strips = [rect(48, 6), rect(60, 6)];
        let exact = check(&strips, &shared, &image)?;
        assert_eq!(exact.manual_pixels, 1680);
        exact.require_safe()?;
        check(&[rect(0, 40)], &shared, &image)?.require_safe()?;
        let flat = RgbImage::new(160, 100);
        let big = check(&[rect(0, 80)], &shared, &flat)?;
        assert_eq!(big.reason, Some("manual_mask_covers_half_page"));
        let fill = rect(48, 18);
        let gap = check(&[rect(0, 4), fill.clone()], &shared, &image)?;
        assert_eq!(gap.overlapping_region_ids, [fill.id]);
        assert_eq!(gap.reason, Some("manual_mask_covers_contrasting_detail"));
        for broad in [vec![rect(42, 30)], vec![rect(42, 15), rect(57, 15)]] {
            assert!(check(&broad, &shared, &image)?.require_safe().is_err());
        }
        let mut polygon = rect(40, 35);
        polygon.kind = RegionKind::BlackBar;
        polygon.polygon = Some(vec![[10, 40], [149, 43], [149, 74], [14, 70]]);
        assert!(
            check(&[polygon.clone()], &shared, &image)?
                .blocked_at
                .is_some()
        );
        polygon.enabled = false;
        check(&[polygon], &shared, &image)?.require_safe()?;
        Ok(())
    }
}
