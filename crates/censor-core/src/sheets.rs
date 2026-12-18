use std::{collections::HashSet, fs, path::Path};

use anyhow::{Context, Result, ensure};
use image::{GrayImage, ImageFormat, RgbImage, imageops};
use serde_json::{Value, json};

use crate::{BBox, media, versions};

const EDGE: u32 = 512;
const PAD: u32 = 48;
const GAP: u32 = 4;
const PAGE_ROWS: usize = 8;

// Tighten each occupied cell independently, including faint and isolated pixels.
fn bounds(mask: &GrayImage, cell: BBox) -> Option<BBox> {
    let (mut left, mut top) = (cell.right(), cell.bottom());
    let (mut right, mut bottom) = (0, 0);
    for y in cell.y..cell.bottom() {
        for x in cell.x..cell.right() {
            if mask.get_pixel(x, y)[0] != 0 {
                left = left.min(x);
                top = top.min(y);
                right = right.max(x + 1);
                bottom = bottom.max(y + 1);
            }
        }
    }
    (right > left).then(|| BBox {
        x: left,
        y: top,
        width: right - left,
        height: bottom - top,
    })
}

fn crops(mask: &GrayImage) -> Result<Vec<BBox>> {
    let (width, height) = mask.dimensions();
    let active = bounds(
        mask,
        BBox {
            x: 0,
            y: 0,
            width,
            height,
        },
    )
    .context("empty generated mask")?;
    // Split wide spans instead of shrinking distant edits into a single overview.
    // At most four rows per ID, regardless of component count.
    let cols = if active.width > EDGE { 2 } else { 1 };
    let rows = if active.height > EDGE { 2 } else { 1 };
    let mut boxes = Vec::new();
    for j in 0..rows {
        for i in 0..cols {
            let x = active.x + active.width * i / cols;
            let y = active.y + active.height * j / rows;
            let cell = BBox {
                x,
                y,
                width: active.x + active.width * (i + 1) / cols - x,
                height: active.y + active.height * (j + 1) / rows - y,
            };
            if let Some(b) = bounds(mask, cell) {
                let x = b.x.saturating_sub(PAD);
                let y = b.y.saturating_sub(PAD);
                boxes.push(BBox {
                    x,
                    y,
                    width: (b.right() + PAD).min(width) - x,
                    height: (b.bottom() + PAD).min(height) - y,
                });
            }
        }
    }
    Ok(boxes)
}

struct Row {
    bbox: BBox,
    media_id: String,
    version_id: String,
    source: RgbImage,
    result: RgbImage,
}

fn preview(image: &RgbImage, b: BBox) -> RgbImage {
    let crop = imageops::crop_imm(image, b.x, b.y, b.width, b.height);
    let edge = b.width.max(b.height);
    if edge <= EDGE {
        return crop.to_image();
    }
    let fit = |n: u32| ((n * EDGE + edge / 2) / edge).max(1);
    imageops::resize(
        &*crop,
        fit(b.width),
        fit(b.height),
        imageops::FilterType::Triangle,
    )
}

fn page(rows: &[Row], path: &Path) -> Result<Value> {
    let panel = rows
        .iter()
        .map(|r| r.source.width())
        .max()
        .context("empty sheet")?;
    let width = panel * 2 + GAP;
    let height = rows.iter().map(|r| r.source.height() + GAP).sum::<u32>() - GAP;
    let mut canvas = RgbImage::new(width, height);
    let mut map = Vec::new();
    let mut y = 0;
    for row in rows {
        let (w, h) = row.source.dimensions();
        let left = BBox {
            x: panel - w,
            y,
            width: w,
            height: h,
        };
        let right = BBox {
            x: panel + GAP,
            ..left
        };
        for (rect, image) in [(left, &row.source), (right, &row.result)] {
            imageops::replace(&mut canvas, image, rect.x.into(), y.into());
        }
        map.push(json!({
            "media_id": row.media_id, "version_id": row.version_id, "bbox": row.bbox,
            "source_rect": left, "result_rect": right,
            "scale": {"x": w as f64 / row.bbox.width as f64, "y": h as f64 / row.bbox.height as f64}
        }));
        y += h + GAP;
    }
    let output = path.to_str().context("temporary path is not UTF-8")?;
    let mut file = fs::File::create_new(path)?;
    canvas.write_to(&mut file, ImageFormat::Png)?;
    Ok(json!({"output": output, "width": width, "height": height, "rows": map}))
}

pub(crate) fn render(engine: &crate::Engine, media_ids: &[String]) -> Result<Value> {
    let mut seen = HashSet::new();
    ensure!(
        (1..=16).contains(&media_ids.len())
            && media_ids
                .iter()
                .all(|id| !id.trim().is_empty() && seen.insert(id)),
        "expected 1..=16 distinct explicit media IDs"
    );
    // Keep ownership until every page succeeds so failures remove partial output.
    let dir = tempfile::tempdir()?;
    let mut sheets = Vec::new();
    let mut rows = Vec::new();
    for id in media_ids {
        let entry = engine.get_media(id)?;
        let output = crate::audit::destination(engine, &entry)?;
        let size = (entry.width, entry.height);
        ensure!(
            size.0.max(size.1) <= 32768 && u64::from(size.0) * u64::from(size.1) <= 32_000_000,
            "image too large for comparison: {id}"
        );
        for path in [&entry.path, &output] {
            let info = fs::metadata(path)?;
            ensure!(
                info.is_file() && info.len() <= 128 * 1024 * 1024,
                "invalid or oversized comparison input: {id}"
            );
        }
        let version = versions::matched_version(&entry, &output)?
            .with_context(|| format!("no verified generated result for {id}"))?;
        let (result, mask_path) = versions::inspection_paths(&entry, &output, &version)?;
        let mask = crate::state::load_mask(&mask_path)?;
        ensure!(mask.dimensions() == size, "mask dimensions changed: {id}");
        let boxes = crops(&mask).with_context(|| format!("invalid mask for {id}"))?;
        drop(mask);
        // Retain previews only, never two full decoded images or a whole batch.
        let previews = |path: &Path| -> Result<Vec<RgbImage>> {
            let image = media::decode_image(path)?.into_rgb8();
            ensure!(image.dimensions() == size, "image dimensions changed: {id}");
            Ok(boxes.iter().map(|&b| preview(&image, b)).collect())
        };
        let sources = previews(&entry.path)?;
        let results = previews(&result)?;
        ensure!(
            versions::matched_version(&entry, &output)?.as_ref() == Some(&version),
            "result changed while rendering: {id}"
        );
        for ((bbox, source), result) in boxes.into_iter().zip(sources).zip(results) {
            rows.push(Row {
                bbox,
                media_id: id.clone(),
                version_id: version.clone(),
                source,
                result,
            });
            if rows.len() == PAGE_ROWS {
                sheets.push(page(
                    &rows,
                    &dir.path().join(format!("sheet-{}.png", sheets.len())),
                )?);
                rows.clear();
            }
        }
    }
    if !rows.is_empty() {
        sheets.push(page(
            &rows,
            &dir.path().join(format!("sheet-{}.png", sheets.len())),
        )?);
    }
    Ok(json!({"temporary_dir": dir.keep(), "sheets": sheets}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn covers_sparse_edges_and_split_boundaries() -> Result<()> {
        let mut mask = GrayImage::new(1025, 1027);
        assert!(crops(&mask).is_err());
        let points = [(0, 0), (511, 513), (512, 512), (1024, 1026)];
        for (x, y) in points {
            mask.put_pixel(x, y, Luma([1]));
        }
        let boxes = crops(&mask)?;
        assert_eq!(boxes.len(), 4);
        for (x, y) in points {
            assert!(
                boxes
                    .iter()
                    .any(|b| (b.x..b.right()).contains(&x) && (b.y..b.bottom()).contains(&y))
            );
        }
        assert_eq!(boxes[0].width, PAD + 1);
        Ok(())
    }

    #[test]
    fn maps_scaled_panels_without_overwrite() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("page.png");
        let bbox = BBox {
            x: 0,
            y: 0,
            width: 1024,
            height: 64,
        };
        let panel = |color| preview(&RgbImage::from_pixel(1024, 64, Rgb(color)), bbox);
        let rows = [Row {
            bbox,
            media_id: "m".into(),
            version_id: "v".into(),
            source: panel([255, 0, 0]),
            result: panel([0, 0, 255]),
        }];
        let map = page(&rows, &path)?;
        assert!(page(&rows, &path).is_err());
        let image = media::decode_image(&path)?.into_rgb8();
        assert_eq!(image.dimensions(), (2 * EDGE + GAP, 32));
        assert_eq!(map["rows"][0]["scale"]["x"], 0.5);
        assert_eq!(map["rows"][0]["result_rect"]["x"], EDGE + GAP);
        assert_eq!(image.get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(image.get_pixel(EDGE + GAP, 0).0, [0, 0, 255]);
        Ok(())
    }
}
