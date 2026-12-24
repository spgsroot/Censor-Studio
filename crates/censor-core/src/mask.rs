use std::collections::HashMap;

use image::{GrayImage, Luma, Rgb, RgbImage};
use imageproc::{
    distance_transform::Norm,
    drawing::draw_polygon_mut,
    point::Point,
    morphology::dilate,
    region_labelling::{Connectivity, connected_components},
};

use crate::{
    eromanga_seg::DetectionLayers,
    state::clamp_bbox,
    types::{BBox, Region, RegionKind},
};

pub fn postprocess(mask: &GrayImage, grow: u32, blur: f32) -> GrayImage {
    if !mask.as_raw().iter().any(|&v| v != 0) {
        return mask.clone();
    }
    let mut out = if grow > 0 {
        dilate(mask, Norm::LInf, grow.min(u8::MAX as u32) as u8)
    } else {
        mask.clone()
    };
    if blur > 0.0 && blur.is_finite() {
        out = image::imageops::blur(&out, blur);
    }
    out
}

/// Bar detectors already include the stroke rim. Never dilate or blur their
/// union: a long stroke must not turn its neighbours into writable pixels.
/// Process only the mosaic layer, even where it touches a bar.
pub fn postprocess_adaptive(layers: &DetectionLayers, grow: u32, blur: f32) -> GrayImage {
    let Some(mask) = &layers.mosaic else { return layers.mask.clone() };
    if (grow == 0 && blur <= 0.0) || !mask.iter().any(|&v| v != 0) {
        return layers.mask.clone();
    }
    let mut out = pad_mosaic(mask, grow, blur);
    for layer in [Some(&layers.dark), Some(&layers.white), layers.model.as_ref()].into_iter().flatten() {
        for (dst, &src) in out.iter_mut().zip(layer.iter()) {
            *dst = (*dst).max(src);
        }
    }
    out
}

fn pad_mosaic(mask: &GrayImage, grow: u32, blur: f32) -> GrayImage {
    let labels = connected_components(mask, Connectivity::Eight, Luma([0]));
    let count = labels.iter().copied().max().unwrap_or(0) as usize;
    let mut components = vec![Stats::default(); count + 1];
    for (x, y, label) in labels.enumerate_pixels() {
        if label[0] == 0 {
            continue;
        }
        components[label[0] as usize].include(x, y);
    }

    let mut small = vec![None; count + 1];
    let mut has_large = false;
    for (label, stats) in components.iter().enumerate().skip(1) {
        if stats.area == 0 {
            continue;
        }
        let bbox = stats.bbox();
        // A solid grid already has a closed contour. Only irregular vertex
        // masks need an allowance for incomplete cells.
        if stats.area == bbox.area() {
            small[label] = Some((bbox, 0, 0.0));
            continue;
        }
        let limit = bbox.width.min(bbox.height) as f32 / 14.0;
        let radius = grow.min((limit.round() as u32).max(1));
        let sigma = blur.min((limit / 3.0).max(0.5));
        if radius == grow && sigma == blur {
            has_large = true;
            continue;
        }
        let pad = radius.saturating_add((sigma * 3.0).ceil() as u32).saturating_add(1);
        small[label] = Some((bbox.expand(pad, mask.width(), mask.height()), radius, sigma));
    }
    if small.iter().all(Option::is_none) {
        drop(labels);
        return postprocess(mask, grow, blur);
    }
    let mut out = if has_large {
        let mut base = mask.clone();
        for (value, &label) in base.iter_mut().zip(labels.iter()) {
            if small[label as usize].is_some() {
                *value = 0;
            }
        }
        postprocess(&base, grow, blur)
    } else {
        GrayImage::new(mask.width(), mask.height())
    };
    // Process one crop at a time. Even if two padded boxes overlap, only the
    // selected label is dilated, and shared pixels take the larger opacity.
    for (label, params) in small.into_iter().enumerate() {
        let Some((rect, radius, sigma)) = params else { continue };
        if radius == 0 && sigma == 0.0 {
            let stride = mask.width() as usize;
            for y in rect.y..rect.bottom() {
                let start = y as usize * stride + rect.x as usize;
                out.as_mut()[start..start + rect.width as usize].fill(255);
            }
            continue;
        }
        let crop = GrayImage::from_fn(rect.width, rect.height, |x, y| {
            let (x, y) = (x + rect.x, y + rect.y);
            if labels.get_pixel(x, y)[0] as usize == label {
                *mask.get_pixel(x, y)
            } else {
                Luma([0])
            }
        });
        let crop = postprocess(&crop, radius, sigma);
        for (x, y, value) in crop.enumerate_pixels() {
            let target = out.get_pixel_mut(x + rect.x, y + rect.y);
            target[0] = target[0].max(value[0]);
        }
    }
    out
}

pub fn union_layers(layers: &DetectionLayers) -> GrayImage {
    let mut out = layers.mask.clone();
    for extra in [&layers.model, &layers.mosaic] {
        if let Some(extra) = extra {
            for (target, value) in out.pixels_mut().zip(extra.pixels()) {
                target[0] = target[0].max(value[0]);
            }
        }
    }
    for extra in [&layers.white, &layers.dark] {
        for (target, value) in out.pixels_mut().zip(extra.pixels()) {
            target[0] = target[0].max(value[0]);
        }
    }
    out
}

#[derive(Default, Clone)]
struct Stats {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    area: u32,
    weight: f64,
    mosaic: u32,
    black: u32,
    white: u32,
}

impl Stats {
    fn include(&mut self, x: u32, y: u32) {
        if self.area == 0 {
            self.min_x = x;
            self.min_y = y;
        }
        self.min_x = self.min_x.min(x);
        self.min_y = self.min_y.min(y);
        self.max_x = self.max_x.max(x);
        self.max_y = self.max_y.max(y);
        self.area += 1;
    }

    fn bbox(&self) -> BBox {
        BBox {
            x: self.min_x,
            y: self.min_y,
            width: self.max_x - self.min_x + 1,
            height: self.max_y - self.min_y + 1,
        }
    }
}

/// Extracts connected regions from the processed mask, labels each region by
/// which detector layer dominates it, and merges nearby boxes of the same
/// kind (controlled by `merge_gap`).
pub fn extract_regions(
    layers: &DetectionLayers,
    processed: &GrayImage,
    min_area: u32,
    merge_gap: u32,
) -> Vec<Region> {
    let (width, height) = processed.dimensions();
    if !processed.as_raw().iter().any(|&v| v >= 24) {
        return Vec::new();
    }
    let binary = threshold_mask(processed, 24);
    let labels = connected_components(&binary, Connectivity::Eight, Luma([0u8]));
    let mut stats: HashMap<u32, Stats> = HashMap::new();
    for y in 0..height {
        for x in 0..width {
            let label = labels.get_pixel(x, y)[0];
            if label == 0 {
                continue;
            }
            let value = processed.get_pixel(x, y)[0];
            let entry = stats.entry(label).or_default();
            entry.include(x, y);
            entry.weight += value as f64 / 255.0;
            if layers.mosaic.as_ref().is_some_and(|m| m.get_pixel(x, y)[0] > 0) {
                entry.mosaic += 1;
            }
            // Two black detectors agreeing on a pixel still cast one vote.
            if layers.dark.get_pixel(x, y)[0] > 0
                || layers.model.as_ref().is_some_and(|m| m.get_pixel(x, y)[0] > 0)
            {
                entry.black += 1;
            }
            if layers.white.get_pixel(x, y)[0] > 0 {
                entry.white += 1;
            }
        }
    }

    let mut regions: Vec<Region> = stats
        .into_values()
        .filter(|stats| stats.area >= min_area.max(1))
        .map(|stats| {
            let black = stats.black;
            let total = (stats.mosaic + stats.white + black).max(1);
            let (kind, hits) = if stats.mosaic >= stats.white && stats.mosaic >= black && stats.mosaic > 0 {
                (RegionKind::Mosaic, stats.mosaic)
            } else if stats.white >= black && stats.white > 0 {
                (RegionKind::WhiteBar, stats.white)
            } else if black > 0 {
                (RegionKind::BlackBar, black)
            } else {
                (RegionKind::Manual, total)
            };
            let mut region = Region::new(kind, stats.bbox());
            region.area = stats.area;
            region.confidence = ((hits as f64 / total as f64).min(1.0) * stats.weight / stats.area.max(1) as f64).clamp(0.05, 1.0) as f32;
            region
        })
        .collect();

    // HashMap iteration order varies. Start the greedy merge in reading order
    // and use the same tie-breakers when assigning stable labels afterwards.
    let order = |region: &Region| {
        let b = region.bbox;
        (b.y, b.x, b.height, b.width, region.kind.as_str())
    };
    regions.sort_by_key(order);
    if merge_gap > 0 {
        merge_regions(&mut regions, merge_gap, width, height);
        regions.sort_by_key(order);
    }
    for (index, region) in regions.iter_mut().enumerate() {
        if region.label.is_none() {
            region.label = Some(format!("{}-{}", region.kind.as_str(), index + 1));
        }
    }
    regions
}

fn merge_regions(regions: &mut Vec<Region>, gap: u32, width: u32, height: u32) {
    if gap == 0 {
        return;
    }
    loop {
        let mut changed = false;
        'outer: for i in 0..regions.len() {
            let expanded = regions[i].bbox.expand(gap, width, height);
            for j in (i + 1)..regions.len() {
                if regions[i].kind != regions[j].kind {
                    continue;
                }
                let b = regions[j].bbox;
                let intersects = b.x <= expanded.right()
                    && b.right() >= expanded.x
                    && b.y <= expanded.bottom()
                    && b.bottom() >= expanded.y;
                if !intersects {
                    continue;
                }
                let merged_bbox = BBox {
                    x: regions[i].bbox.x.min(b.x),
                    y: regions[i].bbox.y.min(b.y),
                    width: regions[i].bbox.right().max(b.right()) - regions[i].bbox.x.min(b.x),
                    height: regions[i].bbox.bottom().max(b.bottom()) - regions[i].bbox.y.min(b.y),
                };
                let area_a = regions[i].area.max(1) as f64;
                let area_b = regions[j].area.max(1) as f64;
                let confidence = ((regions[i].confidence as f64 * area_a
                    + regions[j].confidence as f64 * area_b)
                    / (area_a + area_b)) as f32;
                let area = regions[i].area.saturating_add(regions[j].area);
                regions.remove(j);
                regions[i].bbox = merged_bbox;
                regions[i].area = area;
                regions[i].confidence = confidence;
                regions[i].mask = None;
                changed = true;
                break 'outer;
            }
        }
        if !changed {
            break;
        }
    }
}

pub fn threshold_mask(mask: &GrayImage, threshold: u8) -> GrayImage {
    let mut out = GrayImage::new(mask.width(), mask.height());
    for (target, source) in out.pixels_mut().zip(mask.pixels()) {
        target[0] = if source[0] >= threshold { 255 } else { 0 };
    }
    out
}

/// Red overlay shown in the UI and written next to processed images.
pub fn overlay(original: &RgbImage, mask: &GrayImage) -> RgbImage {
    let mut out = original.clone();
    let (width, height) = out.dimensions();
    for y in 0..height.min(mask.height()) {
        for x in 0..width.min(mask.width()) {
            let value = mask.get_pixel(x, y)[0];
            if value == 0 {
                continue;
            }
            let alpha = (value as f32 / 255.0) * (2.0 / 3.0);
            let pixel = out.get_pixel_mut(x, y);
            let blend = |channel: u8, target: u8| -> u8 {
                ((channel as f32 * (1.0 - alpha)) + (target as f32 * alpha)).round() as u8
            };
            *pixel = Rgb([
                blend(pixel[0], 255),
                blend(pixel[1], 48),
                blend(pixel[2], 48),
            ]);
        }
    }
    out
}

/// Overlay of all masks plus a highlighted selected region. The selected region
/// is tinted amber (or steel blue when disabled) and outlined by its bounding
/// box so an operator or agent can see exactly which area a region refers to.
pub fn overlay_selected(
    original: &RgbImage,
    mask: &GrayImage,
    selected: Option<(&Region, &GrayImage)>,
) -> RgbImage {
    let mut out = overlay(original, mask);
    let Some((region, region_mask)) = selected else {
        return out;
    };
    let (width, height) = out.dimensions();
    let enabled = region.enabled;
    let tint = if enabled {
        [255.0, 215.0, 0.0]
    } else {
        [100.0, 150.0, 220.0]
    };
    let alpha_scale = if enabled { 0.58 } else { 0.35 };
    for y in 0..height.min(region_mask.height()) {
        for x in 0..width.min(region_mask.width()) {
            let value = region_mask.get_pixel(x, y)[0];
            if value == 0 {
                continue;
            }
            let alpha = (value as f32 / 255.0) * alpha_scale;
            let pixel = out.get_pixel_mut(x, y);
            let blend = |channel: u8, target: f32| -> u8 {
                ((channel as f32 * (1.0 - alpha)) + target * alpha).round() as u8
            };
            *pixel = Rgb([
                blend(pixel[0], tint[0]),
                blend(pixel[1], tint[1]),
                blend(pixel[2], tint[2]),
            ]);
        }
    }
    let bbox = clamp_bbox(region.bbox, width, height);
    if bbox.width == 0 || bbox.height == 0 {
        return out;
    }
    let line = Rgb(if enabled {
        [255, 215, 0]
    } else {
        [120, 170, 235]
    });
    let thickness = 4u32.min(bbox.width).min(bbox.height);
    let x0 = bbox.x;
    let y0 = bbox.y;
    let x1 = bbox.right().saturating_sub(1);
    let y1 = bbox.bottom().saturating_sub(1);
    for t in 0..thickness {
        for x in x0..=x1 {
            let yt = (y0 + t).min(height - 1);
            let yb = y1.saturating_sub(t);
            out.put_pixel(x, yt, line);
            out.put_pixel(x, yb, line);
        }
        for y in y0..=y1 {
            let xl = (x0 + t).min(width - 1);
            let xr = x1.saturating_sub(t);
            out.put_pixel(xl, y, line);
            out.put_pixel(xr, y, line);
        }
    }
    out
}

/// Region mask clipped from a shared mask if the region has no private mask.
/// Manually created regions cover their whole bounding box, so an agent or the
/// UI can add a region on an image that has no detector mask yet.
pub fn region_mask(region: &Region, shared: &GrayImage) -> GrayImage {
    let mut mask = GrayImage::new(shared.width(), shared.height());
    union_region(&mut mask, region, shared);
    mask
}

// Accumulate in place: ordinary detector boxes only need to visit their own
// rows. Polygons and private masks still take precedence over the shared map.
pub(crate) fn union_region(out: &mut GrayImage, region: &Region, shared: &GrayImage) {
    debug_assert_eq!(out.dimensions(), shared.dimensions());
    if out.is_empty() {
        return;
    }
    if let Some(vertices) = region.polygon.as_ref().filter(|p| !p.is_empty()) {
        let mut points: Vec<_> = vertices.iter()
            .map(|&[x, y]| Point::new(x as i32, y as i32))
            .collect();
        points.dedup();
        if points.first() == points.last() {
            points.pop();
        }
        if points.len() >= 3 {
            draw_polygon_mut(out, &points, Luma([255]));
        }
        return;
    }
    if let Some(mask) = &region.mask
        && mask.dimensions() == shared.dimensions()
    {
        // Private pixels need not be confined to the current bbox.
        union_pixels(out.as_mut(), mask.as_raw());
        return;
    }
    let (width, height) = shared.dimensions();
    let bbox = clamp_bbox(region.bbox, width, height);
    for y in bbox.y..bbox.bottom() {
        let start = y as usize * width as usize + bbox.x as usize;
        let end = start + bbox.width as usize;
        let row = &mut out.as_mut()[start..end];
        if region.kind == RegionKind::Manual {
            row.fill(255);
        } else {
            union_pixels(row, &shared.as_raw()[start..end]);
        }
    }
}

fn union_pixels(dst: &mut [u8], src: &[u8]) {
    for (target, &value) in dst.iter_mut().zip(src) {
        *target = (*target).max(value);
    }
}

/// Mask containing only the enabled regions.
pub fn enabled_mask(regions: &[Region], shared: &GrayImage) -> GrayImage {
    let (width, height) = shared.dimensions();
    let mut out = GrayImage::new(width, height);
    for region in regions.iter().filter(|region| region.enabled) {
        union_region(&mut out, region, shared);
    }
    out
}

pub fn count_nonzero(mask: &GrayImage) -> u32 {
    mask.pixels().filter(|pixel| pixel[0] != 0).count() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn union_preserves_soft_values_overrides_and_gaps_in_any_order() {
        let shared = GrayImage::from_fn(9, 7, |x, y| Luma([(20 * y + x) as u8]));
        let bbox = BBox { x: 2, y: 2, width: 10, height: 2 };
        let mut detector = Region::new(RegionKind::BlackBar, bbox);
        detector.mask = Some(GrayImage::new(1, 1)); // stale dimensions: use shared
        let mut private = Region::new(RegionKind::Manual, bbox);
        let mut map = GrayImage::new(9, 7);
        map[(0, 0)] = Luma([37]);
        map[(4, 2)] = Luma([170]);
        private.mask = Some(map);
        let mut polygon = private.clone();
        polygon.polygon = Some(vec![[5, 1], [7, 1], [5, 3], [5, 1]]);
        polygon.mask = Some(GrayImage::from_pixel(9, 7, Luma([255])));
        let manual = Region::new(RegionKind::Manual, BBox { x: 1, y: 3, width: 3, height: 2 });
        let mut disabled = manual.clone();
        disabled.bbox.y = 5;
        disabled.enabled = false;
        let mut regions = [detector, private, polygon, manual, disabled];
        let expected = GrayImage::from_fn(9, 7, |x, y| Luma([match (x, y) {
            (1..=3, 3..=4) | (5..=7, 1) | (5..=6, 2) | (5, 3) => 255,
            (0, 0) => 37,
            (4, 2) => 170,
            (2.., 2 | 3) => shared[(x, y)][0],
            _ => 0,
        }]));
        assert_eq!(enabled_mask(&regions, &shared), expected);
        regions.reverse();
        assert_eq!(enabled_mask(&regions, &shared), expected);
    }

    #[test]
    fn adaptive_padding_preserves_large_bars_and_separates_small_grids() {
        let mosaic = GrayImage::from_fn(256, 200, |x, y| {
            Luma([if x < 128 && (y < 40 || (60..100).contains(&y)) { 255 } else { 0 }])
        });
        let dark = GrayImage::from_fn(256, 200, |x, y| {
            Luma([if (30..220).contains(&x) && (150..160).contains(&y) { 255 } else { 0 }])
        });
        let mut layers = DetectionLayers {
            mask: GrayImage::new(256, 200), mosaic: Some(mosaic), dark,
            white: GrayImage::new(256, 200), model: None,
        };
        layers.mask = union_layers(&layers);
        let adaptive = postprocess_adaptive(&layers, 12, 4.0);
        let fixed = postprocess(&layers.mask, 12, 4.0);
        assert_eq!(extract_regions(&layers, &adaptive, 48, 6).len(), 3);
        assert_eq!(extract_regions(&layers, &fixed, 48, 6).len(), 2);
        assert_eq!(adaptive.get_pixel(0, 0)[0], 255);
        assert_eq!(adaptive.get_pixel(80, 50)[0], 0);
        assert_eq!(&adaptive.as_raw()[130 * 256..], &layers.dark.as_raw()[130 * 256..]);
        assert_eq!(postprocess_adaptive(&layers, 0, 0.0), layers.mask);
        assert_eq!(postprocess_adaptive(&layers, 1, 0.0)[(80, 149)][0], 0);
    }

    #[test]
    fn adaptive_padding_keeps_a_solid_grid_tight_beside_an_incomplete_grid() {
        let mask = GrayImage::from_fn(480, 256, |x, y| {
            let grid = (32..192).contains(&x) && (48..208).contains(&y);
            let partial = (260..460).contains(&x) && (28..228).contains(&y) && x + y < 620;
            Luma([if grid || partial { 255 } else { 0 }])
        });
        let adaptive = pad_mosaic(&mask, 12, 4.0);
        for y in 0..256 {
            for x in 0..220 {
                assert_eq!(adaptive[(x, y)], mask[(x, y)]);
            }
        }
        assert_ne!(adaptive[(259, 100)][0], 0);
        assert_ne!(postprocess(&mask, 12, 4.0)[(31, 100)][0], 0);
    }

    #[test]
    fn adaptive_bar_support_stays_exact_across_merges_and_mosaic_contact() {
        let dark = GrayImage::from_fn(256, 96, |x, y| {
            Luma([if (30..230).contains(&x) && (20..24).contains(&y) { 255 } else { 0 }])
        });
        let white = GrayImage::from_fn(256, 96, |x, y| {
            Luma([if (30..230).contains(&x) && (27..31).contains(&y) { 255 } else { 0 }])
        });
        let mut layers = DetectionLayers {
            mask: GrayImage::new(256, 96), mosaic: None, model: Some(dark.clone()), dark, white,
        };
        layers.mask = union_layers(&layers);
        let bars = layers.mask.clone();
        assert_eq!(postprocess_adaptive(&layers, 12, 4.0), bars);
        layers.mosaic = Some(GrayImage::from_fn(256, 96, |x, y| Luma([if x < 30 && y < 40 {255} else {0}])));
        layers.mask = union_layers(&layers);
        let mask = postprocess_adaptive(&layers, 12, 4.0);
        let regions = extract_regions(&layers, &mask, 48, 6);
        let active = enabled_mask(&regions, &mask);
        for y in 0..96 {
            for x in 48..256 {
                assert_eq!(active[(x,y)], bars[(x,y)]);
            }
        }
    }

    #[test]
    fn postprocess_threshold_and_regions() {
        let mut raw = GrayImage::from_pixel(64, 64, Luma([0]));
        for y in 10..20 {
            for x in 10..20 {
                raw.put_pixel(x, y, Luma([255]));
            }
        }
        let processed = postprocess(&raw, 0, 0.0);
        let layers = DetectionLayers {
            mask: raw.clone(),
            model: Some(raw.clone()),
            mosaic: None,
            white: GrayImage::new(64, 64),
            dark: GrayImage::new(64, 64),
        };
        let regions = extract_regions(&layers, &processed, 10, 0);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].kind, RegionKind::BlackBar);
        assert_eq!(regions[0].bbox.width, 10);
    }

    #[test]
    fn overlapping_black_detectors_do_not_outvote_a_larger_white_region() {
        let black = GrayImage::from_raw(5, 1, vec![255, 255, 0, 0, 0]).unwrap();
        let layers = DetectionLayers {
            mask: GrayImage::from_pixel(5, 1, Luma([255])),
            white: GrayImage::from_raw(5, 1, vec![0, 0, 255, 255, 255]).unwrap(),
            model: Some(black.clone()),
            dark: black,
            mosaic: None,
        };
        let regions = extract_regions(&layers, &layers.mask, 1, 0);
        assert_eq!(regions[0].kind, RegionKind::WhiteBar);
        assert!((regions[0].confidence - 0.6).abs() < 1e-6);
    }

    #[test]
    fn enabled_mask_ignores_disabled() {
        let mut raw = GrayImage::new(8, 8);
        raw.put_pixel(1, 1, Luma([255]));
        let layers = DetectionLayers {
            mask: raw.clone(),
            model: None,
            mosaic: None,
            white: GrayImage::new(8, 8),
            dark: GrayImage::new(8, 8),
        };
        let mut regions = extract_regions(&layers, &raw, 1, 0);
        regions[0].enabled = false;
        assert_eq!(count_nonzero(&enabled_mask(&regions, &raw)), 0);
        regions[0].enabled = true;
        assert_eq!(count_nonzero(&enabled_mask(&regions, &raw)), 1);
    }

    #[test]
    fn overlay_selected_highlights_enabled_and_disabled_regions() {
        use crate::types::{BBox, Region};
        let original = RgbImage::from_pixel(32, 32, Rgb([10, 10, 10]));
        let mut mask = GrayImage::new(32, 32);
        for y in 8..24 {
            for x in 8..24 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let base = overlay(&original, &mask);
        assert_eq!(overlay_selected(&original, &mask, None), base);

        let mut region = Region::new(RegionKind::Manual, BBox { x: 8, y: 8, width: 16, height: 16 });
        region.enabled = true;
        let enabled = overlay_selected(&original, &mask, Some((&region, &mask)));
        assert_ne!(enabled.get_pixel(16, 16), base.get_pixel(16, 16));
        // Bounding box border must be painted with the amber outline.
        assert_eq!(enabled.get_pixel(8, 8), &Rgb([255, 215, 0]));

        region.enabled = false;
        let disabled = overlay_selected(&original, &mask, Some((&region, &mask)));
        assert_ne!(disabled.get_pixel(16, 16), enabled.get_pixel(16, 16));
        assert_eq!(disabled.get_pixel(8, 8), &Rgb([120, 170, 235]));
    }

    #[test]
    fn overlay_selected_handles_out_of_bounds_bbox() {
        use crate::types::{BBox, Region};
        let original = RgbImage::from_pixel(16, 16, Rgb([0, 0, 0]));
        let mask = GrayImage::new(16, 16);
        let region = Region::new(RegionKind::Manual, BBox { x: 200, y: 200, width: 10, height: 10 });
        let out = overlay_selected(&original, &mask, Some((&region, &mask)));
        assert_eq!(out.dimensions(), (16, 16));
    }
}
