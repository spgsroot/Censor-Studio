//! Read-only strip previews. Prefer abstaining to extrapolating a clipped strip.
use crate::{BBox, RegionKind};
use image::RgbImage;
use serde::Serialize;

#[derive(Serialize, Debug)]
pub struct Suggestion {
    pub bbox: BBox,
    pub polygon: Vec<[u32; 2]>,
    /// Geometric support, not a calibrated probability.
    pub confidence: f32,
    pub kind: RegionKind,
}

const PADDING_PX: f64 = 1.0;
const MAX_PIXELS: u32 = 4 * 1024 * 1024;

/// Coordinates are absolute; the input and returned boxes are half-open.
pub fn suggest(original: &RgbImage, bbox: BBox) -> anyhow::Result<Vec<Suggestion>> {
    Ok(preview(original, bbox)?.suggestions)
}

#[derive(Default, Serialize)]
pub(crate) struct Preview {
    pub suggestions: Vec<Suggestion>,
    pub reason: Option<&'static str>,
}

pub(crate) fn preview(original: &RgbImage, bbox: BBox) -> anyhow::Result<Preview> {
    let (w, h) = (bbox.width, bbox.height);
    anyhow::ensure!(
        w > 0
            && h > 0
            && bbox.x.checked_add(w).is_some_and(|x| x <= original.width())
            && bbox
                .y
                .checked_add(h)
                .is_some_and(|y| y <= original.height()),
        "invalid refinement bbox"
    );
    anyhow::ensure!(
        bbox.area() <= MAX_PIXELS,
        "refinement bbox too large; select a smaller area"
    );

    // A detector box may end exactly at the ink. Look for context outside it,
    // but never propose ink that extends beyond the requested selection.
    let selection = bbox;
    let expanded = bbox.expand(3, original.width(), original.height());
    let bbox = if expanded.area() <= MAX_PIXELS { expanded } else { bbox };
    let (w, h) = (bbox.width, bbox.height);
    // One byte per pixel plus one reusable u32 flood queue. Zero means visited
    // or background. Keep opposite polarities separate even when adjacent.
    let mut labels = Vec::with_capacity(bbox.area() as usize);
    for y in bbox.y..bbox.bottom() {
        for x in bbox.x..bbox.right() {
            let rgb = original.get_pixel(x, y).0;
            labels.push(if rgb.iter().all(|&c| c <= 40) {
                1u8
            } else if rgb.iter().all(|&c| c >= 220) {
                2
            } else {
                0
            });
        }
    }
    let mut queue = Vec::new();
    let mut results = Vec::new();
    let mut reason = "no_solid_strip";
    for start in 0..bbox.area() {
        let label = labels[start as usize];
        if label == 0 {
            continue;
        }
        labels[start as usize] = 0;
        queue.clear();
        queue.push(start);
        let mut clipped = false;
        let mut head = 0;
        while head < queue.len() {
            let i = queue[head];
            head += 1;
            let (x, y) = (i % w, i / w);
            clipped |= x == 0 || y == 0 || x + 1 == w || y + 1 == h
                || bbox.x + x < selection.x || bbox.x + x >= selection.right()
                || bbox.y + y < selection.y || bbox.y + y >= selection.bottom();
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = ny * w + nx;
                    if labels[j as usize] == label {
                        labels[j as usize] = 0;
                        queue.push(j);
                    }
                }
            }
        }
        if queue.len() < 80 {
            continue;
        }
        if clipped {
            if reason == "no_solid_strip" && queue.len() * 4 < labels.len() * 3 {
                reason = "clipped_component";
            }
            continue;
        }
        match fit(original, bbox, &queue, label == 1) {
            Ok(strip) => results.push(strip),
            Err(rejection) => reason = rejection,
        }
        if results.len() > 4 {
            return Ok(Preview { reason: Some("repeated_pattern"), ..Preview::default() });
        }
    }
    Ok(Preview { reason: results.is_empty().then_some(reason), suggestions: results })
}

fn fit(image: &RgbImage, b: BBox, pixels: &[u32], dark: bool) -> Result<Suggestion, &'static str> {
    let point = |i: u32| ((i % b.width) as f64, (i / b.width) as f64);
    let intensity = |x, y| {
        let [r, g, blue] = image.get_pixel(b.x + x, b.y + y).0;
        (r as f64 + g as f64 + blue as f64) / 3.0
    };
    let n = pixels.len() as f64;
    let (mut sx, mut sy, mut sum) = (0., 0., 0.);
    for &i in pixels {
        let (x, y) = point(i);
        sx += x;
        sy += y;
        sum += intensity(i % b.width, i / b.width);
    }
    let (cx, cy, mean) = (sx / n, sy / n, sum / n);
    let (mut diff, mut cross, mut variance) = (0., 0., 0.);
    for &i in pixels {
        let (x, y) = point(i);
        let (dx, dy) = (x - cx, y - cy);
        diff += dx * dx - dy * dy;
        cross += 2. * dx * dy;
        variance += (intensity(i % b.width, i / b.width) - mean).powi(2);
    }
    if variance > 64. * n {
        return Err("uneven_fill");
    }

    // Principal axis of the component; project pixel centres onto both axes.
    let (s, c) = (0.5 * cross.atan2(diff)).sin_cos();
    let (mut left, mut right, mut top, mut bottom) = (0_f64, 0_f64, 0_f64, 0_f64);
    for &i in pixels {
        let (x, y) = point(i);
        let (dx, dy) = (x - cx, y - cy);
        let (u, v) = (dx * c + dy * s, dy * c - dx * s);
        left = left.min(u);
        right = right.max(u);
        top = top.min(v);
        bottom = bottom.max(v);
    }
    let length = right - left + 1.;
    let width = bottom - top + 1.;
    let fill = n / (length * width);
    let compact = length < 4. * width;
    if length < 20. || length < 2.8 * width || n / length < 3.8
        || fill < if compact { 0.9 } else { 0.76 }
    {
        return Err("not_strip_geometry");
    }

    let unproject = |u: f64, v: f64| {
        let x = (cx + u * c - v * s).round();
        let y = (cy + u * s + v * c).round();
        (x >= 0. && x < b.width as f64 && y >= 0. && y < b.height as f64)
            .then_some((x as u32, y as u32))
    };
    // Require a sharp transition on each side independently, including ends.
    // Missing context is not evidence of contrast.
    for side in 0..4 {
        let mut hits = 0;
        for k in 0..16 {
            let t = (k as f64 + 0.5) / 16.;
            let u = left + t * (right - left);
            let v = top + t * (bottom - top);
            let (x, y) = match side {
                0 => unproject(u, top - 2.),
                1 => unproject(u, bottom + 2.),
                2 => unproject(left - 2., v),
                _ => unproject(right + 2., v),
            }.ok_or("insufficient_margin")?;
            let delta = intensity(x, y) - mean;
            if (if dark { delta } else { -delta }) >= 55. {
                hits += 1;
            }
        }
        if hits < 13 {
            return Err("weak_edge_contrast");
        }
    }

    // A wide, hard-edged strip already has enough interior. Padding it would
    // explicitly include the high-contrast background in the write mask.
    let pad = if width >= 10. { 0. } else { PADDING_PX };
    let (l, r, t, d) = (left - pad, right + pad, top - pad, bottom + pad);
    let mut polygon = Vec::with_capacity(4);
    let (mut x0, mut y0, mut x1, mut y1) = (b.right(), b.bottom(), b.x, b.y);
    for (u, v) in [(l, t), (r, t), (r, d), (l, d)] {
        let (x, y) = unproject(u, v).ok_or("insufficient_margin")?;
        let (x, y) = (x + b.x, y + b.y);
        polygon.push([x, y]);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    Ok(Suggestion {
        bbox: BBox {
            x: x0,
            y: y0,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
        },
        polygon,
        confidence: fill.min(1.) as f32,
        kind: if dark {
            RegionKind::BlackBar
        } else {
            RegionKind::WhiteBar
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    const BOX: BBox = BBox {
        x: 10,
        y: 10,
        width: 140,
        height: 100,
    };

    fn scene(f: impl Fn(i32, i32) -> u8) -> RgbImage {
        RgbImage::from_fn(160, 120, |x, y| Rgb([f(x as i32, y as i32); 3]))
    }

    #[test]
    fn slanted_absolute_polygon() {
        let img = scene(|x, y| {
            let (x, y) = (x - 80, y - 60);
            if (2 * x + y).abs() <= 100 && (2 * y - x).abs() <= 10 {
                5
            } else {
                255
            }
        });
        let found = suggest(&img, BOX).unwrap();
        assert_eq!(found.len(), 1);
        let bar = &found[0];
        assert_eq!(bar.kind, RegionKind::BlackBar);
        assert_eq!(bar.polygon.len(), 4);
        for &[x, y] in &bar.polygon {
            assert!((bar.bbox.x..bar.bbox.right()).contains(&x));
            assert!((bar.bbox.y..bar.bbox.bottom()).contains(&y));
            assert!((10..=15).contains(&(2 * y as i32 - x as i32 - 40).abs()));
        }
    }

    #[test]
    fn two_white_strips() {
        let img = scene(|x, y| {
            if (30..90).contains(&y) && (x % 60 < 7) {
                250
            } else {
                90
            }
        });
        let found = suggest(&img, BOX).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].kind, RegionKind::WhiteBar);
        assert_eq!(
            found[0].bbox,
            BBox {
                x: 59,
                y: 29,
                width: 9,
                height: 62
            }
        );
    }

    #[test]
    fn tight_selection_uses_context_but_never_extrapolates_ink() {
        let img = scene(|x, y| {
            if (45..75).contains(&x) && (44..54).contains(&y) { 4 } else { 170 }
        });
        let bounds = BBox { x: 45, y: 44, width: 30, height: 10 };
        let found = preview(&img, bounds).unwrap();
        assert_eq!(found.suggestions[0].bbox, bounds);
        assert_eq!(found.reason, None);
        let clipped = preview(&img, BBox { width: 25, ..bounds }).unwrap();
        assert!(clipped.suggestions.is_empty());
        assert_eq!(clipped.reason, Some("clipped_component"));
    }

    #[test]
    fn blank_borders_and_invalid_boxes() {
        let blank = scene(|_, _| 255);
        assert!(suggest(&blank, BOX).unwrap().is_empty());
        assert!(suggest(&blank, BBox { x: u32::MAX, ..BOX }).is_err());
        assert!(suggest(&blank, BBox { height: 0, ..BOX }).is_err());
        let clipped = scene(|_, y| if (40..48).contains(&y) { 0 } else { 180 });
        assert!(suggest(&clipped, BOX).unwrap().is_empty());
    }

    #[test]
    fn ambiguous_cross_gradient_and_repeated_lines() {
        let cross = scene(|x, y| {
            if (x - 80).abs() < 4 || (y - 60).abs() < 4 {
                0
            } else {
                150
            }
        });
        let gradient = scene(|x, y| (3 * (y - 60).abs() + (x - 80).abs()).min(200) as u8);
        let lines = scene(|x, y| {
            if (30..130).contains(&x) && y % 16 < 5 {
                0
            } else {
                180
            }
        });
        for img in [cross, gradient, lines] {
            assert!(suggest(&img, BOX).unwrap().is_empty());
        }
    }
}
