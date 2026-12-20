//! Local LaMa corrections use the original crop, never another window's output.
use crate::{artifact_detector::ArtifactReport, types::BBox};
use image::{GrayImage, RgbImage};

pub(super) fn bounds(mask: &GrayImage) -> BBox {
    let (mut x, mut y) = mask.dimensions();
    let (mut right, mut bottom) = (0, 0);
    for (i, j, p) in mask.enumerate_pixels() {
        if p[0] != 0 {
            x = x.min(i);
            y = y.min(j);
            right = right.max(i + 1);
            bottom = j + 1;
        }
    }
    BBox {
        x,
        y,
        width: right.saturating_sub(x),
        height: bottom.saturating_sub(y),
    }
}

// Only extrapolate an exact repeat: opposite unmasked donors must agree,
// including at every visible gap between bars or strokes.
pub(super) fn repeat(src: &RgbImage, mask: &GrayImage, b: BBox) -> Option<RgbImage> {
    let (l, t, r, d) = (b.x, b.y, b.right(), b.bottom());
    let margin = l.min(t).min(src.width() - r).min(src.height() - d);
    if margin <= 4
        || b.width.min(b.height) < 4
        || !(t..d).all(|y| (l..r).all(|x| matches!(mask[(x, y)][0], 0 | 255)))
    {
        return None;
    }
    // Blank paper or one crossing line is not evidence of a repeating pattern.
    let textured = |y| {
        (l + 1..r)
            .filter(|&x| src[(x - 1, y)] != src[(x, y)])
            .take(6)
            .count()
            == 6
    };
    // A row of halftone dots can be separated from the mask by blank rows.
    let Some(rim) =
        (4..=margin.min(8)).find(|&n| (t - n..t).any(textured) && (d..d + n).any(textured))
    else {
        return None;
    };
    let inside = |(x, y)| (l..r).contains(&x) && (t..d).contains(&y);
    let limit = (margin - rim).min(32) as i32;
    for dy in 0..=limit {
        for dx in -limit..=limit {
            if dy == 0 && dx <= 0 {
                continue;
            }
            let step = |(x, y): (u32, u32), sign: i32| {
                (
                    x.wrapping_add_signed(dx * sign),
                    y.wrapping_add_signed(dy * sign),
                )
            };
            let matches = |p| {
                [-1, 1].into_iter().all(|s| {
                    let q = step(p, s);
                    inside(q) || src[p] == src[q]
                })
            };
            if !(l - rim..r + rim)
                .all(|x| (0..rim).all(|i| matches((x, t - rim + i)) && matches((x, d + i))))
                || !(t..d)
                    .all(|y| (0..rim).all(|i| matches((l - rim + i, y)) && matches((r + i, y))))
            {
                continue;
            }
            // Jump straight to the first unmasked sample, even for one-pixel periods.
            let exit = |v: u32, lo: u32, hi: u32, delta: i32| {
                if delta > 0 {
                    (hi - v).div_ceil(delta as u32)
                } else if delta < 0 {
                    (v - lo) / delta.unsigned_abs() + 1
                } else {
                    u32::MAX
                }
            };
            let donor = |(x, y), s| {
                let n = exit(x, l, r, dx * s).min(exit(y, t, d, dy * s));
                src[step((x, y), s * n as i32)]
            };
            if (t..d).all(|y| {
                (l..r).all(|x| {
                    let predicted = donor((x, y), 1);
                    predicted == donor((x, y), -1)
                        && (mask[(x, y)][0] != 0 || src[(x, y)] == predicted)
                })
            }) {
                let mut out = src.clone();
                for y in t..d {
                    for x in l..r {
                        if mask[(x, y)][0] != 0 {
                            out[(x, y)] = donor((x, y), 1);
                        }
                    }
                }
                return Some(out);
            }
        }
    }
    None
}

// Count steps between plateaus, not edges in the padding around a mosaic.
fn seams(counts: &[u32]) -> Option<(Vec<u32>, u32)> {
    let threshold = (counts.iter().max()? / 10).max(4);
    let lines: Vec<_> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n >= threshold)
        .map(|(i, _)| i as u32)
        .collect();
    if lines.len() < 4 {
        return None;
    }
    let mut gaps: Vec<_> = lines.windows(2).map(|p| p[1] - p[0]).collect();
    let mid = gaps.len() / 2;
    let pitch = *gaps.select_nth_unstable(mid).1;
    if !(5..=64).contains(&pitch)
        || gaps.iter().filter(|&&g| g.abs_diff(pitch) <= 1).count() * 3 < gaps.len() * 2
    {
        return None;
    }
    Some((lines, pitch))
}

// Zero correction one pitch beyond the first and last complete cells.
fn weights(lines: &[u32], pitch: u32, length: u32) -> Vec<(usize, f32)> {
    let centre = |i: usize| (lines[i] + lines[i + 1] - 1) as f32 * 0.5;
    let mut left = centre(0) - pitch as f32;
    let mut right = centre(0);
    let mut i = 0;
    (0..length)
        .map(|x| {
            let x = x as f32;
            if x > right && i + 1 < lines.len() {
                i += 1;
                left = right;
                right = if i + 1 < lines.len() {
                    centre(i)
                } else {
                    left + pitch as f32
                };
            }
            (i, ((x - left) / (right - left)).clamp(0., 1.))
        })
        .collect()
}

// A flat mosaic cell still carries a local tone. Interpolate only the error
// of the predicted mean so the model's fine strokes survive without tile seams.
pub(super) fn mosaic(src: &RgbImage, mask: &GrayImage, b: BBox, out: &mut RgbImage) {
    let mut columns = vec![0; b.width as usize];
    let mut rows = vec![0; b.height as usize];
    for y in b.y..b.bottom() {
        for x in b.x..b.right() {
            if mask[(x, y)][0] == 0 {
                continue;
            }
            let edge = |dx: u32, dy: u32| {
                let a = src[(x - dx, y - dy)];
                let z = src[(x, y)];
                a != z
                    && mask[(x - dx, y - dy)][0] > 0
                    && (1..=2).all(|i| {
                        src[(x - (i + 1) * dx, y - (i + 1) * dy)] == a
                            && src[(x + i * dx, y + i * dy)] == z
                    })
            };
            if x >= b.x + 3 && x + 2 < b.right() && edge(1, 0) {
                columns[(x - b.x) as usize] += 1;
            }
            if y >= b.y + 3 && y + 2 < b.bottom() && edge(0, 1) {
                rows[(y - b.y) as usize] += 1;
            }
        }
    }
    let (Some((xs, dx)), Some((ys, dy))) = (seams(&columns), seams(&rows)) else {
        return;
    };
    let stride = xs.len() + 1;
    let mut shifts = vec![[0f32; 3]; stride * (ys.len() + 1)];
    let mut cells = 0;
    for (j, yy) in ys.windows(2).enumerate() {
        'cell: for (i, xx) in xs.windows(2).enumerate() {
            let (w, h) = (xx[1] - xx[0], yy[1] - yy[0]);
            if w.abs_diff(dx) > 1 || h.abs_diff(dy) > 1 {
                continue;
            }
            let tone = src[(b.x + xx[0], b.y + yy[0])];
            let mut sum = [0u32; 3];
            for y in yy[0]..yy[1] {
                for x in xx[0]..xx[1] {
                    let p = (b.x + x, b.y + y);
                    if mask[p][0] != 255 || src[p] != tone {
                        continue 'cell;
                    }
                    for c in 0..3 {
                        sum[c] += u32::from(out[p][c]);
                    }
                }
            }
            shifts[(j + 1) * stride + i + 1] =
                std::array::from_fn(|c| f32::from(tone[c]) - sum[c] as f32 / (w * h) as f32);
            cells += 1;
        }
    }
    if cells < 4 {
        return;
    }
    let horizontal = weights(&xs, dx, b.width);
    let vertical = weights(&ys, dy, b.height);
    for (y, (j, v)) in vertical.into_iter().enumerate() {
        for (x, &(i, u)) in horizontal.iter().enumerate() {
            let p = (b.x + x as u32, b.y + y as u32);
            if mask[p][0] == 0 {
                continue;
            }
            for c in 0..3 {
                let row = |k: usize| {
                    shifts[k * stride + i][c] * (1. - u) + shifts[k * stride + i + 1][c] * u
                };
                let correction = row(j) * (1. - v) + row(j + 1) * v;
                out[p][c] = (f32::from(out[p][c]) + correction).round() as u8;
            }
        }
    }
}

fn residual(qa: &ArtifactReport) -> bool {
    qa.findings
        .iter()
        .any(|f| f.kind.starts_with("residual_") || f.kind.starts_with("possible_"))
}

pub(super) fn retry(qa: &ArtifactReport) -> bool {
    qa.score >= 0.4 || residual(qa) || qa.findings.iter().any(|f| f.kind == "straight_seam")
}

pub(super) fn better(first: &ArtifactReport, next: &ArtifactReport) -> bool {
    next.outside_different_pixels == 0
        && (!residual(next) || residual(first))
        && next.score < first.score * 0.95
        && next.detail.continuity_ratio >= first.detail.continuity_ratio
        && (next.detail.continuity_ratio > first.detail.continuity_ratio
            || next.score < first.score * 0.8)
        && match (first.detail.sharpness_ratio, next.detail.sharpness_ratio) {
            (Some(a), Some(b)) => b >= a * 0.9 && b <= a.max(1.) * 1.1,
            (Some(_), None) => false,
            _ => true,
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact_detector::inspect;
    use image::{Luma, Rgb};

    #[test]
    fn grid_tone_preserves_small_details_and_mask_holes() {
        let src = RgbImage::from_fn(64, 64, |x, y| Rgb([120 + 4 * (x / 8 + y / 8) as u8; 3]));
        let mut mask = GrayImage::from_pixel(64, 64, Luma([255]));
        mask[(34, 34)] = Luma([0]);
        let mut out = RgbImage::from_pixel(64, 64, Rgb([100; 3]));
        out[(19, 19)] = Rgb([60; 3]);
        mosaic(&src, &mask, bounds(&mask), &mut out);
        assert_eq!(out[(34, 34)][0], 100);
        assert!(out[(20, 19)][0].abs_diff(136) <= 2);
        assert!(out[(20, 19)][0] - out[(19, 19)][0] >= 39);
        let flat = RgbImage::from_pixel(64, 64, Rgb([100; 3]));
        let saved = out.clone();
        mosaic(&flat, &mask, bounds(&mask), &mut out);
        assert_eq!(saved, out);
    }

    #[test]
    fn repeats_need_matching_context_on_both_sides() {
        let mut src = RgbImage::from_fn(96, 96, |x, y| Rgb([((x + y) % 5 * 40) as u8; 3]));
        let mask = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if (32..64).contains(&x) && (32..64).contains(&y) {
                255
            } else {
                0
            }])
        });
        let expected = src.clone();
        for (x, y, p) in src.enumerate_pixels_mut() {
            if mask[(x, y)][0] != 0 {
                *p = Rgb([17, 103, 251]);
            }
        }
        let out = repeat(&src, &mask, bounds(&mask)).unwrap();
        assert_eq!(out, expected);
        for x in 0..96 {
            for y in 64..96 {
                src[(x, y)] = Rgb([0; 3]);
            }
        }
        assert!(repeat(&src, &mask, bounds(&mask)).is_none());
        let edge = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if x < 32 && (32..64).contains(&y) { 255 } else { 0 }])
        });
        assert!(repeat(&src, &edge, bounds(&edge)).is_none());
    }

    #[test]
    fn separated_bars_and_gapped_strokes_recover_exact_texture() {
        for shape in 0..4 {
            let expected = RgbImage::from_fn(160, 160, |x, y| {
                let ink = if shape < 2 {
                    x % 8 < 2 && y % 8 < 2
                } else {
                    (x + 2 * y) % 7 < 2
                };
                Rgb([if ink { 40 } else { 230 }; 3])
            });
            let mask = GrayImage::from_fn(160, 160, |x, y| {
                let marked = (40..112).contains(&x)
                    && (40..112).contains(&y)
                    && match shape {
                        0 => (40..48).contains(&y) || (64..72).contains(&y) || y >= 104,
                        1 => (40..48).contains(&x) || (64..72).contains(&x) || x >= 104,
                        2 => x.abs_diff(y) <= 4 && y % 16 < 10,
                        _ => x % 24 < 8 && y % 12 < 8,
                    };
                Luma([if marked { 255 } else { 0 }])
            });
            let mut src = expected.clone();
            for (x, y, p) in src.enumerate_pixels_mut() {
                if mask[(x, y)][0] != 0 {
                    *p = Rgb([17, 103, 251]);
                }
            }
            // Whole-image equality also checks holes and every unmasked pixel.
            assert_eq!(
                repeat(&src, &mask, bounds(&mask)).unwrap(),
                expected,
                "shape {shape}"
            );
        }
    }

    #[test]
    fn visible_gaps_must_agree_and_soft_masks_are_not_exact() {
        let expected = RgbImage::from_fn(128, 128, |x, y| Rgb([((x + y) % 5 * 40) as u8; 3]));
        let mut mask = GrayImage::from_fn(128, 128, |x, y| {
            Luma([if ((32..48).contains(&x) || (80..96).contains(&x)) && (32..96).contains(&y) {
                255
            } else {
                0
            }])
        });
        let mut src = expected.clone();
        for (x, y, p) in src.enumerate_pixels_mut() {
            if mask[(x, y)][0] != 0 {
                *p = Rgb([17, 103, 251]);
            }
        }
        src[(64, 64)] = Rgb([17, 103, 251]);
        assert!(repeat(&src, &mask, bounds(&mask)).is_none());
        src[(64, 64)] = expected[(64, 64)];
        mask[(40, 40)] = Luma([128]);
        assert!(repeat(&src, &mask, bounds(&mask)).is_none());
    }

    #[test]
    fn a_single_line_or_blank_paper_is_not_repeat_evidence() {
        let mask = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if (32..64).contains(&x) && (32..64).contains(&y) {
                255
            } else {
                0
            }])
        });
        let blank = RgbImage::from_pixel(96, 96, Rgb([230; 3]));
        assert!(repeat(&blank, &mask, bounds(&mask)).is_none());
        let line = RgbImage::from_fn(96, 96, |x, y| {
            Rgb([if x.abs_diff(y) <= 1 { 40 } else { 230 }; 3])
        });
        assert!(repeat(&line, &mask, bounds(&mask)).is_none());
    }

    #[test]
    fn a_retry_must_improve_the_join_without_an_outside_edit() {
        let src = RgbImage::from_pixel(96, 96, Rgb([150; 3]));
        let mask = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if (16..80).contains(&x) && (16..80).contains(&y) {
                255
            } else {
                0
            }])
        });
        let bad = RgbImage::from_fn(96, 96, |x, y| {
            if mask[(x, y)][0] > 0 {
                Rgb([0; 3])
            } else {
                src[(x, y)]
            }
        });
        let first = inspect(&src, &bad, &mask).unwrap();
        let clean = inspect(&src, &src, &mask).unwrap();
        assert!(retry(&first) && !retry(&clean));
        assert!(better(&first, &clean) && !better(&first, &first) && !better(&clean, &first));
        let mut leak = src.clone();
        leak[(0, 0)] = Rgb([151; 3]);
        assert!(!better(&first, &inspect(&src, &leak, &mask).unwrap()));
        let mut detailed = first;
        detailed.detail.sharpness_ratio = Some(0.8);
        let mut blurred = clean;
        blurred.detail.sharpness_ratio = Some(0.3);
        assert!(!better(&detailed, &blurred));
        blurred.detail.sharpness_ratio = Some(1.5);
        assert!(!better(&detailed, &blurred));
        blurred.detail.sharpness_ratio = Some(0.8);
        blurred.score = detailed.score * 0.9;
        detailed.detail.continuity_ratio = Some(0.5);
        blurred.detail.continuity_ratio = Some(0.5);
        assert!(!better(&detailed, &blurred));
        blurred.detail.continuity_ratio = Some(0.6);
        assert!(better(&detailed, &blurred));
    }
}
