//! Local, uncalibrated review signals. Scores rank evidence, not probabilities.
use crate::types::BBox;
use anyhow::{Result, ensure};
use image::{GrayImage, Rgb, RgbImage};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ArtifactReport {
    /// Maximum retained severity, or zero when no rule fired.
    pub score: f32,
    pub findings: Vec<Finding>,
    pub outside_changed_pixels: u64,
    /// Any decoded RGB difference, including small lossy encoding changes.
    pub outside_different_pixels: u64,
    pub boundary_pairs: u64,
    pub detail: ArtifactDetail,
}

/// Descriptive only: neither ratio contributes to the finding score.
#[derive(Debug, Default, Serialize)]
pub struct ArtifactDetail {
    /// Inside/outside RMS tangential contrast at the result mask boundary.
    pub sharpness_ratio: Option<f32>,
    /// Fraction of strong exterior edges continued inside (0..=1).
    pub continuity_ratio: Option<f32>,
}

#[derive(Default)]
struct BoundarySamples {
    inner_energy: f64,
    outer_energy: f64,
    edges: u64,
    matches: u64,
}

// Mean absolute error between signed RGB steps, so reversed edges don't match.
fn step_error(a: Rgb<u8>, b: Rgb<u8>, c: Rgb<u8>, d: Rgb<u8>) -> f32 {
    let channel = |k: usize| {
        let first = b[k] as i16 - a[k] as i16;
        let second = d[k] as i16 - c[k] as i16;
        first.abs_diff(second) as f32
    };
    (channel(0) + channel(1) + channel(2)) / 3.
}

impl BoundarySamples {
    fn observe(
        &mut self,
        im: &RgbImage,
        mask: &GrayImage,
        (a, b): (Point, Point),
        (c, d): (Point, Point),
    ) {
        let outer = diff(im[a], im[b]);
        self.outer_energy += f64::from(outer).powi(2);
        self.inner_energy += f64::from(diff(im[c], im[d])).powi(2);
        if outer < 24. {
            return;
        }
        self.edges += 1;
        // Allow a one-pixel tangential shift for diagonal contours.
        let (dx, dy) = (d.0 - c.0, d.1 - c.1);
        let prev = (c.0.wrapping_sub(dx), c.1.wrapping_sub(dy));
        let next = (d.0 + dx, d.1 + dy);
        let inside = |p: Point| mask.get_pixel_checked(p.0, p.1).is_some_and(|v| v[0] != 0);
        let aligned = |p, q| step_error(im[a], im[b], im[p], im[q]) <= outer * 0.5;
        if aligned(c, d) || (inside(prev) && aligned(prev, c)) || (inside(next) && aligned(d, next))
        {
            self.matches += 1;
        }
    }

    fn detail(self) -> ArtifactDetail {
        ArtifactDetail {
            sharpness_ratio: (self.outer_energy > 0.)
                .then(|| (self.inner_energy / self.outer_energy).sqrt() as f32),
            continuity_ratio: (self.edges > 0).then(|| self.matches as f32 / self.edges as f32),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Finding {
    pub kind: &'static str,
    pub score: f32,
    pub bbox: BBox,
    /// Supporting pixels or adjacent pairs.
    pub support: u32,
    /// Mean RGB difference, excess edge/texture contrast, or bar flank contrast (0..255).
    pub mean_contrast: f32,
}

impl ArtifactReport {
    fn add(
        &mut self,
        kind: &'static str,
        bbox: BBox,
        support: u32,
        mean_contrast: f32,
        score: f32,
    ) {
        let score = score.clamp(0., 1.);
        let pos = self.findings.partition_point(|f| f.score >= score);
        if pos < 32 {
            self.findings.truncate(31);
            self.findings.insert(
                pos,
                Finding {
                    kind,
                    bbox,
                    support,
                    mean_contrast,
                    score,
                },
            );
            self.score = self.score.max(score);
        }
    }
}

type Point = (u32, u32);
fn diff(a: Rgb<u8>, b: Rgb<u8>) -> f32 {
    (a[0].abs_diff(b[0]) as f32 + a[1].abs_diff(b[1]) as f32 + a[2].abs_diff(b[2]) as f32) / 3.
}

#[derive(Default)]
struct Evidence {
    count: u32,
    sum: f64,
    lo: Point,
    hi: Point,
}
impl Evidence {
    fn push(&mut self, a: Point, b: Point, value: f32) {
        if self.count == 0 {
            self.lo = a;
        }
        self.lo = (self.lo.0.min(a.0), self.lo.1.min(a.1));
        self.hi = (self.hi.0.max(b.0), self.hi.1.max(b.1));
        self.count += 1;
        self.sum += value as f64;
    }
    fn emit(&self, report: &mut ArtifactReport, kind: &'static str, min: u32, scale: f32) {
        if self.count < min {
            return;
        }
        let mean = (self.sum / self.count as f64) as f32;
        let bbox = BBox {
            x: self.lo.0,
            y: self.lo.1,
            width: self.hi.0 - self.lo.0 + 1,
            height: self.hi.1 - self.lo.1 + 1,
        };
        let strength = (mean / scale).min(1.);
        let extent = (self.count as f32 / (min as f32 * 4.)).min(1.);
        report.add(
            kind,
            bbox,
            self.count,
            mean,
            strength * (0.6 + 0.4 * extent),
        );
    }
}

/// Inputs must be registered and equally sized. Any nonzero mask pixel is editable.
/// Linear time, fixed working space; no full-frame intermediate maps.
pub fn inspect(original: &RgbImage, result: &RgbImage, mask: &GrayImage) -> Result<ArtifactReport> {
    let (w, h) = result.dimensions();
    ensure!(
        w > 0 && h > 0 && original.dimensions() == (w, h) && mask.dimensions() == (w, h),
        "expected nonempty, equally sized original, result and mask"
    );
    let mut report = ArtifactReport {
        score: 0.,
        findings: vec![],
        outside_changed_pixels: 0,
        outside_different_pixels: 0,
        boundary_pairs: 0,
        detail: ArtifactDetail::default(),
    };
    let mut samples = BoundarySamples::default();
    // Local support rather than a global fraction: small defects on large pages matter.
    for y0 in (0..h).step_by(32) {
        for x0 in (0..w).step_by(32) {
            let mut outside = Evidence::default();
            let mut boundary = Evidence::default();
            let mut texture = Evidence::default();
            for y in y0..h.min(y0.saturating_add(32)) {
                for x in x0..w.min(x0.saturating_add(32)) {
                    let a = (x, y);
                    let inside = mask[a][0] != 0;
                    if !inside {
                        report.outside_different_pixels += u64::from(original[a] != result[a]);
                        let delta = diff(original[a], result[a]);
                        if delta > 20. {
                            report.outside_changed_pixels += 1;
                            outside.push(a, a, delta);
                        }
                    }
                    for (dx, dy) in [(1, 0), (0, 1)] {
                        let b = (x + dx, y + dy);
                        if b.0 >= w || b.1 >= h || inside == (mask[b][0] != 0) {
                            continue;
                        }
                        report.boundary_pairs += 1;
                        let excess = edge_excess(original, result, mask, a, b);
                        if excess > 14. {
                            boundary.push(a, b, excess);
                        }
                        // Compare tangential gradients on opposite sides. A stroke ending
                        // abruptly or smoothed-away texture unbalances these gradients.
                        let c = (x + dy, y + dx);
                        let d = (b.0 + dy, b.1 + dx);
                        if d.0 < w
                            && d.1 < h
                            && (mask[c][0] != 0) == inside
                            && (mask[d][0] != 0) != inside
                        {
                            let (outer, inner) = if inside {
                                ((b, d), (a, c))
                            } else {
                                ((a, c), (b, d))
                            };
                            samples.observe(result, mask, outer, inner);
                            let added = texture_excess(original, result, mask, outer, inner);
                            if added > 24. {
                                texture.push(a, d, added);
                                // The two edges of a cut stroke can straddle a tile
                                // boundary. Count independent support one pixel deeper.
                                let shift = |p: Point, q: Point| {
                                    (p.0.wrapping_mul(2).wrapping_sub(q.0),
                                     p.1.wrapping_mul(2).wrapping_sub(q.1))
                                };
                                let far = (shift(outer.0, inner.0), shift(outer.1, inner.1));
                                let near = (shift(inner.0, outer.0), shift(inner.1, outer.1));
                                let valid = |p: Point, inside| {
                                    p.0 < w && p.1 < h && (mask[p][0] != 0) == inside
                                };
                                if valid(far.0, false) && valid(far.1, false)
                                    && valid(near.0, true) && valid(near.1, true)
                                {
                                    let support = texture_excess(original, result, mask, far, near);
                                    if support > 24. {
                                        texture.push(a, d, support);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            outside.emit(&mut report, "outside_mask", 12, 90.);
            boundary.emit(&mut report, "boundary_gradient", 5, 100.);
            texture.emit(&mut report, "texture_break", 2, 130.);
        }
    }
    report.detail = samples.detail();
    for vertical in [false, true] {
        let (length, depth) = if vertical { (h, w) } else { (w, h) };
        let point = |t, n| if vertical { (n, t) } else { (t, n) };
        for n in 0..depth {
            let mut seam = Evidence::default();
            let mut gap = 0;
            // Probe parallel edges only for long candidates. Dense hatching can
            // have perfect straight runs even when the source was solid black.
            let finish = |run: &Evidence, report: &mut ArtifactReport| {
                if run.count < 12 {
                    return;
                }
                let (lo, hi) = if vertical {
                    (run.lo.1, run.hi.1)
                } else {
                    (run.lo.0, run.hi.0)
                };
                let span = hi - lo + 1;
                if run.count as f32 / (span as f32) < 0.62 {
                    return;
                }
                let threshold = (run.sum / run.count as f64) as f32 * 0.55;
                // If the same edge already runs into the unmasked context, it is
                // probably a continued panel line, not a cut introduced by paste.
                let reference = (result[point(lo, n)], result[point(lo, n + 1)]);
                let extends = |i| {
                    (n.saturating_sub(3)..=n.saturating_add(3).min(depth - 2)).any(|k| {
                        let a = point(i, k);
                        let b = point(i, k + 1);
                        mask[a][0] == 0
                            && mask[b][0] == 0
                            && diff(original[a], original[b]) >= threshold
                            && step_error(reference.0, reference.1, original[a], original[b])
                                <= threshold.max(8.)
                    })
                };
                if (lo.saturating_sub(8)..lo).filter(|&i| extends(i)).count() >= 5
                    || (hi + 1..(hi + 9).min(length))
                        .filter(|&i| extends(i))
                        .count()
                        >= 5
                {
                    return;
                }
                let mut parallels = 0;
                for k in n.saturating_sub(32)..=n.saturating_add(32).min(depth - 2) {
                    if k == n {
                        continue;
                    }
                    let hits = (lo..=hi)
                        .filter(|&i| {
                            diff(result[point(i, k)], result[point(i, k + 1)]) >= threshold.max(10.)
                        })
                        .count();
                    if hits as f64 >= 0.65 * span as f64 {
                        parallels += 1;
                        if parallels >= 2 {
                            return;
                        }
                    }
                }
                run.emit(report, "straight_seam", 12, 65.);
            };
            let mut bar_start = 0;
            let mut shade = 0;
            for t in 0..length {
                let a = point(t, n);
                if n + 1 < depth {
                    let b = point(t, n + 1);
                    let mut added = 0.;
                    if mask[a][0] != 0 || mask[b][0] != 0 {
                        added = edge_excess(original, result, mask, a, b);
                        // Suppress repeated texture and smooth ramps, not isolated steps.
                        if added > 12. && n > 0 && n < depth - 2 {
                            added -= 0.35
                                * (diff(result[a], result[point(t, n - 1)])
                                    + diff(result[b], result[point(t, n + 2)]));
                        }
                    }
                    if added > 12. {
                        seam.push(a, b, added);
                        gap = 0;
                    } else if seam.count > 0 {
                        gap += 1;
                        if gap >= 4 || (mask[a][0] == 0 && mask[b][0] == 0) {
                            finish(&seam, &mut report);
                            seam = Evidence::default();
                        }
                    }
                }
                let next = extreme(result[a]);
                if next != shade {
                    if shade != 0 && t - bar_start >= 16 && n > 0 && n < depth.saturating_sub(2) {
                        check_bar(result, mask, &mut report, &point, bar_start, t, n, depth);
                    }
                    bar_start = t;
                    shade = next;
                }
            }
            finish(&seam, &mut report);
            if shade != 0 && length - bar_start >= 16 && n > 0 && n < depth.saturating_sub(2) {
                check_bar(
                    result,
                    mask,
                    &mut report,
                    &point,
                    bar_start,
                    length,
                    n,
                    depth,
                );
            }
        }
    }
    residual_strokes(original, result, mask, &mut report);
    residual_mosaic(original, result, mask, &mut report);
    Ok(report)
}

// Ignore modest retouching of a strong, co-located source line. Require
// consistent signed steps on both sides along the tangent, not just a nearby edge.
fn edge_excess(
    original: &RgbImage,
    result: &RgbImage,
    mask: &GrayImage,
    a: Point,
    b: Point,
) -> f32 {
    let boundary = (mask[a][0] == 0) != (mask[b][0] == 0);
    let excess = if boundary {
        boundary_excess(original, result, mask, a, b)
    } else {
        diff(result[a], result[b]) - diff(original[a], original[b])
    };
    if excess <= 12. {
        return excess;
    }
    if boundary && continued_boundary_step(result, mask, a, b) {
        return 0.;
    }
    let contrast = diff(original[a], original[b]);
    let tolerance = (contrast * 0.3).min(32.);
    if contrast < 60. || step_error(original[a], original[b], result[a], result[b]) > tolerance {
        return excess;
    }
    let (dx, dy) = (b.1 - a.1, b.0 - a.0);
    for offset in [-2, -1, 1, 2] {
        let shift = |p: Point| {
            (
                p.0.wrapping_add_signed(offset * dx as i32),
                p.1.wrapping_add_signed(offset * dy as i32),
            )
        };
        let (p, q) = (shift(a), shift(b));
        if q.0 >= original.width()
            || q.1 >= original.height()
            || step_error(original[a], original[b], original[p], original[q]) > tolerance
            || step_error(original[p], original[q], result[p], result[q]) > tolerance
        {
            return excess;
        }
    }
    0.
}

// Match signed steps on both sides, not arbitrary nearby contrast. A contour
// crossing a mask continues at shifted positions; a pasted edge does not.
fn continued_boundary_step(im: &RgbImage, mask: &GrayImage, a: Point, b: Point) -> bool {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let tolerance = (diff(im[a], im[b]) * 0.35).max(8.);
    let (mut inside, mut outside) = (false, false);
    for normal in -3..=3 {
        for tangent in -3..=3 {
            let shift = |p: Point| {
                (
                    p.0.wrapping_add_signed(normal * dx as i32 + tangent * dy as i32),
                    p.1.wrapping_add_signed(normal * dy as i32 + tangent * dx as i32),
                )
            };
            let (p, q) = (shift(a), shift(b));
            if p.0 >= im.width()
                || p.1 >= im.height()
                || q.0 >= im.width()
                || q.1 >= im.height()
                || (mask[p][0] != 0) != (mask[q][0] != 0)
                || step_error(im[a], im[b], im[p], im[q]) > tolerance
            {
                continue;
            }
            if mask[p][0] != 0 {
                inside = true;
            } else {
                outside = true;
            }
            if inside && outside {
                return true;
            }
        }
    }
    false
}

// Match signed tangential steps, allowing rasterized slopes to shift. Newly
// exposed texture is not a break, but exterior lines must still continue inside.
fn texture_excess(
    original: &RgbImage,
    result: &RgbImage,
    mask: &GrayImage,
    outer: (Point, Point),
    inner: (Point, Point),
) -> f32 {
    let (dx, dy) = (inner.1.0 - inner.0.0, inner.1.1 - inner.0.1);
    let mismatch = |im: &RgbImage, (a, b): (Point, Point), (c, d): (Point, Point)| {
        let mut error = diff(im[a], im[b]);
        for offset in -3..=3 {
            if error == 0. {
                break;
            }
            let shift = |p: Point| {
                (
                    p.0.wrapping_add_signed(offset * dx as i32),
                    p.1.wrapping_add_signed(offset * dy as i32),
                )
            };
            let (p, q) = (shift(c), shift(d));
            if p.0 < im.width()
                && p.1 < im.height()
                && q.0 < im.width()
                && q.1 < im.height()
                && (mask[p][0] != 0) == (mask[c][0] != 0)
                && (mask[q][0] != 0) == (mask[c][0] != 0)
            {
                error = error.min(step_error(im[a], im[b], im[p], im[q]));
            }
        }
        error
    };
    let (c, d) = inner;
    let shade = extreme(original[c]);
    let occluded = shade != 0
        && extreme(original[d]) == shade
        && (diff(original[c], result[c]) > 20. || diff(original[d], result[d]) > 20.);
    let mut added = 0_f32;
    if diff(result[outer.0], result[outer.1]) > 24. {
        added = mismatch(result, outer, inner)
            - if occluded {
                0.
            } else {
                mismatch(original, outer, inner)
            };
    }
    if !occluded && diff(result[c], result[d]) > 24. {
        added = added.max(mismatch(result, inner, outer) - mismatch(original, inner, outer));
    }
    added
}

// A solid prior occlusion can have a stronger edge than the seam replacing it.
// Compare to local gradients then, but only if the covered side actually changed.
fn boundary_excess(
    original: &RgbImage,
    result: &RgbImage,
    mask: &GrayImage,
    a: Point,
    b: Point,
) -> f32 {
    let (inner, outer) = if mask[a][0] != 0 { (a, b) } else { (b, a) };
    let mut baseline = diff(original[a], original[b]);
    if extreme(original[inner]) != 0 && diff(original[inner], result[inner]) > 20. {
        let step = |p: Point, q: Point| {
            (
                p.0.wrapping_add(p.0).wrapping_sub(q.0),
                p.1.wrapping_add(p.1).wrapping_sub(q.1),
            )
        };
        let i = step(inner, outer);
        let o = step(outer, inner);
        if let (Some(pi), Some(po)) = (
            result.get_pixel_checked(i.0, i.1),
            result.get_pixel_checked(o.0, o.1),
        ) && mask[i][0] != 0
            && mask[o][0] == 0
            && diff(original[inner], original[i]) < 8.
        {
            baseline = baseline.min(diff(*pi, result[inner]).max(diff(*po, result[outer])));
        }
    }
    diff(result[a], result[b]) - baseline
}

// Label the source, not the intersection: removed pixels must still count
// against survival. A halo keeps short strokes intact across tile boundaries.
fn residual_strokes(
    original: &RgbImage,
    result: &RgbImage,
    mask: &GrayImage,
    report: &mut ArtifactReport,
) {
    let (w, h) = mask.dimensions();
    let mut labels = Vec::new();
    let mut component = Vec::new();
    for y in (0..h).step_by(512) {
        for x in (0..w).step_by(512) {
            let right = x.saturating_add(512).min(w);
            let bottom = y.saturating_add(512).min(h);
            let l = x.saturating_sub(96);
            let t = y.saturating_sub(96);
            let cols = right.saturating_add(96).min(w) - l;
            let rows = bottom.saturating_add(96).min(h) - t;
            labels.clear();
            for j in t..t + rows {
                for i in l..l + cols {
                    let p = (i, j);
                    let [r, g, b] = original[p].0;
                    labels.push(if r.max(g).max(b) <= 48 {
                        -1i8
                    } else if r.min(g).min(b) >= 222 {
                        1
                    } else {
                        0
                    });
                }
            }
            for seed in 0..labels.len() {
                let shade = labels[seed];
                if shade == 0 {
                    continue;
                }
                let p = (l + seed as u32 % cols, t + seed as u32 / cols);
                if mask[p][0] == 0 {
                    continue;
                }
                labels[seed] = 0;
                component.clear();
                component.push((seed as u32 % cols, seed as u32 / cols));
                let mut head = 0;
                while head < component.len() {
                    let (i, j) = component[head];
                    head += 1;
                    for v in j.saturating_sub(1)..=(j + 1).min(rows - 1) {
                        for u in i.saturating_sub(1)..=(i + 1).min(cols - 1) {
                            let label = &mut labels[(v * cols + u) as usize];
                            if *label == shade {
                                *label = 0;
                                component.push((u, v));
                            }
                        }
                    }
                }
                if component.len() < 192 {
                    continue;
                }
                // Principal axes from tile-local second moments. A filled
                // rectangle of side s has variance (s² - 1) / 12.
                let n = component.len() as f64;
                let (mut cx, mut cy) = (0., 0.);
                let mut covered = 0;
                let mut hits = Evidence::default();
                for &(i, j) in &component {
                    cx += i as f64;
                    cy += j as f64;
                    let p = (l + i, t + j);
                    if mask[p][0] != 0 {
                        covered += 1;
                        if diff(original[p], result[p]) <= 20. {
                            hits.push(p, p, 0.);
                        }
                    }
                }
                // A thin mask can cut a bar-shaped slice out of protected ink.
                if (covered as f64) < 0.8 * n {
                    continue;
                }
                cx /= n;
                cy /= n;
                let survival = hits.count as f64 / covered as f64;
                if survival < 0.8
                    || !(x..right).contains(&(l + cx as u32))
                    || !(y..bottom).contains(&(t + cy as u32))
                {
                    continue;
                }
                let (mut xx, mut yy, mut xy) = (0., 0., 0.);
                for &(i, j) in &component {
                    let (dx, dy) = (i as f64 - cx, j as f64 - cy);
                    xx += dx * dx;
                    yy += dy * dy;
                    xy += dx * dy;
                }
                let spread = (xx - yy).hypot(2. * xy);
                let length = (6. * (xx + yy + spread) / n + 1.).sqrt();
                let width = (6. * (xx + yy - spread) / n + 1.).sqrt();
                if !(5.5..=64.).contains(&width)
                    || length < 32.
                    || length < 3.5 * width
                    || n < 0.75 * length * width
                {
                    continue;
                }
                // Probe both sides in both images, including context outside
                // the mask. Reject mask-shaped slices of a solid field.
                let (sin, cos) = (0.5 * (2. * xy).atan2(xx - yy)).sin_cos();
                let mut strong = 0;
                let mut sum = 0.;
                for k in -8..=8 {
                    let along = length * k as f64 / 20.;
                    let sample = |across: f64| {
                        let i = (cx + along * cos - across * sin).round() as i64 + l as i64;
                        let j = (cy + along * sin + across * cos).round() as i64 + t as i64;
                        (i >= 0 && j >= 0 && i < w as i64 && j < h as i64)
                            .then_some((i as u32, j as u32))
                    };
                    let d = width * 0.5 + 2.;
                    let (Some(a), Some(p), Some(b)) = (sample(-d), sample(0.), sample(d)) else {
                        continue;
                    };
                    if mask[p][0] == 0 || diff(original[p], result[p]) > 20. {
                        continue;
                    }
                    let flank = |im: &RgbImage| diff(im[p], im[a]).min(diff(im[p], im[b]));
                    let contrast = flank(original).min(flank(result));
                    if contrast >= 60. {
                        strong += 1;
                        sum += contrast;
                    }
                }
                if strong >= 12 {
                    let mean = sum / strong as f32;
                    report.add(
                        if shade < 0 {
                            "residual_dark_stroke"
                        } else {
                            "residual_white_stroke"
                        },
                        BBox {
                            x: hits.lo.0,
                            y: hits.lo.1,
                            width: hits.hi.0 - hits.lo.0 + 1,
                            height: hits.hi.1 - hits.lo.1 + 1,
                        },
                        hits.count,
                        mean,
                        survival as f32 * (0.72 + 0.26 * (mean / 160.).min(1.)),
                    );
                }
            }
        }
    }
}

// A detected grid on the original alone isn't evidence that it survived.
// Require the same grid on both images with substantial unchanged coverage.
// Use bounded tiles with a context halo; only inspect tiles with active pixels.
fn residual_mosaic(
    original: &RgbImage,
    result: &RgbImage,
    mask: &GrayImage,
    report: &mut ArtifactReport,
) {
    use crate::eromanga_seg::detect_mosaic_mask;
    use image::imageops::crop_imm;
    let (w, h) = mask.dimensions();
    for y in (0..h).step_by(512) {
        for x in (0..w).step_by(512) {
            let x1 = x.saturating_add(512).min(w);
            let y1 = y.saturating_add(512).min(h);
            let unchanged =
                |i, j| mask[(i, j)][0] != 0 && diff(original[(i, j)], result[(i, j)]) < 12.;
            if (y..y1)
                .flat_map(|j| (x..x1).map(move |i| (i, j)))
                .filter(|&(i, j)| unchanged(i, j))
                .take(512)
                .count()
                < 512
            {
                continue;
            }
            let l = x.saturating_sub(64);
            let t = y.saturating_sub(64);
            let detect = |im| {
                detect_mosaic_mask(
                    &crop_imm(
                        im,
                        l,
                        t,
                        x1.saturating_add(64).min(w) - l,
                        y1.saturating_add(64).min(h) - t,
                    )
                    .to_image(),
                )
            };
            let before = detect(original);
            if !before.iter().any(|&v| v != 0) {
                continue;
            }
            let after = detect(result);
            let mut hits = Evidence::default();
            let mut overlap = 0;
            let mut edges = [0; 2];
            for j in y..y1 {
                for i in x..x1 {
                    let p = (i - l, j - t);
                    if mask[(i, j)][0] != 0 && before[p][0] != 0 && after[p][0] != 0 {
                        overlap += 1;
                        if unchanged(i, j) {
                            let a = (i, j);
                            hits.push(a, a, diff(original[a], result[a]));
                            // Overlapping detector masks can include flat padding.
                            // Require surviving grid transitions in both directions.
                            for (axis, b) in [(i + 1, j), (i, j + 1)].into_iter().enumerate() {
                                if b.0 < w
                                    && b.1 < h
                                    && unchanged(b.0, b.1)
                                    && diff(original[a], original[b]) >= 12.
                                    && diff(result[a], result[b]) >= 12.
                                {
                                    edges[axis] += 1;
                                }
                            }
                        }
                    }
                }
            }
            if hits.count >= 512 && hits.count * 4 >= overlap * 3 && edges.iter().all(|&n| n >= 12)
            {
                report.add(
                    "possible_mosaic",
                    BBox {
                        x: hits.lo.0,
                        y: hits.lo.1,
                        width: hits.hi.0 - hits.lo.0 + 1,
                        height: hits.hi.1 - hits.lo.1 + 1,
                    },
                    hits.count,
                    (hits.sum / hits.count as f64) as f32,
                    0.7,
                );
            }
        }
    }
}

fn extreme(p: Rgb<u8>) -> i8 {
    if p[0].max(p[1]).max(p[2]) <= 24 {
        -1
    } else if p[0].min(p[1]).min(p[2]) >= 244 {
        1
    } else {
        0
    }
}

// Only examine disjoint long runs. Require a common thickness and two contrasting
// flanks across most of the run. Cap thickness probes independently of image size.
fn check_bar(
    im: &RgbImage,
    mask: &GrayImage,
    report: &mut ArtifactReport,
    point: &impl Fn(u32, u32) -> Point,
    start: u32,
    end: u32,
    n: u32,
    depth: u32,
) {
    let mid = start + (end - start) / 2;
    let shade = extreme(im[point(mid, n)]);
    if extreme(im[point(mid, n - 1)]) == shade || extreme(im[point(mid, n + 1)]) != shade {
        return;
    }
    let limit = ((end - start) / 4).min(64).min(depth - n - 1);
    let Some(thickness) = (2..=limit).find(|&k| extreme(im[point(mid, n + k)]) != shade) else {
        return;
    };
    let mut hits = 0;
    let mut sum = 0_f64;
    for t in start..end {
        let top = point(t, n);
        let bottom = point(t, n + thickness - 1);
        if mask[point(t, n + thickness / 2)][0] == 0
            || (1..thickness).any(|k| extreme(im[point(t, n + k)]) != shade)
        {
            continue;
        }
        let contrast =
            diff(im[top], im[point(t, n - 1)]).min(diff(im[bottom], im[point(t, n + thickness)]));
        if contrast >= 65. {
            hits += 1;
            sum += contrast as f64;
        }
    }
    if hits as f32 >= 0.8 * (end - start) as f32 {
        let (x, y) = point(start, n);
        let (right, bottom) = point(end - 1, n + thickness - 1);
        report.add(
            if shade < 0 {
                "possible_black_bar"
            } else {
                "possible_white_bar"
            },
            BBox {
                x,
                y,
                width: right - x + 1,
                height: bottom - y + 1,
            },
            hits,
            (sum / hits as f64) as f32,
            0.65,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    fn scene() -> (RgbImage, GrayImage) {
        (
            RgbImage::from_pixel(96, 80, Rgb([180; 3])),
            GrayImage::from_fn(96, 80, |x, y| {
                Luma([if (16..80).contains(&x) && (12..68).contains(&y) {
                    255
                } else {
                    0
                }])
            }),
        )
    }
    fn has(r: &ArtifactReport, k: &str) -> bool {
        r.findings.iter().any(|f| f.kind == k)
    }
    #[test]
    fn new_rectangle_not_existing_panel() {
        let (a, m) = scene();
        let mut b = a.clone();
        for (x, y, p) in b.enumerate_pixels_mut() {
            if m[(x, y)][0] > 0 {
                *p = Rgb([90; 3]);
            }
        }
        let r = inspect(&a, &b, &m).unwrap();
        assert!(has(&r, "straight_seam") && has(&r, "boundary_gradient"));
        assert_eq!(inspect(&b, &b, &m).unwrap().score, 0.);
        assert_eq!(inspect(&b, &a, &m).unwrap().score, 0.);
    }
    #[test]
    fn interrupted_stroke() {
        let (mut a, m) = scene();
        for x in 0..96 {
            a[(x, 24)] = Rgb([60; 3]);
        }
        let mut b = a.clone();
        for x in 16..80 {
            b[(x, 24)] = Rgb([180; 3]);
        }
        let intact = inspect(&a, &a, &m).unwrap();
        let broken = inspect(&a, &b, &m).unwrap();
        assert_eq!(intact.detail.continuity_ratio, Some(1.));
        assert_eq!(broken.detail.continuity_ratio, Some(0.));
        assert!(has(&broken, "texture_break"));
    }

    #[test]
    fn restored_contours_cross_many_thin_masks() {
        for transpose in [false, true] {
            let point = |x, y| if transpose { (y, x) } else { (x, y) };
            let mut natural = RgbImage::new(192, 192);
            let mut mask = GrayImage::new(192, 192);
            for y in 0..192 {
                for x in 0..192 {
                    let p = point(x, y);
                    natural[p] = Rgb([if (x + 3 * y) % 48 < 24 { 80 } else { 180 }; 3]);
                    if (12..180).contains(&x) && (8..16).contains(&(y % 24)) {
                        mask[p] = Luma([if x % 2 == 0 { 1 } else { 255 }]);
                    }
                }
            }
            let mut original = natural.clone();
            for (x, y, p) in original.enumerate_pixels_mut() {
                if mask[(x, y)][0] != 0 {
                    *p = Rgb([0; 3]);
                }
            }
            let report = inspect(&original, &natural, &mask).unwrap();
            assert!(report.boundary_pairs > 1_000);
            for kind in ["boundary_gradient", "texture_break", "straight_seam"] {
                assert!(!has(&report, kind), "{transpose}: {kind}");
            }
        }
    }

    #[test]
    fn occlusion_does_not_excuse_missing_or_reversed_contours() {
        let (mut natural, mask) = scene();
        for x in 0..96 {
            for y in 28..40 {
                natural[(x, y)] = Rgb([60; 3]);
            }
        }
        let mut occluded = natural.clone();
        let mut missing = natural.clone();
        let mut reversed = natural.clone();
        for (x, y, p) in occluded.enumerate_pixels_mut() {
            if mask[(x, y)][0] != 0 {
                *p = Rgb([0; 3]);
                missing[(x, y)] = Rgb([180; 3]);
                reversed[(x, y)] = Rgb([if (28..40).contains(&y) { 180 } else { 60 }; 3]);
            }
        }
        assert!(has(
            &inspect(&occluded, &missing, &mask).unwrap(),
            "texture_break"
        ));
        assert!(has(
            &inspect(&natural, &reversed, &mask).unwrap(),
            "texture_break"
        ));
    }

    #[test]
    fn new_interior_texture_requires_a_visible_source_to_prove_a_break() {
        let (flat, mask) = scene();
        let mut textured = flat.clone();
        let mut occluded = flat.clone();
        for (x, y, p) in occluded.enumerate_pixels_mut() {
            if mask[(x, y)][0] != 0 {
                *p = Rgb([0; 3]);
                if (28..40).contains(&y) {
                    textured[(x, y)] = Rgb([60; 3]);
                }
            }
        }
        assert!(has(
            &inspect(&flat, &textured, &mask).unwrap(),
            "texture_break"
        ));
        assert!(!has(
            &inspect(&occluded, &textured, &mask).unwrap(),
            "texture_break"
        ));
    }

    #[test]
    fn restored_bent_contour_is_not_a_straight_seam() {
        let mask = GrayImage::from_fn(96, 96, |x, y| {
            Luma([u8::from((16..80).contains(&x) && (20..76).contains(&y))])
        });
        let natural = RgbImage::from_fn(96, 96, |x, y| {
            let bend = (20u32.saturating_sub(y) + y.saturating_sub(75)).div_ceil(8);
            Rgb([if x < 48 + bend { 180 } else { 80 }; 3])
        });
        let mut original = natural.clone();
        for (x, y, p) in original.enumerate_pixels_mut() {
            if mask[(x, y)][0] != 0 {
                *p = Rgb([0; 3]);
            }
        }
        assert!(!has(
            &inspect(&original, &natural, &mask).unwrap(),
            "straight_seam"
        ));
        let mut reversed_context = natural.clone();
        for (x, y, p) in reversed_context.enumerate_pixels_mut() {
            if mask[(x, y)][0] == 0 {
                *p = Rgb([if p[0] == 180 { 80 } else { 180 }; 3]);
                original[(x, y)] = *p;
            }
        }
        assert!(has(
            &inspect(&original, &reversed_context, &mask).unwrap(),
            "straight_seam"
        ));
    }

    #[test]
    fn flat_paste_after_occlusion_still_has_boundary_and_seam() {
        let (_, mask) = scene();
        let mut original = RgbImage::from_pixel(96, 80, Rgb([180; 3]));
        let mut result = original.clone();
        for (x, y, p) in original.enumerate_pixels_mut() {
            if mask[(x, y)][0] != 0 {
                *p = Rgb([0; 3]);
                result[(x, y)] = Rgb([90; 3]);
            }
        }
        let report = inspect(&original, &result, &mask).unwrap();
        assert!(has(&report, "boundary_gradient"));
        assert!(has(&report, "straight_seam"));
    }

    #[test]
    fn local_blur_reduces_sharpness() {
        let (flat, mask) = scene();
        let empty = inspect(&flat, &flat, &mask).unwrap().detail;
        assert_eq!(empty.sharpness_ratio, None);
        assert_eq!(empty.continuity_ratio, None);
        let sharp = RgbImage::from_fn(96, 80, |_, y| Rgb([if y % 4 < 2 { 60 } else { 180 }; 3]));
        let mut blurred = sharp.clone();
        for (x, y, p) in blurred.enumerate_pixels_mut() {
            if mask[(x, y)][0] != 0 {
                // Three-tap [1, 2, 1] / 4 on two-pixel stripes.
                *p = Rgb([if y % 4 < 2 { 90 } else { 150 }; 3]);
            }
        }
        assert_eq!(
            inspect(&sharp, &sharp, &mask)
                .unwrap()
                .detail
                .sharpness_ratio,
            Some(1.)
        );
        assert_eq!(
            inspect(&sharp, &blurred, &mask)
                .unwrap()
                .detail
                .sharpness_ratio,
            Some(0.5)
        );
    }

    #[test]
    fn modest_line_retouch_not_a_new_seam() {
        let panel =
            |tone| RgbImage::from_fn(64, 64, |x, _| Rgb([if x < 32 { 180 } else { tone }; 3]));
        let mask = GrayImage::from_fn(64, 64, |x, _| Luma([u8::from(x >= 32)]));
        let result = panel(60);
        let old = inspect(&panel(80), &result, &mask).unwrap();
        assert_eq!(old.boundary_pairs, 64);
        for kind in ["boundary_gradient", "straight_seam"] {
            assert!(!has(&old, kind));
            assert!(has(&inspect(&panel(180), &result, &mask).unwrap(), kind));
            assert!(has(&inspect(&panel(120), &result, &mask).unwrap(), kind));
        }
        let full = GrayImage::from_pixel(64, 64, Luma([1]));
        assert!(!has(
            &inspect(&panel(80), &result, &full).unwrap(),
            "straight_seam"
        ));
    }
    #[test]
    fn outside_tolerance_and_local_damage() {
        let (a, m) = scene();
        let mut b = RgbImage::from_pixel(96, 80, Rgb([188; 3]));
        assert_eq!(inspect(&a, &b, &m).unwrap().score, 0.);
        for x in 2..10 {
            for y in 2..10 {
                b[(x, y)] = Rgb([20; 3]);
            }
        }
        let r = inspect(&a, &b, &m).unwrap();
        assert_eq!(r.outside_changed_pixels, 64);
        assert_eq!(r.outside_different_pixels, 96 * 80 - 64 * 56);
        assert!(has(&r, "outside_mask"));
    }
    #[test]
    fn grid_must_survive_inside_mask() {
        let flat = RgbImage::from_pixel(192, 192, Rgb([150; 3]));
        let mut original = flat.clone();
        let mut mask = GrayImage::new(192, 192);
        for y in 40..152 {
            for x in 40..152 {
                original[(x, y)] = Rgb([if (x / 8 + y / 8) % 2 == 0 { 40 } else { 235 }; 3]);
                mask[(x, y)] = Luma([255]);
            }
        }
        assert!(has(
            &inspect(&original, &original, &mask).unwrap(),
            "possible_mosaic"
        ));
        assert!(!has(
            &inspect(&original, &flat, &mask).unwrap(),
            "possible_mosaic"
        ));
    }

    fn stroke(angle: f64, width: f64, tone: u8) -> RgbImage {
        let (s, c) = angle.sin_cos();
        RgbImage::from_fn(144, 144, |x, y| {
            let (x, y) = (x as f64 - 71.5, y as f64 - 71.5);
            let inside = (x * c + y * s).abs() < 45. && (y * c - x * s).abs() < width / 2.;
            Rgb([if inside { tone } else { 135 }; 3])
        })
    }

    #[test]
    fn persistent_strokes_at_multiple_angles() {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
        let mask = GrayImage::from_pixel(144, 144, Luma([255]));
        for angle in [0., FRAC_PI_2, FRAC_PI_4, -0.37] {
            for (tone, kind) in [(8, "residual_dark_stroke"), (252, "residual_white_stroke")] {
                let a = stroke(angle, 12., tone);
                let b = stroke(angle, 12., if tone == 8 { 22 } else { 238 });
                let report = inspect(&a, &b, &mask).unwrap();
                let f = &report.findings[0];
                assert_eq!(f.kind, kind);
                assert!(f.support > 950 && f.score > 0.8);
                assert!(f.bbox.x > 0 && f.bbox.right() < 144);
            }
        }
    }

    #[test]
    fn reject_removed_partial_new_and_thin_strokes() {
        let mask = GrayImage::from_pixel(144, 144, Luma([255]));
        let a = stroke(0.7, 12., 0);
        let flat = stroke(0.7, 12., 135);
        let mut partial = a.clone();
        for (x, _, p) in partial.enumerate_pixels_mut() {
            if x < 72 {
                *p = Rgb([135; 3]);
            }
        }
        let thin = stroke(0.7, 3., 0);
        for (before, after) in [(&a, &flat), (&flat, &a), (&a, &partial), (&thin, &thin)] {
            assert!(!has(
                &inspect(before, after, &mask).unwrap(),
                "residual_dark_stroke"
            ));
        }
    }

    #[test]
    fn thin_masks_do_not_turn_protected_contours_into_residual_bars() {
        for tone in [8, 252] {
            let mut natural = RgbImage::from_pixel(256, 224, Rgb([135; 3]));
            let mut mask = GrayImage::new(256, 224);
            for row in 0..8 {
                let top = 8 + row * 22;
                for y in top..top + 8 {
                    for x in 4..252 {
                        natural[(x, y)] = Rgb([tone; 3]);
                        if (64..128).contains(&x) && (top + 1..top + 7).contains(&y) {
                            mask[(x, y)] = Luma([255]);
                        }
                    }
                }
            }
            let report = inspect(&natural, &natural, &mask).unwrap();
            assert!(!has(&report, "residual_dark_stroke"));
            assert!(!has(&report, "residual_white_stroke"));
            for y in 200..208 {
                for x in 64..160 {
                    natural[(x, y)] = Rgb([tone; 3]);
                    mask[(x, y)] = Luma([255]);
                }
            }
            let report = inspect(&natural, &natural, &mask).unwrap();
            assert!(has(
                &report,
                if tone == 8 {
                    "residual_dark_stroke"
                } else {
                    "residual_white_stroke"
                }
            ));
        }
    }

    #[test]
    fn remaining_bar() {
        let (mut a, m) = scene();
        for x in 20..72 {
            for y in 30..36 {
                a[(x, y)] = Rgb([0; 3]);
            }
        }
        let r = inspect(&a, &a, &m).unwrap();
        assert!(has(&r, "possible_black_bar"));
        assert_eq!(r.findings[0].bbox.height, 6);
    }
    #[test]
    fn interior_join_with_small_gaps_and_old_black_border() {
        let (_, m) = scene();
        let a = RgbImage::from_fn(96, 80, |x, y| {
            Rgb([if m[(x, y)][0] > 0 { 0 } else { 180 }; 3])
        });
        let b = RgbImage::from_fn(96, 80, |x, y| {
            Rgb(
                [if (23..74).contains(&x) && (25..48).contains(&y) && x % 9 != 0 {
                    110
                } else {
                    180
                }; 3],
            )
        });
        let r = inspect(&a, &b, &m).unwrap();
        assert!(
            r.findings
                .iter()
                .any(|f| f.kind == "straight_seam" && f.bbox.y == 24 && f.bbox.width >= 48)
        );
        assert!(!has(&inspect(&b, &b, &m).unwrap(), "straight_seam"));
    }
    #[test]
    fn white_bar_and_hatching() {
        let (mut a, m) = scene();
        for x in 24..29 {
            for y in 18..60 {
                a[(x, y)] = Rgb([255; 3]);
            }
        }
        assert!(has(&inspect(&a, &a, &m).unwrap(), "possible_white_bar"));
        let full = GrayImage::from_pixel(96, 80, Luma([255]));
        let stripes = RgbImage::from_fn(96, 80, |x, _| Rgb([if x % 8 < 4 { 80 } else { 220 }; 3]));
        assert!(!has(
            &inspect(&RgbImage::new(96, 80), &stripes, &full).unwrap(),
            "straight_seam"
        ));
    }
    #[test]
    fn dimensions_and_bounds() {
        let (a, m) = scene();
        assert!(inspect(&a, &a, &GrayImage::new(1, 1)).is_err());
        let b = RgbImage::from_fn(96, 80, |x, _| Rgb([if x % 4 < 2 { 80 } else { 220 }; 3]));
        let r = inspect(&a, &b, &m).unwrap();
        assert!(!r.findings.is_empty() && r.findings.len() <= 32);
        assert!(r.findings.iter().all(|f| (0.0..=1.0).contains(&f.score)
            && f.bbox.right() <= 96
            && f.bbox.bottom() <= 80));
    }
}
