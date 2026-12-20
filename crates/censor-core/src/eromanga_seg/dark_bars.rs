//! Translucent dark bar censor stacks.
//!
//! Er0mangaSeg is trained on solid black rectangles and misses the common
//! publisher style of several semi-transparent grey bars laid across an
//! illustration: the model's probability inside those bars stays near zero.
//! What distinguishes a bar is still geometric: two straight parallel long
//! edges at the same x span, with the interior darker than the bands just
//! outside. One bar is never enough (line art and text have such edges too);
//! only a stack of at least three aligned, similar bars is reported.
//!
//! Like [`super::white_bars`], this is a host heuristic and not part of any
//! ported network. Pixel lengths are stated for a page whose longest side is
//! [`REFERENCE_EXTENT`] and scale linearly with the page.

use image::{GrayImage, RgbImage};

/// Longest page side for which the pixel lengths below are stated.
const REFERENCE_EXTENT: f64 = 1808.0;

/// Candidate bar thickness range, in reference pixels.
const MIN_THICKNESS: f64 = 10.0;
const MAX_THICKNESS: f64 = 50.0;
/// Shortest candidate bar, in reference pixels.
const MIN_WIDTH: f64 = 50.0;
/// Largest gap between passing columns inside one bar (callous art inside).
const MAX_GAP: f64 = 12.0;
/// Rows averaged just inside/outside an edge.
const EDGE_BAND: f64 = 3.0;

/// Interior must be at most this fraction of the surrounding bands, and at
/// least [`MIN_CONTRAST`] darker (0-255 luma), to count as an overlay.
const EDGE_RATIO: f32 = 0.85;
const INTERIOR_RATIO: f32 = 0.86;
const MIN_CONTRAST: f32 = 6.0;
const MIN_INTERIOR_CONTRAST: f32 = 8.0;
/// Share of a candidate's columns that must pass its checks.
const MIN_FILL: f64 = 0.45;

/// Stack geometry: bars must be parallel (they are horizontal in this pass),
/// align in x, have similar thickness and width, and sit close together.
const MAX_THICKNESS_RATIO: f64 = 1.5;
const MIN_WIDTH_OVERLAP: f64 = 0.6;
const MAX_WIDTH_RATIO: f64 = 2.5;
const MAX_CENTER_OFFSET: f64 = 0.12;
const MIN_SEPARATION: f64 = 1.5;
const MAX_SEPARATION: f64 = 12.0;
const MIN_STACK_BARS: usize = 3;

#[derive(Debug, Clone, Copy)]
struct Bar {
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    count: usize,
    width: usize,
}

impl Bar {
    fn thickness(&self) -> usize {
        self.bottom - self.top
    }

    fn center_x(&self) -> f64 {
        (self.left + self.right) as f64 * 0.5
    }

    fn center_y(&self) -> f64 {
        (self.top + self.bottom) as f64 * 0.5
    }
}

/// Marks stacked translucent dark bars on `image`.
///
/// The mask has the page's size and holds 255 on detected bar pixels and 0
/// elsewhere. It is empty when the page carries no stack.
pub(super) fn dark_bar_mask(image: &RgbImage) -> GrayImage {
    let (width, height) = image.dimensions();
    let mut mask = GrayImage::new(width, height);
    let longest = width.max(height) as f64;
    let factor = ((longest / REFERENCE_EXTENT).round() as usize).max(1);
    let (small_width, small_height) = (
        (width as usize).div_ceil(factor),
        (height as usize).div_ceil(factor),
    );
    if small_width < 24 || small_height < 24 {
        return mask;
    }
    let scale = small_width.max(small_height) as f64 / REFERENCE_EXTENT;
    let luma = downscale_luma(image, small_width, small_height, factor);
    let candidates = find_bars(&luma, small_width, small_height, scale);
    if candidates.len() < MIN_STACK_BARS {
        return mask;
    }
    let bars = select_stack(&candidates, scale);
    if bars.is_empty() {
        return mask;
    }
    let page_width = width as usize;
    let raw: &mut [u8] = &mut mask;
    for bar in bars {
        let cap = lower_cap(&luma, small_width, bar);
        for index in cap {
            let x = index % small_width * factor;
            let y = index / small_width * factor;
            for row in y..(y + factor).min(height as usize) {
                raw[row * page_width + x..row * page_width + (x + factor).min(page_width)].fill(255);
            }
        }
        let (mean, count) = (bar.top..bar.bottom).fold((0., 0usize), |(sum, n), y| {
            let row = &luma[y * small_width + bar.left..y * small_width + bar.right];
            (sum + row.iter().sum::<f32>(), n + row.len())
        });
        let opaque = mean <= 40. * count as f32;
        for y in bar.top * factor..(bar.bottom * factor).min(height as usize) {
            for x in bar.left * factor..(bar.right * factor).min(width as usize) {
                if !opaque || luma[y / factor * small_width + x / factor] <= 80. {
                    raw[y * page_width + x] = 255;
                }
            }
        }
    }
    mask
}

// A solid closing stroke can bend down from both ends of a horizontal bar.
// Follow only connected black ink locally; require two substantial shoulders
// separated by light space and a narrower, centred tip before painting it.
fn lower_cap(luma: &[f32], width: usize, bar: Bar) -> Vec<usize> {
    let t = bar.thickness();
    let cx = (bar.left + bar.right) / 2;
    let cy = (bar.top + bar.bottom) / 2;
    let seed = cy * width + cx;
    let height = luma.len() / width;
    if luma[seed] > 64.0 || bar.bottom + 2 * t >= height {
        return Vec::new();
    }
    let left = cx.saturating_sub(bar.width + t);
    let right = (cx + bar.width + t).min(width - 1);
    let top = bar.top.saturating_sub(3 * t / 2);
    let bottom = (bar.bottom + 4 * t).min(height - 1);
    let stride = right - left + 1;
    let mut seen = vec![false; stride * (bottom - top + 1)];
    let mut pixels = vec![seed];
    seen[(cy - top) * stride + cx - left] = true;
    let mut cursor = 0;
    let mut deepest = cy;
    while cursor < pixels.len() {
        let index = pixels[cursor];
        cursor += 1;
        let (x, y) = (index % width, index / width);
        deepest = deepest.max(y);
        for ny in y.saturating_sub(1).max(top)..=(y + 1).min(bottom) {
            for nx in x.saturating_sub(1).max(left)..=(x + 1).min(right) {
                let slot = (ny - top) * stride + nx - left;
                let next = ny * width + nx;
                if !seen[slot] && luma[next] <= 64.0 {
                    seen[slot] = true;
                    pixels.push(next);
                }
            }
        }
    }
    if deepest < bar.bottom + 2 * t || deepest == bottom {
        return Vec::new();
    }
    let mut shoulders = [0; 2];
    let mut middle = 0;
    let mut tip = 0;
    let mut outside_tip = 0;
    for &index in &pixels {
        let (x, y) = (index % width, index / width);
        let dx = x.abs_diff(cx);
        if y == bar.bottom + t {
            if dx >= 2 * t {
                shoulders[usize::from(x > cx)] += 1;
            } else if dx < t {
                middle += 1;
            }
        }
        if y == deepest - t / 2 {
            if dx > 2 * t {
                outside_tip += 1;
            } else {
                tip += 1;
            }
        }
    }
    if shoulders.iter().any(|&count| count < t) || middle > t || tip < t || outside_tip > t / 2 {
        return Vec::new();
    }
    pixels
}

fn downscale_luma(image: &RgbImage, width: usize, height: usize, factor: usize) -> Vec<f32> {
    let (page_width, page_height) = (image.width() as usize, image.height() as usize);
    let raw = image.as_raw();
    let mut luma = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut total = 0.0_f32;
            let mut count = 0.0_f32;
            for row in (y * factor)..((y + 1) * factor).min(page_height) {
                for column in (x * factor)..((x + 1) * factor).min(page_width) {
                    let at = (row * page_width + column) * 3;
                    let value = 299 * u32::from(raw[at])
                        + 587 * u32::from(raw[at + 1])
                        + 114 * u32::from(raw[at + 2]);
                    total += value as f32 / 1000.0;
                    count += 1.0;
                }
            }
            luma[y * width + x] = total / count.max(1.0);
        }
    }
    luma
}

/// Column prefix sums over rows, so any vertical range mean is O(1).
fn column_prefix(luma: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut prefix = vec![0.0_f32; (height + 1) * width];
    for y in 0..height {
        for x in 0..width {
            prefix[(y + 1) * width + x] = prefix[y * width + x] + luma[y * width + x];
        }
    }
    prefix
}

fn mean_rows(prefix: &[f32], width: usize, x: usize, top: usize, bottom: usize) -> f32 {
    let sum = prefix[bottom * width + x] - prefix[top * width + x];
    sum / (bottom - top).max(1) as f32
}

/// Mean and variance of a rectangle, using column prefix sums.
fn rect_stats(
    prefix: &[f32],
    squares: &[f32],
    width: usize,
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
) -> (f32, f32) {
    let mut sum = 0.0_f32;
    let mut sum2 = 0.0_f32;
    for x in left..right {
        sum += prefix[bottom * width + x] - prefix[top * width + x];
        sum2 += squares[bottom * width + x] - squares[top * width + x];
    }
    let count = ((right - left) * (bottom - top)).max(1) as f32;
    let mean = sum / count;
    (mean, (sum2 / count - mean * mean).max(0.0))
}

/// A translucent bar darkens the artwork beneath it and keeps its texture, so
/// its interior standard deviation cannot exceed the surroundings' much. This
/// rejects text rows, hair and line-art folds that happen to align.
fn bar_uniform_enough(
    prefix: &[f32],
    squares: &[f32],
    width: usize,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    band: usize,
    support: usize,
) -> bool {
    let (inside_mean, inside_var) = rect_stats(prefix, squares, width, left, right, top, bottom);
    // Fine ink on paper can match both edges in alternating columns. A
    // high-variance interior needs continuous support across most of the band.
    if support * 3 < (right - left) * 2 && inside_var > 48. * 48. {
        return false;
    }
    let (above_mean, above_var) =
        rect_stats(prefix, squares, width, left, right, top.saturating_sub(band), top);
    let (below_mean, below_var) =
        rect_stats(prefix, squares, width, left, right, bottom, bottom + band);
    if inside_mean <= 40. {
        // Flat opaque rules on white paper need artwork support, not just alignment.
        if above_mean >= 237. && below_mean >= 237. {
            return false;
        }
        // An oval/brush stroke has a short flat crest, but much longer centre ink.
        let middle = (top + bottom) / 2;
        let mut ink_left = left;
        let mut ink_right = right;
        while ink_left > 0 && mean_rows(prefix, width, ink_left - 1, middle, middle + 1) <= 64. {
            ink_left -= 1;
        }
        while ink_right < width && mean_rows(prefix, width, ink_right, middle, middle + 1) <= 64. {
            ink_right += 1;
        }
        let span = (right - left) as f64;
        if (ink_right - ink_left) as f64 > span + (0.05 * span).max(3.) {
            return false;
        }
    }
    let outside_std = ((above_var + below_var) * 0.5).sqrt();
    let inside_std = inside_var.sqrt();
    inside_std <= outside_std * 1.15 + 3.0
}

fn squared_prefix(luma: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut prefix = vec![0.0_f32; (height + 1) * width];
    for y in 0..height {
        for x in 0..width {
            let value = luma[y * width + x];
            prefix[(y + 1) * width + x] = prefix[y * width + x] + value * value;
        }
    }
    prefix
}

fn find_bars(luma: &[f32], width: usize, height: usize, scale: f64) -> Vec<Bar> {
    let prefix = column_prefix(luma, width, height);
    let squares = squared_prefix(luma, width, height);
    let band = (EDGE_BAND * scale).round().clamp(1.0, 16.0) as usize;
    let min_thickness = (MIN_THICKNESS * scale).round().clamp(4.0, 400.0) as usize;
    let max_thickness = (MAX_THICKNESS * scale).round().max((min_thickness + 4) as f64) as usize;
    let min_width = (MIN_WIDTH * scale).round().clamp(16.0, 2000.0) as usize;
    let max_gap = (MAX_GAP * scale).round().clamp(2.0, 128.0) as usize;

    // Shear edge tests, independent of pairing: top edge at row y compares the
    // band above with the band below; bottom edge is the mirror.
    let mut top_ok = vec![0_u8; height * width];
    let mut bottom_ok = vec![0_u8; height * width];
    for y in band..=height.saturating_sub(band) {
        for x in 0..width {
            let above = mean_rows(&prefix, width, x, y - band, y);
            let below_in = mean_rows(&prefix, width, x, y, y + band);
            if below_in <= above * EDGE_RATIO && above - below_in >= MIN_CONTRAST {
                top_ok[y * width + x] = 1;
            }
            if above <= below_in * EDGE_RATIO && below_in - above >= MIN_CONTRAST {
                bottom_ok[y * width + x] = 1;
            }
        }
    }

    let mut candidates: Vec<Bar> = Vec::new();
    let mut ok = vec![0_u8; width];
    for top in band..=height.saturating_sub(band + min_thickness) {
        let top_row = &top_ok[top * width..(top + 1) * width];
        let mut top_count = 0_usize;
        for &flag in top_row {
            top_count += usize::from(flag != 0);
        }
        if top_count < min_width / 2 {
            continue;
        }
        for thickness in min_thickness..=max_thickness {
            let bottom = top + thickness;
            if bottom + band > height {
                break;
            }
            let bottom_row = &bottom_ok[bottom * width..(bottom + 1) * width];
            let mut any = false;
            for x in 0..width {
                let mut flag = 0_u8;
                if top_row[x] != 0 && bottom_row[x] != 0 {
                    let above = mean_rows(&prefix, width, x, top - band, top);
                    let below = mean_rows(&prefix, width, x, bottom, bottom + band);
                    let inside_top = top + band;
                    let inside_bottom = bottom.saturating_sub(band).max(inside_top + 1);
                    let inside = mean_rows(&prefix, width, x, inside_top, inside_bottom);
                    let outside = (above + below) * 0.5;
                    if inside <= outside * INTERIOR_RATIO
                        && outside - inside >= MIN_INTERIOR_CONTRAST
                    {
                        flag = 1;
                        any = true;
                    }
                }
                ok[x] = flag;
            }
            if !any {
                continue;
            }
            let mut x = 0;
            while x < width {
                while x < width && ok[x] == 0 {
                    x += 1;
                }
                if x >= width {
                    break;
                }
                let start = x;
                let mut last = x;
                let mut count = 0_usize;
                while x < width {
                    if ok[x] != 0 {
                        last = x;
                        count += 1;
                    } else if x - last > max_gap {
                        break;
                    }
                    x += 1;
                }
                let end = last + 1;
                let span = end - start;
                if span >= min_width
                    // Gaps between fine lines inflate the span. The columns
                    // supporting both edges must themselves form a long bar.
                    && count >= min_width / 2
                    && count * 2 >= thickness * 3
                    && count as f64 / span as f64 >= MIN_FILL
                    && bar_uniform_enough(
                        &prefix, &squares, width, top, bottom, start, end, band, count,
                    )
                {
                    let bar = Bar {
                        top,
                        bottom,
                        left: start,
                        right: end,
                        count,
                        width: span,
                    };
                    if !inside_frame(luma, width, height, bar) {
                        candidates.push(bar);
                    }
                }
            }
        }
    }
    suppress_overlap(candidates)
}

// Frame rules share the same two straight side strokes and reconnect farther
// up/down. Separate strips and sloping closing caps do not have those sides.
fn inside_frame(luma: &[f32], width: usize, height: usize, bar: Bar) -> bool {
    if bar.left == 0 || bar.right >= width {
        return false;
    }
    for down in [false, true] {
        for step in 0..height {
            let y = if down {
                bar.bottom.checked_add(step).filter(|&y| y < height)
            } else {
                bar.top.checked_sub(step + 1)
            };
            let Some(y) = y else { break };
            let row = &luma[y * width..(y + 1) * width];
            if row[bar.left - 1] > 64. || row[bar.right] > 64. {
                break;
            }
            if step >= 2 * bar.thickness() && row[bar.left..bar.right].iter().all(|&v| v <= 64.) {
                return true;
            }
        }
    }
    false
}

fn suppress_overlap(mut candidates: Vec<Bar>) -> Vec<Bar> {
    candidates.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.width.cmp(&a.width))
            .then_with(|| a.top.cmp(&b.top))
            .then_with(|| a.left.cmp(&b.left))
    });
    let mut chosen: Vec<Bar> = Vec::new();
    'outer: for bar in candidates {
        for kept in &chosen {
            let overlap_y = bar.bottom.min(kept.bottom) as isize
                - bar.top.max(kept.top) as isize;
            let overlap_x = bar.right.min(kept.right) as isize
                - bar.left.max(kept.left) as isize;
            let min_thickness = bar.thickness().min(kept.thickness()) as f64;
            let min_width = bar.width.min(kept.width) as f64;
            if overlap_y as f64 > min_thickness * 0.4
                && overlap_x as f64 > min_width * 0.4
            {
                continue 'outer;
            }
        }
        chosen.push(bar);
    }
    chosen
}

fn compatible(a: &Bar, b: &Bar, scale: f64) -> bool {
    let (ta, tb) = (a.thickness() as f64, b.thickness() as f64);
    if ta.max(tb) > MAX_THICKNESS_RATIO * ta.min(tb)
        || a.width.max(b.width) as f64 > MAX_WIDTH_RATIO * a.width.min(b.width) as f64
    {
        return false;
    }
    let overlap = a.right.min(b.right) as isize - a.left.max(b.left) as isize;
    if overlap <= 0 || (overlap as f64) < MIN_WIDTH_OVERLAP * a.width.min(b.width) as f64 {
        return false;
    }
    let max_offset = (MAX_CENTER_OFFSET * (a.width + b.width) as f64 * 0.5)
        .max(12.0 * scale);
    if (a.center_x() - b.center_x()).abs() > max_offset {
        return false;
    }
    let separation = (a.center_y() - b.center_y()).abs();
    let average = (ta + tb) * 0.5;
    // Adjacent bands inside a caption box or window frame are not separate strokes.
    separation >= MIN_SEPARATION * average && separation <= MAX_SEPARATION * average
}

fn select_stack(candidates: &[Bar], scale: f64) -> Vec<Bar> {
    let count = candidates.len();
    let mut visited = vec![false; count];
    let mut result: Vec<Bar> = Vec::new();
    for start in 0..count {
        if visited[start] {
            continue;
        }
        let mut component = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(index) = stack.pop() {
            component.push(index);
            for other in 0..count {
                if !visited[other] && compatible(&candidates[index], &candidates[other], scale) {
                    visited[other] = true;
                    stack.push(other);
                }
            }
        }
        // Two groups of adjacent caption bands can be mutually linked across
        // a gutter without any three distinct rows forming a stack.
        if component.len() >= MIN_STACK_BARS && component.iter().any(|&i| {
            let middle = &candidates[i];
            let mut above = false;
            let mut below = false;
            for &j in &component {
                let other = &candidates[j];
                if compatible(middle, other, scale) {
                    above |= other.bottom <= middle.top;
                    below |= other.top >= middle.bottom;
                }
            }
            above && below
        }) {
            for index in component {
                result.push(candidates[index]);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fine_lines_cannot_borrow_width_from_gaps() {
        let mut luma = vec![100.0; 100 * 100];
        for y in 0..100 {
            for x in (20..74).step_by(2) {
                luma[y * 100 + x] = if (30..57).contains(&y) { 50.0 } else { 230.0 };
            }
        }
        assert!(find_bars(&luma, 100, 100, 1.0).is_empty());
    }

    #[test]
    fn alternating_ink_on_textured_paper_does_not_make_translucent_bars() {
        let mut image = RgbImage::from_pixel(240, 320, image::Rgb([240; 3]));
        for y in [70, 95, 120] {
            for x in 40..200 {
                let inside = if x % 5 < 3 { 48 } else { 210 };
                let outside = if x % 5 < 3 { 240 } else { 16 };
                for row in y - 1..=y + 6 {
                    let shade = if row < y || row == y + 6 { outside } else { inside };
                    image.put_pixel(x, row, image::Rgb([shade; 3]));
                }
            }
        }
        assert!(dark_bar_mask(&image).as_raw().iter().all(|&v| v == 0));
    }

    #[test]
    fn connected_sloping_arms_close_below_a_bar_without_filling_the_gap() {
        let bar = Bar { top: 30, bottom: 40, left: 40, right: 160, width: 120, count: 120 };
        let mut luma = vec![220.0; 200 * 100];
        for y in 30..40 {
            luma[y * 200 + 40..y * 200 + 160].fill(0.0);
        }
        for y in 40..70 {
            let offset = 58 - 2 * (y - 40);
            for x in [100 - offset, 100 + offset] {
                luma[y * 200 + x - 8..y * 200 + x + 8].fill(0.0);
            }
        }
        assert!(!inside_frame(&luma, 200, 100, bar));
        let cap = lower_cap(&luma, 200, bar);
        assert!(cap.contains(&(69 * 200 + 100)));
        assert!(cap.contains(&(50 * 200 + 62)));
        assert!(!cap.contains(&(50 * 200 + 100)));
        // A solid dark patch under the bar is not a closing outline.
        for y in 40..70 {
            luma[y * 200 + 40..y * 200 + 160].fill(0.0);
        }
        assert!(lower_cap(&luma, 200, bar).is_empty());
    }

    fn textured_page(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            let base = 170 + ((x * 3 + y * 5) % 45) as u8;
            let line = if x % 97 < 3 || y % 113 < 3 { 70 } else { 0 };
            let value = base.saturating_sub(line);
            image::Rgb([value, value, value])
        })
    }

    fn darken(image: &mut RgbImage, left: u32, top: u32, right: u32, bottom: u32) {
        for y in top..bottom {
            for x in left..right {
                let pixel = image.get_pixel_mut(x, y);
                for channel in 0..3 {
                    pixel.0[channel] = (f32::from(pixel.0[channel]) * 0.45) as u8;
                }
            }
        }
    }

    #[test]
    fn contiguous_bands_do_not_turn_a_caption_into_a_stack() {
        let bars = [40, 58, 148, 166].map(|top| Bar {
            top, bottom: top + 16, left: 20, right: 180, width: 160, count: 160,
        });
        assert!(select_stack(&bars, 1.0).is_empty());
    }

    #[test]
    fn unrelated_wide_rule_cannot_bridge_two_short_bars() {
        let bar = |top, width| Bar {
            top, bottom: top + 16, left: 300 - width / 2, right: 300 + width / 2,
            width, count: width,
        };
        let bars = [bar(30, 50), bar(75, 500), bar(120, 50)];
        assert!(select_stack(&bars, 1.0).is_empty());
    }

    #[test]
    fn accepts_last_complete_contrast_band() {
        let mut luma = vec![200.0; 100 * 40];
        // One-row bands avoid competing nearly-aligned candidates in NMS.
        luma[35 * 100..39 * 100].fill(40.0);
        assert!(find_bars(&luma, 100, 40, 0.4).iter().any(|b| b.bottom == 39));
    }

    #[test]
    fn detects_a_stack_of_translucent_dark_bars() {
        let mut page = textured_page(400, 620);
        for top in [130, 210, 310] {
            darken(&mut page, 110, top, 290, top + 14);
        }
        let mask = dark_bar_mask(&page);
        for top in [130, 210, 310] {
            assert!(mask.get_pixel(200, top + 7).0[0] > 0, "bar at {top}");
        }
        assert_eq!(mask.get_pixel(40, 40).0[0], 0);
        assert_eq!(mask.get_pixel(200, 170).0[0], 0);
    }

    #[test]
    fn stacked_closed_frames_are_not_separate_opaque_bars() {
        let mut page = RgbImage::from_pixel(400, 620, image::Rgb([235; 3]));
        for top in [100, 200, 300] {
            for y in top..top + 46 {
                for x in 100..301 {
                    if y < top + 6 || y >= top + 40 || x < 106 || x >= 295 {
                        page.put_pixel(x, y, image::Rgb([0; 3]));
                    }
                }
            }
        }
        assert!(dark_bar_mask(&page).as_raw().iter().all(|&v| v == 0));

        let mut strips = RgbImage::from_pixel(400, 620, image::Rgb([235; 3]));
        for top in [100, 140, 200] {
            for y in top..top + 6 {
                for x in 106..295 {
                    strips.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        let mask = dark_bar_mask(&strips);
        for (pixel, &masked) in strips.pixels().zip(mask.as_raw()) {
            assert_eq!(masked != 0, pixel.0 == [0; 3]);
        }
    }

    #[test]
    fn tapered_opaque_brush_strokes_are_not_a_stack() {
        let mut page = RgbImage::from_pixel(400, 620, image::Rgb([235; 3]));
        for cy in [130, 180, 230] {
            for x in 154..247 {
                let dx = (f64::from(x) - 200.) / 46.;
                let half = (5. * (1. - dx * dx).max(0.).sqrt()).round() as u32;
                for y in cy - half..=cy + half {
                    page.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        assert!(dark_bar_mask(&page).as_raw().iter().all(|&v| v == 0));
    }

    #[test]
    fn opaque_rules_on_white_paper_are_not_a_stack() {
        let mut page = RgbImage::from_pixel(400, 620, image::Rgb([255; 3]));
        for top in [410, 431, 452] {
            for y in top..top + 8 {
                for x in 50..108 {
                    page.put_pixel(x, y, image::Rgb([0; 3]));
                }
            }
        }
        assert!(dark_bar_mask(&page).as_raw().iter().all(|&v| v == 0));
    }

    #[test]
    fn isolated_bars_and_plain_pages_are_not_a_stack() {
        let plain = textured_page(400, 620);
        assert!(dark_bar_mask(&plain).as_raw().iter().all(|&v| v == 0));

        let mut page = textured_page(400, 620);
        darken(&mut page, 110, 130, 290, 144);
        darken(&mut page, 110, 210, 290, 224);
        // Only two bars, and a third at a different x span, are not a stack.
        darken(&mut page, 20, 310, 120, 324);
        let mask = dark_bar_mask(&page);
        assert!(mask.as_raw().iter().all(|&v| v == 0));
    }

    #[test]
    fn horizontal_text_bands_do_not_form_a_stack() {
        let text = RgbImage::from_fn(400, 620, |x, y| {
            let mut value = 245_u8;
            let in_column = (130..170).contains(&(x % 90));
            let in_glyph = (y % 40) < 18 && x % 7 != 0;
            if in_column && in_glyph && (110..280).contains(&x) && (100..420).contains(&y) {
                value = 30;
            }
            image::Rgb([value, value, value])
        });
        let mask = dark_bar_mask(&text);
        assert!(mask.as_raw().iter().all(|&v| v == 0));
    }
}
