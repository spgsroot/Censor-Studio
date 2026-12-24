//! White-stroke censorship candidates for manga pages.
//!
//! Censor strokes painted in paper white hide anatomy without leaving a black
//! bar or mosaic. Because a white band lying on white paper is invisible by
//! construction, the detector looks for the visible footprint: thin white
//! bands interrupting ink and tone, grouped into stacks of parallel strokes.
//!
//! Solid white strokes can be separated directly on the source lattice.
//! For less distinct strokes the page is scanned at 36 directions. At each
//! direction, a long thin rectangular opening isolates white bands. Bands are
//! tested for constant thickness, straight edges, and ink immediately beside
//! both edges. Bands found in several directions are merged into bars; bars
//! with similar width, length, direction and spacing are grouped into stacks
//! and scored by a small RandomForest model over the stack's measurements.
//!
//! Candidate-generation parameters are recall oriented. Three passes
//! (aggressive, moderate, strict) cover thin/fragmented strokes as well as
//! strokes on top of large white areas. The embedded classifier rejects most
//! speed-line, hair, glove and lettering false positives.

use std::collections::HashMap;

use image::{GrayImage, RgbImage};
use imageproc::{
    distance_transform::{Norm, euclidean_squared_distance_transform},
    morphology::dilate,
};
use rayon::prelude::*;

#[path = "white_bars_model.rs"]
mod model;

const REFERENCE_EXTENT: f64 = 1808.0;
const MIN_EXTENT: usize = 48;

/// Every channel of a paper pixel is at least this bright.
const WHITE_LEVEL: u8 = 235;
/// Mid-tone fills must not count as continuous ink beside a stroke.
const INK_LUMA: u32 = 150;

/// Large white regions are excluded only in the moderate/strict passes.
const LARGE_RADIUS: f64 = 15.0;
const LARGE_MARGIN: f64 = 4.0;

const GROW: f64 = 2.0;

/// Minimum classifier probability for accepting a stack.
const MIN_PROBABILITY: f32 = 0.40;

const WHITE: u8 = 1;
const INK: u8 = 2;
const LARGE: u8 = 4;
const BORDER: u8 = 8;
const OUTSIDE: u8 = WHITE | LARGE | BORDER;

/// One complete candidate-generation pass.
#[derive(Clone, Copy)]
struct Config {
    orientations: usize,
    rect_length: f64,
    rect_thickness: f64,
    min_length: f64,
    min_width: f64,
    max_width: f64,
    edge_deviation: f64,
    thickness_range: f64,
    close_dist: f64,
    close_share: f64,
    min_flank_ink: f64,
    min_context_ink: f64,
    exclude_large: bool,
    max_angle: f64,
    min_separation: f64,
    max_separation: f64,
    min_width_ratio: f64,
    max_width_ratio: f64,
    max_offset: f64,
    min_stack: usize,
    stack_min_avg_len: f64,
    run_med_max: f64,
}

const PASSES: [Config; 3] = [
    // Aggressive: catches thin/fragmented strokes, including strokes over
    // large white areas (no large-region exclusion).
    Config {
        orientations: 36,
        rect_length: 34.0,
        rect_thickness: 5.0,
        min_length: 25.0,
        min_width: 4.0,
        max_width: 50.0,
        edge_deviation: 2.0,
        thickness_range: 3.0,
        close_dist: 4.0,
        close_share: 0.72,
        min_flank_ink: 0.06,
        min_context_ink: 0.08,
        exclude_large: false,
        max_angle: 35.0,
        min_separation: 0.8,
        max_separation: 9.0,
        min_width_ratio: 0.5,
        max_width_ratio: 2.0,
        max_offset: 0.55,
        min_stack: 3,
        stack_min_avg_len: 30.0,
        run_med_max: 99.0,
    },
    // Moderate: excludes large white regions, still permissive on length and
    // separation.
    Config {
        orientations: 36,
        rect_length: 34.0,
        rect_thickness: 5.0,
        min_length: 35.0,
        min_width: 5.0,
        max_width: 45.0,
        edge_deviation: 2.0,
        thickness_range: 3.0,
        close_dist: 4.0,
        close_share: 0.72,
        min_flank_ink: 0.06,
        min_context_ink: 0.08,
        exclude_large: true,
        max_angle: 30.0,
        min_separation: 1.0,
        max_separation: 9.0,
        min_width_ratio: 0.5,
        max_width_ratio: 2.0,
        max_offset: 0.55,
        min_stack: 3,
        stack_min_avg_len: 45.0,
        run_med_max: 99.0,
    },
    // Strict: original tuned band constraints; catches a few compact stacks
    // that the looser passes split apart.
    Config {
        orientations: 36,
        rect_length: 34.0,
        rect_thickness: 5.0,
        min_length: 45.0,
        min_width: 9.0,
        max_width: 42.0,
        edge_deviation: 2.0,
        thickness_range: 3.0,
        close_dist: 4.0,
        close_share: 0.72,
        min_flank_ink: 0.06,
        min_context_ink: 0.08,
        exclude_large: true,
        max_angle: 14.0,
        min_separation: 1.15,
        max_separation: 9.0,
        min_width_ratio: 0.5,
        max_width_ratio: 2.0,
        max_offset: 0.55,
        min_stack: 3,
        stack_min_avg_len: 72.0,
        run_med_max: 2.6,
    },
];

/// Marks the strokes of every accepted white-stroke stack on `image`.
pub(super) fn white_bar_mask(image: &RgbImage) -> GrayImage {
    let (width, height) = image.dimensions();
    let mut mask = GrayImage::new(width, height);
    let longest = width.max(height) as f64;
    let factor = ((longest / REFERENCE_EXTENT).round() as usize).max(1);

    let mut base = Planes::new(image, factor);
    if base.width.min(base.height) < MIN_EXTENT
        || !base.flags.contains(&WHITE)
        || !base.flags.contains(&INK)
    {
        return mask;
    }
    let white_index = WhiteIndex::new(&base);
    let mut tolerant = base.clone();
    // JPEG ringing can break the long rectangular opening. Three neighbours
    // repair isolated dips without bridging the gap between parallel strokes.
    let w = base.width;
    for i in w..base.flags.len() - w {
        if base.flags[i] & WHITE == 0
            && base.luma[i] >= WHITE_LEVEL - 10
            && i % w != 0 && i % w != w - 1
            && [i - w, i + w, i - 1, i + 1].iter().filter(|&&j| base.flags[j] & WHITE != 0).count() >= 3
        {
            tolerant.flags[i] |= WHITE;
        }
    }
    base.mark_large_regions();
    let mut selected_pixels = Vec::new();
    // Only passes with identical input planes, angles and opening kernels
    // can share the rotated components. Keep their classifiers independent.
    for group in PASSES.chunk_by(|a, b| {
        a.exclude_large == b.exclude_large && a.orientations == b.orientations
            && a.rect_length == b.rect_length && a.rect_thickness == b.rect_thickness
    }) {
        let planes = if group[0].exclude_large { &base } else { &tolerant };
        selected_pixels.extend(run_passes(planes, &white_index, group));
    }
    drop(tolerant);
    let mut tight = solid_stacks(&base, &white_index);
    if factor > 1 {
        // Downsampling can lose the outer source pixels of a tilted stroke.
        selected_pixels.append(&mut tight);
    } else if !tight.is_empty() {
        // Don't grow a duplicate projection over a known one-pixel gap.
        for &p in &tight {
            mask.as_mut()[p as usize] = 255;
        }
        selected_pixels.retain(|&p| mask.as_raw()[p as usize] == 0);
        if !selected_pixels.is_empty() {
            for &p in &tight {
                mask.as_mut()[p as usize] = 0;
            }
        }
    }
    if selected_pixels.is_empty() {
        return mask;
    }

    let page_width = width as usize;
    let raw: &mut [u8] = &mut mask;
    for pixel in selected_pixels {
        let (x, y) = (pixel as usize % base.width, pixel as usize / base.width);
        for row in (y * factor)..((y + 1) * factor).min(height as usize) {
            let start = row * page_width;
            let end = ((x + 1) * factor).min(page_width);
            raw[start + x * factor..start + end].fill(255);
        }
    }
    let grow = (GROW * longest / REFERENCE_EXTENT)
        .round()
        .clamp(1.0, 255.0) as u8;
    let mut grown = grow_separate_strokes(&mask, grow);
    for p in tight {
        grown.as_mut()[p as usize] = 255;
    }
    grown
}

// A saturated stroke can be visible even on paper above WHITE_LEVEL. Use
// side connectivity: tilted neighbours can touch diagonally across a gap.
fn solid_stacks(planes: &Planes, white_index: &WhiteIndex) -> Vec<u32> {
    let (w, h) = (planes.width, planes.height);
    let mut result = Vec::new();
    if !planes.luma.contains(&255) {
        return result;
    }
    let config = Config {
        max_angle: 6.0,
        min_width_ratio: 0.72,
        max_width_ratio: 1.4,
        max_offset: 0.35,
        ..PASSES[0]
    };
    let mut cells = Vec::with_capacity(w * h);
    let mut has_off_white = false;
    for threshold in [255, WHITE_LEVEL] {
        if threshold == WHITE_LEVEL && !has_off_white {
            break;
        }
        cells.clear();
        cells.extend(planes.luma.iter().zip(&planes.flags).map(|(&v, &f)| {
            has_off_white |= v < 255 && f & WHITE != 0;
            u8::from(v >= threshold && f & WHITE != 0)
        }));
        let mut bars = Vec::new();
        let mut edges = Vec::new();
        let mut supported = Vec::new();
        each_component::<false>(&mut cells, w, h, |pixels| {
            if !(100..=w.max(h) * 30).contains(&pixels.len()) {
                return;
            }
            // JPEG may spread the paint tone, but must leave a saturated core.
            if threshold != 255
                && pixels.iter().filter(|&&p| planes.luma[p as usize] == 255).count() * 3 < pixels.len()
            {
                return;
            }
            let bar = measure_bar(pixels.to_vec(), planes, white_index);
            if bar.length < config.min_length || bar.length > 0.55 * w.max(h) as f64
                || bar.length < 3.0 * bar.width || !(3.0..=config.max_width).contains(&bar.width)
                || bar.fill < 0.68 || bar.capr > 0.36
            {
                return;
            }
            let (mut ink, mut mid, mut edge) = (0, 0, 0);
            let (mut lo, mut hi) = (255, 0);
            for &pixel in pixels {
                let p = pixel as usize;
                let (x, y) = (p % w, p / w);
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    edge += 1;
                    continue;
                }
                for i in [p - w, p + w, p - 1, p + 1] {
                    let tone = planes.luma[i];
                    if tone < threshold {
                        lo = lo.min(tone);
                        hi = hi.max(tone);
                        if planes.flags[i] & INK != 0 {
                            ink += 1;
                        } else {
                            mid += 1;
                        }
                    }
                }
            }
            // A clipped end can taper. A clipped long side gets no vote.
            if mid < 4 || (edge == 0 && (bar.fill < 0.78 || bar.capr > 0.15)) {
                return;
            }
            if edge as f64 >= 0.7 * bar.length {
                edges.push(bar);
            } else {
                supported.push(ink >= 4 && hi.saturating_sub(lo) >= 40);
                bars.push(bar);
            }
        });
        for stack in find_stacks(&bars, &config) {
            if stack.iter().filter(|&&i| supported[i]).count() * 2 < stack.len() {
                continue;
            }
            for edge in &edges {
                if continues_stack(edge, &bars, &stack) {
                    result.extend_from_slice(&edge.pixels);
                }
            }
            for i in stack {
                result.extend_from_slice(&bars[i].pixels);
            }
        }
    }
    result
}

/// Grows the footprint without closing a visible gap between strokes.
fn grow_separate_strokes(mask: &GrayImage, grow: u8) -> GrayImage {
    let mut grown = dilate(mask, Norm::LInf, grow);
    let (width, height) = (mask.width() as i32, mask.height() as i32);
    let reach = 2 * i32::from(grow);
    for (x, y, pixel) in grown.enumerate_pixels_mut() {
        if pixel.0[0] == 0 || mask.get_pixel(x, y).0[0] != 0 {
            continue;
        }
        let (x, y) = (x as i32, y as i32);
        for (dx, dy) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
            let distance = |sign: i32| {
                (1..=reach).find(|&distance| {
                    let (nx, ny) = (x + sign * distance * dx, y + sign * distance * dy);
                    nx >= 0
                        && ny >= 0
                        && nx < width
                        && ny < height
                        && mask.get_pixel(nx as u32, ny as u32).0[0] != 0
                })
            };
            if let (Some(a), Some(b)) = (distance(-1), distance(1))
                && a + b <= reach + 1
            {
                pixel.0[0] = 0;
                break;
            }
        }
    }
    grown
}

type Strips = Vec<Vec<u32>>;

/// Collect strips in orientation order and score each pass separately.
fn run_passes(planes: &Planes, white_index: &WhiteIndex, configs: &[Config]) -> Vec<u32> {
    let limits: Vec<_> = configs.iter().map(|c| Limits::new(planes.scale, c)).collect();
    let angles = configs[0].orientations;
    // Rotated area <= side²/2. Budget two byte planes and one u16 label
    // plane per pass, even when all classifiers accept some components.
    const BUFFER_BUDGET: usize = 400 * 1024 * 1024;
    let side = planes.width + planes.height + 5;
    let max_parallel = (BUFFER_BUDGET / ((1 + limits.len()) * side * side)).clamp(1, angles);
    let batch = angles.div_ceil(angles.div_ceil(max_parallel));
    let mut strips = vec![Strips::new(); limits.len()];
    for first in (0..angles).step_by(batch) {
        let chunk: Vec<_> = (first..(first + batch).min(angles))
            .into_par_iter()
            .map(|index| directional_strips(planes, &limits, 180.0 * index as f64 / angles as f64))
            .collect();
        for direction in chunk {
            for (pass, found) in strips.iter_mut().zip(direction) {
                pass.extend(found);
            }
        }
    }
    strips.into_iter().zip(&limits)
        .flat_map(|(found, limits)| select_stacks(planes, white_index, limits, &found))
        .collect()
}

fn select_stacks(
    planes: &Planes,
    white_index: &WhiteIndex,
    limits: &Limits,
    strips: &[Vec<u32>],
) -> Vec<u32> {
    let config = &limits.config;
    let groups = merge_strips(strips, planes.width * planes.height);
    let bars = measure_bars(groups, planes, white_index, limits);
    // A clipped flank cannot provide independent classifier evidence.
    let (edge_bars, bars): (Vec<_>, Vec<_>) = bars.into_iter().partition(|bar| {
        let border_pixels = bar
            .pixels
            .iter()
            .filter(|&&pixel| {
                let (x, y) = (pixel as usize % planes.width, pixel as usize / planes.width);
                x == 0 || y == 0 || x + 1 == planes.width || y + 1 == planes.height
            })
            .count();
        border_pixels as f64 >= config.close_share * bar.length
    });
    let stacks = find_stacks(&bars, config);
    let debug = std::env::var_os("CENSOR_WHITE_DEBUG").is_some();
    let mut selected: Vec<u32> = Vec::new();
    for stack in stacks {
        let features = stack_features(&bars, &stack, planes.width);
        let probability = model::probability(&features);
        if debug {
            let mut min_x = usize::MAX;
            let mut min_y = usize::MAX;
            let mut max_x = 0usize;
            let mut max_y = 0usize;
            let mut mean_l = 0.0;
            let mut mean_w = 0.0;
            for &index in &stack {
                let bar = &bars[index];
                mean_l += bar.length;
                mean_w += bar.width;
                for &pixel in &bar.pixels {
                    let (x, y) = (pixel as usize % planes.width, pixel as usize / planes.width);
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
            let n = stack.len() as f64;
            eprintln!(
                "WHITE stack p={probability:.3} n={} L={:.0} W={:.1} box=[{min_x},{min_y},{max_x},{max_y}]",
                stack.len(),
                mean_l / n,
                mean_w / n
            );
        }
        if probability >= MIN_PROBABILITY && paint_support(&bars, &stack, planes) {
            for &index in &stack {
                selected.extend_from_slice(&bars[index].pixels);
            }
            for edge in &edge_bars {
                if continues_stack(edge, &bars, &stack) {
                    selected.extend_from_slice(&edge.pixels);
                }
            }
        }
    }
    selected
}

// Gaps in hatching on pale paper can also form a stack. Require bright
// highlights or a consistent off-white paint tone, not just the paper floor.
fn paint_support(bars: &[Bar], stack: &[usize], planes: &Planes) -> bool {
    // Gaps in hatching often belong to a much larger connected sheet of paper.
    if stack.iter().filter(|&&i| bars[i].iso <= 2.0).count() * 2 < stack.len() {
        return false;
    }
    let mut shades = [0usize; 256 - WHITE_LEVEL as usize];
    let mut total = 0;
    for &index in stack {
        for &pixel in &bars[index].pixels {
            let tone = planes.luma[pixel as usize];
            shades[tone.saturating_sub(WHITE_LEVEL) as usize] += 1;
            total += 1;
        }
    }
    let (offset, &peak) = shades.iter().enumerate().max_by_key(|&(_, n)| n).unwrap();
    if peak * 5 < total {
        return false;
    }
    // A gap inside a frame often resumes the same paper tone past its caps.
    let tone = offset as u8 + WHITE_LEVEL;
    let paper = stack.iter().filter(|&&i| {
        let bar = &bars[i];
        [-1., 1.].into_iter()
            .flat_map(|sign| [4., 8., 12.].map(|d| sign * (bar.length / 2. + d)))
            .filter(|&distance| {
                let x = (bar.centre[0] + distance * bar.axis[0]).round() as isize as usize;
                let y = (bar.centre[1] + distance * bar.axis[1]).round() as isize as usize;
                x < planes.width && y < planes.height
                    && planes.luma[y * planes.width + x].abs_diff(tone) <= 2
            })
            .count() >= 2
    }).count();
    paper * 2 < stack.len()
        && (shades[(248 - WHITE_LEVEL) as usize..].iter().sum::<usize>() * 2 >= total
            || shades.windows(3).any(|bins| bins.iter().sum::<usize>() * 5 >= total * 4)
            || stack.iter().all(|&i| bars[i].iso < 1.1))
}

/// A missing edge flank is supported only by an aligned, regularly spaced,
/// independently accepted stack on the visible side of the edge stroke.
fn continues_stack(edge: &Bar, bars: &[Bar], stack: &[usize]) -> bool {
    let mut supports = Vec::new();
    for &index in stack {
        let bar = &bars[index];
        let pair = Pair::new(edge, bar);
        if pair.degrees > 5.0
            || pair.along > 0.15 * edge.length
            || !(0.8..=1.25).contains(&(bar.length / edge.length))
            || !(0.8..=1.25).contains(&(bar.width / edge.width))
        {
            continue;
        }
        let signed = (bar.centre[0] - edge.centre[0]) * edge.normal[0]
            + (bar.centre[1] - edge.centre[1]) * edge.normal[1];
        supports.push(signed);
    }
    supports.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    if supports.len() < 3 {
        return false;
    }
    let spacing = (supports[2] - supports[1]).abs();
    if spacing < edge.width {
        return false;
    }
    let tolerance = (0.2 * spacing).max(2.0);
    supports[..3].iter().enumerate().all(|(index, &distance)| {
        distance.signum() == supports[0].signum()
            && (distance.abs() - (index + 1) as f64 * spacing).abs() <= tolerance
    })
}

/// The page at analysis resolution: one flag byte and luma per pixel.
#[derive(Clone)]
struct Planes {
    flags: Vec<u8>,
    luma: Vec<u8>,
    width: usize,
    height: usize,
    scale: f64,
}

impl Planes {
    fn new(image: &RgbImage, factor: usize) -> Self {
        let (page_width, page_height) = (image.width() as usize, image.height() as usize);
        let (width, height) = (page_width.div_ceil(factor), page_height.div_ceil(factor));
        let raw = image.as_raw();
        let mut flags = vec![0u8; width * height];
        let mut luma_plane = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut white = true;
                let mut ink = false;
                let mut luma_sum = 0u32;
                let mut cells = 0u32;
                for row in (y * factor)..((y + 1) * factor).min(page_height) {
                    for column in (x * factor)..((x + 1) * factor).min(page_width) {
                        let at = (row * page_width + column) * 3;
                        let [red, green, blue] = [raw[at], raw[at + 1], raw[at + 2]];
                        white &= red.min(green).min(blue) >= WHITE_LEVEL;
                        let luma =
                            299 * u32::from(red) + 587 * u32::from(green) + 114 * u32::from(blue);
                        let luma = luma / 1000;
                        ink |= luma < INK_LUMA;
                        luma_sum += luma;
                        cells += 1;
                    }
                }
                let index = y * width + x;
                flags[index] = (u8::from(white) * WHITE) | (u8::from(ink) * INK);
                luma_plane[index] = (luma_sum / cells.max(1)) as u8;
            }
        }
        let scale = width.max(height) as f64 / REFERENCE_EXTENT;
        Self {
            flags,
            luma: luma_plane,
            width,
            height,
            scale,
        }
    }

    fn mark_large_regions(&mut self) {
        let (width, height) = (self.width as u32, self.height as u32);
        let non_white: Vec<u8> = self
            .flags
            .iter()
            .map(|&flags| if flags & WHITE == 0 { 255 } else { 0 })
            .collect();
        let non_white = GrayImage::from_raw(width, height, non_white)
            .expect("the buffer holds one byte per pixel");
        let clearance = euclidean_squared_distance_transform(&non_white);

        let radius = LARGE_RADIUS * self.scale;
        let core: Vec<u8> = clearance
            .as_raw()
            .iter()
            .map(|&squared| if squared >= radius * radius { 255 } else { 0 })
            .collect();
        if core.iter().all(|&cell| cell == 0) {
            return;
        }
        let core =
            GrayImage::from_raw(width, height, core).expect("the buffer holds one byte per pixel");
        let distance = euclidean_squared_distance_transform(&core);
        let reach = (LARGE_RADIUS + LARGE_MARGIN) * self.scale;
        for (flags, &squared) in self.flags.iter_mut().zip(distance.as_raw()) {
            if squared <= reach * reach {
                *flags |= LARGE;
            }
        }
    }
}

/// Eight-connected white components of the source page.
struct WhiteIndex {
    labels: Vec<u32>,
    areas: Vec<u32>,
}

impl WhiteIndex {
    fn new(planes: &Planes) -> Self {
        let (width, height) = (planes.width, planes.height);
        let mut labels = vec![0u32; width * height];
        let mut areas = vec![0u32];
        let mut stack: Vec<u32> = Vec::new();
        let mut next = 1u32;
        for start in 0..width * height {
            if planes.flags[start] & WHITE == 0 || labels[start] != 0 {
                continue;
            }
            labels[start] = next;
            stack.push(start as u32);
            let mut area = 0u32;
            while let Some(index) = stack.pop() {
                area += 1;
                let (x, y) = (index as usize % width, index as usize / width);
                for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                        let neighbour = ny * width + nx;
                        if planes.flags[neighbour] & WHITE != 0 && labels[neighbour] == 0 {
                            labels[neighbour] = next;
                            stack.push(neighbour as u32);
                        }
                    }
                }
            }
            areas.push(area);
            next = next.saturating_add(1);
        }
        Self { labels, areas }
    }

    fn area_covering(&self, pixels: &[u32]) -> f64 {
        let mut seen: Vec<u32> = pixels
            .iter()
            .map(|&pixel| self.labels[pixel as usize])
            .filter(|&label| label != 0)
            .collect();
        seen.sort_unstable();
        seen.dedup();
        seen.into_iter()
            .map(|label| u64::from(self.areas[label as usize]) as f64)
            .sum()
    }
}

struct Limits {
    rect_length: usize,
    rect_thickness: usize,
    min_length: f64,
    min_width: f64,
    max_width: f64,
    reach: f64,
    close_dist: f64,
    close_share: f64,
    min_flank_ink: f64,
    min_context_ink: f64,
    edge_deviation: f64,
    thickness_range: f64,
    scale: f64,
    config: Config,
}

impl Limits {
    fn new(scale: f64, config: &Config) -> Self {
        Self {
            rect_length: (config.rect_length * scale).round().max(3.0) as usize,
            rect_thickness: (config.rect_thickness * scale).round().max(3.0) as usize,
            min_length: config.min_length,
            min_width: config.min_width,
            max_width: config.max_width,
            reach: 6.0,
            close_dist: config.close_dist,
            close_share: config.close_share,
            min_flank_ink: config.min_flank_ink,
            min_context_ink: config.min_context_ink,
            edge_deviation: config.edge_deviation,
            thickness_range: config.thickness_range,
            scale,
            config: *config,
        }
    }

    fn effective(&self, value: f64) -> f64 {
        value * self.scale.max(1.0)
    }
}

/// The page rotated by a fixed angle onto a canvas that holds all of it.
struct Frame {
    cos: f64,
    sin: f64,
    width: usize,
    height: usize,
    source_centre: (f64, f64),
    centre: (f64, f64),
}

impl Frame {
    fn new(source_width: usize, source_height: usize, degrees: f64) -> Self {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let (source_width, source_height) = (source_width as f64, source_height as f64);
        let width = (source_width * cos.abs() + source_height * sin.abs()).ceil() as usize + 2;
        let height = (source_width * sin.abs() + source_height * cos.abs()).ceil() as usize + 2;
        Self {
            cos,
            sin,
            width,
            height,
            source_centre: ((source_width - 1.0) / 2.0, (source_height - 1.0) / 2.0),
            centre: ((width as f64 - 1.0) / 2.0, (height as f64 - 1.0) / 2.0),
        }
    }

    fn to_source(&self, x: f64, y: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.centre.0, y - self.centre.1);
        (
            dx * self.cos - dy * self.sin + self.source_centre.0,
            dx * self.sin + dy * self.cos + self.source_centre.1,
        )
    }

    fn to_canvas(&self, x: f64, y: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.source_centre.0, y - self.source_centre.1);
        (
            dx * self.cos + dy * self.sin + self.centre.0,
            -dx * self.sin + dy * self.cos + self.centre.1,
        )
    }

    fn rotate(&self, planes: &Planes) -> Vec<u8> {
        let mut canvas = vec![OUTSIDE; self.width * self.height];
        for (y, row) in canvas.chunks_exact_mut(self.width).enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                let (source_x, source_y) = self.to_source(x as f64, y as f64);
                let (source_x, source_y) = (source_x + 0.5, source_y + 0.5);
                if source_x >= 0.0
                    && source_y >= 0.0
                    && source_x < planes.width as f64
                    && source_y < planes.height as f64
                {
                    *cell = planes.flags[source_y as usize * planes.width + source_x as usize];
                }
            }
        }
        canvas
    }

    fn project(&self, labels: &[u16], count: usize, width: usize, height: usize) -> Vec<Vec<u32>> {
        let mut regions: Vec<Vec<u32>> = vec![Vec::new(); count];
        for y in 0..height {
            for x in 0..width {
                let (canvas_x, canvas_y) = self.to_canvas(x as f64, y as f64);
                let (canvas_x, canvas_y) = (canvas_x + 0.5, canvas_y + 0.5);
                if canvas_x >= 0.0
                    && canvas_y >= 0.0
                    && canvas_x < self.width as f64
                    && canvas_y < self.height as f64
                {
                    let label = labels[canvas_y as usize * self.width + canvas_x as usize];
                    if label != 0 {
                        regions[usize::from(label) - 1].push((y * width + x) as u32);
                    }
                }
            }
        }
        regions
    }
}

/// Strips per pass, keeping the original component order and label limit.
fn directional_strips(planes: &Planes, passes: &[Limits], degrees: f64) -> Vec<Strips> {
    let limits = &passes[0];
    let config = &limits.config;
    let frame = Frame::new(planes.width, planes.height, degrees);
    let canvas = frame.rotate(planes);

    let mut candidates: Vec<u8> = canvas
        .iter()
        .map(|&flags| {
            if flags & WHITE != 0
                && flags & BORDER == 0
                && (!config.exclude_large || flags & LARGE == 0)
            {
                1
            } else {
                0
            }
        })
        .collect();
    open_rectangle(
        &mut candidates,
        frame.width,
        limits.rect_length,
        limits.rect_thickness,
    );

    let mut maps = vec![(Vec::new(), 0u16); passes.len()];
    each_component::<true>(&mut candidates, frame.width, frame.height, |pixels| {
        for ((labels, count), pass) in maps.iter_mut().zip(passes) {
            if *count == u16::MAX || !accepts_strip(&canvas, frame.width, frame.height, pixels, pass) {
                continue;
            }
            if labels.is_empty() {
                labels.resize(canvas.len(), 0u16);
            }
            *count += 1;
            for &pixel in pixels {
                labels[pixel as usize] = *count;
            }
        }
    });
    drop((canvas, candidates));
    maps.into_iter().map(|(labels, count)| {
        if count == 0 {
            return Vec::new();
        }
        let mut regions = frame.project(&labels, usize::from(count), planes.width, planes.height);
        // Projected ink distorts thickness and flank measurements before RF scoring.
        for pixels in &mut regions {
            pixels.retain(|&pixel| planes.flags[pixel as usize] & WHITE != 0);
        }
        regions.retain(|pixels| !pixels.is_empty());
        regions
    }).collect()
}

/// Morphological opening of the 0/1 `cells` by a `length` x `thickness`
/// rectangle.
fn open_rectangle(cells: &mut [u8], width: usize, length: usize, thickness: usize) {
    const FAR: u32 = u32::MAX / 2;
    let (length, thickness) = (length as u32, thickness as u32);
    for row in cells.chunks_exact_mut(width) {
        let mut run = FAR;
        for cell in row.iter_mut().rev() {
            run = if *cell != 0 { run + 1 } else { 0 };
            *cell = u8::from(run >= length);
        }
    }
    let mut runs = vec![FAR; width];
    for row in cells.chunks_exact_mut(width).rev() {
        for (cell, run) in row.iter_mut().zip(runs.iter_mut()) {
            *run = if *cell != 0 { *run + 1 } else { 0 };
            *cell = u8::from(*run >= thickness);
        }
    }
    for row in cells.chunks_exact_mut(width) {
        let mut since = FAR;
        for cell in row.iter_mut() {
            since = if *cell != 0 { 0 } else { since + 1 };
            *cell = u8::from(since < length);
        }
    }
    let mut gaps = vec![FAR; width];
    for row in cells.chunks_exact_mut(width) {
        for (cell, gap) in row.iter_mut().zip(gaps.iter_mut()) {
            *gap = if *cell != 0 { 0 } else { *gap + 1 };
            *cell = u8::from(*gap < thickness);
        }
    }
}

/// Visits connected components of cells equal to 1, leaving those cells at 2.
fn each_component<const DIAGONAL: bool>(
    cells: &mut [u8], width: usize, height: usize, mut visit: impl FnMut(&[u32]),
) {
    let mut stack: Vec<u32> = Vec::new();
    let mut pixels: Vec<u32> = Vec::new();
    for start in 0..cells.len() {
        if cells[start] != 1 {
            continue;
        }
        cells[start] = 2;
        stack.push(start as u32);
        pixels.clear();
        while let Some(index) = stack.pop() {
            pixels.push(index);
            let (x, y) = (index as usize % width, index as usize / width);
            for neighbour_y in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for neighbour_x in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    if !DIAGONAL && neighbour_x != x && neighbour_y != y {
                        continue;
                    }
                    let neighbour = neighbour_y * width + neighbour_x;
                    if cells[neighbour] == 1 {
                        cells[neighbour] = 2;
                        stack.push(neighbour as u32);
                    }
                }
            }
        }
        visit(&pixels);
    }
}

/// Per-column measurement of a candidate band on its rotated canvas.
struct Strip {
    columns: Vec<usize>,
    top: Vec<usize>,
    bottom: Vec<usize>,
    span: usize,
}

impl Strip {
    fn measure(pixels: &[u32], width: usize) -> Self {
        let (mut left, mut right) = (usize::MAX, 0);
        let (mut first, mut last) = (usize::MAX, 0);
        for &pixel in pixels {
            let (x, y) = (pixel as usize % width, pixel as usize / width);
            left = left.min(x);
            right = right.max(x);
            first = first.min(y);
            last = last.max(y);
        }
        let span = right - left + 1;
        let mut top = vec![usize::MAX; span];
        let mut bottom = vec![0usize; span];
        for &pixel in pixels {
            let (x, y) = (pixel as usize % width - left, pixel as usize / width);
            top[x] = top[x].min(y);
            bottom[x] = bottom[x].max(y);
        }
        let mut columns = Vec::new();
        let mut tops = Vec::new();
        let mut bottoms = Vec::new();
        for offset in 0..span {
            if top[offset] != usize::MAX {
                columns.push(left + offset);
                tops.push(top[offset]);
                bottoms.push(bottom[offset]);
            }
        }
        let _ = (first, last);
        Self {
            columns,
            top: tops,
            bottom: bottoms,
            span,
        }
    }
}

fn accepts_strip(
    canvas: &[u8],
    width: usize,
    height: usize,
    pixels: &[u32],
    limits: &Limits,
) -> bool {
    if pixels.len() < 200 {
        return false;
    }
    let (mut min_x, mut max_x) = (usize::MAX, 0);
    for &pixel in pixels {
        let x = pixel as usize % width;
        min_x = min_x.min(x);
        max_x = max_x.max(x);
    }
    if (max_x - min_x + 1) < limits.min_length as usize {
        return false;
    }
    let strip = Strip::measure(pixels, width);
    if (strip.span as f64) < limits.min_length || strip.columns.len() < 10 {
        return false;
    }
    let lo = strip.span as f64 * 0.12;
    let hi = strip.span as f64 * 0.88;
    let start = strip.columns[0] as f64;
    let interior: Vec<usize> = (0..strip.columns.len())
        .filter(|&i| {
            let column = strip.columns[i] as f64;
            column >= start + lo && column <= start + hi
        })
        .collect();
    if interior.len() < 10 {
        return false;
    }
    let thickness: Vec<f64> = interior
        .iter()
        .map(|&i| (strip.bottom[i] - strip.top[i] + 1) as f64)
        .collect();
    let mut sorted_th = thickness.clone();
    sorted_th.sort_by(f64::total_cmp);
    let median = percentile_sorted(&sorted_th, 50.0);
    if median < limits.min_width || median > limits.max_width {
        return false;
    }
    let p10 = percentile_sorted(&sorted_th, 10.0);
    let p90 = percentile_sorted(&sorted_th, 90.0);
    if p90 - p10 > limits.effective(limits.thickness_range) {
        return false;
    }
    let deviation_limit = limits.effective(limits.edge_deviation);
    for edge in [&strip.top, &strip.bottom] {
        let columns: Vec<f64> = interior
            .iter()
            .map(|&i| strip.columns[i] as f64)
            .collect();
        let values: Vec<f64> = interior.iter().map(|&i| edge[i] as f64).collect();
        if edge_deviation_of(&columns, &values) > deviation_limit {
            return false;
        }
    }
    let mut unsupported_flanks = 0;
    for upper in [true, false] {
        let step: isize = if upper { -1 } else { 1 };
        let edge = if upper { &strip.top } else { &strip.bottom };
        let clipped = interior
            .iter()
            .filter(|&&i| {
                let row = edge[i] as isize + step;
                row < 0
                    || row >= height as isize
                    || canvas[row as usize * width + strip.columns[i]] & BORDER != 0
            })
            .count();
        if clipped as f64 / interior.len() as f64 >= limits.close_share {
            unsupported_flanks += 1;
            continue;
        }
        let mut close = 0usize;
        let mut ink_near = 0.0f64;
        let mut context = 0.0f64;
        let mut narrow_context = 0.0f64;
        let mut narrow_columns = 0;
        for &i in &interior {
            let column = strip.columns[i];
            let edge_row = edge[i] as isize;
            let mut boundary: Option<isize> = None;
            for distance in 1..=limits.reach as isize {
                let row = edge_row + step * distance;
                if row < 0 || row >= height as isize {
                    break;
                }
                if canvas[row as usize * width + column] & WHITE == 0 {
                    boundary = Some(distance);
                    break;
                }
            }
            if let Some(distance) = boundary
                && distance as f64 <= limits.close_dist
            {
                close += 1;
            }
            let boundary = boundary.unwrap_or(limits.reach as isize + 1);
            let row = edge_row + step * boundary;
            let mut hits = 0;
            // Sample outside the band across the existing near-edge reach,
            // rather than aliasing a stipple row or counting the white interior.
            for offset in 0..limits.reach as isize {
                let sample = (row + step * offset).clamp(0, height as isize - 1) as usize;
                if canvas[sample * width + column] & INK != 0 {
                    hits += 1;
                }
            }
            ink_near += hits as f64 / limits.reach;
            // Another stroke can occlude all distant context in a narrow gap.
            let mut gap_ink = 0.0;
            for offset in 0..=limits.effective(4.0).max(0.5 * median).ceil() as isize {
                let sample = row + step * offset;
                if sample < 0 || sample >= height as isize {
                    break;
                }
                let flags = canvas[sample as usize * width + column];
                if flags & WHITE != 0 {
                    if offset > 0
                        && (0..limits.rect_thickness).all(|distance| {
                            let sample = sample + step * distance as isize;
                            sample >= 0
                                && sample < height as isize
                                && canvas[sample as usize * width + column] & (WHITE | BORDER)
                                    == WHITE
                        })
                    {
                        narrow_columns += 1;
                        narrow_context += gap_ink / offset as f64;
                    }
                    break;
                }
                gap_ink += f64::from(flags & INK != 0);
            }
            for distance in (4..=14).step_by(2) {
                let sample =
                    (row + step * distance).clamp(0, height as isize - 1) as usize;
                if canvas[sample * width + column] & INK != 0 {
                    context += 1.0;
                }
            }
        }
        let count = interior.len() as f64;
        let close_share = close as f64 / count;
        let ink_share = ink_near / count;
        let mut context_share = context / (count * 6.0);
        if narrow_columns as f64 >= limits.close_share * count {
            context_share = context_share.max(narrow_context / count);
        }
        if close_share < limits.close_share {
            return false;
        }
        if ink_share < limits.min_flank_ink || context_share < limits.min_context_ink {
            // A narrow gap can fall entirely between rows of dots. The opposite
            // flank must still show ink, and a second band must bound the gap.
            if (narrow_columns as f64) < 0.95 * count {
                return false;
            }
            unsupported_flanks += 1;
        }
    }
    unsupported_flanks <= 1
}

fn edge_deviation_of(columns: &[f64], values: &[f64]) -> f64 {
    let count = columns.len() as f64;
    let mean_x = columns.iter().sum::<f64>() / count;
    let mean_y = values.iter().sum::<f64>() / count;
    let (mut variance, mut covariance) = (0.0, 0.0);
    for (&x, &y) in columns.iter().zip(values) {
        let dx = x - mean_x;
        variance += dx * dx;
        covariance += dx * (y - mean_y);
    }
    let slope = if variance > 0.0 {
        covariance / variance
    } else {
        0.0
    };
    let mut residuals: Vec<f64> = columns
        .iter()
        .zip(values)
        .map(|(&x, &y)| (y - mean_y - slope * (x - mean_x)).abs())
        .collect();
    residuals.sort_by(f64::total_cmp);
    residuals[((residuals.len() - 1) as f64 * 0.8).round() as usize]
}

fn percentile_sorted(sorted: &[f64], percentile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = (percentile / 100.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        0.5 * (values[middle - 1] + values[middle])
    } else {
        values[middle]
    }
}

/// Groups strips that cover the same page area. Any shared pixel merges two
/// strips, matching the prototype's inverted-index union.
fn merge_strips(strips: &[Vec<u32>], page_len: usize) -> Vec<Vec<u32>> {
    const NONE: u32 = u32::MAX;

    fn root(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }

    if strips.is_empty() {
        return Vec::new();
    }
    let mut heads = vec![NONE; page_len];
    let mut links: Vec<(u32, u32)> = Vec::new();
    let mut parent: Vec<usize> = (0..strips.len()).collect();
    for (index, pixels) in strips.iter().enumerate() {
        let mut shared: HashMap<u32, usize> = HashMap::new();
        for &pixel in pixels {
            let mut cursor = heads[pixel as usize];
            while cursor != NONE {
                let (owner, next) = links[cursor as usize];
                shared
                    .entry(owner)
                    .and_modify(|count| *count += 1)
                    .or_insert(1);
                cursor = next;
            }
            links.push((index as u32, heads[pixel as usize]));
            heads[pixel as usize] = (links.len() - 1) as u32;
        }
        for (other, _count) in shared {
            let (first, second) = (
                root(&mut parent, index),
                root(&mut parent, other as usize),
            );
            parent[first] = second;
        }
    }

    let mut group_of_leader = vec![usize::MAX; strips.len()];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    for (index, pixels) in strips.iter().enumerate() {
        let leader = root(&mut parent, index);
        if group_of_leader[leader] == usize::MAX {
            group_of_leader[leader] = groups.len();
            groups.push(Vec::new());
        }
        groups[group_of_leader[leader]].extend_from_slice(pixels);
    }
    for group in &mut groups {
        group.sort_unstable();
        group.dedup();
    }
    groups
}

/// A merged strip measured on the source page, with its classifier features.
struct Bar {
    centre: [f64; 2],
    axis: [f64; 2],
    normal: [f64; 2],
    angle: f64,
    length: f64,
    width: f64,
    fill: f64,
    run: f64,
    iso: f64,
    tex: f64,
    wht: f64,
    ivar: f64,
    cap: f64,
    capr: f64,
    pixels: Vec<u32>,
}

fn measure_bars(
    groups: Vec<Vec<u32>>,
    planes: &Planes,
    white_index: &WhiteIndex,
    limits: &Limits,
) -> Vec<Bar> {
    let longest = planes.width.max(planes.height) as f64;
    let min_pixels = (limits.config.min_length * limits.config.min_width).ceil() as usize;
    let mut bars = Vec::new();
    for pixels in groups {
        if pixels.len() < min_pixels {
            continue;
        }
        let bar = measure_bar(pixels, planes, white_index);
        let config = &limits.config;
        if bar.length < config.min_length
            || bar.width < config.min_width
            || bar.width > config.max_width
            || bar.length < 2.0 * bar.width
            || bar.fill < 0.72
            || bar.run > config.run_med_max
            || bar.length > 0.55 * longest
        {
            continue;
        }
        bars.push(bar);
    }
    bars
}

fn measure_bar(pixels: Vec<u32>, planes: &Planes, white_index: &WhiteIndex) -> Bar {
    let (width, height) = (planes.width, planes.height);
    let count = pixels.len() as f64;
    let (mut sum_x, mut sum_y) = (0.0f64, 0.0f64);
    for &pixel in &pixels {
        sum_x += (pixel as usize % width) as f64;
        sum_y += (pixel as usize / width) as f64;
    }
    let centre = [sum_x / count, sum_y / count];
    let (mut xx, mut xy, mut yy) = (0.0f64, 0.0f64, 0.0f64);
    for &pixel in &pixels {
        let x = (pixel as usize % width) as f64;
        let y = (pixel as usize / width) as f64;
        let (dx, dy) = (x - centre[0], y - centre[1]);
        xx += dx * dx;
        xy += dx * dy;
        yy += dy * dy;
    }
    let (xx, xy, yy) = (xx / count, xy / count, yy / count);
    let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
    let axis = [angle.cos(), angle.sin()];
    let normal = [-axis[1], axis[0]];
    let mut u: Vec<f64> = Vec::with_capacity(pixels.len());
    let mut v: Vec<f64> = Vec::with_capacity(pixels.len());
    for &pixel in &pixels {
        let x = (pixel as usize % width) as f64;
        let y = (pixel as usize / width) as f64;
        let (dx, dy) = (x - centre[0], y - centre[1]);
        u.push(dx * axis[0] + dy * axis[1]);
        v.push(dx * normal[0] + dy * normal[1]);
    }
    let mut sorted_u = u.clone();
    let mut sorted_v = v.clone();
    sorted_u.sort_by(f64::total_cmp);
    sorted_v.sort_by(f64::total_cmp);
    let length = percentile_sorted(&sorted_u, 99.0) - percentile_sorted(&sorted_u, 1.0) + 1.0;
    let bar_width = percentile_sorted(&sorted_v, 98.0) - percentile_sorted(&sorted_v, 2.0) + 1.0;
    let area = pixels.len() as f64;
    let fill = area / (length * bar_width + 1e-9);

    // Boundary/run and per-column ink variation.
    let mut run_samples: Vec<f64> = Vec::new();
    let mut column_inks: Vec<f64> = Vec::new();
    for sign in [-1.0f64, 1.0f64] {
        for step in 0..25 {
            let t = -0.38 * length + 0.76 * length * step as f64 / 24.0;
            let mut boundary: Option<i32> = None;
            for d in 0..9 {
                let px = (centre[0]
                    + t * axis[0]
                    + sign * (bar_width / 2.0 + d as f64) * normal[0])
                    .round();
                let py = (centre[1]
                    + t * axis[1]
                    + sign * (bar_width / 2.0 + d as f64) * normal[1])
                    .round();
                if px < 0.0 || py < 0.0 || px >= width as f64 || py >= height as f64 {
                    break;
                }
                let index = py as usize * width + px as usize;
                if planes.flags[index] & WHITE == 0 {
                    boundary = Some(d);
                    break;
                }
            }
            let Some(bd) = boundary else {
                continue;
            };
            let mut run = 0.0f64;
            for d in bd..bd + 10 {
                let px = (centre[0]
                    + t * axis[0]
                    + sign * (bar_width / 2.0 + d as f64) * normal[0])
                    .round();
                let py = (centre[1]
                    + t * axis[1]
                    + sign * (bar_width / 2.0 + d as f64) * normal[1])
                    .round();
                if px < 0.0 || py < 0.0 || px >= width as f64 || py >= height as f64 {
                    break;
                }
                if planes.luma[py as usize * width + px as usize] < INK_LUMA as u8 {
                    run += 1.0;
                } else {
                    break;
                }
            }
            run_samples.push(run);
            let mut hits = 0.0f64;
            for d in bd..(bd + 3).min(12) {
                let px = (centre[0]
                    + t * axis[0]
                    + sign * (bar_width / 2.0 + d as f64) * normal[0])
                    .round();
                let py = (centre[1]
                    + t * axis[1]
                    + sign * (bar_width / 2.0 + d as f64) * normal[1])
                    .round();
                if px >= 0.0
                    && py >= 0.0
                    && px < width as f64
                    && py < height as f64
                    && planes.luma[py as usize * width + px as usize] < INK_LUMA as u8
                {
                    hits += 1.0;
                }
            }
            column_inks.push(hits / 3.0);
        }
    }
    let run = median(&mut run_samples);
    let ivar = if column_inks.is_empty() {
        0.0
    } else {
        let mean = column_inks.iter().sum::<f64>() / column_inks.len() as f64;
        (column_inks
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / column_inks.len() as f64)
            .sqrt()
    };

    let iso = white_index.area_covering(&pixels) / area.max(1.0);

    // Cap shape from a width profile in 2 px bins along the axis.
    let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &value in &u {
        umin = umin.min(value);
        umax = umax.max(value);
    }
    let nbins = (((umax - umin + 1.0) / 2.0).floor() as usize).max(3);
    let mut histogram = vec![0u32; nbins];
    let edge_span = umax + 1e-3 - umin;
    for &value in &u {
        let mut bin = (((value - umin) / edge_span) * nbins as f64).floor() as isize;
        bin = bin.clamp(0, nbins as isize - 1);
        histogram[bin as usize] += 1;
    }
    let mid_start = (nbins as f64 * 0.25) as usize;
    let mid_end = ((nbins as f64 * 0.75) as usize).max(mid_start + 1).min(nbins);
    let mut mid: Vec<f64> = histogram[mid_start..mid_end]
        .iter()
        .map(|&value| value as f64)
        .collect();
    let full = if mid.is_empty() {
        1.0
    } else {
        median(&mut mid)
    };
    let threshold = 0.72 * full;
    let mut left = nbins;
    for (index, &value) in histogram.iter().enumerate() {
        if value as f64 >= threshold {
            left = index;
            break;
        }
    }
    let mut right = nbins;
    for (index, &value) in histogram.iter().enumerate().rev() {
        if value as f64 >= threshold {
            right = nbins - 1 - index;
            break;
        }
    }
    let caps = (left + right) as f64 * 2.0;
    let capr = caps / (2 * nbins).max(1) as f64;
    let cap = caps / bar_width.max(1.0);

    // Local 5x5 luma range and white share beside both long edges.
    let (mut tex_hits, mut white_hits, mut tex_total) = (0u32, 0u32, 0u32);
    for sign in [-1.0f64, 1.0f64] {
        for step in 0..13 {
            let t = -0.38 * length + 0.76 * length * step as f64 / 12.0;
            for distance in [4.0f64, 7.0, 10.0, 13.0, 16.0] {
                let px = (centre[0]
                    + t * axis[0]
                    + sign * (bar_width / 2.0 + distance) * normal[0])
                    .round();
                let py = (centre[1]
                    + t * axis[1]
                    + sign * (bar_width / 2.0 + distance) * normal[1])
                    .round();
                let px = px as isize;
                let py = py as isize;
                if px < 2 || py < 2 || px >= width as isize - 2 || py >= height as isize - 2 {
                    continue;
                }
                tex_total += 1;
                let (mut min_luma, mut max_luma) = (255u8, 0u8);
                for ny in py - 2..=py + 2 {
                    for nx in px - 2..=px + 2 {
                        let value = planes.luma[ny as usize * width + nx as usize];
                        min_luma = min_luma.min(value);
                        max_luma = max_luma.max(value);
                    }
                }
                if max_luma - min_luma >= 100 {
                    tex_hits += 1;
                }
                if planes.luma[py as usize * width + px as usize] >= 245 {
                    white_hits += 1;
                }
            }
        }
    }
    let tex = tex_hits as f64 / tex_total.max(1) as f64;
    let wht = white_hits as f64 / tex_total.max(1) as f64;

    Bar {
        centre,
        axis,
        normal,
        angle: angle.to_degrees(),
        length,
        width: bar_width,
        fill,
        run,
        iso,
        tex,
        wht,
        ivar,
        cap,
        capr,
        pixels,
    }
}

/// How two bars sit relative to each other, along their mean axis.
struct Pair {
    axis: [f64; 2],
    normal: [f64; 2],
    along: f64,
    across: f64,
    degrees: f64,
}

impl Pair {
    fn new(first: &Bar, second: &Bar) -> Self {
        let dot = first.axis[0] * second.axis[0] + first.axis[1] * second.axis[1];
        let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
        let mut axis = [
            first.axis[0] + sign * second.axis[0],
            first.axis[1] + sign * second.axis[1],
        ];
        let norm = axis[0].hypot(axis[1]);
        if norm < 1e-9 {
            axis = first.axis;
        } else {
            axis = [axis[0] / norm, axis[1] / norm];
        }
        let normal = [-axis[1], axis[0]];
        let offset = [
            second.centre[0] - first.centre[0],
            second.centre[1] - first.centre[1],
        ];
        Self {
            axis,
            normal,
            along: (offset[0] * axis[0] + offset[1] * axis[1]).abs(),
            across: (offset[0] * normal[0] + offset[1] * normal[1]).abs(),
            degrees: dot.abs().min(1.0).acos().to_degrees(),
        }
    }
}

fn neighbours(bars: &[Bar], first: usize, second: usize, config: &Config) -> bool {
    let (a, b) = (&bars[first], &bars[second]);
    let pair = Pair::new(a, b);
    let width = 0.5 * (a.width + b.width);
    let length = 0.5 * (a.length + b.length);
    if pair.degrees > config.max_angle
        || a.width / b.width < config.min_width_ratio
        || a.width / b.width > config.max_width_ratio
        || pair.along > config.max_offset * length
        || pair.across < config.min_separation * width
        || pair.across > config.max_separation * width
    {
        return false;
    }
    let project = |point: [f64; 2]| point[0] * pair.normal[0] + point[1] * pair.normal[1];
    let (a_at, b_at) = (project(a.centre), project(b.centre));
    let (near, far) = (a_at.min(b_at), a_at.max(b_at));
    let middle = [
        0.5 * (a.centre[0] + b.centre[0]),
        0.5 * (a.centre[1] + b.centre[1]),
    ];
    !bars.iter().enumerate().any(|(index, other)| {
        if index == first || index == second {
            return false;
        }
        let at = project(other.centre);
        if at <= near + 0.4 * width || at >= far - 0.4 * width {
            return false;
        }
        let along = ((other.centre[0] - middle[0]) * pair.axis[0]
            + (other.centre[1] - middle[1]) * pair.axis[1])
            .abs();
        let dot = pair.axis[0] * other.axis[0] + pair.axis[1] * other.axis[1];
        let degrees = dot.abs().min(1.0).acos().to_degrees();
        along <= config.max_offset * length && degrees <= config.max_angle
    })
}

fn find_stacks(bars: &[Bar], config: &Config) -> Vec<Vec<usize>> {
    let mut adjacent = vec![Vec::new(); bars.len()];
    for first in 0..bars.len() {
        for second in first + 1..bars.len() {
            if neighbours(bars, first, second, config) {
                adjacent[first].push(second);
                adjacent[second].push(first);
            }
        }
    }
    let mut seen = vec![false; bars.len()];
    let mut stacks = Vec::new();
    for start in 0..bars.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut members = Vec::new();
        let mut pending = vec![start];
        while let Some(bar) = pending.pop() {
            members.push(bar);
            for &next in &adjacent[bar] {
                if !seen[next] {
                    seen[next] = true;
                    pending.push(next);
                }
            }
        }
        if members.len() < config.min_stack {
            continue;
        }
        let average: f64 =
            members.iter().map(|&index| bars[index].length).sum::<f64>() / members.len() as f64;
        if average >= config.stack_min_avg_len {
            stacks.push(members);
        }
    }
    stacks
}

fn mean_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn std_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = mean_of(values);
    (values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt()
}

fn min_of(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn max_of(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// Feature vector in the exact order expected by the embedded model.
fn stack_features(bars: &[Bar], members: &[usize], page_width: usize) -> [f32; 47] {
    let info: Vec<&Bar> = members.iter().map(|&index| &bars[index]).collect();
    let length: Vec<f64> = info.iter().map(|bar| bar.length).collect();
    let width: Vec<f64> = info.iter().map(|bar| bar.width).collect();
    let fill: Vec<f64> = info.iter().map(|bar| bar.fill).collect();
    let run: Vec<f64> = info.iter().map(|bar| bar.run).collect();
    let iso: Vec<f64> = info.iter().map(|bar| bar.iso).collect();
    let tex: Vec<f64> = info.iter().map(|bar| bar.tex).collect();
    let wht: Vec<f64> = info.iter().map(|bar| bar.wht).collect();
    let ivar: Vec<f64> = info.iter().map(|bar| bar.ivar).collect();
    let cap: Vec<f64> = info.iter().map(|bar| bar.cap).collect();
    let capr: Vec<f64> = info.iter().map(|bar| bar.capr).collect();

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    // Match the prototype: the stack box is the bounding box of all bar pixels.
    for bar in &info {
        for &pixel in &bar.pixels {
            let x = (pixel as usize % page_width) as f64;
            let y = (pixel as usize / page_width) as f64;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    let bw = max_x - min_x;
    let bh = max_y - min_y;
    let bare = bw * bh;
    let baspect = bw.max(bh) / bw.min(bh).max(1.0);

    let degrees: Vec<f64> = info.iter().map(|bar| bar.angle.to_radians() * 2.0).collect();
    let wrapped: Vec<f64> = degrees
        .iter()
        .map(|&angle| angle.sin().atan2(angle.cos()) * 0.5)
        .collect();
    let ang_spread = std_of(&wrapped);
    let loverw = mean_of(&length) / mean_of(&width).max(1.0);

    let lookup = |name: &str| -> f64 {
        match name {
            "LoverW" => return loverw,
            "ang_spread" => return ang_spread,
            "bare" => return bare,
            "baspect" => return baspect,
            "bh" => return bh,
            "bw" => return bw,
            "n" => return info.len() as f64,
            _ => {}
        }
        let (base, stat) = match name.rsplit_once('_') {
            Some(parts) => parts,
            None => return 0.0,
        };
        let values: &[f64] = match base {
            "C" => &cap,
            "Cr" => &capr,
            "F" => &fill,
            "I" => &iso,
            "Iv" => &ivar,
            "L" => &length,
            "R" => &run,
            "Te" => &tex,
            "W" => &width,
            "Wt" => &wht,
            _ => return 0.0,
        };
        match stat {
            "mean" => mean_of(values),
            "std" => std_of(values),
            "min" => min_of(values),
            "max" => max_of(values),
            _ => 0.0,
        }
    };
    let mut features = [0.0f32; 47];
    for (index, name) in model::FEATURE_NAMES.iter().enumerate() {
        features[index] = lookup(name) as f32;
    }
    features
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    #[test]
    fn merge_keeps_disjoint_strips_and_unions_shared_pixels() {
        let strips = vec![vec![0, 1, 2], vec![3, 4], vec![2, 5]];
        let groups = merge_strips(&strips, 8);
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn blank_page_has_empty_mask() {
        let image = RgbImage::from_pixel(120, 160, Rgb([255; 3]));
        let mask = white_bar_mask(&image);
        assert!(mask.pixels().all(|pixel| pixel.0[0] == 0));
    }

    fn toned_page(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            let state = (y * width + x + 1)
                .wrapping_mul(747_796_405)
                .wrapping_add(2_891_336_453);
            let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
            let tone = if ((word >> 22) ^ word) & 1 == 0 {
                100
            } else {
                230
            };
            Rgb([tone; 3])
        })
    }

    #[test]
    fn shared_rotation_keeps_independent_pass_thresholds() {
        let mut image = toned_page(480, 360);
        paint_strokes(&mut image, &[60, 100, 140]);
        for y in 200..207 {
            for x in 250..410 {
                image.put_pixel(x, y, Rgb([255; 3]));
            }
        }
        let planes = Planes::new(&image, 1);
        let limits = PASSES[1..].iter().map(|c| Limits::new(planes.scale, c)).collect::<Vec<_>>();
        let grouped = directional_strips(&planes, &limits, 0.0);
        assert!(!grouped[1].is_empty());
        assert!(grouped[0].len() > grouped[1].len());
        for (actual, pass) in grouped.iter().zip(&limits) {
            let separate = directional_strips(&planes, std::slice::from_ref(pass), 0.0);
            assert_eq!(*actual, separate[0]);
        }
    }

    #[test]
    fn tone_without_white_strokes_has_empty_mask() {
        let mask = white_bar_mask(&toned_page(480, 640));
        assert!(mask.pixels().all(|pixel| pixel.0[0] == 0));
    }

    fn paint_strokes(image: &mut RgbImage, rows: &[u32]) -> GrayImage {
        let mut truth = GrayImage::new(image.width(), image.height());
        for &top in rows {
            for y in top..top + 12 {
                for x in 250..410 {
                    image.put_pixel(x, y, Rgb([255; 3]));
                    truth.put_pixel(x, y, image::Luma([255]));
                }
            }
        }
        truth
    }

    fn assert_coverage_and_precision(image: &RgbImage, truth: &GrayImage) -> GrayImage {
        let mask = white_bar_mask(image);
        let allowed = dilate(truth, Norm::LInf, 1);
        for (index, ((&actual, &required), &allowed)) in mask
            .as_raw()
            .iter()
            .zip(truth.as_raw())
            .zip(allowed.as_raw())
            .enumerate()
        {
            assert!(required == 0 || actual != 0, "miss at pixel {index}");
            assert!(actual == 0 || allowed != 0, "overgrowth at pixel {index}");
        }
        mask
    }

    #[test]
    fn narrow_gaps_retain_strokes_and_visible_separators() {
        for gap in [2, 4, 18] {
            let mut image = toned_page(720, 960);
            let rows: Vec<_> = (0..4).map(|bar| 350 + bar * (12 + gap)).collect();
            let truth = paint_strokes(&mut image, &rows);
            let mask = assert_coverage_and_precision(&image, &truth);
            for &top in &rows[..3] {
                for x in 250..410 {
                    let clear = (top + 12..top + 12 + gap)
                        .filter(|&y| mask.get_pixel(x, y).0[0] == 0)
                        .count();
                    assert!(clear >= 2, "closed {gap}px gap at x={x}");
                }
            }
        }
    }

    #[test]
    fn pale_paper_variation_is_not_solid_off_white_paint() {
        let mut image = toned_page(720, 960);
        let truth = paint_strokes(&mut image, &[350, 380, 410, 440]);
        for (x, y, p) in image.enumerate_pixels_mut() {
            if truth[(x, y)][0] != 0 {
                *p = Rgb([236 + ((x + y) % 10) as u8; 3]);
            }
        }
        assert!(white_bar_mask(&image).iter().all(|&v| v == 0));
        for (x, y, p) in image.enumerate_pixels_mut() {
            if truth[(x, y)][0] != 0 {
                *p = Rgb([240; 3]);
            }
        }
        assert_coverage_and_precision(&image, &truth);
    }

    #[test]
    fn clipped_strokes_extend_only_an_independently_accepted_stack() {
        for rows in [[0, 30, 60, 90], [858, 888, 918, 948]] {
            let mut image = toned_page(720, 960);
            let truth = paint_strokes(&mut image, &rows);
            assert_coverage_and_precision(&image, &truth);
        }
    }

    #[test]
    fn an_edge_stroke_cannot_supply_the_third_classifier_vote() {
        for rows in [vec![0], vec![0, 30, 60], vec![888, 918, 948]] {
            let mut image = toned_page(720, 960);
            paint_strokes(&mut image, &rows);
            let mask = white_bar_mask(&image);
            assert!(mask.pixels().all(|pixel| pixel.0[0] == 0));
        }
    }

    #[test]
    fn uniform_background_rules_are_not_strokes() {
        for tone in [100, 180] {
            let mut image = RgbImage::from_pixel(720, 960, Rgb([tone; 3]));
            paint_strokes(&mut image, &[0, 30, 60, 90]);
            let mask = white_bar_mask(&image);
            assert!(mask.pixels().all(|pixel| pixel.0[0] == 0));
        }
    }

    #[test]
    fn midtone_shading_does_not_hide_strokes_across_ink() {
        let mut image = RgbImage::from_fn(480, 624, |x, y| {
            let shade = if (2 * x + y) % 17 < 3 { 96 } else { 185 };
            Rgb([shade; 3])
        });
        let truth = paint_strokes(&mut image, &[270, 290, 310, 330]);
        assert_coverage_and_precision(&image, &truth);
    }

    #[test]
    fn an_accepted_stack_does_not_authorize_an_irregular_edge_stroke() {
        let mut image = toned_page(720, 960);
        let truth = paint_strokes(&mut image, &[50, 80, 110]);
        paint_strokes(&mut image, &[0]);
        assert_coverage_and_precision(&image, &truth);
    }

    #[test]
    fn solid_hatching_on_paper_is_not_white_paint() {
        for paper in [240, 255] {
            let image = RgbImage::from_fn(640, 800, |x, y| {
                let ink = (240..=400).contains(&x)
                    && (280..=435).contains(&y)
                    && (y - 280) % 28 < 16;
                Rgb([if ink { 125 } else { paper }; 3])
            });
            assert!(white_bar_mask(&image).iter().all(|&value| value == 0));
        }
    }

    #[test]
    fn thin_tilted_strokes_and_five_pixel_gaps_interrupt_analytic_ink() {
        for (thickness, gap, degrees) in [(5.0, 18.0, 12.0f64), (10.0, 5.0, 0.0)] {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let mut image = RgbImage::from_fn(640, 800, |x, y| {
                let tone = if (x + y) % 11 < 2 {
                    82
                } else if (x + 800 - y) % 17 == 0 {
                    143
                } else {
                    216
                };
                Rgb([tone; 3])
            });
            let mut truth = GrayImage::new(640, 800);
            for (x, y, pixel) in image.enumerate_pixels_mut() {
                let (dx, dy) = (x as f64 - 320.0, y as f64 - 365.0);
                let along = dx * cos + dy * sin;
                let across = -dx * sin + dy * cos;
                if along.abs() <= 77.0
                    && (0..4).any(|bar| {
                        (across - (bar as f64 - 1.5) * (thickness + gap)).abs()
                            <= 0.5 * thickness
                    })
                {
                    *pixel = Rgb([255; 3]);
                    truth.put_pixel(x, y, image::Luma([255]));
                }
            }
            let mask = white_bar_mask(&image);
            let expected = truth.iter().filter(|&&value| value != 0).count();
            let covered = mask
                .iter()
                .zip(truth.iter())
                .filter(|&(actual, required)| *actual != 0 && *required != 0)
                .count();
            assert!(
                covered * 100 >= expected * 95,
                "missed {degrees} degree strokes"
            );
            let allowed = dilate(&truth, Norm::LInf, 1);
            assert!(
                mask.iter()
                    .zip(allowed.iter())
                    .all(|(&actual, &allowed)| actual == 0 || allowed != 0)
            );
        }
    }

    #[test]
    fn solid_stacks_keep_exact_edges_even_on_light_paper() {
        let mut image = toned_page(480, 640);
        let mut strokes = GrayImage::new(480, 640);
        for bar in 0..4 {
            for y in 220 + bar * 30..232 + bar * 30 {
                for x in 150..270 {
                    image.put_pixel(x, y, Rgb([255; 3]));
                    strokes.put_pixel(x, y, image::Luma([255]));
                }
            }
        }
        assert_eq!(white_bar_mask(&image), strokes);
        for pixel in image.pixels_mut() {
            if pixel[0] == 230 {
                *pixel = Rgb([249; 3]);
            }
        }
        assert_eq!(white_bar_mask(&image), strokes);
    }

    #[test]
    fn interiors_of_repeated_frames_are_not_painted_strokes() {
        let image = RgbImage::from_fn(480, 480, |x, y| {
            let frame = (50..426).contains(&x) && (100..341).contains(&y)
                && (x - 50) % 65 < 51
                && (!(5..46).contains(&((x - 50) % 65)) || !(105..336).contains(&y));
            Rgb([if frame { 40 } else { 242 }; 3])
        });
        assert!(white_bar_mask(&image).iter().all(|&v| v == 0));
    }
}
