//! Black censorship-bar refinement for Er0mangaSeg scores.
//!
//! This is Koharu's own post-processing, not part of the ported network. The
//! checkpoint scores a quarter-resolution logit grid that is interpolated back
//! onto the page, so confident pixels often cover only part of a bar while
//! thick black panel borders score as highly as real bars. Thresholding that
//! map and keeping every dark pixel therefore loses partly scored bars and
//! either needs a strict bar-shape test or masks borders.
//!
//! The refinement works on three score levels per pixel and only on dark ink
//! the model supports:
//!
//! 1. Hysteresis: dark pixels with weak support join the confident ink they
//!    touch, so a bar scored only around its centre is recovered to its ends.
//! 2. An opening with a small disk detaches strokes thinner than a bar (hair
//!    lines, outlines) before shapes are measured.
//! 3. Stacks: elongated components that lie side by side, roughly parallel and
//!    a few bar widths apart, form a stack. Three or more are censorship.
//!    Fragments of one collinear border and borders far apart never qualify.
//! 4. Completion: rings, ladders and caps drawn from touching bars fail the
//!    elongation test. Components of comparable stroke width within a few bar
//!    widths of an accepted stack join it.
//! 5. The accepted core regrows over the ink the opening removed and over its
//!    anti-aliased rim, so the mask covers whole bars.

/// Pixels the model scored above the weak threshold.
pub(super) const SUPPORTED: u8 = 1;
/// Pixels the model scored above the caller's threshold.
pub(super) const CONFIDENT: u8 = 2;

const SUPPORT_RATIO: f32 = 0.5;
const SUPPORT_FLOOR: f32 = 0.2;

const DARK_LUMA: u32 = 80;
const HALO_LUMA: u32 = 128;
const HALO_RADIUS: usize = 2;
const MIN_CONFIDENT_PIXELS: usize = 16;

const MIN_COMPONENT_AREA: u32 = 20;
const MIN_THICKNESS: f64 = 2.0;
const MIN_ELONGATION: f64 = 2.2;
// A solid rectangle fills its moment-equivalent box. Curved or forked ink
// can be elongated too, but should not seed a stack on that fact alone.
const MIN_SEED_FILL: f64 = 0.80;

// Opening radius grows with the page so the same stroke thickness ratio is
// removed at every resolution; bars stay far wider than the disk.
const OPENING_EXTENT: f64 = 900.0;
const MAX_OPENING_RADIUS: usize = 4;

const MIN_STACK_BARS: usize = 3;
// Combined bar length required of a stack on a page whose longest side is
// REFERENCE_EXTENT; scaled linearly (within 0.5..=2.0) for other pages.
const MIN_STACK_LENGTH: f64 = 128.0;
const REFERENCE_EXTENT: f64 = 1800.0;
// Centre separation across the bar axes, in bar widths. The lower bound
// rejects collinear fragments of a single border.
const MIN_SEPARATION: f64 = 0.6;
const MAX_SEPARATION: f64 = 5.0;
// Centre offset along the axes, as a fraction of the mean bar length.
const MAX_OFFSET: f64 = 0.75;
// Neighbouring bars may diverge as a fan. The tolerance is the angle at which
// two bars drift apart by DIVERGENCE widths over the shorter bar's length,
// kept between these degrees.
const MIN_ANGLE_TOLERANCE: f64 = 12.0;
const MAX_ANGLE_TOLERANCE: f64 = 30.0;
const DIVERGENCE: f64 = 3.5;

// Completion limits, relative to the accepted stack.
const ATTACH_GAP: f64 = 4.0;
const ATTACH_LENGTH: f64 = 2.5;
const ATTACH_AREA: f64 = 4.0;
const WIDTH_BAND: (f64, f64) = (0.5, 2.0);
// Junctions widen a stroke by at most this factor (a perpendicular crossing
// reaches about 1.41); anything wider is a solid region, not a bar network.
const JUNCTION_BULGE: f64 = 1.6;

/// Weak threshold derived from the caller's confident threshold.
pub(super) fn support_threshold(threshold: f32) -> f32 {
    (threshold * SUPPORT_RATIO)
        .max(SUPPORT_FLOOR)
        .min(threshold)
}

/// Mask pixels (`0` or `255`) for the window that contains every accepted bar.
pub(super) struct Placement {
    pub(super) left: usize,
    pub(super) top: usize,
    pub(super) width: usize,
    pub(super) pixels: Vec<u8>,
}

impl Placement {
    /// Raises `page` (row-major, `page_width` columns) to this mask's pixels.
    pub(super) fn merge_into(&self, page: &mut [u8], page_width: usize) {
        for (row, source) in self.pixels.chunks_exact(self.width).enumerate() {
            let start = (self.top + row) * page_width + self.left;
            for (target, &value) in page[start..start + self.width].iter_mut().zip(source) {
                *target = (*target).max(value);
            }
        }
    }
}

/// Conservative fallback for clean graphics with opaque, often rotated bars.
/// Unlike a line-art page, almost all dark ink must be flat black, and most
/// of that ink must belong to a coherent stack. Don't label every dark stroke
/// as model-supported on a typical page (or run quadratic stack matching on text).
pub(super) fn solid_stack(rgb: &[u8], width: usize, height: usize) -> Option<Placement> {
    let area = width * height;
    let mut black = 0usize;
    let mut dark = 0usize;
    let mut edges = 0usize;
    for row in rgb.chunks_exact(width * 3) {
        let mut previous = false;
        for pixel in row.chunks_exact(3) {
            let peak = pixel[0].max(pixel[1]).max(pixel[2]);
            let solid = peak <= 8;
            black += usize::from(solid);
            dark += usize::from(peak <= 80);
            edges += usize::from(solid && !previous);
            previous = solid;
        }
    }
    if black < (area / 50).max(64) || black > area / 3 || black * 10 < dark * 9
        || edges * 8 > black || edges > 8 * height
    {
        return None;
    }
    let levels: Vec<_> = rgb.chunks_exact(3).map(|p| {
        match p[0].max(p[1]).max(p[2]) {
            0..=8 => CONFIDENT,
            9..=80 => SUPPORTED,
            _ => 0,
        }
    }).collect();
    let placement = bar_mask(rgb, width, height, &levels)?;
    let covered = placement.pixels.iter().filter(|&&value| value != 0).count();
    (covered * 4 >= black * 3).then_some(placement)
}

/// A lossless overlay can touch hundreds of near-black line-art pixels. Separate
/// its exact fill before admitting the darker shades used by the JPEG path.
fn flat_strokes(page: &Page<'_>, height: usize, ink: &[u8], mask: &mut [u8]) {
    let width = page.width;
    let core = open(ink, width, height, &disk(2));
    let (labels, components) = label_components(&core, width, height);
    drop(core);
    let mut candidates = Vec::new();
    for (i, c) in components.iter().enumerate().skip(1) {
        if c.area < 120 {
            continue;
        }
        let mut s = Shape::new(i as u32, c);
        if !s.is_bar() || s.thickness < 6. {
            continue;
        }
        let fill = f64::from(s.area) / (s.length * s.thickness);
        // Reject sparse outlines and tapered ovals before measuring pen width.
        if !(0.18..=1.03).contains(&fill) {
            continue;
        }
        if fill < 0.96 {
            // A bent stroke has a wide moment box but a stable pen diameter.
            let (radius, widest) = stroke_profile(&labels, width, &s);
            if radius < 3. || widest > 1.15 * radius {
                continue;
            }
            s.thickness = 2. * radius;
            if !(0.86..=1.12).contains(&(f64::from(s.area) / (s.thickness * s.length))) {
                continue;
            }
        }
        if s.length < 2.8 * s.thickness {
            continue;
        }
        // Require artwork beside the fill. Parallel paper rules or flat
        // swatches alone are insufficient, even when perfectly rectangular.
        let textured = [-1., 1.].into_iter().any(|side| {
            let v = side * (s.thickness * 0.5 + 2.);
            let (mut count, mut lo, mut hi) = (0, 255, 0);
            for j in 0..24 {
                let u = (j as f64 - 11.5) * s.length / 26.;
                let x = (s.center[0] + u * s.cos - v * s.sin).round() as isize;
                let y = (s.center[1] + u * s.sin + v * s.cos).round() as isize;
                if (x as usize) < width && (y as usize) < height {
                    let p = page.luma(x as usize, y as usize);
                    if p > 0 {
                        lo = lo.min(p);
                        hi = hi.max(p);
                        count += 1;
                    }
                }
            }
            count >= 8 && hi > lo + 24
        });
        if textured {
            candidates.push(s);
        }
    }
    let mut accepted = vec![false; components.len()];
    accept_pairs(&mut candidates, &mut accepted);
    let mut covered = vec![0_u32; components.len()];
    for (pixel, &label) in mask.iter_mut().zip(&labels) {
        if accepted[label as usize] {
            *pixel = 255;
        } else if *pixel != 0 {
            covered[label as usize] += 1;
        }
    }
    for (i, c) in components.iter().enumerate().skip(1) {
        if c.area >= 64 && !accepted[i] && covered[i] * 2 < c.area {
            flat_network(page, height, ink, &labels, &Shape::new(i as u32, c), mask);
        }
    }
}

/// Recover hard-edged pen networks without treating their moment box as a bar.
/// Opposite bright edges distinguish an opaque stroke from soft black artwork;
/// inscribed disks stop a touching dark region from joining the whole component.
fn flat_network(
    page: &Page<'_>,
    height: usize,
    ink: &[u8],
    labels: &[u32],
    shape: &Shape,
    mask: &mut [u8],
) {
    let width = page.width;
    // A tapered oval overfills its moment box. A hollow panel traces all
    // four sides of its pixel box, even when the artwork inside is textured.
    let w = shape.max_x - shape.min_x + 1;
    let h = shape.max_y - shape.min_y + 1;
    if f64::from(shape.area) > 1.03 * shape.length * shape.thickness {
        return;
    }
    if (shape.area as usize) * 2 < w * h
        && [shape.min_y, shape.max_y].into_iter().all(|y| {
            let row = &labels[y * width + shape.min_x..][..w];
            row.iter().filter(|&&id| id == shape.label).count() * 4 >= w * 3
        })
        && [shape.min_x, shape.max_x].into_iter().all(|x| {
            (shape.min_y..=shape.max_y)
                .filter(|&y| labels[y * width + x] == shape.label)
                .count() * 4 >= h * 3
        })
    {
        return;
    }
    let (mut count, mut bright, mut texture, mut sum, mut squares) = (0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
    for y in shape.min_y.saturating_sub(1)..=(shape.max_y + 1).min(height - 1) {
        for x in shape.min_x.saturating_sub(1)..=(shape.max_x + 1).min(width - 1) {
            if ink[y * width + x] != 0 {
                continue;
            }
            let Some((dx, dy)) = [(0_isize, -1_isize), (-1, 0), (1, 0), (0, 1)]
                .into_iter().find(|&(dx, dy)| {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    (nx as usize) < width && (ny as usize) < height
                        && labels[ny as usize * width + nx as usize] == shape.label
                })
            else {
                continue;
            };
            count += 1;
            bright += u64::from(page.luma(x, y) > 60);
            // Measure artwork beyond the antialiased edge, not its grey ramp.
            let (nx, ny) = (x as isize - 3 * dx, y as isize - 3 * dy);
            if (nx as usize) < width && (ny as usize) < height {
                let value = u64::from(page.luma(nx as usize, ny as usize));
                if value > 60 {
                    texture += 1;
                    sum += value;
                    squares += value * value;
                }
            }
        }
    }
    // A black rule on flat paper is not enough; require a textured, abrupt rim.
    if count < 16 || bright * 20 < count * 11 || texture < 16
        || squares * texture < sum * sum + 24 * 24 * texture * texture
    {
        return;
    }
    let (local_width, local_height) = (w + 2, h + 2);
    let distance = component_distances(labels, width, shape);
    let directions: [_; 16] = std::array::from_fn(|i| {
        let (sin, cos) = (i as f64 * std::f64::consts::PI / 16.).sin_cos();
        (cos, sin)
    });
    let mut seeds = Vec::new();
    for y in 1..local_height - 1 {
        for x in 1..local_width - 1 {
            let squared = distance[y * local_width + x];
            if squared < 7 || !(0..3).all(|dy| {
                (0..3).all(|dx| distance[(y + dy - 1) * local_width + x + dx - 1] <= squared)
            }) {
                continue;
            }
            let radius = f64::from(squared).sqrt();
            let (px, py) = (shape.min_x + x - 1, shape.min_y + y - 1);
            let hard_edges = directions.iter().any(|&(cos, sin)| {
                [-1., 1.].into_iter().all(|side| {
                    let nx = (px as f64 + side * (radius + 1.5) * cos).round() as isize;
                    let ny = (py as f64 + side * (radius + 1.5) * sin).round() as isize;
                    (nx as usize) >= width || (ny as usize) >= height
                        || page.luma(nx as usize, ny as usize) > 60
                })
            });
            if hard_edges {
                seeds.push((px, py, radius));
            }
        }
    }
    if seeds.len() < 8 {
        return;
    }
    let radius = median(seeds.iter().map(|seed| seed.2).collect());
    if f64::from(shape.area) < 12. * radius * radius {
        return;
    }
    for (x, y, radius) in seeds {
        let reach = (radius + 1.).ceil() as usize;
        for ny in y.saturating_sub(reach)..=(y + reach).min(height - 1) {
            for nx in x.saturating_sub(reach)..=(x + reach).min(width - 1) {
                let (dx, dy) = (nx.abs_diff(x), ny.abs_diff(y));
                let index = ny * width + nx;
                if ink[index] != 0 && (dx * dx + dy * dy) as f64 <= (radius + 1.).powi(2) {
                    mask[index] = 255;
                }
            }
        }
    }
}

/// Full-resolution opaque ink. Compressed monochrome strokes need a stack
/// of three; exact fills also admit pairs and hard-edged strokes on texture.
pub(super) fn add_opaque_strokes(rgb: &[u8], width: usize, height: usize, mask: &mut [u8]) {
    let scale = (width.max(height) as f64 / REFERENCE_EXTENT).clamp(0.5, 2.0);
    let mut exact = 0usize;
    let mut ink: Vec<u8> = rgb.chunks_exact(3).map(|p| {
        exact += usize::from(p == [0; 3]);
        u8::from(p[0].max(p[1]).max(p[2]) <= 34)
    }).collect();
    if exact == 0 && !ink.contains(&1) {
        return;
    }
    let offsets = disk((2. * scale).round() as usize);
    let mut core = open(&ink, width, height, &offsets);
    let (labels, components) = label_components(&core, width, height);
    let mut accepted = vec![false; components.len()];
    let mut candidates = Vec::new();
    let mut monochrome = Vec::new();
    for (i, c) in components.iter().enumerate().skip(1) {
        if f64::from(c.area) < 80. * scale * scale {
            continue;
        }
        let s = Shape::new(i as u32, c);
        if !s.is_bar() || s.length < 18. * scale || s.length > 480. * scale
            || s.thickness < 5. * scale || s.thickness > 52. * scale
            || f64::from(s.area) < 0.96 * s.length * s.thickness
            || c.min_x == 0 || c.min_y == 0 || c.max_x + 1 == width || c.max_y + 1 == height
        {
            continue;
        }
        // Tapered brush strokes extend well beyond the rectangle predicted by
        // their second moments. Don't let them confirm a neighbouring stroke.
        let (cos, sin) = (s.cos.abs(), s.sin.abs());
        let span = (c.max_x - c.min_x).max(c.max_y - c.min_y) + 1;
        let expected = s.length * cos.max(sin) + s.thickness * cos.min(sin);
        if span as f64 > expected + (0.05 * expected).max(3.) {
            continue;
        }
        // Sample both long sides and the centre. Paper rules, dark folds and
        // gutters lack either a flat core or artwork on both sides.
        let sample = |u: f64, v: f64| {
            let x = (s.center[0] + u * s.cos - v * s.sin).round();
            let y = (s.center[1] + u * s.sin + v * s.cos).round();
            if x < 0. || y < 0. || x >= width as f64 || y >= height as f64 {
                return None;
            }
            let off = (y as usize * width + x as usize) * 3;
            Some(&rgb[off..off + 3])
        };
        let mut bright = [0; 2];
        let mut coloured = [0; 2];
        let mut toned = [0; 2];
        let mut centre = 0u32;
        for j in 0..16 {
            let u = (j as f64 - 7.5) * s.length / 18.;
            centre += sample(u, 0.).map_or(765, |p| p.iter().map(|&v| u32::from(v)).sum());
            for (side, sign) in [-1., 1.].into_iter().enumerate() {
                if let Some(p) = sample(u, sign * (s.thickness * 0.5 + 4. * scale)) {
                    let peak = p[0].max(p[1]).max(p[2]);
                    bright[side] += usize::from(peak > 60);
                    coloured[side] += usize::from(peak - p[0].min(p[1]).min(p[2]) > 18);
                    toned[side] += usize::from(peak > 60 && 255 - peak > 18);
                }
            }
        }
        if centre > 16 * 3 * 6 || bright.iter().any(|&v| v < 10) {
            continue;
        }
        let clear_ends = || [-1., 1.].into_iter().all(|sign| {
            // A thin outline may cross the centre of an otherwise clear cap.
            [-0.4, -0.2, 0., 0.2, 0.4].into_iter().filter(|v| {
                sample(sign * (s.length * 0.5 + 4. * scale), v * s.thickness)
                    .is_some_and(|p| p.iter().any(|&v| v > 60))
            }).count() >= 3
        });
        if coloured.iter().any(|&v| v < 6) {
            if toned.iter().all(|&v| v >= 6)
                && s.length >= 30. * scale && s.length >= 3. * s.thickness && clear_ends()
            {
                monochrome.push(s);
            }
            continue;
        }
        // A singleton needs stronger evidence than a pair. Do not extrapolate
        // clipped ink or flat black rules running into a panel boundary.
        accepted[i] = s.length >= 30. * scale && s.length >= 3. * s.thickness
            && bright.iter().all(|&v| v >= 14) && coloured.iter().all(|&v| v >= 13)
            && clear_ends();
        candidates.push(s);
    }
    if monochrome.len() >= MIN_STACK_BARS {
        let indices: Vec<_> = (0..monochrome.len()).collect();
        for stack in find_stacks(&monochrome, &indices, MIN_STACK_LENGTH * scale) {
            for index in stack {
                accepted[monochrome[index].label as usize] = true;
            }
        }
    }
    accept_pairs(&mut candidates, &mut accepted);
    let page = Page { rgb, width };
    if accepted.contains(&true) {
        let pixels: Vec<_> = labels.iter().enumerate()
            .filter_map(|(i, &id)| accepted[id as usize].then_some(i)).collect();
        // Recover the ink, not the enclosing rectangle or the space between bars.
        core.fill(0);
        stamp(&pixels, width, height, &offsets, &mut core, |i| ink[i] != 0);
        for (i, &v) in core.iter().enumerate() {
            if v == 0 { continue; }
            let (x, y) = (i % width, i / width);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    if page.luma(nx, ny) <= DARK_LUMA {
                        mask[ny * width + nx] = 255;
                    }
                }
            }
        }
    }
    drop(core);
    drop(labels);
    drop(components);
    if exact >= 64 {
        for (flag, p) in ink.iter_mut().zip(rgb.chunks_exact(3)) {
            *flag = u8::from(p == [0; 3]);
        }
        flat_strokes(&page, height, &ink, mask);
    }
}

fn accept_pairs(candidates: &mut [Shape], accepted: &mut [bool]) {
    // Sweep in reading order. Never compare every glyph with every other glyph.
    candidates.sort_by_key(|s| s.center[1] as usize);
    for (i, a) in candidates.iter().enumerate() {
        for b in &candidates[i + 1..] {
            if b.center[1] - a.center[1] > 12. * a.thickness + a.length {
                break;
            }
            if (0.6..=1.7).contains(&(a.thickness / b.thickness)) && side_by_side(a, b) {
                accepted[a.label as usize] = true;
                accepted[b.label as usize] = true;
            }
        }
    }
}

/// Refines per-pixel scores into a censorship-bar mask.
///
/// `rgb` is the original page (`width * height * 3` bytes) and `levels` holds
/// [`SUPPORTED`] / [`CONFIDENT`] scores for every pixel (0 elsewhere).
/// Returns `None` when the page carries no bar stack.
pub(super) fn bar_mask(
    rgb: &[u8],
    width: usize,
    height: usize,
    levels: &[u8],
) -> Option<Placement> {
    debug_assert_eq!(rgb.len(), width * height * 3);
    debug_assert_eq!(levels.len(), width * height);
    let page = Page { rgb, width };
    let window = score_window(levels, width, height)?;
    let (w, h) = (window.width, window.height);
    let area = w * h;

    // Dark pixels the model supports, and the confident seeds among them.
    let mut supported = vec![0_u8; area];
    let mut confident = Vec::new();
    for y in 0..h {
        let row = &levels[(window.top + y) * width + window.left..][..w];
        for (x, &level) in row.iter().enumerate() {
            if level < SUPPORTED || page.luma(window.left + x, window.top + y) > DARK_LUMA {
                continue;
            }
            supported[y * w + x] = 1;
            if level >= CONFIDENT {
                confident.push(y * w + x);
            }
        }
    }
    if confident.len() < MIN_CONFIDENT_PIXELS {
        return None;
    }

    // Hysteresis: keep supported ink components that hold enough seeds.
    let (ink_labels, ink_components) = label_components(&supported, w, h);
    let mut seeds = vec![0_usize; ink_components.len()];
    for &index in &confident {
        seeds[ink_labels[index] as usize] += 1;
    }
    if !seeds.iter().any(|&count| count >= MIN_CONFIDENT_PIXELS) {
        return None;
    }
    let ink: Vec<u8> = ink_labels
        .iter()
        .map(|&label| u8::from(label != 0 && seeds[label as usize] >= MIN_CONFIDENT_PIXELS))
        .collect();
    drop(ink_labels);

    let extent = width.max(height);
    let radius = opening_radius(extent);
    let core = open(&ink, w, h, &disk(radius));
    let (labels, components) = label_components(&core, w, h);
    let shapes: Vec<Shape> = components
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, component)| component.area >= MIN_COMPONENT_AREA)
        .map(|(label, component)| Shape::new(label as u32, component))
        .collect();

    let bars: Vec<usize> = (0..shapes.len())
        .filter(|&index| {
            let shape = &shapes[index];
            shape.is_bar() && f64::from(shape.area) >= MIN_SEED_FILL * shape.length * shape.thickness
        })
        .collect();
    let minimum_length = MIN_STACK_LENGTH * (extent as f64 / REFERENCE_EXTENT).clamp(0.5, 2.0);
    let stacks = find_stacks(&shapes, &bars, minimum_length);
    if stacks.is_empty() {
        return None;
    }

    let mut accepted = vec![false; components.len()];
    for stack in &stacks {
        for &index in stack {
            accepted[shapes[index].label as usize] = true;
        }
    }
    for stack in &stacks {
        attach_neighbours(&labels, w, h, &shapes, stack, &mut accepted);
    }

    // Regrow the accepted core over the ink the opening removed, then over
    // the anti-aliased rim around it.
    let core_pixels: Vec<usize> = (0..area)
        .filter(|&index| accepted[labels[index] as usize])
        .collect();
    let mut painted = vec![0_u8; area];
    stamp(
        &core_pixels,
        w,
        h,
        &disk(radius + 1),
        &mut painted,
        |target| ink[target] != 0,
    );
    let restored: Vec<usize> = (0..area).filter(|&index| painted[index] != 0).collect();
    stamp(
        &restored,
        w,
        h,
        &disk(HALO_RADIUS),
        &mut painted,
        |target| page.luma(window.left + target % w, window.top + target / w) <= HALO_LUMA,
    );
    for value in &mut painted {
        *value *= 255;
    }
    Some(Placement {
        left: window.left,
        top: window.top,
        width: w,
        pixels: painted,
    })
}

struct Page<'a> {
    rgb: &'a [u8],
    width: usize,
}

impl Page<'_> {
    /// BT.601 luma with the integer arithmetic the pipeline has always used.
    fn luma(&self, x: usize, y: usize) -> u32 {
        let offset = (y * self.width + x) * 3;
        (u32::from(self.rgb[offset]) * 299
            + u32::from(self.rgb[offset + 1]) * 587
            + u32::from(self.rgb[offset + 2]) * 114)
            / 1000
    }
}

#[derive(Clone, Copy)]
struct Window {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

/// Smallest window containing every scored pixel.
fn score_window(levels: &[u8], width: usize, height: usize) -> Option<Window> {
    debug_assert_eq!(levels.len(), width * height);
    let mut bounds: Option<(usize, usize, usize, usize)> = None;
    for (y, row) in levels.chunks_exact(width).enumerate() {
        let Some(first) = row.iter().position(|&level| level != 0) else {
            continue;
        };
        let last = row.iter().rposition(|&level| level != 0).unwrap_or(first);
        bounds = Some(match bounds {
            None => (first, y, last + 1, y + 1),
            Some((left, top, right, _)) => (left.min(first), top, right.max(last + 1), y + 1),
        });
    }
    bounds.map(|(left, top, right, bottom)| Window {
        left,
        top,
        width: right - left,
        height: bottom - top,
    })
}

fn opening_radius(extent: usize) -> usize {
    ((extent as f64 / OPENING_EXTENT).round() as usize).clamp(1, MAX_OPENING_RADIUS)
}

/// Offsets of a digital disk: `dx² + dy² <= r(r + 1)`.
fn disk(radius: usize) -> Vec<(isize, isize)> {
    let radius = radius as isize;
    let limit = radius * (radius + 1);
    let mut offsets = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= limit {
                offsets.push((dx, dy));
            }
        }
    }
    offsets
}

/// Opening by `offsets`; pixels outside the window are background.
fn open(mask: &[u8], width: usize, height: usize, offsets: &[(isize, isize)]) -> Vec<u8> {
    let mut centres = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if mask[y * width + x] == 0 {
                continue;
            }
            let fits = offsets.iter().all(|&(dx, dy)| {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                nx >= 0
                    && ny >= 0
                    && (nx as usize) < width
                    && (ny as usize) < height
                    && mask[ny as usize * width + nx as usize] != 0
            });
            if fits {
                centres.push(y * width + x);
            }
        }
    }
    let mut opened = vec![0_u8; mask.len()];
    stamp(&centres, width, height, offsets, &mut opened, |_| true);
    opened
}

/// Sets every in-window pixel within `offsets` of a source pixel that `allow`
/// accepts and that is still unset.
fn stamp(
    sources: &[usize],
    width: usize,
    height: usize,
    offsets: &[(isize, isize)],
    painted: &mut [u8],
    mut allow: impl FnMut(usize) -> bool,
) {
    for &source in sources {
        let (x, y) = ((source % width) as isize, (source / width) as isize);
        for &(dx, dy) in offsets {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || (nx as usize) >= width || (ny as usize) >= height {
                continue;
            }
            let target = ny as usize * width + nx as usize;
            if painted[target] == 0 && allow(target) {
                painted[target] = 1;
            }
        }
    }
}

#[derive(Clone)]
struct Component {
    area: u32,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    sum_x: i64,
    sum_y: i64,
    sum_xx: i64,
    sum_yy: i64,
    sum_xy: i64,
}

impl Component {
    fn new() -> Self {
        Self {
            area: 0,
            min_x: usize::MAX,
            min_y: usize::MAX,
            max_x: 0,
            max_y: 0,
            sum_x: 0,
            sum_y: 0,
            sum_xx: 0,
            sum_yy: 0,
            sum_xy: 0,
        }
    }

    fn add(&mut self, x: usize, y: usize) {
        self.area += 1;
        self.min_x = self.min_x.min(x);
        self.min_y = self.min_y.min(y);
        self.max_x = self.max_x.max(x);
        self.max_y = self.max_y.max(y);
        let (x, y) = (x as i64, y as i64);
        self.sum_x += x;
        self.sum_y += y;
        self.sum_xx += x * x;
        self.sum_yy += y * y;
        self.sum_xy += x * y;
    }
}

/// Eight-connected components; label 0 is background and component 0 a stub.
fn label_components(mask: &[u8], width: usize, height: usize) -> (Vec<u32>, Vec<Component>) {
    let mut labels = vec![0_u32; mask.len()];
    let mut components = vec![Component::new()];
    let mut pending = Vec::new();
    for start in 0..mask.len() {
        if mask[start] == 0 || labels[start] != 0 {
            continue;
        }
        let label = components.len() as u32;
        let mut component = Component::new();
        labels[start] = label;
        pending.push(start);
        while let Some(index) = pending.pop() {
            let (x, y) = (index % width, index / width);
            component.add(x, y);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let neighbour = ny * width + nx;
                    if mask[neighbour] != 0 && labels[neighbour] == 0 {
                        labels[neighbour] = label;
                        pending.push(neighbour);
                    }
                }
            }
        }
        components.push(component);
    }
    (labels, components)
}

/// A component measured as a rectangle of equal second moments.
struct Shape {
    label: u32,
    area: u32,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    center: [f64; 2],
    length: f64,
    thickness: f64,
    cos: f64,
    sin: f64,
}

impl Shape {
    fn new(label: u32, component: &Component) -> Self {
        let area = f64::from(component.area);
        let center = [component.sum_x as f64 / area, component.sum_y as f64 / area];
        let covariance_xx = component.sum_xx as f64 / area - center[0] * center[0];
        let covariance_yy = component.sum_yy as f64 / area - center[1] * center[1];
        let covariance_xy = component.sum_xy as f64 / area - center[0] * center[1];
        let trace = covariance_xx + covariance_yy;
        let spread = ((covariance_xx - covariance_yy).powi(2) + 4.0 * covariance_xy.powi(2)).sqrt();
        let major = ((trace + spread) / 2.0).max(0.0);
        let minor = ((trace - spread) / 2.0).max(0.0);
        let angle = 0.5 * (2.0 * covariance_xy).atan2(covariance_xx - covariance_yy);
        let (sin, cos) = angle.sin_cos();
        Self {
            label,
            area: component.area,
            min_x: component.min_x,
            min_y: component.min_y,
            max_x: component.max_x,
            max_y: component.max_y,
            center,
            length: (12.0 * major).sqrt(),
            thickness: (12.0 * minor).sqrt(),
            cos,
            sin,
        }
    }

    fn is_bar(&self) -> bool {
        self.thickness >= MIN_THICKNESS && self.length >= MIN_ELONGATION * self.thickness
    }
}

/// Whether two bars sit next to each other as members of one stack.
fn side_by_side(first: &Shape, second: &Shape) -> bool {
    let alignment = first.cos * second.cos + first.sin * second.sin;
    let sign = if alignment >= 0.0 { 1.0 } else { -1.0 };
    let (axis_x, axis_y) = (first.cos + sign * second.cos, first.sin + sign * second.sin);
    let norm = axis_x.hypot(axis_y);
    if norm < 1e-9 {
        return false;
    }
    let (axis_x, axis_y) = (axis_x / norm, axis_y / norm);
    let dx = second.center[0] - first.center[0];
    let dy = second.center[1] - first.center[1];
    let along = (dx * axis_x + dy * axis_y).abs();
    let across = (-dx * axis_y + dy * axis_x).abs();
    let thickness = first.thickness.max(second.thickness);
    let shorter = first.length.min(second.length);
    let tolerance = (DIVERGENCE * thickness / shorter).min(1.0).asin().clamp(
        MIN_ANGLE_TOLERANCE.to_radians(),
        MAX_ANGLE_TOLERANCE.to_radians(),
    );
    alignment.abs().min(1.0).acos() <= tolerance
        && across >= MIN_SEPARATION * thickness
        && across <= MAX_SEPARATION * thickness
        && along <= MAX_OFFSET * (first.length + second.length) / 2.0
}

/// Chains of bars linked by [`side_by_side`] that are long and numerous
/// enough to be censorship. Members are indices into `shapes`.
fn find_stacks(shapes: &[Shape], bars: &[usize], minimum_length: f64) -> Vec<Vec<usize>> {
    let mut visited = vec![false; bars.len()];
    let mut stacks = Vec::new();
    for start in 0..bars.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut members = Vec::new();
        let mut pending = vec![start];
        while let Some(current) = pending.pop() {
            members.push(bars[current]);
            for other in 0..bars.len() {
                if !visited[other] && side_by_side(&shapes[bars[current]], &shapes[bars[other]]) {
                    visited[other] = true;
                    pending.push(other);
                }
            }
        }
        let length: f64 = members.iter().map(|&index| shapes[index].length).sum();
        if members.len() >= MIN_STACK_BARS && length >= minimum_length {
            stacks.push(members);
        }
    }
    stacks
}

/// Accepts components that continue a stack: bars of comparable width close to
/// it, and bar networks (rings, ladders, caps) whose strokes match its width.
fn attach_neighbours(
    labels: &[u32],
    width: usize,
    height: usize,
    shapes: &[Shape],
    stack: &[usize],
    accepted: &mut [bool],
) {
    let members: Vec<&Shape> = stack.iter().map(|&index| &shapes[index]).collect();
    let stack_width = median(members.iter().map(|shape| shape.thickness).collect());
    let stack_length = median(members.iter().map(|shape| shape.length).collect());
    let stack_area: f64 = members.iter().map(|shape| f64::from(shape.area)).sum();
    let gap = ATTACH_GAP * stack_width;
    let reach = gap.ceil() as usize;
    let narrowest = WIDTH_BAND.0 * stack_width / 2.0;
    let widest = WIDTH_BAND.1 * stack_width / 2.0;

    let mut member = vec![false; accepted.len()];
    let mut extent = (usize::MAX, usize::MAX, 0_usize, 0_usize);
    for shape in &members {
        member[shape.label as usize] = true;
        extent = (
            extent.0.min(shape.min_x),
            extent.1.min(shape.min_y),
            extent.2.max(shape.max_x),
            extent.3.max(shape.max_y),
        );
    }

    for candidate in shapes {
        if accepted[candidate.label as usize] || box_gap(candidate, extent) > reach {
            continue;
        }
        let half_width = if candidate.is_bar() {
            if candidate.length > ATTACH_LENGTH * stack_length {
                continue;
            }
            candidate.thickness / 2.0
        } else {
            if f64::from(candidate.area) > ATTACH_AREA * stack_area {
                continue;
            }
            let (ridge, bulge) = stroke_profile(labels, width, candidate);
            if bulge > JUNCTION_BULGE * ridge {
                continue;
            }
            ridge
        };
        if half_width < narrowest || half_width > widest {
            continue;
        }
        let close = nearest_squared(labels, width, height, candidate, &member, reach)
            .is_some_and(|distance| f64::from(distance) <= gap * gap);
        if close {
            accepted[candidate.label as usize] = true;
        }
    }
}

/// Chebyshev gap between a shape's bounding box and `extent` (left, top,
/// right, bottom, inclusive).
fn box_gap(shape: &Shape, extent: (usize, usize, usize, usize)) -> usize {
    let horizontal = shape
        .min_x
        .saturating_sub(extent.2)
        .max(extent.0.saturating_sub(shape.max_x));
    let vertical = shape
        .min_y
        .saturating_sub(extent.3)
        .max(extent.1.saturating_sub(shape.max_y));
    horizontal.max(vertical)
}

/// Smallest squared distance from `candidate` to any pixel of a member
/// component, or `None` when no member pixel lies within `reach`.
fn nearest_squared(
    labels: &[u32],
    width: usize,
    height: usize,
    candidate: &Shape,
    member: &[bool],
    reach: usize,
) -> Option<u32> {
    let left = candidate.min_x.saturating_sub(reach);
    let top = candidate.min_y.saturating_sub(reach);
    let right = (candidate.max_x + reach + 1).min(width);
    let bottom = (candidate.max_y + reach + 1).min(height);
    let (region_width, region_height) = (right - left, bottom - top);
    let mut seeds = vec![0_u8; region_width * region_height];
    let mut any = false;
    for y in 0..region_height {
        let row = &labels[(top + y) * width + left..][..region_width];
        for (x, &label) in row.iter().enumerate() {
            if label != 0 && member[label as usize] {
                seeds[y * region_width + x] = 1;
                any = true;
            }
        }
    }
    if !any {
        return None;
    }
    let distance = squared_distance(&seeds, region_width, region_height);
    let mut nearest: Option<u32> = None;
    for y in 0..region_height {
        let row = &labels[(top + y) * width + left..][..region_width];
        for (x, &label) in row.iter().enumerate() {
            if label == candidate.label {
                let squared = distance[y * region_width + x];
                nearest = Some(nearest.map_or(squared, |current| current.min(squared)));
            }
        }
    }
    nearest
}

/// Padded distances to the outside of one component, not to neighbouring ink.
fn component_distances(labels: &[u32], width: usize, shape: &Shape) -> Vec<u32> {
    let inner_width = shape.max_x - shape.min_x + 1;
    let inner_height = shape.max_y - shape.min_y + 1;
    let (local_width, local_height) = (inner_width + 2, inner_height + 2);
    let mut outside = vec![1_u8; local_width * local_height];
    for y in 0..inner_height {
        let row = &labels[(shape.min_y + y) * width + shape.min_x..][..inner_width];
        for (x, &label) in row.iter().enumerate() {
            if label == shape.label {
                outside[(y + 1) * local_width + x + 1] = 0;
            }
        }
    }
    squared_distance(&outside, local_width, local_height)
}

/// Median half-width of a component's strokes and its widest inscribed radius.
fn stroke_profile(labels: &[u32], width: usize, shape: &Shape) -> (f64, f64) {
    let inner_width = shape.max_x - shape.min_x + 1;
    let inner_height = shape.max_y - shape.min_y + 1;
    let local_width = inner_width + 2;
    let distance = component_distances(labels, width, shape);
    let mut widest = 0_u32;
    let mut ridge = Vec::new();
    for y in 1..=inner_height {
        for x in 1..=inner_width {
            let index = y * local_width + x;
            let squared = distance[index];
            if squared == 0 {
                continue;
            }
            widest = widest.max(squared);
            let is_ridge = squared >= 3
                && (0..3).all(|dy| {
                    (0..3).all(|dx| distance[(y + dy - 1) * local_width + x + dx - 1] <= squared)
                });
            if is_ridge {
                ridge.push(f64::from(squared).sqrt());
            }
        }
    }
    (median(ridge), f64::from(widest).sqrt())
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) / 2.0
    }
}

const FAR: i64 = 1 << 40;

/// Exact squared Euclidean distance from every pixel to the nearest seed
/// (Felzenszwalb & Huttenlocher, 2012). Saturates when there is no seed.
fn squared_distance(seeds: &[u8], width: usize, height: usize) -> Vec<u32> {
    let mut grid: Vec<i64> = seeds
        .iter()
        .map(|&seed| if seed != 0 { 0 } else { FAR })
        .collect();
    let longest = width.max(height);
    let mut line = vec![0_i64; longest];
    let mut transformed = vec![0_i64; longest];
    let mut parabolas = vec![0_usize; longest];
    let mut boundaries = vec![0_f64; longest + 1];
    for x in 0..width {
        for (y, value) in line[..height].iter_mut().enumerate() {
            *value = grid[y * width + x];
        }
        transform_line(
            &line[..height],
            &mut transformed[..height],
            &mut parabolas,
            &mut boundaries,
        );
        for (y, &value) in transformed[..height].iter().enumerate() {
            grid[y * width + x] = value;
        }
    }
    for row in grid.chunks_exact_mut(width) {
        line[..width].copy_from_slice(row);
        transform_line(
            &line[..width],
            &mut transformed[..width],
            &mut parabolas,
            &mut boundaries,
        );
        row.copy_from_slice(&transformed[..width]);
    }
    grid.into_iter()
        .map(|distance| distance.min(i64::from(u32::MAX)) as u32)
        .collect()
}

/// One-dimensional lower envelope of parabolas rooted at `values`.
fn transform_line(
    values: &[i64],
    distances: &mut [i64],
    parabolas: &mut [usize],
    boundaries: &mut [f64],
) {
    let mut last = 0;
    parabolas[0] = 0;
    boundaries[0] = f64::NEG_INFINITY;
    boundaries[1] = f64::INFINITY;
    for q in 1..values.len() {
        let crossing = loop {
            let p = parabolas[last];
            let crossing = ((values[q] + (q * q) as i64) - (values[p] + (p * p) as i64)) as f64
                / (2 * (q - p)) as f64;
            if crossing > boundaries[last] {
                break crossing;
            }
            last -= 1;
        };
        last += 1;
        parabolas[last] = q;
        boundaries[last] = crossing;
        boundaries[last + 1] = f64::INFINITY;
    }
    last = 0;
    for (q, distance) in distances.iter_mut().enumerate() {
        while boundaries[last + 1] < q as f64 {
            last += 1;
        }
        let offset = q as i64 - parabolas[last] as i64;
        *distance = offset * offset + values[parabolas[last]];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Rod {
        cx: f64,
        cy: f64,
        length: f64,
        thickness: f64,
        degrees: f64,
    }

    fn rod(cx: f64, cy: f64, length: f64, thickness: f64, degrees: f64) -> Rod {
        Rod {
            cx,
            cy,
            length,
            thickness,
            degrees,
        }
    }

    struct Canvas {
        width: usize,
        height: usize,
        rgb: Vec<u8>,
        levels: Vec<u8>,
    }

    impl Canvas {
        fn new(width: usize, height: usize) -> Self {
            Self {
                width,
                height,
                rgb: vec![255; width * height * 3],
                levels: vec![0; width * height],
            }
        }

        fn bounds(&self, rod: Rod, margin: f64) -> (usize, usize, usize, usize) {
            let extent = (rod.length + rod.thickness) / 2.0 + margin + 2.0;
            (
                (rod.cx - extent).floor().max(0.0) as usize,
                (rod.cy - extent).floor().max(0.0) as usize,
                ((rod.cx + extent).ceil() as usize).min(self.width),
                ((rod.cy + extent).ceil() as usize).min(self.height),
            )
        }

        /// Paints an anti-aliased black bar with 4x4 supersampling.
        fn bar(&mut self, rod: Rod) {
            let (sin, cos) = rod.degrees.to_radians().sin_cos();
            let (x0, y0, x1, y1) = self.bounds(rod, 0.0);
            for y in y0..y1 {
                for x in x0..x1 {
                    let mut covered = 0_u32;
                    for sy in 0..4 {
                        for sx in 0..4 {
                            let dx = x as f64 + (f64::from(sx) + 0.5) / 4.0 - rod.cx;
                            let dy = y as f64 + (f64::from(sy) + 0.5) / 4.0 - rod.cy;
                            let along = dx * cos + dy * sin;
                            let across = -dx * sin + dy * cos;
                            if along.abs() <= rod.length / 2.0
                                && across.abs() <= rod.thickness / 2.0
                            {
                                covered += 1;
                            }
                        }
                    }
                    if covered > 0 {
                        let luma = (255.0 * (1.0 - f64::from(covered) / 16.0)).round() as u8;
                        let offset = (y * self.width + x) * 3;
                        for channel in 0..3 {
                            self.rgb[offset + channel] = self.rgb[offset + channel].min(luma);
                        }
                    }
                }
            }
        }

        fn block(&mut self, left: usize, top: usize, right: usize, bottom: usize) {
            for y in top..bottom {
                for x in left..right {
                    let offset = (y * self.width + x) * 3;
                    self.rgb[offset..offset + 3].fill(0);
                }
            }
        }

        /// Raises the score of every pixel centre inside the grown rod.
        fn score(&mut self, rod: Rod, level: u8, margin: f64) {
            let (sin, cos) = rod.degrees.to_radians().sin_cos();
            let (x0, y0, x1, y1) = self.bounds(rod, margin);
            for y in y0..y1 {
                for x in x0..x1 {
                    let dx = x as f64 + 0.5 - rod.cx;
                    let dy = y as f64 + 0.5 - rod.cy;
                    let along = dx * cos + dy * sin;
                    let across = -dx * sin + dy * cos;
                    if along.abs() <= rod.length / 2.0 + margin
                        && across.abs() <= rod.thickness / 2.0 + margin
                    {
                        let index = y * self.width + x;
                        self.levels[index] = self.levels[index].max(level);
                    }
                }
            }
        }

        /// A bar plus the blurry, centre-weighted scores the checkpoint gives it.
        fn predicted_bar(&mut self, rod: Rod) {
            self.bar(rod);
            self.score(
                Rod {
                    length: rod.length * 0.8,
                    ..rod
                },
                CONFIDENT,
                2.0,
            );
            self.score(rod, SUPPORTED, 6.0);
        }

        fn mask(&self) -> Vec<u8> {
            let mut page = vec![0_u8; self.width * self.height];
            if let Some(placement) = bar_mask(&self.rgb, self.width, self.height, &self.levels) {
                placement.merge_into(&mut page, self.width);
            }
            page
        }

        fn set(&self, mask: &[u8], x: usize, y: usize) -> bool {
            mask[y * self.width + x] != 0
        }
    }

    fn stack_of(canvas: &mut Canvas, count: usize, length: f64, thickness: f64, pitch: f64) {
        for index in 0..count {
            canvas.predicted_bar(rod(
                canvas.width as f64 / 2.0,
                60.0 + index as f64 * pitch,
                length,
                thickness,
                0.0,
            ));
        }
    }

    #[test]
    fn squared_distance_matches_exhaustive_search() {
        let (width, height) = (23, 17);
        let seeds: Vec<u8> = (0..width * height)
            .map(|index| u8::from((index * 7 + index / 5) % 31 == 0))
            .collect();
        let distance = squared_distance(&seeds, width, height);
        for y in 0..height {
            for x in 0..width {
                let expected = (0..height)
                    .flat_map(|sy| (0..width).map(move |sx| (sx, sy)))
                    .filter(|&(sx, sy)| seeds[sy * width + sx] != 0)
                    .map(|(sx, sy)| {
                        let (dx, dy) = (x.abs_diff(sx), y.abs_diff(sy));
                        (dx * dx + dy * dy) as u32
                    })
                    .min()
                    .expect("the pattern has seeds");
                assert_eq!(distance[y * width + x], expected, "at ({x}, {y})");
            }
        }
        assert!(
            squared_distance(&vec![0; 12], 4, 3)
                .iter()
                .all(|&value| value >= u32::MAX / 2)
        );
    }

    #[test]
    fn support_threshold_tracks_the_confident_threshold() {
        assert_eq!(support_threshold(0.6), 0.3);
        assert_eq!(support_threshold(0.5), 0.25);
        assert_eq!(support_threshold(0.3), 0.2);
        assert_eq!(support_threshold(0.1), 0.1);
        assert_eq!(support_threshold(0.0), 0.0);
    }

    #[test]
    fn rotated_anti_aliased_stack_is_retained_with_its_rim() {
        let mut canvas = Canvas::new(1400, 420);
        let (sin, cos) = 25_f64.to_radians().sin_cos();
        let centers: Vec<(f64, f64)> = (0..5)
            .map(|index| {
                let offset = (index as f64 - 2.0) * 38.0;
                (700.0 - offset * sin, 210.0 + offset * cos)
            })
            .collect();
        for &(cx, cy) in &centers {
            canvas.predicted_bar(rod(cx, cy, 120.0, 14.0, 25.0));
        }
        let mask = canvas.mask();

        for &(cx, cy) in &centers {
            assert!(canvas.set(&mask, cx.round() as usize, cy.round() as usize));
        }
        assert!(!canvas.set(&mask, 5, 5));
        // Between two bars: a 24 px gap is far from every rim.
        assert!(!canvas.set(
            &mask,
            (700.0 - 19.0 * sin) as usize,
            (210.0 + 19.0 * cos) as usize
        ));
        // Anti-aliased edge pixels (luma 81..=128) are covered, light ones are not.
        for y in 0..canvas.height {
            for x in 0..canvas.width {
                let luma = canvas.rgb[(y * canvas.width + x) * 3];
                if luma > 80 && luma <= 128 {
                    assert!(canvas.set(&mask, x, y), "rim pixel ({x}, {y}) luma {luma}");
                }
                if luma > 200 {
                    assert!(
                        !canvas.set(&mask, x, y),
                        "light pixel ({x}, {y}) luma {luma}"
                    );
                }
            }
        }
    }

    #[test]
    fn fan_with_wide_angle_steps_is_one_stack() {
        let mut canvas = Canvas::new(520, 520);
        let bars: Vec<(f64, f64)> = (0..7)
            .map(|index| {
                let phi = (200.0 + index as f64 * 12.0).to_radians();
                (260.0 + 150.0 * phi.cos(), 260.0 + 150.0 * phi.sin())
            })
            .collect();
        for (index, &(cx, cy)) in bars.iter().enumerate() {
            canvas.predicted_bar(rod(cx, cy, 100.0, 13.0, 8.0 + index as f64 * 17.0));
        }
        let mask = canvas.mask();
        for &(cx, cy) in &bars {
            assert!(canvas.set(&mask, cx.round() as usize, cy.round() as usize));
        }
        assert!(!canvas.set(&mask, 5, 5));
    }

    #[test]
    fn rings_and_ladders_join_the_stack_they_touch() {
        let mut canvas = Canvas::new(520, 600);
        stack_of(&mut canvas, 4, 160.0, 18.0, 44.0);
        let corners = [
            (160.0, 270.0),
            (360.0, 270.0),
            (400.0, 360.0),
            (360.0, 450.0),
            (160.0, 450.0),
            (120.0, 360.0),
        ];
        for index in 0..corners.len() {
            let (x0, y0) = corners[index];
            let (x1, y1) = corners[(index + 1) % corners.len()];
            canvas.predicted_bar(rod(
                (x0 + x1) / 2.0,
                (y0 + y1) / 2.0,
                (x1 - x0).hypot(y1 - y0),
                22.0,
                (y1 - y0).atan2(x1 - x0).to_degrees(),
            ));
        }
        canvas.predicted_bar(rod(260.0, 360.0, 260.0, 20.0, 0.0));
        let mask = canvas.mask();

        for (x, y) in [
            (260, 60),
            (260, 192),
            (260, 270),
            (400, 360),
            (260, 360),
            (122, 360),
        ] {
            assert!(canvas.set(&mask, x, y), "({x}, {y})");
        }
        assert!(!canvas.set(&mask, 260, 315), "the ring's hole stays open");
        assert!(!canvas.set(&mask, 5, 590));
    }

    #[test]
    fn a_ring_without_a_stack_is_not_a_bar_network() {
        let mut canvas = Canvas::new(520, 400);
        let corners = [
            (160.0, 100.0),
            (360.0, 100.0),
            (360.0, 300.0),
            (160.0, 300.0),
        ];
        for index in 0..corners.len() {
            let (x0, y0) = corners[index];
            let (x1, y1) = corners[(index + 1) % corners.len()];
            canvas.predicted_bar(rod(
                (x0 + x1) / 2.0,
                (y0 + y1) / 2.0,
                (x1 - x0).hypot(y1 - y0) + 22.0,
                22.0,
                (y1 - y0).atan2(x1 - x0).to_degrees(),
            ));
        }
        assert!(canvas.mask().iter().all(|&value| value == 0));
    }

    #[test]
    fn weakly_scored_bar_ends_grow_from_confident_centres() {
        let mut canvas = Canvas::new(420, 300);
        for index in 0..4 {
            let bar = rod(210.0, 60.0 + index as f64 * 50.0, 220.0, 16.0, 0.0);
            canvas.bar(bar);
            canvas.score(
                Rod {
                    length: 66.0,
                    ..bar
                },
                CONFIDENT,
                2.0,
            );
            canvas.score(bar, SUPPORTED, 6.0);
        }
        let mask = canvas.mask();
        for index in 0..4 {
            let y = 60 + index * 50;
            assert!(canvas.set(&mask, 104, y), "left end of bar {index}");
            assert!(canvas.set(&mask, 210, y), "centre of bar {index}");
            assert!(canvas.set(&mask, 316, y), "right end of bar {index}");
        }

        // Without weak support the confident centres alone stay as scored.
        let mut canvas = Canvas::new(420, 300);
        for index in 0..4 {
            let bar = rod(210.0, 60.0 + index as f64 * 50.0, 220.0, 16.0, 0.0);
            canvas.bar(bar);
            canvas.score(
                Rod {
                    length: 66.0,
                    ..bar
                },
                CONFIDENT,
                2.0,
            );
        }
        let mask = canvas.mask();
        assert!(canvas.set(&mask, 210, 60));
        assert!(!canvas.set(&mask, 104, 60));
    }

    #[test]
    fn thin_strokes_crossing_a_stack_neither_join_bars_nor_enter_the_mask() {
        // A 1400 px page opens with a radius of two, which removes 2 px hair.
        let mut canvas = Canvas::new(1400, 320);
        for index in 0..3 {
            canvas.predicted_bar(rod(300.0, 80.0 + index as f64 * 60.0, 220.0, 18.0, 0.0));
        }
        canvas.block(299, 30, 301, 250);
        canvas.score(rod(300.0, 140.0, 220.0, 2.0, 90.0), SUPPORTED, 3.0);
        let mask = canvas.mask();
        for y in [80, 140, 200] {
            assert!(canvas.set(&mask, 200, y));
        }
        for y in [40, 110, 170, 240] {
            assert!(!canvas.set(&mask, 300, y), "stroke at y={y}");
        }
    }

    #[test]
    fn opaque_pair_and_isolated_strip_preserve_gaps_and_ignore_paper_rules() {
        let mut canvas = Canvas::new(900, 600);
        for row in canvas.rgb.chunks_exact_mut(900 * 3).take(350) {
            for p in row.chunks_exact_mut(3) {
                p.copy_from_slice(&[172, 119, 90]);
            }
        }
        for y in [70, 91, 410, 431, 452] {
            canvas.block(50, y, 108, y + 8);
        }
        canvas.bar(rod(350., 150., 65., 10., 28.));
        canvas.block(0, 230, 160, 240);
        canvas.block(470, 200, 520, 208);
        canvas.block(450, 203, 560, 204);
        for y in [100, 136] {
            for dx in -80_i32..=80 {
                let half = (9. * (1. - (dx as f64 / 80.).powi(2)).sqrt()).round() as usize;
                let x = (700 + dx) as usize;
                canvas.block(x, y - half, x + 1, y + half + 1);
            }
        }
        let mut mask = vec![0; 900 * 600];
        add_opaque_strokes(&canvas.rgb, 900, 600, &mut mask);
        for (x, y) in [(70, 73), (69, 96), (350, 150), (495, 204)] {
            assert_eq!(mask[y * 900 + x], 255);
        }
        for (x, y) in [(70, 83), (70, 415), (80, 235), (455, 203), (700, 100), (700, 136)] {
            assert_eq!(mask[y * 900 + x], 0);
        }
    }

    #[test]
    fn flat_pair_separates_from_near_black_ink_without_painting_the_gap() {
        let mut canvas = Canvas::new(192, 120);
        for (i, p) in canvas.rgb.chunks_exact_mut(3).enumerate() {
            p.fill(if i % 192 % 11 < 3 { 12 } else { 216 });
        }
        for y in [28, 54] {
            canvas.block(36, y, 156, y + 12);
        }
        let mut mask = vec![0; 192 * 120];
        add_opaque_strokes(&canvas.rgb, 192, 120, &mut mask);
        for y in [30, 59] {
            assert_eq!(mask[y * 192 + 80], 255);
        }
        assert_eq!(mask[45 * 192 + 88], 0);
        assert!(mask.iter().zip(canvas.rgb.chunks_exact(3)).all(|(&m, p)| m == 0 || p[0] == 0));
    }

    #[test]
    fn tiny_opaque_network_and_clipped_stroke_do_not_need_a_parallel_stack() {
        let mut canvas = Canvas::new(120, 100);
        for (i, p) in canvas.rgb.chunks_exact_mut(3).enumerate() {
            p.fill(if (i % 120 + i / 120 * 7) % 13 < 5 { 95 } else { 235 });
        }
        canvas.block(17, 22, 44, 28);
        canvas.block(27, 12, 33, 39);
        canvas.bar(rod(75., 22., 35., 8., 15.));
        canvas.bar(rod(105., 70., 80., 12., -30.));
        let mut mask = vec![0; 120 * 100];
        add_opaque_strokes(&canvas.rgb, 120, 100, &mut mask);
        for (x, y) in [(27, 25), (20, 25), (75, 22), (100, 73), (117, 63)] {
            assert_eq!(mask[y * 120 + x], 255, "opaque ink at ({x}, {y})");
        }
        assert_eq!(mask[50 * 120 + 60], 0);
        assert!(mask.iter().zip(canvas.rgb.chunks_exact(3)).all(|(&m, p)| m == 0 || p[0] == 0));
    }

    #[test]
    fn textured_paper_does_not_turn_frames_or_tapered_ovals_into_strokes() {
        let mut canvas = Canvas::new(280, 160);
        for (i, p) in canvas.rgb.chunks_exact_mut(3).enumerate() {
            p.fill(if (i % 280 + i / 280 * 7) % 13 < 5 { 95 } else { 235 });
        }
        for y in [20, 60] {
            canvas.block(40, y, 241, y + 6);
        }
        for x in [40, 235] {
            canvas.block(x, 20, x + 6, 66);
        }
        for dx in -46_i32..=46 {
            let half = (5. * (1. - (dx as f64 / 46.).powi(2)).sqrt()).round() as usize;
            let x = (140 + dx) as usize;
            canvas.block(x, 110 - half, x + 1, 111 + half);
        }
        let mut mask = vec![0; 280 * 160];
        add_opaque_strokes(&canvas.rgb, 280, 160, &mut mask);
        assert!(mask.iter().all(|&pixel| pixel == 0));
    }

    #[test]
    fn flat_network_requires_a_hard_textured_rim_and_ignores_touching_soft_ink() {
        let mut canvas = Canvas::new(180, 130);
        for (i, p) in canvas.rgb.chunks_exact_mut(3).enumerate() {
            p.fill(if (i % 180 + i / 180 * 7) % 13 < 5 { 95 } else { 235 });
        }
        // A broad soft-edged black region touches a narrower opaque crossing.
        for y in 25..60 {
            for x in 15..60 {
                let edge = (x - 15).min(59 - x).min((y - 25).min(59 - y));
                let value = if edge < 3 { 12 } else { 0 };
                canvas.rgb[(y * 180 + x) * 3..][..3].fill(value);
            }
        }
        canvas.block(55, 40, 145, 50);
        canvas.block(110, 30, 120, 80);
        let mut mask = vec![0; 180 * 130];
        add_opaque_strokes(&canvas.rgb, 180, 130, &mut mask);
        assert_eq!(mask[45 * 180 + 100], 255);
        assert_eq!(mask[35 * 180 + 115], 255);
        assert_eq!(mask[50 * 180 + 35], 0, "soft black fill must not flood in");

        // The same exact network on untextured paper has no overlay evidence.
        let mut plain = Canvas::new(60, 60);
        plain.block(10, 25, 50, 31);
        plain.block(25, 10, 31, 50);
        let mut mask = vec![0; 60 * 60];
        add_opaque_strokes(&plain.rgb, 60, 60, &mut mask);
        assert!(mask.iter().all(|&pixel| pixel == 0));
    }

    #[test]
    fn monochrome_opaque_stacks_need_three_strips_and_preserve_the_gaps() {
        for degrees in [0_f64, 23.] {
            for count in [2, 3] {
                let mut canvas = Canvas::new(400, 620);
                canvas.rgb.fill(235);
                let (sin, cos) = degrees.to_radians().sin_cos();
                for index in 0..count {
                    let offset = (index as f64 - 1.) * 32.;
                    canvas.bar(rod(200. - offset * sin, 180. + offset * cos, 92., 10., degrees));
                }
                // A separate outlined drawing must not join the stack.
                for (left, top, right, bottom) in [
                    (25, 400, 75, 402), (25, 430, 75, 432),
                    (25, 400, 27, 432), (73, 400, 75, 432),
                ] {
                    canvas.block(left, top, right, bottom);
                }
                let mut mask = vec![0; 400 * 620];
                add_opaque_strokes(&canvas.rgb, 400, 620, &mut mask);
                for index in 0..count {
                    let offset = (index as f64 - 1.) * 32.;
                    let x = (200. - offset * sin).round() as usize;
                    let y = (180. + offset * cos).round() as usize;
                    assert_eq!(mask[y * 400 + x], if count == 3 { 255 } else { 0 });
                }
                for (rgb, &value) in canvas.rgb.chunks_exact(3).zip(&mask) {
                    if rgb[0] > 80 {
                        assert_eq!(value, 0, "light pixels and inter-strip gaps stay untouched");
                    }
                }
                assert_eq!(mask[400 * 400 + 40], 0, "drawing");
            }
        }
    }

    #[test]
    fn borders_frames_and_blocks_are_not_censorship() {
        // One long diagonal gutter plus a heavy rectangular frame.
        let mut canvas = Canvas::new(600, 600);
        canvas.predicted_bar(rod(300.0, 300.0, 420.0, 14.0, 40.0));
        for (cx, cy, length, degrees) in [
            (300.0, 66.0, 480.0, 0.0),
            (300.0, 534.0, 480.0, 0.0),
            (66.0, 300.0, 480.0, 90.0),
            (534.0, 300.0, 480.0, 90.0),
        ] {
            canvas.predicted_bar(rod(cx, cy, length, 12.0, degrees));
        }
        assert!(canvas.mask().iter().all(|&value| value == 0));

        // A solid black block is not a bar however confidently it scores.
        let mut canvas = Canvas::new(300, 300);
        canvas.block(90, 90, 210, 210);
        canvas.score(rod(150.0, 150.0, 130.0, 130.0, 0.0), CONFIDENT, 2.0);
        canvas.score(rod(150.0, 150.0, 130.0, 130.0, 0.0), SUPPORTED, 6.0);
        assert!(canvas.mask().iter().all(|&value| value == 0));

        // Two bars, or three far apart, are neither stacks.
        let mut canvas = Canvas::new(420, 300);
        stack_of(&mut canvas, 2, 200.0, 16.0, 50.0);
        assert!(canvas.mask().iter().all(|&value| value == 0));
        let mut canvas = Canvas::new(420, 800);
        stack_of(&mut canvas, 3, 200.0, 16.0, 220.0);
        assert!(canvas.mask().iter().all(|&value| value == 0));
    }

    #[test]
    fn parallel_forked_ink_does_not_seed_a_stack() {
        let mut canvas = Canvas::new(420, 300);
        for top in [50, 110, 170] {
            canvas.block(100, top, 300, top + 8);
            canvas.block(100, top + 18, 300, top + 26);
            canvas.block(100, top, 115, top + 26);
        }
        canvas.levels.fill(CONFIDENT);
        assert!(canvas.mask().iter().all(|&value| value == 0));
    }

    #[test]
    fn collinear_fragments_of_one_border_are_not_a_stack() {
        // Four pieces of a single 58 degree gutter (a page the previous
        // "parallel and near" rule masked as a bar group).
        let mut canvas = Canvas::new(900, 900);
        let (sin, cos) = 58_f64.to_radians().sin_cos();
        for (offset, length) in [
            (-340.0, 230.0),
            (-120.0, 212.0),
            (100.0, 161.0),
            (250.0, 137.0),
        ] {
            canvas.predicted_bar(rod(
                450.0 + offset * cos,
                450.0 + offset * sin,
                length,
                14.0,
                58.0,
            ));
        }
        assert!(canvas.mask().iter().all(|&value| value == 0));
    }

    #[test]
    fn unsupported_or_barely_scored_ink_is_ignored() {
        let mut canvas = Canvas::new(420, 300);
        for index in 0..4 {
            canvas.bar(rod(210.0, 60.0 + index as f64 * 50.0, 220.0, 16.0, 0.0));
        }
        assert!(canvas.mask().iter().all(|&value| value == 0));

        for index in 0..4 {
            canvas.score(
                rod(210.0, 60.0 + index as f64 * 50.0, 220.0, 16.0, 0.0),
                SUPPORTED,
                6.0,
            );
        }
        assert!(
            canvas.mask().iter().all(|&value| value == 0),
            "weak support alone"
        );

        // Thin parallel lines never survive the opening.
        let mut canvas = Canvas::new(300, 300);
        for index in 0..5 {
            canvas.predicted_bar(rod(150.0, 80.0 + index as f64 * 10.0, 160.0, 2.0, 0.0));
        }
        assert!(canvas.mask().iter().all(|&value| value == 0));
    }

    #[test]
    fn page_size_scales_the_required_stack_length() {
        // Three 40 px bars total 120 px: a 640 px page asks for 64 px of bar,
        // a 3600 px page for 256 px. Bars stay wider than the opening disk.
        let mut small = Canvas::new(640, 200);
        stack_of(&mut small, 3, 40.0, 12.0, 36.0);
        assert!(small.set(&small.mask(), 320, 60));

        let mut large = Canvas::new(3600, 200);
        stack_of(&mut large, 3, 40.0, 12.0, 36.0);
        assert!(large.mask().iter().all(|&value| value == 0));
    }

    #[test]
    fn placement_merge_keeps_the_larger_value() {
        let placement = Placement {
            left: 1,
            top: 1,
            width: 2,
            pixels: vec![255, 0, 0, 255],
        };
        let mut page = vec![0_u8; 16];
        page[5] = 7;
        page[6] = 7;
        placement.merge_into(&mut page, 4);
        assert_eq!(page[5], 255);
        assert_eq!(page[6], 7);
        assert_eq!(page[9], 0);
        assert_eq!(page[10], 255);
        assert_eq!(page[0], 0);
    }
}
