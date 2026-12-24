//! Automatic censorship-mask detection for manga inpainting.
//!
//! Bar segmentation uses Er0mangaSeg's Apache-2.0 ConvNeXt-T checkpoint on the
//! original page. Inverting the page makes white backgrounds look like dark
//! censorship and creates false-positive masks. The checkpoint's scores become
//! a mask through [`bars`], which is Koharu's own geometry rather than part of
//! the ported network.
//! Mosaic detection ports the feature-map and period heuristics from
//! `comfyui-fast-mosaic-detector` (MIT, Takahiro Yano). Koharu adds one check
//! of its own: a lattice vertex must sit among flat tiles at full resolution,
//! which keeps halftone dot screens from passing for mosaics.
//! Paper-white stroke stacks use the separate, conservative geometry in
//! [`white_bars`]; the checkpoint itself is never run on an inverted page.

use std::{borrow::Cow, path::Path};

use anyhow::{Context as _, Result, anyhow, ensure};
use image::{DynamicImage, GrayImage, Luma, RgbImage, imageops::FilterType};
use imageproc::region_labelling::{Connectivity, connected_components};
use koharu_torch::{CModule, Device, Kind, Tensor, no_grad};

pub mod bars;
mod dark_bars;
mod white_bars;

pub const MODEL_REVISION: &str = "2f1d5210459c751ed716b4887be906dffbb4f034";
const MODEL_SIZE: u32 = 1024;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];

/// The individual detector outputs, kept apart so the UI and the agent can
/// tell a mosaic from a bar and choose prompts and settings per region kind.
#[derive(Debug, Clone)]
pub struct DetectionLayers {
    /// Union of every detector, byte mask 0/255.
    pub mask: GrayImage,
    /// Er0mangaSeg black-bar geometry, if the model ran.
    pub model: Option<GrayImage>,
    /// Pixel-mosaic detector.
    pub mosaic: Option<GrayImage>,
    /// Paper-white stroke detector.
    pub white: GrayImage,
    /// Stacked translucent dark bar heuristic.
    pub dark: GrayImage,
}

#[derive(Debug)]
pub struct Er0mangaSeg {
    model: CModule,
    device: Device,
    mean: Tensor,
    std: Tensor,
}

impl Er0mangaSeg {
    /// Loads the TorchScript checkpoint from an explicit path on `device`.
    /// `device` is usually `Device::Cuda(0)` or `Device::Cpu`.
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let path = path.as_ref();
        ensure!(
            path.is_file(),
            "Er0mangaSeg model is not installed at {}; run scripts/export_eromangaseg.py",
            path.display()
        );
        let mut model = CModule::load_on_device(path, device)
            .with_context(|| format!("failed to load Er0mangaSeg model from {}", path.display()))?;
        model.f_set_eval()?;
        let statistic =
            |values: &[f32; 3]| Tensor::from_slice(values).view([3, 1, 1]).to_device(device);
        Ok(Self {
            model,
            device,
            mean: statistic(&MEAN),
            std: statistic(&STD),
        })
    }

    pub fn detect(
        &self,
        image: &DynamicImage,
        threshold: f32,
        detect_mosaic: bool,
    ) -> Result<GrayImage> {
        Ok(self.detect_layers(image, threshold, detect_mosaic)?.mask)
    }

    /// Runs the model and the host heuristics in parallel and keeps each
    /// detector's mask separate as well as the combined union.
    pub fn detect_layers(
        &self,
        image: &DynamicImage,
        threshold: f32,
        detect_mosaic: bool,
    ) -> Result<DetectionLayers> {
        ensure!(
            threshold.is_finite() && (0.0..=1.0).contains(&threshold),
            "censor detection threshold must be between zero and one"
        );
        run_detectors(image, detect_mosaic, |rgb| {
            let levels = self.score_levels(rgb, threshold)?;
            Ok(bars::bar_mask(
                rgb.as_raw(),
                rgb.width() as usize,
                rgb.height() as usize,
                &levels,
            ))
        })
    }

    /// Scores every page pixel with the checkpoint: 0 below the weak
    /// threshold, [`bars::SUPPORTED`] above it, [`bars::CONFIDENT`] above
    /// `threshold`. Thresholding stays on the accelerator so only one byte per
    /// pixel crosses to the host.
    fn score_levels(&self, rgb: &RgbImage, threshold: f32) -> Result<Vec<u8>> {
        let (width, height) = rgb.dimensions();
        let resized = resize_page(rgb);
        let (resized_width, resized_height) = resized.dimensions();
        let input = self.model_input(&resized);

        let probability = no_grad(|| -> Result<Tensor> {
            let logits = self.model.forward_ts(&[input])?;
            let shape = logits.size();
            ensure!(
                shape.len() == 4 && shape[0] == 1 && shape[1] == 2,
                "unexpected Er0mangaSeg output shape {shape:?}"
            );
            let probability = logits.softmax(1, Kind::Float).select(1, 1);
            let probability = probability
                .unsqueeze(1)
                .upsample_bilinear2d(
                    [i64::from(MODEL_SIZE), i64::from(MODEL_SIZE)],
                    false,
                    None::<f64>,
                    None::<f64>,
                )
                .squeeze_dim(1);
            Ok(probability.squeeze_dim(0))
        })?;
        let probability = probability
            .narrow(0, 0, i64::from(resized_height))
            .narrow(1, 0, i64::from(resized_width))
            .unsqueeze(0)
            .unsqueeze(0)
            .upsample_bilinear2d(
                [i64::from(height), i64::from(width)],
                false,
                None::<f64>,
                None::<f64>,
            )
            .squeeze();
        let supported = bars::support_threshold(threshold);
        let levels = probability.ge(f64::from(supported)).to_kind(Kind::Uint8)
            + probability.ge(f64::from(threshold)).to_kind(Kind::Uint8);
        let levels = Vec::<u8>::try_from(&levels.to_device(Device::Cpu).view([-1]))?;
        ensure!(
            levels.len() == width as usize * height as usize,
            "Er0mangaSeg returned an invalid mask length"
        );
        Ok(levels)
    }

    /// Normalizes on the accelerator and pads to the checkpoint's square
    /// input. Zero padding after normalization is the mean colour, as in the
    /// upstream test pipeline.
    fn model_input(&self, resized: &RgbImage) -> Tensor {
        let (width, height) = resized.dimensions();
        let pixels = Tensor::from_slice(resized.as_raw())
            .view([i64::from(height), i64::from(width), 3])
            .to_device(self.device)
            .permute([2, 0, 1])
            .to_kind(Kind::Float);
        let normalized = (pixels - &self.mean) / &self.std;
        if width == MODEL_SIZE && height == MODEL_SIZE {
            normalized.unsqueeze(0).contiguous()
        } else {
            normalized
                .constant_pad_nd([
                    0,
                    i64::from(MODEL_SIZE - width),
                    0,
                    i64::from(MODEL_SIZE - height),
                ])
                .unsqueeze(0)
                .contiguous()
        }
    }
}

fn resize_page(rgb: &RgbImage) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let scale = f64::from(MODEL_SIZE) / f64::from(w.max(h));
    let side = |n| (f64::from(n) * scale).round().max(1.) as u32;
    image::imageops::resize(rgb, side(w), side(h), FilterType::Triangle)
}

// Match Torch's align_corners=false after cropping away the normalized padding.
fn page_levels(prob: &[f32], resized: (u32, u32), page: (u32, u32), threshold: f32) -> Vec<u8> {
    let axis = |i: u32, src: u32, dst: u32| {
        let p = ((i as f32 + 0.5) * (src as f32 / dst as f32) - 0.5).clamp(0., (src - 1) as f32);
        (p as usize, (p as usize + 1).min(src as usize - 1), p.fract())
    };
    let cols: Vec<_> = (0..page.0).map(|x| axis(x, resized.0, page.0)).collect();
    let mut levels = Vec::with_capacity(page.0 as usize * page.1 as usize);
    let supported = bars::support_threshold(threshold);
    for y in 0..page.1 {
        let (a, b, fy) = axis(y, resized.1, page.1);
        for &(l, r, fx) in &cols {
            let at = |row: usize| {
                let base = row * MODEL_SIZE as usize;
                prob[base + l] * (1. - fx) + prob[base + r] * fx
            };
            let value = at(a) * (1. - fy) + at(b) * fy;
            levels.push(u8::from(value >= supported) + u8::from(value >= threshold));
        }
    }
    levels
}

/// Verify a user-supplied detector before switching away from a working configuration.
pub fn check_onnx(path: &Path) -> Result<()> {
    let mut session = crate::onnx::Model::load(path, "cpu")?;
    detect_onnx(&mut session, &DynamicImage::new_rgb8(64, 64), 0.5, false)?;
    Ok(())
}

pub(crate) fn detect_onnx(
    session: &mut crate::onnx::Model,
    image: &DynamicImage,
    threshold: f32,
    detect_mosaic: bool,
) -> Result<DetectionLayers> {
    ensure!((0.0..=1.0).contains(&threshold), "detection threshold must be between zero and one");
    run_detectors(image, detect_mosaic, |rgb| {
        let resized = resize_page(rgb);
        let side = MODEL_SIZE as usize;
        let mut data = vec![0f32; 3 * side * side];
        for (x, y, p) in resized.enumerate_pixels() {
            for c in 0..3 {
                data[(c * side + y as usize) * side + x as usize] = (f32::from(p[c]) - MEAN[c]) / STD[c];
            }
        }
        let input = ort::value::Tensor::from_array(([1, 3, side, side], data))?;
        let output = session.run(&ort::inputs![input])?;
        let (shape, prob) = output.try_extract_tensor::<f32>()?;
        ensure!(**shape == [1, 1, 1024, 1024] && prob.iter().all(|v| (0.0..=1.0).contains(v)),
            "invalid Er0mangaSeg probability map: {shape:?}");
        let levels = page_levels(prob, resized.dimensions(), rgb.dimensions(), threshold);
        Ok(bars::bar_mask(rgb.as_raw(), rgb.width() as usize, rgb.height() as usize, &levels))
    })
}

/// Runs the built-in mosaic, white and dark stroke detectors without a neural model.
pub fn detect_without_model(
    image: &DynamicImage,
    detect_mosaic: bool,
) -> Result<DetectionLayers> {
    run_detectors(image, detect_mosaic, |_| Ok(None))
}

/// The optional model runs on the calling thread, concurrently with CPU layers.
fn run_detectors(
    image: &DynamicImage,
    detect_mosaic: bool,
    score: impl FnOnce(&RgbImage) -> Result<Option<bars::Placement>>,
) -> Result<DetectionLayers> {
    let rgb = match image {
        DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(rgb),
        other => Cow::Owned(other.to_rgb8()),
    };
    let (width, height) = rgb.dimensions();
    ensure!(
        width > 0 && height > 0,
        "cannot detect censorship in an empty image"
    );
    let (placement, mosaic, white, dark) = std::thread::scope(|scope| {
        let mosaic = detect_mosaic.then(|| scope.spawn(|| detect_mosaic_mask(&rgb)));
        let white = scope.spawn(|| white_bars::white_bar_mask(&rgb));
        let dark = scope.spawn(|| {
            let mut mask = dark_bars::dark_bar_mask(&rgb);
            bars::add_opaque_strokes(rgb.as_raw(), width as usize, height as usize, &mut mask);
            if let Some(stack) = bars::solid_stack(rgb.as_raw(), width as usize, height as usize) {
                stack.merge_into(mask.as_mut(), width as usize);
            }
            mask
        });
        (
            score(&rgb),
            mosaic.map(|handle| handle.join()),
            white.join(),
            dark.join(),
        )
    });
    let mosaic = mosaic
        .map(|handle| handle.map_err(|_| anyhow!("mosaic detection panicked")))
        .transpose()?;
    let white = white.map_err(|_| anyhow!("white-stroke detection panicked"))?;
    let dark = dark.map_err(|_| anyhow!("dark-bar detection panicked"))?;
    let model = placement?.map(|placement| {
        let mut layer = GrayImage::new(width, height);
        placement.merge_into(&mut layer, width as usize);
        layer
    });
    let mut mask = white.clone();
    for layer in [Some(&dark), mosaic.as_ref(), model.as_ref()].into_iter().flatten() {
        for (target, &value) in mask.iter_mut().zip(layer.as_raw()) {
            *target = (*target).max(value);
        }
    }
    Ok(DetectionLayers {
        mask,
        model,
        mosaic,
        white,
        dark,
    })
}

#[derive(Clone, Copy)]
struct MosaicConfig {
    hue_low: f32,
    hue_high: f32,
    saturation_threshold: f32,
    gradient_threshold: f32,
    ratio_threshold: f32,
    length_min: usize,
    band_height: usize,
    band_half_width: usize,
    /// Side of the window that must be flat for a pixel to count as tile interior.
    flat_window: usize,
    /// Largest per-channel spread inside that window; lossy sources wander by a few levels.
    flat_tolerance: u8,
    /// Radius around a lattice vertex over which tile interior is counted.
    flat_radius: usize,
    /// Smallest share of tile interior around a vertex.
    flat_fraction: f32,
}

impl Default for MosaicConfig {
    fn default() -> Self {
        Self {
            hue_low: 35.0,
            hue_high: 160.0,
            saturation_threshold: 25.0,
            gradient_threshold: 2.5,
            ratio_threshold: 2.74,
            length_min: 4,
            band_height: 1,
            band_half_width: 15,
            flat_window: 4,
            flat_tolerance: 20,
            flat_radius: 10,
            flat_fraction: 0.12,
        }
    }
}

pub fn detect_mosaic_mask(image: &RgbImage) -> GrayImage {
    let config = MosaicConfig::default();
    let width = (image.width() / 2).max(1) as usize;
    let height = (image.height() / 2).max(1) as usize;
    if width < 9 || height < 9 {
        return GrayImage::new(image.width(), image.height());
    }
    // The half-resolution grid keeps its source coordinates so lattice vertices
    // can be checked against the full-resolution page.
    let columns = sample_positions(image.width() as usize, width);
    let rows = sample_positions(image.height() as usize, height);
    let mut value = Vec::with_capacity(width * height);
    let mut eligible = Vec::with_capacity(width * height);
    for &y in &rows {
        for &x in &columns {
            let pixel = image.get_pixel(x as u32, y as u32);
            let (hue, saturation, brightness) = rgb_to_opencv_hsv(pixel.0);
            value.push(brightness);
            eligible.push(hue <= config.hue_low
                || hue >= config.hue_high
                || saturation <= config.saturation_threshold);
        }
    }

    let mut horizontal = vec![0.0_f32; width * height];
    let mut vertical = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if y + 1 < height {
                horizontal[index] = (value[index] - value[index + width]).abs();
            }
            if x + 1 < width {
                vertical[index] = (value[index] - value[index + 1]).abs();
            }
        }
    }
    drop(value);
    let horizontal = integral_image(horizontal, width, height);
    let vertical = integral_image(vertical, width, height);
    let mut feature = vec![false; width * height];
    let mut weak = (width, height, 0, 0);
    let band = config.band_height;
    let half = config.band_half_width;
    for y in (2 + band)..height.saturating_sub(3 + band) {
        for x in (2 + band)..width.saturating_sub(3 + band) {
            let x0 = x.saturating_sub(half);
            let x1 = (x + half + 1).min(width);
            let y0 = y.saturating_sub(half);
            let y1 = (y + half + 1).min(height);
            let val1h = rect_average(&horizontal, width, x0, x1, y - 2 - band, y - 2);
            let val2h = rect_average(&horizontal, width, x0, x1, y + 3, y + 3 + band);
            let val3h = rect_average(&horizontal, width, x0, x1, y, y + 1);
            let val1v = rect_average(&vertical, width, x - 2 - band, x - 2, y0, y1);
            let val2v = rect_average(&vertical, width, x + 3, x + 3 + band, y0, y1);
            let val3v = rect_average(&vertical, width, x, x + 1, y0, y1);
            let val12 = val1h + val2h + val1v + val2v + 1.0;
            let val3hv = val3h * val3v;
            let ratio = 16.0 * val3hv / (val12 * val12 + f32::EPSILON);
            let i = y * width + x;
            let corner = eligible[i] && ratio > config.ratio_threshold.powi(2);
            feature[i] = corner && val3hv > config.gradient_threshold.powi(2);
            // Keep weak steps on flat flanks out of the ordinary pitch vote.
            eligible[i] = corner && !feature[i] && val12 == 1.0;
            if eligible[i] {
                weak = (weak.0.min(x), weak.1.min(y), weak.2.max(x + 1), weak.3.max(y + 1));
            }
        }
    }

    drop((horizontal, vertical));
    retain_vertices_among_flat_tiles(&mut feature, image, &columns, &rows, config);

    let has_features = feature.contains(&true);
    let primary = if has_features {
        estimate_period(&feature, width, (0, 0, width, height), config, false)
    } else {
        None
    };
    let mut detected = None;
    if primary.is_none() && weak.2 > weak.0
        && let Some((dx, dy)) = estimate_period(&eligible, width, weak, config, false)
        && let Some((left, top, right, bottom)) = tiled_interior(
            image,
            (columns[weak.0], rows[weak.1], columns[weak.2 - 1] + 1, rows[weak.3 - 1] + 1),
            (2 * dx, 2 * dy),
        )
    {
        let mut mask = GrayImage::new(image.width(), image.height());
        let stride = image.width() as usize;
        for y in top..bottom {
            mask.as_mut()[y * stride + left..y * stride + right].fill(255);
        }
        detected = Some(mask);
    }
    drop(eligible);
    if !has_features {
        return detected.unwrap_or_else(|| GrayImage::new(image.width(), image.height()));
    }
    let upsample = |mask: &GrayImage| {
        image::imageops::resize(mask, image.width(), image.height(), FilterType::Nearest)
    };
    let mut hypotheses = Vec::new();
    let mut refine = false;
    if let Some(period) = primary {
        let mut small_mask = GrayImage::new(width as u32, height as u32);
        let mut vertices = Vec::new();
        for (index, &hit) in feature.iter().enumerate() {
            let (x, y) = (index % width, index / width);
            if hit && repeated_feature(&feature, width, height, x, y, period) {
                stamp_tile(&mut small_mask, x, y, period);
                vertices.push((columns[x] as u32, rows[y] as u32));
            }
        }
        let pitch = (2 * period.0, 2 * period.1);
        hypotheses.push(LocalGrid { pitch, vertices });
        detected = Some(filter_mosaic_components(image, upsample(&small_mask), Some(pitch), &[], false));
    }
    // Smaller, overlapping windows isolate faint grids from nearby drawing
    // edges, even when those grids already won the page-wide pitch vote.
    for (stride, span) in [(64, 128), (16, 64)] {
        let mut small_mask = None;
        let mut grids = Vec::new();
        for y in (0..height).step_by(stride) {
            for x in (0..width).step_by(stride) {
                let bounds = (x, y, (x + span).min(width), (y + span).min(height));
                let Some(period) = estimate_period(&feature, width, bounds, config, true) else {
                    continue;
                };
                if span == 128 && Some(period) == primary {
                    continue;
                }
                let points = local_grid(image, &feature, &columns, &rows, bounds, period);
                // The fine pass recovers missing grids; it must not pad an
                // already verified rectangle with another half-cell rim.
                if points.is_empty() || (span == 64 && detected.as_ref().is_some_and(|mask| {
                    points.iter().any(|&(vx, vy)| mask[(columns[vx] as u32, rows[vy] as u32)][0] != 0)
                })) {
                    continue;
                }
                let mask = small_mask.get_or_insert_with(|| GrayImage::new(width as u32, height as u32));
                let mut vertices = Vec::with_capacity(points.len());
                for (vx, vy) in points {
                    stamp_tile(mask, vx, vy, period);
                    vertices.push((columns[vx] as u32, rows[vy] as u32));
                }
                grids.push(LocalGrid { pitch: (2 * period.0, 2 * period.1), vertices });
            }
        }
        // Unconfirmed bridges on another scale must not suppress a valid grid.
        if let Some(small_mask) = small_mask {
            let proposal = filter_mosaic_components(image, upsample(&small_mask), None, &grids, false);
            hypotheses.extend(grids);
            if let Some(mask) = &mut detected {
                let (mut overlap, mut added) = (false, false);
                for (dst, &src) in mask.iter_mut().zip(proposal.iter()) {
                    overlap |= *dst != 0 && src != 0;
                    added |= *dst == 0 && src != 0;
                    *dst |= src;
                }
                refine |= overlap && added;
            } else {
                detected = Some(proposal);
            }
        }
    }
    // A partial vote from another scale can restore a rim outside a verified
    // rectangle. Recheck the union, retaining any shape that cannot be snapped.
    detected.map(|mask| {
        if refine {
            filter_mosaic_components(image, mask, None, &hypotheses, true)
        } else {
            mask
        }
    }).unwrap_or_else(|| GrayImage::new(image.width(), image.height()))
}

struct LocalGrid {
    pitch: (usize, usize),
    vertices: Vec<(u32, u32)>,
}

fn stamp_tile(mask: &mut GrayImage, x: usize, y: usize, (dx, dy): (usize, usize)) {
    let (width, height) = (mask.width() as usize, mask.height() as usize);
    let (rx, ry) = (dx.div_ceil(2), dy.div_ceil(2));
    let left = x.saturating_sub(rx);
    let right = (x + rx + 1).min(width);
    let raw: &mut [u8] = mask;
    for row in y.saturating_sub(ry)..(y + ry + 1).min(height) {
        raw[row * width + left..row * width + right].fill(255);
    }
}

/// Secondary hypotheses must cover a two-dimensional lattice, not just
/// coincident peaks from unrelated horizontal and vertical page rules.
fn local_grid(
    image: &RgbImage,
    feature: &[bool],
    columns: &[usize],
    rows: &[usize],
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    period: (usize, usize),
) -> Vec<(usize, usize)> {
    let (width, height) = (columns.len(), rows.len());
    let mut points = Vec::new();
    let (mut left, mut top, mut right, mut bottom) = (x1, y1, x0, y0);
    for y in y0..y1 {
        for x in x0..x1 {
            if feature[y * width + x] && repeated_feature(feature, width, height, x, y, period) {
                points.push((x, y));
                left = left.min(x);
                top = top.min(y);
                right = right.max(x);
                bottom = bottom.max(y);
            }
        }
    }
    let (dx, dy) = period;
    if points.len() < 12 || right - left < 2 * dx || bottom - top < 2 * dy
        || points.len() * dx * dy * 3 < (right - left) * (bottom - top)
    {
        return Vec::new();
    }
    let bounds = (columns[left], rows[top], columns[right] + 1, rows[bottom] + 1);
    if grid_edges(image, bounds, (2 * dx, 2 * dy), |_, _| true).is_none() {
        return Vec::new();
    }
    points
}

/// Candidate filtering rejects entire components; refinement only snaps
/// confirmed unions to verified rectangles. Bounds are half-open source pixels.
fn filter_mosaic_components(
    image: &RgbImage,
    mut mask: GrayImage,
    pitch: Option<(usize, usize)>,
    grids: &[LocalGrid],
    refine_only: bool,
) -> GrayImage {
    let width = mask.width() as usize;
    let height = mask.height() as usize;
    let labels = connected_components(&mask, Connectivity::Eight, Luma([0]));
    let max_label = labels.pixels().map(|pixel| pixel.0[0]).max().unwrap_or(0) as usize;
    if max_label == 0 {
        return mask;
    }
    let min_area = if mostly_monochrome(image) {
        (width * height).div_ceil(400).max(64)
    } else {
        1
    };
    let mut areas = vec![0_usize; max_label + 1];
    let mut boxes = vec![(usize::MAX, usize::MAX, 0_usize, 0_usize); max_label + 1];
    for y in 0..height {
        for x in 0..width {
            let label = labels.get_pixel(x as u32, y as u32).0[0] as usize;
            if label == 0 {
                continue;
            }
            areas[label] += 1;
            let entry = &mut boxes[label];
            entry.0 = entry.0.min(x);
            entry.1 = entry.1.min(y);
            entry.2 = entry.2.max(x + 1);
            entry.3 = entry.3.max(y + 1);
        }
    }
    // One window may contain multiple disconnected patches. Associate every
    // component with its own candidate pitches, not just the first vertex.
    let mut local = vec![Vec::new(); max_label + 1];
    for grid in grids {
        for &(x, y) in &grid.vertices {
            let steps = &mut local[labels.get_pixel(x, y)[0] as usize];
            if !steps.contains(&grid.pitch) {
                steps.push(grid.pitch);
            }
        }
    }
    let mut keep = vec![refine_only; max_label + 1];
    let mut rectangles = Vec::new();
    for (label, &(x0, y0, x1, y1)) in boxes.iter().enumerate().skip(1) {
        if areas[label] < min_area {
            continue;
        }
        let (w, h) = (x1 - x0, y1 - y0);
        let touches_x = x0 == 0 || x1 == width;
        let touches_y = y0 == 0 || y1 == height;
        if (touches_x && w * 4 >= width) || ((touches_x || touches_y) && w >= h * 5) {
            continue;
        }
        let aligned = |step| {
            grid_edges(image, boxes[label], step, |x, y| {
                labels.get_pixel(x as u32, y as u32)[0] as usize == label
            })
        };
        let grid = if let Some((dx, dy)) = pitch {
            if w <= dx || h <= dy || areas[label] < 2 * dx * dy {
                continue;
            }
            aligned((dx, dy))
        } else {
            if areas[label] * 3 < w * h {
                continue;
            }
            local[label].iter().copied().filter(|&(dx, dy)| {
                w >= 3 * dx && h >= 3 * dy && areas[label] >= 12 * dx * dy
            }).find_map(aligned)
        };
        let Some(grid) = grid else {
            // The stamping rim may include ink stronger than all internal seams.
            if let Some(step) = pitch
                && let Some(rect) = tiled_interior(image, boxes[label], step)
                && !is_border_line(image, &labels, label as u32, x0, y0, x1, y1)
            {
                rectangles.push(rect);
            }
            continue;
        };
        if is_border_line(image, &labels, label as u32, x0, y0, x1, y1) {
            continue;
        }
        // Weak seams leave holes between votes. Complete a rectangle only
        // after verifying all four edges and every enclosed tile on the page.
        if areas[label] * 2 >= w * h
            && let Some(rect) = grid_rectangle(image, boxes[label], grid)
        {
            // Only remove a stamping rim, never a touching grid whose own
            // lattice continues more than one of its cells beyond this box.
            if refine_only && grids.iter().any(|source| source.vertices.iter().any(|&(x, y)| {
                labels.get_pixel(x, y)[0] as usize == label
                    && (x as usize + source.pitch.0 < rect.0
                        || y as usize + source.pitch.1 < rect.1
                        || x as usize >= rect.2 + source.pitch.0
                        || y as usize >= rect.3 + source.pitch.1)
            })) {
                continue;
            }
            keep[label] = false;
            rectangles.push(rect);
        } else {
            keep[label] = true;
        }
    }
    for (pixel, &label) in mask.iter_mut().zip(labels.as_raw()) {
        if !keep[label as usize] {
            *pixel = 0;
        }
    }
    for (left, top, right, bottom) in rectangles {
        for y in top..bottom {
            mask.as_mut()[y * width + left..y * width + right].fill(255);
        }
    }
    mask
}

// Low-contrast tiles need stronger geometric evidence: one exact phase on
// each axis, texture outside all four edges and constant RGB in every tile.
fn tiled_interior(
    image: &RgbImage,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    (dx, dy): (usize, usize),
) -> Option<(usize, usize, usize, usize)> {
    if x1 - x0 < 5 * dx || y1 - y0 < 5 * dy {
        return None;
    }
    let edges = |lo: usize, hi: usize, step: usize, from: usize, to: usize, limit: usize, transpose: bool| {
        let at = |a: usize, b: usize| {
            let (x, y) = if transpose { (b, a) } else { (a, b) };
            image[(x as u32, y as u32)]
        };
        let mut seams = 0;
        let mut phase = None;
        for x in lo + step + 1..hi - step {
            if (from..to).any(|y| at(x, y) != at(x - 1, y)) {
                let offset = (x - lo) % step;
                if *phase.get_or_insert(offset) != offset {
                    return None;
                }
                seams += 1;
            }
        }
        if seams < 3 {
            return None;
        }
        let first = lo + phase?;
        let last = first + (hi - first) / step * step;
        let textured = |a: usize, b: usize| {
            let changes = (from..to).filter(|&y| {
                let pixel = at(a, y);
                [(a + b) / 2, b].into_iter().any(|x| {
                    pixel.0.into_iter().zip(at(x, y).0).any(|(c, v)| c.abs_diff(v) > 6)
                })
            }).count();
            changes * 10 >= to - from
        };
        let left = (0..=2).filter_map(|k| first.checked_sub(k * step))
            .find(|&x| x >= step / 2 && textured(x - 1, x - step / 2))?;
        let right = (0..=2).map(|k| last + k * step)
            .find(|&x| x + step / 2 <= limit && textured(x, x + step / 2 - 1))?;
        Some((left, right))
    };
    let width = image.width() as usize;
    let (left, right) = edges(x0, x1, dx, y0 + dy, y1 - dy, width, false)?;
    let (top, bottom) = edges(y0, y1, dy, x0 + dx, x1 - dx, image.height() as usize, true)?;
    let row = |y| &image.as_raw()[3 * (y * width + left)..3 * (y * width + right)];
    for y in top..bottom {
        if (y - top).is_multiple_of(dy) {
            if !row(y).chunks_exact(3 * dx).all(|cell| cell[3..] == cell[..cell.len() - 3]) {
                return None;
            }
        } else if row(y) != row(y - 1) {
            return None;
        }
    }
    Some((left, top, right, bottom))
}

fn grid_rectangle(
    image: &RgbImage,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    [horizontal, vertical]: [(usize, usize); 2],
) -> Option<(usize, usize, usize, usize)> {
    let edges = |lo: usize, hi: usize, (step, phase): (usize, usize), limit: usize,
                 span: std::ops::Range<usize>, across: usize, transpose: bool| {
        if hi - lo < 3 * step || span.is_empty() {
            return None;
        }
        let sample = |a, b| {
            let (x, y) = if transpose { (b, a) } else { (a, b) };
            let [r, g, b] = image.get_pixel(x as u32, y as u32).0;
            r.max(g).max(b)
        };
        // Across an internal seam both sides remain flat up to half a tile.
        // At a boundary the outside becomes either paper or textured artwork.
        let visible = |edge: usize, left: bool| {
            if edge == 0 || edge == limit {
                return true;
            }
            let (outer, inner) = if left { (edge - 1, edge) } else { (edge, edge - 1) };
            let depth = (step / 2).min(edge).min(limit - edge) - 1;
            let (far, near) = if left { (outer - depth, inner + depth) } else { (outer + depth, inner - depth) };
            let n = span.len();
            let paper = sample(far, span.start + n / 2);
            let margin = sample(outer, span.start);
            let mut solid = true;
            let (mut hits, mut background, mut artwork, mut noise) = (0, 0, 0, 0);
            let (mut run, mut longest) = (0, 0);
            for b in span.clone() {
                let outside = sample(outer, b);
                let inside = sample(inner, b);
                let (context, tile) = (sample(far, b), sample(near, b));
                hits += usize::from(outside.abs_diff(inside) > 6);
                background += usize::from(context.abs_diff(paper) <= 10);
                artwork += usize::from(outside.abs_diff(context) > 6);
                noise += usize::from(inside.abs_diff(tile) > 6);
                // Even a one-level step can end a pale tile against solid paper.
                solid &= outside == margin;
                run = if inside != outside && tile == inside { run + 1 } else { 0 };
                longest = longest.max(run);
            }
            (solid && longest >= across && noise == 0)
                || (hits * 3 >= 2 * n && background * 10 >= 9 * n)
                || (hits * 6 >= n && noise * 20 <= n && artwork * 20 >= n)
        };
        let first = lo + phase;
        let last = first + (hi - first) / step * step;
        // A vertex stamp may fall short of the outer cell or overshoot it.
        // Prefer the nearest seam, but never snap to the page over visible ink.
        let mut starts = [Some(first), first.checked_sub(step), Some(first + step)];
        if phase * 2 >= step && first > step {
            starts.swap(0, 1);
        }
        let mut ends = [last, last + step, last - step];
        if (hi - last) * 2 >= step && last + step < limit {
            ends.swap(0, 1);
        }
        let start = starts.into_iter().flatten().find(|&x| visible(x, true))?;
        let end = ends.into_iter().find(|&x| x <= limit && visible(x, false))?;
        (end >= start + 3 * step).then_some((start, end))
    };
    let (dx, dy) = (horizontal.0, vertical.0);
    let (left, right) = edges(x0, x1, horizontal, image.width() as usize, y0 + dy..y1.saturating_sub(dy), dy, false)?;
    let (top, bottom) = edges(y0, y1, vertical, image.height() as usize, x0 + dx..x1.saturating_sub(dx), dx, true)?;
    for y in (top..bottom).step_by(dy) {
        for x in (left..right).step_by(dx) {
            if flat_cell(image, x, y, dx, dy, |_, _| true) != Some(true) {
                return None;
            }
        }
    }
    Some((left, top, right, bottom))
}

fn flat_cell(
    image: &RgbImage,
    left: usize,
    top: usize,
    dx: usize,
    dy: usize,
    inside: impl Fn(usize, usize) -> bool,
) -> Option<bool> {
    let tolerance = MosaicConfig::default().flat_tolerance;
    let centre = image.get_pixel((left + dx / 2) as u32, (top + dy / 2) as u32);
    let (mut covered, mut similar) = (0, 0);
    for y in top + 1..top + dy - 1 {
        for x in left + 1..left + dx - 1 {
            if inside(x, y) {
                covered += 1;
                similar += usize::from(
                    image.get_pixel(x as u32, y as u32).0.iter()
                        .zip(centre.0).all(|(&a, b)| a.abs_diff(b) <= tolerance),
                );
            }
        }
    }
    (covered * 4 >= 3 * (dx - 2) * (dy - 2)).then_some(similar * 10 >= 9 * covered)
}

/// A pixelated region has repeated edges at one phase on BOTH axes and flat
/// cell interiors. Ruled lines, glyphs and dot screens cannot substitute for
/// tiles. Allow an odd source pitch on the half-resolution lattice.
fn grid_edges(
    image: &RgbImage,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    (pitch_x, pitch_y): (usize, usize),
    inside: impl Fn(usize, usize) -> bool,
) -> Option<[(usize, usize); 2]> {
    let mut columns = vec![0_u64; x1 - x0];
    let mut rows = vec![0_u64; y1 - y0];
    let value = |x, y| {
        let [r, g, b] = image.get_pixel(x as u32, y as u32).0;
        r.max(g).max(b)
    };
    for y in y0..y1 {
        for x in x0..x1 {
            if !inside(x, y) {
                continue;
            }
            let v = value(x, y);
            if x > x0 && inside(x - 1, y) {
                // Low-amplitude JPEG ringing spans an entire cell; only count
                // contrast above that floor when measuring seam concentration.
                columns[x - x0] += u64::from(v.abs_diff(value(x - 1, y)).saturating_sub(6));
            }
            if y > y0 && inside(x, y - 1) {
                rows[y - y0] += u64::from(v.abs_diff(value(x, y - 1)).saturating_sub(6));
            }
        }
    }
    let aligned = |energy: &[u64], pitch: usize| {
        let total: u64 = energy.iter().sum();
        let mut best = None;
        let mut strongest = 0;
        // JPEG ringing can move the half-resolution vote by two samples.
        // Prefer the largest equally supported pitch over its subharmonic.
        for step in ((pitch.saturating_sub(4)).max(7)..=pitch + 4).rev() {
            for phase in 0..step {
                let lines = energy.iter().skip(phase).step_by(step);
                let peak: u64 = lines.clone().sum();
                // Tiles have one seam per cell, not a dot's or glyph's paired outlines.
                if peak == 0 || peak <= strongest || peak * 5 < 3 * total {
                    continue;
                }
                // A corner and its JPEG echoes are not repeated tile boundaries.
                let squares: f64 = lines.map(|&v| (v as f64).powi(2)).sum();
                if (peak as f64).powi(2) >= 2.5 * squares {
                    best = Some((step, phase));
                    strongest = peak;
                }
            }
        }
        best
    };
    let (dx, phase_x) = aligned(&columns, pitch_x)?;
    let (dy, phase_y) = aligned(&rows, pitch_y)?;

    // Periodic glyphs and dot screens have flat paper nearby, but not flat
    // interiors in the cells bounded by the very same grid edges.
    let (mut cells, mut flat) = (0, 0);
    for top in (y0 + phase_y..y1.saturating_sub(dy - 1)).step_by(dy) {
        for left in (x0 + phase_x..x1.saturating_sub(dx - 1)).step_by(dx) {
            if let Some(uniform) = flat_cell(image, left, top, dx, dy, &inside) {
                cells += 1;
                flat += usize::from(uniform);
            }
        }
    }
    (cells >= 4 && flat * 4 >= 3 * cells).then_some([(dx, phase_x), (dy, phase_y)])
}

fn is_border_line(
    image: &RgbImage,
    labels: &image::ImageBuffer<Luma<u32>, Vec<u32>>,
    label: u32,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> bool {
    let width = x1 - x0;
    let height = y1 - y0;
    let dark = |x: usize, y: usize| -> bool {
        if labels.get_pixel(x as u32, y as u32).0[0] != label {
            return false;
        }
        let [r, g, b] = image.get_pixel(x as u32, y as u32).0;
        let luma = 299 * u32::from(r) + 587 * u32::from(g) + 114 * u32::from(b);
        luma / 1000 < 100
    };
    if height >= 64 {
        let needed = (height as f32 * 0.6).ceil() as usize;
        let mut hit_columns = 0;
        for x in x0..x1 {
            let mut longest = 0;
            let mut run = 0;
            for y in y0..y1 {
                if dark(x, y) {
                    run += 1;
                    longest = longest.max(run);
                } else {
                    run = 0;
                }
            }
            if longest >= needed {
                hit_columns += 1;
            }
        }
        if hit_columns > 0 && hit_columns * 4 <= width * 3 {
            return true;
        }
    }
    if width >= 64 {
        let needed = (width as f32 * 0.6).ceil() as usize;
        let mut hit_rows = 0;
        for y in y0..y1 {
            let mut longest = 0;
            let mut run = 0;
            for x in x0..x1 {
                if dark(x, y) {
                    run += 1;
                    longest = longest.max(run);
                } else {
                    run = 0;
                }
            }
            if longest >= needed {
                hit_rows += 1;
            }
        }
        if hit_rows > 0 && hit_rows * 4 <= height * 3 {
            return true;
        }
    }
    false
}

fn mostly_monochrome(image: &RgbImage) -> bool {
    let chromatic = image
        .pixels()
        .filter(|pixel| {
            let maximum = pixel.0.into_iter().max().unwrap_or(0);
            let minimum = pixel.0.into_iter().min().unwrap_or(0);
            maximum.abs_diff(minimum) > 8
        })
        .count();
    chromatic.saturating_mul(100) < image.width() as usize * image.height() as usize
}

/// Full-resolution source of every cell of the half-resolution grid: the pixel
/// `imageops::resize` samples for `FilterType::Nearest`, kept explicit so
/// vertices can be mapped back onto the page.
fn sample_positions(full: usize, small: usize) -> Vec<usize> {
    let ratio = full as f32 / small as f32;
    (0..small)
        .map(|index| (((index as f32 + 0.5) * ratio).floor() as usize).min(full - 1))
        .collect()
}

/// Drops lattice-vertex candidates that do not sit among flat tiles.
///
/// A pixel mosaic repaints every tile in a single colour, so the page around a
/// real vertex is mostly flat. A dot screen is not: ink and paper alternate
/// inside every lattice cell, so no flat window is wider than a dot. Sampling
/// such a screen on the half-resolution grid still aliases the dots into a
/// dense lattice of vertices, which would outvote real tiles in the period
/// histogram and satisfy the repetition test on its own, so candidates are
/// verified before either runs. This is a deliberate divergence from upstream,
/// which accepts any periodic edge lattice.
fn retain_vertices_among_flat_tiles(
    feature: &mut [bool],
    image: &RgbImage,
    columns: &[usize],
    rows: &[usize],
    config: MosaicConfig,
) {
    if !feature.contains(&true) {
        return;
    }
    let full_width = image.width() as usize;
    let full_height = image.height() as usize;
    let flat = flat_integral(image, config);
    for (index, hit) in feature.iter_mut().enumerate() {
        if !*hit {
            continue;
        }
        let x = columns[index % columns.len()];
        let y = rows[index / columns.len()];
        let density = rect_average(
            &flat,
            full_width,
            x.saturating_sub(config.flat_radius),
            (x + config.flat_radius + 1).min(full_width),
            y.saturating_sub(config.flat_radius),
            (y + config.flat_radius + 1).min(full_height),
        );
        *hit = density >= config.flat_fraction;
    }
}

/// Integral image of the pixels whose `flat_window`-square neighbourhood,
/// clamped at the page edge, varies by at most `flat_tolerance` in every
/// channel.
fn flat_integral(image: &RgbImage, config: MosaicConfig) -> Vec<f32> {
    let width = image.width() as usize;
    let height = image.height() as usize;
    let raw = image.as_raw();
    let before = config.flat_window / 2;
    let after = config.flat_window - before - 1;
    let stride = width + 1;
    let mut integral = vec![0.0_f32; stride * (height + 1)];
    // Min/max are separable. Reduce contiguous RGB rows first, then shift
    // those extrema horizontally. The byte loops vectorize on Apple Silicon;
    // only four scanlines of scratch are needed, even for large pages.
    let bytes = width * 3;
    let mut low = vec![0; bytes];
    let mut high = vec![0; bytes];
    let mut minimum = vec![0; bytes];
    let mut maximum = vec![0; bytes];
    for y in 0..height {
        let first = y.saturating_sub(before);
        let last = (y + after).min(height - 1);
        low.copy_from_slice(&raw[first * bytes..(first + 1) * bytes]);
        high.copy_from_slice(&low);
        for row in first + 1..=last {
            let source = &raw[row * bytes..(row + 1) * bytes];
            for i in 0..bytes {
                low[i] = low[i].min(source[i]);
                high[i] = high[i].max(source[i]);
            }
        }
        minimum.copy_from_slice(&low);
        maximum.copy_from_slice(&high);
        for offset in 0..config.flat_window {
            if offset == before {
                continue;
            }
            let src = offset.saturating_sub(before) * 3;
            let dst = before.saturating_sub(offset) * 3;
            for i in 0..bytes.saturating_sub(src + dst) {
                minimum[dst + i] = minimum[dst + i].min(low[src + i]);
                maximum[dst + i] = maximum[dst + i].max(high[src + i]);
            }
        }
        let mut row_total = 0.0_f32;
        for x in 0..width {
            if (3 * x..3 * x + 3).all(|i| maximum[i] - minimum[i] <= config.flat_tolerance) {
                row_total += 1.0;
            }
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row_total;
        }
    }
    integral
}

fn rgb_to_opencv_hsv([red, green, blue]: [u8; 3]) -> (f32, f32, f32) {
    let red = f32::from(red) / 255.0;
    let green = f32::from(green) / 255.0;
    let blue = f32::from(blue) / 255.0;
    let maximum = red.max(green).max(blue);
    let minimum = red.min(green).min(blue);
    let delta = maximum - minimum;
    let hue = if delta <= f32::EPSILON {
        0.0
    } else if maximum == red {
        60.0 * ((green - blue) / delta).rem_euclid(6.0)
    } else if maximum == green {
        60.0 * ((blue - red) / delta + 2.0)
    } else {
        60.0 * ((red - green) / delta + 4.0)
    } / 2.0;
    let saturation = if maximum <= f32::EPSILON {
        0.0
    } else {
        delta / maximum * 255.0
    };
    (hue, saturation, maximum * 255.0)
}

fn integral_image(values: Vec<f32>, width: usize, height: usize) -> Vec<f32> {
    let stride = width + 1;
    let mut integral = vec![0.0_f32; stride * (height + 1)];
    for y in 0..height {
        let mut row = 0.0;
        for x in 0..width {
            row += values[y * width + x];
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row;
        }
    }
    integral
}

fn rect_average(
    integral: &[f32],
    width: usize,
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
) -> f32 {
    if right <= left || bottom <= top {
        return 0.0;
    }
    let stride = width + 1;
    let sum = integral[bottom * stride + right]
        - integral[top * stride + right]
        - integral[bottom * stride + left]
        + integral[top * stride + left];
    sum / ((right - left) * (bottom - top)) as f32
}

fn repeated_feature(
    feature: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    (period_x, period_y): (usize, usize),
) -> bool {
    let matching = |horizontal: bool, period: usize| {
        [-1_i64, 1].iter().any(|direction| {
            (-1_i64..=1).any(|slack| {
                let offset = *direction * period as i64 + slack;
                let target = if horizontal {
                    (x as i64 + offset, y as i64)
                } else {
                    (x as i64, y as i64 + offset)
                };
                target.0 >= 0
                    && target.1 >= 0
                    && target.0 < width as i64
                    && target.1 < height as i64
                    && feature[target.1 as usize * width + target.0 as usize]
            })
        })
    };
    matching(true, period_x) && matching(false, period_y)
}

fn estimate_period(
    feature: &[bool],
    width: usize,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    config: MosaicConfig,
    local: bool,
) -> Option<(usize, usize)> {
    // Each overlapping window votes independently; keep its histograms on the stack.
    const MAX_PERIOD: usize = 25;
    let mut horizontal = [0_u32; MAX_PERIOD + 1];
    let mut vertical = [0_u32; MAX_PERIOD + 1];
    // A vertex near the bottom can still vote horizontally, and vice versa.
    for y in y0..y1 {
        for x in x0..x1 {
            if !feature[y * width + x] {
                continue;
            }
            // Upstream discards clusters of adjacent gradient hits before
            // looking for repeated orthogonal, tile-sized spacing.
            let max_x = MAX_PERIOD.min(x1 - 1 - x);
            let max_y = MAX_PERIOD.min(y1 - 1 - y);
            if max_x >= config.length_min
                && !(1..config.length_min).any(|offset| feature[y * width + x + offset])
                && let Some(distance) = (config.length_min..=max_x)
                    .find(|distance| feature[y * width + x + distance])
            {
                horizontal[distance] += 1;
            }
            if max_y >= config.length_min
                && !(1..config.length_min).any(|offset| feature[(y + offset) * width + x])
                && let Some(distance) = (config.length_min..=max_y)
                    .find(|distance| feature[(y + distance) * width + x])
            {
                vertical[distance] += 1;
            }
        }
    }
    let sum_x: u32 = horizontal.iter().sum();
    let sum_y: u32 = vertical.iter().sum();
    let (mut x_period, mut x_hits) = (config.length_min..=MAX_PERIOD)
        .map(|period| (period, horizontal[period]))
        .max_by_key(|&(_, hits)| hits)?;
    let (mut y_period, mut y_hits) = (config.length_min..=MAX_PERIOD)
        .map(|period| (period, vertical[period]))
        .max_by_key(|&(_, hits)| hits)?;
    // Compression can shift the strongest peak by one sample. Rescue only
    // a near tie right outside the allowed aspect range, and only on one axis.
    if x_period.abs_diff(y_period) == 3 {
        let nx = if x_period < y_period { x_period + 1 } else { x_period - 1 };
        let ny = if y_period < x_period { y_period + 1 } else { y_period - 1 };
        let x_ratio = horizontal[nx] as f32 / x_hits.max(1) as f32;
        let y_ratio = vertical[ny] as f32 / y_hits.max(1) as f32;
        if x_ratio >= 0.75 && x_ratio >= y_ratio {
            (x_period, x_hits) = (nx, horizontal[nx]);
        } else if y_ratio >= 0.75 {
            (y_period, y_hits) = (ny, vertical[ny]);
        }
    }
    let (min_hits, min_share) = if local { (8, 0.2) } else { (4, 0.1) };
    if x_hits < min_hits
        || y_hits < min_hits
        || x_hits as f32 / sum_x as f32 <= min_share
        || y_hits as f32 / sum_y as f32 <= min_share
        || x_period.abs_diff(y_period) > 2
    {
        return None;
    }
    Some((x_period, y_period))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_integral_matches_clipped_rgb_windows() {
        for (width, height) in [(1, 1), (2, 5), (19, 13), (32, 17)] {
            let image = RgbImage::from_fn(width, height, |x, y| {
                image::Rgb([(x * 5) as u8, (y * 7) as u8, ((x * y) % 29) as u8])
            });
            for window in 1..=5 {
                let config = MosaicConfig { flat_window: window, ..Default::default() };
                let integral = flat_integral(&image, config);
                let before = (window / 2) as u32;
                let after = window as u32 - before - 1;
                for y in 0..height {
                    for x in 0..width {
                        let mut lo = [255; 3];
                        let mut hi = [0; 3];
                        for j in y.saturating_sub(before)..=(y + after).min(height - 1) {
                            for i in x.saturating_sub(before)..=(x + after).min(width - 1) {
                                for c in 0..3 {
                                    lo[c] = lo[c].min(image[(i, j)][c]);
                                    hi[c] = hi[c].max(image[(i, j)][c]);
                                }
                            }
                        }
                        let flat = (0..3).all(|c| hi[c] - lo[c] <= config.flat_tolerance);
                        let (x, y) = (x as usize, y as usize);
                        assert_eq!(
                            rect_average(&integral, width as usize, x, x + 1, y, y + 1),
                            u8::from(flat) as f32,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn faint_grid_is_recovered_without_masking_repeated_drawing_marks() {
        for grid in [false, true] {
            let page = RgbImage::from_fn(320, 320, |x, y| {
                let shade = if grid && (80..240).contains(&x) && (80..240).contains(&y) {
                    let (tx, ty) = ((x - 80) / 16, (y - 80) / 16);
                    190 + ((17 * tx + 31 * ty + 7 * tx * ty) % 16) as u8
                } else if x % 16 < 3 && y % 16 < 9 {
                    60
                } else {
                    244
                };
                image::Rgb([shade; 3])
            });
            for jpeg in [false, true] {
                let decoded = if jpeg {
                    let mut bytes = Vec::new();
                    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95)
                        .encode_image(&page).unwrap();
                    image::load_from_memory(&bytes).unwrap().to_rgb8()
                } else {
                    page.clone()
                };
                let mask = detect_mosaic_mask(&decoded);
                let mut covered = 0;
                for (x, y, pixel) in mask.enumerate_pixels() {
                    if (80..240).contains(&x) && (80..240).contains(&y) && grid {
                        covered += usize::from(pixel[0] != 0);
                    } else {
                        assert_eq!(pixel[0], 0, "drawing mark at {x},{y}, JPEG {jpeg}");
                    }
                }
                if grid {
                    assert!(covered > 160 * 160 / 2, "faint grid, JPEG {jpeg}: {covered}");
                }
            }
        }
    }

    #[test]
    fn faint_tile_steps_require_a_textured_rim_and_constant_interiors() {
        for (texture, step) in [(true, 2), (true, 0), (false, 2)] {
            let inside = |x, y| (80..240).contains(&x) && (80..240).contains(&y);
            let mut page = RgbImage::from_fn(320, 320, |x, y| {
                let tone = if inside(x, y) {
                    170 + step * ((x / 16 + y / 16) % 2) as u8
                } else if texture && (x + y) % 9 < 2 {
                    44
                } else {
                    244
                };
                image::Rgb([tone; 3])
            });
            let mask = detect_mosaic_mask(&page);
            for (x, y, p) in mask.enumerate_pixels() {
                assert_eq!(p[0] != 0, texture && step != 0 && inside(x, y), "{x},{y}");
            }
            if texture && step != 0 {
                let candidate = (111, 111, 208, 208);
                assert_eq!(tiled_interior(&page, candidate, (16, 16)), Some((80, 80, 240, 240)));
                page[(83, 87)] = image::Rgb([80; 3]);
                assert!(tiled_interior(&page, candidate, (16, 16)).is_none());
            }
        }
    }

    #[test]
    fn short_grid_at_bottom_right_can_vote_in_both_axes() {
        let mut feature = vec![false; 48 * 48];
        for y in [37, 42, 47] {
            for x in [37, 42, 47] {
                feature[y * 48 + x] = true;
            }
        }
        assert_eq!(estimate_period(&feature, 48, (0, 0, 48, 48), MosaicConfig::default(), false), Some((5, 5)));
    }

    #[test]
    fn narrow_mosaic_needs_two_periodic_axes() {
        let mask = GrayImage::from_fn(256, 96, |x, y| {
            Luma([if (16..240).contains(&x) && (24..56).contains(&y) { 255 } else { 0 }])
        });
        for grid in [false, true] {
            let image = RgbImage::from_fn(256, 96, |x, y| {
                let tile = x / 8 + if grid { y / 8 } else { 0 };
                image::Rgb([if tile % 2 == 0 { 80 } else { 240 }; 3])
            });
            let result = filter_mosaic_components(&image, mask.clone(), Some((8, 8)), &[], false);
            assert_eq!(result.get_pixel(80, 40)[0] != 0, grid);
        }
    }

    #[test]
    fn secondary_grid_needs_repeated_edges_not_a_single_strong_corner() {
        let corner = RgbImage::from_fn(64, 64, |x, y| {
            let value = 40 + 90 * u8::from(x >= 24) + 90 * u8::from(y >= 32);
            image::Rgb([value; 3])
        });
        assert!(grid_edges(&corner, (0, 0, 64, 64), (8, 8), |_, _| true).is_none());
    }

    #[test]
    fn onnx_interpolates_before_thresholding_and_excludes_padding() {
        let mut prob = vec![1.; 1024 * 1024];
        prob[..2].copy_from_slice(&[0., 1.]);
        assert_eq!(page_levels(&prob, (2, 1), (4, 2), 0.5), [0, 1, 2, 2, 0, 1, 2, 2]);
        assert_eq!(page_levels(&prob, (1, 2), (1, 1), 0.5), [2]);
    }

    #[test]
    fn compact_primary_candidates_need_repeated_edges_even_on_colour_pages() {
        let image = RgbImage::from_fn(96, 96, |x, y| {
            let shade = 40 + 70 * u8::from(x >= 48) + 70 * u8::from(y >= 48);
            image::Rgb([shade, shade / 2, shade / 3])
        });
        let mask = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if (32..64).contains(&x) && (32..64).contains(&y) { 255 } else { 0 }])
        });
        assert!(filter_mosaic_components(&image, mask, Some((8, 8)), &[], false)
            .iter().all(|&value| value == 0));
    }

    #[test]
    fn periodic_glyphs_and_coarse_dots_are_not_flat_tiles() {
        for dots in [false, true] {
            let image = RgbImage::from_fn(192, 192, |x, y| {
                let (u, v) = (x % 12, y % 12);
                let ink = if dots {
                    u < 4 && v < 4
                } else {
                    u < 8 && v < 8 && !(u >= 3 && v >= 3)
                };
                image::Rgb(if ink { [35, 25, 20] } else { [250, 240, 235] })
            });
            assert!(grid_edges(&image, (0, 0, 192, 192), (12, 12), |_, _| true).is_none());
            assert!(detect_mosaic_mask(&image).iter().all(|&value| value == 0));
        }
    }

    #[test]
    fn repeated_edges_alone_do_not_make_textured_cells_into_tiles() {
        let image = RgbImage::from_fn(96, 96, |x, y| {
            let base = if (x / 16 + y / 16) % 2 == 0 { 40 } else { 150 };
            let shade = base + 3 * ((x % 16 + y % 16) as u8);
            image::Rgb([shade; 3])
        });
        assert!(grid_edges(&image, (0, 0, 96, 96), (16, 16), |_, _| true).is_none());
    }

    #[test]
    fn mixed_pitch_window_recovers_the_last_column_without_painting_the_gap() {
        let page = RgbImage::from_fn(981, 339, |x, y| {
            for (left, step) in [(41, 24), (361, 8), (681, 16)] {
                if (left..left + 240).contains(&x) && (45..285).contains(&y) {
                    let tile = (x - left) / step + (y - 45) / step;
                    return image::Rgb([if tile % 2 == 0 { 125 } else { 205 }; 3]);
                }
            }
            image::Rgb([244; 3])
        });
        let mask = detect_mosaic_mask(&page);
        for y in 45..285 {
            assert_eq!(mask[(280, y)][0], 255);
            assert_eq!(mask[(281, y)][0], 0);
        }
    }

    #[test]
    fn overlapping_votes_do_not_restore_a_rim_on_odd_narrow_grids() {
        for pitch in [9, 11, 19] {
            for transpose in [false, true] {
                let (nx, ny) = if transpose {
                    (5, (536 / pitch).min(34))
                } else {
                    ((560 / pitch).min(34), 5)
                };
                let (right, bottom) = (49 + nx * pitch, 73 + ny * pitch);
                let page = RgbImage::from_fn(641, 641, |x, y| {
                    let shade = if (49..right).contains(&x) && (73..bottom).contains(&y) {
                        if ((x - 49) / pitch + (y - 73) / pitch) % 2 == 0 { 125 } else { 205 }
                    } else {
                        244
                    };
                    image::Rgb([shade; 3])
                });
                let mask = detect_mosaic_mask(&page);
                for (x, y, pixel) in mask.enumerate_pixels() {
                    let expected = (49..right).contains(&x) && (73..bottom).contains(&y);
                    assert_eq!(pixel[0] != 0, expected, "pitch {pitch}, transpose {transpose}, {x},{y}");
                }
            }
        }
    }

    #[test]
    fn mixed_jpeg_grids_do_not_keep_an_earlier_partial_votes_rim() {
        for mut state in [1_u32, 17] {
            let mut page = RgbImage::from_pixel(981, 339, image::Rgb([244; 3]));
            for (j, step) in [12, 20, 8].into_iter().enumerate() {
                for ty in 0..240 / step {
                    for tx in 0..240 / step {
                        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
                        let shade = (115 + (state >> 16) % 121) as u8;
                        for y in 45 + ty * step..45 + (ty + 1) * step {
                            for x in 41 + j as u32 * 320 + tx * step..41 + j as u32 * 320 + (tx + 1) * step {
                                page[(x, y)] = image::Rgb([shade; 3]);
                            }
                        }
                    }
                }
            }
            let mut bytes = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 88)
                .encode_image(&page).unwrap();
            let decoded = image::load_from_memory(&bytes).unwrap().to_rgb8();
            let mask = detect_mosaic_mask(&decoded);
            for (x, y, pixel) in mask.enumerate_pixels() {
                let expected = (45..285).contains(&y)
                    && [41, 361, 681].into_iter().any(|left| (left..left + 240).contains(&x));
                assert_eq!(pixel[0] != 0, expected, "{x},{y}");
            }
        }
    }

    #[test]
    fn union_refinement_keeps_a_touching_smaller_lattice() {
        let page = RgbImage::from_fn(320, 288, |x, y| {
            let tile = if (32..224).contains(&x) && (32..224).contains(&y) {
                Some(((x - 32) / 32, (y - 32) / 32))
            } else if (224..256).contains(&x) && (32..64).contains(&y) {
                Some(((x - 224) / 8, (y - 32) / 8))
            } else {
                None
            };
            image::Rgb([tile.map_or(244, |(tx, ty)| if (tx + ty) % 2 == 0 { 125 } else { 205 }); 3])
        });
        let mask = GrayImage::from_fn(320, 288, |x, y| Luma([
            if page[(x, y)][0] != 244 { 255 } else { 0 }
        ]));
        let grids = [
            LocalGrid { pitch: (32, 32), vertices: vec![(64, 64)] },
            LocalGrid { pitch: (8, 8), vertices: vec![(232, 40), (240, 48), (248, 56)] },
        ];
        let refined = filter_mosaic_components(&page, mask.clone(), None, &grids, true);
        assert!(refined == mask, "the small grid fits in one large cell, but is not a stamping rim");
    }

    #[test]
    fn grid_one_tile_from_the_page_edge_keeps_its_margin() {
        let page = RgbImage::from_fn(96, 96, |x, y| {
            let shade = if !(8..88).contains(&x) || !(8..88).contains(&y) {
                240
            } else if (x / 8 + y / 8) % 2 == 0 { 70 } else { 180 };
            image::Rgb([shade; 3])
        });
        assert_eq!(grid_rectangle(&page, (4, 4, 92, 92), [(8, 4); 2]), Some((8, 8, 88, 88)));
    }

    #[test]
    fn textured_margins_and_a_faint_last_tile_bound_the_grid() {
        let mut page = RgbImage::from_fn(160, 160, |x, y| {
            let shade = if y >= 128 {
                255
            } else if !(32..128).contains(&x) || y < 32 {
                if (x + y) % 3 == 0 { 48 } else { 211 }
            } else if y >= 112 {
                if (64..80).contains(&x) { 254 } else { 255 }
            } else if (x / 16 + y / 16) % 2 == 0 { 120 } else { 180 };
            image::Rgb([shade; 3])
        });
        let bounds = (38, 22, 136, 120);
        let grid = [(16, 10), (16, 10)];
        assert_eq!(grid_rectangle(&page, bounds, grid), Some((32, 32, 128, 128)));
        for y in 65..79 {
            for x in 65..71 {
                page[(x, y)] = image::Rgb([0; 3]);
            }
        }
        assert_eq!(grid_rectangle(&page, bounds, grid), None, "preserve interior artwork");
    }

    #[test]
    fn internal_seams_alone_do_not_justify_filling_a_rectangle() {
        let page = RgbImage::from_fn(96, 96, |x, y| {
            image::Rgb([if (x / 8 + y / 8) % 2 == 0 { 70 } else { 180 }; 3])
        });
        assert!(grid_rectangle(&page, (16, 16, 80, 80), [(8, 0); 2]).is_none());
    }

    #[test]
    fn small_colour_grids_survive_geometry_checks_and_jpeg() {
        for (pitch, count, jpeg) in [(8, 4, false), (9, 6, false), (8, 6, true), (16, 4, true)] {
            let page = RgbImage::from_fn(385, 385, |x, y| {
                if (49..49 + pitch * count).contains(&x)
                    && (73..73 + pitch * count).contains(&y)
                {
                    let tile = (x - 49) / pitch + (y - 73) / pitch;
                    image::Rgb(if tile % 2 == 0 { [125, 75, 55] } else { [205, 155, 115] })
                } else {
                    image::Rgb([244, 224, 214])
                }
            });
            let decoded = if jpeg {
                let mut bytes = Vec::new();
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 88)
                    .encode_image(&page).unwrap();
                image::load_from_memory(&bytes).unwrap().to_rgb8()
            } else {
                page
            };
            let mask = detect_mosaic_mask(&decoded);
            let centre = (49 + pitch * count / 2, 73 + pitch * count / 2);
            assert!(mask.get_pixel(centre.0, centre.1)[0] > 0, "pitch {pitch}, JPEG {jpeg}");
            assert_eq!(mask.get_pixel(20, 20)[0], 0);
        }
    }

    #[test]
    fn one_window_validates_each_disconnected_patch_independently() {
        let image = RgbImage::from_fn(256, 200, |x, y| {
            let tile = x / 8 + if y < 130 { y / 8 } else { 0 };
            image::Rgb([if tile % 2 == 0 { 125 } else { 205 }; 3])
        });
        let mask = GrayImage::from_fn(256, 200, |x, y| {
            let strip = (16..240).contains(&x) && (0..3).any(|i| (16 + i * 60..48 + i * 60).contains(&y));
            Luma([if strip { 255 } else { 0 }])
        });
        let grids = [LocalGrid { pitch: (8, 8), vertices: vec![(32, 144), (32, 24), (32, 88)] }];
        let out = filter_mosaic_components(&image, mask, None, &grids, false);
        assert_eq!(out.get_pixel(32, 24)[0], 255);
        assert_eq!(out.get_pixel(32, 88)[0], 255);
        assert_eq!(out.get_pixel(32, 144)[0], 0);
    }

    #[test]
    fn mixed_grids_survive_a_dominant_pitch_and_window_boundaries() {
        let grids = [(31, 35, 8, 8, 32, 32), (361, 90, 16, 20, 9, 8), (600, 51, 24, 24, 9, 9)];
        let page = RgbImage::from_fn(885, 345, |x, y| {
            for (left, top, dx, dy, nx, ny) in grids {
                if (left..left + nx * dx).contains(&x) && (top..top + ny * dy).contains(&y) {
                    let tile = (x - left) / dx + (y - top) / dy;
                    return image::Rgb([if tile % 2 == 0 { 125 } else { 205 }; 3]);
                }
            }
            image::Rgb([244; 3])
        });
        let mask = detect_mosaic_mask(&page);
        for (left, top, dx, dy, nx, ny) in grids {
            let mut covered = 0;
            for y in top..top + dy * ny {
                for x in left..left + dx * nx {
                    covered += u32::from(mask.get_pixel(x, y)[0] > 0);
                }
            }
            assert!(covered * 4 > 3 * dx * dy * nx * ny, "grid {dx}x{dy}: {covered}");
        }
        for x in [325, 550] {
            assert!((0..page.height()).all(|y| mask.get_pixel(x, y)[0] == 0));
        }
    }

    #[test]
    fn narrow_offset_mosaics_survive_jpeg_compression() {
        for (dx, dy) in [(8, 8), (12, 12), (16, 16), (20, 20), (16, 20), (20, 16)] {
            let page = RgbImage::from_fn(769, 257, |x, y| {
                let value = if (35..35 + 34 * dx).contains(&x)
                    && (61..61 + 5 * dy).contains(&y)
                {
                    let tile = (x - 35) / dx + (y - 61) / dy;
                    if tile % 2 == 0 { 125 } else { 205 }
                } else {
                    242
                };
                image::Rgb([value; 3])
            });
            let mut jpeg = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 88)
                .encode_image(&page).unwrap();
            let decoded = image::load_from_memory(&jpeg).unwrap().to_rgb8();
            let mask = detect_mosaic_mask(&decoded);
            let hits = mask.iter().filter(|&&v| v != 0).count() as u32;
            assert!(hits > 34 * 5 * dx * dy / 3, "pitch {dx}x{dy}: {hits} pixels");
            assert_eq!(mask.get_pixel(10, 10)[0], 0);
        }
    }

    #[test]
    fn detects_pixel_grid_and_rejects_flat_image() {
        let mut pixelated = RgbImage::from_pixel(192, 192, image::Rgb([220, 170, 150]));
        for tile_y in 5..19 {
            for tile_x in 5..19 {
                let value = if (tile_x + tile_y) % 2 == 0 { 40 } else { 235 };
                for y in tile_y * 8..(tile_y + 1) * 8 {
                    for x in tile_x * 8..(tile_x + 1) * 8 {
                        pixelated.put_pixel(x, y, image::Rgb([value, value, value]));
                    }
                }
            }
        }
        let detected = detect_mosaic_mask(&pixelated);
        assert!(detected.get_pixel(96, 96).0[0] > 0);

        let flat = RgbImage::from_pixel(192, 192, image::Rgb([128, 128, 128]));
        assert!(
            detect_mosaic_mask(&flat)
                .as_raw()
                .iter()
                .all(|value| *value == 0)
        );
    }

    #[test]
    fn rejects_border_line_component_but_keeps_blocks() {
        let image = RgbImage::from_fn(200, 300, |x, y| {
            let value = if (40..90).contains(&x) && (40..110).contains(&y) {
                if (x / 8 + y / 8) % 2 == 0 { 125 } else { 205 }
            } else if x == 100 {
                0
            } else if x < 100 {
                240
            } else {
                190 + ((x * 7 + y * 13) % 30) as u8
            };
            image::Rgb([value, value, value])
        });
        let border = GrayImage::from_fn(200, 300, |x, y| {
            Luma([if (90..112).contains(&x) && y >= 20 && y < 280 {
                255
            } else {
                0
            }])
        });
        let filtered = filter_mosaic_components(&image, border, Some((8, 8)), &[], false);
        assert!(filtered.as_raw().iter().all(|&value| value == 0));

        let block = GrayImage::from_fn(200, 300, |x, y| {
            Luma([if (40..90).contains(&x) && (40..110).contains(&y) {
                255
            } else {
                0
            }])
        });
        let kept = filter_mosaic_components(&image, block, Some((8, 8)), &[], false);
        assert!(kept.get_pixel(60, 60).0[0] > 0);
    }

    /// Soft 45-degree dot screen, like a scanned screentone: dots sit on a
    /// 4.2 px diamond lattice (8.4 px along rows) and fade from ink to paper
    /// between radii `core` and `edge`, both in tenths of a pixel.
    fn dot_screen(width: u32, height: u32, core: i32, edge: i32) -> RgbImage {
        const STEP: i32 = 42;
        let span = edge * edge - core * core;
        RgbImage::from_fn(width, height, |x, y| {
            let (u, v) = (10 * x as i32 + 5, 10 * y as i32 + 5);
            let mut shade = 255_i32;
            for column in u.div_euclid(STEP)..=u.div_euclid(STEP) + 1 {
                for row in v.div_euclid(STEP)..=v.div_euclid(STEP) + 1 {
                    if (column + row) % 2 != 0 {
                        continue;
                    }
                    let distance = (u - STEP * column).pow(2) + (v - STEP * row).pow(2);
                    shade = shade.min((distance - core * core).clamp(0, span) * 255 / span);
                }
            }
            image::Rgb([shade as u8; 3])
        })
    }

    /// A page with a dot screen on its left half and a tile mosaic on the
    /// right, one deterministic shade in `low..low + span` per tile.
    fn mosaic_beside_screen(tile: u32, tiles: u32, low: u32, span: u32) -> RgbImage {
        let mut page = RgbImage::from_pixel(384, 256, image::Rgb([255, 255, 255]));
        for (x, y, pixel) in dot_screen(192, 256, 15, 26).enumerate_pixels() {
            page.put_pixel(x, y, *pixel);
        }
        let mut state = 12_345_u32;
        for tile_y in 0..tiles {
            for tile_x in 0..tiles {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
                let shade = (low + (state >> 16) % span) as u8;
                for y in 56 + tile_y * tile..56 + (tile_y + 1) * tile {
                    for x in 224 + tile_x * tile..224 + (tile_x + 1) * tile {
                        page.put_pixel(x, y, image::Rgb([shade; 3]));
                    }
                }
            }
        }
        page
    }

    #[test]
    fn rejects_halftone_dot_screens() {
        for (core, edge) in [(10, 22), (12, 24), (15, 26), (18, 28)] {
            let screen = dot_screen(256, 256, core, edge);
            assert!(
                detect_mosaic_mask(&screen)
                    .as_raw()
                    .iter()
                    .all(|value| *value == 0),
                "dot screen with core {core} and edge {edge} was taken for a mosaic"
            );
        }
    }

    #[test]
    fn keeps_pixel_mosaic_beside_halftone() {
        for (tile, tiles, low, span) in [(12, 11, 100, 60), (16, 8, 90, 100)] {
            let mask = detect_mosaic_mask(&mosaic_beside_screen(tile, tiles, low, span));
            let middle = tile * tiles / 2;
            assert!(
                mask.get_pixel(224 + middle, 56 + middle).0[0] > 0,
                "mosaic of {tile} px tiles was not detected beside the screen"
            );
            assert!(
                (0..256).all(|y| (0..192).all(|x| mask.get_pixel(x, y).0[0] == 0)),
                "screen beside the mosaic of {tile} px tiles was masked"
            );
        }
    }

    #[test]
    fn bar_refinement_keeps_stacked_bars_and_rejects_isolated_dark_shapes() {
        let mut image = RgbImage::from_pixel(512, 512, image::Rgb([255, 255, 255]));
        for top in [50, 75, 100] {
            for y in top..top + 8 {
                for x in 40..120 {
                    image.put_pixel(x, y, image::Rgb([0, 0, 0]));
                }
            }
        }
        for y in 400..408 {
            for x in 300..380 {
                image.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        for y in 50..70 {
            for x in 300..320 {
                image.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }

        let levels = vec![bars::CONFIDENT; 512 * 512];
        let mut page = vec![0_u8; 512 * 512];
        bars::bar_mask(image.as_raw(), 512, 512, &levels)
            .expect("three stacked bars are censorship")
            .merge_into(&mut page, 512);

        for y in [53, 78, 103] {
            assert_eq!(page[y * 512 + 80], 255);
        }
        assert_eq!(page[403 * 512 + 340], 0);
        assert_eq!(page[60 * 512 + 310], 0);
    }

    #[test]
    fn opaque_stack_on_clean_graphic_needs_no_torch_weights() {
        let source = image::load_from_memory(include_bytes!("../../../docs/images/1.png")).unwrap();
        let layers = detect_without_model(&source, true).unwrap();
        assert!(layers.model.is_none());
        let rgb = source.to_rgb8();
        let mut missed = 0;
        let mut extra = 0;
        for (pixel, &mask) in rgb.pixels().zip(layers.dark.as_raw()) {
            missed += usize::from(pixel.0 == [0; 3] && mask == 0);
            extra += usize::from(pixel.0 == [255; 3] && mask != 0);
        }
        assert!(missed < 16, "{missed} black pixels missed");
        assert_eq!(extra, 0);
    }

    #[test]
    fn dense_rules_and_text_do_not_trigger_solid_stack_fallback() {
        let page = RgbImage::from_fn(256, 256, |x, y| {
            let ink = x % 6 < 2 && y % 16 < 10;
            image::Rgb([if ink { 0 } else { 255 }; 3])
        });
        assert!(bars::solid_stack(page.as_raw(), 256, 256).is_none());
    }

    #[test]
    fn edge_panel_components_are_dropped_but_interior_mosaic_survives() {
        let mut mask = GrayImage::new(120, 120);
        for y in 30..40 {
            for x in 0..90 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        for y in 50..98 {
            for x in 40..88 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let image = RgbImage::from_fn(120, 120, |x, y| {
            image::Rgb([if (x / 8 + y / 8) % 2 == 0 { 125 } else { 205 }; 3])
        });
        let filtered = filter_mosaic_components(&image, mask, Some((8, 8)), &[], false);
        assert_eq!(filtered.get_pixel(10, 35).0[0], 0);
        assert_eq!(filtered.get_pixel(45, 55).0[0], 255);
    }

}
