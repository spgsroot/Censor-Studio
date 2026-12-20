mod restoration;

use std::{
    collections::VecDeque,
    io::Cursor,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result, anyhow, bail};
use image::{
    DynamicImage, GenericImageView, GrayImage, ImageFormat, Luma, Rgb, RgbImage, RgbaImage,
    imageops::{self, FilterType},
};
use serde::Serialize;

use crate::{
    align, mask,
    plan::plan_windows,
    prompt::TemplateVars,
    tone,
    types::{
        AppConfig, BBox, InpaintReport, QwenConfig, Region, RegionKind, RegionSettings, Window,
        now_millis,
    },
};

const DEFAULT_COMFY_WORKFLOW: &str = include_str!("../../../assets/qwen_inpaint_workflow.json");

#[derive(Debug, Clone)]
pub struct EffectiveParams {
    pub prompt: String,
    pub negative_prompt: String,
    pub steps: u32,
    pub true_cfg_scale: f32,
    pub denoise: f32,
    pub seed: i64,
    pub output_resolution: u32,
    pub model: String,
}

pub fn effective_params(
    config: &AppConfig,
    window: &Window,
    window_index: usize,
) -> EffectiveParams {
    let settings = &window.settings;
    let base_seed = settings.seed.unwrap_or(config.qwen.seed);
    let seed = if base_seed < 0 {
        ((((now_millis() as u64) ^ (window_index as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15))
            .rotate_left(17))
            & 0x7fff_ffff) as i64
    } else {
        base_seed
    };
    EffectiveParams {
        prompt: window.prompt.clone(),
        negative_prompt: window
            .negative_prompt
            .clone()
            .unwrap_or_else(|| config.qwen.negative_prompt.clone()),
        steps: settings.steps.unwrap_or(config.qwen.steps).max(1),
        true_cfg_scale: settings
            .true_cfg_scale
            .unwrap_or(config.qwen.true_cfg_scale),
        denoise: settings.denoise.unwrap_or(config.qwen.denoise),
        seed: seed as i64,
        output_resolution: settings
            .output_resolution
            .unwrap_or(config.qwen.output_resolution),
        model: settings
            .model
            .clone()
            .unwrap_or_else(|| config.qwen.model.clone()),
    }
}

pub struct WindowJob<'a> {
    pub config: &'a AppConfig,
    pub media_id: &'a str,
    pub media_path: &'a Path,
    pub window: &'a Window,
    pub window_index: usize,
    pub window_count: usize,
    pub kind: RegionKind,
    pub crop: &'a RgbImage,
    pub mask: &'a GrayImage,
    pub params: EffectiveParams,
    pub full_width: u32,
    pub full_height: u32,
}

fn round_up_multiple(value: u32, multiple: u32) -> u32 {
    value.div_ceil(multiple).max(1) * multiple
}

pub fn base_vars(job: &WindowJob<'_>) -> TemplateVars {
    let mut vars = TemplateVars::new();
    let width = job.crop.width();
    let height = job.crop.height();
    vars.insert("prompt", &job.params.prompt);
    vars.insert("negative_prompt", &job.params.negative_prompt);
    vars.insert("steps", job.params.steps.to_string());
    vars.insert("cfg", format!("{}", job.params.true_cfg_scale));
    vars.insert("true_cfg_scale", format!("{}", job.params.true_cfg_scale));
    vars.insert("denoise", format!("{}", job.params.denoise));
    vars.insert("seed", job.params.seed.to_string());
    vars.insert("output_resolution", job.params.output_resolution.to_string());
    vars.insert("model", &job.params.model);
    vars.insert("width", width.to_string());
    vars.insert("height", height.to_string());
    vars.insert(
        "target_width",
        round_up_multiple(width, 32).to_string(),
    );
    vars.insert(
        "target_height",
        round_up_multiple(height, 32).to_string(),
    );
    vars.insert("window_x", job.window.bbox.x.to_string());
    vars.insert("window_y", job.window.bbox.y.to_string());
    vars.insert("window_width", width.to_string());
    vars.insert("window_height", height.to_string());
    vars.insert(
        "bbox",
        format!(
            "{},{},{},{}",
            job.window.bbox.x, job.window.bbox.y, job.window.bbox.width, job.window.bbox.height
        ),
    );
    vars.insert("window_index", job.window_index.to_string());
    vars.insert("window_count", job.window_count.to_string());
    vars.insert("region_id", job.window.region_ids.first().cloned().unwrap_or_default());
    vars.insert("region_ids", job.window.region_ids.join(","));
    vars.insert("kind", job.kind.as_str());
    vars.insert("media_id", job.media_id);
    vars.insert("media_path", job.media_path.to_string_lossy());
    vars.insert("full_width", job.full_width.to_string());
    vars.insert("full_height", job.full_height.to_string());
    vars.insert("merged", job.window.merged.to_string());
    // Default ComfyUI model file names used by the bundled workflow. They can
    // be overridden with qwen.comfyui_extra keys model_file/clip_file/vae_file
    // or with per-region settings.extra.
    vars.insert("model_file", "qwen_image_2.1_fp8_e4m3fn.safetensors");
    vars.insert("clip_file", "qwen_2.5_vl_7b_fp8_scaled.safetensors");
    vars.insert("vae_file", "qwen_image_vae.safetensors");
    vars.extend_extra(&job.config.qwen.comfyui_extra_as_map());
    vars.extend_extra(&job.window.settings.extra);
    vars
}

trait ExtraMap {
    fn comfyui_extra_as_map(&self) -> std::collections::HashMap<String, serde_json::Value>;
}

impl ExtraMap for QwenConfig {
    fn comfyui_extra_as_map(&self) -> std::collections::HashMap<String, serde_json::Value> {
        match &self.comfyui_extra {
            serde_json::Value::Object(map) => map
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            _ => Default::default(),
        }
    }
}

fn resolve_kind(regions: &[Region], window: &Window) -> RegionKind {
    window
        .region_ids
        .first()
        .and_then(|id| regions.iter().find(|region| &region.id == id))
        .map(|region| region.kind)
        .unwrap_or(RegionKind::Manual)
}

/// Runs the inpainting pipeline for one image.
///
/// Only enabled entries in `regions` are redrawn;
/// `shared_mask` is the post-processed union mask whose dimensions match
/// `original`. The pipeline plans windows, redraws each window with the
/// configured backend, aligns and tone-matches the result and pastes it only
/// under the window's own region masks.
pub async fn inpaint_media<F>(
    config: &AppConfig,
    media_id: &str,
    media_path: &Path,
    original: &DynamicImage,
    shared_mask: &GrayImage,
    regions: &[Region],
    progress: Option<F>,
) -> Result<(DynamicImage, InpaintReport)>
where
    F: Fn(usize, usize, &Window) + Send + Sync,
{
    let started = Instant::now();
    let (width, height) = original.dimensions();
    let mut base_rgb: RgbImage = original.to_rgb8();
    let has_alpha = original.color().has_alpha()
        && original.pixels().any(|(_, _, pixel)| pixel[3] != 255);

    let resized;
    let shared_mask = if shared_mask.dimensions() == (width, height) {
        shared_mask
    } else {
        resized = imageops::resize(shared_mask, width, height, FilterType::Nearest);
        &resized
    };
    let active_count = regions.iter().filter(|region| region.enabled).count();
    if active_count == 0 {
        bail!("no enabled regions to inpaint");
    }
    let windows = plan_windows(config, regions, width, height);
    if windows.is_empty() {
        bail!("no inpainting windows could be planned from the enabled regions");
    }
    let window_count = windows.len();
    let mut warnings = Vec::new();
    let mut onnx_provider = None;
    let (mut retried_windows, mut selected_retries, mut texture_windows) = (0, 0, 0);

    for (window_index, window) in windows.iter().enumerate() {
        if let Some(progress) = &progress {
            progress(window_index, window_count, window);
        }
        let bbox = window.bbox;
        if bbox.width == 0 || bbox.height == 0 {
            continue;
        }
        // Never feed an earlier window's edits back into another window.
        let crop = original.crop_imm(bbox.x, bbox.y, bbox.width, bbox.height).into_rgb8();
        let (cut, own, protected) = window_masks(regions, &window.region_ids, shared_mask, bbox);
        if own.pixels().all(|pixel| pixel[0] == 0) {
            warnings.push(format!("window {window_index} has an empty mask; skipped"));
            continue;
        }
        let kind = resolve_kind(regions, window);
        let params = effective_params(config, window, window_index);
        let job = WindowJob {
            config,
            media_id,
            media_path,
            window,
            window_index,
            window_count,
            kind,
            crop: &crop,
            mask: &cut,
            params,
            full_width: width,
            full_height: height,
        };
        // Validated exact texture needs neither a model nor a claimed execution provider.
        let texture = if config.qwen.backend.trim().eq_ignore_ascii_case("lama")
            && protected.is_none()
            && own == cut
            && own.iter().all(|&a| a == 0 || a == 255)
        {
            restoration::repeat(&crop, &own, restoration::bounds(&own))
        } else {
            None
        };
        let exact_texture = texture.is_some();
        let drawn = match if let Some(texture) = texture {
            texture_windows += 1;
            Ok(texture)
        } else {
            run_backend(&job, &own, &mut onnx_provider).await
        } {
            Ok(drawn) => drawn,
            Err(error) => {
                return Err(anyhow!(
                    "inpainting window {}/{} ({}x{} at {},{}): {error:#}",
                    window_index + 1,
                    window_count,
                    bbox.width,
                    bbox.height,
                    bbox.x,
                    bbox.y
                ));
            }
        };
        let drawn = if drawn.dimensions() == (bbox.width, bbox.height) {
            drawn
        } else {
            imageops::resize(&drawn, bbox.width, bbox.height, FilterType::Lanczos3)
        };
        let kept = drawn.enumerate_pixels().all(|(cx, cy, pixel)| {
            cut.get_pixel(cx, cy)[0] != 0 || crop.get_pixel(cx, cy) == pixel
        });
        let mut redrawn = if kept {
            drawn
        } else {
            tone::matched(&crop, &align::aligned(&crop, &drawn, &cut), &cut)
        };
        let mut alpha = own;
        // Split windows may overlap. Only the strongest coverage can win;
        // equal coverage still blends once, against the immutable source.
        for (a, all) in alpha.pixels_mut().zip(cut.pixels()) {
            if a[0] < all[0] {
                a[0] = 0;
            }
        }
        if let Some(protected) = &protected {
            feather_manual(&mut alpha, &crop, &cut, protected);
        }
        if onnx_provider.is_some() && !exact_texture {
            let bounds = restoration::bounds(&alpha);
            let mosaic = regions.iter().any(|r| r.kind == RegionKind::Mosaic && window.region_ids.contains(&r.id));
            let exact = alpha == cut && alpha.iter().all(|&a| a == 0 || a == 255);
            let assess = |candidate: &mut RgbImage| {
                if mosaic {
                    restoration::mosaic(&crop, &alpha, bounds, candidate);
                }
                // Score exactly the assigned coverage, not adjacent windows or a hard-edged preview.
                if exact {
                    crate::artifact_detector::inspect(&crop, candidate, &alpha)
                } else {
                    let mut blended = crop.clone();
                    composite(&mut blended, (0, 0), &crop, &alpha, candidate);
                    crate::artifact_detector::inspect(&crop, &blended, &alpha)
                }
            };
            let first = assess(&mut redrawn)?;
            if restoration::retry(&first) {
                retried_windows += 1;
                match crate::onnx::inpaint(&crop, &cut, &config.detection.device, true).await {
                    Ok((mut alternative, active)) => {
                        onnx_provider = Some(active);
                        if restoration::better(&first, &assess(&mut alternative)?) {
                            redrawn = alternative;
                            selected_retries += 1;
                        }
                    }
                    Err(error) => warnings.push(format!("LaMa retry failed for window {}: {error:#}; kept first result", window_index + 1)),
                }
            }
        }
        composite(&mut base_rgb, (bbox.x, bbox.y), &crop, &alpha, &redrawn);
    }
    let output = if has_alpha {
        let mut rgba = RgbaImage::new(width, height);
        for (x, y, pixel) in base_rgb.enumerate_pixels() {
            let alpha = original.get_pixel(x, y)[3];
            rgba.put_pixel(x, y, image::Rgba([pixel[0], pixel[1], pixel[2], alpha]));
        }
        DynamicImage::ImageRgba8(rgba)
    } else {
        DynamicImage::ImageRgb8(base_rgb)
    };

    if onnx_provider == Some("cpu") && config.detection.device.trim().to_ascii_lowercase().starts_with("cuda") {
        warnings.push(tr!("CUDA unavailable. LaMa Manga ran on CPU.", "CUDA недоступна. LaMa Manga выполнена на CPU.").into());
    }
    let report = InpaintReport {
        media_id: media_id.to_string(),
        version_id: None,
        artifact_score: None,
        output_path: PathBuf::new(),
        windows: windows.len(),
        regions: active_count,
        backend: config.qwen.backend.clone(),
        onnx_provider: onnx_provider.map(str::to_owned),
        retried_windows,
        selected_retries,
        texture_windows,
        duration_ms: started.elapsed().as_millis(),
        warnings,
    };
    Ok((output, report))
}

// Mirror mask::region_mask directly in the ROI, without a page-sized copy per region.
fn window_masks(
    regions: &[Region],
    ids: &[String],
    shared: &GrayImage,
    bbox: BBox,
) -> (GrayImage, GrayImage, Option<GrayImage>) {
    let mut cut = GrayImage::new(bbox.width, bbox.height);
    let mut own = GrayImage::new(bbox.width, bbox.height);
    let mut protected = regions.iter().any(|r| {
        r.enabled && r.kind == RegionKind::Manual && ids.contains(&r.id)
    }).then(|| GrayImage::new(bbox.width, bbox.height));
    for region in regions.iter().filter(|r| r.enabled) {
        let assigned = ids.contains(&region.id);
        let manual = region.kind == RegionKind::Manual;
        // Polygon rasterization takes precedence even over a cached private mask.
        let polygon = if region.polygon.as_ref().is_some_and(|p| !p.is_empty()) {
            if region.bbox.right() <= bbox.x || region.bbox.bottom() <= bbox.y
                || bbox.right() <= region.bbox.x || bbox.bottom() <= region.bbox.y
            {
                continue;
            }
            Some(mask::region_mask(region, shared))
        } else {
            None
        };
        let private = polygon.as_ref().or_else(|| {
            region.mask.as_ref().filter(|m| m.dimensions() == shared.dimensions())
        });
        let bounds = if private.is_some() {
            bbox
        } else {
            crate::state::clamp_bbox(region.bbox, shared.width(), shared.height())
        };
        for y in bbox.y.max(bounds.y)..bbox.bottom().min(bounds.bottom()) {
            for x in bbox.x.max(bounds.x)..bbox.right().min(bounds.right()) {
                let value = match private {
                    Some(m) => m.get_pixel(x, y)[0],
                    None if manual => 255,
                    None => shared.get_pixel(x, y)[0],
                };
                if value == 0 {
                    continue;
                }
                let (u, v) = (x - bbox.x, y - bbox.y);
                let all = cut.get_pixel_mut(u, v);
                all[0] = all[0].max(value);
                if assigned {
                    let local = own.get_pixel_mut(u, v);
                    local[0] = local[0].max(value);
                }
                if !manual || !assigned {
                    if let Some(mask) = &mut protected {
                        mask.put_pixel(u, v, Luma([255]));
                    }
                }
            }
        }
    }
    (cut, own, protected)
}

// One inner pixel only. Require two clean, locally consistent samples outside
// and solid support inward. Never soften an existing ramp or a detected bar.
fn feather_manual(alpha: &mut GrayImage, crop: &RgbImage, cut: &GrayImage, protected: &GrayImage) {
    let delta = |a: &Rgb<u8>, b: &Rgb<u8>| {
        (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap()
    };
    for (x, y, a) in alpha.enumerate_pixels_mut() {
        if a[0] != 255 || protected.get_pixel(x, y)[0] != 0 {
            continue;
        }
        let p = crop.get_pixel(x, y);
        if p.0.iter().all(|&c| c <= 16) || p.0.iter().all(|&c| c >= 239) {
            continue;
        }
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let at = |n: i32| (x.wrapping_add_signed(dx * n), y.wrapping_add_signed(dy * n));
            let (u, v) = at(1);
            let (s, t) = at(2);
            let (i, j) = at(-2);
            if s >= cut.width() || t >= cut.height() || i >= cut.width() || j >= cut.height()
                || cut.get_pixel(u, v)[0] != 0 || cut.get_pixel(s, t)[0] != 0
                || cut.get_pixel(i, j)[0] != 255
            {
                continue;
            }
            let (ix, iy) = at(-1);
            if cut.get_pixel(ix, iy)[0] != 255 {
                continue;
            }
            let outside = crop.get_pixel(u, v);
            let contrast = delta(p, outside).max(delta(outside, crop.get_pixel(s, t)));
            // Fade the original's contribution from 1/2 to zero across a 32-level edge.
            a[0] = a[0].min(128 + contrast.saturating_mul(4).min(127));
        }
    }
}

/// Composite a crop into `image` using straight 8-bit coverage. The three crop
/// buffers must match and fit at `origin`. Zero coverage leaves prior edits alone.
pub fn composite(
    image: &mut RgbImage,
    origin: (u32, u32),
    original: &RgbImage,
    mask: &GrayImage,
    redrawn: &RgbImage,
) {
    for (x, y, pixel) in mask.enumerate_pixels() {
        let a = u32::from(pixel[0]);
        if a == 0 {
            continue;
        }
        let src = original.get_pixel(x, y);
        let dst = redrawn.get_pixel(x, y);
        let rgb = Rgb(std::array::from_fn(|i| {
            ((u32::from(src[i]) * (255 - a) + u32::from(dst[i]) * a + 127) / 255) as u8
        }));
        image.put_pixel(origin.0 + x, origin.1 + y, rgb);
    }
}

async fn run_backend(job: &WindowJob<'_>, own_mask: &GrayImage, provider: &mut Option<&'static str>) -> Result<RgbImage> {
    match job.config.qwen.backend.trim().to_ascii_lowercase().as_str() {
        "" | "fill" | "preview" => Ok(fill_backend(job.crop, job.mask)),
        "lama" => {
            let (drawn, active) = crate::onnx::inpaint(job.crop, job.mask, &job.config.detection.device, false).await?;
            *provider = Some(active);
            Ok(drawn)
        }
        "native" | "qwen" | "qwen-native" | "qwen_native" | "sd" | "diffusion" => {
            native_backend(job).await
        }
        "comfyui" | "comfy" => comfyui_backend(job, own_mask).await,
        "command" | "cmd" | "script" => command_backend(job, own_mask).await,
        other => bail!(
            "unknown Inpaint backend {other:?}; expected lama, native, fill, comfyui or command"
        ),
    }
}

/// Runs the local Qwen-Image 2.1 Uncensored model through stable-diffusion.cpp.
/// The SDK call is blocking, so it runs on Tokio's blocking pool; its context
/// stays cached across windows and jobs.
async fn native_backend(job: &WindowJob<'_>) -> Result<RgbImage> {
    let mut extra = serde_json::Map::new();
    if let serde_json::Value::Object(map) = &job.config.qwen.comfyui_extra {
        extra.extend(map.clone());
    }
    for (key, value) in &job.window.settings.extra {
        extra.insert(key.clone(), value.clone());
    }
    let request = crate::qwen_native::NativeRequest {
        crop: job.crop.clone(),
        prompt: job.params.prompt.clone(),
        negative_prompt: job.params.negative_prompt.clone(),
        steps: job.params.steps,
        true_cfg_scale: job.params.true_cfg_scale,
        denoise: job.params.denoise,
        seed: job.params.seed,
        output_resolution: job.params.output_resolution,
        extra,
    };
    let guard = crate::quality::MODEL_GATE.lock().await;
    tokio::task::spawn_blocking(move || {
        // Cancellation of the async caller cannot stop a running native call.
        let _guard = guard;
        crate::qwen_native::generate(request)
    })
        .await
        .context("native Qwen-Image 2.1 task panicked")?
}

/// Nearest-colour fill followed by a few smoothing passes inside the mask.
/// It is fast, dependency-free and intended as a preview / fallback backend.
pub fn fill_backend(crop: &RgbImage, mask: &GrayImage) -> RgbImage {
    let (width, height) = crop.dimensions();
    if width == 0 || height == 0 {
        return crop.clone();
    }
    let mut out = crop.clone();
    let mut known = vec![false; (width * height) as usize];
    let mut queue = VecDeque::new();
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            if mask.get_pixel(x, y)[0] == 0 {
                known[index] = true;
                queue.push_back((x, y));
            }
        }
    }
    if queue.is_empty() {
        return out;
    }
    let mut filled = vec![[0u8; 3]; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            filled[(y * width + x) as usize] = crop.get_pixel(x, y).0;
        }
    }
    let mut is_known = known.clone();
    while let Some((x, y)) = queue.pop_front() {
        let color = filled[(y * width + x) as usize];
        for (nx, ny) in neighbours4(x, y, width, height) {
            let index = (ny * width + nx) as usize;
            if !is_known[index] {
                is_known[index] = true;
                filled[index] = color;
                queue.push_back((nx, ny));
            }
        }
    }

    // Smooth only masked pixels, keeping unmasked pixels intact.
    for _ in 0..6 {
        let previous = filled.clone();
        for y in 1..height.saturating_sub(1) {
            for x in 1..width.saturating_sub(1) {
                if mask.get_pixel(x, y)[0] == 0 {
                    continue;
                }
                let mut sum = [0u32; 3];
                let mut count = 0u32;
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let nx = (x as i32 + dx) as u32;
                    let ny = (y as i32 + dy) as u32;
                    let color = previous[(ny * width + nx) as usize];
                    for c in 0..3 {
                        sum[c] += color[c] as u32;
                    }
                    count += 1;
                }
                if count > 0 {
                    filled[(y * width + x) as usize] = [
                        (sum[0] / count) as u8,
                        (sum[1] / count) as u8,
                        (sum[2] / count) as u8,
                    ];
                }
            }
        }
    }
    for y in 0..height {
        for x in 0..width {
            if mask.get_pixel(x, y)[0] != 0 {
                let color = filled[(y * width + x) as usize];
                out.put_pixel(x, y, Rgb(color));
            }
        }
    }
    out
}

fn neighbours4(x: u32, y: u32, width: u32, height: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(4);
    if x > 0 {
        out.push((x - 1, y));
    }
    if y > 0 {
        out.push((x, y - 1));
    }
    if x + 1 < width {
        out.push((x + 1, y));
    }
    if y + 1 < height {
        out.push((x, y + 1));
    }
    out
}

fn encode_png(image: &DynamicImage) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    image.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)?;
    Ok(bytes)
}

async fn comfyui_backend(job: &WindowJob<'_>, own_mask: &GrayImage) -> Result<RgbImage> {
    let qwen = &job.config.qwen;
    let timeout = Duration::from_secs(qwen.comfyui_timeout_secs.max(5));
    tokio::time::timeout(timeout, comfyui_backend_inner(job, own_mask))
        .await
        .map_err(|_| anyhow!("ComfyUI request timed out after {}s", timeout.as_secs()))?
}

async fn comfyui_backend_inner(job: &WindowJob<'_>, own_mask: &GrayImage) -> Result<RgbImage> {
    let qwen = &job.config.qwen;
    let base = qwen.comfyui_url.trim_end_matches('/').to_string();
    if base.is_empty() {
        bail!("qwen.comfyui_url is empty");
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()?;
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(map) = qwen.comfyui_extra.get("headers").and_then(|v| v.as_object()) {
        for (key, value) in map {
            if let (Ok(name), Some(text)) = (
                reqwest::header::HeaderName::from_bytes(key.as_bytes()),
                value.as_str(),
            ) {
                headers.insert(name, reqwest::header::HeaderValue::from_str(text)?);
            }
        }
    }

    let target_width = round_up_multiple(job.crop.width(), 32);
    let target_height = round_up_multiple(job.crop.height(), 32);
    let image_for_upload = if (target_width, target_height) != job.crop.dimensions() {
        imageops::resize(job.crop, target_width, target_height, FilterType::Lanczos3)
    } else {
        job.crop.clone()
    };
    let mask_for_upload = if (target_width, target_height) != own_mask.dimensions() {
        imageops::resize(
            own_mask,
            target_width,
            target_height,
            FilterType::Nearest,
        )
    } else {
        own_mask.clone()
    };

    let stem = format!(
        "censor_{}_{}",
        &job.media_id[..job.media_id.len().min(8)],
        job.window_index
    );
    let image_name = format!("{stem}_image.png");
    let mask_name = format!("{stem}_mask.png");
    upload_file(
        &client,
        &format!("{base}/upload/image"),
        &headers,
        &image_name,
        encode_png(&DynamicImage::ImageRgb8(image_for_upload))?,
    )
    .await?;
    upload_file(
        &client,
        &format!("{base}/upload/image"),
        &headers,
        &mask_name,
        encode_png(&DynamicImage::ImageLuma8(mask_for_upload))?,
    )
    .await?;

    let template = if let Some(json) = qwen
        .comfyui_workflow_json
        .as_deref()
        .map(str::trim)
        .filter(|json| !json.is_empty())
    {
        json.to_string()
    } else if let Some(path) = &qwen.comfyui_workflow {
        std::fs::read_to_string(path)
            .with_context(|| format!("failed to read ComfyUI workflow {}", path.display()))?
    } else {
        DEFAULT_COMFY_WORKFLOW.to_string()
    };
    let mut vars = base_vars(job);
    vars.insert("image", &image_name);
    vars.insert("mask", &mask_name);
    let rendered = vars.render(&template);
    let workflow: serde_json::Value = serde_json::from_str(&rendered)
        .context("ComfyUI workflow is not valid JSON after placeholder substitution")?;

    let client_id = uuid::Uuid::new_v4().to_string();
    let response = client
        .post(format!("{base}/prompt"))
        .headers(headers.clone())
        .json(&serde_json::json!({
            "prompt": workflow,
            "client_id": client_id,
        }))
        .send()
        .await
        .context("ComfyUI /prompt request failed")?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("ComfyUI /prompt returned {status}: {}", truncate(&text, 1200));
    }
    let prompt_body: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("ComfyUI /prompt returned invalid JSON: {}", truncate(&text, 300)))?;
    if let Some(node_errors) = prompt_body.get("node_errors").and_then(|v| v.as_object()) {
        if !node_errors.is_empty() {
            bail!(
                "ComfyUI rejected workflow: {}",
                truncate(&serde_json::to_string(&node_errors).unwrap_or_default(), 1200)
            );
        }
    }
    let prompt_id = prompt_body
        .get("prompt_id")
        .and_then(|value| value.as_str())
        .ok_or_else(|| anyhow!("ComfyUI /prompt response has no prompt_id: {}", truncate(&text, 500)))?
        .to_string();

    let poll = Duration::from_millis(qwen.comfyui_poll_interval_ms.clamp(100, 10_000));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(qwen.comfyui_timeout_secs.max(5));
    let image_ref = loop {
        tokio::time::sleep(poll).await;
        if tokio::time::Instant::now() > deadline {
            bail!("ComfyUI prompt {prompt_id} did not finish before the timeout");
        }
        let response = client
            .get(format!("{base}/history/{prompt_id}"))
            .headers(headers.clone())
            .send()
            .await
            .context("ComfyUI /history request failed")?;
        if !response.status().is_success() {
            continue;
        }
        let history: serde_json::Value = response.json().await.unwrap_or_default();
        let Some(entry) = history.get(&prompt_id) else {
            continue;
        };
        if let Some(status) = entry.get("status") {
            let status_str = status
                .get("status_str")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            if status_str == "error" {
                let detail = status
                    .get("messages")
                    .map(|messages| truncate(&messages.to_string(), 1500))
                    .unwrap_or_default();
                bail!("ComfyUI workflow failed: {detail}");
            }
        }
        if let Some(outputs) = entry.get("outputs").and_then(|v| v.as_object()) {
            let mut found = None;
            for node in outputs.values() {
                if let Some(images) = node.get("images").and_then(|v| v.as_array()) {
                    for image in images {
                        let filename = image.get("filename").and_then(|v| v.as_str());
                        if let Some(filename) = filename {
                            found = Some((
                                filename.to_string(),
                                image
                                    .get("subfolder")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or_default()
                                    .to_string(),
                                image
                                    .get("type")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("output")
                                    .to_string(),
                            ));
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            if let Some(found) = found {
                break found;
            }
            let completed = entry
                .get("status")
                .and_then(|status| status.get("completed"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if completed {
                bail!("ComfyUI workflow completed without producing an image");
            }
        }
    };
    let (filename, subfolder, kind) = image_ref;
    let response = client
        .get(format!("{base}/view"))
        .headers(headers)
        .query(&[
            ("filename", filename.as_str()),
            ("subfolder", subfolder.as_str()),
            ("type", kind.as_str()),
        ])
        .send()
        .await
        .context("ComfyUI /view request failed")?;
    let status = response.status();
    let bytes = response.bytes().await?;
    if !status.is_success() {
        bail!(
            "ComfyUI /view returned {status}: {}",
            truncate(&String::from_utf8_lossy(&bytes), 600)
        );
    }
    let decoded = image::load_from_memory(&bytes)
        .context("failed to decode ComfyUI output image")?
        .to_rgb8();
    Ok(decoded)
}

async fn upload_file(
    client: &reqwest::Client,
    url: &str,
    headers: &reqwest::header::HeaderMap,
    filename: &str,
    bytes: Vec<u8>,
) -> Result<()> {
    let part = reqwest::multipart::Part::bytes(bytes)
        .file_name(filename.to_string())
        .mime_str("image/png")?;
    let form = reqwest::multipart::Form::new()
        .text("overwrite", "true")
        .part("image", part);
    let response = client
        .post(url)
        .headers(headers.clone())
        .multipart(form)
        .send()
        .await
        .with_context(|| format!("ComfyUI upload to {url} failed"))?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("ComfyUI {url} returned {status}: {}", truncate(&text, 600));
    }
    Ok(())
}

fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max).collect();
        out.push('…');
        out
    }
}

#[derive(Serialize)]
struct CommandMeta<'a> {
    media_id: &'a str,
    media_path: String,
    window_index: usize,
    window_count: usize,
    window: &'a Window,
    kind: &'a str,
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
    prompt: &'a str,
    negative_prompt: &'a str,
    steps: u32,
    true_cfg_scale: f32,
    denoise: f32,
    seed: i64,
    output_resolution: u32,
    model: &'a str,
    full_width: u32,
    full_height: u32,
    extra: serde_json::Value,
}

async fn command_backend(job: &WindowJob<'_>, own_mask: &GrayImage) -> Result<RgbImage> {
    let qwen = &job.config.qwen;
    let command = qwen.command.trim();
    if command.is_empty() {
        bail!("qwen.command is empty; set qwen.backend to \"fill\" for previews or configure a command");
    }
    let timeout = Duration::from_secs(qwen.command_timeout_secs.max(5));
    let temp = tempfile::tempdir().context("failed to create command backend temp dir")?;
    let input_path = temp.path().join("input.png");
    let mask_path = temp.path().join("mask.png");
    let meta_path = temp.path().join("meta.json");
    let output_path = temp.path().join("output.png");
    job.crop
        .save_with_format(&input_path, ImageFormat::Png)
        .context("failed to write command input image")?;
    own_mask
        .save_with_format(&mask_path, ImageFormat::Png)
        .context("failed to write command mask")?;
    let mut vars = base_vars(job);
    vars.insert("image", input_path.to_string_lossy());
    vars.insert("mask", mask_path.to_string_lossy());
    vars.insert("output", output_path.to_string_lossy());
    vars.insert("meta", meta_path.to_string_lossy());
    vars.insert("temp_dir", temp.path().to_string_lossy());
    let width = job.crop.width();
    let height = job.crop.height();
    vars.insert("target_width", round_up_multiple(width, 32).to_string());
    vars.insert("target_height", round_up_multiple(height, 32).to_string());
    let meta = CommandMeta {
        media_id: job.media_id,
        media_path: job.media_path.to_string_lossy().into_owned(),
        window_index: job.window_index,
        window_count: job.window_count,
        window: job.window,
        kind: job.kind.as_str(),
        width,
        height,
        target_width: round_up_multiple(width, 32),
        target_height: round_up_multiple(height, 32),
        prompt: &job.params.prompt,
        negative_prompt: &job.params.negative_prompt,
        steps: job.params.steps,
        true_cfg_scale: job.params.true_cfg_scale,
        denoise: job.params.denoise,
        seed: job.params.seed,
        output_resolution: job.params.output_resolution,
        model: &job.params.model,
        full_width: job.full_width,
        full_height: job.full_height,
        extra: vars.to_json(),
    };
    std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta)?)?;

    let program = vars.render(command);
    let args = vars.render_args(&qwen.command_args);
    let mut process = tokio::process::Command::new(&program);
    process.args(&args).kill_on_drop(true);
    if let Some(parent) = job.media_path.parent() {
        process.current_dir(parent);
    }
    let output = tokio::time::timeout(timeout, process.output())
        .await
        .map_err(|_| {
            anyhow!(
                "command backend timed out after {}s: {}",
                timeout.as_secs(),
                program
            )
        })?
        .with_context(|| format!("failed to start command backend: {program}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "command backend exited with {}: {}",
            output.status,
            truncate(&format!("{stderr}\n{stdout}"), 1500)
        );
    }
    if !output_path.is_file() {
        bail!(
            "command backend did not write {} (args: {})",
            output_path.display(),
            args.join(" ")
        );
    }
    let decoded = crate::media::decode_image(&output_path)
        .context("failed to decode command backend output")?
        .to_rgb8();
    Ok(decoded)
}

/// Saves the processed image using the output settings. Returns the written
/// path together with the format.
pub fn save_output(config: &AppConfig, image: &DynamicImage, path: &Path) -> Result<()> {
    // Encode beside the destination, then replace its directory entry. Never
    // truncate a previous result (or a hard-linked source) while encoding.
    let parent = path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let temp = tempfile::tempdir_in(parent)?;
    let staged = temp.path().join(path.file_name().context("missing output filename")?);
    encode_output(config, image, &staged)?;
    std::fs::rename(staged, path).with_context(|| format!("failed to replace {}", path.display()))
}

pub(crate) fn encode_output(config: &AppConfig, image: &DynamicImage, path: &Path) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let rgb = image.to_rgb8();
            let file = std::fs::File::create(path)
                .with_context(|| format!("failed to create {}", path.display()))?;
            let mut writer = std::io::BufWriter::new(file);
            let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
                &mut writer,
                config.output.jpeg_quality.clamp(1, 100),
            );
            encoder.encode_image(&rgb)?;
            use std::io::Write as _;
            writer.flush()?;
        }
        "png" => image
            .save_with_format(path, ImageFormat::Png)
            .with_context(|| format!("failed to save {}", path.display()))?,
        "webp" => image
            .save_with_format(path, ImageFormat::WebP)
            .with_context(|| format!("failed to save {}", path.display()))?,
        "bmp" => image
            .save_with_format(path, ImageFormat::Bmp)
            .with_context(|| format!("failed to save {}", path.display()))?,
        "tiff" | "tif" => image
            .save_with_format(path, ImageFormat::Tiff)
            .with_context(|| format!("failed to save {}", path.display()))?,
        "gif" => image
            .save_with_format(path, ImageFormat::Gif)
            .with_context(|| format!("failed to save {}", path.display()))?,
        other => bail!("unsupported output format {other:?}"),
    }
    Ok(())
}

/// Prepares the exact list of enabled regions and the shared mask for a
/// media file. Shared between the engine and tests.
pub fn build_region_inputs(
    media: &crate::types::MediaFile,
    shared_mask: &GrayImage,
) -> (Vec<Region>, GrayImage) {
    let mut regions = Vec::new();
    for region in &media.regions {
        if region.enabled {
            let mut region = region.clone();
            let region_mask = mask::region_mask(&region, shared_mask);
            region.mask = Some(region_mask);
            regions.push(region);
        }
    }
    let regions = regions;
    let mask = mask::enabled_mask(&regions, shared_mask);
    (regions, mask)
}

/// Settings helper used by MCP/UI when patching region fields.
pub fn merge_settings(
    base: &RegionSettings,
    patch: &RegionSettingsPatch,
) -> RegionSettings {
    let mut out = base.clone();
    if patch.clear_negative_prompt {
        out.negative_prompt = None;
    } else if let Some(value) = &patch.negative_prompt {
        out.negative_prompt = Some(value.clone());
    }
    if let Some(value) = patch.steps {
        out.steps = Some(value);
    }
    if let Some(value) = patch.true_cfg_scale {
        out.true_cfg_scale = Some(value);
    }
    if let Some(value) = patch.denoise {
        out.denoise = Some(value);
    }
    if let Some(value) = patch.seed {
        out.seed = Some(value);
    }
    if let Some(value) = patch.output_resolution {
        out.output_resolution = Some(value);
    }
    if let Some(value) = patch.window_context {
        out.window_context = Some(value);
    }
    if let Some(value) = patch.merge_windows {
        out.merge_windows = Some(value);
    }
    if patch.clear_model {
        out.model = None;
    } else if let Some(value) = &patch.model {
        out.model = Some(value.clone());
    }
    if let Some(extra) = &patch.extra {
        if let Some(map) = extra.as_object() {
            for (key, value) in map {
                if value.is_null() {
                    out.extra.remove(key);
                } else {
                    out.extra.insert(key.clone(), value.clone());
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RegionSettingsPatch {
    pub negative_prompt: Option<String>,
    pub clear_negative_prompt: bool,
    pub steps: Option<u32>,
    pub true_cfg_scale: Option<f32>,
    pub denoise: Option<f32>,
    pub seed: Option<i64>,
    pub output_resolution: Option<u32>,
    pub window_context: Option<u32>,
    pub merge_windows: Option<bool>,
    pub model: Option<String>,
    pub clear_model: bool,
    pub extra: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AppConfig, BBox, Region, RegionKind, Window};

    #[tokio::test]
    async fn exact_texture_needs_no_model_and_keeps_context() {
        let reference = RgbImage::from_fn(96, 96, |x, y| Rgb([((x + y) % 5 * 40) as u8; 3]));
        let mask = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if (32..64).contains(&x) && (32..64).contains(&y) { 255 } else { 0 }])
        });
        let source = RgbImage::from_fn(96, 96, |x, y| {
            if mask[(x, y)][0] > 0 { Rgb([0; 3]) } else { reference[(x, y)] }
        });
        let region = Region::new(RegionKind::BlackBar, BBox { x: 32, y: 32, width: 32, height: 32 });
        let mut config = AppConfig::default();
        config.qwen.backend = "lama".into();
        config.qwen.window_context = 32;
        // An inference attempt would fail rather than depend on installed model/runtime files.
        config.detection.device = "invalid".into();
        let (output, report) = inpaint_media(
            &config, "texture", Path::new("texture.png"), &DynamicImage::ImageRgb8(source),
            &mask, &[region], None::<fn(usize, usize, &Window)>,
        ).await.unwrap();
        assert_eq!(output.to_rgb8(), reference);
        assert_eq!(report.onnx_provider, None);
        assert_eq!((report.texture_windows, report.retried_windows), (1, 0));
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn saving_replaces_only_the_output_entry() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source.png");
        let output = dir.path().join("output.png");
        std::fs::write(&source, b"original").unwrap();
        std::fs::hard_link(&source, &output).unwrap();
        let page = DynamicImage::new_rgb8(5, 6);
        save_output(&AppConfig::default(), &page, &output).unwrap();
        assert_eq!(std::fs::read(&source).unwrap(), b"original");
        assert_eq!(image::image_dimensions(&output).unwrap(), (5, 6));
    }

    #[test]
    fn bundled_workflow_placeholders_are_supported() {
        let keys = [
            "image",
            "mask",
            "model_file",
            "clip_file",
            "vae_file",
            "prompt",
            "negative_prompt",
            "seed",
            "steps",
            "cfg",
            "denoise",
        ];
        let mut vars = TemplateVars::new();
        for key in keys {
            vars.insert(key, "1");
        }
        let rendered = vars.render(DEFAULT_COMFY_WORKFLOW);
        assert!(!rendered.contains("{{"), "unresolved placeholder: {rendered}");
        let value: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(value["1"]["inputs"]["image"], "1");
    }

    #[test]
    fn continuous_coverage_is_exact_and_does_not_accumulate() {
        let crop = RgbImage::from_pixel(256, 1, Rgb([0, 255, 40]));
        let drawn = RgbImage::from_pixel(256, 1, Rgb([255, 0, 140]));
        let mask = GrayImage::from_fn(256, 1, |x, _| Luma([x as u8]));
        let mut out = RgbImage::from_pixel(258, 3, Rgb([7; 3]));
        for _ in 0..2 {
            composite(&mut out, (1, 1), &crop, &mask, &drawn);
        }
        for (x, y, p) in out.enumerate_pixels() {
            if y == 1 && (2..=256).contains(&x) {
                let a = x - 1;
                assert_eq!(p.0, [a as u8, (255 - a) as u8, (40 + (100 * a + 127) / 255) as u8]);
            } else {
                assert_eq!(p.0, [7; 3]);
            }
        }
    }

    #[test]
    fn manual_feather_is_inward_and_rejects_bars_and_other_windows() {
        let roi = BBox { x: 0, y: 0, width: 16, height: 16 };
        let manual = Region::new(RegionKind::Manual, BBox { x: 4, y: 4, width: 8, height: 8 });
        let mut bar = Region::new(RegionKind::BlackBar, roi);
        let mut private = GrayImage::new(16, 16);
        private.put_pixel(4, 6, Luma([255]));
        private.put_pixel(12, 7, Luma([10]));
        bar.mask = Some(private);
        let mut disabled = Region::new(RegionKind::WhiteBar, roi);
        disabled.enabled = false;
        let shared = GrayImage::from_pixel(16, 16, Luma([255]));
        let ids = [manual.id.clone()];
        let (cut, mut own, protected) = window_masks(&[manual, bar, disabled], &ids, &shared, roi);
        assert_eq!(cut.get_pixel(0, 0)[0], 0);
        assert_eq!(cut.get_pixel(12, 7)[0], 10);
        assert_eq!(own.get_pixel(12, 7)[0], 0);
        let mut crop = RgbImage::from_pixel(16, 16, Rgb([120; 3]));
        crop.put_pixel(4, 7, Rgb([0; 3]));
        crop.put_pixel(4, 8, Rgb([255; 3]));
        crop.put_pixel(4, 9, Rgb([136; 3]));
        feather_manual(&mut own, &crop, &cut, &protected.unwrap());
        assert_eq!(own.get_pixel(3, 5)[0], 0);
        assert_eq!(own.get_pixel(4, 5)[0], 128);
        assert_eq!(own.get_pixel(5, 5)[0], 255);
        assert_eq!(own.get_pixel(4, 9)[0], 192);
        for (x, y) in [(4, 6), (4, 7), (4, 8), (11, 7)] {
            assert_eq!(own.get_pixel(x, y)[0], 255);
        }
    }

    #[tokio::test]
    async fn polygon_preserves_exterior_even_inside_bbox() {
        let mut config = AppConfig::default();
        config.qwen.backend = "fill".into();
        let mut region = Region::new(RegionKind::Manual, BBox { x: 8, y: 8, width: 33, height: 33 });
        region.polygon = Some(vec![[8, 8], [40, 8], [8, 40]]);
        let shared = GrayImage::new(64, 64);
        region.mask = Some(GrayImage::from_pixel(64, 64, Luma([255])));
        let expected = mask::region_mask(&region, &shared);
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(64, 64, |x, y| {
            if (x, y) == (35, 35) {
                // A rectangle fill would erase this mark outside the triangle.
                Rgb([50, 80, 110])
            } else {
                Rgb([if expected.get_pixel(x, y)[0] == 0 { 180 } else { 0 }; 3])
            }
        }));
        let (out, _) = inpaint_media(&config, "triangle", Path::new("triangle.png"), &image,
            &shared, &[region], None::<fn(usize, usize, &Window)>).await.unwrap();
        assert_eq!(out.get_pixel(12, 12)[0], 180);
        assert_eq!(expected.get_pixel(35, 35)[0], 0);
        for (x, y, p) in expected.enumerate_pixels() {
            if p[0] == 0 {
                assert_eq!(out.get_pixel(x, y), image.get_pixel(x, y));
            }
        }
    }

    #[test]
    fn fill_removes_mask_but_keeps_outside() {
        let mut crop = RgbImage::from_pixel(32, 32, Rgb([200, 100, 50]));
        let mut mask = GrayImage::new(32, 32);
        for y in 12..20 {
            for x in 12..20 {
                crop.put_pixel(x, y, Rgb([0, 0, 0]));
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let out = fill_backend(&crop, &mask);
        assert_eq!(out.get_pixel(0, 0), &Rgb([200, 100, 50]));
        assert_eq!(out.get_pixel(15, 15), &Rgb([200, 100, 50]));
    }

    #[tokio::test]
    async fn inpaint_with_fill_backend_produces_image() {
        let mut config = AppConfig::default();
        config.qwen.backend = "fill".into();
        config.qwen.merge_windows = false;
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(128, 128, Rgb([10, 20, 30])));
        let mut mask = GrayImage::new(128, 128);
        for y in 40..60 {
            for x in 40..60 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let bbox = BBox { x: 40, y: 40, width: 20, height: 20 };
        let region = Region::new(RegionKind::BlackBar, bbox);
        let (out, report) = inpaint_media(
            &config,
            "test",
            Path::new("test.png"),
            &image,
            &mask,
            &[region],
            None::<fn(usize, usize, &Window)>,
        )
        .await
        .unwrap();
        assert_eq!(report.windows, 1);
        assert_eq!(out.dimensions(), (128, 128));
    }
}
