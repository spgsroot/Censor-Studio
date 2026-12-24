//! Portable ONNX sessions. Only load libraries beside the executable.
use std::{
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
};

use anyhow::{Context, Result, ensure};
use image::{
    GrayImage, Rgb, RgbImage,
    imageops::{FilterType, resize},
};
use ort::{
    environment::Environment,
    ep,
    session::{Session, SessionInputValue},
    value::{DynValue, Tensor},
};

use crate::runtime;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Provider {
    Cpu,
    Cuda(i32),
    CoreMl,
}

impl Provider {
    fn select(spec: &str) -> Result<Self> {
        let spec = spec.trim().to_ascii_lowercase();
        let requested = match spec.as_str() {
            "cpu" => return Ok(Self::Cpu),
            "" | "auto" if cfg!(all(target_os = "macos", target_arch = "aarch64")) => {
                return Ok(Self::CoreMl);
            }
            "" | "auto" => None,
            "cuda" => Some(0),
            other => Some(
                other
                    .strip_prefix("cuda:")
                    .context("expected auto, cpu, cuda or cuda:N")?
                    .parse::<i32>()
                    .ok()
                    .filter(|n| *n >= 0)
                    .context("invalid CUDA device index")?,
            ),
        };
        #[cfg(windows)]
        let device = crate::qwen_native::cuda_device(requested);
        #[cfg(not(windows))]
        let device = (cfg!(target_os = "linux")
            && (Path::new("/dev/nvidiactl").exists() || Path::new("/dev/dxg").exists()))
        .then_some(requested.unwrap_or(0));
        Ok(device.map_or(Self::Cpu, Self::Cuda))
    }

    fn dispatch(self, model: &Path) -> Result<ep::ExecutionProviderDispatch> {
        Ok(match self {
            Self::Cpu => ep::CPU::default().with_arena_allocator(false).build(),
            Self::CoreMl => {
                let mut provider = ep::CoreML::default()
                    .with_model_format(ep::coreml::ModelFormat::MLProgram)
                    .with_compute_units(ep::coreml::ComputeUnits::All)
                    .with_static_input_shapes(true);
                if let Some(dir) = lama_cache_dir(model) {
                    provider = provider.with_model_cache_dir(dir.display());
                }
                provider.build()
            }
            Self::Cuda(id) => {
                preload_cuda()?;
                ep::CUDA::default()
                    .with_device_id(id)
                    .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
                    .with_conv_max_workspace(false)
                    .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                    .with_tf32(false)
                    .build()
            }
        }
        .error_on_failure())
    }
}

// Core ML's graph key alone can survive a change of weights. Cache only the
// self-contained LaMa graph, under its full digest, never external detector data.
fn lama_cache_dir(model: &Path) -> Option<PathBuf> {
    use sha2::{Digest, Sha256};
    if runtime::lama_path().as_deref() != Some(model) {
        return None;
    }
    let home = std::env::home_dir()?;
    let mut hash = Sha256::new();
    std::io::copy(&mut std::fs::File::open(model).ok()?, &mut hash).ok()?;
    let dir = home
        .join("Library/Caches/censor-studio/coreml")
        .join(format!("{:x}", hash.finalize()));
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn preload_cuda() -> Result<()> {
    // CUDA providers load several dependencies lazily. Do not rely on PATH or the working directory.
    static READY: LazyLock<Result<(), String>> = LazyLock::new(|| {
        let lib = runtime::onnx_library().ok_or("missing ONNX Runtime")?;
        let dir = lib.parent().unwrap();
        #[cfg(windows)]
        let extra = [
            "nvJitLink_130_0.dll",
            "nvrtc-builtins64_130.dll",
            "nvrtc64_130_0.dll",
            "curand64_10.dll",
        ];
        #[cfg(not(windows))]
        let extra = ["libnvJitLink.so.13", "libnvrtc-builtins.so.13.0"];
        for name in extra {
            ort::util::preload_dylib(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
        }
        ep::cuda::preload_dylibs(Some(dir), Some(dir)).map_err(|e| e.to_string())
    });
    READY.as_ref().map_err(|e| anyhow::anyhow!("{e}")).copied()
}

fn session(model: &Path, provider: Provider) -> Result<Session> {
    // ort allows exactly one Environment. Do not cache failures: a missing DLL can be restored.
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if env.is_none() {
        let path = runtime::onnx_library().context(tr!(
            "Missing ONNX Runtime. Extract the entire archive including runtime/.",
            "Нет ONNX Runtime. Распакуйте архив целиком, включая папку runtime."
        ))?;
        *env = Some(ort::init_from(path)?.build()?);
    }
    let builder = Session::builder(env.as_ref().unwrap())?;
    drop(env);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    builder
        .with_execution_providers([provider.dispatch(model)?])
        // LaMa exports a symbolic batch; Core ML requires static inputs and we run one crop at a time.
        .and_then(|b| b.with_dimension_override("batch", 1))
        .and_then(|b| b.with_intra_threads(threads))
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(model)
        .with_context(|| format!("ONNX: {}", model.display()))
}

pub(crate) struct Model {
    path: PathBuf,
    requested: String,
    provider: Provider,
    session: Session,
}

impl Model {
    pub(crate) fn load(path: &Path, device: &str) -> Result<Self> {
        let mut provider = Provider::select(device)?;
        let session = match session(path, provider) {
            Err(error) if provider != Provider::Cpu => {
                tracing::warn!(?provider, %error, "accelerator initialization failed, using CPU");
                provider = Provider::Cpu;
                session(path, provider)?
            }
            other => other?,
        };
        tracing::info!(?provider, model = %path.display(), "ONNX session loaded");
        Ok(Self {
            path: path.into(),
            requested: device.into(),
            provider,
            session,
        })
    }

    pub(crate) fn provider(&self) -> &'static str {
        match self.provider {
            Provider::Cpu => "cpu",
            Provider::Cuda(_) => "cuda",
            Provider::CoreMl => "coreml",
        }
    }

    pub(crate) fn run(&mut self, inputs: &[SessionInputValue<'_>]) -> Result<DynValue> {
        let infer = |session: &mut Session| -> ort::Result<_> {
            let outputs = session.run(inputs)?;
            Ok(outputs.into_iter().next().map(|(_, value)| value))
        };
        ensure!(
            self.session.outputs().len() == 1,
            "expected one ONNX output"
        );
        let output = match infer(&mut self.session) {
            Err(error) if self.provider != Provider::Cpu => {
                // Allocation, kernel and Core ML compilation failures can first surface at Run.
                tracing::warn!(provider = ?self.provider, %error, "retrying ONNX inference on CPU");
                self.session = session(&self.path, Provider::Cpu)?;
                self.provider = Provider::Cpu;
                infer(&mut self.session)?
            }
            other => other?,
        };
        output.context("missing ONNX output")
    }
}

const SIDE: usize = 512;
const AREA: usize = SIDE * SIDE;

// Hide every sample touched by the RGB triangle filter, including its fractional rim.
// Otherwise the colour of the stroke leaks into the model's unmasked context.
fn mask_input(mask: &GrayImage, width: usize, height: usize) -> Vec<f32> {
    // First output centre strictly within one filter radius of the source centre.
    let first = |x: usize, n: usize, size: usize| {
        ((2 * x + 1) * size + n).saturating_sub(2 * n.max(size)) / (2 * n)
    };
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let mut values = vec![0.; width * height];
    for (x, y, p) in mask.enumerate_pixels() {
        if p[0] == 0 {
            continue;
        }
        let (x, y) = (x as usize, y as usize);
        let left = first(x, w, width);
        let right = width - first(w - 1 - x, w, width);
        for row in first(y, h, height)..height - first(h - 1 - y, h, height) {
            values[row * width + left..row * width + right].fill(1.);
        }
    }
    values
}

fn prepare(crop: &RgbImage, mask: &GrayImage, preserve: bool) -> (RgbImage, Vec<f32>, (u32, u32)) {
    let (width, height) = if preserve {
        let longest = u64::from(crop.width().max(crop.height()));
        let scaled = |n| ((u64::from(n) * SIDE as u64 + longest / 2) / longest).max(1) as u32;
        (scaled(crop.width()), scaled(crop.height()))
    } else {
        (SIDE as u32, SIDE as u32)
    };
    let input = resize(crop, width, height, FilterType::Triangle);
    let coverage = mask_input(mask, width as usize, height as usize);
    if width == SIDE as u32 && height == SIDE as u32 {
        return (input, coverage, (width, height));
    }
    // Reflect masked context too: a reflected censorship stroke is not clean model input.
    let reflect = |position: i32, length: u32| {
        let period = 2 * (length as i32 - 1);
        if period == 0 {
            return 0;
        }
        let p = position.rem_euclid(period);
        p.min(period - p) as u32
    };
    let (left, top) = ((SIDE as u32 - width) / 2, (SIDE as u32 - height) / 2);
    let mut padded_mask = vec![0.; AREA];
    let padded = RgbImage::from_fn(SIDE as u32, SIDE as u32, |x, y| {
        let sx = reflect(x as i32 - left as i32, width);
        let sy = reflect(y as i32 - top as i32, height);
        padded_mask[y as usize * SIDE + x as usize] = coverage[(sy * width + sx) as usize];
        input[(sx, sy)]
    });
    (padded, padded_mask, (width, height))
}

fn run_lama(rgb: RgbImage, mask: Vec<f32>, device: String) -> Result<(RgbImage, &'static str)> {
    static MODEL: Mutex<Option<Model>> = Mutex::new(None);
    let mut cached = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if cached
        .as_ref()
        .is_none_or(|model| model.requested != device)
    {
        let path = runtime::lama_path().context(tr!(
            "Missing models/lama-manga.onnx. Extract the entire archive.",
            "Нет models/lama-manga.onnx. Распакуйте архив целиком."
        ))?;
        *cached = Some(Model::load(&path, &device)?);
    }
    let model = cached.as_mut().unwrap();
    let mut image = vec![0f32; 3 * AREA];
    for (i, p) in rgb.pixels().enumerate() {
        for c in 0..3 {
            image[c * AREA + i] = f32::from(p[c]) / 255.;
        }
    }
    let image = Tensor::from_array(([1, 3, SIDE, SIDE], image))?;
    let mask = Tensor::from_array(([1, 1, SIDE, SIDE], mask))?;
    let output = model.run(&ort::inputs![image, mask])?;
    let (shape, pixels) = output.try_extract_tensor::<f32>()?;
    ensure!(
        **shape == [1, 3, 512, 512] && pixels.iter().all(|v| v.is_finite()),
        "invalid LaMa result: {shape:?}"
    );
    // The exported graph returns RGB in 0..255, not the input's 0..1.
    let drawn = RgbImage::from_fn(SIDE as u32, SIDE as u32, |x, y| {
        let i = y as usize * SIDE + x as usize;
        Rgb(std::array::from_fn(|c| pixels[c * AREA + i].round() as u8))
    });
    Ok((drawn, model.provider()))
}

pub(crate) async fn inpaint(
    crop: &RgbImage,
    mask: &GrayImage,
    device: &str,
    alternative: bool,
) -> Result<(RgbImage, &'static str)> {
    // Padding is an alternative, not a universal improvement over the trained square view.
    let preserve = alternative
        && u64::from(crop.width().max(crop.height())) * 2
            >= u64::from(crop.width().min(crop.height())) * 3;
    let mirror = alternative && !preserve;
    let (mut input, mut coverage, (width, height)) = prepare(crop, mask, preserve);
    if mirror {
        image::imageops::flip_horizontal_in_place(&mut input);
        for row in coverage.chunks_exact_mut(SIDE) {
            row.reverse();
        }
    }
    let device = device.to_owned();
    let (mut drawn, provider) =
        tokio::task::spawn_blocking(move || run_lama(input, coverage, device)).await??;
    if mirror {
        image::imageops::flip_horizontal_in_place(&mut drawn);
    }
    let view = image::imageops::crop_imm(
        &drawn,
        (SIDE as u32 - width) / 2,
        (SIDE as u32 - height) / 2,
        width,
        height,
    );
    // A second triangle pass unnecessarily softens recovered thin strokes.
    let mut result = resize(&*view, crop.width(), crop.height(), FilterType::CatmullRom);
    // Resampling context is not a model edit and must not trigger alignment or tone matching.
    for ((dst, src), m) in result.pixels_mut().zip(crop.pixels()).zip(mask.pixels()) {
        if m[0] == 0 {
            *dst = *src;
        }
    }
    Ok((result, provider))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_override_and_invalid_devices() {
        assert_eq!(Provider::select(" CPU ").unwrap(), Provider::Cpu);
        for bad in ["cuda:", "cuda:-1", "cuda:abc", "gpu"] {
            assert!(Provider::select(bad).is_err());
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn apple_silicon_prefers_core_ml() {
        assert_eq!(Provider::select("auto").unwrap(), Provider::CoreMl);
    }

    #[test]
    fn narrow_strokes_survive_resize_without_covering_the_gap() {
        let mut mask = GrayImage::new(2048, 64);
        mask.put_pixel(0, 0, image::Luma([1]));
        mask.put_pixel(2047, 63, image::Luma([255]));
        let input = mask_input(&mask, SIDE, SIDE);
        assert_eq!((input[0], input[AREA - 1]), (1., 1.));
        assert_eq!(input[SIDE * 32], 0.);
        assert_eq!(input[AREA / 2 - 1], 0.);
    }

    #[test]
    fn reflected_edge_strokes_stay_masked_in_wide_and_one_pixel_crops() {
        for (w, h) in [(640, 113), (1, 257), (257, 1)] {
            let mask = GrayImage::from_fn(w, h, |x, y| {
                image::Luma([if x == 0 || y == h - 1 { 255 } else { 0 }])
            });
            let crop = RgbImage::from_fn(w, h, |x, y| Rgb([mask[(x, y)][0]; 3]));
            let (input, coverage, (width, height)) = prepare(&crop, &mask, true);
            assert!(width == SIDE as u32 || height == SIDE as u32);
            assert_eq!(input.dimensions(), (SIDE as u32, SIDE as u32));
            for (p, masked) in input.pixels().zip(coverage) {
                if p[0] > 0 {
                    assert_eq!(masked, 1.);
                }
            }
        }
    }

    #[test]
    fn resized_stroke_cannot_tint_lama_context() {
        for (w, h) in [(320, 176), (817, 641), (512, 512)] {
            let mask = GrayImage::from_fn(w, h, |x, y| {
                image::Luma([if (30..123).contains(&x) && (44..56).contains(&y) {
                    255
                } else {
                    0
                }])
            });
            let resized = resize(&mask, SIDE as u32, SIDE as u32, FilterType::Triangle);
            for (&shade, masked) in resized.iter().zip(mask_input(&mask, SIDE, SIDE)) {
                if shade > 0 {
                    assert_eq!(masked, 1.);
                }
            }
        }
    }
}
