//! Native Qwen-Image 2.1 Uncensored inference through stable-diffusion.cpp.
//!
//! Mirrors Koharu's `qwen_image_uncensored` pipeline: ChatR Labs' Omni Q4_K_M
//! GGUF denoiser, their 8-step Turbo LoRA, Qwen-Image 2.1's VAE and Qwen3-VL
//! 8B (GGUF + vision projector) text encoder. Windows are edited as images
//! conditioned on the crop, with the Turbo schedule and configurable prompts,
//! steps, guidance, seed and output resolution.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context as _, Result, bail, ensure};
use image::{RgbImage, imageops::FilterType};
use koharu_diffusion::{Context, ContextParams, ImageParams, SampleMethod};
use serde_json::Value;

const MULTIPLE: u32 = 32;

/// Everything a native window generation needs, detached from the async
/// pipeline so it can run in `spawn_blocking`.
#[derive(Debug, Clone)]
pub struct NativeRequest {
    pub crop: RgbImage,
    pub prompt: String,
    pub negative_prompt: String,
    pub steps: u32,
    pub true_cfg_scale: f32,
    pub denoise: f32,
    pub seed: i64,
    pub output_resolution: u32,
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone)]
struct NativePaths {
    transformer: PathBuf,
    lora: PathBuf,
    vae: PathBuf,
    text_encoder: PathBuf,
    vision: PathBuf,
}

#[derive(Debug)]
struct CachedContext {
    key: String,
    context: Arc<Context>,
}

static NATIVE_CONTEXT: OnceLock<Mutex<Option<CachedContext>>> = OnceLock::new();

fn extra_str<'a>(extra: &'a serde_json::Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| extra.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn extra_bool(extra: &serde_json::Map<String, Value>, key: &str, default: bool) -> bool {
    extra
        .get(key)
        .and_then(Value::as_bool)
        .unwrap_or(default)
}

fn extra_f32(extra: &serde_json::Map<String, Value>, key: &str, default: f32) -> f32 {
    extra
        .get(key)
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite())
        .unwrap_or(default)
}

fn extra_u32(extra: &serde_json::Map<String, Value>, key: &str, default: u32) -> u32 {
    extra
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .unwrap_or(default)
}

fn device(extra: &serde_json::Map<String, Value>) -> Option<String> {
    extra_str(extra, &["device"])
        .map(str::to_owned)
        .or_else(|| env_nonempty("CENSOR_QWEN_DEVICE"))
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub(crate) fn models_root(extra: &serde_json::Map<String, Value>) -> Option<PathBuf> {
    if let Some(root) = extra_str(extra, &["models_root", "hf_models_root"]) {
        return Some(PathBuf::from(root));
    }
    if let Some(root) = env_nonempty("CENSOR_QWEN_MODELS_ROOT") {
        return Some(PathBuf::from(root));
    }
    dirs::data_local_dir().map(|base| {
        base.join("koharu")
            .join("store")
            .join("huggingface")
            .join("models")
    })
}

fn find_named(dir: &Path, predicate: &impl Fn(&Path) -> bool, depth: usize) -> Option<PathBuf> {
    if depth > 6 || !dir.is_dir() {
        return None;
    }
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            dirs.push(path);
        } else if path.is_file() && predicate(&path) {
            files.push(path);
        }
    }
    files.sort();
    if let Some(found) = files.into_iter().next() {
        return Some(found);
    }
    dirs.sort();
    dirs.reverse();
    for subdir in dirs {
        if let Some(found) = find_named(&subdir, predicate, depth + 1) {
            return Some(found);
        }
    }
    None
}

fn repo_dir(extra: &serde_json::Map<String, Value>, needle: &str) -> Option<PathBuf> {
    let root = models_root(extra)?;
    let mut matches: Vec<PathBuf> = std::fs::read_dir(&root)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.to_ascii_lowercase().contains(&needle.to_ascii_lowercase()))
        })
        .collect();
    matches.sort();
    matches.reverse();
    matches.into_iter().next()
}

fn resolve_piece(
    extra: &serde_json::Map<String, Value>,
    override_keys: &[&str],
    env_name: &str,
    root_fallback: &str,
    needle: &str,
    file_predicate: impl Fn(&Path) -> bool + Copy,
) -> Result<PathBuf> {
    let direct = extra_str(extra, override_keys)
        .map(PathBuf::from)
        .or_else(|| env_nonempty(env_name).map(PathBuf::from));
    if let Some(path) = direct {
        if path.is_file() {
            return Ok(path);
        }
        if path.is_dir() {
            // The user may have passed the asset directory, the model repo or
            // the whole model store; search recursively.
            if let Some(found) = find_named(&path, &file_predicate, 0) {
                return Ok(found);
            }
            bail!(
                "no matching file in configured path {} for {root_fallback}",
                path.display()
            );
        }
        bail!("configured path does not exist: {}", path.display());
    }
    if let Some(repo) = repo_dir(extra, needle) {
        if let Some(found) = find_named(&repo, &file_predicate, 0) {
            return Ok(found);
        }
        bail!(
            "no matching file in {} (looking for {root_fallback})",
            repo.display()
        );
    }
    bail!(
        "Qwen-Image 2.1 asset `{root_fallback}` was not found under {}; \
         set `{}` or one of {:?} in qwen.comfyui_extra",
        models_root(extra)
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "the model store".to_owned()),
        env_name,
        override_keys
    );
}

impl NativePaths {
    fn resolve(extra: &serde_json::Map<String, Value>) -> Result<Self> {
        let transformer = resolve_piece(
            extra,
            &["transformer", "model_path", "qwen_model", "diffusion_model"],
            "CENSOR_QWEN_MODEL",
            "qwen-image-2.1-step90000-Q4_K_M.gguf",
            "Qwen-Image-2.1-Uncensored-Omni-Quantized",
            |path| {
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| !name.to_ascii_lowercase().contains("mmproj"))
            },
        )
        .context("resolving Qwen-Image 2.1 denoiser")?;
        let lora = resolve_piece(
            extra,
            &["lora", "lora_path", "turbo_lora"],
            "CENSOR_QWEN_LORA",
            "chatrlabs-omni-turbo-8step-fp32.safetensors",
            "Qwen-Image-2.1-Uncensored-Omni-LoRA",
            |path| {
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            },
        )
        .context("resolving Qwen-Image 2.1 Turbo LoRA")?;
        let vae = resolve_piece(
            extra,
            &["vae", "vae_path"],
            "CENSOR_QWEN_VAE",
            "qwen_image_2.1_vae_bf16.safetensors",
            "Comfy-Org--Qwen-Image-2.1",
            |path| {
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                    && path
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains("vae")
            },
        )
        .context("resolving Qwen-Image 2.1 VAE")?;
        let text_encoder = resolve_piece(
            extra,
            &["text_encoder", "llm", "llm_path", "text_encoder_path"],
            "CENSOR_QWEN_TEXT_ENCODER",
            "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "Qwen3-VL-8B-Instruct-GGUF",
            |path| {
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| {
                            !name.to_ascii_lowercase().contains("mmproj")
                                && name.to_ascii_lowercase().contains("qwen")
                        })
            },
        )
        .context("resolving Qwen3-VL text encoder")?;
        let vision = resolve_piece(
            extra,
            &["vision", "llm_vision", "llm_vision_path", "mmproj"],
            "CENSOR_QWEN_VISION",
            "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            "Qwen3-VL-8B-Instruct-GGUF",
            |path| {
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.to_ascii_lowercase().contains("mmproj"))
            },
        )
        .context("resolving Qwen3-VL vision projector")?;
        Ok(Self {
            transformer,
            lora,
            vae,
            text_encoder,
            vision,
        })
    }

    fn key(&self, extra: &serde_json::Map<String, Value>) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}",
            self.transformer.display(),
            self.vae.display(),
            self.text_encoder.display(),
            self.vision.display(),
            device(extra).as_deref().unwrap_or("auto"),
            extra_bool(extra, "int8", true),
            extra_bool(extra, "mmap", true),
        )
    }
}

/// Called under MODEL_GATE so no native job is using the retained GPU allocation.
pub(crate) fn release_cached_context() -> Result<()> {
    if let Some(slot) = NATIVE_CONTEXT.get() {
        let cached = slot.lock().map_err(|_| anyhow::anyhow!("native Qwen context mutex was poisoned"))?.take();
        drop(cached);
    }
    Ok(())
}

/// Loads (or reuses) the native Qwen-Image 2.1 Uncensored context.
fn context_for(
    paths: &NativePaths,
    extra: &serde_json::Map<String, Value>,
) -> Result<(Arc<Context>, String)> {
    crate::runtime::prepare_diffusion_runtime()
        .context("preparing stable-diffusion.cpp runtime")?;
    let key = paths.key(extra);
    let mut guard = NATIVE_CONTEXT
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| anyhow::anyhow!("native Qwen context mutex was poisoned"))?;
    if guard.as_ref().is_none_or(|cached| cached.key != key) {
        *guard = None;
        tracing::info!(
            transformer = %paths.transformer.display(),
            lora = %paths.lora.display(),
            vae = %paths.vae.display(),
            text_encoder = %paths.text_encoder.display(),
            vision = %paths.vision.display(),
            "loading native Qwen-Image 2.1 Uncensored context"
        );
        let mut params = ContextParams::new(&paths.transformer)
            .llm(&paths.text_encoder)
            .llm_vision(&paths.vision)
            .vae(&paths.vae)
            .mmap(extra_bool(extra, "mmap", true))
            .int8(extra_bool(extra, "int8", true));
        if let Some(device) = device(extra) {
            params = params.device(device);
        }
        let loaded = Context::load(&params)
            .context("failed to load native Qwen-Image 2.1 Uncensored components")?;
        tracing::info!("native Qwen-Image 2.1 Uncensored context loaded");
        *guard = Some(CachedContext {
            key,
            context: Arc::new(loaded),
        });
    }
    let cached = guard.as_ref().expect("context was just loaded");
    Ok((Arc::clone(&cached.context), cached.key.clone()))
}

/// Blocking setup check; caller holds MODEL_GATE and has not applied the new configuration.
pub(crate) fn verify_context(extra: &serde_json::Map<String, Value>) -> Result<()> {
    let paths = NativePaths::resolve(extra)?;
    context_for(&paths, extra)?;
    Ok(())
}

#[cfg(windows)]
pub(crate) fn check_install_hardware(extra: &serde_json::Map<String, Value>) -> Result<String> {
    let hardware = windows_hardware::Cuda::probe()?;
    let mut details = hardware.describe();
    windows_hardware::describe_ram(&mut details);
    let summary = details.into_iter().map(|(key, value)| format!("{key}: {value}"))
        .collect::<Vec<_>>().join("; ");
    hardware.check(extra).with_context(|| summary.clone())?;
    Ok(summary)
}

#[cfg(windows)]
pub(crate) fn cuda_device(requested: Option<i32>) -> Option<i32> {
    windows_hardware::Cuda::probe().ok()?.compatible_device(requested)
}

#[cfg(windows)]
mod windows_hardware {
    use super::*;
    use std::ffi::{CStr, c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(path: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }

    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        total_physical: u64,
        available_physical: u64,
        total_page_file: u64,
        available_page_file: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended_virtual: u64,
    }

    struct Driver(*mut c_void);
    impl Drop for Driver {
        fn drop(&mut self) {
            unsafe { FreeLibrary(self.0) };
        }
    }

    struct Gpu {
        ordinal: i32,
        name: String,
        capability: (i32, i32),
        memory: Option<usize>,
    }

    pub(super) struct Cuda {
        version: i32,
        gpus: Vec<Gpu>,
    }

    fn status(code: i32, operation: &str) -> Result<()> {
        ensure!(
            code == 0,
            tf!("NVIDIA driver check failed ({operation}, CUDA error {code}). Install a CUDA 13-compatible NVIDIA driver and restart the app. Qwen is optional.",
                "Ошибка проверки NVIDIA ({operation}, код CUDA {code}). Установите драйвер NVIDIA для CUDA 13 и перезапустите приложение. Qwen необязателен.")
        );
        Ok(())
    }

    impl Cuda {
        pub(super) fn probe() -> Result<Self> {
            let name: Vec<u16> = "nvcuda.dll".encode_utf16().chain([0]).collect();
            // Only the installed driver in System32, never a DLL from the model folder.
            let driver = Driver(unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), 0x800) });
            ensure!(
                !driver.0.is_null(),
                tr!("NVIDIA driver not found. This Windows Qwen runtime requires an NVIDIA GPU and a CUDA 13-compatible driver. Install the driver, or use detection without Qwen.",
                    "Драйвер NVIDIA не найден. Для этого Windows-runtime Qwen нужны видеокарта NVIDIA и драйвер для CUDA 13. Установите драйвер или используйте детекцию без Qwen.")
            );
            macro_rules! function {
                ($name:literal, $signature:ty) => {{
                    let symbol = unsafe { GetProcAddress(driver.0, $name.as_ptr()) };
                    ensure!(!symbol.is_null(), tr!(
                        "The NVIDIA driver is incomplete. Reinstall a CUDA 13-compatible driver.",
                        "Драйвер NVIDIA установлен не полностью. Переустановите драйвер для CUDA 13."
                    ));
                    unsafe { std::mem::transmute::<*mut c_void, $signature>(symbol) }
                }};
            }
            let version = function!(c"cuDriverGetVersion", unsafe extern "system" fn(*mut i32) -> i32);
            let init = function!(c"cuInit", unsafe extern "system" fn(u32) -> i32);
            let count = function!(c"cuDeviceGetCount", unsafe extern "system" fn(*mut i32) -> i32);
            let get = function!(c"cuDeviceGet", unsafe extern "system" fn(*mut i32, i32) -> i32);
            let attribute = function!(c"cuDeviceGetAttribute", unsafe extern "system" fn(*mut i32, i32, i32) -> i32);
            let name = function!(c"cuDeviceGetName", unsafe extern "system" fn(*mut c_char, i32, i32) -> i32);
            let memory = function!(c"cuDeviceTotalMem_v2", unsafe extern "system" fn(*mut usize, i32) -> i32);
            let mut driver_version = 0;
            status(unsafe { version(&mut driver_version) }, "cuDriverGetVersion")?;
            status(unsafe { init(0) }, "cuInit")?;
            let mut number = 0;
            status(unsafe { count(&mut number) }, "cuDeviceGetCount")?;
            let mut gpus = Vec::new();
            for ordinal in 0..number {
                let mut device = 0;
                status(unsafe { get(&mut device, ordinal) }, "cuDeviceGet")?;
                let (mut major, mut minor) = (0, 0);
                status(unsafe { attribute(&mut major, 75, device) }, "compute capability")?;
                status(unsafe { attribute(&mut minor, 76, device) }, "compute capability")?;
                let mut label = [0_i8; 256];
                let label = if unsafe { name(label.as_mut_ptr(), label.len() as i32, device) } == 0 {
                    unsafe { CStr::from_ptr(label.as_ptr()) }.to_string_lossy().into_owned()
                } else {
                    format!("CUDA{ordinal}")
                };
                let mut bytes = 0;
                let memory = (unsafe { memory(&mut bytes, device) } == 0).then_some(bytes);
                gpus.push(Gpu { ordinal, name: label, capability: (major, minor), memory });
            }
            Ok(Self { version: driver_version, gpus })
        }

        pub(super) fn compatible_device(&self, requested: Option<i32>) -> Option<i32> {
            self.gpus.iter().find(|gpu| {
                self.version >= 13000 && gpu.capability >= (7, 5)
                    && requested.is_none_or(|id| id == gpu.ordinal)
            }).map(|gpu| gpu.ordinal)
        }

        pub(super) fn check(&self, extra: &serde_json::Map<String, Value>) -> Result<()> {
            ensure!(
                self.version >= 13000,
                tr!("The NVIDIA driver does not support CUDA 13. Update it before downloading Qwen, then restart the app.",
                    "Драйвер NVIDIA не поддерживает CUDA 13. Обновите его до загрузки Qwen и перезапустите приложение.")
            );
            let selected = device(extra).and_then(|value| {
                value.to_ascii_uppercase().strip_prefix("CUDA").and_then(|n| n.parse::<i32>().ok())
            });
            // CUDA 13 dropped pre-Turing GPUs; VRAM capacity is not a fixed model requirement.
            ensure!(
                self.compatible_device(selected).is_some(),
                tr!("No compatible NVIDIA GPU was found for the selected device. The CUDA 13 runtime requires compute capability 7.5 or newer (Turing+). Check the device setting, or use detection without Qwen.",
                    "Для выбранного device не найдена совместимая NVIDIA GPU. Runtime CUDA 13 требует compute capability 7.5 или новее (Turing+). Проверьте device или используйте детекцию без Qwen.")
            );
            Ok(())
        }

        pub(super) fn describe(&self) -> BTreeMap<String, String> {
            let mut out = BTreeMap::new();
            out.insert("cuda_driver_api".into(), format!("{}.{}", self.version / 1000, (self.version % 1000) / 10));
            for gpu in &self.gpus {
                let mut description = format!("{}; compute {}.{}", gpu.name, gpu.capability.0, gpu.capability.1);
                if let Some(bytes) = gpu.memory {
                    description.push_str(&format!("; VRAM {:.2} GiB", bytes as f64 / 1073741824.0));
                }
                out.insert(format!("gpu_cuda{}", gpu.ordinal), description);
            }
            out
        }
    }

    pub(super) fn describe_ram(out: &mut BTreeMap<String, String>) {
        let mut status: MemoryStatus = unsafe { std::mem::zeroed() };
        status.length = std::mem::size_of::<MemoryStatus>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
            out.insert("ram".into(), tf!(
                "{:.2} GiB available / {:.2} GiB total",
                "{:.2} ГиБ доступно / {:.2} ГиБ всего",
                status.available_physical as f64 / 1073741824.0,
                status.total_physical as f64 / 1073741824.0
            ));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn compatibility_checks_driver_architecture_and_selected_gpu_not_vram() {
            let extra = serde_json::json!({"device":"CUDA1"});
            let mut hardware = Cuda {
                version: 13000,
                gpus: vec![
                    Gpu { ordinal: 0, name: "old".into(), capability: (7, 0), memory: Some(32 << 30) },
                    Gpu { ordinal: 1, name: "new".into(), capability: (7, 5), memory: Some(4 << 30) },
                ],
            };
            assert!(hardware.check(extra.as_object().unwrap()).is_ok());
            assert_eq!(hardware.compatible_device(None), Some(1));
            assert_eq!(hardware.compatible_device(Some(0)), None);
            assert_eq!(hardware.compatible_device(Some(2)), None);
            assert!(hardware.check(serde_json::json!({"device":"CUDA0"}).as_object().unwrap()).is_err());
            hardware.version = 12090;
            assert!(hardware.check(extra.as_object().unwrap()).is_err());
            hardware.version = 13000;
            hardware.gpus.clear();
            assert!(hardware.check(extra.as_object().unwrap()).is_err());
        }
    }
}

/// `QwenImage21Pipeline` dimensions: fit the target area to the reference's
/// aspect ratio, rounded half-even to the transformer's 32-pixel multiple.
fn dimensions(area: u64, image_width: u32, image_height: u32) -> (u32, u32) {
    let ratio = f64::from(image_width) / f64::from(image_height.max(1));
    let width = (area as f64 * ratio).sqrt();
    let height = width / ratio;
    let round = |value: f64| -> u32 {
        let steps = (value / f64::from(MULTIPLE)).round_ties_even();
        (steps.max(1.0) as u32) * MULTIPLE
    };
    (round(width), round(height))
}

/// Turbo LoRA flow-matching schedule (`shift_terminal=None`) for `steps`
/// Euler steps, ending in a terminal zero as sd.cpp expects.
fn sigmas(width: u32, height: u32, steps: u32) -> Vec<f32> {
    let (base_tokens, max_tokens, base_shift, max_shift) = (256.0_f64, 8192.0_f64, 0.5_f64, 0.9_f64);
    let tokens = f64::from((width / 16) * (height / 16));
    let slope = (max_shift - base_shift) / (max_tokens - base_tokens);
    let mu = tokens * slope + base_shift - slope * base_tokens;
    let steps = steps.max(1);
    let mut schedule = Vec::with_capacity(steps as usize + 1);
    for step in 0..steps {
        let t = 1.0 - f64::from(step) / f64::from(steps);
        let sigma = mu.exp() / (mu.exp() + (1.0 / t - 1.0));
        schedule.push(sigma as f32);
    }
    schedule.push(0.0);
    schedule
}

fn blend_denoise(original: &RgbImage, generated: &RgbImage, denoise: f32) -> RgbImage {
    let strength = denoise.clamp(0.0, 1.0);
    if strength >= 1.0 || original.dimensions() != generated.dimensions() {
        return generated.clone();
    }
    let keep = 1.0 - strength;
    let mut output = RgbImage::new(generated.width(), generated.height());
    for (x, y, generated_pixel) in generated.enumerate_pixels() {
        let original_pixel = original.get_pixel(x, y);
        let channel = |index: usize| -> u8 {
            let value = f32::from(original_pixel[index]) * keep
                + f32::from(generated_pixel[index]) * strength;
            value.round().clamp(0.0, 255.0) as u8
        };
        output.put_pixel(x, y, image::Rgb([channel(0), channel(1), channel(2)]));
    }
    output
}

/// Edits one window with the local Qwen-Image 2.1 Uncensored model.
///
/// The context is cached across windows and generations in this process, and
/// generation is serialized on it (stable-diffusion.cpp runs one call at a
/// time per context).
pub fn generate(request: NativeRequest) -> Result<RgbImage> {
    ensure!(
        !request.prompt.trim().is_empty(),
        "native Qwen backend requires a non-empty prompt"
    );
    ensure!(
        !request.prompt.contains('\0'),
        "prompt contains an interior NUL byte"
    );
    let paths = NativePaths::resolve(&request.extra)?;
    let (context, _key) = context_for(&paths, &request.extra)?;

    let (reference_width, reference_height) = request.crop.dimensions();
    let area = u64::from(request.output_resolution.max(32)).pow(2);
    let (width, height) = dimensions(area, reference_width, reference_height);
    ensure!(
        width > 0 && height > 0,
        "computed output size must be at least {MULTIPLE} pixels"
    );
    let reference = image::imageops::resize(
        &request.crop,
        width,
        height,
        FilterType::Lanczos3,
    );
    let steps = request.steps.clamp(1, 64);
    let schedule = sigmas(width, height, steps);
    let guided = request.true_cfg_scale > 1.0 && !request.negative_prompt.trim().is_empty();
    let cfg = if guided { request.true_cfg_scale } else { 1.0 };
    let vae_tile = extra_u32(&request.extra, "vae_tile", 512).max(64);
    let lora_scale = extra_f32(&request.extra, "lora_scale", 1.0);

    let params = ImageParams::new(&request.prompt)
        .negative_prompt(&request.negative_prompt)
        .size(width, height)
        .references(vec![reference])
        .cfg(cfg)
        .sample_method(SampleMethod::Euler)
        .steps(steps)
        .sigmas(&schedule)
        .lora(&paths.lora, lora_scale)
        .vae_tile(vae_tile)
        .seed(request.seed)
        .count(1);

    let guard = NATIVE_CONTEXT
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| anyhow::anyhow!("native Qwen context mutex was poisoned"))?;
    // Keep the lock while generating: sd.cpp refuses concurrent calls on the
    // same context as busy.
    let started = std::time::Instant::now();
    tracing::info!(
        width,
        height,
        steps,
        cfg,
        seed = request.seed,
        "native Qwen-Image 2.1 Uncensored generation started"
    );
    let images = context
        .generate(&params)
        .context("native Qwen-Image 2.1 Uncensored inference failed")?;
    drop(guard);
    let image = images
        .into_iter()
        .next()
        .context("native Qwen-Image 2.1 Uncensored returned no image")?
        .to_rgb8();
    let resized = if image.dimensions() == (reference_width, reference_height) {
        image
    } else {
        image::imageops::resize(
            &image,
            reference_width,
            reference_height,
            FilterType::Lanczos3,
        )
    };
    let output = blend_denoise(&request.crop, &resized, request.denoise);
    tracing::info!(
        duration_ms = started.elapsed().as_millis() as u64,
        "native Qwen-Image 2.1 Uncensored generation finished"
    );
    Ok(output)
}

/// Probe the driver only for diagnostics, not on every refresh of the offline UI.
pub(crate) fn diagnostics(extra: &serde_json::Map<String, Value>) -> BTreeMap<String, String> {
    let out = describe_paths(extra);
    #[cfg(windows)]
    let mut out = out;
    #[cfg(windows)]
    {
        windows_hardware::describe_ram(&mut out);
        match windows_hardware::Cuda::probe() {
            Ok(hardware) => {
                out.extend(hardware.describe());
                if let Err(error) = hardware.check(extra) {
                    out.insert("cuda_error".into(), format!("{error:#}"));
                }
            }
            Err(error) => {
                out.insert("cuda_error".into(), format!("{error:#}"));
            }
        }
    }
    out
}

/// Human-readable summary of where the native assets were resolved from.
pub fn describe_paths(extra: &serde_json::Map<String, Value>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    match NativePaths::resolve(extra) {
        Ok(paths) => {
            out.insert("transformer".into(), paths.transformer.display().to_string());
            out.insert("lora".into(), paths.lora.display().to_string());
            out.insert("vae".into(), paths.vae.display().to_string());
            out.insert("text_encoder".into(), paths.text_encoder.display().to_string());
            out.insert("vision".into(), paths.vision.display().to_string());
        }
        Err(error) => {
            out.insert("error".into(), format!("{error:#}"));
        }
    }
    if let Some(dll) = crate::runtime::find_diffusion_dll() {
        out.insert("diffusion_dll".into(), dll.display().to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmas_match_koharu_for_eight_steps() {
        let values = sigmas(1024, 1024, 8);
        assert_eq!(values.len(), 9);
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert_eq!(*values.last().unwrap(), 0.0);
        // Monotone decreasing schedule.
        for pair in values.windows(2) {
            assert!(pair[0] >= pair[1], "{pair:?}");
        }
    }

    #[test]
    fn dimensions_are_multiple_of_32_and_match_aspect() {
        let (width, height) = dimensions(1024 * 1024, 400, 500);
        assert_eq!(width % MULTIPLE, 0);
        assert_eq!(height % MULTIPLE, 0);
        assert!(width < height);
    }

    #[test]
    fn denoise_full_keeps_generated() {
        let original = RgbImage::from_pixel(2, 2, image::Rgb([1, 2, 3]));
        let generated = RgbImage::from_pixel(2, 2, image::Rgb([100, 110, 120]));
        let output = blend_denoise(&original, &generated, 1.0);
        assert_eq!(output.get_pixel(0, 0), generated.get_pixel(0, 0));
        let half = blend_denoise(&original, &generated, 0.5);
        assert_eq!(half.get_pixel(0, 0), &image::Rgb([51, 56, 62]));
    }
}
