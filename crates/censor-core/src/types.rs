use std::{
    collections::HashMap,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use image::GrayImage;
use serde::{Deserialize, Serialize};

pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

pub fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or_default()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "snake_case")]
pub enum RegionKind {
    Mosaic,
    BlackBar,
    WhiteBar,
    #[default]
    Manual,
}

impl RegionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mosaic => "mosaic",
            Self::BlackBar => "black_bar",
            Self::WhiteBar => "white_bar",
            Self::Manual => "manual",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "mosaic" | "pixel_mosaic" => Self::Mosaic,
            "black_bar" | "black" | "bar" | "model" => Self::BlackBar,
            "white_bar" | "white" | "stroke" => Self::WhiteBar,
            _ => Self::Manual,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct BBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl BBox {
    pub fn area(&self) -> u32 {
        self.width.saturating_mul(self.height)
    }

    pub fn right(&self) -> u32 {
        self.x.saturating_add(self.width)
    }

    pub fn bottom(&self) -> u32 {
        self.y.saturating_add(self.height)
    }

    pub fn expand(&self, margin: u32, image_width: u32, image_height: u32) -> Self {
        let x = self.x.saturating_sub(margin);
        let y = self.y.saturating_sub(margin);
        let right = self.right().saturating_add(margin).min(image_width);
        let bottom = self.bottom().saturating_add(margin).min(image_height);
        Self {
            x,
            y,
            width: right.saturating_sub(x),
            height: bottom.saturating_sub(y),
        }
    }
}

/// Per-region overrides. Every field is optional; `None` inherits the global
/// [`QwenConfig`] value, which makes sidecars small and forward compatible.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RegionSettings {
    pub negative_prompt: Option<String>,
    pub steps: Option<u32>,
    pub true_cfg_scale: Option<f32>,
    pub denoise: Option<f32>,
    pub seed: Option<i64>,
    pub output_resolution: Option<u32>,
    pub window_context: Option<u32>,
    pub merge_windows: Option<bool>,
    pub model: Option<String>,
    pub extra: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Region {
    pub id: String,
    pub kind: RegionKind,
    #[serde(default)]
    pub label: Option<String>,
    pub bbox: BBox,
    /// Filled mask override in absolute page pixels, inside the half-open bbox.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon: Option<Vec<[u32; 2]>>,
    #[serde(default)]
    pub area: u32,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub settings: RegionSettings,
    /// Per-region mask. Never serialized into the sidecar; regenerated from
    /// the shared mask file and the bbox / detector layers when needed.
    #[serde(skip)]
    pub mask: Option<GrayImage>,
}

fn default_confidence() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

impl Region {
    pub(crate) fn validate_polygon(&mut self, width: u32, height: u32) -> anyhow::Result<()> {
        let Some(points) = &self.polygon else { return Ok(()) };
        if points.is_empty() {
            self.polygon = None;
            return Ok(());
        }
        anyhow::ensure!(points.len() >= 3, "polygon requires at least three vertices");
        let b = self.bbox;
        for &[x, y] in points {
            anyhow::ensure!(
                x >= b.x && x < b.right().min(width) && y >= b.y && y < b.bottom().min(height),
                "polygon vertex [{x}, {y}] outside region bbox or image"
            );
        }
        let twice_area: i128 = points.iter().zip(points.iter().cycle().skip(1))
            .map(|(&[x, y], &[u, v])| i128::from(x) * i128::from(v) - i128::from(y) * i128::from(u))
            .sum();
        anyhow::ensure!(twice_area != 0, "degenerate polygon has zero area");
        Ok(())
    }

    pub fn new(kind: RegionKind, bbox: BBox) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            kind,
            label: None,
            bbox,
            polygon: None,
            area: bbox.area(),
            confidence: 1.0,
            enabled: true,
            prompt: None,
            settings: RegionSettings::default(),
            mask: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectionConfig {
    pub enabled: bool,
    pub detect_mosaic: bool,
    pub threshold: f32,
    pub mask_grow: u32,
    pub mask_blur: f32,
    /// Preserve bar footprints; treat grow/blur as ceilings for mosaic components.
    pub adaptive_mask: bool,
    pub use_model: bool,
    pub model_path: Option<PathBuf>,
    /// Detection and LaMa Manga: "auto", "cuda", "cuda:0" or "cpu".
    pub device: String,
    pub min_region_area: u32,
    /// Merge region boxes that are closer than this many pixels.
    pub merge_gap: u32,
}

impl Default for DetectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            detect_mosaic: true,
            threshold: 0.5,
            mask_grow: 12,
            mask_blur: 4.0,
            adaptive_mask: true,
            use_model: true,
            model_path: None,
            device: "auto".into(),
            min_region_area: 48,
            merge_gap: 6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct QwenConfig {
    /// "lama" (bundled LaMa Manga), "native" (Qwen via stable-diffusion.cpp), "fill"
    /// (preview), "comfyui" or "command".
    pub backend: String,
    pub prompt: String,
    pub negative_prompt: String,
    /// Per-kind prompt templates, keyed by `RegionKind::as_str()`.
    pub prompts: HashMap<String, String>,
    pub steps: u32,
    pub true_cfg_scale: f32,
    pub denoise: f32,
    pub output_resolution: u32,
    pub window_context: u32,
    pub window_max_pixels: u64,
    pub merge_windows: bool,
    pub seed: i64,
    pub model: String,
    pub comfyui_url: String,
    pub comfyui_workflow: Option<PathBuf>,
    pub comfyui_workflow_json: Option<String>,
    pub comfyui_timeout_secs: u64,
    pub comfyui_poll_interval_ms: u64,
    pub comfyui_extra: serde_json::Value,
    pub command: String,
    pub command_args: Vec<String>,
    pub command_timeout_secs: u64,
}

impl Default for QwenConfig {
    fn default() -> Self {
        let mut prompts = HashMap::new();
        prompts.insert(
            RegionKind::Mosaic.as_str().into(),
            "Remove pixelation and mosaic censorship, reconstruct detailed original artwork, match surrounding line art, shading, anatomy and composition exactly.".into(),
        );
        prompts.insert(
            RegionKind::BlackBar.as_str().into(),
            "Remove the black censor bars and reconstruct the original artwork. Match surrounding line art, shading, anatomy and composition exactly.".into(),
        );
        prompts.insert(
            RegionKind::WhiteBar.as_str().into(),
            "Remove the white censorship strokes and reconstruct the original artwork. Match surrounding line art, shading, anatomy and composition exactly.".into(),
        );
        Self {
            backend: "lama".into(),
            prompt: "Remove the censorship and reconstruct the original artwork. Match surrounding line art, shading, anatomy and composition exactly.".into(),
            negative_prompt: "text, watermark, signature, blurry, low quality, jpeg artifacts, mosaic, censorship, black bars, extra limbs".into(),
            prompts,
            steps: 8,
            true_cfg_scale: 1.0,
            denoise: 1.0,
            output_resolution: 1024,
            window_context: 256,
            window_max_pixels: 1 << 20,
            merge_windows: true,
            seed: -1,
            model: "Qwen-Image-2.1-Turbo".into(),
            comfyui_url: "http://127.0.0.1:8188".into(),
            comfyui_workflow: None,
            comfyui_workflow_json: None,
            comfyui_timeout_secs: 900,
            comfyui_poll_interval_ms: 750,
            comfyui_extra: serde_json::json!({}),
            command: String::new(),
            command_args: vec![
                "--image".into(),
                "{image}".into(),
                "--mask".into(),
                "{mask}".into(),
                "--prompt".into(),
                "{prompt}".into(),
                "--negative-prompt".into(),
                "{negative_prompt}".into(),
                "--output".into(),
                "{output}".into(),
                "--meta".into(),
                "{meta}".into(),
            ],
            command_timeout_secs: 900,
        }
    }
}

impl QwenConfig {
    pub fn prompt_for(&self, kind: RegionKind, region_prompt: Option<&str>) -> String {
        if let Some(prompt) = region_prompt.map(str::trim).filter(|p| !p.is_empty()) {
            return prompt.to_string();
        }
        if let Some(prompt) = self
            .prompts
            .get(kind.as_str())
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
        {
            return prompt.to_string();
        }
        self.prompt.clone()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    /// `None` means next to the source image.
    pub dir: Option<PathBuf>,
    pub suffix: String,
    /// "auto" writes lossless WebP for WebP sources and PNG otherwise; or
    /// "png", "jpeg", "webp".
    pub format: String,
    pub jpeg_quality: u8,
    pub save_mask: bool,
    pub save_overlay: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            dir: None,
            suffix: "_decensored".into(),
            format: "auto".into(),
            jpeg_quality: 100,
            save_mask: true,
            save_overlay: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HookDef {
    pub event: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_hook_timeout")]
    pub timeout_secs: u64,
}

fn default_hook_timeout() -> u64 {
    120
}

impl Default for HookDef {
    fn default() -> Self {
        Self {
            event: String::new(),
            command: String::new(),
            args: Vec::new(),
            enabled: true,
            timeout_secs: default_hook_timeout(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HooksConfig {
    pub enabled: bool,
    pub hooks: Vec<HookDef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub mcp_http: bool,
    pub host: String,
    pub port: u16,
    /// When set, HTTP requests must send `Authorization: Bearer <token>`.
    pub token: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            mcp_http: true,
            host: "127.0.0.1".into(),
            port: 17321,
            token: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub detection: DetectionConfig,
    pub qwen: QwenConfig,
    pub output: OutputConfig,
    pub hooks: HooksConfig,
    pub server: ServerConfig,
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        // Independent CLI/MCP processes need not share another job's output
        // directory, hooks or backend settings. Never resolve relative to media.
        if let Some(dir) = std::env::var_os("CENSOR_CONFIG_DIR").map(PathBuf::from).filter(|p| p.is_absolute()) {
            return dir.join("config.json");
        }
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("censor-studio")
            .join("config.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        match std::fs::read(&path) {
            Ok(bytes) => match serde_json::from_slice(&bytes) {
                Ok(config) => config,
                Err(error) => {
                    tracing::warn!(%error, path = %path.display(), "invalid config, using defaults");
                    Self::default()
                }
            },
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> anyhow::Result<PathBuf> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, serde_json::to_vec_pretty(self)?)?;
        Ok(path)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaFile {
    pub id: String,
    pub path: PathBuf,
    pub relative: String,
    pub name: String,
    pub folder: Option<String>,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub bytes: u64,
    #[serde(default)]
    pub regions: Vec<Region>,
    #[serde(default)]
    pub detected: bool,
    #[serde(default)]
    pub mask_path: Option<PathBuf>,
    #[serde(default)]
    pub overlay_path: Option<PathBuf>,
    #[serde(default)]
    pub output_path: Option<PathBuf>,
    #[serde(default)]
    pub error: Option<String>,
    /// Detector warnings (e.g. model unavailable, heuristic fallback used).
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaSummary {
    pub id: String,
    pub path: PathBuf,
    pub relative: String,
    pub name: String,
    pub folder: Option<String>,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub bytes: u64,
    pub detected: bool,
    pub region_count: usize,
    pub enabled_region_count: usize,
    pub output_path: Option<PathBuf>,
    pub error: Option<String>,
    pub warnings: Vec<String>,
}

impl From<&MediaFile> for MediaSummary {
    fn from(media: &MediaFile) -> Self {
        Self {
            id: media.id.clone(),
            path: media.path.clone(),
            relative: media.relative.clone(),
            name: media.name.clone(),
            folder: media.folder.clone(),
            width: media.width,
            height: media.height,
            format: media.format.clone(),
            bytes: media.bytes,
            detected: media.detected,
            region_count: media.regions.len(),
            enabled_region_count: media.regions.iter().filter(|r| r.enabled).count(),
            output_path: media.output_path.clone(),
            error: media.error.clone(),
            warnings: media.warnings.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub status: JobStatus,
    pub total: u32,
    pub completed: u32,
    pub failed: u32,
    pub current: Option<String>,
    pub error: Option<String>,
    pub outputs: Vec<String>,
    pub log: Vec<String>,
    pub created_at: u64,
    pub started_at: Option<u64>,
    pub finished_at: Option<u64>,
}

impl Job {
    pub fn new(kind: &str, label: impl Into<String>, total: u32) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            kind: kind.into(),
            label: label.into(),
            status: JobStatus::Queued,
            total,
            completed: 0,
            failed: 0,
            current: None,
            error: None,
            outputs: Vec::new(),
            log: Vec::new(),
            created_at: now_secs(),
            started_at: None,
            finished_at: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub id: String,
    pub ts: u64,
    pub kind: String,
    #[serde(default)]
    pub media_id: Option<String>,
    #[serde(default)]
    pub data: serde_json::Value,
}

/// One planned inpainting window. Coordinates are absolute in the source
/// image; `region_ids` lists the regions whose mask produced the window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Window {
    pub bbox: BBox,
    pub region_ids: Vec<String>,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub settings: RegionSettings,
    pub merged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InpaintReport {
    pub media_id: String,
    #[serde(default)]
    pub version_id: Option<String>,
    #[serde(default)]
    pub artifact_score: Option<f32>,
    pub output_path: PathBuf,
    pub windows: usize,
    pub regions: usize,
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onnx_provider: Option<String>,
    #[serde(default)]
    pub retried_windows: usize,
    #[serde(default)]
    pub selected_retries: usize,
    #[serde(default)]
    pub texture_windows: usize,
    pub duration_ms: u128,
    pub warnings: Vec<String>,
}
