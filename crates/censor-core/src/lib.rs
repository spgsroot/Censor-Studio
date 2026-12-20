//! Censor Studio core: Er0mangaSeg + mosaic + white-stroke censorship
//! detection, region management, window planning, Qwen-Image 2.1 inpainting
//! backends, hooks, and MCP server.

#[macro_use]
pub mod locale;

pub mod align;
pub mod artifact_detector;
mod audit;
pub mod comparison;
mod sheets;
pub mod refine;
mod region_edits;
mod retouch;
pub mod engine;
pub mod eromanga_seg;
pub mod hooks;
pub mod inpaint;
pub mod mask;
mod mask_guard;
pub mod mcp;
pub mod media;
pub mod model_pack;
mod onnx;
pub mod plan;
pub mod prompt;
pub mod quality;
pub mod qwen_native;
pub mod runtime;
pub mod state;
pub mod tone;
pub mod types;
pub mod versions;

pub use engine::{Engine, NewRegion, RegionPatch};
pub use eromanga_seg::{DetectionLayers, Er0mangaSeg};
pub use types::{
    AppConfig, BBox, DetectionConfig, Event, HookDef, HooksConfig, InpaintReport, Job, JobStatus,
    MediaFile, MediaSummary, OutputConfig, QwenConfig, Region, RegionKind, RegionSettings,
    ServerConfig, Window,
};
