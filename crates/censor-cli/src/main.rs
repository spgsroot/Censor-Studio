use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use censor_core::{
    AppConfig, Engine, RegionKind, types::MediaFile,
    media,
};
use serde_json::{Value, json};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "censor",
    version,
    about = "Censor Studio CLI: detection, LaMa and Qwen inpainting, MCP server"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Detect censorship on image files and/or folders. Writes sidecar regions, mask and overlay.
    Detect {
        paths: Vec<PathBuf>,
        #[arg(long)]
        threshold: Option<f32>,
        #[arg(long)]
        grow: Option<u32>,
        #[arg(long)]
        blur: Option<f32>,
        /// Adapt grow/blur to small regions (false for fixed padding).
        #[arg(long, action = clap::ArgAction::Set)]
        adaptive_mask: Option<bool>,
        #[arg(long)]
        min_area: Option<u32>,
        #[arg(long)]
        merge_gap: Option<u32>,
        #[arg(long, conflicts_with = "no_model")]
        model: Option<PathBuf>,
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        no_model: bool,
        /// Enable the configured detector even when the saved setting is off.
        #[arg(long, conflicts_with = "no_model")]
        use_model: bool,
        #[arg(long)]
        no_mosaic: bool,
        #[arg(long)]
        json: bool,
    },
    /// Detect (optional) and inpaint files or folders. LaMa runs offline without prompts.
    Inpaint {
        paths: Vec<PathBuf>,
        #[arg(long)]
        detect: bool,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        negative_prompt: Option<String>,
        #[arg(long)]
        /// lama (LaMa Manga), native (Qwen), fill, comfyui or command.
        backend: Option<String>,
        /// Device for LaMa Manga and detection: auto, cpu, cuda or cuda:N.
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        comfyui_url: Option<String>,
        #[arg(long)]
        workflow: Option<PathBuf>,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long)]
        cfg: Option<f32>,
        #[arg(long)]
        denoise: Option<f32>,
        #[arg(long)]
        seed: Option<i64>,
        #[arg(long)]
        resolution: Option<u32>,
        #[arg(long)]
        context: Option<u32>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        #[arg(long)]
        format: Option<String>,
        #[arg(long)]
        suffix: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Preview detection and inpainting windows for a single image (detects first if no regions).
    Plan {
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Run an MCP server (stdio by default, Streamable HTTP with --http).
    #[command(alias = "serve")]
    Mcp {
        #[arg(long)]
        http: bool,
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        token: Option<String>,
    },
    /// Copy finished inpaint outputs into a folder (defaults to config output.dir).
    Export {
        paths: Vec<PathBuf>,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Render the detection overlay, optionally highlighting one region by id or 0-based index.
    Overlay {
        path: PathBuf,
        #[arg(long)]
        region_id: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Show, reset or print the path to the saved config.
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Compare a saved result to its original using an effective grayscale edit mask. JSON output.
    Inspect {
        original: PathBuf,
        result: PathBuf,
        #[arg(long)]
        mask: PathBuf,
        /// Optional local models: auto (installed HADM), or comma-separated pal,vst,hadm-l,hadm-g.
        #[arg(long, value_delimiter = ',')]
        detectors: Vec<String>,
        /// Write a new PNG with suspect areas highlighted; never overwrite.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Write a new 2x2 PNG: original, effective mask, result, findings.
        #[arg(long)]
        comparison: Option<PathBuf>,
    },
    /// Show engine status and detected local resources.
    Status {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum ConfigAction {
    Show,
    Path,
    Reset,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect { original, result, mask, detectors, overlay, comparison } => {
            let mask = censor_core::state::load_mask(&mask)?;
            let report = censor_core::quality::inspect_with_view(&original, &result, &mask, &detectors, overlay.as_deref(), comparison.as_deref().map(|p| (p,None))).await?;
            println!("{}", serde_json::to_string(&report)?);
            if report["complete"] != true { bail!("one or more requested detectors failed; see JSON") }
        }
        Command::Detect {
            paths,
            threshold,
            grow,
            blur,
            adaptive_mask,
            min_area,
            merge_gap,
            model,
            device,
            no_model,
            use_model,
            no_mosaic,
            json,
        } => {
            ensure_paths(&paths)?;
            let mut config = AppConfig::load();
            if let Some(value) = threshold {
                config.detection.threshold = value;
            }
            if let Some(value) = grow {
                config.detection.mask_grow = value;
            }
            if let Some(value) = blur {
                config.detection.mask_blur = value;
            }
            if let Some(value) = adaptive_mask {
                config.detection.adaptive_mask = value;
            }
            if let Some(value) = min_area {
                config.detection.min_region_area = value;
            }
            if let Some(value) = merge_gap {
                config.detection.merge_gap = value;
            }
            if let Some(value) = model {
                config.detection.use_model = true;
                config.detection.model_path = Some(value);
            }
            if let Some(value) = device {
                config.detection.device = value;
            }
            if no_model {
                config.detection.use_model = false;
            } else if use_model {
                if censor_core::runtime::resolve_model_path(config.detection.model_path.as_deref()).is_none() {
                    bail!("No detector found. Supply --model with an Er0mangaSeg .onnx or .pt file, or omit --use-model for built-in detection.");
                }
                config.detection.use_model = true;
            }
            if no_mosaic {
                config.detection.detect_mosaic = false;
            }
            let engine = Engine::with_config(config);
            let scan = add_and_report(&engine, &paths)?;
            let mut out = Vec::new();
            for item in &scan.media {
                let media = engine.detect_media(&item.id).await?;
                out.push(detect_summary(&media, json));
            }
            engine.wait_for_hooks().await;
            if json {
                print_json(&json!({
                    "detected": out,
                    "skipped": scan.skipped,
                }))?;
            } else {
                for item in out {
                    print_detect_text(&item);
                }
                print_skipped(&scan.skipped);
            }
        }
        Command::Inpaint {
            paths,
            detect,
            prompt,
            negative_prompt,
            backend,
            device,
            comfyui_url,
            workflow,
            steps,
            cfg,
            denoise,
            seed,
            resolution,
            context,
            model,
            output_dir,
            format,
            suffix,
            json,
        } => {
            ensure_paths(&paths)?;
            let mut config = AppConfig::load();
            if let Some(value) = prompt {
                config.qwen.prompts.clear();
                config.qwen.prompt = value;
            }
            if let Some(value) = negative_prompt {
                config.qwen.negative_prompt = value;
            }
            if let Some(value) = backend {
                config.qwen.backend = value;
            }
            if let Some(value) = device {
                config.detection.device = value;
            }
            if let Some(value) = comfyui_url {
                config.qwen.comfyui_url = value;
            }
            if let Some(value) = workflow {
                config.qwen.comfyui_workflow = Some(value);
            }
            if let Some(value) = steps {
                config.qwen.steps = value;
            }
            if let Some(value) = cfg {
                config.qwen.true_cfg_scale = value;
            }
            if let Some(value) = denoise {
                config.qwen.denoise = value;
            }
            if let Some(value) = seed {
                config.qwen.seed = value;
            }
            if let Some(value) = resolution {
                config.qwen.output_resolution = value;
            }
            if let Some(value) = context {
                config.qwen.window_context = value;
            }
            if let Some(value) = model {
                config.qwen.model = value;
            }
            if let Some(value) = output_dir {
                config.output.dir = Some(value);
            }
            if let Some(value) = format {
                config.output.format = value;
            }
            if let Some(value) = suffix {
                config.output.suffix = value;
            }
            let engine = Engine::with_config(config);
            let scan = add_and_report(&engine, &paths)?;
            let mut reports = Vec::new();
            let mut failures = 0;
            for item in &scan.media {
                let result = async {
                    if detect {
                        engine.detect_media(&item.id).await?;
                    }
                    engine.inpaint_media(&item.id).await
                }.await;
                match result {
                    Ok(report) => reports.push(serde_json::to_value(report)?),
                    Err(error) => {
                        failures += 1;
                        let entry = json!({
                            "media_id": item.id,
                            "path": item.path,
                            "error": format!("{error:#}"),
                        });
                        if !json {
                            eprintln!("failed: {}: {error:#}", item.path.display());
                        }
                        reports.push(entry);
                    }
                }
            }
            engine.wait_for_hooks().await;
            if json {
                print_json(&json!({"reports": reports, "skipped": scan.skipped}))?;
            } else {
                for report in &reports {
                    if let Some(error) = report.get("error").and_then(Value::as_str) {
                        println!("{}: ERROR {error}", report_text(report, "path"));
                    } else {
                        let path = report_text(report, "output_path");
                        let windows = report.get("windows").and_then(Value::as_u64).unwrap_or(0);
                        let regions = report.get("regions").and_then(Value::as_u64).unwrap_or(0);
                        let provider = report.get("onnx_provider").and_then(Value::as_str).unwrap_or_else(|| report_text(report, "backend"));
                        println!("{path}: {windows} window(s), {regions} region(s) [{provider}]");
                    }
                }
                print_skipped(&scan.skipped);
            }
            if failures > 0 {
                bail!("inpainting failed for {failures} image(s)");
            }
        }
        Command::Plan { path, json } => {
            ensure_paths(std::slice::from_ref(&path))?;
            let engine = Engine::new();
            let scan = add_and_report(&engine, std::slice::from_ref(&path))?;
            let Some(item) = scan.media.first() else {
                bail!("no supported image found at {}", path.display());
            };
            let media = engine.get_media(&item.id)?;
            if media.regions.is_empty() {
                engine.detect_media(&item.id).await?;
            }
            engine.wait_for_hooks().await;
            let regions = engine.get_regions(&item.id)?;
            let windows = engine.preview_plan(&item.id)?;
            let value = json!({
                "media": item,
                "regions": regions,
                "windows": windows,
                "skipped": scan.skipped,
            });
            if json {
                print_json(&value)?;
            } else {
                println!("{}: {} region(s), {} window(s)", item.path.display(), regions.len(), windows.len());
                for window in &windows {
                    println!(
                        "  window {}x{} at ({},{}) regions={} merged={} prompt={:?}",
                        window.bbox.width,
                        window.bbox.height,
                        window.bbox.x,
                        window.bbox.y,
                        window.region_ids.len(),
                        window.merged,
                        truncate(&window.prompt, 100),
                    );
                }
            }
        }
        Command::Export { paths, dir, json } => {
            let engine = Engine::new();
            let scan_skipped = if paths.is_empty() {
                Vec::new()
            } else {
                add_and_report(&engine, &paths)?.skipped
            };
            let mut report = engine.export_outputs(dir.as_deref())?;
            if !scan_skipped.is_empty() {
                report["scan_skipped_count"] = json!(scan_skipped.len());
                report["scan_skipped"] = json!(
                    scan_skipped
                        .iter()
                        .map(|item| json!({
                            "path": item.path,
                            "error": item.error,
                        }))
                        .collect::<Vec<_>>()
                );
            }
            engine.wait_for_hooks().await;
            if json {
                print_json(&report)?;
            } else {
                let exported = report.get("exported_count").and_then(Value::as_u64).unwrap_or(0);
                let copied = report.get("copied_count").and_then(Value::as_u64).unwrap_or(0);
                let missing = report.get("missing").and_then(Value::as_array).map(|v| v.len()).unwrap_or(0);
                println!("exported {exported} (copied {copied}, missing {missing}) -> {}", report_text(&report, "dir"));
                print_skipped(&scan_skipped);
            }
        }
        Command::Overlay { path, region_id, out, json } => {
            ensure_paths(std::slice::from_ref(&path))?;
            let engine = Engine::new();
            let scan = add_and_report(&engine, std::slice::from_ref(&path))?;
            let Some(item) = scan.media.first() else {
                bail!("no supported image found at {}", path.display());
            };
            let media = engine.get_media(&item.id)?;
            if media.regions.is_empty() {
                engine.detect_media(&item.id).await?;
            }
            let regions = engine.get_regions(&item.id)?;
            if regions.is_empty() {
                bail!("no regions detected in {}", path.display());
            }
            let selected = resolve_region_id(&regions, region_id.as_deref())?;
            let image = engine.render_overlay_image(&item.id, Some(&selected))?;
            let out = out.unwrap_or_else(|| {
                let stem = path.file_stem().and_then(|v| v.to_str()).unwrap_or("overlay");
                std::env::temp_dir().join(format!("{stem}-overlay-{selected}.png"))
            });
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent)?;
            }
            image.save(&out)?;
            let value = json!({
                "media_id": item.id,
                "region_id": selected,
                "overlay_path": out,
                "highlighted": true,
                "regions": regions.len(),
            });
            if json {
                print_json(&value)?;
            } else {
                println!("{}", out.display());
            }
        }
        Command::Mcp {
            http,
            host,
            port,
            token,
        } => {
            let engine = Engine::new();
            if http {
                let config = engine.config();
                let host = host.unwrap_or(config.server.host);
                let port = port.unwrap_or(config.server.port);
                let token = token.or(config.server.token);
                censor_core::mcp::serve_http(engine, &host, port, token).await?;
            } else {
                censor_core::mcp::serve_stdio(engine).await?;
            }
        }
        Command::Config { action } => match action {
            ConfigAction::Show => print_json(&serde_json::to_value(AppConfig::load())?)?,
            ConfigAction::Path => println!("{}", AppConfig::config_path().display()),
            ConfigAction::Reset => {
                let engine = Engine::new();
                let config = engine.reset_config()?;
                println!("reset: {}", engine.config_path().display());
                print_json(&serde_json::to_value(config)?)?;
            }
        },
        Command::Status { json } => {
            let engine = Engine::new();
            let status = engine.status();
            if json {
                print_json(&status)?;
            } else {
                println!("{}", serde_json::to_string_pretty(&status)?);
            }
        }
    }
    Ok(())
}

fn ensure_paths(paths: &[PathBuf]) -> Result<()> {
    if paths.is_empty() {
        bail!("provide at least one image file or folder");
    }
    Ok(())
}

fn resolve_region_id(
    regions: &[censor_core::Region],
    selector: Option<&str>,
) -> Result<String> {
    if let Some(selector) = selector {
        if let Some(region) = regions.iter().find(|region| region.id == selector) {
            return Ok(region.id.clone());
        }
        if let Ok(index) = selector.parse::<usize>() {
            if let Some(region) = regions.get(index) {
                return Ok(region.id.clone());
            }
            bail!(
                "region index {index} out of range (0..{})",
                regions.len()
            );
        }
        bail!("region {selector:?} not found");
    }
    let Some(first) = regions.first() else {
        bail!("no regions detected");
    };
    Ok(first.id.clone())
}

fn add_and_report(engine: &Engine, paths: &[PathBuf]) -> Result<media::ScanResult> {
    let scan = engine.add_paths(paths)?;
    if scan.media.is_empty() {
        let skipped = scan
            .skipped
            .iter()
            .map(|item| format!("{}: {}", item.path.display(), item.error))
            .collect::<Vec<_>>()
            .join("; ");
        bail!(
            "no supported images found in {} ({skipped})",
            paths
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(scan)
}

fn print_json(value: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn detect_summary(media: &MediaFile, _json: bool) -> Value {
    json!({
        "id": media.id,
        "path": media.path,
        "width": media.width,
        "height": media.height,
        "confidence_meaning": "mask support, not probability",
        "regions": media.regions.iter().map(|region| json!({
            "id": region.id,
            "kind": region.kind.as_str(),
            "label": region.label,
            "bbox": region.bbox,
            "confidence": region.confidence,
            "enabled": region.enabled,
        })).collect::<Vec<_>>(),
        "region_count": media.regions.len(),
        "warnings": media.warnings,
        "mask_path": media.mask_path,
        "overlay_path": media.overlay_path,
        "sidecar_path": media::sidecar_path(&media.path),
    })
}

fn print_detect_text(value: &Value) {
    let path = value.get("path").and_then(Value::as_str).unwrap_or("?");
    let regions = value.get("region_count").and_then(Value::as_u64).unwrap_or(0);
    println!("{path}: {regions} region(s)");
    if let Some(items) = value.get("regions").and_then(Value::as_array) {
        for region in items {
            let kind = region.get("kind").and_then(Value::as_str).unwrap_or("?");
            let label = region.get("label").and_then(Value::as_str).unwrap_or("");
            let bbox = region.get("bbox").cloned().unwrap_or_default();
            let confidence = region.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            println!(
                "  {kind} {label} bbox=({},{},{},{}) mask_support={confidence:.2}",
                bbox.get("x").and_then(Value::as_u64).unwrap_or(0),
                bbox.get("y").and_then(Value::as_u64).unwrap_or(0),
                bbox.get("width").and_then(Value::as_u64).unwrap_or(0),
                bbox.get("height").and_then(Value::as_u64).unwrap_or(0),
            );
        }
    }
    if let Some(warnings) = value.get("warnings").and_then(Value::as_array) {
        for warning in warnings {
            if let Some(text) = warning.as_str() {
                println!("  warning: {text}");
            }
        }
    }
}

fn print_skipped(skipped: &[media::ScanError]) {
    for item in skipped.iter().take(20) {
        eprintln!("skipped {}: {}", item.path.display(), item.error);
    }
    if skipped.len() > 20 {
        eprintln!("... and {} more skipped", skipped.len() - 20);
    }
}

fn report_text<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("?")
}

fn truncate(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    text.chars().take(limit).collect::<String>() + "…"
}

// Allowed kinds are also used by config prompt templates.
#[allow(dead_code)]
fn region_kinds() -> [RegionKind; 4] {
    [
        RegionKind::Mosaic,
        RegionKind::BlackBar,
        RegionKind::WhiteBar,
        RegionKind::Manual,
    ]
}

#[allow(dead_code)]
fn _path_exists(path: &Path) -> bool {
    path.exists()
}

#[cfg(test)]
mod tests {
    use super::*;
    use censor_core::{BBox, Region, RegionKind};

    fn region(id: &str) -> Region {
        let mut region = Region::new(
            RegionKind::Manual,
            BBox {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
        );
        region.id = id.to_string();
        region
    }

    #[test]
    fn region_selector_accepts_id_and_zero_based_index() {
        let regions = vec![region("alpha"), region("beta"), region("42")];
        assert_eq!(resolve_region_id(&regions, None).unwrap(), "alpha");
        assert_eq!(resolve_region_id(&regions, Some("beta")).unwrap(), "beta");
        assert_eq!(resolve_region_id(&regions, Some("42")).unwrap(), "42");
        assert_eq!(resolve_region_id(&regions, Some("1")).unwrap(), "beta");
        assert_eq!(resolve_region_id(&regions, Some("2")).unwrap(), "42");
        assert!(resolve_region_id(&regions, Some("9")).unwrap_err().to_string().contains("out of range"));
        assert!(resolve_region_id(&regions, Some("missing")).unwrap_err().to_string().contains("not found"));
    }
}
