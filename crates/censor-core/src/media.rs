use std::{
    collections::HashSet,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, anyhow};
use image::{DynamicImage, ImageFormat, ImageReader};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::types::{MediaFile, now_secs};

pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "jpe", "jfif", "webp", "gif", "bmp", "tif", "tiff", "tga", "ico", "pnm",
    "pbm", "pgm", "ppm", "pam", "qoi", "avif", "hdr", "exr", "ff", "farbfeld",
];

pub fn is_supported_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            let ext = ext.to_ascii_lowercase();
            SUPPORTED_EXTENSIONS.iter().any(|known| *known == ext)
        })
        .unwrap_or(false)
}

pub fn id_for_path(path: &Path) -> String {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(canonical.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    digest[..8].iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn sidecar_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "image".into());
    path.with_file_name(format!("{name}.censor.json"))
}

pub fn mask_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "image".into());
    path.with_file_name(format!("{name}.censor-mask.png"))
}

pub fn overlay_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "image".into());
    path.with_file_name(format!("{name}.censor-overlay.png"))
}

pub fn output_path(
    source: &Path,
    output_dir: Option<&Path>,
    suffix: &str,
    format: &str,
) -> PathBuf {
    let dir = output_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| source.parent().map(Path::to_path_buf).unwrap_or_default());
    let stem = source
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "image".into());
    let source_ext = source
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .unwrap_or_else(|| "png".into());
    let ext = match format.to_ascii_lowercase().as_str() {
        "auto" => match source_ext.as_str() {
            "webp" => "webp".into(),
            _ => "png".into(),
        },
        "jpeg" | "jpg" => "jpg".into(),
        other => other.to_string(),
    };
    dir.join(format!("{stem}{suffix}.{ext}"))
}

/// Pre-lossless auto JPEGs are for review/resume only. Never route a new
/// auto write to the legacy encoder or copy JPEG bytes into a PNG history.
pub(crate) fn legacy_jpeg(source: &Path, cfg: &crate::types::OutputConfig) -> Option<PathBuf> {
    let ext = source.extension()?.to_str()?.to_ascii_lowercase();
    if !cfg.format.eq_ignore_ascii_case("auto") || !matches!(ext.as_str(), "jpg" | "jpeg" | "jpe" | "jfif") {
        return None;
    }
    let legacy = output_path(source, cfg.dir.as_deref(), &cfg.suffix, "jpeg");
    (legacy != source && (!legacy.is_file() || legacy.canonicalize().ok() != source.canonicalize().ok()))
        .then_some(legacy)
}

pub(crate) fn review_path(source: &Path, cfg: &crate::types::OutputConfig) -> PathBuf {
    let dest = output_path(source, cfg.dir.as_deref(), &cfg.suffix, &cfg.format);
    if !dest.exists() && let Some(old) = legacy_jpeg(source, cfg).filter(|p| p.is_file()) {
        return old;
    }
    dest
}

pub fn decode_image(path: &Path) -> Result<DynamicImage> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("failed to open {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("failed to sniff image format of {}", path.display()))?;
    reader
        .decode()
        .with_context(|| format!("failed to decode {}", path.display()))
}

pub fn read_dimensions(path: &Path) -> Result<(u32, u32, String)> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("failed to open {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("failed to sniff image format of {}", path.display()))?;
    let format = match reader.format() {
        Some(format) => format_name(format).to_string(),
        None => path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("unknown")
            .to_ascii_lowercase(),
    };
    let (width, height) = reader
        .into_dimensions()
        .with_context(|| format!("failed to read dimensions of {}", path.display()))?;
    Ok((width, height, format))
}

fn format_name(format: ImageFormat) -> &'static str {
    match format {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpeg",
        ImageFormat::Gif => "gif",
        ImageFormat::WebP => "webp",
        ImageFormat::Pnm => "pnm",
        ImageFormat::Tiff => "tiff",
        ImageFormat::Tga => "tga",
        ImageFormat::Dds => "dds",
        ImageFormat::Bmp => "bmp",
        ImageFormat::Ico => "ico",
        ImageFormat::Hdr => "hdr",
        ImageFormat::OpenExr => "exr",
        ImageFormat::Farbfeld => "ff",
        ImageFormat::Avif => "avif",
        ImageFormat::Qoi => "qoi",
        _ => "unknown",
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ScanError {
    pub path: PathBuf,
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ScanResult {
    pub media: Vec<MediaFile>,
    pub skipped: Vec<ScanError>,
}

/// Scans files and/or directories. Directories are traversed recursively and
/// every image format bundled with the `image` crate is accepted.
pub fn scan_paths(inputs: &[PathBuf]) -> Result<ScanResult> {
    scan_with_output(inputs, &crate::types::OutputConfig::default())
}

/// Don't feed generated layers and results back into the detector. Explicit file
/// arguments remain authoritative, even if they match a reserved suffix.
pub(crate) fn scan_with_output(inputs: &[PathBuf], output: &crate::types::OutputConfig) -> Result<ScanResult> {
    let suffix = output.suffix.to_lowercase();
    let export = output.dir.as_ref().and_then(|dir| dir.canonicalize().ok());
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    let mut result = ScanResult::default();
    let mut candidates: Vec<(PathBuf, Option<String>, String)> = Vec::new();

    for input in inputs {
        let input = if input.is_absolute() {
            input.clone()
        } else {
            std::env::current_dir()?.join(input)
        };
        if input.is_file() {
            if !is_supported_path(&input) {
                result.skipped.push(ScanError {
                    path: input.clone(),
                    error: "unsupported media extension".into(),
                });
                continue;
            }
            let canonical = std::fs::canonicalize(&input).unwrap_or(input.clone());
            if seen_paths.insert(canonical) {
                let name = input
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                candidates.push((input, None, name));
            }
        } else if input.is_dir() {
            let root = input.clone();
            let folder_name = root
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| root.display().to_string());
            // An empty suffix is valid for a separate output directory. Skip
            // that subtree, but still allow an explicit scan of the export root.
            let nested_export = root.canonicalize().ok().and_then(|canonical| {
                let rel = export.as_ref()?.strip_prefix(canonical).ok()?;
                (!rel.as_os_str().is_empty()).then(|| root.join(rel))
            });
            for entry in WalkDir::new(&root).follow_links(false).into_iter().filter_entry(|e| {
                nested_export.as_deref() != Some(e.path())
            }) {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(error) => {
                        result.skipped.push(ScanError {
                            path: error
                                .path()
                                .map(Path::to_path_buf)
                                .unwrap_or_else(|| root.clone()),
                            error: error.to_string(),
                        });
                        continue;
                    }
                };
                if !entry.file_type().is_file() {
                    continue;
                }
                let path = entry.path().to_path_buf();
                // A second directory scan must not detect the previous run's
                // masks and overlays, recursively generating more artifacts.
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                let stem = path.file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
                if name.ends_with(".censor-mask.png") || name.ends_with(".censor-overlay.png")
                    || stem.ends_with("_decensored") || (!suffix.is_empty() && stem.ends_with(&suffix)) {
                    continue;
                }
                if !is_supported_path(&path) {
                    continue;
                }
                let canonical = std::fs::canonicalize(&path).unwrap_or(path.clone());
                if !seen_paths.insert(canonical) {
                    continue;
                }
                let relative = path
                    .strip_prefix(&root)
                    .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|_| {
                        path.file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    });
                candidates.push((path, Some(folder_name.clone()), relative));
            }
        } else {
            result.skipped.push(ScanError {
                path: input,
                error: "path does not exist".into(),
            });
        }
    }

    candidates.sort_by(|a, b| a.0.to_string_lossy().cmp(&b.0.to_string_lossy()));
    for (path, folder, relative) in candidates {
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) => {
                result.skipped.push(ScanError {
                    path,
                    error: error.to_string(),
                });
                continue;
            }
        };
        match read_dimensions(&path) {
            Ok((width, height, format)) => {
                let name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let id = id_for_path(&path);
                let mut media = MediaFile {
                    id,
                    path: path.clone(),
                    relative,
                    name,
                    folder,
                    width,
                    height,
                    format,
                    bytes: metadata.len(),
                    regions: Vec::new(),
                    detected: false,
                    mask_path: None,
                    overlay_path: None,
                    output_path: None,
                    error: None,
                    warnings: Vec::new(),
                };
                if let Err(error) = crate::state::load_sidecar(&mut media) {
                    media.warnings.push(format!("sidecar: {error}"));
                }
                result.media.push(media);
            }
            Err(error) => result.skipped.push(ScanError {
                path,
                error: format!("{error:#}"),
            }),
        }
    }
    if result.media.is_empty() && inputs.is_empty() {
        return Err(anyhow!("no input paths were provided"));
    }
    Ok(result)
}

/// Captures the current timestamp for logs; separated to make tests easy.
pub fn timestamp() -> u64 {
    now_secs()
}

/// Grabs an image's bytes for HTTP uploads without decoding twice.
pub fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut reader, &mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extensions_are_case_insensitive() {
        assert!(is_supported_path(Path::new("a.PNG")));
        assert!(is_supported_path(Path::new("a.webp")));
        assert!(!is_supported_path(Path::new("a.txt")));
    }

    #[test]
    fn directory_scan_ignores_generated_layers_but_explicit_paths_still_work() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("page.png");
        let mask = mask_path(&source);
        for path in [&source, &mask, &overlay_path(&source)] {
            image::GrayImage::new(8, 8).save(path).unwrap();
        }
        let scan = scan_paths(&[dir.path().to_owned()]).unwrap();
        assert_eq!(scan.media.len(), 1);
        assert_eq!(scan.media[0].path, source);
        assert_eq!(scan_paths(&[mask]).unwrap().media.len(), 1);
    }

    #[test]
    fn repeat_scan_skips_results_and_nested_export_not_explicit_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let export = root.join("output");
        std::fs::create_dir(&export).unwrap();
        for name in ["1.png", "1_DECENSORED.png", "1_clean.png", "output/1.png"] {
            image::GrayImage::new(8, 8).save(root.join(name)).unwrap();
        }
        let mut cfg = crate::types::OutputConfig {
            suffix: "_clean".into(), dir: Some(export.clone()), ..Default::default()
        };
        let scan = |path: &Path, cfg: &crate::types::OutputConfig| scan_with_output(&[path.into()], cfg).unwrap().media;
        assert_eq!(scan(root, &cfg).len(), 1);
        assert_eq!(scan(&root.join("1_clean.png"), &cfg).len(), 1);
        assert_eq!(scan(&export, &cfg).len(), 1);
        cfg.suffix.clear();
        assert_eq!(scan(root, &cfg).len(), 2);
    }

    #[test]
    fn output_paths_keep_stem_and_magic_names() {
        let out = output_path(
            Path::new("C:/tmp/foo.jpg"),
            None,
            "_decensored",
            "auto",
        );
        assert_eq!(out, PathBuf::from("C:/tmp/foo_decensored.png"));
        assert_eq!(output_path(Path::new("foo.jpg"), None, "_d", "jpeg"), PathBuf::from("foo_d.jpg"));
        assert_eq!(output_path(Path::new("foo.WEBP"), None, "_d", "auto"), PathBuf::from("foo_d.webp"));
        let out = output_path(Path::new("C:/tmp/foo.tif"), Some(Path::new("C:/out")), "_d", "auto");
        assert_eq!(out, PathBuf::from("C:/out/foo_d.png"));
    }
}
