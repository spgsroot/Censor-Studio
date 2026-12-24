//! Read-only inspection except for explicitly requested diagnostic PNGs.
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use image::{GrayImage, Rgb, RgbImage};
use serde_json::{Value, json};

use crate::{Engine, artifact_detector, media};

const MODELS: [&str; 4] = ["pal", "vst", "hadm-l", "hadm-g"];
const MODEL_FILES: [&str; 4] = ["pal.pt", "vst.pt", "HADM-L.pth", "HADM-G.pth"];

// Serialize model workers with native generation, including overlapping HTTP calls.
pub(crate) static MODEL_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn models_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("CENSOR_QA_MODELS") {
        return Some(PathBuf::from(dir));
    }
    let root = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|p| p.join(".local/share")))?;
    Some(root.join("censor-studio/models/artifacts"))
}

fn qa_python() -> std::ffi::OsString {
    if let Some(python) = std::env::var_os("CENSOR_QA_PYTHON") {
        return python;
    }
    // A Finder-launched app does not inherit the shell's virtual environment.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(home) = std::env::home_dir() {
        let python = home.join(".local/share/censor-studio/venv/bin/python");
        if python.is_file() {
            return python.into_os_string();
        }
    }
    "python".into()
}

fn installed(dir: Option<&Path>) -> Vec<String> {
    MODELS
        .iter()
        .zip(MODEL_FILES)
        .filter(|(_, file)| dir.is_some_and(|p| p.is_absolute() && p.join(file).is_file()))
        .map(|(name, _)| name.to_string())
        .collect()
}

fn auto_enabled() -> bool {
    std::env::var("CENSOR_QA_AUTO").map_or(true, |s| {
        !matches!(s.to_ascii_lowercase().as_str(), "off" | "false" | "0")
    })
}

pub(crate) fn model_status() -> Value {
    let dir = models_dir();
    json!({"auto_hadm":auto_enabled(),"model_dir":dir,"files_present":installed(dir.as_deref()),
        "device":std::env::var("CENSOR_QA_DEVICE").unwrap_or_else(|_|"auto".into())})
}

fn automatic(
    enabled: bool,
    pixels: u32,
    available: Vec<String>,
) -> (Vec<String>, Option<&'static str>) {
    if !enabled {
        return (vec![], Some("auto_disabled"));
    }
    if pixels == 0 {
        return (vec![], Some("empty_mask"));
    }
    let selected: Vec<_> = available
        .into_iter()
        .filter(|name| name.starts_with("hadm-"))
        .collect();
    let reason = match selected.len() {
        0 => Some("no_hadm_files"),
        1 => Some("only_one_hadm_file"),
        _ => None,
    };
    (selected, reason)
}

/// Hash weights once per file stamp per server, not once per page (HADM: ~11 GiB).
fn model_digest(path: &Path) -> Result<Option<String>> {
    use sha2::{Digest, Sha256};
    use std::{
        collections::HashMap,
        fs::File,
        sync::{LazyLock, Mutex},
        time::SystemTime,
    };
    type Stamp = (u64, SystemTime, Option<SystemTime>);
    type Cache = HashMap<PathBuf, (Stamp, String)>;
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);
    let stamp = |m: std::fs::Metadata| -> Result<Stamp> {
        ensure!(m.is_file(), "not a regular model file");
        Ok((m.len(), m.modified()?, m.created().ok()))
    };
    if !path.try_exists()? {
        return Ok(None);
    }
    let before = stamp(path.metadata()?)?;
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((old, digest)) = cache.get(path)
        && old == &before
    {
        return Ok(Some(digest.clone()));
    }
    let mut digest = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut digest)?;
    ensure!(
        before == stamp(path.metadata()?)?,
        "model changed during hashing"
    );
    let hash = format!("{:x}", digest.finalize());
    cache.insert(path.to_owned(), (before, hash.clone()));
    Ok(Some(hash))
}

pub(crate) fn audit_selection(detectors: &[String]) -> (Vec<String>, Option<&'static str>) {
    if matches!(detectors, [name] if name == "auto") {
        automatic(auto_enabled(), 1, installed(models_dir().as_deref()))
    } else {
        (detectors.to_vec(), None)
    }
}

/// Stable key for nonempty-mask audits. A model install, removal or replacement
/// must not silently reuse a math-only verdict or a different model's scores.
pub(crate) fn audit_profile(detectors: &[String]) -> Result<String> {
    let dir = models_dir();
    let auto = matches!(detectors, [name] if name == "auto");
    let (selected, note) = audit_selection(detectors);
    let mut files = vec![];
    for name in &selected {
        let index = MODELS
            .iter()
            .position(|m| m == name)
            .context("unknown detector")?;
        let path = dir.as_ref().map(|d| d.join(MODEL_FILES[index]));
        let digest = path.as_deref().map(model_digest).transpose()?.flatten();
        files.push((name, path, digest));
    }
    let worker = (!selected.is_empty()).then(|| {
        (
            std::env::var("CENSOR_QA_DEVICE").ok(),
            qa_python().to_string_lossy().into_owned(),
            crate::versions::hash(include_bytes!("../../../scripts/artifact_models.py")),
            crate::versions::hash(include_bytes!("../../../scripts/hadm.py")),
        )
    });
    // Increment the policy revision when changing QA between releases.
    let key = (2, env!("CARGO_PKG_VERSION"), auto, note, files, worker);
    Ok(crate::versions::hash(&serde_json::to_vec(&key)?))
}

// Ship the adapter with the binary, not a script resolved relative to an input folder.
async fn neural(
    original: &RgbImage,
    result: &RgbImage,
    mask: &GrayImage,
    detectors: &[String],
) -> Result<Value> {
    let _guard = MODEL_GATE.lock().await;
    let tmp = tempfile::tempdir()?;
    for (name, code) in [
        (
            "artifact_models.py",
            include_str!("../../../scripts/artifact_models.py"),
        ),
        ("hadm.py", include_str!("../../../scripts/hadm.py")),
    ] {
        std::fs::write(tmp.path().join(name), code)?;
    }
    // A restore or regeneration can replace the live paths while waiting for the GPU.
    // Feed the worker exactly the pixels inspected by the mathematical detector.
    original.save(tmp.path().join("source.png"))?;
    result.save(tmp.path().join("result.png"))?;
    mask.save(tmp.path().join("mask.png"))?;
    let mut cmd = tokio::process::Command::new(qa_python());
    cmd.current_dir(tmp.path())
        .args(["-I", "-B", "-X", "utf8", "artifact_models.py"])
        .args(["source.png", "result.png", "mask.png", "--detectors"])
        .args(detectors)
        .stdin(Stdio::null())
        .kill_on_drop(true);
    if let Some(dir) = models_dir() {
        ensure!(
            dir.is_absolute(),
            "CENSOR_QA_MODELS must be an absolute directory"
        );
        cmd.arg("--model-dir").arg(dir);
    }
    if std::env::var("CENSOR_QA_DEVICE").as_deref() != Ok("cpu") {
        crate::qwen_native::release_cached_context()?;
    }
    let output = tokio::time::timeout(Duration::from_secs(600), cmd.output())
        .await
        .context("model inspection exceeded 600s")?
        .context("could not start CENSOR_QA_PYTHON")?;
    let reports: Value = serde_json::from_slice(&output.stdout).with_context(|| {
        let msg = String::from_utf8_lossy(&output.stderr);
        format!(
            "model worker failed ({}): {}",
            output.status,
            msg.chars().take(1200).collect::<String>()
        )
    })?;
    ensure!(
        detectors.iter().all(|d| reports.get(d).is_some()),
        "incomplete model response"
    );
    ensure!(
        output.status.success() || detectors.iter().any(|d| reports[d].get("error").is_some()),
        "model worker failed: {}",
        output.status
    );
    Ok(reports)
}

fn mark(image: &mut RgbImage, findings: &Value, color: Rgb<u8>) -> Result<()> {
    for finding in findings.as_array().into_iter().flatten() {
        let b: crate::BBox = serde_json::from_value(finding["bbox"].clone())?;
        let (x, y) = (b.x.saturating_sub(2), b.y.saturating_sub(2));
        let (r, d) = (
            b.right().saturating_add(2).min(image.width()),
            b.bottom().saturating_add(2).min(image.height()),
        );
        if r > x && d > y {
            let rect = imageproc::rect::Rect::at(x as i32, y as i32).of_size(r - x, d - y);
            imageproc::drawing::draw_hollow_rect_mut(image, rect, color);
        }
    }
    Ok(())
}

/// The scores use different units. Never average them or substitute zero for a missing model.
pub async fn inspect(
    original: &Path,
    result: &Path,
    mask: &GrayImage,
    detectors: &[String],
    overlay: Option<&Path>,
) -> Result<Value> {
    inspect_with_view(original, result, mask, detectors, overlay, None).await
}

pub async fn inspect_with_view(
    original: &Path,
    result: &Path,
    mask: &GrayImage,
    detectors: &[String],
    overlay: Option<&Path>,
    comparison: Option<(&Path, Option<crate::BBox>)>,
) -> Result<Value> {
    let auto = matches!(detectors, [name] if name=="auto");
    ensure!(
        auto || detectors.iter().all(|s| MODELS.contains(&s.as_str())),
        "expected auto alone, or a list of pal, vst, hadm-l, hadm-g"
    );
    let source = media::decode_image(original)?.into_rgb8();
    let mut saved = media::decode_image(result)?.into_rgb8();
    let math = artifact_detector::inspect(&source, &saved, mask)?;
    let pixels = crate::mask::count_nonzero(mask);
    let (selected, note) = if auto {
        automatic(auto_enabled(), pixels, installed(models_dir().as_deref()))
    } else {
        (detectors.to_vec(), None)
    };
    let detectors = selected.as_slice();
    let mut report = json!({"math":math, "mask_pixels":pixels, "models":{}, "complete":true,
        "selection":{"auto":auto,"detectors":detectors,"note":note}});
    if pixels == 0 {
        report["warning"] =
            json!("Empty effective mask: only outside changes can be assessed. Check annotations.");
    }
    if !detectors.is_empty() {
        match neural(&source, &saved, mask, detectors).await {
            Ok(models) => {
                report["complete"] =
                    json!(detectors.iter().all(|d| models[d]["score"].is_number()));
                report["models"] = models;
            }
            Err(e) => {
                report["complete"] = json!(false);
                report["model_error"] = json!(format!("{e:#}"));
            }
        }
    }
    if overlay.is_some() || comparison.is_some() {
        let plain = comparison.map(|_| saved.clone());
        for name in MODELS {
            let color = if name.starts_with("hadm") {
                Rgb([255, 170, 0])
            } else {
                Rgb([0, 170, 255])
            };
            mark(&mut saved, &report["models"][name]["findings"], color)?;
        }
        mark(&mut saved, &report["math"]["findings"], Rgb([255, 25, 55]))?;
        if let (Some((path, bbox)), Some(plain)) = (comparison, plain) {
            report["comparison"] =
                crate::comparison::render(&source, &plain, mask, &saved, bbox, path)?;
        }
    }
    if let Some(path) = overlay {
        let mut file = std::fs::File::create_new(path)
            .with_context(|| format!("cannot create new overlay {}", path.display()))?;
        saved.write_to(&mut file, image::ImageFormat::Png)?;
        report["overlay_path"] = json!(path);
    }
    Ok(report)
}

impl Engine {
    pub fn result_mask(&self, id: &str) -> Result<(GrayImage, Option<String>)> {
        let entry = self.get_media(id)?;
        let output = self.result_location(&entry);
        if let Some(version) = crate::versions::matched_version(&entry, &output)? {
            let path = crate::versions::mask_path(&entry, &output, &version)?;
            return Ok((crate::state::load_mask(&path)?, Some(version)));
        }
        Ok((self.effective_mask(id)?, None))
    }

    pub async fn inspect_result(
        &self,
        id: &str,
        version: Option<&str>,
        detectors: &[String],
        overlay: bool,
    ) -> Result<Value> {
        self.inspect_view(id, version, detectors, overlay, None)
            .await
    }

    pub async fn inspect_view(
        &self,
        id: &str,
        version: Option<&str>,
        detectors: &[String],
        overlay: bool,
        comparison: Option<(&Path, Option<crate::BBox>)>,
    ) -> Result<Value> {
        let entry = self.get_media(id)?;
        let output = self.result_location(&entry);
        let matched = match version {
            Some(id) => Some(id.to_owned()),
            None => crate::versions::matched_version(&entry, &output)?,
        };
        let (result, mask) = if let Some(version) = matched.as_deref() {
            let (result, mask) = crate::versions::inspection_paths(&entry, &output, version)?;
            (result, crate::state::load_mask(&mask)?)
        } else {
            (output, self.effective_mask(id)?)
        };
        let path: Option<PathBuf> = overlay.then(|| {
            entry
                .path
                .with_file_name(format!("qa-{}.censor-overlay.png", uuid::Uuid::new_v4()))
        });
        let mut report = inspect_with_view(
            &entry.path,
            &result,
            &mask,
            detectors,
            path.as_deref(),
            comparison,
        )
        .await?;
        report["version_id"] = json!(matched);
        report["mask_source"] = json!(if matched.is_some() {
            "snapshot"
        } else {
            "current_annotations_unverified"
        });
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auto_only_uses_installed_hadm_for_nonempty_masks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let files = || installed(Some(dir.path()));
        assert_eq!(automatic(true, 50, files()).1, Some("no_hadm_files"));
        for name in ["HADM-L.pth", "pal.pt"] {
            std::fs::write(dir.path().join(name), [])?;
        }
        assert_eq!(automatic(true, 50, files()).0, ["hadm-l"]);
        std::fs::write(dir.path().join("HADM-G.pth"), [])?;
        assert_eq!(automatic(true, 50, files()).0, ["hadm-l", "hadm-g"]);
        assert!(automatic(false, 50, files()).0.is_empty());
        assert!(automatic(true, 0, files()).0.is_empty());
        Ok(())
    }
}
