use std::{
    collections::{HashMap, HashSet, VecDeque},
    panic::AssertUnwindSafe,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use image::{DynamicImage, GenericImageView, GrayImage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    eromanga_seg::{self, DetectionLayers, Er0mangaSeg},
    hooks::{self, HookResult},
    inpaint::{self, RegionSettingsPatch},
    mask, media, plan, runtime, state,
    types::{
        AppConfig, BBox, DetectionConfig, Event, InpaintReport, Job, JobStatus, MediaFile,
        MediaSummary, Region, RegionKind, RegionSettings, now_millis, now_secs,
    },
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RegionPatch {
    pub kind: Option<RegionKind>,
    pub bbox: Option<BBox>,
    /// Omit to keep the current mask; an empty polygon clears the override.
    pub polygon: Option<Vec<[u32; 2]>>,
    pub label: Option<String>,
    pub clear_label: bool,
    pub enabled: Option<bool>,
    pub confidence: Option<f32>,
    pub prompt: Option<String>,
    pub clear_prompt: bool,
    pub settings: Option<RegionSettingsPatch>,
}

impl Default for RegionPatch {
    fn default() -> Self {
        Self {
            kind: None,
            bbox: None,
            polygon: None,
            label: None,
            clear_label: false,
            enabled: None,
            confidence: None,
            prompt: None,
            clear_prompt: false,
            settings: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NewRegion {
    pub kind: RegionKind,
    pub enabled: bool,
    pub bbox: BBox,
    pub polygon: Option<Vec<[u32; 2]>>,
    pub label: Option<String>,
    pub prompt: Option<String>,
    pub confidence: Option<f32>,
    pub settings: RegionSettings,
}

impl Default for NewRegion {
    fn default() -> Self {
        Self {
            kind: RegionKind::Manual,
            enabled: true,
            polygon: None,
            bbox: BBox {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            label: None,
            prompt: None,
            confidence: None,
            settings: RegionSettings::default(),
        }
    }
}

fn same_export(source: &Path, dest: &Path) -> Result<bool> {
    use std::io::Read;
    if !dest.is_file() || dest.symlink_metadata()?.is_symlink() {
        return Ok(false);
    }
    let (mut a, mut b) = (std::fs::File::open(source)?, std::fs::File::open(dest)?);
    if a.metadata()?.len() != b.metadata()?.len() {
        return Ok(false);
    }
    let (mut left, mut right) = ([0; 16384], [0; 16384]);
    loop {
        let n = a.read(&mut left)?;
        if n == 0 {
            return Ok(b.read(&mut right)? == 0);
        }
        b.read_exact(&mut right[..n])?;
        if left[..n] != right[..n] {
            return Ok(false);
        }
    }
}

enum Detector {
    Torch(Er0mangaSeg),
    Onnx(crate::onnx::Model),
}

struct ModelSlot {
    key: String,
    seg: Detector,
}

#[derive(Default)]
struct Library {
    order: Vec<String>,
    media: HashMap<String, MediaFile>,
    masks: HashMap<String, GrayImage>,
    annotations: HashMap<String, state::AnnotationState>,
}

struct Inner {
    // Serialize local annotation/output commits, never hold across await or GPU work.
    commit: Mutex<()>,
    // Never renumber or recycle issued MCP aliases on remove, reimport or restore.
    aliases: Mutex<HashMap<String, Vec<String>>>,
    config: RwLock<AppConfig>,
    library: RwLock<Library>,
    jobs: RwLock<HashMap<String, Job>>,
    cancel: RwLock<HashSet<String>>,
    events: RwLock<VecDeque<Event>>,
    hook_results: RwLock<VecDeque<HookResult>>,
    hook_tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    model: Mutex<Option<ModelSlot>>,
}

#[derive(Clone)]
pub struct Engine {
    inner: Arc<Inner>,
}

impl Engine {
    pub fn new() -> Self {
        Self::with_config(AppConfig::load())
    }

    pub fn with_config(config: AppConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                commit: Mutex::new(()),
                aliases: Mutex::default(),
                config: RwLock::new(config),
                library: RwLock::new(Library::default()),
                jobs: RwLock::new(HashMap::new()),
                cancel: RwLock::new(HashSet::new()),
                events: RwLock::new(VecDeque::new()),
                hook_results: RwLock::new(VecDeque::new()),
                hook_tasks: Mutex::new(Vec::new()),
                model: Mutex::new(None),
            }),
        }
    }

    // ---------------------------------------------------------------- config

    pub fn config(&self) -> AppConfig {
        self.inner.config.read().unwrap().clone()
    }

    pub fn config_path(&self) -> PathBuf {
        AppConfig::config_path()
    }

    pub fn set_config(&self, config: AppConfig) -> Result<AppConfig> {
        validate_config(&config)?;
        config.save().context("failed to save config")?;
        *self.inner.config.write().unwrap() = config.clone();
        *self.inner.model.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.emit("config.updated", None, serde_json::to_value(&config)?);
        Ok(config)
    }

    pub fn patch_config(&self, patch: Value) -> Result<AppConfig> {
        let mut value = serde_json::to_value(self.config())?;
        merge_json(&mut value, &patch);
        let next: AppConfig = serde_json::from_value(value).context("invalid config patch")?;
        self.set_config(next)
    }

    pub fn reset_config(&self) -> Result<AppConfig> {
        self.set_config(AppConfig::default())
    }

    // ----------------------------------------------------------------- media

    pub fn add_paths(&self, paths: &[PathBuf]) -> Result<media::ScanResult> {
        let _commit = self.inner.commit.lock().unwrap();
        let config = self.config();
        let mut scan = media::scan_with_output(paths, &config.output)?;
        let mut lib = self.inner.library.write().unwrap();
        let skipped = &mut scan.skipped;
        scan.media.retain_mut(|media| {
            let imported = (|| -> Result<()> {
                // Reload under the same lock used by writers: the scanner's earlier
                // read alone cannot establish a coherent baseline for this instance.
                let _guard = state::lock_annotations(&media.path)?;
                media.regions.clear();
                media.detected = false;
                media.mask_path = None;
                media.overlay_path = None;
                state::load_sidecar(media)
                    .context("cannot import annotations; fix the sidecar and retry add_media")?;
                let annotations = state::AnnotationState::read(&media.path)?;
                if !lib.media.contains_key(&media.id) {
                    lib.order.push(media.id.clone());
                }
                // Sidecars do not persist output paths, so rediscover an existing
                // inpaint result on disk (next to the source or in output.dir).
                if media.output_path.is_none() {
                    let candidate = media::review_path(&media.path, &config.output);
                    let same_as_source = candidate == media.path
                        || candidate
                            .canonicalize()
                            .ok()
                            .zip(media.path.canonicalize().ok())
                            .is_some_and(|(candidate, source)| candidate == source);
                    if !same_as_source && candidate.is_file() {
                        media.output_path = Some(candidate);
                    }
                }
                // IDs are path-based; a re-import may refer to a new source or mask.
                lib.masks.remove(&media.id);
                lib.annotations.insert(media.id.clone(), annotations);
                lib.media.insert(media.id.clone(), media.clone());
                Ok(())
            })();
            if let Err(error) = imported {
                skipped.push(media::ScanError {
                    path: media.path.clone(),
                    error: format!("{error:#}"),
                });
                return false;
            }
            true
        });
        drop(lib);
        self.emit(
            "media.scanned",
            None,
            json!({
                "count": scan.media.len(),
                "skipped": scan.skipped.len(),
                "ids": scan.media.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
            }),
        );
        Ok(scan)
    }

    pub fn list_media(&self) -> Vec<MediaSummary> {
        let lib = self.inner.library.read().unwrap();
        lib.order
            .iter()
            .filter_map(|id| lib.media.get(id))
            .map(MediaSummary::from)
            .collect()
    }

    pub fn media_count(&self) -> usize {
        self.inner.library.read().unwrap().media.len()
    }

    pub fn get_media(&self, id: &str) -> Result<MediaFile> {
        let lib = self.inner.library.read().unwrap();
        lib.media
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown media id {id:?}"))
    }

    pub fn remove_media(&self, id: &str) -> Result<()> {
        let _commit = self.inner.commit.lock().unwrap();
        let mut lib = self.inner.library.write().unwrap();
        ensure!(lib.media.remove(id).is_some(), "unknown media id {id:?}");
        lib.order.retain(|existing| existing != id);
        lib.masks.remove(id);
        lib.annotations.remove(id);
        drop(lib);
        self.emit("media.removed", Some(id.to_string()), json!({}));
        Ok(())
    }

    pub fn clear_media(&self) {
        let _commit = self.inner.commit.lock().unwrap();
        let mut lib = self.inner.library.write().unwrap();
        lib.order.clear();
        lib.media.clear();
        lib.masks.clear();
        lib.annotations.clear();
        drop(lib);
        self.emit("media.cleared", None, json!({}));
    }

    pub fn shared_mask(&self, id: &str) -> Result<GrayImage> {
        let (width, height, mask_path) = {
            let lib = self.inner.library.read().unwrap();
            let media = lib
                .media
                .get(id)
                .ok_or_else(|| anyhow!("unknown media id {id:?}"))?;
            if let Some(mask) = lib.masks.get(id)
                && mask.dimensions() == (media.width, media.height)
            {
                return Ok(mask.clone());
            }
            (
                media.width,
                media.height,
                media
                    .mask_path
                    .clone()
                    .unwrap_or_else(|| media::mask_path(&media.path)),
            )
        };
        if mask_path.is_file() {
            let mut mask = state::load_mask(&mask_path)
                .with_context(|| format!("failed to load mask {}", mask_path.display()))?;
            if mask.dimensions() != (width, height) {
                mask = image::imageops::resize(&mask, width, height, image::imageops::FilterType::Nearest);
            }
            self.inner
                .library
                .write()
                .unwrap()
                .masks
                .insert(id.to_string(), mask.clone());
            return Ok(mask);
        }
        Ok(GrayImage::new(width, height))
    }

    /// Union of enabled region masks without modifying the raw detector mask.
    pub fn effective_mask(&self, id: &str) -> Result<GrayImage> {
        Ok(mask::enabled_mask(&self.get_regions(id)?, &self.shared_mask(id)?))
    }

    /// Render the overlay image, optionally highlighting one selected region.
    pub fn render_overlay_image(
        &self,
        id: &str,
        selected_region: Option<&str>,
    ) -> Result<image::RgbImage> {
        let media = self.get_media(id)?;
        let mask = self.shared_mask(id)?;
        let original = media::decode_image(&media.path)?.to_rgb8();
        let selected = match selected_region {
            Some(region_id) => Some(
                media
                    .regions
                    .iter()
                    .find(|region| region.id == region_id)
                    .ok_or_else(|| anyhow!("region {region_id} not found for media {id}"))?,
            ),
            None => None,
        };
        let selected_mask = selected.map(|region| mask::region_mask(region, &mask));
        Ok(mask::overlay_selected(
            &original,
            &mask::enabled_mask(&media.regions, &mask),
            selected.zip(selected_mask.as_ref()),
        ))
    }

    pub fn render_overlay(&self, id: &str) -> Result<PathBuf> {
        let _commit = self.inner.commit.lock().unwrap();
        let media = self.get_media(id)?;
        let _guard = self.annotation_guard(&media)?;
        let rgb = self.render_overlay_image(id, None)?;
        let path = media::overlay_path(&media.path);
        rgb.save_with_format(&path, image::ImageFormat::Png)
            .with_context(|| format!("failed to save overlay {}", path.display()))?;
        Ok(path)
    }

    /// Set (or clear) the export folder. When `export_existing` is true all
    /// already rendered outputs are copied into the new folder immediately.
    pub fn set_export_dir(
        &self,
        dir: Option<PathBuf>,
        export_existing: bool,
    ) -> Result<Value> {
        let dir = match dir {
            Some(path) if !path.as_os_str().is_empty() => {
                std::fs::create_dir_all(&path)
                    .with_context(|| format!("failed to create export dir {}", path.display()))?;
                let path = path.canonicalize().unwrap_or(path);
                Some(path)
            }
            _ => None,
        };
        let mut config = self.config();
        config.output.dir = dir.clone();
        let config = self.set_config(config)?;
        let report = if export_existing {
            if let Some(dir) = &dir {
                Some(self.export_outputs(Some(dir))?)
            } else {
                None
            }
        } else {
            None
        };
        Ok(json!({
            "dir": config.output.dir,
            "config": config,
            "export": report,
        }))
    }

    /// Copy every finished inpaint output into `target` (or `output.dir` when
    /// omitted). The target folder is created if needed.
    pub fn export_outputs(&self, target: Option<&Path>) -> Result<Value> {
        let config = self.config();
        let dir = match target {
            Some(path) if !path.as_os_str().is_empty() => path.to_path_buf(),
            _ => config
                .output
                .dir
                .clone()
                .ok_or_else(|| anyhow!("no export directory configured; pass a directory"))?,
        };
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create export dir {}", dir.display()))?;
        let dir = dir.canonicalize().unwrap_or(dir);
        let mut exported = Vec::new();
        let mut missing = Vec::new();
        let mut skipped = 0usize;
        let mut used_dests: HashMap<PathBuf, PathBuf> = HashMap::new();
        for summary in self.list_media() {
            let Some(output_path) = summary.output_path.clone() else {
                continue;
            };
            if !output_path.is_file() {
                missing.push(output_path.display().to_string());
                continue;
            }
            let file_name = output_path
                .file_name()
                .map(PathBuf::from)
                .ok_or_else(|| anyhow!("output path {} has no file name", output_path.display()))?;
            let source_key = output_path
                .canonicalize()
                .unwrap_or_else(|_| output_path.clone());
            let stem = file_name
                .file_stem()
                .map(|value| value.to_string_lossy().into_owned())
                .unwrap_or_else(|| "output".into());
            let extension = file_name
                .extension()
                .map(|value| value.to_string_lossy().into_owned());
            let mut dest = dir.join(&file_name);
            let mut collision = 0usize;
            // Never truncate an unrelated existing file, including a symlink
            // or hard link. Repeated exports of identical bytes are no-ops.
            while used_dests.get(&dest).is_some_and(|previous| previous != &source_key)
                || (dest.symlink_metadata().is_ok() && !same_export(&output_path, &dest)?)
            {
                collision += 1;
                let unique_name = match &extension {
                    Some(extension) => format!("{stem}_{collision}.{extension}"),
                    None => format!("{stem}_{collision}"),
                };
                dest = dir.join(unique_name);
            }
            used_dests.insert(dest.clone(), source_key);
            if same_export(&output_path, &dest)? {
                skipped += 1;
                exported.push(json!({
                    "media_id": summary.id,
                    "source": output_path,
                    "path": dest,
                    "copied": false,
                }));
                continue;
            }
            let mut staged = tempfile::NamedTempFile::new_in(&dir)?;
            std::io::copy(&mut std::fs::File::open(&output_path)?, staged.as_file_mut())?;
            staged.as_file().sync_all()?;
            staged.persist_noclobber(&dest).with_context(|| {
                format!("failed to copy {} to {}", output_path.display(), dest.display())
            })?;
            exported.push(json!({
                "media_id": summary.id,
                "source": output_path,
                "path": dest,
                "copied": true,
            }));
        }
        let report = json!({
            "dir": dir,
            "exported_count": exported.len(),
            "copied_count": exported.iter().filter(|item| item["copied"] == true).count(),
            "skipped_count": skipped,
            "missing": missing,
            "exported": exported,
        });
        self.emit("outputs.exported", None, report.clone());
        Ok(report)
    }

    fn annotation_guard(&self, media: &MediaFile) -> Result<std::fs::File> {
        let guard = state::lock_annotations(&media.path)?;
        let current = state::AnnotationState::read(&media.path)?;
        let lib = self.inner.library.read().unwrap();
        ensure!(
            lib.annotations.get(&media.id) == Some(&current),
            "stale annotations for {}; nothing was written. Reimport this source with add_media (add_paths), then call get_regions and retry using the refreshed regions",
            media.path.display()
        );
        Ok(guard)
    }

    fn remember_annotations(&self, media: &MediaFile) -> Result<()> {
        let current = state::AnnotationState::read(&media.path)?;
        self.inner.library.write().unwrap().annotations.insert(media.id.clone(), current);
        Ok(())
    }

    fn persist_media(&self, media: &mut MediaFile) -> Result<()> {
        let mask = self
            .inner
            .library
            .read()
            .unwrap()
            .masks
            .get(&media.id)
            .cloned()
            .or_else(|| {
                media
                    .mask_path
                    .as_ref()
                    .filter(|path| path.is_file())
                    .and_then(|path| state::load_mask(path).ok())
            });
        if self.config().output.save_overlay || media::overlay_path(&media.path).is_file() {
            let image = media::decode_image(&media.path)?;
            let blank;
            let shared = match &mask {
                Some(raw) => raw,
                None => {
                    blank = GrayImage::new(media.width, media.height);
                    &blank
                }
            };
            media.overlay_path = Some(write_overlay(media, &image, shared)?);
        }
        state::save_sidecar(media, mask.as_ref())?;
        if mask.is_some() {
            media.mask_path = Some(media::mask_path(&media.path));
        }
        self.remember_annotations(media)?;
        Ok(())
    }

    // --------------------------------------------------------------- regions

    pub fn get_regions(&self, id: &str) -> Result<Vec<Region>> {
        Ok(self.get_media(id)?.regions)
    }

    pub(crate) fn region_counts(&self, media_id: &str) -> Result<(usize, usize)> {
        let lib = self.inner.library.read().unwrap();
        let media = lib.media.get(media_id)
            .ok_or_else(|| anyhow!("unknown media id {media_id:?}"))?;
        Ok((media.regions.len(), media.regions.iter().filter(|r| r.enabled).count()))
    }

    pub(crate) fn region_alias(&self, media_id: &str, id: &str) -> String {
        let mut aliases = self.inner.aliases.lock().unwrap();
        let issued = aliases.entry(media_id.to_owned()).or_default();
        let index = issued.iter().position(|v| v == id).unwrap_or_else(|| {
            issued.push(id.to_owned());
            issued.len() - 1
        });
        format!("R{:02}", index + 1)
    }

    pub(crate) fn resolve_region(&self, media_id: &str, id: &str) -> Result<String> {
        let Some(suffix) = id.strip_prefix('R').filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())) else {
            return Ok(id.to_owned());
        };
        let index = suffix.parse::<usize>().ok().filter(|n| format!("R{n:02}")==id)
            .and_then(|n| n.checked_sub(1));
        let aliases = self.inner.aliases.lock().unwrap();
        index.and_then(|i| aliases.get(media_id)?.get(i)).cloned()
            .with_context(|| format!("unknown short ID {id:?} for {media_id}; call get_regions"))
    }

    fn append_region(media: &mut MediaFile, request: NewRegion) -> Result<Region> {
        ensure!(
            request.bbox.width > 0 && request.bbox.height > 0,
            "region bbox width and height must be greater than zero"
        );
        ensure!(
            request.bbox.right() <= media.width && request.bbox.bottom() <= media.height,
            "region bbox {}x{} at {},{} is outside the {}x{} image",
            request.bbox.width,
            request.bbox.height,
            request.bbox.x,
            request.bbox.y,
            media.width,
            media.height
        );
        let mut region = Region::new(request.kind, request.bbox);
        region.enabled = request.enabled;
        region.polygon = request.polygon;
        region.validate_polygon(media.width, media.height)?;
        region.label = request.label.or_else(|| Some(format!("{}-manual", request.kind.as_str())));
        region.prompt = request.prompt;
        region.settings = request.settings;
        if let Some(confidence) = request.confidence {
            region.confidence = confidence.clamp(0.0, 1.0);
        }
        media.regions.push(region.clone());
        Ok(region)
    }

    fn patch_region(media: &mut MediaFile, region_id: &str, patch: RegionPatch) -> Result<Region> {
        let media_id = &media.id;
        let index = media
            .regions
            .iter()
            .position(|region| region.id == region_id)
            .ok_or_else(|| anyhow!("unknown region id {region_id:?} in media {media_id:?}; call get_regions"))?;
        let region = &mut media.regions[index];
        if let Some(kind) = patch.kind {
            region.kind = kind;
        }
        if let Some(bbox) = patch.bbox {
            ensure!(
                bbox.width > 0 && bbox.height > 0,
                "region bbox width and height must be greater than zero"
            );
            ensure!(
                bbox.right() <= media.width && bbox.bottom() <= media.height,
                "region bbox {}x{} at {},{} is outside the {}x{} image",
                bbox.width,
                bbox.height,
                bbox.x,
                bbox.y,
                media.width,
                media.height
            );
            region.bbox = bbox;
            region.area = bbox.area();
            region.mask = None;
        }
        if let Some(polygon) = patch.polygon {
            region.polygon = Some(polygon);
            region.mask = None;
        }
        region.validate_polygon(media.width, media.height)?;
        if patch.clear_label {
            region.label = None;
        } else if let Some(label) = patch.label {
            region.label = if label.trim().is_empty() { None } else { Some(label) };
        }
        if let Some(enabled) = patch.enabled {
            region.enabled = enabled;
        }
        if let Some(confidence) = patch.confidence {
            region.confidence = confidence.clamp(0.0, 1.0);
        }
        if patch.clear_prompt {
            region.prompt = None;
        } else if let Some(prompt) = patch.prompt {
            region.prompt = if prompt.trim().is_empty() { None } else { Some(prompt) };
        }
        if let Some(settings) = &patch.settings {
            region.settings = inpaint::merge_settings(&region.settings, settings);
        }
        Ok(region.clone())
    }

    pub fn add_region(&self, media_id: &str, request: NewRegion) -> Result<Region> {
        self.edit_regions(media_id, vec![crate::region_edits::Edit::Add(request)])?
            .pop().context("missing added region")
    }

    pub fn update_region(&self, media_id: &str, region_id: &str, patch: RegionPatch) -> Result<Region> {
        self.edit_regions(media_id, vec![crate::region_edits::Edit::Update(region_id.to_owned(), patch)])?
            .pop().context("missing updated region")
    }

    /// Validate every change on a private copy before writing any sidecars.
    pub(crate) fn edit_regions(&self, media_id: &str, edits: Vec<crate::region_edits::Edit>) -> Result<Vec<Region>> {
        use crate::region_edits::Edit;
        ensure!((1..=128).contains(&edits.len()), "expected 1..128 edits for one media item");
        let _commit = self.inner.commit.lock().unwrap();
        let mut media = self.get_media(media_id)?;
        let _guard = self.annotation_guard(&media)?;
        let action = match edits.as_slice() {
            [Edit::Add(_)] => "added", [Edit::Update(..)] => "updated", _ => "batch",
        };
        let mut seen = HashSet::new();
        let mut changed = Vec::with_capacity(edits.len());
        for (i, edit) in edits.into_iter().enumerate() {
            let apply = || match edit {
                Edit::Add(request) => Self::append_region(&mut media, request),
                Edit::Update(key, patch) => {
                    let id = self.resolve_region(media_id, &key)?;
                    ensure!(seen.insert(id.clone()), "duplicate update for {key}; combine patches");
                    Self::patch_region(&mut media, &id, patch)
                }
            };
            changed.push(apply().with_context(|| format!("edit {} rejected", i+1))?);
        }
        let count = media.regions.len();
        self.persist_media(&mut media)?;
        self.inner.library.write().unwrap().media.insert(media_id.to_owned(), media);
        self.emit("regions.updated", Some(media_id.to_owned()), json!({
            "action":action, "region_id":(changed.len()==1).then(|| &changed[0].id), "count":count,
            "region_ids":changed.iter().map(|r|&r.id).collect::<Vec<_>>()
        }));
        Ok(changed)
    }

    pub fn remove_region(&self, media_id: &str, region_id: &str) -> Result<()> {
        let _commit = self.inner.commit.lock().unwrap();
        let mut media = self.get_media(media_id)?;
        let _guard = self.annotation_guard(&media)?;
        let before = media.regions.len();
        media.regions.retain(|region| region.id != region_id);
        ensure!(
            media.regions.len() != before,
            "unknown region id {region_id:?} in media {media_id:?}"
        );
        self.persist_media(&mut media)?;
        {
            let mut lib = self.inner.library.write().unwrap();
            lib.media.insert(media_id.to_string(), media);
        }
        self.emit(
            "regions.updated",
            Some(media_id.to_string()),
            json!({"action": "removed", "region_id": region_id}),
        );
        Ok(())
    }

    // ------------------------------------------------------------- detection

    pub async fn detect_media(&self, id: &str) -> Result<MediaFile> {
        self.emit("detection.started", Some(id.to_string()), json!({}));
        let result = self.detect_media_inner(id, false).await;
        match &result {
            Ok(media) => self.emit(
                "detection.finished",
                Some(id.to_string()),
                json!({
                    "regions": media.regions.len(),
                    "warnings": media.warnings,
                    "mask_path": media.mask_path,
                }),
            ),
            Err(error) => self.emit(
                "detection.failed",
                Some(id.to_string()),
                json!({"error": format!("{error:#}")}),
            ),
        }
        result
    }

    /// Scoped MCP detection deliberately bypasses event hooks and never redetects edits.
    pub(crate) async fn detect_fresh(&self, id: &str) -> Result<MediaFile> {
        self.detect_media_inner(id, true).await
    }

    async fn detect_media_inner(&self, id: &str, fresh_only: bool) -> Result<MediaFile> {
        let media = {
            let _commit = self.inner.commit.lock().unwrap();
            let media = self.get_media(id)?;
            let _guard = self.annotation_guard(&media)?;
            if fresh_only {
                if media.detected || !media.regions.is_empty() || media::sidecar_path(&media.path).try_exists()? {
                    return Ok(media);
                }
                ensure!(!output_entry_exists(&media::review_path(&media.path, &self.config().output))?,
                    "output appeared before detection; not changing annotations");
            }
            media
        };
        let mut config = self.config();
        if fresh_only {
            config.output.save_mask = true;
        }
        ensure!(config.detection.enabled, "detection is disabled in config");
        let detect_config = config.clone();
        let engine = self.clone();
        let mut detected = tokio::task::spawn_blocking(move || -> Result<DetectionOutput> {
            engine.detect_image_blocking(&detect_config, &media)
        })
        .await
        .map_err(|error| anyhow!("detection task failed: {error}"))??;

        let _commit = self.inner.commit.lock().unwrap();
        // Re-read after inference: manual edits made while scoring must survive.
        let mut media = self.get_media(id)?;
        let _guard = self.annotation_guard(&media)?;
        if fresh_only {
            ensure!(!media.detected && media.regions.is_empty() && !media::sidecar_path(&media.path).try_exists()?,
                "annotations changed during detection; preserving them");
            ensure!(!output_entry_exists(&media::review_path(&media.path, &self.config().output))?,
                "output appeared during detection; not changing annotations");
        }
        ensure!(detected.mask.dimensions() == (media.width, media.height),
            "source dimensions changed during detection; reimport the image");
        retain_annotations(&mut detected.regions, media.regions);
        media.regions = detected.regions;
        media.detected = true;
        media.error = None;
        media.warnings = detected.warnings;
        media.overlay_path = if config.output.save_overlay {
            Some(write_overlay(&media, &detected.image, &detected.mask)?)
        } else {
            let path = media::overlay_path(&media.path);
            if path.is_file() {
                std::fs::remove_file(path)?;
            }
            None
        };
        let mask_file = media::mask_path(&media.path);
        if config.output.save_mask {
            state::save_mask(&mask_file, &detected.mask)?;
            media.mask_path = Some(mask_file);
        } else {
            if mask_file.is_file() {
                let _ = std::fs::remove_file(&mask_file);
            }
            media.mask_path = None;
        }
        state::save_sidecar(&mut media, None)?;
        self.remember_annotations(&media)?;
        {
            let mut lib = self.inner.library.write().unwrap();
            if lib.media.contains_key(id) {
                lib.media.insert(id.to_string(), media.clone());
                lib.masks.insert(id.to_string(), detected.mask);
            }
        }
        Ok(media)
    }

    fn detect_image_blocking(
        &self,
        config: &AppConfig,
        media: &MediaFile,
    ) -> Result<DetectionOutput> {
        let source_path = &media.path;
        let image = media::decode_image(source_path)?;
        ensure!(image.dimensions() == (media.width, media.height),
            "source dimensions changed; reimport the image");
        let mut warnings = Vec::new();
        let cfg = &config.detection;
        let layers = self.run_detection(cfg, &image, &mut warnings)?;
        let processed = if cfg.adaptive_mask {
            mask::postprocess_adaptive(&layers, cfg.mask_grow, cfg.mask_blur)
        } else {
            mask::postprocess(&layers.mask, cfg.mask_grow, cfg.mask_blur)
        };
        let regions = mask::extract_regions(
            &layers,
            &processed,
            cfg.min_region_area,
            cfg.merge_gap,
        );
        if regions.is_empty() && mask::count_nonzero(&processed) > 0 {
            warnings.push(
                "detected mask is below min_region_area; lower it or add a manual region".into(),
            );
        }
        Ok(DetectionOutput {
            regions,
            mask: processed,
            warnings,
            image,
        })
    }

    fn run_detection(
        &self,
        cfg: &DetectionConfig,
        image: &DynamicImage,
        warnings: &mut Vec<String>,
    ) -> Result<DetectionLayers> {
        let detect_mosaic = cfg.detect_mosaic;
        if !cfg.use_model {
            return eromanga_seg::detect_without_model(image, detect_mosaic);
        }
        let Some(model_path) = runtime::resolve_model_path(cfg.model_path.as_deref()) else {
            if cfg.model_path.is_some() || std::env::var_os("CENSOR_EROMANGA_MODEL").is_some_and(|v| !v.is_empty()) {
                warnings.push(tr!(
                    "Detector not found. Check the selected file in Settings. Using built-in detection.",
                    "Детектор не найден. Проверьте путь в настройках. Работает встроенная детекция."
                ).into());
            }
            return eromanga_seg::detect_without_model(image, detect_mosaic);
        };
        let onnx = runtime::is_onnx(&model_path);
        let (device, device_key) = if onnx {
            (koharu_torch::Device::Cpu, format!("onnx:{}", cfg.device))
        } else {
            if runtime::prepare_torch_runtime().is_none() {
                warnings.push(tr!(
                    "TorchScript needs Koharu Torch. Select an ONNX detector or use built-in detection.",
                    "Для TorchScript нужен Koharu Torch. Выберите ONNX или используйте встроенную детекцию."
                ).into());
                return eromanga_seg::detect_without_model(image, detect_mosaic);
            }
            resolve_device(&cfg.device).unwrap_or_else(|error| {
                warnings.push(format!("{error:#}; using CPU"));
                (koharu_torch::Device::Cpu, "cpu".to_string())
            })
        };
        let key = format!("{}|{device_key}", model_path.display());
        let mut guard = self
            .inner
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let needs_load = guard.as_ref().map(|slot| slot.key != key).unwrap_or(true);
        if needs_load {
            let loaded = std::panic::catch_unwind(AssertUnwindSafe(|| {
                if onnx {
                    crate::onnx::Model::load(&model_path, &cfg.device).map(Detector::Onnx)
                } else {
                    Er0mangaSeg::load(&model_path, device).map(Detector::Torch)
                }
            }));
            match loaded {
                Ok(Ok(seg)) => {
                    *guard = Some(ModelSlot { key, seg });
                }
                Ok(Err(error)) => {
                    warnings.push(format!(
                        "failed to load eromanga-seg model ({error:#}); using heuristics only"
                    ));
                    return eromanga_seg::detect_without_model(image, detect_mosaic);
                }
                Err(_) => {
                    warnings.push(
                        "eromanga-seg model loading panicked; using heuristics only".into(),
                    );
                    return eromanga_seg::detect_without_model(image, detect_mosaic);
                }
            }
        }
        let slot = guard.as_mut().expect("model slot was checked above");
        let detected = std::panic::catch_unwind(AssertUnwindSafe(|| match &mut slot.seg {
            Detector::Torch(seg) => seg.detect_layers(image, cfg.threshold, detect_mosaic),
            Detector::Onnx(session) => {
                let layers = eromanga_seg::detect_onnx(session, image, cfg.threshold, detect_mosaic)?;
                if session.provider() == "cpu" && cfg.device.trim().to_ascii_lowercase().starts_with("cuda") {
                    warnings.push(tr!("CUDA unavailable. Detection ran on CPU.", "CUDA недоступна. Детекция выполнена на CPU.").into());
                }
                Ok(layers)
            }
        }));
        match detected {
            Ok(Ok(layers)) => Ok(layers),
            Ok(Err(error)) => {
                warnings.push(format!(
                    "eromanga-seg inference failed ({error:#}); using heuristics only"
                ));
                drop(guard);
                eromanga_seg::detect_without_model(image, detect_mosaic)
            }
            Err(_) => {
                warnings.push(
                    "eromanga-seg inference panicked; using heuristics only".into(),
                );
                // Poisoned guard must not be reused for admission; clear it.
                *guard = None;
                drop(guard);
                eromanga_seg::detect_without_model(image, detect_mosaic)
            }
        }
    }

    // -------------------------------------------------------------- inpainting

    pub async fn inpaint_media(&self, id: &str) -> Result<InpaintReport> {
        self.inpaint_media_with_job(id, None).await
    }

    pub async fn inpaint_media_with_job(
        &self,
        id: &str,
        job_id: Option<&str>,
    ) -> Result<InpaintReport> {
        self.emit(
            "inpaint.before",
            Some(id.to_string()),
            json!({"job_id": job_id}),
        );
        let result = self.inpaint_media_inner(id, job_id, None).await;
        match &result {
            Ok(report) => self.emit(
                "inpaint.finished",
                Some(id.to_string()),
                json!({
                    "output_path": report.output_path,
                    "windows": report.windows,
                    "regions": report.regions,
                    "backend": report.backend,
                    "duration_ms": report.duration_ms,
                    "warnings": report.warnings,
                }),
            ),
            Err(error) => self.emit(
                "inpaint.failed",
                Some(id.to_string()),
                json!({"error": format!("{error:#}"), "job_id": job_id}),
            ),
        }
        result
    }

    pub(crate) fn result_location(&self, entry: &MediaFile) -> PathBuf {
        entry.output_path.clone().unwrap_or_else(|| {
            let cfg = self.config().output;
            media::output_path(&entry.path, cfg.dir.as_deref(), &cfg.suffix, &cfg.format)
        })
    }

    pub fn list_results(&self, id: &str) -> Result<Value> {
        let entry = self.get_media(id)?;
        let output = self.result_location(&entry);
        let mut history = crate::versions::list(&entry, &output)?;
        if let Some(old) = media::legacy_jpeg(&entry.path, &self.config().output)
            && old != output
        {
            match crate::versions::list(&entry, &old) {
                Ok(list) if list["versions"].as_array().is_some_and(|v| !v.is_empty()) || old.is_file() => {
                    history["legacy_jpeg"] = json!({
                        "output_path":old, "versions":list["versions"],
                        "note":"Separate history. Select JPEG output and reimport to access it; do not restore these IDs into PNG."
                    });
                }
                Err(e) => history["legacy_jpeg"] = json!({"output_path":old,"error":format!("{e:#}")}),
                _ => {}
            }
        }
        Ok(history)
    }

    pub fn snapshot_result(&self, id: &str) -> Result<String> {
        let _commit = self.inner.commit.lock().unwrap();
        let entry = self.get_media(id)?;
        let _guard = self.annotation_guard(&entry)?;
        crate::versions::snapshot(&entry, &self.result_location(&entry))
    }

    pub(crate) fn derive_result(
        &self,
        id: &str,
        version: &str,
        edit: crate::versions::Edit,
    ) -> Result<Value> {
        let (entry, output) = {
            let _commit = self.inner.commit.lock().unwrap();
            let entry = self.get_media(id)?;
            let _guard = self.annotation_guard(&entry)?;
            let output = crate::audit::destination(self, &entry)?;
            (entry, output)
        };
        let prepared = crate::versions::prepare(&entry, &output, version, edit)?;
        let _commit = self.inner.commit.lock().unwrap();
        let entry = self.get_media(id)?;
        let _guard = self.annotation_guard(&entry)?;
        let output = crate::audit::destination(self, &entry)?;
        self.check_output_path(id, &output, &self.config())?;
        prepared.commit(&entry, &output)
    }

    pub fn restore_result(&self, id: &str, version: &str) -> Result<Value> {
        let _commit = self.inner.commit.lock().unwrap();
        let mut entry = self.get_media(id)?;
        let _guard = self.annotation_guard(&entry)?;
        let output = self.result_location(&entry);
        self.check_output_path(id, &output, &self.config())?;
        let restored = crate::versions::restore(&entry, &output, version)?;
        entry.regions.clear();
        entry.detected = false;
        entry.mask_path = None;
        entry.overlay_path = None;
        entry.output_path = output.is_file().then_some(output);
        state::load_sidecar(&mut entry)?;
        self.remember_annotations(&entry)?;
        let mut lib = self.inner.library.write().unwrap();
        lib.masks.remove(id);
        lib.media.insert(id.into(), entry);
        Ok(restored)
    }

    fn check_output_path(&self, id: &str, output: &Path, config: &AppConfig) -> Result<()> {
        let existing_id = if output.try_exists()? {
            Some(media::id_for_path(&output.canonicalize()?))
        } else {
            None
        };
        let lib = self.inner.library.read().unwrap();
        if let Some(key) = existing_id {
            ensure!(
                !lib.media.contains_key(&key),
                "refusing to overwrite source {}; change the output directory or suffix",
                output.display()
            );
        }
        // Two inputs with a common stem can target one file even before it
        // exists, e.g. page.jpg and page.png exported as PNG.
        for other in lib.media.values().filter(|other| other.id != id) {
            let candidate = media::output_path(
                &other.path,
                config.output.dir.as_deref(),
                &config.output.suffix,
                &config.output.format,
            );
            let collides = candidate == output || (cfg!(windows)
                && candidate.as_os_str().eq_ignore_ascii_case(output.as_os_str()));
            ensure!(
                !collides,
                "ambiguous output {} also used by {}",
                output.display(), other.path.display()
            );
        }
        Ok(())
    }

    /// A preview token is evidence of the exact inputs, never automatic approval.
    pub(crate) fn scoped_preview(&self, id: &str) -> Result<Value> {
        let _commit = self.inner.commit.lock().unwrap();
        let entry = self.get_media(id)?;
        let _guard = self.annotation_guard(&entry)?;
        ensure!(media::sidecar_path(&entry.path).is_file(), "persist annotations before approving generation");
        let config = self.config();
        let output = crate::audit::destination(self, &entry)?;
        let before = inference_stamp(&entry.path, &output)?;
        let shared = self.shared_mask(id)?;
        let original = media::decode_image(&entry.path)?;
        ensure!(original.dimensions() == (entry.width, entry.height), "source dimensions changed; reimport");
        let check = crate::mask_guard::check(&entry.regions, &shared, &original.into_rgb8())?;
        let windows = plan::plan_windows(&config, &entry.regions, entry.width, entry.height);
        ensure!(before == inference_stamp(&entry.path, &output)?, "inputs changed during preview; retry");
        Ok(json!({
            "preview_id": scoped_preview_id(&entry, &config, &shared, &before)?,
            "window_count": windows.len(), "windows": windows, "mask_check": check,
            "mask_pixels": mask::count_nonzero(&mask::enabled_mask(&entry.regions, &shared)),
        }))
    }

    /// Approved scoped MCP generation: no hooks, no external backend, no replacement.
    pub(crate) async fn inpaint_new(&self, id: &str, preview_id: &str) -> Result<InpaintReport> {
        self.inpaint_media_inner(id, None, Some(preview_id)).await
    }

    async fn inpaint_media_inner(
        &self,
        id: &str,
        job_id: Option<&str>,
        approval: Option<&str>,
    ) -> Result<InpaintReport> {
        let new_only = approval.is_some();
        let config = self.config();
        if new_only {
            require_local_batch_backend(&config)?;
        }
        let (media, output_path, before, shared, original) = {
            let _commit = self.inner.commit.lock().unwrap();
            let media = self.get_media(id)?;
            let _guard = self.annotation_guard(&media)?;
            ensure!(
                !media.regions.is_empty(),
                "media {id:?} has no regions; run detection or add a manual region"
            );
            let output_path = media::output_path(
                &media.path,
                config.output.dir.as_deref(),
                &config.output.suffix,
                &config.output.format,
            );
            self.check_output_path(id, &output_path, &config)?;
            if new_only {
                ensure!(!output_entry_exists(&output_path)?
                    && !output_entry_exists(&media::review_path(&media.path, &config.output))?,
                    "output already exists; scoped batch never overwrites");
                ensure!(media::sidecar_path(&media.path).is_file(), "persist and preview the mask before generation");
            }
            let before = inference_stamp(&media.path, &output_path)?;
            let shared = self.shared_mask(id)?;
            if let Some(preview_id) = approval {
                ensure!(preview_id == scoped_preview_id(&media, &config, &shared, &before)?,
                    "stale or missing preview approval; preview the persisted mask again");
            }
            let original = media::decode_image(&media.path)?;
            if new_only || regions_need_guard(&media.regions) {
                crate::mask_guard::check(&media.regions, &shared, &original.to_rgb8())?.require_safe()?;
            }
            (media, output_path, before, shared, original)
        };
        let engine = self.clone();
        let media_id = id.to_string();
        let job_id_owned = job_id.map(str::to_string);
        let media_path = media.path.clone();
        let regions = media.regions.clone();
        let progress_engine = engine.clone();
        let progress = Some(move |index: usize, total: usize, window: &crate::types::Window| {
            if let Some(job_id) = &job_id_owned {
                progress_engine.update_job_window(job_id, index, total, window);
            }
        });
        let (output, mut report) = inpaint::inpaint_media(
            &config,
            id,
            &media_path,
            &original,
            &shared,
            &regions,
            progress,
        )
        .await?;
        let _commit = self.inner.commit.lock().unwrap();
        let mut updated = self.get_media(id)?;
        let _guard = self.annotation_guard(&updated)?;
        ensure!(before == inference_stamp(&media.path, &output_path)? && serde_json::to_vec(&updated.regions)? == serde_json::to_vec(&regions)?,
            "source, output or annotations changed during inference; not overwriting");
        self.check_output_path(id, &output_path, &config)?;
        // Preserve a legacy result before the first overwrite. This is a recovery
        // copy, not a claim that today's annotations originally produced it.
        if !new_only && output_path.is_file() && crate::versions::matched_version(&updated, &output_path)?.is_none() {
            crate::versions::snapshot(&updated, &output_path).context("cannot back up existing output; refusing to overwrite")?;
        }
        if new_only {
            save_new_output(&config, &output, &output_path)?;
        } else {
            self.persist_media(&mut updated)?;
            inpaint::save_output(&config, &output, &output_path)?;
        }
        match crate::versions::generated(&updated, &output_path) {
            Ok(version) => report.version_id = Some(version),
            Err(e) => report.warnings.push(format!("Output saved but history snapshot failed: {e:#}")),
        }
        let active = mask::enabled_mask(&regions, &shared);
        match media::decode_image(&output_path).and_then(|saved| crate::artifact_detector::inspect(&original.to_rgb8(), &saved.into_rgb8(), &active)) {
            Ok(qa) => report.artifact_score = Some(qa.score),
            Err(e) => report.warnings.push(format!("Output saved but inspection failed: {e:#}")),
        }
        report.output_path = output_path.clone();
        report.media_id = media_id.clone();
        {
            let mut lib = self.inner.library.write().unwrap();
            if let Some(entry) = lib.media.get_mut(&media_id) {
                entry.output_path = Some(output_path.clone());
                entry.error = None;
                entry.warnings.extend(report.warnings.iter().cloned());
            }
        }
        Ok(report)
    }

    // ------------------------------------------------------------------ jobs

    pub fn create_job(&self, kind: &str, label: &str, total: u32) -> Job {
        let job = Job::new(kind, label, total);
        self.inner
            .jobs
            .write()
            .unwrap()
            .insert(job.id.clone(), job.clone());
        job
    }

    pub fn list_jobs(&self) -> Vec<Job> {
        let mut jobs: Vec<Job> = self.inner.jobs.read().unwrap().values().cloned().collect();
        jobs.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        jobs
    }

    pub fn get_job(&self, id: &str) -> Result<Job> {
        self.inner
            .jobs
            .read()
            .unwrap()
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown job id {id:?}"))
    }

    pub fn cancel_job(&self, id: &str) -> Result<Job> {
        let mut job = self.get_job(id)?;
        self.inner.cancel.write().unwrap().insert(id.to_string());
        if matches!(job.status, JobStatus::Queued) {
            job.status = JobStatus::Cancelled;
            job.finished_at = Some(now_secs());
            self.inner.jobs.write().unwrap().insert(id.to_string(), job.clone());
        }
        Ok(job)
    }

    fn job_cancelled(&self, id: &str) -> bool {
        self.inner.cancel.read().unwrap().contains(id)
    }

    fn update_job(&self, id: &str, update: impl FnOnce(&mut Job)) {
        let mut jobs = self.inner.jobs.write().unwrap();
        if let Some(job) = jobs.get_mut(id) {
            update(job);
        }
    }

    fn update_job_window(
        &self,
        job_id: &str,
        index: usize,
        total: usize,
        window: &crate::types::Window,
    ) {
        self.update_job(job_id, |job| {
            job.current = Some(format!(
                "window {}/{} ({}x{} at {},{}) prompt={:?}",
                index + 1,
                total,
                window.bbox.width,
                window.bbox.height,
                window.bbox.x,
                window.bbox.y,
                truncate(&window.prompt, 120)
            ));
            let line = format!(
                "window {}/{} {}x{} at {},{} regions={}",
                index + 1,
                total,
                window.bbox.width,
                window.bbox.height,
                window.bbox.x,
                window.bbox.y,
                window.region_ids.len()
            );
            job.log.push(line);
            if job.log.len() > 500 {
                let overflow = job.log.len() - 500;
                job.log.drain(0..overflow);
            }
        });
    }

    fn resolve_job_media(&self, ids: Option<Vec<String>>) -> Result<Vec<String>> {
        match ids {
            Some(ids) if !ids.is_empty() => Ok(ids),
            _ => {
                let ids = self
                    .inner
                    .library
                    .read()
                    .unwrap()
                    .order
                    .clone();
                ensure!(!ids.is_empty(), "no media loaded; add a folder or files first");
                Ok(ids)
            }
        }
    }

    pub async fn detect_many(&self, ids: Option<Vec<String>>) -> Result<Job> {
        let ids = self.resolve_job_media(ids)?;
        let job = self.create_job("detect", &format!("Detect {} media", ids.len()), ids.len() as u32);
        let job_id = job.id.clone();
        self.emit("job.started", None, json!({"job_id": job_id, "kind": "detect", "total": ids.len()}));
        self.update_job(&job_id, |j| {
            j.status = JobStatus::Running;
            j.started_at = Some(now_secs());
        });
        for media_id in ids {
            if self.job_cancelled(&job_id) {
                break;
            }
            self.update_job(&job_id, |j| j.current = Some(media_id.clone()));
            match self.detect_media(&media_id).await {
                Ok(media) => {
                    let regions = media.regions.len();
                    let warnings = media.warnings.clone();
                    self.update_job(&job_id, |j| {
                        j.completed += 1;
                        j.log.push(format!("detect {media_id}: {regions} regions"));
                        if !warnings.is_empty() {
                            j.log.push(format!("warnings: {}", warnings.join("; ")));
                        }
                    });
                }
                Err(error) => {
                    let message = format!("{error:#}");
                    self.update_job(&job_id, |j| {
                        j.failed += 1;
                        j.log.push(format!("detect {media_id} failed: {message}"));
                        j.error = Some(message.clone());
                    });
                    if let Ok(mut media) = self.get_media(&media_id) {
                        media.error = Some(message);
                        let mut lib = self.inner.library.write().unwrap();
                        if lib.media.contains_key(&media_id) {
                            lib.media.insert(media_id.clone(), media);
                        }
                    }
                }
            }
        }
        Ok(self.finish_job(&job_id, "detect"))
    }

    pub async fn inpaint_many(&self, ids: Option<Vec<String>>) -> Result<Job> {
        let ids = self.resolve_job_media(ids)?;
        let job = self.create_job("inpaint", &format!("Inpaint {} media", ids.len()), ids.len() as u32);
        let job_id = job.id.clone();
        self.emit("job.started", None, json!({"job_id": job_id, "kind": "inpaint", "total": ids.len()}));
        self.update_job(&job_id, |j| {
            j.status = JobStatus::Running;
            j.started_at = Some(now_secs());
        });
        for media_id in ids {
            if self.job_cancelled(&job_id) {
                break;
            }
            self.update_job(&job_id, |j| j.current = Some(media_id.clone()));
            match self.inpaint_media_with_job(&media_id, Some(&job_id)).await {
                Ok(report) => {
                    let output = report.output_path.display().to_string();
                    let warnings = report.warnings.clone();
                    self.update_job(&job_id, |j| {
                        j.completed += 1;
                        j.outputs.push(output.clone());
                        j.log.push(format!(
                            "inpaint {media_id}: windows={} backend={} duration_ms={}",
                            report.windows, report.backend, report.duration_ms
                        ));
                        if !warnings.is_empty() {
                            j.log.push(format!("warnings: {}", warnings.join("; ")));
                        }
                    });
                }
                Err(error) => {
                    let message = format!("{error:#}");
                    self.update_job(&job_id, |j| {
                        j.failed += 1;
                        j.log.push(format!("inpaint {media_id} failed: {message}"));
                        j.error = Some(message.clone());
                    });
                    if let Ok(mut media) = self.get_media(&media_id) {
                        media.error = Some(message);
                        let mut lib = self.inner.library.write().unwrap();
                        if lib.media.contains_key(&media_id) {
                            lib.media.insert(media_id.clone(), media);
                        }
                    }
                }
            }
        }
        Ok(self.finish_job(&job_id, "inpaint"))
    }

    fn finish_job(&self, job_id: &str, kind: &str) -> Job {
        let cancelled = self.job_cancelled(job_id);
        self.inner.cancel.write().unwrap().remove(job_id);
        self.update_job(job_id, |job| {
            job.status = if cancelled {
                JobStatus::Cancelled
            } else if job.failed > 0 && job.completed == 0 {
                JobStatus::Failed
            } else {
                JobStatus::Done
            };
            job.current = None;
            job.finished_at = Some(now_secs());
        });
        let job = self.get_job(job_id).unwrap_or_else(|_| Job::new(kind, kind, 0));
        self.emit(
            "job.finished",
            None,
            json!({
                "job_id": job_id,
                "kind": kind,
                "status": job.status,
                "completed": job.completed,
                "failed": job.failed,
                "outputs": job.outputs,
            }),
        );
        job
    }

    // ---------------------------------------------------------------- events

    pub fn emit(&self, kind: &str, media_id: Option<String>, data: Value) {
        let event = hooks::make_event(kind, media_id, data);
        {
            let mut events = self.inner.events.write().unwrap();
            events.push_back(event.clone());
            while events.len() > 1000 {
                events.pop_front();
            }
        }
        let config = self.config();
        let engine = self.clone();
        let vars_source = event.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let task = handle.spawn(async move {
                let vars = hooks::event_vars(&vars_source);
                let results = hooks::run_hooks(&config, &vars_source.kind, &vars).await;
                if !results.is_empty() {
                    let mut store = engine.inner.hook_results.write().unwrap();
                    for result in results {
                        store.push_back(result);
                        while store.len() > 200 {
                            store.pop_front();
                        }
                    }
                }
            });
            let mut tasks = self
                .inner
                .hook_tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tasks.push(task);
            if tasks.len() > 256 {
                // Completed tasks are dropped when the queue is trimmed; the
                // newest tasks are the ones a CLI/agent may still need to wait
                // for, so keep those at the tail.
                let overflow = tasks.len() - 256;
                tasks.drain(0..overflow);
            }
        }
    }

    /// Waits for hook tasks spawned by recent events (including their
    /// subprocesses) to finish. Useful for short-lived CLI runs so hooks are
    /// not killed when the process exits.
    pub async fn wait_for_hooks(&self) {
        let handles: Vec<_> = {
            let mut tasks = self
                .inner
                .hook_tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tasks.drain(..).collect()
        };
        for handle in handles {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(120), handle).await;
        }
    }

    pub fn list_events(&self, since_ts: Option<u64>, limit: Option<usize>) -> Vec<Event> {
        let events = self.inner.events.read().unwrap();
        let limit = limit.unwrap_or(100).max(1);
        let mut selected: Vec<Event> = events
            .iter()
            .filter(|event| since_ts.map(|since| event.ts >= since).unwrap_or(true))
            .cloned()
            .collect();
        if selected.len() > limit {
            selected = selected[selected.len() - limit..].to_vec();
        }
        selected
    }

    pub fn list_hook_results(&self, limit: Option<usize>) -> Vec<HookResult> {
        let results = self.inner.hook_results.read().unwrap();
        let limit = limit.unwrap_or(50).max(1);
        let mut selected: Vec<HookResult> = results.iter().cloned().collect();
        if selected.len() > limit {
            selected = selected[selected.len() - limit..].to_vec();
        }
        selected
    }

    pub(crate) fn mask_check(&self, id: &str) -> Result<crate::mask_guard::Check> {
        let entry = self.get_media(id)?;
        let shared = self.shared_mask(id)?;
        let original = media::decode_image(&entry.path)?.into_rgb8();
        crate::mask_guard::check(&entry.regions, &shared, &original)
    }

    /// Returns a preview of planned windows for a media file without running
    /// the inpainting backend — useful for inspecting prompts and settings.
    pub fn preview_plan(&self, id: &str) -> Result<Vec<crate::types::Window>> {
        let media = self.get_media(id)?;
        let config = self.config();
        let active: Vec<Region> = media.regions.iter().filter(|r| r.enabled).cloned().collect();
        ensure!(!active.is_empty(), "media {id:?} has no enabled regions");
        Ok(plan::plan_windows(&config, &active, media.width, media.height))
    }

    pub fn status(&self) -> Value {
        let config = self.config();
        let media = self.list_media();
        let model = runtime::resolve_model_path(config.detection.model_path.as_deref());
        let qwen_extra = config
            .qwen
            .comfyui_extra
            .as_object()
            .cloned()
            .unwrap_or_default();
        json!({
            "media_count": media.len(),
            "detected": media.iter().filter(|m| m.detected).count(),
            "with_output": media.iter().filter(|m| m.output_path.is_some()).count(),
            "config_path": self.config_path(),
            "model_path": model,
            "torch_runtime": runtime::find_torch_runtime_dir(),
            "onnx_runtime": runtime::onnx_library(),
            "onnx_device": config.detection.device,
            "lama_model": runtime::lama_path(),
            "qwen_native": crate::qwen_native::diagnostics(&qwen_extra),
            "backend": config.qwen.backend,
            "detection_enabled": config.detection.enabled,
            "artifact_qa": crate::quality::model_status(),
            "hooks_enabled": config.hooks.enabled,
            "output": config.output,
            "jobs": self.list_jobs().len(),
            "events": self.inner.events.read().unwrap().len(),
        })
    }
}

pub(crate) fn require_local_batch_backend(config: &AppConfig) -> Result<()> {
    ensure!(matches!(config.qwen.backend.trim().to_ascii_lowercase().as_str(),
        "" | "fill" | "preview" | "lama" | "native" | "qwen" | "qwen-native" | "qwen_native" | "sd" | "diffusion"),
        "scoped batch blocks external or unknown backends; select a local backend explicitly");
    Ok(())
}

fn scoped_preview_id(
    entry: &MediaFile,
    config: &AppConfig,
    shared: &GrayImage,
    stamp: &[Option<[u8; 32]>],
) -> Result<String> {
    let private_masks: Vec<_> = entry.regions.iter()
        .map(|r| r.mask.as_ref().map(|m| crate::versions::hash(m.as_raw()))).collect();
    Ok(crate::versions::hash(&serde_json::to_vec(&json!({
        "media_id": entry.id, "stamp": stamp, "regions": entry.regions,
        "shared_mask": crate::versions::hash(shared.as_raw()), "private_masks": private_masks,
        "qwen": config.qwen, "output": config.output, "device": config.detection.device,
    }))?))
}

pub(crate) fn output_entry_exists(path: &Path) -> Result<bool> {
    match path.symlink_metadata() {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("cannot check output {}", path.display())),
    }
}

/// An intervening file or symlink must win even after inference has finished.
fn save_new_output(config: &AppConfig, image: &DynamicImage, output: &Path) -> Result<()> {
    let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let ext = output.extension().context("missing output extension")?;
    let staged = tempfile::Builder::new().suffix(&format!(".{}", ext.to_string_lossy())).tempfile_in(parent)?;
    inpaint::encode_output(config, image, staged.path())?;
    staged.as_file().sync_all()?;
    staged.persist_noclobber(output)
        .with_context(|| format!("cannot publish new output {}; existing entries are never overwritten", output.display()))?;
    Ok(())
}

fn inference_stamp(source: &Path, output: &Path) -> Result<Vec<Option<[u8; 32]>>> {
    [source, &media::sidecar_path(source), &media::mask_path(source), output]
        .into_iter().map(state::file_stamp).collect()
}

fn regions_need_guard(regions: &[Region]) -> bool {
    regions.iter().any(|r| r.enabled && (r.kind == RegionKind::Manual || r.polygon.is_some()))
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

struct DetectionOutput {
    regions: Vec<Region>,
    mask: GrayImage,
    warnings: Vec<String>,
    image: DynamicImage,
}

fn write_overlay(
    media: &MediaFile,
    image: &DynamicImage,
    mask: &GrayImage,
) -> Result<PathBuf> {
    let rgb = image.to_rgb8();
    let overlay = mask::overlay(&rgb, &mask::enabled_mask(&media.regions, mask));
    let path = media::overlay_path(&media.path);
    overlay
        .save_with_format(&path, image::ImageFormat::Png)
        .with_context(|| format!("failed to save overlay {}", path.display()))?;
    Ok(path)
}

/// Keep manual boxes independently of detector results. Only transfer edits
/// between automatic regions with exactly the same geometry and kind; a near
/// match might belong to a different object after a settings change.
fn retain_annotations(detected: &mut Vec<Region>, previous: Vec<Region>) {
    let key = |region: &Region| {
        let b = region.bbox;
        (region.kind, b.x, b.y, b.width, b.height)
    };
    let mut by_box: HashMap<_, _> = detected.iter_mut().map(|r| (key(r), r)).collect();
    let mut manual = Vec::new();
    for old in previous {
        if old.kind == RegionKind::Manual {
            manual.push(old);
        } else if let Some(current) = by_box.remove(&key(&old)) {
            current.id = old.id;
            current.enabled = old.enabled;
            current.label = old.label;
            current.prompt = old.prompt;
            current.settings = old.settings;
            current.polygon = old.polygon;
        } else if old.polygon.is_some() {
            manual.push(old);
        }
    }
    detected.extend(manual);
}

fn resolve_device(spec: &str) -> Result<(koharu_torch::Device, String)> {
    let spec = spec.trim().to_ascii_lowercase();
    let cuda = || -> Result<bool> {
        if runtime::prepare_torch_runtime().is_none() {
            return Ok(false);
        }
        let available = std::panic::catch_unwind(|| koharu_torch::Cuda::is_available())
            .unwrap_or(false);
        Ok(available)
    };
    match spec.as_str() {
        "" | "auto" => {
            if cuda()? {
                Ok((koharu_torch::Device::Cuda(0), "cuda:0".into()))
            } else {
                Ok((koharu_torch::Device::Cpu, "cpu".into()))
            }
        }
        "cpu" => Ok((koharu_torch::Device::Cpu, "cpu".into())),
        "cuda" => {
            ensure!(cuda()?, "CUDA device requested but CUDA is not available");
            Ok((koharu_torch::Device::Cuda(0), "cuda:0".into()))
        }
        other if other.starts_with("cuda:") => {
            let index: usize = other[5..]
                .parse()
                .with_context(|| format!("invalid CUDA device {other:?}"))?;
            ensure!(cuda()?, "CUDA device requested but CUDA is not available");
            Ok((koharu_torch::Device::Cuda(index), format!("cuda:{index}")))
        }
        other => bail!("unknown detection device {other:?}; expected auto, cpu, cuda or cuda:N"),
    }
}

fn validate_config(config: &AppConfig) -> Result<()> {
    let detection = &config.detection;
    ensure!(
        detection.threshold.is_finite() && (0.0..=1.0).contains(&detection.threshold),
        "detection.threshold must be between 0 and 1"
    );
    ensure!(
        detection.mask_grow <= 255,
        "detection.mask_grow must be at most 255"
    );
    ensure!(
        detection.mask_blur.is_finite() && (0.0..=64.0).contains(&detection.mask_blur),
        "detection.mask_blur must be between 0 and 64"
    );
    ensure!(
        matches!(
            detection.device.trim().to_ascii_lowercase().as_str(),
            "" | "auto" | "cpu" | "cuda"
        ) || detection.device.trim().to_ascii_lowercase().strip_prefix("cuda:")
            .is_some_and(|id| id.parse::<i32>().is_ok_and(|n| n >= 0)),
        "detection.device must be auto, cpu, cuda or cuda:N"
    );
    let qwen = &config.qwen;
    let backend = qwen.backend.trim().to_ascii_lowercase();
    ensure!(
        matches!(
            backend.as_str(),
            "" | "lama" | "native"
                | "qwen"
                | "qwen-native"
                | "qwen_native"
                | "sd"
                | "diffusion"
                | "fill"
                | "preview"
                | "comfyui"
                | "comfy"
                | "command"
                | "cmd"
                | "script"
        ),
        "qwen.backend must be lama, native, fill, comfyui or command"
    );
    if matches!(backend.as_str(), "command" | "cmd" | "script") {
        ensure!(!qwen.command.trim().is_empty(), "qwen.command is required for the command backend");
    }
    ensure!(qwen.steps >= 1 && qwen.steps <= 200, "qwen.steps must be in 1..=200");
    ensure!(
        qwen.true_cfg_scale.is_finite() && (0.0..=30.0).contains(&qwen.true_cfg_scale),
        "qwen.true_cfg_scale must be between 0 and 30"
    );
    ensure!(
        qwen.denoise.is_finite() && (0.0..=1.0).contains(&qwen.denoise),
        "qwen.denoise must be between 0 and 1"
    );
    ensure!(
        qwen.output_resolution >= 64 && qwen.output_resolution <= 4096,
        "qwen.output_resolution must be in 64..=4096"
    );
    ensure!(
        qwen.window_context <= 4096,
        "qwen.window_context must be at most 4096"
    );
    ensure!(
        qwen.window_max_pixels >= 4096,
        "qwen.window_max_pixels must be at least 4096"
    );
    ensure!(
        (1..=100).contains(&config.output.jpeg_quality),
        "output.jpeg_quality must be in 1..=100"
    );
    ensure!(!config.server.host.trim().is_empty(), "server.host must not be empty");
    ensure!(config.server.port > 0, "server.port must be greater than zero");
    Ok(())
}

fn merge_json(base: &mut Value, patch: &Value) {
    match (base, patch) {
        (Value::Object(base_map), Value::Object(patch_map)) => {
            for (key, value) in patch_map {
                if value.is_null() && key == "comfyui_extra" {
                    base_map.insert(key.clone(), json!({}));
                    continue;
                }
                match base_map.get_mut(key) {
                    Some(existing) if existing.is_object() && value.is_object() => {
                        merge_json(existing, value);
                    }
                    _ => {
                        base_map.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (base, patch) => *base = patch.clone(),
    }
}

fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        text.chars().take(max).collect::<String>() + "…"
    }
}

/// Small helper used by CLI/MCP responses.
pub fn media_brief(media: &MediaFile) -> Value {
    json!({
        "id": media.id,
        "name": media.name,
        "path": media.path,
        "width": media.width,
        "height": media.height,
        "detected": media.detected,
        "regions": media.regions.len(),
        "output_path": media.output_path,
        "warnings": media.warnings,
    })
}

pub fn timestamp_millis() -> u128 {
    now_millis()
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MediaFile, RegionKind};
    use image::{Rgb, RgbImage};

    fn media_with_output(id: &str, source: PathBuf, output: Option<PathBuf>) -> MediaFile {
        MediaFile {
            id: id.to_string(),
            path: source,
            relative: format!("{id}.png"),
            name: format!("{id}.png"),
            folder: None,
            width: 8,
            height: 8,
            format: "png".to_string(),
            bytes: 0,
            regions: Vec::new(),
            detected: true,
            mask_path: None,
            overlay_path: None,
            output_path: output,
            error: None,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn new_output_publication_never_replaces_an_intervening_entry() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("result.png");
        let source = dir.path().join("protected.png");
        assert!(!output_entry_exists(&output)?);
        std::fs::write(&source, b"another writer's result")?;
        std::fs::hard_link(&source, &output)?;
        let image = DynamicImage::new_rgb8(8, 8);
        assert!(save_new_output(&AppConfig::default(), &image, &output).is_err());
        assert_eq!(std::fs::read(&output)?, b"another writer's result");
        assert_eq!(std::fs::read(&source)?, b"another writer's result");
        let new_output = dir.path().join("new.png");
        save_new_output(&AppConfig::default(), &image, &new_output)?;
        assert_eq!(image::image_dimensions(new_output)?, (8, 8));
        Ok(())
    }

    #[test]
    fn stale_server_cannot_edit_or_write_artifacts_until_reimport() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.png");
        let unrelated = dir.path().join("other.png");
        for path in [&source, &unrelated] {
            RgbImage::new(16, 16).save(path)?;
        }
        let first = Engine::with_config(AppConfig::default());
        let stale = Engine::with_config(AppConfig::default());
        let id = first.add_paths(std::slice::from_ref(&source))?.media[0].id.clone();
        let other_id = stale.add_paths(&[source.clone(), unrelated])?.media
            .iter().find(|m| m.id != id).unwrap().id.clone();
        let region = first.add_region(&id, NewRegion::default())?;
        assert_eq!(first.region_counts(&id)?, (1, 1));
        let sidecar = std::fs::read(media::sidecar_path(&source))?;
        let overlay = std::fs::read(media::overlay_path(&source))?;
        let results = [
            stale.add_region(&id, NewRegion::default()).map(|_| ()),
            stale.update_region(&id, &region.id, RegionPatch::default()).map(|_| ()),
            stale.edit_regions(&id, vec![
                crate::region_edits::Edit::Add(NewRegion::default()),
                crate::region_edits::Edit::Update(region.id.clone(), RegionPatch::default()),
            ]).map(|_| ()),
            stale.remove_region(&id, &region.id),
            stale.render_overlay(&id).map(|_| ()),
            stale.snapshot_result(&id).map(|_| ()),
            stale.restore_result(&id, "not-a-version").map(|_| ()),
            stale.derive_result(&id, "not-a-version", crate::versions::Edit::Import(source.clone())).map(|_| ()),
        ];
        for result in results {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("stale annotations"), "{error}");
            assert!(error.contains("add_media") && error.contains("get_regions"), "{error}");
        }
        assert!(stale.get_regions(&id)?.is_empty());
        assert_eq!(std::fs::read(media::sidecar_path(&source))?, sidecar);
        assert_eq!(std::fs::read(media::overlay_path(&source))?, overlay);
        stale.add_region(&other_id, NewRegion::default())?;
        stale.add_paths(std::slice::from_ref(&source))?;
        assert_eq!(stale.get_regions(&id)?[0].id, region.id);
        stale.update_region(&id, &region.id, RegionPatch {
            label: Some("refreshed".into()), enabled: Some(false), ..Default::default()
        })?;
        assert_eq!(stale.region_counts(&id)?, (1, 0));
        assert!(first.add_region(&id, NewRegion::default()).unwrap_err().to_string()
            .contains("stale annotations"));
        Ok(())
    }

    #[tokio::test]
    async fn stale_server_refuses_detection_and_generation_before_work() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.png");
        RgbImage::new(16, 16).save(&source)?;
        let first = Engine::with_config(AppConfig::default());
        let stale = Engine::with_config(AppConfig::default());
        let id = first.add_paths(std::slice::from_ref(&source))?.media[0].id.clone();
        stale.add_paths(std::slice::from_ref(&source))?;
        first.add_region(&id, NewRegion::default())?;
        let before = inference_stamp(&source, &first.result_location(&first.get_media(&id)?))?;
        assert!(stale.detect_media(&id).await.unwrap_err().to_string().contains("stale annotations"));
        assert!(stale.inpaint_media(&id).await.unwrap_err().to_string().contains("stale annotations"));
        assert_eq!(inference_stamp(&source, &first.result_location(&first.get_media(&id)?))?, before);
        Ok(())
    }

    #[test]
    fn mask_changes_and_sidecar_deletion_require_explicit_reimport() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.png");
        RgbImage::new(16, 16).save(&source)?;
        let engine = Engine::with_config(AppConfig::default());
        let paths = std::slice::from_ref(&source);
        let id = engine.add_paths(paths)?.media[0].id.clone();
        assert_eq!(engine.shared_mask(&id)?.get_pixel(0, 0)[0], 0);
        let raw = GrayImage::from_pixel(16, 16, image::Luma([193]));
        state::save_mask(&media::mask_path(&source), &raw)?;
        assert!(engine.add_region(&id, NewRegion::default()).unwrap_err().to_string()
            .contains("stale annotations"));
        engine.add_paths(paths)?;
        assert_eq!(engine.shared_mask(&id)?, raw);
        engine.add_region(&id, NewRegion::default())?;
        std::fs::remove_file(media::sidecar_path(&source))?;
        assert!(engine.add_region(&id, NewRegion::default()).unwrap_err().to_string()
            .contains("stale annotations"));
        engine.add_paths(paths)?;
        assert!(engine.get_regions(&id)?.is_empty());
        engine.add_region(&id, NewRegion::default())?;
        std::fs::write(media::sidecar_path(&source), b"invalid")?;
        let scan = engine.add_paths(paths)?;
        assert!(scan.media.is_empty());
        assert_eq!(scan.skipped.len(), 1);
        assert_eq!(scan.skipped[0].path, source);
        assert!(scan.skipped[0].error.contains("invalid sidecar"));
        assert_eq!(engine.get_regions(&id)?.len(), 1);
        assert!(engine.add_region(&id, NewRegion::default()).unwrap_err().to_string()
            .contains("stale annotations"));
        assert_eq!(std::fs::read(media::sidecar_path(&source))?, b"invalid");
        Ok(())
    }

    #[test]
    fn restore_checks_staleness_and_refreshes_its_own_baseline() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.png");
        RgbImage::new(16, 16).save(&source)?;
        let engine = Engine::with_config(AppConfig::default());
        let other = Engine::with_config(AppConfig::default());
        let paths = std::slice::from_ref(&source);
        let id = engine.add_paths(paths)?.media[0].id.clone();
        let region = engine.add_region(&id, NewRegion {
            label: Some("saved".into()), ..Default::default()
        })?;
        let output = engine.result_location(&engine.get_media(&id)?);
        RgbImage::new(16, 16).save(&output)?;
        let version = engine.snapshot_result(&id)?;
        other.add_paths(paths)?;
        engine.update_region(&id, &region.id, RegionPatch {
            label: Some("changed".into()), ..Default::default()
        })?;
        let before = std::fs::read(media::sidecar_path(&source))?;
        assert!(other.restore_result(&id, &version).unwrap_err().to_string()
            .contains("stale annotations"));
        assert_eq!(std::fs::read(media::sidecar_path(&source))?, before);
        engine.restore_result(&id, &version)?;
        assert_eq!(engine.get_regions(&id)?[0].label.as_deref(), Some("saved"));
        engine.add_region(&id, NewRegion::default())?;
        other.add_paths(paths)?;
        other.add_region(&id, NewRegion::default())?;
        assert!(engine.add_region(&id, NewRegion::default()).unwrap_err().to_string()
            .contains("stale annotations"));
        Ok(())
    }

    #[test]
    fn refuses_ambiguous_outputs_before_the_first_write() {
        let dir = tempfile::tempdir().unwrap();
        let paths = [dir.path().join("page.png"), dir.path().join("page.jpg")];
        for path in &paths {
            RgbImage::new(8, 8).save(path).unwrap();
        }
        let mut config = AppConfig::default();
        config.output.format = "png".into();
        config.output.suffix = "_out".into();
        let engine = Engine::with_config(config.clone());
        let scan = engine.add_paths(&paths).unwrap();
        for item in scan.media {
            let dest = dir.path().join("page_out.png");
            assert!(engine.check_output_path(&item.id, &dest, &config).is_err());
        }
    }

    #[test]
    fn redetection_keeps_edits_only_on_matching_boxes() {
        let bbox = crate::types::BBox { x: 1, y: 1, width: 4, height: 4 };
        let mut old = Region::new(RegionKind::BlackBar, bbox);
        old.enabled = false;
        old.prompt = Some("edited".into());
        let id = old.id.clone();
        let mut detected = vec![Region::new(RegionKind::BlackBar, bbox)];
        retain_annotations(&mut detected, vec![old, Region::new(RegionKind::Mosaic, bbox)]);
        assert_eq!(detected.len(), 1);
        assert_eq!(detected[0].id, id);
        assert!(!detected[0].enabled);
        assert_eq!(detected[0].prompt.as_deref(), Some("edited"));
    }

    #[tokio::test]
    async fn manual_boxes_survive_detection_disabled_config_and_reimport() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page.png");
        RgbImage::new(32, 32).save(&path).unwrap();
        let mut config = AppConfig::default();
        config.detection.use_model = false;
        config.output.save_mask = true;
        config.output.suffix.clear();
        config.output.dir = None;
        config.output.format = "png".into();
        let engine = Engine::with_config(config.clone());
        let paths = std::slice::from_ref(&path);
        let id = &engine.add_paths(paths).unwrap().media[0].id;
        let manual = engine.add_region(id, NewRegion {
            bbox: crate::types::BBox { x: 3, y: 3, width: 6, height: 6 },
            ..Default::default()
        }).unwrap();
        assert_eq!(engine.detect_media(id).await.unwrap().regions[0].id, manual.id);
        let sidecar = media::sidecar_path(&path);
        let before = std::fs::read(&sidecar).unwrap();
        config.detection.enabled = false;
        let disabled = Engine::with_config(config);
        disabled.add_paths(paths).unwrap();
        assert!(disabled.detect_media(id).await.is_err());
        assert_eq!(std::fs::read(sidecar).unwrap(), before);
        assert!(disabled.inpaint_media(id).await.unwrap_err().to_string().contains("overwrite source"));
        let replacement = GrayImage::from_pixel(32, 32, image::Luma([123]));
        state::save_mask(&media::mask_path(&path), &replacement).unwrap();
        engine.add_paths(paths).unwrap();
        assert_eq!(engine.shared_mask(id).unwrap(), replacement);
        assert_eq!(engine.get_regions(id).unwrap()[0].id, manual.id);
    }

    #[test]
    fn export_outputs_copies_and_reports_missing() {
        let dir = tempfile::tempdir().unwrap();
        let work = dir.path().join("work");
        let export = dir.path().join("export");
        std::fs::create_dir_all(&work).unwrap();
        let source = work.join("page.png");
        let output = work.join("page_decensored.png");
        RgbImage::from_pixel(8, 8, Rgb([1, 2, 3])).save(&source).unwrap();
        RgbImage::from_pixel(8, 8, Rgb([4, 5, 6])).save(&output).unwrap();
        let missing_output = work.join("missing_decensored.png");

        let engine = Engine::with_config(AppConfig::default());
        {
            let mut lib = engine.inner.library.write().unwrap();
            lib.order.push("a".into());
            lib.media.insert("a".into(), media_with_output("a", source.clone(), Some(output.clone())));
            lib.order.push("b".into());
            lib.media.insert("b".into(), media_with_output("b", source.clone(), Some(missing_output.clone())));
            lib.order.push("c".into());
            lib.media.insert("c".into(), media_with_output("c", source.clone(), None));
        }

        let report = engine.export_outputs(Some(&export)).unwrap();
        assert_eq!(report["exported_count"], 1);
        assert_eq!(report["copied_count"], 1);
        assert_eq!(report["missing"].as_array().unwrap().len(), 1);
        let dest = export.join("page_decensored.png");
        assert!(dest.is_file(), "exported file must exist at {}", dest.display());
        assert_eq!(std::fs::read(&dest).unwrap(), std::fs::read(&output).unwrap());
        assert_eq!(engine.export_outputs(Some(&export)).unwrap()["copied_count"], 0);
        std::fs::remove_file(&dest).unwrap();
        std::fs::hard_link(&source, &dest).unwrap();
        let original = std::fs::read(&source).unwrap();
        let report = engine.export_outputs(Some(&export)).unwrap();
        assert_eq!(report["copied_count"], 1);
        assert_eq!(std::fs::read(&source).unwrap(), original);
        assert_eq!(std::fs::read(export.join("page_decensored_1.png")).unwrap(), std::fs::read(&output).unwrap());
    }

    #[test]
    fn export_outputs_uses_actual_output_names_and_avoids_collisions() {
        let dir = tempfile::tempdir().unwrap();
        let work = dir.path().join("work");
        let export = dir.path().join("export");
        let a_dir = work.join("a");
        let b_dir = work.join("b");
        std::fs::create_dir_all(&a_dir).unwrap();
        std::fs::create_dir_all(&b_dir).unwrap();
        let source_a = a_dir.join("page.png");
        let output_a = a_dir.join("custom_result.png");
        let source_b = b_dir.join("page.png");
        let output_b = b_dir.join("custom_result.png");
        RgbImage::from_pixel(8, 8, Rgb([1, 1, 1])).save(&source_a).unwrap();
        RgbImage::from_pixel(8, 8, Rgb([2, 2, 2])).save(&source_b).unwrap();
        RgbImage::from_pixel(8, 8, Rgb([10, 20, 30])).save(&output_a).unwrap();
        RgbImage::from_pixel(8, 8, Rgb([40, 50, 60])).save(&output_b).unwrap();

        let engine = Engine::with_config(AppConfig::default());
        {
            let mut lib = engine.inner.library.write().unwrap();
            for (id, source, output) in [
                ("a", &source_a, &output_a),
                ("b", &source_b, &output_b),
            ] {
                lib.order.push(id.into());
                lib.media.insert(
                    id.into(),
                    media_with_output(id, source.clone(), Some(output.clone())),
                );
            }
        }

        let report = engine.export_outputs(Some(&export)).unwrap();
        assert_eq!(report["exported_count"], 2);
        assert_eq!(report["copied_count"], 2);
        let first = export.join("custom_result.png");
        let second = export.join("custom_result_1.png");
        assert!(first.is_file(), "expected {}", first.display());
        assert!(second.is_file(), "expected {}", second.display());
        assert_eq!(std::fs::read(&first).unwrap(), std::fs::read(&output_a).unwrap());
        assert_eq!(std::fs::read(&second).unwrap(), std::fs::read(&output_b).unwrap());
    }

    #[test]
    fn auto_export_rediscovers_legacy_jpeg_but_prioritizes_png() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.jpeg");
        let legacy = dir.path().join("page_decensored.jpg");
        let lossless = legacy.with_extension("png");
        let image = RgbImage::from_pixel(32, 32, Rgb([77u8, 39, 72]));
        image.save(&source)?;
        image.save(&legacy)?;
        let cfg = AppConfig::default();
        assert_eq!(cfg.output.jpeg_quality, 100);
        let engine = Engine::with_config(cfg);
        for path in [legacy, lossless.clone()] {
            let entry = engine.add_paths(std::slice::from_ref(&source))?.media.remove(0);
            let expected = entry.path.with_file_name(path.file_name().unwrap());
            assert_eq!(entry.output_path.as_ref(), Some(&expected));
            assert_eq!(crate::audit::destination(&engine, &entry)?, expected);
            if !lossless.exists() {
                engine.snapshot_result(&entry.id)?;
                image.save(&lossless)?;
            } else {
                let history = engine.list_results(&entry.id)?;
                assert_eq!(history["versions"], json!([]));
                assert_eq!(history["legacy_jpeg"]["versions"].as_array().unwrap().len(), 1);
            }
        }
        Ok(())
    }

    #[test]
    fn add_paths_does_not_treat_source_as_output_for_empty_suffix() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("page.png");
        RgbImage::from_pixel(8, 8, Rgb([1, 2, 3])).save(&source).unwrap();
        let mut config = AppConfig::default();
        config.output.suffix.clear();
        let engine = Engine::with_config(config);
        let scan = engine.add_paths(std::slice::from_ref(&source)).unwrap();
        assert_eq!(scan.media.len(), 1);
        let media = engine.get_media(&scan.media[0].id).unwrap();
        assert_eq!(media.output_path, None);
    }

    #[test]
    fn sidecar_ids_cannot_shadow_short_ids_or_each_other() {
        let mut r = Region::new(RegionKind::Manual, NewRegion::default().bbox);
        assert!(state::validate_region_ids(&[r.clone(), r.clone()]).is_err());
        r.id = "R01".into();
        assert!(state::validate_region_ids(&[r.clone()]).is_err());
        r.id = "Region-name".into();
        assert!(state::validate_region_ids(&[r]).is_ok());
    }

    #[test]
    fn polygon_validation_rejects_bad_vertices_and_incompatible_bbox_edits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page.png");
        RgbImage::new(16, 16).save(&path).unwrap();
        let engine = Engine::with_config(AppConfig::default());
        let id = &engine.add_paths(&[path]).unwrap().media[0].id;
        let bbox = BBox { x: 2, y: 2, width: 10, height: 10 };
        for polygon in [
            vec![[2, 2], [3, 3]],
            vec![[2, 2], [3, 3], [4, 4]],
            vec![[2, 2], [12, 2], [2, 8]],
            vec![[2, 2], [8, 2], [1, 8]],
        ] {
            assert!(engine.add_region(id, NewRegion {
                bbox, polygon: Some(polygon), ..Default::default()
            }).is_err());
        }
        assert!(engine.get_regions(id).unwrap().is_empty());
        let region = engine.add_region(id, NewRegion {
            bbox, polygon: Some(vec![[2, 2], [10, 2], [2, 10]]), ..Default::default()
        }).unwrap();
        assert!(engine.update_region(id, &region.id, RegionPatch {
            bbox: Some(BBox { width: 4, ..bbox }), ..Default::default()
        }).is_err());
        assert_eq!(engine.get_regions(id).unwrap()[0].polygon, region.polygon);
    }

    #[test]
    fn polygon_and_disabled_detector_round_trip_with_effective_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page.png");
        let original = RgbImage::new(24, 24);
        original.save(&path).unwrap();
        let mut raw = GrayImage::new(24, 24);
        raw.put_pixel(20, 20, image::Luma([193]));
        state::save_mask(&media::mask_path(&path), &raw).unwrap();
        let engine = Engine::with_config(AppConfig::default());
        let paths = std::slice::from_ref(&path);
        let id = &engine.add_paths(paths).unwrap().media[0].id;
        let auto = engine.add_region(id, NewRegion {
            kind: RegionKind::Mosaic,
            bbox: BBox { x: 18, y: 18, width: 5, height: 5 },
            ..Default::default()
        }).unwrap();
        engine.update_region(id, &auto.id, RegionPatch {
            enabled: Some(false), ..Default::default()
        }).unwrap();
        let polygon = vec![[2, 2], [14, 2], [14, 6], [6, 6], [6, 14], [2, 14], [2, 2]];
        let manual = engine.add_region(id, NewRegion {
            bbox: BBox { x: 2, y: 2, width: 13, height: 13 },
            polygon: Some(polygon.clone()), ..Default::default()
        }).unwrap();
        let saved = || media::decode_image(&media::overlay_path(&path)).unwrap().to_rgb8();
        assert_ne!(saved().get_pixel(4, 10), original.get_pixel(4, 10));
        assert_eq!(saved().get_pixel(10, 10), original.get_pixel(10, 10));
        assert_eq!(saved().get_pixel(20, 20), original.get_pixel(20, 20));

        let engine = Engine::with_config(AppConfig::default());
        let id = &engine.add_paths(paths).unwrap().media[0].id;
        assert_eq!(engine.shared_mask(id).unwrap(), raw);
        assert_eq!(engine.get_regions(id).unwrap()[1].polygon, Some(polygon));
        assert_eq!(engine.render_overlay_image(id, None).unwrap(), saved());
        assert_ne!(engine.render_overlay_image(id, Some(&auto.id)).unwrap(), saved());
        engine.update_region(id, &manual.id, RegionPatch {
            polygon: Some(vec![]), ..Default::default()
        }).unwrap();
        assert_eq!(engine.effective_mask(id).unwrap().get_pixel(10, 10)[0], 255);
        assert_ne!(saved().get_pixel(10, 10), original.get_pixel(10, 10));
        engine.remove_region(id, &manual.id).unwrap();
        assert_eq!(saved(), original);
        engine.update_region(id, &auto.id, RegionPatch {
            enabled: Some(true), ..Default::default()
        }).unwrap();
        assert_eq!(engine.effective_mask(id).unwrap(), raw);
        assert_eq!(state::load_mask(&media::mask_path(&path)).unwrap(), raw);
        assert_eq!(saved(), mask::overlay(&original, &raw));
    }

    #[test]
    fn overlay_image_marks_selected_region() {
        let mut config = AppConfig::default();
        config.detection.use_model = false;
        let engine = Engine::with_config(config);
        let original = RgbImage::from_pixel(32, 32, Rgb([10, 20, 30]));
        let mut mask = GrayImage::new(32, 32);
        for y in 10..22 {
            for x in 10..22 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let region = Region::new(RegionKind::Manual, crate::types::BBox { x: 10, y: 10, width: 12, height: 12 });
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("m.png");
        original.save(&source).unwrap();
        let mut media = media_with_output("m", source, None);
        (media.width, media.height) = original.dimensions();
        media.regions = vec![region.clone()];
        {
            let mut lib = engine.inner.library.write().unwrap();
            lib.order.push("m".into());
            lib.media.insert("m".into(), media);
            lib.masks.insert("m".into(), mask);
        }
        let base = engine.render_overlay_image("m", None).unwrap();
        let selected = engine.render_overlay_image("m", Some(&region.id)).unwrap();
        assert_ne!(selected.get_pixel(16, 16), base.get_pixel(16, 16));
        assert_eq!(selected.get_pixel(10, 10), &Rgb([255, 215, 0]));
        let unknown = engine.render_overlay_image("m", Some("no-such-region")).unwrap_err();
        assert!(unknown.to_string().contains("region") || unknown.to_string().contains("not found"));
        // The selected overlay must include the base overlay of the mask.
        assert_ne!(base.get_pixel(16, 16), &Rgb([10, 20, 30]));
    }
}