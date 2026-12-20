use std::path::Path;

use anyhow::{Context as _, Result};
use image::GrayImage;
use serde::{Deserialize, Serialize};

use crate::{
    media::{mask_path, overlay_path, sidecar_path},
    types::{BBox, MediaFile, Region, RegionKind, now_secs},
};

pub const SIDECAR_VERSION: u32 = 1;

/// Exact persisted annotation inputs, including absence. Timestamps can miss
/// multiple edits in one second or restored files with old modification times.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct AnnotationState {
    sidecar: Option<[u8; 32]>,
    mask: Option<[u8; 32]>,
}

impl AnnotationState {
    pub(crate) fn read(source: &Path) -> Result<Self> {
        Ok(Self {
            sidecar: file_stamp(&sidecar_path(source))?,
            mask: file_stamp(&mask_path(source))?,
        })
    }
}

pub(crate) fn file_stamp(path: &Path) -> Result<Option<[u8; 32]>> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("cannot read {}", path.display())),
    };
    let mut hash = Sha256::new();
    let mut buffer = [0; 16384];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(Some(hash.finalize().into()));
        }
        hash.update(&buffer[..n]);
    }
}

/// Cooperative cross-process commit lock. Keep the file: unlinking it would
/// let another process lock a different inode while an earlier guard is alive.
pub(crate) fn lock_annotations(source: &Path) -> Result<std::fs::File> {
    let path = sidecar_path(source).with_extension("json.lock");
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("cannot open annotation lock {}", path.display()))?;
    file.try_lock().with_context(|| {
        format!(
            "annotations for {} are busy in another instance; retry, then reimport with add_media if stale",
            source.display()
        )
    })?;
    Ok(file)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sidecar {
    pub version: u32,
    pub id: String,
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub detected: bool,
    pub regions: Vec<Region>,
    #[serde(default)]
    pub updated_at: u64,
}

/// A persisted ID may never shadow a session-local MCP alias, including on restore.
pub(crate) fn validate_region_ids(regions: &[Region]) -> Result<()> {
    let mut ids = std::collections::HashSet::new();
    for region in regions {
        let id = region.id.as_str();
        anyhow::ensure!(
            !id.is_empty() && id.trim() == id && ids.insert(id),
            "invalid or duplicate region id {id:?}"
        );
        anyhow::ensure!(
            !id.strip_prefix('R')
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|v| v.is_ascii_digit())),
            "region id {id:?} is reserved for session aliases"
        );
    }
    Ok(())
}

/// Loads detector regions and artifact paths from `<file>.censor.json`.
pub fn load_sidecar(media: &mut MediaFile) -> Result<()> {
    let path = sidecar_path(&media.path);
    if !path.is_file() {
        return Ok(());
    }
    let bytes = std::fs::read(&path)
        .with_context(|| format!("failed to read sidecar {}", path.display()))?;
    let mut sidecar: Sidecar = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid sidecar {}", path.display()))?;
    validate_region_ids(&sidecar.regions)?;
    for region in &mut sidecar.regions {
        region.validate_polygon(media.width, media.height)?;
    }
    media.regions = sidecar.regions;
    media.detected = sidecar.detected || !media.regions.is_empty();
    let mask = mask_path(&media.path);
    if mask.is_file() {
        media.mask_path = Some(mask);
    }
    let overlay = overlay_path(&media.path);
    if overlay.is_file() {
        media.overlay_path = Some(overlay);
    }
    Ok(())
}

pub fn save_sidecar(media: &mut MediaFile, mask: Option<&GrayImage>) -> Result<()> {
    let path = sidecar_path(&media.path);
    if let Some(mask) = mask {
        let mask_file = mask_path(&media.path);
        save_mask(&mask_file, mask)?;
        media.mask_path = Some(mask_file);
    }
    let sidecar = Sidecar {
        version: SIDECAR_VERSION,
        id: media.id.clone(),
        path: media.path.to_string_lossy().into_owned(),
        width: media.width,
        height: media.height,
        detected: media.detected,
        regions: media.regions.clone(),
        updated_at: now_secs(),
    };
    let json = serde_json::to_vec_pretty(&sidecar)?;
    write_atomic(&path, &json)?;
    Ok(())
}

pub fn save_mask(path: &Path, mask: &GrayImage) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("png.tmp");
    mask.save_with_format(&tmp, image::ImageFormat::Png)
        .with_context(|| format!("failed to save mask {}", path.display()))?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_mask(path: &Path) -> Result<GrayImage> {
    let image = crate::media::decode_image(path)?;
    Ok(image.to_luma8())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Builds per-region masks from a shared mask: a region keeps the pixels of
/// the shared mask inside its bounding box. Regions may carry their own mask
/// when created manually or edited in the UI.
pub fn attach_region_masks(media: &mut MediaFile, shared: &GrayImage) {
    for region in &mut media.regions {
        if region.mask.is_none() {
            region.mask = Some(crate::mask::region_mask(region, shared));
        }
    }
}

pub fn clamp_bbox(bbox: BBox, width: u32, height: u32) -> BBox {
    let x = bbox.x.min(width.saturating_sub(1));
    let y = bbox.y.min(height.saturating_sub(1));
    let right = bbox.right().clamp(x + 1, width.max(1));
    let bottom = bbox.bottom().clamp(y + 1, height.max(1));
    BBox {
        x,
        y,
        width: right.saturating_sub(x),
        height: bottom.saturating_sub(y),
    }
}

/// Creates a manual/empty region entry helpful for tests and MCP clients.
pub fn manual_region(kind: RegionKind, bbox: BBox) -> Region {
    Region::new(kind, bbox)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annotation_locks_are_exclusive_per_sidecar_and_release_on_drop() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.png");
        let other = dir.path().join("other.png");
        let first = lock_annotations(&source)?;
        assert!(lock_annotations(&source).is_err());
        let unrelated = lock_annotations(&other)?;
        drop(first);
        let reopened = lock_annotations(&source)?;
        assert!(lock_annotations(&source).is_err());
        drop((reopened, unrelated));
        assert!(lock_annotations(&source).is_ok());
        Ok(())
    }

    #[test]
    fn annotation_state_detects_creation_replacement_and_deletion_by_content() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.png");
        let missing = AnnotationState::read(&source)?;
        let sidecar = sidecar_path(&source);
        std::fs::write(&sidecar, b"one")?;
        let initial = AnnotationState::read(&source)?;
        assert_ne!(initial, missing);
        std::fs::write(&sidecar, b"two")?;
        let replaced = AnnotationState::read(&source)?;
        assert_ne!(initial, replaced);
        std::fs::write(mask_path(&source), b"raw")?;
        assert_ne!(replaced, AnnotationState::read(&source)?);
        std::fs::remove_file(sidecar)?;
        std::fs::remove_file(mask_path(&source))?;
        assert_eq!(AnnotationState::read(&source)?, missing);
        Ok(())
    }
}
