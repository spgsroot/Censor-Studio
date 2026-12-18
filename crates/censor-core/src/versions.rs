//! Local, content-checked history. Callers must serialize saves and restores.
use std::{
    fs,
    io::{Cursor, ErrorKind},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use image::{GrayImage, ImageFormat};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{mask, media, state::Sidecar, types::MediaFile};

mod candidate;
pub(crate) use candidate::{Edit, prepare};

// Only the first four slots have live destinations. Never interpret stored paths.
const FILES: [&str; 5] = [
    "result.bin",
    "sidecar.bin",
    "raw.bin",
    "overlay.bin",
    "effective.bin",
];
type Files = [Option<Vec<u8>>; 5];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    created_at: u128,
    #[serde(default)]
    generated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    derived: Option<candidate::Derivation>,
    source: String,
    location: String,
    dimensions: (u32, u32),
    hashes: [Option<String>; 5],
}

impl Manifest {
    fn verified_mask(&self) -> bool {
        self.generated || self.derived.is_some()
    }
}

pub(crate) fn hash(bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(bytes);
    format!("{:x}", digest.finalize())
}

// A separate namespace keeps v0.2 readers (deny_unknown_fields) from
// treating a newer candidate manifest as corruption in a generated history.
fn valid_id(id: &str) -> bool {
    let id = id.strip_prefix("d-").unwrap_or(id);
    id.len() == 64
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

fn exists(path: &Path, directory: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(m) => {
            ensure!(
                if directory { m.is_dir() } else { m.is_file() },
                "unsafe artifact: {}",
                path.display()
            );
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                ensure!(m.file_attributes() & 0x400 == 0, "unexpected reparse point");
            }
            Ok(true)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn absolute(path: &Path) -> Result<PathBuf> {
    let parent = path.parent().context("missing parent")?;
    let dir = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let name = path.file_name().context("missing filename")?;
    #[cfg(windows)]
    ensure!(
        !name.to_string_lossy().contains(':') && !name.to_string_lossy().ends_with(['.', ' ']),
        "unsafe filename"
    );
    Ok(dir.canonicalize()?.join(name))
}

struct Store {
    root: PathBuf,
    live: [PathBuf; 4],
    location: String,
    source: String,
    dimensions: (u32, u32),
}

impl Store {
    fn open(m: &MediaFile, output: &Path, create: bool) -> Result<Self> {
        ensure!(exists(&m.path, false)?, "missing source");
        let source = m.path.canonicalize()?;
        let (w, h, _) = media::read_dimensions(&source)?;
        ensure!((w, h) == (m.width, m.height), "source dimensions changed");
        let live = [
            absolute(output)?,
            absolute(&media::sidecar_path(&m.path))?,
            absolute(&media::mask_path(&m.path))?,
            absolute(&media::overlay_path(&m.path))?,
        ];
        let mut seen = vec![source.clone()];
        for path in &live {
            let resolved = if exists(path, false)? {
                path.canonicalize()?
            } else {
                path.clone()
            };
            ensure!(
                !seen.iter().any(|p| p == &resolved
                    || (cfg!(windows)
                        && p.to_string_lossy().to_lowercase()
                            == resolved.to_string_lossy().to_lowercase())),
                "artifact aliases source or another artifact"
            );
            seen.push(resolved);
        }
        let location = hash(&serde_json::to_vec(&(&source, &live[0]))?);
        let base = live[0].parent().unwrap().join(".censor-versions");
        let root = base.join(&location);
        for dir in [&base, &root] {
            if !exists(dir, true)? && create {
                fs::create_dir(dir)?;
            }
        }
        Ok(Self {
            root,
            live,
            location,
            source: hash(&fs::read(source)?),
            dimensions: (w, h),
        })
    }

    fn validate(&self, files: &Files) -> Result<Option<Sidecar>> {
        for i in [0, 2, 3, 4] {
            if let Some(bytes) = &files[i] {
                let image = if i == 0 {
                    image::load_from_memory(bytes)?
                } else {
                    image::load_from_memory_with_format(bytes, ImageFormat::Png)?
                };
                ensure!(
                    (image.width(), image.height()) == self.dimensions,
                    "wrong dimensions: {}",
                    FILES[i]
                );
            }
        }
        let mut sidecar = files[1]
            .as_deref()
            .map(serde_json::from_slice::<Sidecar>)
            .transpose()?;
        if let Some(s) = &mut sidecar {
            crate::state::validate_region_ids(&s.regions)?;
            for region in &mut s.regions {
                region.validate_polygon(self.dimensions.0, self.dimensions.1)?;
            }
            ensure!(
                (s.width, s.height) == self.dimensions,
                "wrong sidecar dimensions"
            );
        }
        Ok(sidecar)
    }

    fn capture(&self, media: Option<&MediaFile>) -> Result<Files> {
        let mut files = Files::default();
        for (slot, path) in files.iter_mut().zip(&self.live) {
            if exists(path, false)? {
                *slot = Some(fs::read(path)?);
            }
        }
        if let Some(m) = media.filter(|m| files[1].is_none() && !m.regions.is_empty()) {
            files[1] = Some(serde_json::to_vec_pretty(&Sidecar {
                version: crate::state::SIDECAR_VERSION,
                id: m.id.clone(),
                path: m.path.to_string_lossy().into_owned(),
                width: m.width,
                height: m.height,
                detected: m.detected,
                regions: m.regions.clone(),
                updated_at: crate::types::now_secs(),
            })?);
        }
        let sidecar = self.validate(&files)?;
        let regions = sidecar.as_ref().map_or(&[][..], |s| s.regions.as_slice());
        if let Some(m) = media {
            ensure!(
                serde_json::to_vec(regions)? == serde_json::to_vec(&m.regions)?,
                "sidecar changed, reimport before taking a snapshot"
            );
        }
        let (w, h) = self.dimensions;
        let raw = match &files[2] {
            Some(bytes) => image::load_from_memory_with_format(bytes, ImageFormat::Png)?.to_luma8(),
            None => GrayImage::new(w, h),
        };
        let mut png = Vec::new();
        mask::enabled_mask(regions, &raw).write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;
        files[4] = Some(png);
        Ok(files)
    }

    fn save(&self, files: &Files, generated: bool) -> Result<String> {
        self.publish(files, generated, None)
    }

    fn publish(
        &self,
        files: &Files,
        generated: bool,
        derived: Option<candidate::Derivation>,
    ) -> Result<String> {
        let manifest = Manifest {
            generated,
            derived,
            created_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_millis(),
            source: self.source.clone(),
            location: self.location.clone(),
            dimensions: self.dimensions,
            hashes: files.each_ref().map(|f| f.as_deref().map(hash)),
        };
        let bytes = serde_json::to_vec(&manifest)?;
        let digest = hash(&bytes);
        let id = if manifest.derived.is_some() {
            format!("d-{digest}")
        } else {
            digest
        };
        let dest = self.root.join(&id);
        if exists(&dest, true)? {
            self.load(&id)?;
            return Ok(id);
        }
        let tmp = tempfile::tempdir_in(&self.root)?;
        let stage = tmp.path().join("snapshot");
        fs::create_dir(&stage)?;
        for (name, data) in FILES.into_iter().zip(files) {
            if let Some(data) = data {
                fs::write(stage.join(name), data)?;
            }
        }
        fs::write(stage.join("manifest.bin"), bytes)?;
        fs::rename(stage, dest)?;
        Ok(id)
    }

    fn read_manifest(&self, id: &str) -> Result<Manifest> {
        ensure!(valid_id(id), "invalid version ID");
        let dir = self.root.join(id);
        let path = dir.join("manifest.bin");
        ensure!(
            exists(&dir, true)? && exists(&path, false)?,
            "missing version"
        );
        let bytes = fs::read(path)?;
        ensure!(
            hash(&bytes) == id.strip_prefix("d-").unwrap_or(id),
            "manifest checksum mismatch"
        );
        let manifest: Manifest = serde_json::from_slice(&bytes)?;
        ensure!(
            manifest.derived.is_some() == id.starts_with("d-")
                && !(manifest.generated && manifest.derived.is_some()),
            "invalid version provenance"
        );
        Ok(manifest)
    }

    fn manifest(&self, id: &str) -> Result<Manifest> {
        let manifest = self.read_manifest(id)?;
        ensure!(
            manifest.location == self.location
                && manifest.source == self.source
                && manifest.dimensions == self.dimensions,
            "version belongs to another source or output"
        );
        Ok(manifest)
    }

    fn checked_bytes(&self, id: &str) -> Result<(Manifest, Files)> {
        let manifest = self.manifest(id)?;
        let dir = self.root.join(id);
        let mut files = Files::default();
        for (i, name) in FILES.iter().enumerate() {
            let path = dir.join(name);
            if exists(&path, false)? {
                files[i] = Some(fs::read(path)?);
            }
            ensure!(
                files[i].as_deref().map(hash) == manifest.hashes[i],
                "checksum mismatch: {name}"
            );
        }
        ensure!(files[4].is_some(), "missing effective mask");
        Ok((manifest, files))
    }

    fn load(&self, id: &str) -> Result<(Manifest, Files)> {
        let (manifest, files) = self.checked_bytes(id)?;
        self.validate(&files)?;
        Ok((manifest, files))
    }
}

pub fn snapshot(media: &MediaFile, output: &Path) -> Result<String> {
    let store = Store::open(media, output, true)?;
    let files = store.capture(Some(media))?;
    ensure!(files[0].is_some(), "missing output");
    store.save(&files, false)
}

pub(crate) fn generated(media: &MediaFile, output: &Path) -> Result<String> {
    let store = Store::open(media, output, true)?;
    let files = store.capture(Some(media))?;
    ensure!(files[0].is_some(), "missing output");
    store.save(&files, true)
}

/// Bind QA to the mask that actually produced these bytes, not later edits.
/// Don't infer a match from manual snapshots or ambiguous identical outputs.
pub(crate) fn matched_version(media: &MediaFile, output: &Path) -> Result<Option<String>> {
    let store = Store::open(media, output, false)?;
    if !exists(&store.root, true)? || !output.is_file() {
        return Ok(None);
    }
    let digest = hash(&fs::read(output)?);
    let mut matched = None;
    let mut mask_hash = None;
    for item in fs::read_dir(&store.root)? {
        let id = item?.file_name().to_string_lossy().into_owned();
        if !valid_id(&id) {
            continue;
        }
        // A damaged manifest could conceal a second, incompatible mask.
        // Intact histories for prior source contents are merely unrelated.
        let m = store.read_manifest(&id)?;
        if m.location != store.location
            || m.source != store.source
            || m.dimensions != store.dimensions
            || !m.verified_mask()
            || m.hashes[0].as_ref() != Some(&digest)
        {
            continue;
        }
        if matched.is_some() && mask_hash != m.hashes[4] {
            return Ok(None);
        }
        mask_hash = m.hashes[4].clone();
        // Directory enumeration order is not stable. Identical runs with the
        // same mask must resolve consistently, including after a reconnect.
        matched = matched.max(Some((m.created_at, id)));
    }
    Ok(matched.map(|(_, id)| id))
}

/// Recheck the immutable payload even on a cache hit, without decoding images.
/// A manual backup may pair the wrong mask with its output; never approve it.
pub(crate) fn review_mask_hash(media: &MediaFile, output: &Path, id: &str) -> Result<String> {
    let (m, _) = Store::open(media, output, false)?.checked_bytes(id)?;
    ensure!(
        m.verified_mask() && m.hashes[0].is_some(),
        "expected a generated result or verified derivative"
    );
    m.hashes[4].clone().context("missing effective mask")
}

pub(crate) fn inspection_paths(
    media: &MediaFile,
    output: &Path,
    id: &str,
) -> Result<(PathBuf, PathBuf)> {
    let store = Store::open(media, output, false)?;
    ensure!(
        store.load(id)?.1[0].is_some(),
        "no output in this recovery version"
    );
    let dir = store.root.join(id);
    Ok((dir.join(FILES[0]), dir.join(FILES[4])))
}

pub fn result_path(media: &MediaFile, output: &Path, id: &str) -> Result<PathBuf> {
    let store = Store::open(media, output, false)?;
    ensure!(
        store.load(id)?.1[0].is_some(),
        "no output in this recovery version"
    );
    Ok(store.root.join(id).join(FILES[0]))
}

pub fn mask_path(media: &MediaFile, output: &Path, id: &str) -> Result<PathBuf> {
    let store = Store::open(media, output, false)?;
    store.load(id)?;
    Ok(store.root.join(id).join(FILES[4]))
}

pub fn list(media: &MediaFile, output: &Path) -> Result<Value> {
    let store = Store::open(media, output, false)?;
    let mut versions = Vec::new();
    if exists(&store.root, true)? {
        for entry in fs::read_dir(&store.root)? {
            let id = entry?.file_name().to_string_lossy().into_owned();
            if !valid_id(&id) {
                continue;
            }
            // Validate all payloads on use; listing must not decode every old image.
            let Ok(m) = store.manifest(&id) else { continue };
            versions.push(
                json!({"id": id, "created_at_ms": m.created_at, "has_result": m.hashes[0].is_some(), "generated":m.generated,"derived":m.derived}),
            );
        }
    }
    versions.sort_by_key(|v| std::cmp::Reverse(v["created_at_ms"].as_u64()));
    Ok(json!({"versions": versions}))
}

pub fn restore(media: &MediaFile, output: &Path, id: &str) -> Result<Value> {
    let store = Store::open(media, output, false)?;
    let (_, target) = store.load(id)?;
    let current = store.capture(None)?;
    let mut staged = Vec::new();
    for (i, path) in store.live.iter().enumerate() {
        if current[i] == target[i] {
            continue;
        }
        let tmp = tempfile::tempdir_in(path.parent().unwrap())?;
        if let Some(bytes) = &target[i] {
            fs::write(tmp.path().join("new.bin"), bytes)?;
        }
        staged.push((i, tmp));
    }
    let prior = if staged.is_empty() {
        None
    } else {
        Some(store.save(&current, false)?)
    };
    let mut moved = Vec::new();
    let commit = (|| -> Result<()> {
        for (i, tmp) in &staged {
            let path = &store.live[*i];
            let old = tmp.path().join("old.bin");
            if current[*i].is_some() {
                fs::rename(path, &old)?;
            }
            moved.push((*i, old, false));
            if target[*i].is_some() {
                fs::rename(tmp.path().join("new.bin"), path)?;
                moved.last_mut().unwrap().2 = true;
            }
        }
        Ok(())
    })();
    if let Err(error) = commit {
        let mut failures = Vec::new();
        for (i, old, installed) in moved.into_iter().rev() {
            let path = &store.live[i];
            let rollback = if current[i].is_some() {
                fs::rename(old, path)
            } else if installed {
                fs::remove_file(path)
            } else {
                Ok(())
            };
            if let Err(e) = rollback {
                failures.push(format!("{}: {e}", path.display()));
            }
        }
        if !failures.is_empty() {
            anyhow::bail!(
                "restore failed: {error}; rollback failed: {failures:?}; recovery version: {prior:?}"
            );
        }
        return Err(error.context("restore rolled back"));
    }
    Ok(json!({"id": id, "previous_id": prior, "has_result": target[0].is_some()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(dir: &Path) -> Result<(MediaFile, PathBuf)> {
        let path = dir.join("source.png");
        let output = dir.join("out.png");
        GrayImage::new(8, 8).save(&path)?;
        fs::copy(&path, &output)?;
        let m = MediaFile {
            id: media::id_for_path(&path),
            path,
            relative: "source.png".into(),
            name: "source.png".into(),
            folder: None,
            width: 8,
            height: 8,
            format: "png".into(),
            bytes: 0,
            regions: vec![],
            detected: true,
            mask_path: None,
            overlay_path: None,
            output_path: Some(output.clone()),
            error: None,
            warnings: vec![],
        };
        Ok((m, output))
    }

    #[test]
    fn round_trip_and_recovery() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (mut m, out) = fixture(tmp.path())?;
        let white = GrayImage::from_pixel(8, 8, image::Luma([255]));
        crate::state::save_sidecar(&mut m, Some(&white))?;
        let id = snapshot(&m, &out)?;
        assert_eq!(
            media::decode_image(&mask_path(&m, &out, &id)?)?.to_luma8(),
            GrayImage::new(8, 8)
        );
        white.save(&out)?;
        white.save(media::overlay_path(&m.path))?;
        fs::remove_file(media::mask_path(&m.path))?;
        fs::remove_file(media::sidecar_path(&m.path))?;
        let restored = restore(&m, &out, &id)?;
        assert_eq!(fs::read(&out)?, fs::read(&m.path)?);
        assert!(media::sidecar_path(&m.path).is_file());
        assert!(media::mask_path(&m.path).is_file());
        assert!(!media::overlay_path(&m.path).exists());
        assert_eq!(list(&m, &out)?["versions"].as_array().unwrap().len(), 2);
        restore(&m, &out, restored["previous_id"].as_str().unwrap())?;
        assert_eq!(media::decode_image(&out)?.to_luma8(), white);
        assert!(!media::mask_path(&m.path).exists());
        assert!(media::overlay_path(&m.path).is_file());
        Ok(())
    }

    #[test]
    fn rejects_alias_traversal_wrong_dimensions_and_corruption() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (m, out) = fixture(tmp.path())?;
        let id = snapshot(&m, &out)?;
        assert!(restore(&m, &m.path, &id).is_err());
        assert!(mask_path(&m, &out, "../bad").is_err());
        let result = result_path(&m, &out, &id)?;
        GrayImage::new(2, 2).save(&out)?;
        assert!(snapshot(&m, &out).is_err());
        fs::copy(&m.path, &out)?;
        fs::write(result, b"changed")?;
        assert!(restore(&m, &out, &id).is_err());
        assert_eq!(fs::read(&out)?, fs::read(&m.path)?);
        Ok(())
    }
}
