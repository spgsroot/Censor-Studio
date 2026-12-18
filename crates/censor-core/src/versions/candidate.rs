//! Derive an immutable result from verified history, never from live annotations.
use super::{Store, exists, hash};
use crate::{BBox, MediaFile, retouch};
use anyhow::{Context, Result, bail, ensure};
use image::{
    ColorType, DynamicImage, ImageFormat, RgbImage,
    codecs::{png::PngDecoder, webp::WebPDecoder},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Cursor, Read},
    path::{Path, PathBuf},
};

pub(crate) enum Edit {
    Import(PathBuf),
    Sharpen {
        bbox: BBox,
        radius: f32,
        amount: f32,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    Import {
        input_sha256: String,
    },
    Sharpen {
        bbox: BBox,
        radius: f32,
        amount: f32,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Derivation {
    base_version_id: String,
    edit: Operation,
    changed_pixels: u64,
    changed_bbox: BBox,
}

fn opaque(image: DynamicImage) -> Result<RgbImage> {
    match image.color() {
        ColorType::Rgb8 | ColorType::L8 => (),
        ColorType::Rgba8 | ColorType::La8 => ensure!(
            image
                .as_bytes()
                .chunks_exact(image.color().channel_count() as usize)
                .all(|p| p.last() == Some(&255)),
            "transparent images are not supported for candidate edits"
        ),
        _ => bail!("candidate edits require 8-bit images"),
    }
    Ok(image.into_rgb8())
}

fn decode(bytes: &[u8], size: (u32, u32)) -> Result<RgbImage> {
    let input = Cursor::new(bytes);
    let image = match image::guess_format(bytes)? {
        ImageFormat::Png => {
            let decoder = PngDecoder::new(input)?;
            ensure!(!decoder.is_apng()?, "animated PNG not supported");
            decode_sized(decoder, size)?
        }
        ImageFormat::WebP => {
            let decoder = WebPDecoder::new(input)?;
            ensure!(!decoder.has_animation(), "animated WebP not supported");
            decode_sized(decoder, size)?
        }
        _ => bail!("expected a static PNG or WebP"),
    };
    opaque(image)
}

fn decode_sized(decoder: impl image::ImageDecoder, size: (u32, u32)) -> Result<DynamicImage> {
    ensure!(
        decoder.dimensions() == size,
        "candidate dimensions do not match"
    );
    Ok(DynamicImage::from_decoder(decoder)?)
}

fn read_candidate(path: &Path) -> Result<Vec<u8>> {
    const MAX_BYTES: u64 = 128 * 1024 * 1024;
    ensure!(
        path.is_absolute() && exists(path, false)?,
        "expected an absolute path to a regular file"
    );
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_BYTES,
        "expected a regular file up to 128 MiB"
    );
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        ensure!(
            metadata.file_attributes() & 0x400 == 0,
            "unexpected reparse point"
        );
    }
    let mut bytes = vec![];
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_BYTES, "candidate exceeds 128 MiB");
    Ok(bytes)
}

pub(crate) struct Prepared {
    source: String,
    location: String,
    files: super::Files,
    derived: Derivation,
}

pub(crate) fn prepare(
    media: &MediaFile,
    output: &Path,
    base_id: &str,
    edit: Edit,
) -> Result<Prepared> {
    let store = Store::open(media, output, false)?;
    let (parent, mut files) = store.load(base_id)?;
    ensure!(
        parent.verified_mask(),
        "manual backups are not verified edit bases"
    );
    let format = ImageFormat::from_path(output)?;
    ensure!(
        matches!(format, ImageFormat::Png | ImageFormat::WebP),
        "use a PNG or WebP output history; JPEG cannot preserve outside pixels"
    );
    let base = decode(
        files[0].as_deref().context("missing base result")?,
        store.dimensions,
    )?;
    let mask = image::load_from_memory(files[4].as_deref().context("missing effective mask")?)?
        .into_luma8();
    ensure!(
        mask.as_raw().iter().any(|&v| v != 0),
        "empty effective mask"
    );
    let (edited, operation) = match edit {
        Edit::Import(path) => {
            let bytes = read_candidate(&path)?;
            (
                decode(&bytes, store.dimensions)?,
                Operation::Import {
                    input_sha256: hash(&bytes),
                },
            )
        }
        Edit::Sharpen {
            bbox,
            radius,
            amount,
        } => (
            retouch::sharpen(&base, &mask, bbox, radius, amount)?,
            Operation::Sharpen {
                bbox,
                radius,
                amount,
            },
        ),
    };
    let bytes = fs::read(&media.path)?;
    ensure!(hash(&bytes) == store.source, "source changed during edit");
    let original = opaque(image::load_from_memory(&bytes)?)?;
    ensure!(
        original.dimensions() == store.dimensions,
        "source dimensions changed"
    );
    let (mut x0, mut y0) = store.dimensions;
    let (mut x1, mut y1, mut changed) = (0, 0, 0u64);
    for (x, y, p) in edited.enumerate_pixels() {
        let old = base[(x, y)];
        if mask[(x, y)][0] == 0 {
            // No tolerance, including for previously damaged pixels or a 1-LSB edit.
            ensure!(
                *p == old && *p == original[(x, y)],
                "change outside verified mask at ({x},{y}); candidate not saved"
            );
        } else if *p != old {
            changed += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    ensure!(changed != 0, "no changed pixels inside the mask");
    drop(original);
    drop(base);
    let derived = Derivation {
        base_version_id: base_id.to_owned(),
        edit: operation,
        changed_pixels: changed,
        changed_bbox: BBox {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        },
    };
    // Restore copies bytes directly. Re-encode losslessly for the live extension,
    // strip external metadata, and check the actual decoded payload before publish.
    let mut result = Vec::new();
    edited.write_to(&mut Cursor::new(&mut result), format)?;
    ensure!(
        decode(&result, store.dimensions)? == edited,
        "lossless encoding failed"
    );
    files[0] = Some(result);
    Ok(Prepared {
        source: store.source,
        location: store.location,
        files,
        derived,
    })
}

impl Prepared {
    // Only revalidation and atomic publication need the engine commit lock.
    pub(crate) fn commit(self, media: &MediaFile, output: &Path) -> Result<Value> {
        let store = Store::open(media, output, false)?;
        ensure!(
            store.location == self.location && store.source == self.source,
            "source or output changed before publication"
        );
        store.checked_bytes(&self.derived.base_version_id)?;
        let result = self.files[0].as_deref().context("missing candidate")?;
        if exists(output, false)? {
            ensure!(
                fs::read(output)? != result,
                "identical result already live; refusing to rebind its QA"
            );
        }
        // Avoid ambiguity after a later restore, even if this output isn't live yet.
        let digest = hash(result);
        for entry in fs::read_dir(&store.root)? {
            let id = entry?.file_name().to_string_lossy().into_owned();
            if !super::valid_id(&id) {
                continue;
            }
            let manifest = store.read_manifest(&id)?;
            if manifest.verified_mask()
                && manifest.source == store.source
                && manifest.location == store.location
            {
                ensure!(
                    manifest.hashes[0].as_ref() != Some(&digest),
                    "identical verified result already archived as {id}; compare that version instead"
                );
            }
        }
        let mut response = json!({"derived":self.derived,"live_changed":false,"annotations_changed":false,"outside_different_pixels":0});
        response["version_id"] = json!(store.publish(&self.files, false, Some(self.derived))?);
        Ok(response)
    }
}
