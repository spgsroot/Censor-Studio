use super::*;
use crate::versions::Edit;
use image::{Rgb, RgbImage};

#[tokio::test]
async fn report_is_compact_read_only_and_distinguishes_exceptions() -> Result<()> {
    let s = Sample::new()?;
    let pending = s.audit("report").await?;
    assert!(!s.ledger.root.exists());
    assert_eq!(pending["ready_to_report"], false);
    let a = s.audit("run").await?;
    s.decide(&a, "defective", true)?;
    let report = s.audit("report").await?;
    assert_eq!(report["ready_to_report"], true);
    assert_eq!(report["all_passed"], false);
    assert_eq!(report["cached"], 1);
    assert_eq!(report["inspected"], 0);
    let row = &report["rows"][0];
    assert_eq!(row["output_path"], json!(s.output));
    assert_eq!(row["status"], "defective");
    assert_eq!(row["review"]["note"], "checked source against preview");
    assert!(row.get("report").is_none() && row.get("review_id").is_none());
    Ok(())
}

#[tokio::test]
async fn derived_versions_preserve_mask_and_live_approval_until_explicit_restore() -> Result<()> {
    let s = Sample::new()?;
    let old = s.audit("run").await?;
    s.decide(&old, "passed", true)?;
    // Change the live annotations after the base was generated.
    s.engine.add_region(
        &s.id,
        NewRegion {
            bbox: BBox {
                x: 4,
                y: 4,
                width: 7,
                height: 7,
            },
            ..Default::default()
        },
    )?;
    let sidecar = media::sidecar_path(&s.source);
    let annotations = fs::read(&sidecar)?;
    let output = fs::read(&s.output)?;
    let path = s.source.with_file_name("edited.webp");
    let mut image = RgbImage::from_pixel(80, 80, Rgb([180; 3]));
    image.put_pixel(30, 30, Rgb([0; 3]));
    image.put_pixel(31, 30, Rgb([173; 3]));
    image.save(&path)?;
    let imp = s
        .engine
        .derive_result(&s.id, &s.version, Edit::Import(path))?;
    assert_eq!(imp["derived"]["changed_pixels"], 2);
    assert_eq!(
        imp["derived"]["changed_bbox"],
        json!({"x":30,"y":30,"width":2,"height":1})
    );
    let imported = imp["version_id"].as_str().unwrap();
    let duplicate = s
        .engine
        .derive_result(
            &s.id,
            &s.version,
            Edit::Import(s.source.with_file_name("edited.webp")),
        )
        .unwrap_err();
    assert!(duplicate.to_string().contains(imported));
    let sharper = s.engine.derive_result(
        &s.id,
        imported,
        Edit::Sharpen {
            bbox: BBox {
                x: 31,
                y: 30,
                width: 1,
                height: 1,
            },
            radius: 1.0,
            amount: 0.8,
        },
    )?;
    let id = sharper["version_id"].as_str().unwrap();
    assert_eq!(sharper["derived"]["changed_pixels"], 1);
    assert_eq!(sharper["derived"]["base_version_id"], imported);
    let entry = s.engine.get_media(&s.id)?;
    let base = versions::result_path(&entry, &s.output, &s.version)?;
    let candidate = versions::result_path(&entry, &s.output, id)?;
    for slot in ["sidecar.bin", "raw.bin", "overlay.bin", "effective.bin"] {
        assert_eq!(
            fs::read(base.with_file_name(slot)).ok(),
            fs::read(candidate.with_file_name(slot)).ok()
        );
    }
    let saved = media::decode_image(&candidate)?.into_rgb8();
    assert!(saved[(31, 30)][0] > image[(31, 30)][0]);
    assert_eq!(fs::read(&sidecar)?, annotations);
    assert_eq!(fs::read(&s.output)?, output);
    assert_eq!(s.audit("report").await?["all_passed"], true);
    let rank = s
        .ledger
        .rank(
            &s.engine,
            &s.id,
            &[s.version.clone(), imported.into(), id.into()],
        )
        .await?;
    assert_eq!(rank["same_mask"], true);
    assert_eq!(rank["ranked"].as_array().unwrap().len(), 3);
    let restore = s.engine.restore_result(&s.id, id)?;
    let report = s.audit("report").await?;
    assert_eq!(report["rows"][0]["version_id"], id);
    assert_eq!(report["counts"]["needs_review"], 1);
    assert_eq!(s.engine.get_regions(&s.id)?.len(), 1);
    s.engine
        .restore_result(&s.id, restore["previous_id"].as_str().unwrap())?;
    assert_eq!(fs::read(&sidecar)?, annotations);
    assert_eq!(fs::read(&s.output)?, output);
    Ok(())
}

#[test]
fn import_refuses_one_bit_outside_either_reference_and_unverified_history() -> Result<()> {
    let s = Sample::new()?;
    let path = s.source.with_file_name("edit.png");
    let apply = |id: &str| {
        s.engine
            .derive_result(&s.id, id, Edit::Import(path.clone()))
    };
    let mut image = RgbImage::from_pixel(80, 80, Rgb([180; 3]));
    image.save(&path)?;
    assert!(apply(&s.version).is_err());
    image[(24, 24)][2] += 1;
    image[(3, 2)][0] += 1;
    image.save(&path)?;
    assert!(apply(&s.version).unwrap_err().to_string().contains("(3,2)"));
    let entry = s.engine.get_media(&s.id)?;
    image[(24, 24)][2] -= 1;
    image.save(&s.output)?;
    let inherited = versions::generated(&entry, &s.output)?;
    assert!(apply(&inherited).unwrap_err().to_string().contains("(3,2)"));
    let manual = s.engine.snapshot_result(&s.id)?;
    assert!(apply(&manual).unwrap_err().to_string().contains("manual"));
    for invalid in ["d-../foo", "../bar", "d-d-"] {
        assert!(apply(invalid).is_err());
    }
    image::RgbaImage::new(80, 80).save(&path)?;
    assert!(
        apply(&s.version)
            .unwrap_err()
            .to_string()
            .contains("transparent")
    );
    GrayImage::new(81, 80).save(&path)?;
    assert!(
        apply(&s.version)
            .unwrap_err()
            .to_string()
            .contains("dimensions")
    );
    image.save_with_format(&path, image::ImageFormat::Jpeg)?;
    assert!(apply(&s.version).is_err());
    assert_eq!(
        s.engine.list_results(&s.id)?["versions"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    Ok(())
}
