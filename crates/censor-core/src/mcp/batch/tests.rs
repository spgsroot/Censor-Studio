use super::*;
use crate::{
    NewRegion, RegionPatch,
    mcp::call_tool,
    types::{AppConfig, BBox},
};
use image::{GrayImage, Luma};

fn config() -> AppConfig {
    let mut config = AppConfig::default();
    config.qwen.backend = "fill".into();
    config.detection.use_model = false;
    config.detection.detect_mosaic = false;
    config
}

fn strip(path: &std::path::Path) -> Result<()> {
    GrayImage::from_fn(160, 96, |x, y| {
        Luma([
            if (16..144).contains(&x)
                && ((36..42).contains(&y) || (48..54).contains(&y) || (60..66).contains(&y))
            {
                0
            } else {
                190
            },
        ])
    })
    .save(path)?;
    Ok(())
}

fn row<'a>(result: &'a Value, id: &str) -> &'a Value {
    result["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["media_id"] == id)
        .unwrap()
}

fn approval(id: &str, preview: &Value) -> Value {
    json!({"media_ids":[id],"generate":true,"audit":false,
        "approvals":[{"media_id":id,"preview_id":preview["preview"]["preview_id"]}]})
}

#[tokio::test]
async fn scoped_batch_rejects_unbounded_or_implicit_generation_before_writes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("untouched.png");
    strip(&source)?;
    let engine = Engine::with_config(config());
    let id = engine.add_paths(std::slice::from_ref(&source))?.media[0]
        .id
        .clone();
    let mut invalid = vec![
        json!({}),
        json!({"media_ids":[]}),
        json!({"media_ids":[" "]}),
        json!({"media_ids":[id,id]}),
        json!({"media_ids":null}),
        json!({"media_ids":[id],"generate":true}),
        json!({"media_ids":[id],"generate":"true"}),
        json!({"media_ids":[id],"detect":null}),
        json!({"media_ids":[id],"extra":true}),
        json!({"media_ids":[id],"generate":true,"approvals":[{"media_id":"not-scoped","preview_id":"0".repeat(64)}]}),
        json!({"media_ids":[id],"approvals":[{"media_id":id,"preview_id":"0".repeat(64)}]}),
    ];
    invalid.push(json!({"media_ids":(0..65).map(|i|format!("id-{i}")).collect::<Vec<_>>()}));
    for args in invalid {
        assert!(
            call_tool(&engine, "detect_and_inpaint", args)
                .await
                .is_err()
        );
    }
    assert!(!media::sidecar_path(&source).exists());
    assert!(!dir.path().join("untouched_decensored.png").exists());
    Ok(())
}

#[tokio::test]
async fn scoped_batch_preserves_edits_scopes_failures_and_resumes_without_generation() -> Result<()>
{
    let dir = tempfile::tempdir()?;
    let engine = Engine::with_config(config());
    let edited = dir.path().join("edited.png");
    let blocked = dir.path().join("blocked.png");
    let existing_source = dir.path().join("existing.png");
    let blank = dir.path().join("blank.png");
    let unrelated = dir.path().join("unrelated.png");
    let broken = dir.path().join("broken.png");
    for source in [&edited, &blocked, &existing_source, &unrelated, &broken] {
        strip(source)?;
    }
    GrayImage::from_pixel(160, 96, Luma([190])).save(&blank)?;
    let scanned = engine.add_paths(&[dir.path().to_path_buf()])?;
    let id = |path: &std::path::Path| {
        scanned
            .media
            .iter()
            .find(|m| m.path == path)
            .unwrap()
            .id
            .clone()
    };
    let edited_id = id(&edited);
    let blocked_id = id(&blocked);
    let existing_id = id(&existing_source);
    let blank_id = id(&blank);
    let broken_id = id(&broken);
    let region = engine.add_region(
        &edited_id,
        NewRegion {
            bbox: BBox {
                x: 16,
                y: 36,
                width: 128,
                height: 6,
            },
            prompt: Some("preserve this edit".into()),
            ..Default::default()
        },
    )?;
    engine.add_region(
        &blocked_id,
        NewRegion {
            bbox: BBox {
                x: 16,
                y: 32,
                width: 128,
                height: 26,
            },
            ..Default::default()
        },
    )?;
    let saved_sidecar = std::fs::read(media::sidecar_path(&edited))?;
    let existing_output = dir.path().join("existing_decensored.png");
    GrayImage::from_pixel(160, 96, Luma([77])).save(&existing_output)?;
    let existing_bytes = std::fs::read(&existing_output)?;
    std::fs::remove_file(&broken)?;
    let event_count = engine.list_events(None, Some(1000)).len();
    let result = call_tool(
        &engine,
        "detect_and_inpaint",
        json!({
            "media_ids":[edited_id,blocked_id,existing_id,blank_id,broken_id,"unknown-id"]
        }),
    )
    .await?;
    assert_eq!(row(&result, &edited_id)["status"], "needs_approval");
    assert_eq!(row(&result, &blocked_id)["status"], "blocked");
    assert_eq!(row(&result, &existing_id)["status"], "skipped_existing");
    assert_eq!(row(&result, &existing_id)["audit"]["status"], "unmatched");
    assert_eq!(row(&result, &blank_id)["status"], "zero_hits");
    assert_eq!(row(&result, &broken_id)["status"], "failed");
    assert_eq!(row(&result, "unknown-id")["status"], "failed");
    assert_eq!(std::fs::read(media::sidecar_path(&edited))?, saved_sidecar);
    assert_eq!(
        engine.get_regions(&edited_id)?[0].prompt.as_deref(),
        Some("preserve this edit")
    );
    assert_eq!(std::fs::read(&existing_output)?, existing_bytes);
    assert!(!media::sidecar_path(&unrelated).exists());
    assert!(!dir.path().join("edited_decensored.png").exists());
    assert_eq!(engine.list_events(None, Some(1000)).len(), event_count);
    assert_eq!(result["all_passed"], false);
    assert!(
        result["exceptions"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e.get("preview").is_none())
    );

    let old_approval = approval(&edited_id, row(&result, &edited_id));
    engine.update_region(
        &edited_id,
        &region.id,
        RegionPatch {
            prompt: Some("changed prompt".into()),
            ..Default::default()
        },
    )?;
    let stale = call_tool(&engine, "detect_and_inpaint", old_approval).await?;
    assert_eq!(row(&stale, &edited_id)["reason"], "stale_preview_approval");
    assert!(!dir.path().join("edited_decensored.png").exists());
    let preview = call_tool(
        &engine,
        "detect_and_inpaint",
        json!({"media_ids":[edited_id],"audit":false}),
    )
    .await?;
    let current_sidecar = std::fs::read(media::sidecar_path(&edited))?;
    let generated = call_tool(
        &engine,
        "detect_and_inpaint",
        approval(&edited_id, row(&preview, &edited_id)),
    )
    .await?;
    assert_eq!(row(&generated, &edited_id)["status"], "generated");
    assert_eq!(generated["all_passed"], false);
    assert_eq!(
        std::fs::read(media::sidecar_path(&edited))?,
        current_sidecar
    );
    let output = dir.path().join("edited_decensored.png");
    let original = media::decode_image(&edited)?.into_rgb8();
    let result_image = media::decode_image(&output)?.into_rgb8();
    let mask = engine.effective_mask(&edited_id)?;
    assert_ne!(original[(40, 38)], result_image[(40, 38)]);
    for (x, y, pixel) in original.enumerate_pixels() {
        if mask[(x, y)][0] == 0 {
            assert_eq!(*pixel, result_image[(x, y)]);
        }
    }
    let saved_output = std::fs::read(&output)?;
    let blank_sidecar = std::fs::read(media::sidecar_path(&blank))?;
    let mut resumed_config = config();
    resumed_config.detection.enabled = false;
    let resumed = Engine::with_config(resumed_config);
    resumed.add_paths(&[edited.clone(), blank.clone()])?;
    let resumed_result = call_tool(
        &resumed,
        "detect_and_inpaint",
        json!({"media_ids":[edited_id,blank_id],"audit":false}),
    )
    .await?;
    assert_eq!(
        row(&resumed_result, &edited_id)["status"],
        "skipped_existing"
    );
    assert_eq!(row(&resumed_result, &blank_id)["status"], "zero_hits");
    assert_eq!(std::fs::read(&output)?, saved_output);
    assert_eq!(std::fs::read(media::sidecar_path(&blank))?, blank_sidecar);
    Ok(())
}

#[tokio::test]
async fn scoped_batch_requires_two_phases_and_blocks_external_backends() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("fresh.png");
    strip(&source)?;
    let engine = Engine::with_config(config());
    let id = engine.add_paths(std::slice::from_ref(&source))?.media[0]
        .id
        .clone();
    let first = call_tool(
        &engine,
        "detect_and_inpaint",
        json!({"media_ids":[id],"generate":true,"audit":false,
        "approvals":[{"media_id":id,"preview_id":"0".repeat(64)}]}),
    )
    .await?;
    assert_eq!(row(&first, &id)["status"], "needs_approval");
    assert_eq!(
        row(&first, &id)["reason"],
        "fresh_detection_requires_separate_call"
    );
    assert!(!dir.path().join("fresh_decensored.png").exists());

    let mut external_config = config();
    external_config.qwen.backend = "command".into();
    external_config.qwen.command = "must-not-be-executed".into();
    let external = Engine::with_config(external_config);
    external.add_paths(std::slice::from_ref(&source))?;
    let preview = call_tool(
        &external,
        "detect_and_inpaint",
        json!({"media_ids":[id],"audit":false}),
    )
    .await?;
    let result = call_tool(
        &external,
        "detect_and_inpaint",
        approval(&id, row(&preview, &id)),
    )
    .await?;
    assert_eq!(row(&result, &id)["status"], "blocked");
    assert_eq!(row(&result, &id)["reason"], "external_backend_disabled");
    assert!(!dir.path().join("fresh_decensored.png").exists());
    assert!(external.list_hook_results(None).is_empty());
    Ok(())
}
