use std::collections::{BTreeMap, HashSet};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Engine, MediaFile, audit::Ledger, engine::output_entry_exists, media};

#[cfg(test)]
mod tests;

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Approval {
    media_id: String,
    preview_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    media_ids: Vec<String>,
    #[serde(default = "yes")]
    detect: bool,
    #[serde(default)]
    generate: bool,
    #[serde(default = "yes")]
    audit: bool,
    #[serde(default)]
    approvals: Vec<Approval>,
}

pub(super) fn schema() -> Value {
    let mut schema = super::schema(
        json!({
            "media_ids":{"type":"array","minItems":1,"maxItems":64,"uniqueItems":true,
                "items":{"type":"string","minLength":1}},
            "detect":{"type":"boolean","default":true,"description":"Detect fresh pages only; prior sidecars and edits are preserved."},
            "generate":{"type":"boolean","default":false,"description":"Explicitly opt in for previously previewed, approved pages only."},
            "audit":{"type":"boolean","default":true,"description":"Run or reuse math-only QA in the existing local review ledger; never approve."},
            "approvals":{"type":"array","maxItems":64,"items":{
                "type":"object","additionalProperties":false,"required":["media_id","preview_id"],
                "properties":{"media_id":{"type":"string","minLength":1},
                    "preview_id":{"type":"string","pattern":"^[0-9a-f]{64}$"}}}}
        }),
        &["media_ids"],
    );
    schema["additionalProperties"] = json!(false);
    schema
}

impl Request {
    fn validate(&self) -> Result<()> {
        let ids: HashSet<_> = self.media_ids.iter().collect();
        ensure!(
            (1..=64).contains(&self.media_ids.len())
                && ids.len() == self.media_ids.len()
                && self.media_ids.iter().all(|id| !id.trim().is_empty()),
            "media_ids must contain 1..64 distinct nonblank explicit IDs"
        );
        ensure!(
            self.approvals.len() <= 64,
            "at most 64 approvals are allowed"
        );
        let mut approved = HashSet::new();
        for approval in &self.approvals {
            ensure!(
                ids.contains(&approval.media_id) && approved.insert(&approval.media_id),
                "approvals must contain distinct IDs from media_ids"
            );
            ensure!(
                approval.preview_id.len() == 64
                    && approval
                        .preview_id
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "approval preview_id must be copied from a previous batch preview"
            );
        }
        ensure!(
            self.generate == !self.approvals.is_empty(),
            "generate:true requires explicit approvals; omit approvals when generate is false"
        );
        Ok(())
    }
}

fn existing(engine: &Engine, entry: &MediaFile) -> Result<Option<std::path::PathBuf>> {
    let output = crate::audit::destination(engine, entry)?;
    Ok(output_entry_exists(&output)?.then_some(output))
}

async fn one(engine: &Engine, id: &str, request: &Request) -> Result<Value> {
    let mut entry = engine.get_media(id)?;
    if let Some(output) = existing(engine, &entry)? {
        return Ok(json!({"status":"skipped_existing","output_path":output}));
    }
    let persisted_before = media::sidecar_path(&entry.path).is_file();
    let fresh = !persisted_before && !entry.detected && entry.regions.is_empty();
    if fresh && request.detect {
        entry = engine.detect_fresh(id).await?;
    }
    let enabled = entry.regions.iter().filter(|r| r.enabled).count();
    let mut row = json!({"region_count":entry.regions.len(),"enabled_count":enabled,
        "detection":if fresh && request.detect {"fresh"} else {"preserved"}});
    if !entry.warnings.is_empty() {
        row["warnings"] = json!(entry.warnings);
    }
    if enabled == 0 {
        let zero = entry.detected && entry.regions.is_empty();
        row["status"] = json!(if zero { "zero_hits" } else { "blocked" });
        row["reason"] = json!(if zero {
            "no_detections"
        } else if fresh {
            "detection_required"
        } else {
            "no_enabled_regions"
        });
        return Ok(row);
    }
    let preview = engine.scoped_preview(id)?;
    let blocked = !preview["mask_check"]["blocked_at"].is_null();
    let empty = preview["mask_pixels"] == 0;
    row["preview"] = preview;
    if blocked || empty || row["preview"]["window_count"] == 0 {
        row["status"] = json!("blocked");
        row["reason"] = if blocked {
            row["preview"]["mask_check"]["reason"].clone()
        } else if empty {
            json!("empty_effective_mask")
        } else {
            json!("no_windows")
        };
        return Ok(row);
    }
    let approval = request.approvals.iter().find(|a| a.media_id == id);
    if !request.generate || approval.is_none() || !persisted_before {
        row["status"] = json!("needs_approval");
        row["reason"] = json!(if !persisted_before {
            "fresh_detection_requires_separate_call"
        } else {
            "explicit_preview_approval_required"
        });
        return Ok(row);
    }
    let approval = approval.context("missing approval")?;
    if row["preview"]["preview_id"] != approval.preview_id {
        row["status"] = json!("blocked");
        row["reason"] = json!("stale_preview_approval");
        return Ok(row);
    }
    if let Err(error) = crate::engine::require_local_batch_backend(&engine.config()) {
        row["status"] = json!("blocked");
        row["reason"] = json!("external_backend_disabled");
        row["error"] = json!(format!("{error:#}"));
        return Ok(row);
    }
    let report = engine.inpaint_new(id, &approval.preview_id).await?;
    row.as_object_mut().unwrap().remove("preview");
    row["status"] = json!("generated");
    row["output_path"] = json!(report.output_path);
    row["version_id"] = json!(report.version_id);
    row["backend"] = json!(report.backend);
    row["onnx_provider"] = json!(report.onnx_provider);
    row["retried_windows"] = json!(report.retried_windows);
    row["selected_retries"] = json!(report.selected_retries);
    row["texture_windows"] = json!(report.texture_windows);
    if !report.warnings.is_empty() {
        row["warnings"] = json!([entry.warnings, report.warnings].concat());
    }
    Ok(row)
}

pub(super) async fn run(engine: &Engine, args: Value) -> Result<Value> {
    let request: Request =
        serde_json::from_value(args).context("invalid scoped batch arguments")?;
    request.validate()?;
    let mut rows = Vec::with_capacity(request.media_ids.len());
    let mut outputs = Vec::new();
    for id in &request.media_ids {
        let mut row = match one(engine, id, &request).await {
            Ok(row) => row,
            Err(error) => {
                // A concurrent writer owns any output that appeared during this call.
                match engine
                    .get_media(id)
                    .and_then(|entry| existing(engine, &entry))
                {
                    Ok(Some(output)) => json!({"status":"skipped_existing","output_path":output,
                        "reason":"output_appeared_during_batch"}),
                    _ => json!({"status":"failed","error":format!("{error:#}")}),
                }
            }
        };
        row["media_id"] = json!(id);
        if matches!(
            row["status"].as_str(),
            Some("generated" | "skipped_existing")
        ) {
            outputs.push(id.clone());
        }
        rows.push(row);
    }
    if request.audit && !outputs.is_empty() {
        let result = match Ledger::open(Vec::new()) {
            Ok(ledger) => ledger.audit(engine, &outputs, "run", false).await,
            Err(error) => Err(error),
        };
        match result {
            Ok(audit) => {
                for evidence in audit["rows"].as_array().context("missing audit rows")? {
                    if let Some(row) = rows
                        .iter_mut()
                        .find(|r| r["media_id"] == evidence["media_id"])
                    {
                        row["audit"] = evidence.clone();
                    }
                }
            }
            Err(error) => {
                let evidence = json!({"status":"error","error":format!("{error:#}")});
                for row in &mut rows {
                    if outputs.iter().any(|id| row["media_id"] == *id) {
                        row["audit"] = evidence.clone();
                    }
                }
            }
        }
    }
    let mut counts = BTreeMap::<String, usize>::new();
    let mut exceptions = Vec::new();
    for row in &rows {
        let status = row["status"].as_str().context("missing batch status")?;
        *counts.entry(status.to_owned()).or_default() += 1;
        let complete = matches!(status, "generated" | "skipped_existing");
        if !complete || (request.audit && row["audit"]["status"] != "passed") {
            let mut exception = json!({"media_id":row["media_id"],"status":status});
            for field in ["reason", "error"] {
                if !row[field].is_null() {
                    exception[field] = row[field].clone();
                }
            }
            if !row["audit"].is_null() {
                exception["audit_status"] = row["audit"]["status"].clone();
                for field in ["error", "reason"] {
                    if !row["audit"][field].is_null() {
                        exception[format!("audit_{field}")] = row["audit"][field].clone();
                    }
                }
            }
            exceptions.push(exception);
        }
    }
    let all_passed = request.audit && rows.iter().all(|row| row["audit"]["status"] == "passed");
    Ok(
        json!({"total":rows.len(),"counts":counts,"rows":rows,"exceptions":exceptions,
        "all_passed":all_passed,"audit_profile":"math_only","generation_opt_in":request.generate}),
    )
}
