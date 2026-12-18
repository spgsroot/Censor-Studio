//! Opt-in, local review ledger. Neither a score nor a cache hit is visual approval.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::ErrorKind,
    path::PathBuf,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Engine, MediaFile, media, quality, types::now_secs, versions};

#[cfg(test)]
mod tests;

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Verdict {
    Passed,
    Defective,
    Unverified,
}

#[derive(Serialize, Deserialize)]
struct Review {
    verdict: Verdict,
    note: String,
    visual_checked: bool,
    reviewed_at: u64,
}

#[derive(Serialize, Deserialize)]
struct Record {
    profile: String,
    review_id: String,
    inspected_at: u64,
    report: Value,
    review: Option<Review>,
}

impl Record {
    fn ready(&self) -> bool {
        self.report["complete"] == true
            && self.report["mask_pixels"].as_u64().is_some_and(|n| n > 0)
    }

    fn validate(&self, detectors: &[String]) -> Result<()> {
        let report = &self.report;
        let math = &report["math"];
        ensure!(
            report["mask_pixels"].is_u64()
                && math["outside_changed_pixels"].is_u64()
                && math["outside_different_pixels"].is_u64()
                && math["findings"].is_array()
                && report["complete"].is_boolean()
                && !self.review_id.is_empty(),
            "invalid cached QA report"
        );
        if self.ready() {
            let (selected, _) = quality::audit_selection(detectors);
            ensure!(
                report["selection"]["detectors"] == json!(selected)
                    && selected
                        .iter()
                        .all(|d| report["models"][d]["score"].is_number()
                            && report["models"][d].get("error").is_none()),
                "missing detector evidence"
            );
        }
        if let Some(review) = &self.review {
            ensure!(
                self.ready()
                    && !review.note.trim().is_empty()
                    && review.note.chars().count() <= 1000,
                "incomplete review evidence"
            );
            ensure!(
                review.visual_checked || matches!(review.verdict, Verdict::Unverified),
                "visual review required"
            );
            if matches!(review.verdict, Verdict::Passed) {
                ensure!(
                    math["outside_changed_pixels"].as_u64() == Some(0),
                    "outside changes require investigation"
                );
            }
        }
        Ok(())
    }

    fn status(&self) -> &'static str {
        if !self.ready() {
            return "incomplete";
        }
        match self.review.as_ref().map(|r| &r.verdict) {
            None => "needs_review",
            Some(Verdict::Passed) => "passed",
            Some(Verdict::Defective) => "defective",
            Some(Verdict::Unverified) => "unverified",
        }
    }

    fn view(&self, cached: bool, details: bool) -> Value {
        let mut row = summary(&self.report);
        row["status"] = json!(self.status());
        row["cached"] = json!(cached);
        row["inspected_at"] = json!(self.inspected_at);
        row["review_id"] = json!(self.review_id);
        row["review"] = json!(self.review);
        if details {
            row["report"] = self.report.clone();
        }
        row
    }
}

fn summary(q: &Value) -> Value {
    let math = &q["math"];
    let kinds: BTreeSet<_> = math["findings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|f| f["kind"].as_str())
        .collect();
    let models: BTreeMap<_,_> = q["models"].as_object().into_iter().flatten()
        .map(|(name,m)| (name,json!({"score":m["score"],"findings":m["findings"].as_array().map(Vec::len),"error":m["error"]}))).collect();
    json!({"version_id":q["version_id"],"mask_pixels":q["mask_pixels"],"complete":q["complete"],
        "math_score":math["score"],"kinds":kinds,"detail":math["detail"],
        "outside_changed_pixels":math["outside_changed_pixels"],"outside_different_pixels":math["outside_different_pixels"],
        "selection":q["selection"],"models":models,"model_error":q["model_error"],"warning":q["warning"]})
}

fn validate_ids(ids: &[String], min: usize, max: usize) -> Result<()> {
    ensure!(
        (min..=max).contains(&ids.len())
            && ids.iter().all(|s| !s.trim().is_empty())
            && ids.iter().collect::<BTreeSet<_>>().len() == ids.len(),
        "expected {min}..={max} distinct explicit IDs"
    );
    Ok(())
}

// A server can outlive a settings change. Do not review a stale cached output path.
pub(crate) fn destination(engine: &Engine, entry: &MediaFile) -> Result<PathBuf> {
    let cfg = engine.config().output;
    let output = media::review_path(&entry.path, &cfg);
    ensure!(
        entry.output_path.as_ref().is_none_or(|p| p == &output),
        "output location changed; reimport the source"
    );
    Ok(output)
}

pub(crate) struct Ledger {
    root: PathBuf,
    detectors: Vec<String>,
    profile: String,
}

impl Ledger {
    pub(crate) fn open(mut detectors: Vec<String>) -> Result<Self> {
        detectors.sort();
        detectors.dedup();
        let profile = quality::audit_profile(&detectors)?;
        let root = std::env::var_os("CENSOR_REVIEW_DIR")
            .map(PathBuf::from)
            .or_else(|| dirs::data_local_dir().map(|p| p.join("censor-studio/reviews")))
            .context("no local review directory")?;
        ensure!(root.is_absolute(), "review directory must be absolute");
        Ok(Self {
            root,
            detectors,
            profile,
        })
    }

    // The verified manifest ID commits to source, location, output and mask hashes.
    // Never derive a path from a client-supplied token, filename or review note.
    fn path(&self, version: &str) -> PathBuf {
        let key = versions::hash(format!("{}:{version}", self.profile).as_bytes());
        self.root.join(format!("{key}.json"))
    }

    fn lock(&self, version: &str) -> Result<File> {
        fs::create_dir_all(&self.root)?;
        let file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.path(version).with_extension("lock"))?;
        file.try_lock()
            .context("this review is busy; check status later")?;
        Ok(file)
    }

    fn read(&self, version: &str) -> Result<Option<Record>> {
        let bytes = match fs::read(self.path(version)) {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let record: Record = serde_json::from_slice(&bytes)
            .context("invalid review ledger; retry with mode=refresh")?;
        ensure!(
            record.profile == self.profile
                && record.report["version_id"] == version
                && record.report["mask_source"] == "snapshot"
                && record.report["math"]["score"].is_number(),
            "inconsistent review ledger; retry with mode=refresh"
        );
        record.validate(&self.detectors)?;
        Ok(Some(record))
    }

    fn save(&self, version: &str, record: &Record) -> Result<()> {
        record.validate(&self.detectors)?;
        let mut temp = tempfile::NamedTempFile::new_in(&self.root)?;
        serde_json::to_writer(temp.as_file_mut(), record)?;
        temp.as_file().sync_all()?;
        temp.persist(self.path(version))?;
        Ok(())
    }

    fn confirm(&self, engine: &Engine, id: &str, version: &str) -> Result<()> {
        let entry = engine.get_media(id)?;
        let out = destination(engine, &entry)?;
        ensure!(
            versions::matched_version(&entry, &out)?.as_deref() == Some(version),
            "live output changed or is not uniquely linked to a generated mask"
        );
        versions::review_mask_hash(&entry, &out, version)?;
        ensure!(
            quality::audit_profile(&self.detectors)? == self.profile,
            "QA setup changed; audit again"
        );
        Ok(())
    }

    async fn one(&self, engine: &Engine, id: &str, mode: &str, details: bool) -> Result<Value> {
        let entry = engine.get_media(id)?;
        let out = destination(engine, &entry)?;
        if !out.try_exists()? {
            return Ok(json!({"status":"missing"}));
        }
        let Some(version) = versions::matched_version(&entry, &out)? else {
            return Ok(
                json!({"status":"unmatched","reason":"no unique generated result and mask; inspect manually"}),
            );
        };
        if mode != "refresh" {
            if let Some(record) = self.read(&version)? {
                versions::review_mask_hash(&entry, &out, &version)?;
                return Ok(record.view(true, details));
            }
            if mode == "status" {
                return Ok(json!({"status":"pending","version_id":version}));
            }
        }
        let _lock = self.lock(&version)?;
        // Another process may have finished between the optimistic read and lock.
        if mode == "run"
            && let Some(record) = self.read(&version)?
        {
            self.confirm(engine, id, &version)?;
            return Ok(record.view(true, details));
        }
        if mode == "refresh" {
            // Invalidate before any fallible work. An interrupted refresh must
            // never resurrect a previous approval on the next status query.
            if let Err(e) = fs::remove_file(self.path(&version))
                && e.kind() != ErrorKind::NotFound
            {
                return Err(e.into());
            }
        }
        Ok(self
            .inspect(engine, id, &version, true)
            .await?
            .view(false, details))
    }

    async fn inspect(
        &self,
        engine: &Engine,
        id: &str,
        version: &str,
        live: bool,
    ) -> Result<Record> {
        let report = engine
            .inspect_result(id, Some(version), &self.detectors, false)
            .await?;
        if live {
            self.confirm(engine, id, version)?;
        } else {
            let entry = engine.get_media(id)?;
            versions::review_mask_hash(&entry, &destination(engine, &entry)?, version)?;
            ensure!(
                quality::audit_profile(&self.detectors)? == self.profile,
                "QA setup changed; audit again"
            );
        }
        let record = Record {
            profile: self.profile.clone(),
            review_id: uuid::Uuid::new_v4().to_string(),
            inspected_at: now_secs(),
            report,
            review: None,
        };
        self.save(version, &record)?;
        Ok(record)
    }

    pub(crate) async fn audit(
        &self,
        engine: &Engine,
        ids: &[String],
        mode: &str,
        details: bool,
    ) -> Result<Value> {
        validate_ids(ids, 1, 64)?;
        let report = mode == "report";
        let mode = if report { "status" } else { mode };
        let details = details && !report;
        ensure!(
            matches!(mode, "status" | "run" | "refresh"),
            "unknown audit mode"
        );
        let mut rows = Vec::new();
        let mut counts = BTreeMap::<String, usize>::new();
        let mut inspected = 0;
        let mut cached = 0;
        for id in ids {
            let row = self
                .one(engine, id, mode, details)
                .await
                .unwrap_or_else(|e| json!({"status":"error","error":format!("{e:#}")}));
            rows.push(row);
        }
        // A later row may have spent minutes waiting for a worker. Recheck
        // earlier approvals against the live bytes and the latest decision.
        for (row, id) in rows.iter_mut().zip(ids) {
            if row["status"] == "passed" {
                let current = || -> Result<()> {
                    let v = row["version_id"].as_str().context("missing version")?;
                    self.confirm(engine, id, v)?;
                    let record = self.read(v)?.context("review invalidated")?;
                    ensure!(
                        record.status() == "passed" && row["review_id"] == record.review_id,
                        "review changed during audit"
                    );
                    Ok(())
                };
                if let Err(e) = current() {
                    *row = json!({"status":"error","error":format!("{e:#}")});
                }
            }
            if report {
                // Keep evidence and exceptions, not full QA payloads or write tokens.
                let entry = engine.get_media(id).ok();
                let path = entry.as_ref().and_then(|m| destination(engine, m).ok());
                let fields = [
                    "status",
                    "version_id",
                    "cached",
                    "review",
                    "error",
                    "reason",
                    "outside_different_pixels",
                    "outside_changed_pixels",
                    "math_score",
                    "kinds",
                    "selection",
                    "model_error",
                    "warning",
                    "models",
                ];
                let mut summary = json!({"source":entry.map(|m| m.path),"output_path":path});
                for field in fields {
                    if !row[field].is_null() {
                        summary[field] = row[field].take();
                    }
                }
                *row = summary;
            }
            row["media_id"] = json!(id);
            // Echo the exact write key (including the requested profile, not
            // resolved model names). Never mint or disclose it in a report.
            if !report && row["status"] == "needs_review" {
                row["record_args"] = json!({
                    "media_id": id, "review_id": row["review_id"], "detectors": self.detectors
                });
            }
            let state = row["status"].as_str().context("missing audit status")?;
            *counts.entry(state.to_owned()).or_default() += 1;
            inspected += usize::from(row["cached"] == false);
            cached += usize::from(row["cached"] == true);
        }
        let count = |key: &str| counts.get(key).copied().unwrap_or(0);
        let pending = count("pending") + count("needs_review");
        let all_passed = count("passed") == ids.len();
        let next = if count("pending") > 0 {
            "run_pending"
        } else if pending > 0 {
            "visual_review"
        } else if all_passed {
            "report_passed"
        } else {
            "report_exceptions"
        };
        Ok(
            json!({"rows":rows,"total":ids.len(),"counts":counts,"inspected":inspected,"cached":cached,
            "all_passed":all_passed,"ready_to_report":pending==0,"next_action":next}),
        )
    }

    pub(crate) fn record(
        &self,
        engine: &Engine,
        id: &str,
        token: &str,
        args: &Value,
    ) -> Result<Value> {
        let verdict: Verdict = serde_json::from_value(args["verdict"].clone())?;
        let note = args["note"]
            .as_str()
            .context("review note required")?
            .trim();
        ensure!(
            !note.is_empty() && note.chars().count() <= 1000,
            "expected 1..=1000 characters of review evidence"
        );
        let visual_checked = args["visual_checked"]
            .as_bool()
            .context("visual_checked must be a boolean")?;
        ensure!(
            visual_checked || matches!(verdict, Verdict::Unverified),
            "visual review required"
        );
        let entry = engine.get_media(id)?;
        let output = destination(engine, &entry)?;
        let version =
            versions::matched_version(&entry, &output)?.context("no verified live result")?;
        let _lock = self.lock(&version)?;
        let mut record = self
            .read(&version)?
            .context("no audit for this version and detector profile; run audit_results with the same detectors, then use rows[].record_args")?;
        ensure!(
            record.review_id == token,
            "stale review_id; use audit_results mode=status for this ID and detector profile, not version_id or a placeholder"
        );
        ensure!(
            record.ready(),
            "incomplete checks or empty mask; cannot record a verdict"
        );
        self.confirm(engine, id, &version)?;
        record.review = Some(Review {
            verdict,
            note: note.to_owned(),
            visual_checked,
            reviewed_at: now_secs(),
        });
        record.review_id = uuid::Uuid::new_v4().to_string();
        self.save(&version, &record)?;
        Ok(record.view(true, false))
    }

    /// Deterministic advisory order. Do not combine incompatible detector scales.
    pub(crate) async fn rank(
        &self,
        engine: &Engine,
        id: &str,
        versions: &[String],
    ) -> Result<Value> {
        validate_ids(versions, 2, 8)?;
        let entry = engine.get_media(id)?;
        let out = destination(engine, &entry)?;
        let mut masks = BTreeSet::new();
        for v in versions {
            masks.insert(versions::review_mask_hash(&entry, &out, v)?);
        }
        let mut rows = vec![];
        let mut excluded = vec![];
        for v in versions {
            let _lock = self.lock(v)?;
            let report = if let Some(existing) = self.read(v)? {
                existing.report
            } else {
                self.inspect(engine, id, v, false).await?.report
            };
            let row = summary(&report);
            if row["complete"] != true || row["mask_pixels"].as_u64().unwrap_or(0) == 0 {
                excluded.push(row);
            } else {
                rows.push(row);
            }
        }
        rows.sort_by(|a, b| {
            let residual = |r: &Value| {
                r["kinds"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|k| k.as_str().is_some_and(|s| s.starts_with("residual_")))
            };
            let outside = |r: &Value| r["outside_changed_pixels"].as_u64().unwrap_or(u64::MAX);
            let score = |r: &Value| r["math_score"].as_f64().unwrap_or(f64::INFINITY);
            outside(a)
                .cmp(&outside(b))
                .then_with(|| residual(a).cmp(&residual(b)))
                .then_with(|| score(a).total_cmp(&score(b)))
        });
        Ok(
            json!({"ranked":rows,"excluded":excluded,"same_mask":masks.len()==1,
            "order":["outside_changed_pixels","residual_present","math_score"],
            "advisory":"Inspect visually. Different masks may not be comparable. No automatic selection or restore."}),
        )
    }
}
