use super::*;
use crate::{AppConfig, BBox, NewRegion};
use image::{GrayImage, Luma};

mod candidates;

struct Sample {
    _dir: tempfile::TempDir,
    ledger: Ledger,
    engine: Engine,
    id: String,
    version: String,
    source: PathBuf,
    output: PathBuf,
}

impl Sample {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("page.png");
        let mut pixels = GrayImage::from_pixel(80, 80, Luma([180]));
        pixels.put_pixel(32, 32, Luma([0]));
        pixels.save(&source)?;
        let engine = Engine::with_config(AppConfig::default());
        let id = engine.add_paths(std::slice::from_ref(&source))?.media[0]
            .id
            .clone();
        engine.add_region(
            &id,
            NewRegion {
                bbox: BBox {
                    x: 20,
                    y: 20,
                    width: 30,
                    height: 30,
                },
                ..Default::default()
            },
        )?;
        let entry = engine.get_media(&id)?;
        let output = destination(&engine, &entry)?;
        pixels.put_pixel(32, 32, Luma([180]));
        pixels.save(&output)?;
        let version = versions::generated(&entry, &output)?;
        let ledger = Ledger {
            root: dir.path().join("ledger"),
            detectors: vec![],
            profile: quality::audit_profile(&[])?,
        };
        Ok(Self {
            _dir: dir,
            ledger,
            engine,
            id,
            version,
            source,
            output,
        })
    }

    async fn audit(&self, mode: &str) -> Result<Value> {
        self.ledger
            .audit(&self.engine, std::slice::from_ref(&self.id), mode, true)
            .await
    }

    fn decide(&self, audit: &Value, verdict: &str, checked: bool) -> Result<Value> {
        self.ledger.record(&self.engine,&self.id,audit["rows"][0]["review_id"].as_str().context("missing token")?,
            &json!({"verdict":verdict,"note":"checked source against preview","visual_checked":checked}))
    }
}

#[tokio::test]
async fn persists_decisions_across_reimport_and_requires_fresh_evidence() -> Result<()> {
    let s = Sample::new()?;
    assert_eq!(s.audit("status").await?["next_action"], "run_pending");
    assert!(!s.ledger.root.exists());
    let first = s.audit("run").await?;
    assert_eq!(first["inspected"], 1);
    assert_eq!(first["counts"]["needs_review"], 1);
    assert_eq!(first["ready_to_report"], false);
    assert_eq!(first["rows"][0]["outside_different_pixels"], 0);
    let row = &first["rows"][0];
    assert_eq!(row["record_args"], json!({"media_id":s.id,"review_id":row["review_id"],"detectors":[]}));
    let compact = s.audit("report").await?;
    assert!(compact["rows"][0].get("record_args").is_none());
    assert!(s.decide(&first, "passed", false).is_err());
    s.decide(&first, "passed", true)?;
    assert!(s.decide(&first, "defective", true).is_err());
    let fresh = Engine::with_config(AppConfig::default());
    let id = fresh.add_paths(std::slice::from_ref(&s.source))?.media[0]
        .id
        .clone();
    let cached = s.ledger.audit(&fresh, &[id], "run", false).await?;
    assert_eq!(cached["inspected"], 0);
    assert_eq!(cached["all_passed"], true);
    assert_eq!(cached["rows"][0]["status"], "passed");
    assert!(cached["rows"][0].get("report").is_none());
    let new = s.audit("refresh").await?;
    assert!(s.decide(&cached, "passed", true).is_err());
    s.decide(&new, "unverified", false)?;
    let pending = s.audit("status").await?;
    assert_eq!(pending["ready_to_report"], true);
    assert_eq!(pending["next_action"], "report_exceptions");
    assert_eq!(pending["all_passed"], false);
    Ok(())
}

#[tokio::test]
async fn changed_inputs_or_corrupt_snapshot_cannot_pass() -> Result<()> {
    let s = Sample::new()?;
    let initial = s.audit("run").await?;
    s.decide(&initial, "passed", true)?;
    let verified = s.audit("status").await?;
    let source = fs::read(&s.source)?;
    let output = fs::read(&s.output)?;
    GrayImage::new(80, 80).save(&s.source)?;
    assert_eq!(s.audit("run").await?["counts"]["unmatched"], 1);
    fs::write(&s.source, source)?;
    fs::remove_file(&s.output)?;
    assert_eq!(s.audit("status").await?["counts"]["missing"], 1);
    GrayImage::new(80, 80).save(&s.output)?;
    assert!(s.decide(&verified, "passed", true).is_err());
    assert_eq!(s.audit("run").await?["counts"]["unmatched"], 1);
    fs::write(&s.output, output)?;
    assert_eq!(s.audit("run").await?["all_passed"], true);
    let entry = s.engine.get_media(&s.id)?;
    fs::write(
        versions::mask_path(&entry, &s.output, &s.version)?,
        b"broken",
    )?;
    assert_eq!(s.audit("status").await?["counts"]["error"], 1);
    assert!(s.decide(&verified, "passed", true).is_err());
    Ok(())
}

#[tokio::test]
async fn audit_scoping_contends_safely_and_recovers_corrupt_record() -> Result<()> {
    let s = Sample::new()?;
    for ids in [vec![], vec![s.id.clone(); 2], vec![" ".into()]] {
        assert!(s.ledger.audit(&s.engine, &ids, "run", false).await.is_err());
    }
    assert!(s.audit("other").await.is_err());
    let guard = s.ledger.lock(&s.version)?;
    assert_eq!(s.audit("run").await?["counts"]["error"], 1);
    drop(guard);
    let batch = s
        .ledger
        .audit(&s.engine, &["unknown".into(), s.id.clone()], "run", false)
        .await?;
    assert_eq!(batch["counts"]["error"], 1);
    assert_eq!(batch["counts"]["needs_review"], 1);
    let other = Ledger {
        root: s.ledger.root.clone(),
        profile: "different-policy".to_owned(),
        detectors: vec![],
    };
    assert_eq!(
        other
            .audit(&s.engine, &[s.id.clone()], "status", false)
            .await?["counts"]["pending"],
        1
    );
    fs::write(s.ledger.path(&s.version), b"broken")?;
    assert_eq!(s.audit("run").await?["counts"]["error"], 1);
    assert_eq!(s.audit("refresh").await?["inspected"], 1);
    Ok(())
}

#[tokio::test]
async fn ranking_is_advisory_and_unrelated_snapshots_are_not_candidates() -> Result<()> {
    let s = Sample::new()?;
    let entry = s.engine.get_media(&s.id)?;
    let first = s.audit("run").await?;
    let mut bad = GrayImage::from_pixel(80, 80, Luma([180]));
    bad.put_pixel(1, 1, Luma([0]));
    bad.save(&s.output)?;
    let bad_id = versions::generated(&entry, &s.output)?;
    let current = s.audit("run").await?;
    assert!(s.decide(&first, "passed", true).is_err());
    assert!(s.decide(&current, "passed", true).is_err());
    s.decide(&current, "defective", true)?;
    let ranking = s
        .ledger
        .rank(&s.engine, &s.id, &[bad_id.clone(), s.version.clone()])
        .await?;
    assert_eq!(ranking["same_mask"], true);
    assert_eq!(ranking["ranked"][0]["version_id"], s.version);
    assert_eq!(ranking["ranked"][1]["outside_changed_pixels"], 1);
    assert_eq!(
        versions::matched_version(&entry, &s.output)?,
        Some(bad_id.clone())
    );
    let backup = versions::snapshot(&entry, &s.output)?;
    assert!(
        s.ledger
            .rank(&s.engine, &s.id, &[bad_id, backup])
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn rejects_inconsistent_approval_and_corrupt_history() -> Result<()> {
    let s = Sample::new()?;
    let r = s.audit("run").await?;
    s.decide(&r, "passed", true)?;
    let path = s.ledger.path(&s.version);
    let valid = fs::read(&path)?;
    let mut bad: Value = serde_json::from_slice(&valid)?;
    bad["review"]["visual_checked"] = json!(false);
    fs::write(&path, serde_json::to_vec(&bad)?)?;
    assert_eq!(s.audit("status").await?["counts"]["error"], 1);
    fs::write(&path, valid)?;
    let entry = s.engine.get_media(&s.id)?;
    let backup = versions::snapshot(&entry, &s.output)?;
    let result = versions::result_path(&entry, &s.output, &backup)?;
    fs::write(result.with_file_name("manifest.bin"), b"broken")?;
    assert_eq!(s.audit("status").await?["counts"]["error"], 1);
    Ok(())
}

#[tokio::test]
async fn conflicting_masks_do_not_inherit_approval_or_produce_sheets() -> Result<()> {
    let s = Sample::new()?;
    let r = s.audit("run").await?;
    s.decide(&r, "passed", true)?;
    let ids = std::slice::from_ref(&s.id);
    let map = crate::sheets::render(&s.engine, ids)?;
    assert_eq!(map["layout"], json!(["source_1x", "result_1x"]));
    assert_eq!(map["sheets"][0]["rows"][0]["version_id"], s.version);
    assert!(map["sheets"][0]["rows"][0].get("context_rect").is_none());
    fs::remove_dir_all(map["temporary_dir"].as_str().unwrap())?;
    s.engine.add_region(&s.id, NewRegion::default())?;
    let entry = s.engine.get_media(&s.id)?;
    versions::generated(&entry, &s.output)?;
    assert_eq!(s.audit("run").await?["counts"]["unmatched"], 1);
    assert!(crate::sheets::render(&s.engine, ids).is_err());
    Ok(())
}
