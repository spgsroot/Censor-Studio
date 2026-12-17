//! MCP edits share geometry and validation with the single-region tools.
use crate::{BBox, NewRegion, RegionPatch};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

pub(crate) enum Edit {
    Add(NewRegion),
    Update(String, RegionPatch),
}

impl BBox {
    /// The extrema are pixel centres, while right/bottom of a BBox are exclusive.
    pub fn from_polygon(points: &[[u32; 2]]) -> Result<BBox> {
        ensure!(
            points.len() >= 3,
            "provide a bbox or at least three polygon vertices"
        );
        let [mut x, mut y] = points[0];
        let (mut r, mut b) = (x, y);
        for &[u, v] in points {
            x = x.min(u);
            y = y.min(v);
            r = r.max(u);
            b = b.max(v);
        }
        Ok(BBox {
            x,
            y,
            width: (r - x).checked_add(1).context("polygon width overflow")?,
            height: (b - y).checked_add(1).context("polygon height overflow")?,
        })
    }
}

pub fn addition(value: Value) -> Result<NewRegion> {
    ensure!(value.is_object(), "expected a region object");
    let derive = value.get("bbox").is_none();
    let mut request: NewRegion =
        serde_json::from_value(value).context("invalid add_region arguments")?;
    if derive {
        request.bbox = BBox::from_polygon(request.polygon.as_deref().unwrap_or_default())?;
    }
    Ok(request)
}

pub fn patch(value: Value) -> Result<RegionPatch> {
    ensure!(
        value.as_object().is_some_and(|o| !o.is_empty()),
        "provide a nonempty patch"
    );
    let mut patch: RegionPatch = serde_json::from_value(value).context("invalid region patch")?;
    if patch.bbox.is_none()
        && let Some(points) = patch.polygon.as_ref().filter(|v| !v.is_empty())
    {
        patch.bbox = Some(BBox::from_polygon(points)?);
    }
    Ok(patch)
}

pub fn batch(entries: &Value) -> Result<Vec<Edit>> {
    let entries = entries.as_array().context("edits must be an array")?;
    ensure!(
        (1..=128).contains(&entries.len()),
        "expected 1..128 edits for one media item"
    );
    entries
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let parse = || {
                let fields = item.as_object().context("expected an edit object")?;
                if fields.len() == 1
                    && let Some(add) = fields.get("add")
                {
                    return Ok(Edit::Add(addition(add.clone())?));
                }
                ensure!(
                    fields.len() == 2 && fields.contains_key("patch"),
                    "expected add or region_id + patch"
                );
                let id = item["region_id"].as_str().context("expected region_id")?;
                Ok(Edit::Update(id.to_owned(), patch(item["patch"].clone())?))
            };
            parse().with_context(|| format!("invalid edit {}", i + 1))
        })
        .collect()
}
