//! Window planning for Qwen-Image 2.1 inpainting.
//!
//! Ported from Koharu's `inpaint/windows.rs`: every region gets context around
//! it, each window stays about a megapixel and no longer on a side than the
//! model redraws in one pass, and overlapping windows with identical prompts
//! merge while they fit. Unlike editing models that keep their reference,
//! Qwen redraws the whole window from the prompt, so a window is kept whole.

use crate::types::{AppConfig, BBox, Region, RegionSettings, Window};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bounds {
    pub left: i64,
    pub top: i64,
    pub right: i64,
    pub bottom: i64,
}

impl Bounds {
    pub fn of(bbox: BBox) -> Self {
        let left = i64::from(bbox.x);
        let top = i64::from(bbox.y);
        Self {
            left,
            top,
            right: left + i64::from(bbox.width),
            bottom: top + i64::from(bbox.height),
        }
    }

    pub fn bbox(self) -> BBox {
        BBox {
            x: self.left.max(0) as u32,
            y: self.top.max(0) as u32,
            width: (self.right - self.left).max(0) as u32,
            height: (self.bottom - self.top).max(0) as u32,
        }
    }

    pub fn grow(self, across: i64, down: i64) -> Self {
        Self {
            left: self.left - across,
            top: self.top - down,
            right: self.right + across,
            bottom: self.bottom + down,
        }
    }

    pub fn meet(self, other: Self) -> Self {
        let left = self.left.max(other.left);
        let top = self.top.max(other.top);
        Self {
            left,
            top,
            right: self.right.min(other.right).max(left),
            bottom: self.bottom.min(other.bottom).max(top),
        }
    }

    pub fn join(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.left < other.right
            && other.left < self.right
            && self.top < other.bottom
            && other.top < self.bottom
    }

    pub fn area(self) -> i64 {
        (self.right - self.left).max(0) * (self.bottom - self.top).max(0)
    }
}

struct Planned {
    bounds: Bounds,
    region_ids: Vec<String>,
    prompt: String,
    negative_prompt: Option<String>,
    settings: RegionSettings,
}

fn prompt_settings(
    config: &AppConfig,
    region: &Region,
) -> (String, Option<String>, RegionSettings) {
    let prompt = config
        .qwen
        .prompt_for(region.kind, region.prompt.as_deref());
    let negative_prompt = region
        .settings
        .negative_prompt
        .clone()
        .or_else(|| {
            let global = config.qwen.negative_prompt.trim();
            (!global.is_empty()).then(|| global.to_string())
        });
    (prompt, negative_prompt, region.settings.clone())
}

fn compatible(a: &Planned, b: &Planned) -> bool {
    a.prompt == b.prompt
        && a.negative_prompt == b.negative_prompt
        && a.settings == b.settings
}

/// Plans redraw windows for all enabled regions.
///
/// * `config.qwen.window_context` grows each region within the page.
/// * `config.qwen.output_resolution` is the maximum window side.
/// * `config.qwen.window_max_pixels` caps merged windows.
/// * `config.qwen.merge_windows` (and per-region `settings.merge_windows`)
///   controls whether overlapping windows with identical prompts merge.
pub fn plan_windows(
    config: &AppConfig,
    regions: &[Region],
    image_width: u32,
    image_height: u32,
) -> Vec<Window> {
    let page = Bounds::of(BBox {
        x: 0,
        y: 0,
        width: image_width,
        height: image_height,
    });
    let side = i64::from(config.qwen.output_resolution.max(256));
    let max_pixels = config.qwen.window_max_pixels.min(i64::MAX as u64) as i64;

    let mut planned: Vec<Planned> = regions
        .iter()
        .filter(|region| region.enabled)
        .filter_map(|region| {
            let lettering = Bounds::of(region.bbox).meet(page);
            if lettering.area() <= 0 {
                return None;
            }
            let context = i64::from(
                region
                    .settings
                    .window_context
                    .unwrap_or(config.qwen.window_context),
            )
            .max(0);
            // Context shrinks so the window stays within `side`.
            let room = |length: i64| context.min(((side - length) / 2).max(0));
            let grown = lettering
                .grow(
                    room(lettering.right - lettering.left),
                    room(lettering.bottom - lettering.top),
                )
                .meet(page);
            let bounds = grown.join(lettering);
            let (prompt, negative_prompt, settings) = prompt_settings(config, region);
            Some(Planned {
                bounds,
                region_ids: vec![region.id.clone()],
                prompt,
                negative_prompt,
                settings,
            })
        })
        .collect();

    let allow_merge = |a: &Planned, b: &Planned, joined: Bounds| -> bool {
        let merge = a.settings.merge_windows.unwrap_or(config.qwen.merge_windows)
            && b.settings.merge_windows.unwrap_or(config.qwen.merge_windows);
        merge
            && compatible(a, b)
            && joined.area() <= max_pixels
            && joined.right - joined.left <= side
            && joined.bottom - joined.top <= side
    };

    'merging: loop {
        for first in 0..planned.len() {
            for second in (first + 1)..planned.len() {
                let a = planned[first].bounds;
                let b = planned[second].bounds;
                if !a.overlaps(b) {
                    continue;
                }
                let joined = a.join(b);
                if !allow_merge(&planned[first], &planned[second], joined) {
                    continue;
                }
                planned[first].bounds = joined;
                let other = planned.swap_remove(second);
                planned[first].region_ids.extend(other.region_ids);
                continue 'merging;
            }
        }
        break;
    }

    let mut windows: Vec<Window> = planned
        .into_iter()
        .map(|item| Window {
            bbox: item.bounds.bbox(),
            merged: item.region_ids.len() > 1,
            region_ids: item.region_ids,
            prompt: item.prompt,
            negative_prompt: item.negative_prompt,
            settings: item.settings,
        })
        .filter(|window| window.bbox.area() > 0)
        .collect();
    windows.sort_by_key(|window| (window.bbox.y, window.bbox.x));
    windows
}

/// The part of `window` within `context` of `lettering`, mirroring Koharu's
/// helper for callers that want per-region local keeps.
pub fn around(lettering: BBox, window: BBox, context: u32) -> BBox {
    let context = i64::from(context);
    Bounds::of(lettering)
        .grow(context, context)
        .meet(Bounds::of(window))
        .bbox()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Region, RegionKind};

    fn region(x: u32, y: u32, width: u32, height: u32, kind: RegionKind) -> Region {
        let bbox = BBox {
            x,
            y,
            width,
            height,
        };
        let mut region = Region::new(kind, bbox);
        region.label = Some(format!("r@{x},{y}"));
        region
    }

    #[test]
    fn windows_merge_within_limits_only() {
        let mut config = AppConfig::default();
        config.qwen.negative_prompt.clear();
        config.qwen.window_context = 256;
        config.qwen.output_resolution = 1024;
        config.qwen.window_max_pixels = 1 << 20;
        // Give all regions identical prompts so merging is allowed.
        config.qwen.prompts.clear();
        config.qwen.prompt = "redraw".into();

        let regions = vec![
            region(100, 100, 50, 80, RegionKind::BlackBar),
            region(200, 150, 40, 60, RegionKind::BlackBar),
            // Far below: merging both would pass a megapixel.
            region(100, 1200, 900, 400, RegionKind::BlackBar),
        ];
        let windows = plan_windows(&config, &regions, 2000, 3000);
        assert_eq!(windows.len(), 2);
        let merged = windows.iter().find(|w| w.region_ids.len() == 2).unwrap();
        assert!(merged.merged);
        assert_eq!(merged.bbox.x, 0);
        assert_eq!(merged.bbox.y, 0);
        let side = windows.iter().find(|w| w.region_ids.len() == 1).unwrap();
        // Horizontal context shrinks from 256 to (1024 - 900) / 2 = 62 so the
        // window respects the maximum redraw side (1024).
        assert_eq!(side.bbox.x, 100 - 62);
        assert_eq!(side.bbox.y, 1200 - 256);
        assert_eq!(side.bbox.width, 1024);
    }

    #[test]
    fn different_prompts_do_not_merge() {
        let mut config = AppConfig::default();
        config.qwen.negative_prompt.clear();
        config.qwen.output_resolution = 1024;
        config.qwen.prompt = "redraw".into();
        config.qwen.prompts.clear();
        let mut a = region(100, 100, 50, 80, RegionKind::BlackBar);
        let b = region(150, 120, 40, 60, RegionKind::Mosaic);
        a.prompt = Some("remove bars".into());
        let mut b = b;
        b.prompt = Some("remove mosaic".into());
        let windows = plan_windows(&config, &[a, b], 2000, 2000);
        assert_eq!(windows.len(), 2);
        assert!(windows.iter().all(|w| w.region_ids.len() == 1));
    }

    #[test]
    fn context_shrinks_to_side() {
        let mut config = AppConfig::default();
        config.qwen.negative_prompt.clear();
        config.qwen.output_resolution = 512;
        config.qwen.window_context = 256;
        config.qwen.merge_windows = false;
        let region = region(100, 100, 400, 400, RegionKind::Manual);
        let windows = plan_windows(&config, &[region], 2000, 2000);
        assert_eq!(windows.len(), 1);
        let bbox = windows[0].bbox;
        assert_eq!(bbox.width, 512);
        assert_eq!(bbox.height, 512);
        assert_eq!(bbox.x, 100 - 56);
    }
}
