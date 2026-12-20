#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use censor_core::{tf, tr};
mod language;
mod setup;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context as _, Result, anyhow};
use censor_core::{
    AppConfig, Engine, NewRegion, RegionPatch,
    inpaint::RegionSettingsPatch,
    types::{JobStatus, BBox, MediaFile, MediaSummary, Region, RegionKind},
    types::Window as PlanWindow,
};
use gpui::{
    App, Bounds, Context, Div, FocusHandle, IntoElement, KeyDownEvent, ObjectFit, ParentElement,
    Render, SharedString, Stateful, Styled, TitlebarOptions, Window, WindowBounds, WindowOptions,
    div, img, prelude::*, px, rgb, size,
};
use gpui_platform::application;

const BG: u32 = 0x0f141a;
const PANEL: u32 = 0x171e27;
const PANEL_ALT: u32 = 0x1d2632;
const BORDER: u32 = 0x2d3748;
const TEXT: u32 = 0xdfe7ef;
const MUTED: u32 = 0x8b9bb0;
const ACCENT: u32 = 0x63b3ed;
const GREEN: u32 = 0x2f855a;
const RED: u32 = 0x9b2c2c;
const ORANGE: u32 = 0xc05621;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Media,
    Setup,
    Settings,
    Mcp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewMode {
    Original,
    Overlay,
    Mask,
    Result,
    Quality,
}

fn runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .worker_threads(4)
            .build()
            .expect("failed to build tokio runtime")
    })
}

fn preview_dir() -> PathBuf {
    std::env::temp_dir().join("censor-studio-preview")
}

fn fresh_preview_path(id: &str, suffix: &str) -> PathBuf {
    let dir = preview_dir();
    let _ = std::fs::create_dir_all(&dir);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or_default();
    dir.join(format!("{id}-{suffix}-{stamp}.png"))
}

struct CensorApp {
    engine: Engine,
    setup: setup::Setup,
    media_list: Vec<MediaSummary>,
    selected_media: Option<String>,
    selected_region: Option<String>,
    media: Option<MediaFile>,
    regions: Vec<Region>,
    windows: Vec<PlanWindow>,
    tab: Tab,
    preview_mode: PreviewMode,
    original_preview: Option<PathBuf>,
    overlay_preview: Option<PathBuf>,
    mask_preview: Option<PathBuf>,
    result_preview: Option<PathBuf>,
    quality_preview: Option<PathBuf>,

    /// All editable one-line fields, keyed by a static id.
    strings: HashMap<&'static str, String>,
    bools: HashMap<&'static str, bool>,
    active_field: Option<&'static str>,
    focuses: HashMap<&'static str, FocusHandle>,

    status: String,
    busy: Option<fn() -> &'static str>,
    http_task: Option<tokio::task::JoinHandle<()>>,
    mcp_running: bool,
}

impl CensorApp {
    fn new(cx: &mut Context<Self>) -> Self {
        let _ = std::fs::remove_dir_all(preview_dir());
        language::load();
        let engine = Engine::new();
        let media_list = engine.list_media();
        let config = engine.config();
        let setup = setup::Setup::new(&config);
        let onboarding = setup.needs_setup(&config);
        let mut app = Self {
            engine,
            setup,
            media_list,
            selected_media: None,
            selected_region: None,
            media: None,
            regions: Vec::new(),
            windows: Vec::new(),
            tab: if onboarding { Tab::Setup } else { Tab::Media },
            preview_mode: PreviewMode::Original,
            original_preview: None,
            overlay_preview: None,
            mask_preview: None,
            result_preview: None,
            quality_preview: None,
            strings: HashMap::new(),
            bools: HashMap::new(),
            active_field: None,
            focuses: HashMap::new(),
            status: if onboarding {
                tr!("Check the selected Inpaint model or open Media for detection.", "Проверьте выбранную модель Inpaint или откройте «Медиа» для детекции.").into()
            } else { tr!("Ready. Add images or a folder.", "Готово. Добавьте изображения или папку.").into() },
            busy: None,
            http_task: None,
            mcp_running: false,
        };
        app.load_settings_form();
        if let Some(first) = app.media_list.first().map(|m| m.id.clone()) {
            app.select_media(&first, cx);
        }
        app
    }

    // ------------------------------------------------------------- data sync

    fn refresh_media(&mut self) {
        self.media_list = self.engine.list_media();
        if let Some(id) = self.selected_media.clone() {
            if !self.media_list.iter().any(|m| m.id == id) {
                self.selected_media = None;
                self.selected_region = None;
                self.media = None;
                self.regions.clear();
                self.windows.clear();
                self.original_preview = None;
                self.overlay_preview = None;
                self.mask_preview = None;
                self.result_preview = None;
                self.quality_preview = None;
            } else {
                self.reload_selected();
                self.rebuild_previews();
            }
        }
    }

    fn reload_selected(&mut self) {
        let Some(id) = self.selected_media.clone() else {
            self.media = None;
            self.regions.clear();
            self.windows.clear();
            return;
        };
        match self.engine.get_media(&id) {
            Ok(media) => {
                self.regions = media.regions.clone();
                self.windows = self.engine.preview_plan(&id).unwrap_or_default();
                self.media = Some(media);
                if let Some(region_id) = self.selected_region.clone() {
                    if let Some(region) = self.regions.iter().find(|r| r.id == region_id).cloned() {
                        self.load_region_form(&region);
                    } else {
                        self.selected_region = None;
                    }
                }
            }
            Err(error) => {
                self.status = tf!("Could not load media: {error:#}", "Не удалось загрузить медиа: {error:#}");
                self.media = None;
                self.regions.clear();
                self.windows.clear();
            }
        }
    }

    fn select_media(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.selected_media.as_deref() != Some(id) {
            self.selected_region = None;
            self.active_field = None;
        }
        self.selected_media = Some(id.to_string());
        self.reload_selected();
        self.rebuild_previews();
        cx.notify();
    }

    fn rebuild_previews(&mut self) {
        self.quality_preview = None;
        if self.preview_mode == PreviewMode::Quality {
            self.preview_mode = PreviewMode::Result;
        }
        let Some(media) = self.media.clone() else {
            self.original_preview = None;
            self.overlay_preview = None;
            self.mask_preview = None;
            self.result_preview = None;
            return;
        };
        let dir = preview_dir();
        let _ = std::fs::create_dir_all(&dir);
        // The media ID only identifies the path. Change the preview URL too
        // when the source changes, otherwise GPUI can reuse a stale texture.
        let original = media.path.metadata().ok().and_then(|meta| {
            let modified = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
            Some(dir.join(format!("{}-original-{}-{}.png", media.id, meta.len(), modified.as_nanos())))
        }).unwrap_or_else(|| fresh_preview_path(&media.id, "original"));
        self.original_preview = if original.is_file() {
            Some(original)
        } else if let Err(error) = make_original_preview(&media.path, &original) {
            let _ = std::fs::remove_file(&original);
            self.status = tf!("Preview unavailable: {error:#}", "Предпросмотр недоступен: {error:#}");
            None
        } else {
            Some(original)
        };

        self.overlay_preview = None;
        self.mask_preview = None;
        self.result_preview = None;
        if media.detected || !media.regions.is_empty() {
            if let Ok(rendered) = self
                .engine
                .render_overlay_image(&media.id, self.selected_region.as_deref())
            {
                let dest = fresh_preview_path(&media.id, "overlay");
                if rendered.save_with_format(&dest, image::ImageFormat::Png).is_ok() {
                    self.overlay_preview = Some(dest);
                }
            }
            if let Ok(mask) = self.engine.effective_mask(&media.id) {
                if mask.width() > 0 && mask.height() > 0 {
                    let dest = fresh_preview_path(&media.id, "mask");
                    if image::DynamicImage::ImageLuma8(mask)
                        .to_rgb8()
                        .save(&dest)
                        .is_ok()
                    {
                        self.mask_preview = Some(dest);
                    }
                }
            }
        }
        if let Some(output) = media.output_path.as_ref().filter(|path| path.is_file()) {
            if let Ok(image) = image::open(output) {
                let dest = fresh_preview_path(&media.id, "result");
                if image.save(&dest).is_ok() {
                    self.result_preview = Some(dest);
                }
            }
        }
    }

    fn select_region(&mut self, region_id: &str, cx: &mut Context<Self>) {
        self.selected_region = Some(region_id.to_string());
        if let Some(region) = self.regions.iter().find(|r| r.id == region_id).cloned() {
            self.load_region_form(&region);
        }
        // Always show the highlighted overlay so the selected region and its
        // enabled/disabled state are visible immediately.
        self.preview_mode = PreviewMode::Overlay;
        self.rebuild_previews();
        cx.notify();
    }

    fn load_region_form(&mut self, region: &Region) {
        self.set_string("r_prompt", region.prompt.clone().unwrap_or_default());
        self.set_string("r_label", region.label.clone().unwrap_or_default());
        self.set_string(
            "r_negative",
            region.settings.negative_prompt.clone().unwrap_or_default(),
        );
        self.set_string(
            "r_steps",
            region.settings.steps.map(|v| v.to_string()).unwrap_or_default(),
        );
        self.set_string(
            "r_cfg",
            region
                .settings
                .true_cfg_scale
                .map(|v| v.to_string())
                .unwrap_or_default(),
        );
        self.set_string(
            "r_denoise",
            region.settings.denoise.map(|v| v.to_string()).unwrap_or_default(),
        );
        self.set_string(
            "r_seed",
            region.settings.seed.map(|v| v.to_string()).unwrap_or_default(),
        );
        self.set_string(
            "r_res",
            region
                .settings
                .output_resolution
                .map(|v| v.to_string())
                .unwrap_or_default(),
        );
        self.set_string(
            "r_ctx",
            region
                .settings
                .window_context
                .map(|v| v.to_string())
                .unwrap_or_default(),
        );
        self.set_string("r_model", region.settings.model.clone().unwrap_or_default());
        self.set_string("r_x", region.bbox.x.to_string());
        self.set_string("r_y", region.bbox.y.to_string());
        self.set_string("r_w", region.bbox.width.to_string());
        self.set_string("r_h", region.bbox.height.to_string());
        self.set_string("r_polygon", region.polygon.as_ref().map(|p| serde_json::to_string(p).unwrap_or_default()).unwrap_or_default());
    }

    fn fit_strip(&mut self, cx: &mut Context<Self>) {
        let Some(media) = &self.media else {return};
        let fit = || -> Result<_> {
            let bbox = self.region_box()?;
            let source = censor_core::media::decode_image(&media.path)?.into_rgb8();
            censor_core::refine::suggest(&source, bbox)
        };
        match fit() {
            Ok(strips) if strips.len() == 1 => {
                let strip = &strips[0];
                self.set_string("r_polygon", serde_json::to_string(&strip.polygon).unwrap_or_default());
                self.set_string("r_x", strip.bbox.x.to_string());
                self.set_string("r_y", strip.bbox.y.to_string());
                self.set_string("r_w", strip.bbox.width.to_string());
                self.set_string("r_h", strip.bbox.height.to_string());
                self.status = tr!("Polygon ready. Apply to save, then check the overlay.", "Полигон готов. Нажмите «Применить» и проверьте маску.").into();
            }
            Ok(_) => self.status = tr!("Select one isolated strip with a margin. Nothing changed.", "Выделите одну полосу с запасом. Изменений нет.").into(),
            Err(error) => self.status = tf!("Cannot fit: {error:#}", "Не удалось уточнить: {error:#}"),
        }
        cx.notify();
    }

    fn region_box(&self) -> Result<BBox> {
        Ok(BBox {
            x: parse_req("x", &self.get_string("r_x"))?,
            y: parse_req("y", &self.get_string("r_y"))?,
            width: parse_req("width", &self.get_string("r_w"))?,
            height: parse_req("height", &self.get_string("r_h"))?,
        })
    }

    fn apply_region(&mut self, cx: &mut Context<Self>) {
        let (Some(media_id), Some(region_id)) = (
            self.selected_media.clone(),
            self.selected_region.clone(),
        ) else {
            return;
        };
        match self.build_region_patch() {
            Ok(patch) => match self.engine.update_region(&media_id, &region_id, patch) {
                Ok(region) => {
                    self.status = tf!("Region updated: {}", "Регион обновлён: {}", region.id);
                    self.load_region_form(&region);
                    self.reload_selected();
                    self.rebuild_previews();
                    cx.notify();
                }
                Err(error) => {
                    self.status = tf!("Region error: {error:#}", "Ошибка региона: {error:#}");
                    cx.notify();
                }
            },
            Err(error) => {
                self.status = tf!("Invalid values: {error:#}", "Некорректные значения: {error:#}");
                cx.notify();
            }
        }
    }

    fn build_region_patch(&self) -> Result<RegionPatch> {
        let get = |id: &str| self.strings.get(id).cloned().unwrap_or_default();
        let prompt = get("r_prompt");
        let label = get("r_label");
        let negative = get("r_negative");
        let model = get("r_model");
        let polygon = get("r_polygon");
        let polygon: Vec<[u32;2]> = if polygon.trim().is_empty() { Vec::new() } else {
            serde_json::from_str(&polygon).context("Polygon: [[x,y],[x,y],[x,y],…]")?
        };
        let bbox = if polygon.is_empty() { self.region_box()? } else { BBox::from_polygon(&polygon)? };
        let settings = RegionSettingsPatch {
            negative_prompt: (!negative.trim().is_empty()).then_some(negative.clone()),
            clear_negative_prompt: negative.trim().is_empty(),
            steps: parse_opt_u32("steps", &get("r_steps"))?,
            true_cfg_scale: parse_opt_f32("true_cfg_scale", &get("r_cfg"))?,
            denoise: parse_opt_f32("denoise", &get("r_denoise"))?,
            seed: parse_opt_i64("seed", &get("r_seed"))?,
            output_resolution: parse_opt_u32("output_resolution", &get("r_res"))?,
            window_context: parse_opt_u32("window_context", &get("r_ctx"))?,
            merge_windows: None,
            model: (!model.trim().is_empty()).then_some(model.clone()),
            clear_model: model.trim().is_empty(),
            extra: None,
        };
        Ok(RegionPatch {
            kind: None,
            bbox: Some(bbox),
            polygon: Some(polygon),
            label: Some(label.clone()),
            clear_label: label.trim().is_empty(),
            enabled: None,
            confidence: None,
            prompt: (!prompt.trim().is_empty()).then_some(prompt.clone()),
            clear_prompt: prompt.trim().is_empty(),
            settings: Some(settings),
        })
    }

    fn toggle_region_enabled(&mut self, enabled: bool, cx: &mut Context<Self>) {
        let Some(region_id) = self.selected_region.clone() else {
            return;
        };
        self.set_region_enabled_by_id(&region_id, enabled, cx);
    }

    fn set_region_enabled_by_id(
        &mut self,
        region_id: &str,
        enabled: bool,
        cx: &mut Context<Self>,
    ) {
        let Some(media_id) = self.selected_media.clone() else {
            return;
        };
        let patch = RegionPatch {
            enabled: Some(enabled),
            ..Default::default()
        };
        match self.engine.update_region(&media_id, region_id, patch) {
            Ok(region) => {
                self.selected_region = Some(region.id.clone());
                self.preview_mode = PreviewMode::Overlay;
                self.status = if enabled {
                    tf!("Region {} included in Inpaint", "Регион {} нужен — будет обработан", region.id)
                } else {
                    tf!("Region {} excluded from Inpaint", "Регион {} исключён из inpaint", region.id)
                };
                self.reload_selected();
                self.rebuild_previews();
                self.load_region_form(&region);
            }
            Err(error) => self.status = tf!("Error: {error:#}", "Ошибка: {error:#}"),
        }
        cx.notify();
    }

    fn remove_region(&mut self, cx: &mut Context<Self>) {
        let (Some(media_id), Some(region_id)) = (
            self.selected_media.clone(),
            self.selected_region.clone(),
        ) else {
            return;
        };
        match self.engine.remove_region(&media_id, &region_id) {
            Ok(()) => {
                self.selected_region = None;
                self.status = tr!("Region deleted", "Регион удалён").into();
                self.reload_selected();
                self.rebuild_previews();
            }
            Err(error) => self.status = tf!("Error: {error:#}", "Ошибка: {error:#}"),
        }
        cx.notify();
    }

    fn add_manual_region(&mut self, cx: &mut Context<Self>) {
        let Some(media) = self.media.clone() else {
            return;
        };
        let request = NewRegion {
            kind: RegionKind::Manual,
            enabled: false,
            polygon: None,
            bbox: BBox {
                x: 0,
                y: 0,
                width: media.width,
                height: media.height,
            },
            label: Some("manual".into()),
            prompt: None,
            confidence: Some(1.0),
            settings: Default::default(),
        };
        match self.engine.add_region(&media.id, request) {
            Ok(region) => {
                self.status = tr!("Disabled draft. Set a tight mask before enabling it.", "Черновик выключен. Уточните маску перед включением.").into();
                self.selected_region = Some(region.id.clone());
                self.reload_selected();
                self.rebuild_previews();
                self.load_region_form(&region);
            }
            Err(error) => self.status = tf!("Error: {error:#}", "Ошибка: {error:#}"),
        }
        cx.notify();
    }

    // ------------------------------------------------------------- async ops

    fn begin_busy(&mut self, label: fn() -> &'static str, cx: &mut Context<Self>) -> bool {
        if self.busy.is_some() {
            self.status = tr!("Wait for the current operation to finish.", "Дождитесь завершения текущей операции").into();
            cx.notify();
            return false;
        }
        self.busy = Some(label);
        self.status = label().to_string();
        cx.notify();
        true
    }

    fn detect_current(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_media.clone() else {
            self.status = tr!("Select an image", "Выберите изображение").into();
            cx.notify();
            return;
        };
        if !self.begin_busy(|| tr!("Detecting…", "Детекция…"), cx) {
            return;
        }
        let engine = self.engine.clone();
        let task = runtime().spawn(async move { engine.detect_media(&id).await });
        cx.spawn(async move |this, cx| {
            let result = match task.await {
                Ok(result) => result,
                Err(error) => Err(anyhow!("detect task failed: {error}")),
            };
            let _ = this.update(cx, |this, cx| {
                this.busy = None;
                match result {
                    Ok(media) => {
                        let regions = media.regions.len();
                        let warnings = media.warnings.clone();
                        this.status = if warnings.is_empty() {
                            tf!("Detection complete. Regions: {regions}", "Детекция завершена: {regions} регион(ов)")
                        } else {
                            tf!(
                                "Regions detected: {regions}; warnings: {}", "Детекция: {regions} регион(ов); предупреждения: {}",
                                warnings.join("; ")
                            )
                        };
                        this.refresh_media();
                    }
                    Err(error) => this.status = tf!("Detection failed: {error:#}", "Ошибка детекции: {error:#}"),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn detect_all(&mut self, cx: &mut Context<Self>) {
        if self.media_list.is_empty() {
            self.status = tr!("No media", "Нет медиа").into();
            cx.notify();
            return;
        }
        if !self.begin_busy(|| tr!("Detecting regions in all images…", "Детекция всех изображений…"), cx) {
            return;
        }
        let engine = self.engine.clone();
        let task = runtime().spawn(async move { engine.detect_many(None).await });
        cx.spawn(async move |this, cx| {
            let result = match task.await {
                Ok(result) => result,
                Err(error) => Err(anyhow!("detect_all task failed: {error}")),
            };
            let _ = this.update(cx, |this, cx| {
                this.busy = None;
                match result {
                    Ok(job) => {
                        this.status = format_job(tr!("Detect all", "Детекция всех"), &job);
                        this.refresh_media();
                        if let Some(id) = this.selected_media.clone() {
                            this.select_media(&id, cx);
                        }
                    }
                    Err(error) => this.status = tf!("Detection failed: {error:#}", "Ошибка детекции: {error:#}"),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn inspect_current(&mut self, cx: &mut Context<Self>) {
        let Some(media) = self.media.clone() else { return };
        if media.output_path.is_none() {
            self.status = tr!("No saved result to inspect.", "Нет сохранённого результата для проверки.").into();
            cx.notify();
            return;
        };
        if !self.begin_busy(|| tr!("Checking result and available models…", "Проверяю результат и доступные модели…"), cx) { return; }
        let engine = self.engine.clone();
        let revision = self.result_preview.clone();
        let task = runtime().spawn(async move {
            let dest = fresh_preview_path(&media.id, "qa");
            let report = engine.inspect_view(&media.id, None, &["auto".into()], false, Some((&dest,None))).await?;
            Ok::<_, anyhow::Error>((dest, report))
        });
        cx.spawn(async move |this, cx| {
            let result = task.await.map_err(anyhow::Error::from).and_then(|r| r);
            let _ = this.update(cx, |this, cx| {
                this.busy = None;
                if revision == this.result_preview {
                    match result {
                        Ok((dest, report)) => {
                            this.quality_preview = Some(dest);
                            this.preview_mode = PreviewMode::Quality;
                            let score = report["math"]["score"].as_f64().unwrap_or_default();
                            let count = report["math"]["findings"].as_array().map_or(0, Vec::len);
                            this.status = if report["mask_pixels"] == 0 {
                                tr!("Empty edit mask. Check annotations before judging the result.", "Маска пуста. Проверьте разметку перед оценкой результата.").into()
                            } else {
                                let hadm = if report["complete"] != true {
                                    tr!("HADM incomplete", "Ошибка HADM").to_owned()
                                } else {
                                    ["hadm-l", "hadm-g"].iter().filter_map(|&name| {
                                        report["models"][name]["score"].as_f64().map(|n|format!("{name} {n:.2}"))
                                    }).collect::<Vec<_>>().join(" · ")
                                };
                                tf!("Source / mask · result / QA. Red: {count}, risk {score:.2} · {hadm}", "Исходник / маска · результат / проверка. Красным: {count}, риск {score:.2} · {hadm}")
                            };
                        }
                        Err(error) => this.status = tf!("QA failed: {error:#}", "Ошибка проверки: {error:#}"),
                    }
                }
                cx.notify();
            });
        }).detach();
    }

    fn inpaint_current(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_media.clone() else {
            self.status = tr!("Select an image", "Выберите изображение").into();
            cx.notify();
            return;
        };
        if self.busy.is_some() {
            self.status = tr!("Wait for the current operation to finish.", "Дождитесь завершения текущей операции").into();
            cx.notify();
            return;
        }
        let has_enabled = self.regions.iter().any(|region| region.enabled);
        if !has_enabled {
            self.status = tr!("No enabled regions. Run detection or add a region first.", "Нет включённых регионов. Сначала детекция или добавьте регион.").into();
            cx.notify();
            return;
        }
        if !self.check_inpaint(cx) || !self.begin_busy(|| "Inpaint…", cx) {
            return;
        }
        let engine = self.engine.clone();
        let task = runtime().spawn(async move { engine.inpaint_media(&id).await });
        cx.spawn(async move |this, cx| {
            let result = match task.await {
                Ok(result) => result,
                Err(error) => Err(anyhow!("inpaint task failed: {error}")),
            };
            let _ = this.update(cx, |this, cx| {
                this.busy = None;
                match result {
                    Ok(report) => {
                        let output = report.output_path.display().to_string();
                        this.status = tf!(
                            "Inpaint complete: {output} (windows: {}, regions: {}, backend: {}, {} ms){}", "Inpaint готов: {output} (окон: {}, регионов: {}, backend: {}, {} ms){}",
                            report.windows,
                            report.regions,
                            report.onnx_provider.as_deref().map_or_else(|| report.backend.clone(), |p| format!("LaMa Manga · {p}")),
                            report.duration_ms,
                            if report.warnings.is_empty() {
                                String::new()
                            } else {
                                format!("; {}", report.warnings.join("; "))
                            }
                        );
                        this.preview_mode = PreviewMode::Result;
                        this.refresh_media();
                        if let Some(id) = this.selected_media.clone() {
                            this.select_media(&id, cx);
                        }
                    }
                    Err(error) => this.status = tf!("Inpaint failed: {error:#}", "Ошибка inpaint: {error:#}"),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn inpaint_all(&mut self, cx: &mut Context<Self>) {
        if self.media_list.is_empty() {
            self.status = tr!("No media", "Нет медиа").into();
            cx.notify();
            return;
        }
        if !self.check_inpaint(cx) || !self.begin_busy(|| tr!("Inpainting all images…", "Inpaint всех изображений…"), cx) {
            return;
        }
        let engine = self.engine.clone();
        let task = runtime().spawn(async move { engine.inpaint_many(None).await });
        cx.spawn(async move |this, cx| {
            let result = match task.await {
                Ok(result) => result,
                Err(error) => Err(anyhow!("inpaint_all task failed: {error}")),
            };
            let _ = this.update(cx, |this, cx| {
                this.busy = None;
                match result {
                    Ok(job) => {
                        this.status = format_job(tr!("Inpaint all", "Inpaint всех"), &job);
                        this.preview_mode = PreviewMode::Result;
                        this.refresh_media();
                        if let Some(id) = this.selected_media.clone() {
                            this.select_media(&id, cx);
                        }
                    }
                    Err(error) => this.status = tf!("Inpaint failed: {error:#}", "Ошибка inpaint: {error:#}"),
                }
                cx.notify();
            });
        })
        .detach();
    }

    // -------------------------------------------------------------- add media

    fn add_files(&mut self, cx: &mut Context<Self>) {
        let Some(paths) = rfd::FileDialog::new()
            .set_title(tr!("Select images", "Выберите изображения"))
            .pick_files()
        else {
            return;
        };
        self.add_paths(paths, cx);
    }

    fn add_folder(&mut self, cx: &mut Context<Self>) {
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr!("Select an image folder", "Выберите папку с изображениями"))
            .pick_folder()
        else {
            return;
        };
        self.add_paths(vec![path], cx);
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        match self.engine.add_paths(&paths) {
            Ok(scan) => {
                let added = scan.media.len();
                let skipped = scan.skipped.len();
                self.status = tf!(
                    "Images added: {added}{}", "Добавлено: {added} изображен(ий){}",
                    if skipped > 0 {
                        tf!(", skipped: {skipped}", ", пропущено: {skipped}")
                    } else {
                        String::new()
                    }
                );
                self.media_list = self.engine.list_media();
                if let Some(first) = scan.media.first() {
                    self.select_media(&first.id, cx);
                } else if let Some(skip) = scan.skipped.first() {
                    self.status = format!(
                        "{}: {}",
                        scan.media.len(),
                        skip.error
                    );
                }
            }
            Err(error) => self.status = tf!("Scan failed: {error:#}", "Ошибка сканирования: {error:#}"),
        }
        cx.notify();
    }

    // --------------------------------------------------------------- settings

    fn load_settings_form(&mut self) {
        let config = self.engine.config();
        let d = &config.detection;
        self.set_string("s_threshold", d.threshold.to_string());
        self.set_string("s_mask_grow", d.mask_grow.to_string());
        self.set_string("s_mask_blur", d.mask_blur.to_string());
        self.set_string("s_min_region_area", d.min_region_area.to_string());
        self.set_string("s_merge_gap", d.merge_gap.to_string());
        self.set_string("s_device", d.device.clone());
        self.set_string(
            "s_model_path",
            d.model_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
        );
        self.set_bool("s_det_enabled", d.enabled);
        self.set_bool("s_detect_mosaic", d.detect_mosaic);
        self.set_bool("s_adaptive_mask", d.adaptive_mask);
        self.set_bool("s_use_model", d.use_model);

        let q = &config.qwen;
        self.set_string("s_backend", q.backend.clone());
        self.set_string("s_prompt", q.prompt.clone());
        self.set_string("s_negative_prompt", q.negative_prompt.clone());
        self.set_string("s_steps", q.steps.to_string());
        self.set_string("s_cfg", q.true_cfg_scale.to_string());
        self.set_string("s_denoise", q.denoise.to_string());
        self.set_string("s_output_resolution", q.output_resolution.to_string());
        self.set_string("s_window_context", q.window_context.to_string());
        self.set_string("s_window_max_pixels", q.window_max_pixels.to_string());
        self.set_string("s_seed", q.seed.to_string());
        self.set_string("s_model", q.model.clone());
        self.set_string(
            "s_prompts_json",
            serde_json::to_string_pretty(&q.prompts).unwrap_or_else(|_| "{}".into()),
        );
        self.set_string("s_comfy_url", q.comfyui_url.clone());
        self.set_string(
            "s_comfy_workflow",
            q.comfyui_workflow
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
        );
        self.set_string(
            "s_comfy_workflow_json",
            q.comfyui_workflow_json.clone().unwrap_or_default(),
        );
        self.set_string("s_comfy_timeout", q.comfyui_timeout_secs.to_string());
        self.set_string("s_comfy_poll", q.comfyui_poll_interval_ms.to_string());
        self.set_string(
            "s_comfy_extra",
            serde_json::to_string_pretty(&q.comfyui_extra).unwrap_or_else(|_| "{}".into()),
        );
        self.set_string("s_command", q.command.clone());
        self.set_string(
            "s_command_args",
            serde_json::to_string(&q.command_args).unwrap_or_else(|_| "[]".into()),
        );
        self.set_string("s_command_timeout", q.command_timeout_secs.to_string());
        self.set_bool("s_merge_windows", q.merge_windows);

        let o = &config.output;
        self.set_string(
            "s_output_dir",
            o.dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
        );
        self.set_string("s_suffix", o.suffix.clone());
        self.set_string("s_format", o.format.clone());
        self.set_string("s_jpeg_quality", o.jpeg_quality.to_string());
        self.set_string("s_quality", o.jpeg_quality.to_string());
        self.set_bool("s_save_mask", o.save_mask);
        self.set_bool("s_save_overlay", o.save_overlay);

        let h = &config.hooks;
        self.set_bool("s_hooks_enabled", h.enabled);
        self.set_string(
            "s_hooks_json",
            serde_json::to_string_pretty(&h.hooks).unwrap_or_else(|_| "[]".into()),
        );

        let s = &config.server;
        self.set_bool("s_mcp_http", s.mcp_http);
        self.set_string("s_server_host", s.host.clone());
        self.set_string("s_server_port", s.port.to_string());
        self.set_string("s_server_token", s.token.clone().unwrap_or_default());
        self.bools.insert("s_merge_windows", q.merge_windows);
    }

    fn save_settings(&mut self, cx: &mut Context<Self>) {
        let result: Result<AppConfig> = (|| {
            let mut config = self.engine.config();
            config.detection.threshold = parse_req("threshold", &self.get_string("s_threshold"))?;
            config.detection.mask_grow = parse_req("mask_grow", &self.get_string("s_mask_grow"))?;
            config.detection.mask_blur = parse_req("mask_blur", &self.get_string("s_mask_blur"))?;
            config.detection.min_region_area =
                parse_req("min_region_area", &self.get_string("s_min_region_area"))?;
            config.detection.merge_gap = parse_req("merge_gap", &self.get_string("s_merge_gap"))?;
            config.detection.device = self.get_string("s_device");
            let model_path = self.get_string("s_model_path");
            config.detection.model_path =
                (!model_path.trim().is_empty()).then(|| PathBuf::from(model_path.trim()));
            config.detection.enabled = self.get_bool("s_det_enabled");
            config.detection.detect_mosaic = self.get_bool("s_detect_mosaic");
            config.detection.adaptive_mask = self.get_bool("s_adaptive_mask");
            config.detection.use_model = self.get_bool("s_use_model");

            config.qwen.backend = self.get_string("s_backend");
            config.qwen.prompt = self.get_string("s_prompt");
            config.qwen.negative_prompt = self.get_string("s_negative_prompt");
            config.qwen.steps = parse_req("steps", &self.get_string("s_steps"))?;
            config.qwen.true_cfg_scale = parse_req("true_cfg_scale", &self.get_string("s_cfg"))?;
            config.qwen.denoise = parse_req("denoise", &self.get_string("s_denoise"))?;
            config.qwen.output_resolution =
                parse_req("output_resolution", &self.get_string("s_output_resolution"))?;
            config.qwen.window_context =
                parse_req("window_context", &self.get_string("s_window_context"))?;
            config.qwen.window_max_pixels =
                parse_req("window_max_pixels", &self.get_string("s_window_max_pixels"))?;
            config.qwen.seed = parse_req("seed", &self.get_string("s_seed"))?;
            config.qwen.model = self.get_string("s_model");
            config.qwen.prompts =
                serde_json::from_str(&self.get_string("s_prompts_json")).context("prompts JSON")?;
            config.qwen.comfyui_url = self.get_string("s_comfy_url");
            let workflow = self.get_string("s_comfy_workflow");
            config.qwen.comfyui_workflow =
                (!workflow.trim().is_empty()).then(|| PathBuf::from(workflow.trim()));
            let workflow_json = self.get_string("s_comfy_workflow_json");
            config.qwen.comfyui_workflow_json =
                (!workflow_json.trim().is_empty()).then_some(workflow_json);
            config.qwen.comfyui_timeout_secs =
                parse_req("comfyui_timeout_secs", &self.get_string("s_comfy_timeout"))?;
            config.qwen.comfyui_poll_interval_ms =
                parse_req("comfyui_poll_interval_ms", &self.get_string("s_comfy_poll"))?;
            config.qwen.comfyui_extra =
                serde_json::from_str(&self.get_string("s_comfy_extra")).context("comfyui_extra JSON")?;
            config.qwen.command = self.get_string("s_command");
            config.qwen.command_args =
                serde_json::from_str(&self.get_string("s_command_args")).context("command_args JSON")?;
            config.qwen.command_timeout_secs =
                parse_req("command_timeout_secs", &self.get_string("s_command_timeout"))?;
            config.qwen.merge_windows = self.get_bool("s_merge_windows");

            let output_dir = self.get_string("s_output_dir");
            config.output.dir =
                (!output_dir.trim().is_empty()).then(|| PathBuf::from(output_dir.trim()));
            config.output.suffix = self.get_string("s_suffix");
            config.output.format = self.get_string("s_format");
            config.output.jpeg_quality = parse_req("jpeg_quality", &self.get_string("s_jpeg_quality"))?;
            config.output.save_mask = self.get_bool("s_save_mask");
            config.output.save_overlay = self.get_bool("s_save_overlay");

            config.hooks.enabled = self.get_bool("s_hooks_enabled");
            config.hooks.hooks =
                serde_json::from_str(&self.get_string("s_hooks_json")).context("hooks JSON")?;
            config.server.mcp_http = self.get_bool("s_mcp_http");
            config.server.host = self.get_string("s_server_host");
            config.server.port = parse_req("server_port", &self.get_string("s_server_port"))?;
            let token = self.get_string("s_server_token");
            config.server.token = (!token.trim().is_empty()).then(|| token.trim().to_string());
            Ok(config)
        })();
        match result {
            Ok(config) => match self.engine.set_config(config) {
                Ok(saved) => {
                    self.setup.refresh(&saved);
                    self.status = tr!("Settings saved", "Настройки сохранены").into();
                    self.load_settings_form();
                    self.reload_selected();
                }
                Err(error) => self.status = tf!("Could not save settings: {error:#}", "Ошибка сохранения: {error:#}"),
            },
            Err(error) => self.status = tf!("Invalid settings: {error:#}", "Ошибка разбора настроек: {error:#}"),
        }
        cx.notify();
    }

    fn reset_settings(&mut self, cx: &mut Context<Self>) {
        match self.engine.reset_config() {
            Ok(_) => {
                self.setup.refresh(&self.engine.config());
                self.status = tr!("Default settings restored", "Настройки сброшены к значениям по умолчанию").into();
                self.load_settings_form();
            }
            Err(error) => self.status = tf!("Could not reset settings: {error:#}", "Ошибка сброса: {error:#}"),
        }
        cx.notify();
    }

    fn choose_export_dir(&mut self, cx: &mut Context<Self>) {
        let start = self.get_string("s_output_dir");
        let mut dialog = rfd::FileDialog::new().set_title(tr!("Export folder for Inpaint results", "Папка экспорта inpaint-результатов"));
        if !start.trim().is_empty() && Path::new(start.trim()).is_dir() {
            dialog = dialog.set_directory(start.trim());
        }
        let Some(path) = dialog.pick_folder() else {
            return;
        };
        self.set_string("s_output_dir", path.to_string_lossy().into_owned());
        self.apply_export_dir(cx);
    }

    fn apply_export_dir(&mut self, cx: &mut Context<Self>) {
        let raw = self.get_string("s_output_dir");
        let dir = if raw.trim().is_empty() {
            None
        } else {
            Some(PathBuf::from(raw.trim()))
        };
        match self.engine.set_export_dir(dir, true) {
            Ok(value) => {
                if let Some(saved) = value.get("dir").and_then(|v| v.as_str()) {
                    self.set_string("s_output_dir", saved.to_string());
                }
                let copied = value
                    .pointer("/export/copied_count")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let total = value
                    .pointer("/export/exported_count")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                self.status = if value.get("dir").map(|v| v.is_null()).unwrap_or(true) {
                    tr!("Export folder cleared. Results will be saved next to the originals.", "Папка экспорта очищена — результаты сохраняются рядом с исходниками").into()
                } else if total > 0 {
                    tf!(
                        "Export folder saved. Files exported: {total}; copied: {copied}", "Папка экспорта сохранена; экспортировано {total} файл(ов), скопировано {copied}"
                    )
                } else {
                    tr!("Export folder saved. No results yet.", "Папка экспорта сохранена (готовых результатов пока нет)").into()
                };
            }
            Err(error) => self.status = tf!("Export folder error: {error:#}", "Ошибка папки экспорта: {error:#}"),
        }
        cx.notify();
    }

    fn export_outputs_now(&mut self, cx: &mut Context<Self>) {
        let raw = self.get_string("s_output_dir");
        let dir = (!raw.trim().is_empty()).then(|| PathBuf::from(raw.trim()));
        if let Some(dir) = &dir {
            if let Err(error) = std::fs::create_dir_all(dir) {
                self.status = tf!("Could not create export folder: {error:#}", "Не удалось создать папку экспорта: {error:#}");
                cx.notify();
                return;
            }
        }
        match self.engine.export_outputs(dir.as_deref()) {
            Ok(report) => {
                let copied = report.get("copied_count").and_then(|v| v.as_u64()).unwrap_or(0);
                let total = report.get("exported_count").and_then(|v| v.as_u64()).unwrap_or(0);
                let dir_text = report
                    .get("dir")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                self.status = tf!(
                    "Results exported to {dir_text}: {total} (copied: {copied})", "Экспортировано {total} результат(ов) в {dir_text} (скопировано {copied})"
                );
            }
            Err(error) => self.status = tf!("Export failed: {error:#}", "Ошибка экспорта: {error:#}"),
        }
        cx.notify();
    }

    // --------------------------------------------------------------- MCP HTTP

    fn start_mcp_http(&mut self, cx: &mut Context<Self>) {
        if self.mcp_running {
            self.status = tr!("MCP HTTP is already running", "MCP HTTP уже запущен").into();
            cx.notify();
            return;
        }
        let config = self.engine.config();
        let host = config.server.host.clone();
        let port = config.server.port;
        let token = config.server.token.clone();
        let addr = (host.as_str(), port);
        match std::net::TcpListener::bind(addr) {
            Ok(listener) => {
                drop(listener);
            }
            Err(error) => {
                self.status = tf!("Could not bind to {host}:{port}: {error}", "Не удалось занять {host}:{port}: {error}");
                cx.notify();
                return;
            }
        }
        let engine = self.engine.clone();
        let host_for_task = host.clone();
        let token_for_task = token.clone();
        let handle = runtime().spawn(async move {
            if let Err(error) =
                censor_core::mcp::serve_http(engine, &host_for_task, port, token_for_task).await
            {
                eprintln!("MCP HTTP server stopped: {error:#}");
            }
        });
        self.http_task = Some(handle);
        self.mcp_running = true;
        self.status = tf!(
            "MCP HTTP listening at http://{host}:{port}/mcp{}", "MCP HTTP запущен на http://{host}:{port}/mcp{}",
            if token.is_some() { " (Bearer token)" } else { "" }
        );
        cx.notify();
    }

    fn stop_mcp_http(&mut self, cx: &mut Context<Self>) {
        if let Some(handle) = self.http_task.take() {
            handle.abort();
        }
        self.mcp_running = false;
        self.status = tr!("MCP HTTP stopped", "MCP HTTP остановлен").into();
        cx.notify();
    }

    // ------------------------------------------------------------- text input

    fn set_string(&mut self, id: &'static str, value: String) {
        self.strings.insert(id, value);
    }

    fn get_string(&self, id: &str) -> String {
        self.strings.get(id).cloned().unwrap_or_default()
    }

    fn set_bool(&mut self, id: &'static str, value: bool) {
        self.bools.insert(id, value);
    }

    fn get_bool(&self, id: &str) -> bool {
        *self.bools.get(id).unwrap_or(&false)
    }

    fn handle_key(&mut self, id: &'static str, event: &KeyDownEvent, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let modifiers = &event.keystroke.modifiers;
        let command = modifiers.control || modifiers.platform;
        if command {
            if key == "v" {
                if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
                    let clean = text.replace(['\r', '\n'], " ");
                    let entry = self.strings.entry(id).or_default();
                    if entry.len() + clean.len() <= 200_000 {
                        entry.push_str(&clean);
                    }
                }
                cx.notify();
            } else if key == "a" {
                // Keep simple: no selection model, just move cursor to end.
                cx.notify();
            }
            return;
        }
        if key == "backspace" {
            if let Some(value) = self.strings.get_mut(id) {
                value.pop();
            }
            cx.notify();
        } else if key == "delete" {
            self.strings.insert(id, String::new());
            cx.notify();
        } else if key == "escape" || key == "enter" {
            self.active_field = None;
            cx.notify();
        } else if let Some(ch) = &event.keystroke.key_char {
            let entry = self.strings.entry(id).or_default();
            if entry.len() < 200_000 {
                entry.push_str(ch);
            }
            cx.notify();
        }
    }

    fn text_input(
        &mut self,
        cx: &mut Context<Self>,
        id: &'static str,
        placeholder: &'static str,
    ) -> Stateful<Div> {
        let value = self.get_string(id);
        let active = self.active_field == Some(id);
        let focus = if let Some(handle) = self.focuses.get(id) {
            handle.clone()
        } else {
            let handle = cx.focus_handle();
            self.focuses.insert(id, handle.clone());
            handle
        };
        let display = if active {
            format!("{value}▌")
        } else if value.is_empty() {
            placeholder.to_string()
        } else {
            value.clone()
        };
        let text_color = if value.is_empty() && !active {
            rgb(0x718096)
        } else {
            rgb(TEXT)
        };
        div()
            .id(id)
            .flex_1()
            .min_w(px(90.))
            .px_2()
            .py_1()
            .rounded_md()
            .bg(rgb(0x111820))
            .border_1()
            .border_color(if active { rgb(ACCENT) } else { rgb(BORDER) })
            .text_color(text_color)
            .text_sm()
            .overflow_hidden()
            .track_focus(&focus)
            .on_click(cx.listener(move |this, _, window, cx| {
                this.active_field = Some(id);
                let handle = this.focuses.get(id).cloned();
                if let Some(handle) = handle {
                    window.focus(&handle, cx);
                }
                cx.notify();
            }))
            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                this.handle_key(id, event, cx);
            }))
            .child(display)
    }

    fn input_row(
        &mut self,
        cx: &mut Context<Self>,
        label: &'static str,
        id: &'static str,
        placeholder: &'static str,
    ) -> Div {
        let input = self.text_input(cx, id, placeholder);
        div()
            .flex()
            .items_center()
            .gap_2()
            .w_full()
            .child(div().w(px(170.)).flex_shrink_0().text_sm().text_color(rgb(MUTED)).child(label))
            .child(input)
    }

    fn toggle_button(
        &mut self,
        cx: &mut Context<Self>,
        element_id: &'static str,
        label: &'static str,
        bool_id: &'static str,
    ) -> Stateful<Div> {
        let active = self.get_bool(bool_id);
        div()
            .id(element_id)
            .px_3()
            .py_1()
            .rounded_md()
            .bg(if active { rgb(GREEN) } else { rgb(PANEL_ALT) })
            .border_1()
            .border_color(if active { rgb(0x48bb78) } else { rgb(BORDER) })
            .text_sm()
            .text_color(rgb(TEXT))
            .cursor_pointer()
            .hover(|style| style.opacity(0.85))
            .child(format!("{label}: {}", if active { tr!("on", "вкл") } else { tr!("off", "выкл") }))
            .on_click(cx.listener(move |this, _, _, cx| {
                let current = this.get_bool(bool_id);
                this.set_bool(bool_id, !current);
                cx.notify();
            }))
    }

    // --------------------------------------------------------------- rendering

    fn header(&mut self, cx: &mut Context<Self>) -> Div {
        let mut bar = div()
            .flex()
            .items_center()
            .gap_2()
            .px_4()
            .py_2()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .text_lg()
                    .text_color(rgb(TEXT))
                    .child("Censor Studio"),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(self.setup.detector),
            );
        bar = bar.child(div().flex_1());
        bar = bar.child(action_button(cx, "open-files", tr!("Files…", "Файлы…"), |this, _, cx| {
            this.add_files(cx)
        }));
        bar = bar.child(action_button(cx, "open-folder", tr!("Folder…", "Папка…"), |this, _, cx| {
            this.add_folder(cx)
        }));
        bar = bar.child(action_button(cx, "detect-all", tr!("Detect all", "Детекция всех"), |this, _, cx| {
            this.detect_all(cx)
        }));
        bar = bar.child(action_button(cx, "inpaint-all", tr!("Inpaint all", "Inpaint всех"), |this, _, cx| {
            this.inpaint_all(cx)
        }));
        bar
    }

    fn tabs_bar(&mut self, cx: &mut Context<Self>) -> Div {
        let mut bar = div()
            .flex()
            .items_center()
            .gap_1()
            .px_4()
            .py_2()
            .bg(rgb(BG))
            .border_b_1()
            .border_color(rgb(BORDER));
        for (tab, label) in [
            (Tab::Media, tr!("Media", "Медиа")),
            (Tab::Setup, tr!("Models", "Модели")),
            (Tab::Settings, tr!("Settings", "Настройки")),
            (Tab::Mcp, tr!("MCP / Hooks", "MCP / Хуки")),
        ] {
            let active = self.tab == tab;
            let tab_id = match tab {
                Tab::Media => "tab-media",
                Tab::Setup => "tab-setup",
                Tab::Settings => "tab-settings",
                Tab::Mcp => "tab-mcp",
            };
            bar = bar.child(
                div()
                    .id(tab_id)
                    .px_3()
                    .py_1()
                    .rounded_md()
                    .bg(if active { rgb(0x2b6cb0) } else { rgb(PANEL_ALT) })
                    .text_color(rgb(TEXT))
                    .text_sm()
                    .cursor_pointer()
                    .child(label)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if tab == Tab::Setup {
                            this.show_setup(cx);
                            return;
                        }
                        this.tab = tab;
                        this.active_field = None;
                        cx.notify();
                    })),
            );
        }
        bar = bar.child(div().flex_1());
        bar = bar.child(action_button(cx, "language", tr!("Русский", "English"), |this, _, cx| {
            let saved = language::switch();
            this.setup.refresh(&this.engine.config());
            this.status = match saved {
                Ok(()) => tr!("Language: English", "Язык: русский").into(),
                Err(e) => tf!("Could not save language: {e}", "Не удалось сохранить язык: {e}"),
            };
            cx.notify();
        }));
        if let Some(busy) = &self.busy {
            bar = bar.child(
                div()
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .bg(rgb(ORANGE))
                    .text_sm()
                    .text_color(rgb(0xffffff))
                    .child(format!("⏳ {}", busy())),
            );
        }
        bar
    }

    fn sidebar(&mut self, cx: &mut Context<Self>) -> Div {
        let items: Vec<(String, String, usize, bool)> = self
            .media_list
            .iter()
            .map(|m| {
                (
                    m.id.clone(),
                    format!(
                        "{}{}",
                        m.name,
                        if m.region_count > 0 {
                            format!("  [{}]", m.region_count)
                        } else {
                            String::new()
                        }
                    ),
                    m.region_count,
                    m.detected,
                )
            })
            .collect();
        let total = items.len();
        let mut list = div()
            .w(px(280.))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .bg(rgb(PANEL))
            .border_r_1()
            .border_color(rgb(BORDER));
        list = list.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .px_3()
                .py_2()
                .border_b_1()
                .border_color(rgb(BORDER))
                .child(div().text_sm().text_color(rgb(TEXT)).child(tf!("Media ({total})", "Медиа ({total})")))
                .child(
                    div()
                        .id("clear-media")
                        .px_2()
                        .py_1()
                        .rounded_md()
                        .bg(rgb(PANEL_ALT))
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .cursor_pointer()
                        .child(tr!("Clear", "Очистить"))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.engine.clear_media();
                            this.selected_media = None;
                            this.selected_region = None;
                            this.media = None;
                            this.regions.clear();
                            this.windows.clear();
                            this.media_list.clear();
                            this.original_preview = None;
                            this.overlay_preview = None;
                            this.mask_preview = None;
                            this.result_preview = None;
                            this.preview_mode = PreviewMode::Original;
                            this.status = tr!("Media list cleared", "Список медиа очищен").into();
                            cx.notify();
                        })),
                ),
        );
        let mut scroll = div()
            .id("media-scroll")
            .flex_1()
            .min_h(px(0.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_1()
            .p_2();
        for (id, name, _count, detected) in items {
            let selected = self.selected_media.as_deref() == Some(id.as_str());
            let click_id = id.clone();
            scroll = scroll.child(
                div()
                    .id(format!("media-{id}"))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .w_full()
                    .px_2()
                    .py_2()
                    .rounded_md()
                    .bg(if selected { rgb(0x2b3b50) } else { rgb(PANEL_ALT) })
                    .border_1()
                    .border_color(if selected { rgb(ACCENT) } else { rgb(BORDER) })
                    .cursor_pointer()
                    .hover(|style| style.opacity(0.9))
                    .child(div().text_sm().text_color(rgb(TEXT)).child(name))
                    .child(div().text_xs().text_color(if detected { rgb(0x68d391) } else { rgb(MUTED) }).child(if detected { tr!("Detection complete", "детекция выполнена") } else { tr!("Not scanned", "не детектировано") }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_media(&click_id, cx);
                    })),
            );
        }
        if total == 0 {
            scroll = scroll.child(
                div()
                    .text_sm()
                    .text_color(rgb(MUTED))
                    .p_2()
                    .child(tr!("Click Files… or Folder… to add images.", "Нажмите «Файлы…» или «Папка…», чтобы добавить изображения.")),
            );
        }
        list.child(scroll)
    }

    fn preview_panel(&mut self, cx: &mut Context<Self>) -> Div {
        let path = match self.preview_mode {
            PreviewMode::Original => self.original_preview.clone(),
            PreviewMode::Overlay => self.overlay_preview.clone(),
            PreviewMode::Mask => self.mask_preview.clone(),
            PreviewMode::Result => self.result_preview.clone(),
            PreviewMode::Quality => self.quality_preview.clone(),
        };
        let mut panel = div()
            .flex_1()
            .min_w(px(0.))
            .min_h(px(0.))
            .flex()
            .flex_col()
            .bg(rgb(0x090d11));
        let mut toolbar = div()
            .flex()
            .items_center()
            .gap_2()
            .px_3()
            .py_2()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER));
        for (mode, label, id) in [
            (PreviewMode::Original, tr!("Original", "Оригинал"), "mode-original"),
            (PreviewMode::Overlay, tr!("Overlay", "Маска поверх"), "mode-overlay"),
            (PreviewMode::Mask, tr!("Mask", "Маска"), "mode-mask"),
            (PreviewMode::Result, tr!("Result", "Результат"), "mode-result"),
            (PreviewMode::Quality, tr!("Check", "Проверка"), "mode-qa"),
        ] {
            let active = self.preview_mode == mode;
            toolbar = toolbar.child(
                div()
                    .id(id)
                    .px_3()
                    .py_1()
                    .rounded_md()
                    .bg(if active { rgb(0x2b6cb0) } else { rgb(PANEL_ALT) })
                    .text_sm()
                    .text_color(rgb(TEXT))
                    .cursor_pointer()
                    .child(label)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if mode == PreviewMode::Quality {
                            this.inspect_current(cx);
                        } else {
                            this.preview_mode = mode;
                            cx.notify();
                        }
                    })),
            );
        }
        if let Some(media) = &self.media {
            toolbar = toolbar.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(format!(
                        "{} · {} × {}",
                        media.relative, media.width, media.height
                    )),
            );
        }
        toolbar = toolbar.child(div().flex_1());
        toolbar = toolbar.child(action_button(cx, "detect-one", tr!("Detect", "Детекция"), |this, _, cx| {
            this.detect_current(cx)
        }));
        toolbar = toolbar.child(action_button(cx, "inpaint-one", "Inpaint", |this, _, cx| {
            this.inpaint_current(cx)
        }));
        panel = panel.child(toolbar);

        let mut stage = div()
            .flex_1()
            .min_h(px(0.))
            .flex()
            .items_center()
            .justify_center()
            .p_2();
        if let Some(path) = path {
            stage = stage.child(
                img(path)
                    .object_fit(ObjectFit::Contain)
                    .size_full(),
            );
        } else if self.media.is_some() {
            stage = stage.child(
                div()
                    .text_color(rgb(MUTED))
                    .text_sm()
                    .child(match self.preview_mode {
                        PreviewMode::Original => tr!("No preview available", "Нет предпросмотра"),
                        PreviewMode::Overlay | PreviewMode::Mask => {
                            tr!("No mask yet. Run detection first.", "Маска ещё не построена — запустите детекцию")
                        }
                        PreviewMode::Result | PreviewMode::Quality => {
                            tr!("No result yet. Click Inpaint.", "Результат ещё не создан — нажмите Inpaint")
                        }
                    }),
            );
        } else {
            stage = stage.child(
                div()
                    .text_color(rgb(MUTED))
                    .text_sm()
                    .child(tr!("Select an image on the left", "Выберите изображение слева")),
            );
        }
        panel = panel.child(stage);

        // Bottom info strip: warnings and planned windows.
        let mut info = div()
            .px_3()
            .py_2()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .flex()
            .flex_col()
            .gap_1();
        if let Some(media) = &self.media {
            if !media.warnings.is_empty() {
                info = info.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xf6ad55))
                        .child(tf!("Warnings: {}", "Предупреждения: {}", media.warnings.join("; "))),
                );
            }
            if let Some(output) = &media.output_path {
                let output = media.path.parent().and_then(|dir| output.strip_prefix(dir).ok()).unwrap_or(output);
                info = info.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x68d391))
                        .child(tf!("Result: {}", "Результат: {}", output.display())),
                );
            }
        }
        if self.windows.is_empty() {
            info = info.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("Inpaint windows: 0", "Окон инпейнтинга: 0")),
            );
        } else {
            let lines: Vec<String> = self
                .windows
                .iter()
                .enumerate()
                .map(|(index, window)| {
                    tf!(
                        "Window {}: {}x{} @({},{}) · regions: {}{} · prompt: {}", "Окно {}: {}x{} @({},{}) · регионов: {}{} · промпт: {}",
                        index + 1,
                        window.bbox.width,
                        window.bbox.height,
                        window.bbox.x,
                        window.bbox.y,
                        window.region_ids.len(),
                        if window.merged { tr!(" · merged", " · объединено") } else { "" },
                        truncate_chars(&window.prompt, 80),
                    )
                })
                .collect();
            info = info.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(lines.join("\n")),
            );
        }
        panel.child(info)
    }

    fn region_panel(&mut self, cx: &mut Context<Self>) -> Div {
        let rows: Vec<(String, RegionKind, String, bool)> = self
            .regions
            .iter()
            .map(|region| {
                (
                    region.id.clone(),
                    region.kind,
                    tf!(
                        "{} {} @{},{} {}x{} score {:.2}", "{} {} @{},{} {}x{} балл {:.2}",
                        region_name(&region.kind),
                        region.label.clone().unwrap_or_default(),
                        region.bbox.x,
                        region.bbox.y,
                        region.bbox.width,
                        region.bbox.height,
                        region.confidence
                    ),
                    region.enabled,
                )
            })
            .collect();
        let mut panel = div()
            .w(px(390.))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .bg(rgb(PANEL))
            .border_l_1()
            .border_color(rgb(BORDER));
        let mut header = div()
            .flex()
            .items_center()
            .justify_between()
            .px_3()
            .py_2()
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(TEXT))
                    .child(tf!("Regions ({})", "Регионы ({})", rows.len())),
            );
        header = header.child(
            div()
                .id("add-manual-region")
                .px_2()
                .py_1()
                .rounded_md()
                .bg(rgb(PANEL_ALT))
                .text_xs()
                .text_color(rgb(TEXT))
                .cursor_pointer()
                .child(tr!("+ Region", "+ регион"))
                .on_click(cx.listener(|this, _, _, cx| this.add_manual_region(cx))),
        );
        panel = panel.child(header);

        let mut scroll = div()
            .id("region-panel-scroll")
            .flex_1()
            .min_h(px(0.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_2()
            .p_3();
        if rows.is_empty() {
            scroll = scroll.child(
                div()
                    .text_sm()
                    .text_color(rgb(MUTED))
                    .child(tr!("No regions yet. Run detection or add a region manually.", "Регионов пока нет. Запустите детекцию или добавьте ручной регион.")),
            );
        }
        for (id, kind, text, enabled) in rows {
            let selected = self.selected_region.as_deref() == Some(id.as_str());
            let click_id = id.clone();
            let toggle_id = id.clone();
            let toggle_to = !enabled;
            let dot_color = match kind {
                RegionKind::Mosaic => ORANGE,
                RegionKind::BlackBar => RED,
                RegionKind::WhiteBar => 0x2b6cb0,
                RegionKind::Manual => 0x718096,
            };
            scroll = scroll.child(
                div()
                    .id(format!("region-{id}"))
                    .flex()
                    .items_center()
                    .gap_2()
                    .w_full()
                    .px_2()
                    .py_2()
                    .rounded_md()
                    .bg(if selected { rgb(0x2b3b50) } else { rgb(PANEL_ALT) })
                    .border_1()
                    .border_color(if selected { rgb(ACCENT) } else { rgb(BORDER) })
                    .cursor_pointer()
                    .hover(|style| style.opacity(0.9))
                    .child(div().w(px(8.)).h(px(8.)).rounded_full().bg(rgb(dot_color)))
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(div().text_xs().text_color(rgb(TEXT)).child(text))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(if enabled { 0x68d391 } else { 0x718096 }))
                                    .child(if enabled {
                                        tr!("Included in Inpaint", "участвует в inpaint")
                                    } else {
                                        tr!("Excluded from Inpaint", "исключён из inpaint")
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .id(format!("region-toggle-{id}"))
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(if enabled { 0x22543d } else { 0x4a2020 }))
                            .border_1()
                            .border_color(rgb(if enabled { 0x48bb78 } else { 0x9b2c2c }))
                            .text_xs()
                            .text_color(rgb(if enabled { 0x9ae6b4 } else { 0xfeb2b2 }))
                            .cursor_pointer()
                            .hover(|style| style.opacity(0.85))
                            .child(if enabled { tr!("✓ Included", "✓ нужен") } else { tr!("✗ Excluded", "✗ не нужен") })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.set_region_enabled_by_id(&toggle_id, toggle_to, cx);
                            })),
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_region(&click_id, cx);
                    })),
            );
        }
        panel = panel.child(scroll);

        // Selected region editor.
        if let Some(region) = self
            .selected_region
            .as_ref()
            .and_then(|id| self.regions.iter().find(|r| &r.id == id).cloned())
        {
            let mut editor = div()
                .id("region-editor")
                .flex_shrink_0()
                .border_t_1()
                .border_color(rgb(BORDER))
                .p_3()
                .flex()
                .flex_col()
                .gap_2()
                .max_h(px(430.))
                .overflow_y_scroll();
            editor = editor.child(
                div()
                    .text_sm()
                    .text_color(rgb(ACCENT))
                    .child(tf!("Region editor · {}", "Редактор региона · {}", region_name(&region.kind))),
            );
            editor = editor.child(self.input_row(cx, tr!("Prompt", "Промпт"), "r_prompt", tr!("Use global prompt", "наследовать глобальный")));
            editor = editor.child(self.input_row(
                cx,
                tr!("Negative prompt", "Негативный"),
                "r_negative",
                tr!("Use global prompt", "наследовать глобальный"),
            ));
            editor = editor.child(self.input_row(cx, tr!("Label", "Метка"), "r_label", tr!("label", "метка")));
            editor = editor.child(self.input_row(cx, tr!("Steps", "Шаги"), "r_steps", tr!("Global", "глобально")));
            editor = editor.child(self.input_row(cx, tr!("CFG scale", "Шкала CFG"), "r_cfg", tr!("Global", "глобально")));
            editor = editor.child(self.input_row(cx, tr!("Denoise", "Шумоподавление"), "r_denoise", tr!("Global", "глобально")));
            editor = editor.child(self.input_row(cx, tr!("Seed", "Зерно"), "r_seed", tr!("Global", "глобально")));
            editor = editor.child(self.input_row(cx, tr!("Resolution", "Разрешение"), "r_res", tr!("Global", "глобально")));
            editor = editor.child(self.input_row(cx, tr!("Window context", "Контекст окна"), "r_ctx", tr!("Global", "глобально")));
            editor = editor.child(self.input_row(cx, tr!("Model", "Модель"), "r_model", tr!("Global", "глобально")));
            editor = editor.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().w(px(56.)).text_xs().text_color(rgb(MUTED)).child("bbox x"))
                    .child(self.text_input(cx, "r_x", "x"))
                    .child(div().w(px(18.)).text_xs().text_color(rgb(MUTED)).child("y"))
                    .child(self.text_input(cx, "r_y", "y")),
            );
            editor = editor.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().w(px(56.)).text_xs().text_color(rgb(MUTED)).child(tr!("Width", "ширина")))
                    .child(self.text_input(cx, "r_w", "w"))
                    .child(div().w(px(18.)).text_xs().text_color(rgb(MUTED)).child("h"))
                    .child(self.text_input(cx, "r_h", "h")),
            );
            if region.kind == RegionKind::Manual {
                editor = editor.child(self.input_row(cx, tr!("Polygon", "Полигон"), "r_polygon", "[[x,y],[x,y],[x,y],…]"))
                    .child(action_button(cx, "fit-strip", tr!("Fit strip in box", "Уточнить полосу в рамке"), |this, _, cx| this.fit_strip(cx)));
            }
            let region_enabled = region.enabled;
            editor = editor.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .flex_wrap()
                    .child(action_button(cx, "apply-region", tr!("Apply", "Применить"), |this, _, cx| {
                        this.apply_region(cx)
                    }))
                    .child(action_button(
                        cx,
                        "toggle-region",
                        if region_enabled { tr!("Disable", "Выключить") } else { tr!("Enable", "Включить") },
                        |this, _, cx| {
                            let new_value = this
                                .regions
                                .iter()
                                .find(|r| Some(r.id.as_str()) == this.selected_region.as_deref())
                                .map(|r| !r.enabled)
                                .unwrap_or(true);
                            this.toggle_region_enabled(new_value, cx)
                        },
                    ))
                    .child(action_button(cx, "delete-region", tr!("Delete", "Удалить"), |this, _, cx| {
                        this.remove_region(cx)
                    })),
            );
            panel = panel.child(editor);
        }

        panel
    }

    fn media_tab(&mut self, cx: &mut Context<Self>) -> Div {
        let sidebar = self.sidebar(cx);
        let preview = self.preview_panel(cx);
        let region_panel = self.region_panel(cx);
        div()
            .flex()
            .flex_1()
            .min_h(px(0.))
            .w_full()
            .child(sidebar)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_w(px(0.))
                    .min_h(px(0.))
                    .child(preview),
            )
            .child(region_panel)
    }

    fn settings_tab(&mut self, cx: &mut Context<Self>) -> Div {
        let mut content = div()
            .id("settings-scroll")
            .flex_1()
            .min_h(px(0.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_4()
            .p_4()
            .w_full();

        // Detection section.
        let mut section = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Censorship detection", "Детекция цензуры")));
        section = section.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .flex_wrap()
                .child(self.toggle_button(cx, "t-det-en", tr!("Detect", "Детекция"), "s_det_enabled"))
                .child(self.toggle_button(cx, "t-mosaic", tr!("Mosaic", "Мозаика"), "s_detect_mosaic"))
                .child(self.toggle_button(cx, "t-model", tr!("ML model", "ML-модель"), "s_use_model"))
                .child(self.toggle_button(cx, "t-adaptive-mask", tr!("Adaptive mask", "Адаптивная маска"), "s_adaptive_mask")),
        );
        section = section
            .child(self.input_row(cx, tr!("Model threshold", "Порог модели"), "s_threshold", "0.5"))
            .child(self.input_row(cx, tr!("Mask grow (px)", "Рост маски (пкс)"), "s_mask_grow", "12"))
            .child(self.input_row(cx, tr!("Mask blur (px)", "Размытие (пкс)"), "s_mask_blur", "4.0"))
            .child(self.input_row(cx, tr!("Min. area", "Мин. площадь"), "s_min_region_area", "48"))
            .child(self.input_row(cx, tr!("Merge gap (px)", "Зазор (пкс)"), "s_merge_gap", "6"))
            .child(self.input_row(cx, tr!("Detector + LaMa", "Детектор и LaMa"), "s_device", "auto / cpu / cuda:0"))
            .child(self.input_row(cx, tr!("Detector file", "Файл детектора"), "s_model_path", tr!("Auto or path to .onnx / .pt", "Авто или путь к .onnx / .pt")));
        content = content.child(section);

        // Qwen section.
        let mut section = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child("Inpaint"))
            .child(tr!("LaMa Manga uses the mask only. Prompts and generation settings apply to other models.", "LaMa Manga использует только маску. Промпты и параметры генерации относятся к другим моделям."));
        section = section
            .child(self.input_row(cx, tr!("Backend", "Бэкенд"), "s_backend", "lama / native / fill / comfyui / command"))
            .child(self.input_row(cx, tr!("Global prompt", "Глобальный промпт"), "s_prompt", tr!("prompt", "промпт")))
            .child(self.input_row(cx, tr!("Negative prompt", "Негативный промпт"), "s_negative_prompt", tr!("negative", "негативный")))
            .child(self.input_row(cx, tr!("Steps", "Шаги"), "s_steps", "8"))
            .child(self.input_row(cx, tr!("True CFG scale", "Шкала True CFG"), "s_cfg", "1.0"))
            .child(self.input_row(cx, tr!("Denoise", "Шумоподавление"), "s_denoise", "1.0"))
            .child(self.input_row(cx, tr!("Output resolution", "Разрешение вывода"), "s_output_resolution", "1024"))
            .child(self.input_row(cx, tr!("Window context", "Контекст окна"), "s_window_context", "256"))
            .child(self.input_row(cx, tr!("Window max pixels", "Макс. пкс в окне"), "s_window_max_pixels", "1048576"))
            .child(self.input_row(cx, tr!("Seed (-1 = random)", "Зерно (-1 = случайное)"), "s_seed", "-1"))
            .child(self.input_row(cx, tr!("Template model name", "Имя для шаблонов"), "s_model", "Qwen-Image-2.1-Turbo"))
            .child(action_button(cx, "open-setup", tr!("Choose Inpaint model…", "Выбрать модель Inpaint…"), |this, _, cx| this.show_setup(cx)))
            .child(self.toggle_button(cx, "t-merge-win", tr!("Merge windows", "Объединять окна"), "s_merge_windows"))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("Prompts by region type (JSON object: mosaic / black_bar / white_bar / manual)", "Промпты по типу региона (JSON объект: mosaic / black_bar / white_bar / manual)")),
            )
            .child(self.input_row(cx, tr!("Prompts JSON", "Промпты JSON"), "s_prompts_json", "{}"));
        content = content.child(section);

        // ComfyUI / command section.
        let mut section = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("ComfyUI / External command", "ComfyUI / внешняя команда")));
        section = section
            .child(self.input_row(cx, tr!("ComfyUI URL", "Адрес ComfyUI"), "s_comfy_url", "http://127.0.0.1:8188"))
            .child(self.input_row(cx, tr!("Workflow file", "Файл процесса"), "s_comfy_workflow", tr!("Path to workflow.json", "путь к workflow.json")))
            .child(self.input_row(cx, tr!("Workflow JSON", "Процесс JSON"), "s_comfy_workflow_json", tr!("inline JSON", "встроенный JSON")))
            .child(self.input_row(cx, tr!("Comfy timeout (s)", "Таймаут Comfy (с)"), "s_comfy_timeout", "900"))
            .child(self.input_row(cx, tr!("Comfy poll (ms)", "Опрос Comfy (мс)"), "s_comfy_poll", "750"))
            .child(self.input_row(cx, tr!("Comfy extra JSON", "Доп. JSON Comfy"), "s_comfy_extra", "{}"))
            .child(self.input_row(cx, tr!("Command", "Команда"), "s_command", tr!("Path to executable", "путь к исполняемому файлу")))
            .child(self.input_row(cx, tr!("Command args JSON", "Аргументы JSON"), "s_command_args", "[]"))
            .child(self.input_row(cx, tr!("Command timeout (s)", "Таймаут команды (с)"), "s_command_timeout", "900"));
        content = content.child(section);

        // Output section.
        let mut section = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Output", "Вывод")));
        section = section
            .child(self.input_row(cx, tr!("Output folder", "Папка вывода"), "s_output_dir", tr!("Next to original", "рядом с исходником")))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .flex_wrap()
                    .child(action_button(
                        cx,
                        "choose-export-dir",
                        tr!("Choose export folder…", "Выбрать папку экспорта…"),
                        |this, _, cx| this.choose_export_dir(cx),
                    ))
                    .child(action_button(
                        cx,
                        "export-outputs-now",
                        tr!("Export all results", "Экспортировать все результаты"),
                        |this, _, cx| this.export_outputs_now(cx),
                    )),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("The folder is saved in settings. Existing Inpaint results are copied there and new results are saved there directly.", "Выбранная папка сохраняется в конфиг; все готовые inpaint-результаты копируются в неё, новые сохраняются сразу туда.")),
            )
            .child(self.input_row(cx, tr!("Suffix", "Суффикс"), "s_suffix", "_decensored"))
            .child(self.input_row(cx, tr!("Format", "Формат"), "s_format", "auto / png / jpeg / webp"))
            .child(self.input_row(cx, tr!("JPEG quality", "Качество JPEG"), "s_jpeg_quality", "100"))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(self.toggle_button(cx, "t-save-mask", tr!("Save mask", "Сохранять маску"), "s_save_mask"))
                    .child(self.toggle_button(cx, "t-save-overlay", tr!("Save overlay", "Сохранять overlay"), "s_save_overlay")),
            );
        content = content.child(section);

        // Hooks section.
        let mut section = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Hooks", "Хуки")));
        section = section
            .child(self.toggle_button(cx, "t-hooks", tr!("Enable hooks", "Хуки включены"), "s_hooks_enabled"))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("JSON array: [{\"event\":\"media.detected\",\"command\":\"...\",\"args\":[...],\"enabled\":true,\"timeout_secs\":120}]", "JSON массив: [{\"event\":\"media.detected\",\"command\":\"...\",\"args\":[...],\"enabled\":true,\"timeout_secs\":120}]")),
            )
            .child(self.input_row(cx, tr!("Hooks JSON", "Хуки JSON"), "s_hooks_json", "[]"));
        content = content.child(section);

        // Server section.
        let mut section = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("MCP server", "MCP-сервер")));
        section = section
            .child(self.toggle_button(cx, "t-mcp-http", tr!("MCP HTTP by default", "MCP HTTP по умолчанию"), "s_mcp_http"))
            .child(self.input_row(cx, tr!("Host", "Хост"), "s_server_host", "127.0.0.1"))
            .child(self.input_row(cx, tr!("Port", "Порт"), "s_server_port", "17321"))
            .child(self.input_row(cx, tr!("Bearer token", "Токен Bearer"), "s_server_token", tr!("Leave blank for no authentication", "пусто = без авторизации")));
        content = content.child(section);

        let mut actions = div()
            .flex()
            .items_center()
            .gap_2()
            .px_4()
            .py_3()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .child(action_button(cx, "save-settings", tr!("Save settings", "Сохранить настройки"), |this, _, cx| {
                this.save_settings(cx)
            }))
            .child(action_button(cx, "reset-settings", tr!("Reset", "Сбросить"), |this, _, cx| {
                this.reset_settings(cx)
            }))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tf!("Config: {}", "Конфигурация: {}", self.engine.config_path().display())),
            );
        actions = actions.child(div().flex_1());
        actions = actions.child(
            div()
                .text_xs()
                .text_color(rgb(MUTED))
                .child(tr!("Blank fields use default or inherited values", "Пустые поля = значения по умолчанию / наследование")),
        );

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h(px(0.))
            .w_full()
            .child(content)
            .child(actions)
    }

    fn mcp_tab(&mut self, cx: &mut Context<Self>) -> Div {
        let config = self.engine.config();
        let host = config.server.host.clone();
        let port = config.server.port;
        let token = config.server.token.clone();
        let endpoint = format!("http://{host}:{port}/mcp");
        let mut content = div()
            .id("mcp-scroll")
            .flex_1()
            .min_h(px(0.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_3()
            .p_4()
            .w_full();

        let mut server = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("MCP server", "MCP-сервер")))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(TEXT))
                    .child(tr!("stdio (for Codex / Claude / MCP hosts):", "stdio (для Codex / Claude / MCP-хоста):")),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0xd6bcfa))
                    .child("censor mcp"),
            )
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(TEXT))
                    .child(tf!("Streamable HTTP endpoint: {endpoint}", "Адрес Streamable HTTP: {endpoint}")),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tf!(
                        "Status: {} · host={host} · port={port} · token={}", "Состояние: {} · хост={host} · порт={port} · токен={}",
                        if self.mcp_running { tr!("Running", "запущен") } else { tr!("Stopped", "остановлен") },
                        if token.is_some() { tr!("Set", "задан") } else { tr!("Not set", "не задан") }
                    )),
            );
        let mut row = div().flex().items_center().gap_2().flex_wrap();
        if self.mcp_running {
            row = row.child(action_button(cx, "mcp-stop", tr!("Stop HTTP", "Остановить HTTP"), |this, _, cx| {
                this.stop_mcp_http(cx)
            }));
        } else {
            row = row.child(action_button(cx, "mcp-start", tr!("Start HTTP", "Запустить HTTP"), |this, _, cx| {
                this.start_mcp_http(cx)
            }));
        }
        row = row.child(
            div()
                .text_xs()
                .text_color(rgb(MUTED))
                .child(tr!("The token and port come from Settings", "Токен и порт берутся из раздела «Настройки»")),
        );
        server = server.child(row);
        content = content.child(server);

        let tools = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("MCP tools (28)", "Инструменты MCP (28)")))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(TEXT))
                    .child(
                        "status, get_config, set_config, reset_config, add_media, list_media, get_media, remove_media, clear_media, detect_media, detect_all, get_regions, add_region, update_region, remove_region, preview_plan, inpaint_media, inpaint_all, detect_and_inpaint, list_jobs, get_job, cancel_job, list_events, list_hooks, list_hook_results, render_overlay, set_export_dir, export_outputs",
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("Resources: censor://config, censor://status, censor://media, censor://jobs, censor://events, censor://hooks, censor://regions/{media_id}. Prompts: censor_detect, censor_inpaint, censor_pipeline.", "Ресурсы: censor://config, censor://status, censor://media, censor://jobs, censor://events, censor://hooks, censor://regions/{media_id}. Промпты: censor_detect, censor_inpaint, censor_pipeline.")),
            );
        content = content.child(tools);

        // Hooks and recent hook results / events.
        let hooks = config.hooks.clone();
        let mut hooks_panel = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Hooks", "Хуки")))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(TEXT))
                    .child(tf!(
                        "{} · Count: {}", "{} · {} шт.",
                        if hooks.enabled { tr!("Enabled", "включены") } else { tr!("Disabled", "выключены") },
                        hooks.hooks.len()
                    )),
            );
        if hooks.hooks.is_empty() {
            hooks_panel = hooks_panel.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("Configure hooks in Settings → Hooks (JSON) or via MCP set_config. Events: config.updated, media.scanned, media.removed, media.cleared, regions.updated, detection.started, detection.finished, detection.failed, inpaint.before, inpaint.finished, inpaint.failed, outputs.exported, job.started, job.finished.", "Хуки задаются в «Настройки → Хуки» (JSON) или через MCP set_config. События: config.updated, media.scanned, media.removed, media.cleared, regions.updated, detection.started, detection.finished, detection.failed, inpaint.before, inpaint.finished, inpaint.failed, outputs.exported, job.started, job.finished.")),
            );
        } else {
            for hook in hooks.hooks.iter().take(20) {
                hooks_panel = hooks_panel.child(
                    div()
                        .text_xs()
                        .text_color(rgb(TEXT))
                        .child(format!(
                            "[{}] {} {} {}",
                            if hook.enabled { tr!("on", "вкл") } else { tr!("off", "выкл") },
                            hook.event,
                            hook.command,
                            hook.args.join(" ")
                        )),
                );
            }
        }
        content = content.child(hooks_panel);

        let hook_results = self.engine.list_hook_results(Some(10));
        let mut results_panel = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Recent hook results", "Последние результаты хуков")))
            .child(
                div()
                    .id("refresh-mcp-logs")
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .bg(rgb(PANEL_ALT))
                    .text_xs()
                    .text_color(rgb(TEXT))
                    .cursor_pointer()
                    .child(tr!("Refresh", "Обновить"))
                    .on_click(cx.listener(|_, _, _, cx| cx.notify())),
            );
        if hook_results.is_empty() {
            results_panel = results_panel.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("No hook results yet", "Результатов хуков пока нет")),
            );
        } else {
            for item in hook_results {
                results_panel = results_panel.child(
                    div()
                        .text_xs()
                        .text_color(rgb(if item.success { 0x68d391 } else { 0xfc8181 }))
                        .child(tf!(
                            "{} {}#{} event={} exit={:?} ({} ms) {}", "{} {}#{} событие={} код={:?} ({} мс) {}",
                            if item.success { "OK" } else { tr!("FAIL", "ОШИБКА") },
                            item.command,
                            item.hook_index,
                            item.event,
                            item.exit_code,
                            item.duration_ms,
                            truncate_chars(
                                &if !item.stdout.trim().is_empty() {
                                    item.stdout.clone()
                                } else if let Some(error) = &item.error {
                                    error.clone()
                                } else {
                                    item.stderr.clone()
                                },
                                200
                            )
                        )),
                );
            }
        }
        content = content.child(results_panel);

        let events = self.engine.list_events(None, Some(12));
        let mut events_panel = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Recent events", "Последние события")));
        if events.is_empty() {
            events_panel = events_panel.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tr!("No events yet", "Событий пока нет")),
            );
        } else {
            for event in events.iter().rev() {
                events_panel = events_panel.child(
                    div()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(format!(
                            "{} {} {}",
                            event.ts,
                            event.kind,
                            truncate_chars(&event.data.to_string(), 160)
                        )),
                );
            }
        }
        content = content.child(events_panel);

        let examples = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_3()
            .rounded_md()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .w_full()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("CLI examples", "Примеры CLI")))
            .child(div().text_xs().text_color(rgb(TEXT)).child("censor detect ./images --json"))
            .child(div().text_xs().text_color(rgb(TEXT)).child("censor inpaint ./images --detect --backend comfyui --json"))
            .child(div().text_xs().text_color(rgb(TEXT)).child("censor plan ./images/page.png --json"))
            .child(div().text_xs().text_color(rgb(TEXT)).child("censor mcp --http --port 17321"))
            .child(div().text_xs().text_color(rgb(MUTED)).child(tr!("MCP tools return JSON with media_id, region_id, mask_path, overlay_path and output_path. Use update_region / set_config to change regions and settings.", "MCP tools возвращают JSON с media_id, region_id, mask_path, overlay_path, output_path; регионы и настройки можно менять через update_region / set_config.")));
        content = content.child(examples);

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h(px(0.))
            .w_full()
            .child(content)
    }

    fn status_bar(&mut self) -> Div {
        div()
            .flex()
            .items_center()
            .gap_2()
            .px_4()
            .py_2()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex_1()
                    .text_xs()
                    .text_color(rgb(TEXT))
                    .child(self.status.clone()),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(tf!("Media: {}", "{} медиа", self.media_list.len())),
            )
    }
}

impl Render for CensorApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let header = self.header(cx);
        let tabs = self.tabs_bar(cx);
        let body = match self.tab {
            Tab::Media => self.media_tab(cx),
            Tab::Setup => self.setup_tab(cx),
            Tab::Settings => self.settings_tab(cx),
            Tab::Mcp => self.mcp_tab(cx),
        };
        let status = self.status_bar();
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .child(header)
            .child(tabs)
            .child(body)
            .child(status)
    }
}

fn action_button<T: 'static>(
    cx: &mut Context<T>,
    element_id: &'static str,
    label: &'static str,
    handler: impl Fn(&mut T, &mut Window, &mut Context<T>) + 'static,
) -> Stateful<Div> {
    div()
        .id(element_id)
        .px_3()
        .py_1()
        .rounded_md()
        .bg(rgb(0x2d3748))
        .border_1()
        .border_color(rgb(0x4a5568))
        .text_sm()
        .text_color(rgb(TEXT))
        .cursor_pointer()
        .hover(|style| style.bg(rgb(0x3d4b60)))
        .child(label)
        .on_click(cx.listener(move |this, _, window, cx| handler(this, window, cx)))
}

fn make_original_preview(source: &Path, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let reader = image::ImageReader::open(source)?.with_guessed_format()?;
    let image = reader.decode()?;
    let thumb = image.thumbnail(1600, 1600);
    thumb.to_rgb8().save(dest)?;
    Ok(())
}

fn parse_req<T: std::str::FromStr>(field: &str, value: &str) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    value
        .trim()
        .parse::<T>()
        .map_err(|error| anyhow!("{field}: {error}"))
}

fn parse_opt_u32(field: &str, value: &str) -> Result<Option<u32>> {
    if value.trim().is_empty() {
        Ok(None)
    } else {
        parse_req(field, value).map(Some)
    }
}

fn parse_opt_f32(field: &str, value: &str) -> Result<Option<f32>> {
    if value.trim().is_empty() {
        Ok(None)
    } else {
        parse_req(field, value).map(Some)
    }
}

fn parse_opt_i64(field: &str, value: &str) -> Result<Option<i64>> {
    if value.trim().is_empty() {
        Ok(None)
    } else {
        parse_req(field, value).map(Some)
    }
}

fn region_name(kind: &RegionKind) -> &'static str {
    match kind {
        RegionKind::Mosaic => tr!("Mosaic", "Мозаика"),
        RegionKind::BlackBar => tr!("Black bar", "Чёрная полоса"),
        RegionKind::WhiteBar => tr!("White bar", "Белая полоса"),
        RegionKind::Manual => tr!("Manual", "Вручную"),
    }
}

fn format_job(prefix: &str, job: &censor_core::types::Job) -> String {
    tf!(
        "{prefix}: {} · completed {} / failed {} / total {}", "{prefix}: {} · выполнено {} / ошибок {} / всего {}",
        match job.status {
            JobStatus::Queued => tr!("Queued", "В очереди"),
            JobStatus::Running => tr!("Running", "Выполняется"),
            JobStatus::Done => tr!("Done", "Завершено"),
            JobStatus::Failed => tr!("Failed", "Ошибка"),
            JobStatus::Cancelled => tr!("Cancelled", "Отменено"),
        }, job.completed, job.failed, job.total
    )
}

fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        text.to_string()
    } else {
        text.chars().take(limit).collect::<String>() + "…"
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    application().run(|cx: &mut App| {
        let mut initial = size(px(1500.), px(940.));
        if let Some(display) = cx.primary_display() {
            let screen = display.bounds().size;
            initial.width = initial.width.min(screen.width * 0.94);
            initial.height = initial.height.min(screen.height * 0.88);
        }
        let bounds = Bounds::centered(None, initial, cx);
        let window_bounds = Some(WindowBounds::Windowed(bounds));
        cx.open_window(
            WindowOptions {
                window_bounds,
                titlebar: Some(TitlebarOptions {
                    title: Some(SharedString::from("Censor Studio")),
                    ..Default::default()
                }),
                window_min_size: Some(size(px(900.), px(520.))),
                ..Default::default()
            },
            |_, cx| cx.new(CensorApp::new),
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}
