use super::*;
use censor_core::{
    QwenConfig,
    model_pack::{self, Pack},
    qwen_native, runtime as native,
};

pub(super) struct Setup {
    root: PathBuf,
    selected: Option<PathBuf>,
    pack: Pack,
    active: Option<String>,
    runtime_found: bool,
    lama_found: bool,
    pub(super) detector: &'static str,
    running: Option<tokio::task::AbortHandle>,
    progress: String,
}

fn is_native(qwen: &QwenConfig) -> bool {
    matches!(
        qwen.backend.trim().to_ascii_lowercase().as_str(),
        "native" | "qwen" | "qwen-native" | "qwen_native" | "sd" | "diffusion"
    )
}

impl Setup {
    pub(super) fn new(config: &AppConfig) -> Self {
        let root = model_pack::default_dir();
        let pack = Pack::discover(&root, None, &config.qwen);
        let mut setup = Self {
            root,
            selected: None,
            pack,
            active: None,
            runtime_found: false,
            lama_found: false,
            detector: "",
            running: None,
            progress: String::new(),
        };
        setup.refresh(config);
        setup
    }

    pub(super) fn refresh(&mut self, config: &AppConfig) {
        let d = &config.detection;
        let ort = native::onnx_library().is_some();
        self.lama_found = ort && native::lama_path().is_some();
        self.detector = if !d.enabled {
            tr!("Detection disabled", "Детекция отключена")
        } else if !d.use_model {
            tr!("Built-in detection", "Встроенная детекция")
        } else {
            match native::resolve_model_path(d.model_path.as_deref()) {
                Some(path) if native::is_onnx(&path) && ort => "Er0mangaSeg · ONNX",
                Some(path) if !native::is_onnx(&path) && native::find_torch_runtime_dir().is_some() =>
                    tr!("Er0mangaSeg · Torch", "Er0mangaSeg · Torch"),
                _ => tr!("Built-in detection", "Встроенная детекция"),
            }
        };
        let extra = config
            .qwen
            .comfyui_extra
            .as_object()
            .cloned()
            .unwrap_or_default();
        let paths = qwen_native::describe_paths(&extra);
        self.active = paths.get("transformer").cloned();
        self.runtime_found = paths.contains_key("diffusion_dll");
        self.pack = Pack::discover(&self.root, self.selected.as_deref(), &config.qwen);
    }

    pub(super) fn needs_setup(&self, config: &AppConfig) -> bool {
        if config.qwen.backend.trim().eq_ignore_ascii_case("lama") {
            !self.lama_found
        } else {
            is_native(&config.qwen) && (!self.runtime_found || self.active.is_none())
        }
    }
}

impl CensorApp {
    pub(super) fn show_setup(&mut self, cx: &mut Context<Self>) {
        self.setup.refresh(&self.engine.config());
        self.tab = Tab::Setup;
        self.active_field = None;
        cx.notify();
    }

    pub(super) fn check_inpaint(&mut self, cx: &mut Context<Self>) -> bool {
        let config = self.engine.config();
        self.setup.refresh(&config);
        // Per-window overrides may provide their own files even when the global
        // model is missing. Do not block those jobs at the UI boundary.
        if self.setup.needs_setup(&config)
            && !(is_native(&config.qwen) && self.setup.runtime_found
                && self.engine.list_media().iter().any(|m| {
                    self.engine.get_media(&m.id).is_ok_and(|media| {
                        media.regions.iter().any(|r| !r.settings.extra.is_empty())
                    })
                }))
        {
            self.status = tr!("Set up an Inpaint model first.", "Сначала подключите модель Inpaint.").into();
            self.show_setup(cx);
            return false;
        }
        true
    }

    fn use_lama(&mut self, cx: &mut Context<Self>) {
        let mut config = self.engine.config();
        if self.model_form_changed(&config.qwen) {
            self.status = tr!("Save your backend settings first.", "Сначала сохраните настройки бэкенда.").into();
        } else {
            config.qwen.backend = "lama".into();
            match self.engine.set_config(config) {
                Ok(saved) => {
                    self.set_string("s_backend", saved.qwen.backend);
                    self.status = tr!("LaMa selected. No download needed.", "Выбрана LaMa. Загрузка не нужна.").into();
                    self.tab = Tab::Media;
                }
                Err(e) => self.status = tf!("Cannot select LaMa: {e:#}", "Не удалось выбрать LaMa: {e:#}"),
            }
        }
        cx.notify();
    }

    fn choose_detector(&mut self, cx: &mut Context<Self>) {
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr!("Select an Er0mangaSeg ONNX export", "Выберите экспорт Er0mangaSeg в ONNX"))
            .add_filter("Er0mangaSeg", &["onnx"]).pick_file() else { return };
        if !native::is_onnx(&path) || !self.begin_busy(|| tr!("Checking detector…", "Проверка детектора…"), cx) {
            return;
        }
        let previous = self.get_string("s_model_path");
        let task = runtime().spawn_blocking(move || {
            censor_core::eromanga_seg::check_onnx(&path)?;
            Ok::<_, anyhow::Error>(path)
        });
        cx.spawn(async move |this, cx| {
            let result = task.await.map_err(anyhow::Error::from).and_then(|r| r);
            let _ = this.update(cx, |this, cx| {
                this.busy = None;
                let select = || -> Result<_> {
                    let path = result?;
                    let mut config = this.engine.config();
                    let d = &mut config.detection;
                    anyhow::ensure!(previous == this.get_string("s_model_path")
                        && previous == d.model_path.as_deref().unwrap_or(Path::new("")).to_string_lossy()
                        && d.use_model == this.get_bool("s_use_model") && d.enabled == this.get_bool("s_det_enabled"),
                        "{}", tr!("Save your detector settings first.", "Сначала сохраните настройки детекции."));
                    d.enabled = true;
                    d.use_model = true;
                    d.model_path = Some(path);
                    this.engine.set_config(config)
                };
                match select() {
                    Ok(saved) => {
                        this.setup.refresh(&saved);
                        this.set_string("s_model_path", saved.detection.model_path.unwrap().display().to_string());
                        this.set_bool("s_use_model", true);
                        this.set_bool("s_det_enabled", true);
                        this.status = tr!("Er0mangaSeg passed a CPU test and is selected.", "Er0mangaSeg прошла проверку на CPU и выбрана.").into();
                    }
                    Err(e) => this.status = tf!("Detector unchanged: {e:#}", "Детектор не изменён: {e:#}"),
                }
                cx.notify();
            });
        }).detach();
    }

    fn choose_model(&mut self, cx: &mut Context<Self>) {
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr!("Qwen-Image 2.1 Omni · main model", "Qwen-Image 2.1 Omni · основная модель"))
            .add_filter("GGUF", &["gguf"])
            .pick_file()
        else {
            return;
        };
        if let Err(e) = model_pack::validate_selection(&path) {
            self.status = tf!("Model selection failed: {e:#}", "Ошибка выбора: {e:#}");
            cx.notify();
            return;
        }
        self.setup.selected = Some(path);
        self.status = tr!("Review the download size and confirm your selection.", "Проверьте объём загрузки и подтвердите выбор.").into();
        self.show_setup(cx);
    }

    fn model_form_changed(&self, config: &QwenConfig) -> bool {
        self.get_string("s_backend") != config.backend
            || serde_json::from_str::<serde_json::Value>(&self.get_string("s_comfy_extra"))
                .ok()
                .as_ref()
                != Some(&config.comfyui_extra)
    }

    fn install_pack(&mut self, cx: &mut Context<Self>) {
        if self.setup.running.is_some() || self.busy.is_some() {
            self.status = tr!("Wait for the current operation to finish.", "Дождитесь завершения текущей операции.").into();
            cx.notify();
            return;
        }
        let config = self.engine.config();
        let previous = config.qwen;
        if self.model_form_changed(&previous) {
            self.status =
                tr!("Save your changes to Backend and Comfy extra JSON in Settings first.", "Сначала сохраните изменения Backend и Comfy extra JSON в настройках.").into();
            cx.notify();
            return;
        }
        let pack = self.setup.pack.clone();
        let (tx, mut rx) = tokio::sync::watch::channel(String::new());
        let task = runtime().spawn(async move {
            pack.install(|message| {
                tx.send_replace(message);
            })
            .await?;
            Ok::<_, anyhow::Error>(pack)
        });
        self.setup.running = Some(task.abort_handle());
        self.setup.progress.clear();
        self.status =
            tr!("You can switch to Media. Keep the app open until the download finishes.", "Можно перейти в «Медиа». Не закрывайте приложение до окончания загрузки.").into();
        cx.notify();
        cx.spawn(async move |this, cx| {
            while rx.changed().await.is_ok() {
                let progress = rx.borrow_and_update().clone();
                if this
                    .update(cx, |this, cx| {
                        this.setup.progress = progress;
                        cx.notify();
                    })
                    .is_err()
                {
                    task.abort();
                    return;
                }
            }
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.setup.running = None;
                this.setup.progress.clear();
                let save = || -> Result<QwenConfig> {
                    let pack = result.map_err(|e| {
                        if e.is_cancelled() {
                            anyhow!("{}", tr!("Download stopped. Try again to resume.", "Загрузка остановлена. Повторите для продолжения."))
                        } else {
                            anyhow!(e)
                        }
                    })??;
                    let mut config = this.engine.config();
                    anyhow::ensure!(
                        config.qwen.backend == previous.backend
                            && config.qwen.comfyui_extra == previous.comfyui_extra
                            && !this.model_form_changed(&previous),
                        "{}", tr!("Inpaint settings changed. Confirm your selection again.", "Настройки Inpaint изменены. Подтвердите выбор ещё раз.")
                    );
                    pack.apply(&mut config.qwen)?;
                    Ok(this.engine.set_config(config)?.qwen)
                };
                match save() {
                    Ok(qwen) => {
                        this.set_string("s_backend", qwen.backend);
                        this.set_string(
                            "s_comfy_extra",
                            serde_json::to_string_pretty(&qwen.comfyui_extra).unwrap_or_default(),
                        );
                        this.status =
                            tr!("Inpaint model ready. Add images and run detection.", "Модель Inpaint подключена. Добавьте изображения и запустите детекцию.")
                                .into();
                        if this.tab == Tab::Setup {
                            this.tab = Tab::Media;
                        }
                    }
                    Err(e) => this.status = tf!("Inpaint setup: {e:#}", "Настройка Inpaint: {e:#}"),
                }
                this.setup.refresh(&this.engine.config());
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn setup_tab(&mut self, cx: &mut Context<Self>) -> Div {
        let setup = &self.setup;
        let missing = setup.pack.missing_bytes();
        let config = self.engine.config();
        let qwen = config.qwen;
        let mut local = div().flex().flex_col().gap_2().p_4().rounded_md().bg(rgb(PANEL)).text_sm()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Offline models", "Локальные модели")))
            .child(div().flex().items_center().gap_3().flex_wrap()
                .child(setup.detector)
                .child(action_button(cx, "choose-onnx", tr!("Select ONNX detector…", "Выбрать детектор ONNX…"),
                    |this, _, cx| this.choose_detector(cx))))
            .child(tr!("Built-in detection finds bars and mosaics. Er0mangaSeg adds a second check for dark bars.",
                "Встроенный детектор ищет полосы и мозаику. Er0mangaSeg дополнительно проверяет тёмные полосы."));
        if setup.lama_found {
            let mut row = div().flex().items_center().gap_3().flex_wrap()
                .child(tr!("LaMa Manga · fills the mask without prompts", "LaMa Manga · заполняет маску без промптов"));
            if qwen.backend.trim().eq_ignore_ascii_case("lama") {
                row = row.child(div().text_color(rgb(ACCENT)).child(tr!("Selected", "Выбрана")));
            } else if setup.running.is_none() && self.busy.is_none() {
                row = row.child(action_button(cx, "use-lama", tr!("Use LaMa", "Выбрать LaMa"),
                    |this, _, cx| this.use_lama(cx)));
            }
            let acceleration = if config.detection.device.trim().eq_ignore_ascii_case("cpu") {
                tr!("CPU only", "Только CPU")
            } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                "Apple Silicon · Core ML"
            } else {
                "NVIDIA · CUDA"
            };
            local = local.child(row).child(tf!("Device preference: {acceleration}. CPU fallback is automatic.",
                "Приоритет: {acceleration}. Если ускорение недоступно, используется CPU."));
        } else {
            local = local.child(div().text_color(rgb(0xffbb77)).child(tr!(
                "LaMa or ONNX Runtime is missing. Extract models/ and runtime/ beside the app, then refresh.",
                "Нет LaMa или ONNX Runtime. Распакуйте models/ и runtime/ рядом с приложением и нажмите «Обновить».")));
        }
        let mut content = div().id("setup-scroll").size_full().overflow_y_scroll().p_4().child(local);
        if cfg!(unix) && !setup.runtime_found {
            return div().flex_1().min_h(px(0.)).child(content.child(div().p_4()
                .child(tr!("For other models, configure ComfyUI or command in Settings.", "Для других моделей настройте ComfyUI или command в настройках."))
                .child(action_button(cx, "refresh-local", tr!("Refresh", "Обновить"), |this, _, cx| this.show_setup(cx)))));
        }
        let mut card = div().flex().flex_col().gap_3().mt_3().p_4().rounded_md().bg(rgb(PANEL)).text_sm()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Inpaint model · Qwen-Image 2.1 Omni", "Модель Inpaint · Qwen-Image 2.1 Omni")))
            .child(tr!("Choose your own GGUF or keep the recommended Q4_K_M. Supporting files are selected automatically.", "Выберите свой GGUF или оставьте рекомендованный Q4_K_M. Вспомогательные файлы подберём автоматически."))
            .child(tr!("Optional. Requires an NVIDIA GPU and a CUDA 13 driver on Windows. Qwen Research License: research and evaluation only unless separately licensed.",
                "Необязательно. Для Windows нужны видеокарта NVIDIA и драйвер CUDA 13. Лицензия Qwen разрешает только исследования и оценку без отдельного соглашения."));
        if !is_native(&qwen) {
            card = card.child(tf!(
                "Currently using {}. Setup will switch Inpaint to native.",
                "Сейчас используется {}. Подключение переключит Inpaint на native.",
                qwen.backend
            ));
        } else if let Some(path) = &setup.active {
            card = card.child(tf!("Current model: {path}", "Текущая модель: {path}"));
        }
        if !setup.runtime_found {
            card = card.child(div().text_color(rgb(0xffbb77)).child(tr!("Missing stable-diffusion.dll. Extract the entire portable archive, including the runtime folder, then click Refresh.", "Нет stable-diffusion.dll. Распакуйте portable-архив целиком, с папкой runtime, и нажмите «Обновить».")));
        }
        let mut row = div().flex().items_center().gap_2();
        if setup.running.is_none() {
            row = row
                .child(action_button(
                    cx,
                    "choose-model",
                    tr!("Choose GGUF…", "Выбрать GGUF…"),
                    |this, _, cx| this.choose_model(cx),
                ))
                .child(action_button(
                    cx,
                    "default-pack",
                    tr!("Recommended", "Рекомендуемая"),
                    |this, _, cx| {
                        this.setup.selected = None;
                        this.show_setup(cx);
                    },
                ))
                .child(action_button(
                    cx,
                    "choose-model-directory",
                    tr!("Download folder…", "Папка загрузки…"),
                    |this, _, cx| {
                        if let Some(root) = rfd::FileDialog::new()
                            .set_title(tr!("Inpaint model folder", "Папка для моделей Inpaint"))
                            .pick_folder()
                        {
                            this.setup.root = root;
                            this.show_setup(cx);
                        }
                    },
                ))
                .child(action_button(
                    cx,
                    "refresh-pack",
                    tr!("Refresh", "Обновить"),
                    |this, _, cx| this.show_setup(cx),
                ));
        }
        card = card.child(row)
            .child(tf!("Selected: {}", "Выбор: {}", setup.pack.model().display()))
            .child(tf!("Download folder: {}", "Папка загрузки: {}", setup.root.display()))
            .child(div().text_color(rgb(ACCENT)).child(if let Some(path) = setup.pack.conflict() {
                tf!("Incomplete file or invalid path: {}. Choose another GGUF or an empty download folder.", "Неполный файл или неверный путь: {}. Выберите другой GGUF или пустую папку загрузки.", path.display())
            } else if missing == 0 {
                tr!("All files found. No download needed.", "Все файлы найдены. Загрузка не нужна.").into()
            } else {
                tf!("Up to {:.2} GB from Hugging Face, including missing LoRA, VAE, encoder and Vision files. Use NTFS on Windows.", "С Hugging Face: до {:.2} ГБ · включая недостающие LoRA, VAE, энкодер и Vision. В Windows используйте NTFS.", missing as f64/1e9)
            }));
        let mut actions = div().flex().items_center().gap_2();
        if setup.running.is_some() {
            card = card.child(if setup.progress.is_empty() {
                tr!("Preparing…", "Подготовка…").to_owned()
            } else {
                tf!("Progress: {}", "Ход установки: {}", setup.progress)
            });
            actions = actions.child(action_button(
                cx,
                "cancel-setup",
                tr!("Stop", "Остановить"),
                |this, _, _| {
                    if let Some(task) = &this.setup.running {
                        task.abort();
                    }
                },
            ));
        } else if setup.runtime_found && setup.pack.conflict().is_none() {
            let label = if missing == 0 {
                tr!("Verify and select", "Проверить и выбрать")
            } else {
                tr!("Download and select", "Скачать и выбрать")
            };
            actions = actions.child(
                action_button(cx, "install-pack", label, |this, _, cx| {
                    this.install_pack(cx)
                })
                .bg(rgb(GREEN)),
            );
        }
        actions = actions.child(action_button(
            cx,
            "skip-setup",
            tr!("Go to Media", "Перейти в Медиа"),
            |this, _, cx| {
                this.tab = Tab::Media;
                cx.notify();
            },
        ));
        content = content.child(card.child(actions));
        div().flex_1().min_h(px(0.)).child(content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onboarding_matches_selected_backend_and_required_files() {
        let mut config = AppConfig::default();
        config.qwen.comfyui_extra = serde_json::json!({"transformer":"missing-test-model.gguf"});
        config.qwen.backend = "native".into();
        let mut setup = Setup::new(&config);
        assert!(setup.needs_setup(&config));
        config.qwen.backend = "lama".into();
        setup.lama_found = true;
        assert!(!setup.needs_setup(&config));
        setup.lama_found = false;
        assert!(setup.needs_setup(&config));
        for backend in ["command", "comfyui", "fill"] {
            config.qwen.backend = backend.into();
            assert!(!setup.needs_setup(&config));
        }
        config.qwen.backend = "native".into();
        setup.active = Some("local.gguf".into());
        setup.runtime_found = false;
        assert!(setup.needs_setup(&config));
        setup.runtime_found = true;
        assert!(!setup.needs_setup(&config));
    }
}
