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
    pub(super) runtime_found: bool,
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
            detector: "",
            running: None,
            progress: String::new(),
        };
        setup.refresh(config);
        setup
    }

    pub(super) fn refresh(&mut self, config: &AppConfig) {
        let d = &config.detection;
        self.detector = if !d.enabled {
            tr!("Detection disabled", "Детекция отключена")
        } else if d.use_model
            && native::resolve_model_path(d.model_path.as_deref()).is_some()
            && native::find_torch_runtime_dir().is_some()
        {
            tr!("Detection: Torch and model found", "Детекция: найдены Torch и модель")
        } else {
            tr!("Detection: heuristics without Torch", "Детекция: эвристики без Torch")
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
        is_native(&config.qwen) && (!self.runtime_found || self.active.is_none())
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
        if !is_native(&config.qwen) {
            return true;
        }
        self.setup.refresh(&config);
        // Per-window overrides may provide their own files even when the global
        // model is missing. Do not block those jobs at the UI boundary.
        if self.setup.needs_setup(&config)
            && !(self.setup.runtime_found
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
        let qwen = self.engine.config().qwen;
        #[cfg(unix)]
        if !setup.runtime_found {
            return div().p_4().text_sm().child(tr!(
                "This build does not bundle native Qwen. Open Media for detection, or set Backend in Settings to comfyui, command or fill (preview).",
                "Эта сборка не включает нативную библиотеку Qwen. Для детекции откройте «Медиа». В настройках можно выбрать бэкенд comfyui, command или fill (предпросмотр)."
            ));
        }
        let mut card = div().flex().flex_col().gap_3().p_4().rounded_md().bg(rgb(PANEL)).text_sm()
            .child(div().text_lg().text_color(rgb(ACCENT)).child(tr!("Inpaint model · Qwen-Image 2.1 Omni", "Модель Inpaint · Qwen-Image 2.1 Omni")))
            .child(tr!("Choose your own GGUF or keep the recommended Q4_K_M. Supporting files are selected automatically.", "Выберите свой GGUF или оставьте рекомендованный Q4_K_M. Вспомогательные файлы подберём автоматически."))
            .child(tr!("The Windows CUDA build requires an NVIDIA GPU with a CUDA 13-compatible driver. Detection also works without Inpaint.", "Для Windows-сборки CUDA нужна видеокарта NVIDIA с драйвером для CUDA 13. Детекция работает и без Inpaint."));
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
        div().flex_1().min_h(px(0.)).child(
            div()
                .id("setup-scroll")
                .size_full()
                .overflow_y_scroll()
                .p_4()
                .child(card.child(actions)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onboarding_only_for_unconfigured_native_backend() {
        let mut config = AppConfig::default();
        config.qwen.comfyui_extra = serde_json::json!({"transformer":"missing-test-model.gguf"});
        let mut setup = Setup::new(&config);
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
